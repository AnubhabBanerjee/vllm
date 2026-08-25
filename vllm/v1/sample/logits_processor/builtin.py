# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, TypeVar

import numpy as np
import torch

from vllm import SamplingParams
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.sample.logits_processor.interface import (
    BatchUpdate,
    LogitsProcessor,
    MoveDirectionality,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

T = TypeVar("T")


# =============================================================================
# STUDY NOTES (plan step 2) -- MinP is the "DENSE" logits processor pattern.
#
# Dense means: every slot in the persistent batch has an entry in a
# preallocated tensor, so apply() is one vectorized op over the whole batch.
# Contrast with MinTokensLogitsProcessor further down, which is the "SPARSE"
# pattern (a dict holding only the currently-active requests).
#
# What min-p sampling does:
#   Keep a token only if  P(token) >= min_p * P(most likely token).
#   So min_p=0.1 with a top token at 60% prunes everything below 6%.
#   min_p=0.0 disables it for that request.
#
# The three methods map onto the LogitsProcessor contract in interface.py:
#   __init__            -> allocate all state once, at engine startup
#   update_state        -> called once per engine step, BEFORE the forward pass
#   apply               -> called during sampling, mutates the logits tensor
#   is_argmax_invariant -> lets vLLM skip this proc entirely for greedy batches
# =============================================================================
class MinPLogitsProcessor(LogitsProcessor):
    def __init__(
        self, vllm_config: "VllmConfig", device: torch.device, is_pin_memory: bool
    ):
        # Capacity of the persistent batch. The engine reuses a fixed number
        # of request "slots", so every state tensor is sized once, up front,
        # and never reallocated. This is why update_state() has to deal with
        # adds/removes/moves instead of just rebuilding a list each step.
        max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        # How many slots currently hold a non-zero min_p. Used purely as a
        # fast "is anybody using this feature?" flag so that apply() and the
        # copy below can be skipped when nothing is enabled.
        self.min_p_count: int = 0

        # CPU-side source of truth: one float32 per slot, zero-initialised
        # (zero == feature off). Pinned memory, when available, is what makes
        # the host->device copy below able to run non_blocking=True.
        self.min_p_cpu_tensor = torch.zeros(
            (max_num_reqs,), dtype=torch.float32, device="cpu", pin_memory=is_pin_memory
        )
        # A numpy VIEW over the exact same memory (no copy). All the per-slot
        # scalar reads/writes in update_state() go through this, because numpy
        # scalar indexing is far cheaper than torch tensor indexing.
        self.min_p_cpu = self.min_p_cpu_tensor.numpy()

        # On a CPU device we can feed the CPU tensor straight to apply().
        # On GPU/accelerators we need a second tensor living on the device,
        # plus an explicit copy whenever the CPU values change.
        self.use_double_tensor = torch.device(device).type != "cpu"

        if self.use_double_tensor:
            # Pre-allocated device tensor
            # torch.empty (not zeros): contents are always fully overwritten
            # by the copy_() in update_state() before ever being read.
            self.min_p_device: torch.Tensor = torch.empty(
                (max_num_reqs,), dtype=torch.float32, device=device
            )
        else:
            # Single-tensor case: alias the CPU tensor, so no copy is needed.
            self.min_p_device = self.min_p_cpu_tensor
        # Current slice of the device tensor
        # Only the first `batch_size` slots are live in any given step, so
        # this is a view over that prefix, re-sliced in update_state().
        # Starts as an empty view because the batch starts empty.
        self.min_p: torch.Tensor = self.min_p_device[:0]

    def is_argmax_invariant(self) -> bool:
        """Min-p never impacts greedy sampling"""
        # The threshold is min_p * max_prob, and min_p <= 1, so the threshold
        # can never exceed max_prob itself -- the top token always survives.
        # Returning True lets vLLM run this proc in the random-sampling branch
        # only, and skip it whenever every request in the step is greedy.
        # See sampler.py: `logitsprocs.argmax_invariant` vs `non_argmax_invariant`.
        return True

    def get_min_p_by_index(self, index: int) -> float:
        # Read a single slot's configured min_p. Not called anywhere in-tree;
        # it exists as a convenience accessor for external/plugin code.
        return float(self.min_p_cpu[index])

    def update_state(self, batch_update: BatchUpdate | None):
        # batch_update is None when the batch makeup did not change this step.
        # MinP holds no per-token state (it only depends on SamplingParams),
        # so there is genuinely nothing to do. Processors that track generated
        # tokens, like MinTokens, still have work to do in the None case.
        if not batch_update:
            return

        # Tracks whether any CPU value changed, i.e. whether the CPU->device
        # copy at the bottom is actually necessary.
        needs_update = False
        # Process added requests.
        # Adds can run before removes here because the two index sets are
        # disjoint by construction: when the engine takes in a new request it
        # calls BatchUpdateBuilder.pop_removed() to reuse a freed slot, which
        # takes that index off the removed list. So `removed` only ever holds
        # freed slots that nothing reclaimed.
        for index, params, _, _ in batch_update.added:
            min_p = params.min_p
            min_p_before = self.min_p_cpu[index]
            # Skip untouched slots so needs_update stays as tight as possible.
            if min_p_before != min_p:
                needs_update = True
                self.min_p_cpu[index] = min_p
                # Keep min_p_count in sync: it counts non-zero slots, so only
                # transitions between zero and non-zero move the counter.
                if min_p and not min_p_before:
                    self.min_p_count += 1
                elif not min_p and min_p_before:
                    self.min_p_count -= 1

        # If no slot has min_p enabled, removes and moves cannot change
        # anything (every slot is already 0), so the whole block is skipped.
        if self.min_p_count:
            # Process removed requests.
            # A removed request's slot must be cleared, otherwise a later
            # request landing in that slot could inherit a stale min_p.
            if batch_update.removed:
                needs_update = True
                for index in batch_update.removed:
                    if self.min_p_cpu[index]:
                        self.min_p_cpu[index] = 0
                        self.min_p_count -= 1

            # Process moved requests, unidirectional (a->b) and swap (a<->b).
            # Moves come from the engine condensing the batch after removals
            # (UNIDIRECTIONAL: a is relocated into b's slot and a is vacated)
            # and from reordering for backend efficiency (SWAP: a and b trade).
            for adx, bdx, direct in batch_update.moved:
                min_p_a, min_p_b = self.min_p_cpu[adx], self.min_p_cpu[bdx]
                if min_p_a != min_p_b:
                    needs_update = True
                    # Both directionalities move a's value into b.
                    self.min_p_cpu[bdx] = min_p_a
                    # Only a SWAP also sends b's old value back to a.
                    if direct == MoveDirectionality.SWAP:
                        self.min_p_cpu[adx] = min_p_b
                if direct == MoveDirectionality.UNIDIRECTIONAL:
                    # Slot a is now empty, so clear it.
                    if min_p_a:
                        self.min_p_cpu[adx] = 0
                    # b's old value was overwritten above and is gone from the
                    # batch, so the non-zero count drops by one.
                    if min_p_b:
                        self.min_p_count -= 1

        # Update tensors if needed.
        size = batch_update.batch_size
        # Re-slice/copy when either the values changed (needs_update) or the
        # live batch size changed (so the existing view is the wrong length).
        # `self.min_p.shape[0] != size` compares against the *unsqueezed*
        # view from the previous step, whose dim 0 is still the batch size.
        if self.min_p_count and (needs_update or self.min_p.shape[0] != size):
            # View over just the live prefix of the preallocated tensor.
            self.min_p = self.min_p_device[:size]
            if self.use_double_tensor:
                # Async H2D copy; safe to be non-blocking because the source
                # is pinned and this runs before the forward pass consumes it.
                self.min_p.copy_(self.min_p_cpu_tensor[:size], non_blocking=True)
            # Reshape (size,) -> (size, 1) so it broadcasts against the
            # (size, vocab_size) logits tensor in apply(). In-place on the
            # view, which is why min_p is re-sliced from min_p_device above
            # rather than being unsqueezed repeatedly.
            self.min_p.unsqueeze_(1)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        # Fast path: nothing in the batch enabled min_p, so leave logits alone.
        if not self.min_p_count:
            return logits

        # Convert logits to probability distribution
        # min-p is defined on probabilities, not logits, so softmax over the
        # vocab dimension is required. Shape: (num_reqs, vocab_size).
        probability_values = torch.nn.functional.softmax(logits, dim=-1)
        # Calculate maximum probabilities per sequence
        # keepdim=True gives (num_reqs, 1) so it broadcasts back over vocab.
        max_probabilities = torch.amax(probability_values, dim=-1, keepdim=True)
        # Adjust min_p
        # Per-request threshold = max_prob * min_p. In-place mul_ to avoid an
        # extra allocation -- fine because max_probabilities is a temporary.
        # Requests with min_p=0 get threshold 0, so they are left untouched;
        # that is how one batched op serves a mix of enabled/disabled requests.
        adjusted_min_p = max_probabilities.mul_(self.min_p)
        # Identify valid tokens using threshold comparison
        # Boolean mask, True where the token should be suppressed.
        invalid_token_mask = probability_values < adjusted_min_p
        # Apply mask using boolean indexing
        # -inf means the token gets probability 0 after the next softmax,
        # which is how every logits processor "removes" a token. Mutating
        # logits in place is allowed (and preferred) by the interface.
        logits.masked_fill_(invalid_token_mask, -float("inf"))
        return logits


class LogitBiasLogitsProcessor(LogitsProcessor):
    def __init__(self, _, device: torch.device, is_pin_memory: bool):
        self.device = device
        self.biases: dict[int, dict[int, float]] = {}

        self.bias_tensor: torch.Tensor = torch.tensor(())
        self.logits_slice = (
            self._device_tensor([], torch.int32),
            self._device_tensor([], torch.int32),
        )

    def is_argmax_invariant(self) -> bool:
        """Logit bias can rebalance token probabilities and change the
        outcome of argmax in greedy sampling."""
        return False

    def update_state(self, batch_update: BatchUpdate | None):
        needs_update = process_dict_updates(
            self.biases, batch_update, lambda params, _, __: params.logit_bias or None
        )

        # Update tensors if needed.
        if needs_update:
            reqs: list[int] = []
            tok_ids: list[int] = []
            biases: list[float] = []
            for req, lb in self.biases.items():
                reqs.extend([req] * len(lb))
                tok_ids.extend(lb.keys())
                biases.extend(lb.values())

            self.bias_tensor = self._device_tensor(biases, torch.float32)
            self.logits_slice = (
                self._device_tensor(reqs, torch.int32),
                self._device_tensor(tok_ids, torch.int32),
            )

    def _device_tensor(self, data: list, dtype: torch.dtype) -> torch.Tensor:
        return async_tensor_h2d(data, device=self.device, dtype=dtype)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if self.biases:
            logits[self.logits_slice] += self.bias_tensor
        return logits


class MinTokensLogitsProcessor(LogitsProcessor):
    def __init__(
        self, vllm_config: "VllmConfig", device: torch.device, is_pin_memory: bool
    ):
        # index -> (min_toks, output_token_ids, stop_token_ids)
        self.device = device
        self.min_toks: dict[int, tuple[int, Sequence[int], set[int]]] = {}

        # (req_idx_tensor,eos_tok_id_tensor)
        self.logits_slice: tuple[torch.Tensor, torch.Tensor] = (
            self._device_tensor([], torch.int32),
            self._device_tensor([], torch.int32),
        )

        self.neg_inf_tensor = torch.tensor(
            -float("inf"), dtype=torch.float32, device=self.device
        )

    def is_argmax_invariant(self) -> bool:
        """By censoring stop tokens, min-tokens can change the outcome
        of the argmax operation in greedy sampling."""
        return False

    @staticmethod
    def add_request(
        params: SamplingParams, _: list[int] | None, output_tok_ids: list[int]
    ) -> tuple[int, Sequence[int], set[int]] | None:
        min_tokens = params.min_tokens
        if not min_tokens or len(output_tok_ids) >= min_tokens:
            return None
        return min_tokens, output_tok_ids, params.all_stop_token_ids

    def update_state(self, batch_update: BatchUpdate | None):
        needs_update = process_dict_updates(
            self.min_toks, batch_update, self.add_request
        )
        if self.min_toks:
            # Check for any requests that have attained their min tokens.
            to_remove = tuple(
                index
                for index, (min_toks, out_tok_ids, _) in self.min_toks.items()
                if len(out_tok_ids) >= min_toks
            )
            if to_remove:
                needs_update = True
                for index in to_remove:
                    del self.min_toks[index]

        # Update tensors if needed.
        if needs_update:
            reqs: list[int] = []
            tok_ids: list[int] = []
            for req, (_, _, stop_tok_ids) in self.min_toks.items():
                reqs.extend([req] * len(stop_tok_ids))
                tok_ids.extend(stop_tok_ids)

            self.logits_slice = (
                self._device_tensor(reqs, torch.int32),
                self._device_tensor(tok_ids, torch.int32),
            )

    def _device_tensor(self, data: list, dtype: torch.dtype) -> torch.Tensor:
        return async_tensor_h2d(data, device=self.device, dtype=dtype)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if self.min_toks:
            # Inhibit EOS token for requests which have not reached min length
            logits.index_put_(self.logits_slice, self.neg_inf_tensor)
        return logits

    def apply_with_spec_decode(
        self,
        logits: torch.Tensor,
        num_draft_tokens: list[int],
    ) -> torch.Tensor:
        """Spec-decode version of apply().
        Priority: ``min_tokens`` > ``stop_token_ids`` / EOS.
        Example: ``num_draft_tokens = [2, 3, 1]``
          → ``logits`` shape ``[6, V]``, ``cumsum = [0, 2, 5, 6]``
          → request 0 owns rows 0‑1, request 1 rows 2‑4, request 2 row 5.
        """
        if not self.min_toks:
            return logits

        num_draft_arr = np.array(num_draft_tokens, dtype=np.int64)
        cumsum = np.concatenate([[0], np.cumsum(num_draft_arr)])

        entries = [
            (req_idx, min_tok, len(out_tok_ids), list(stop_tok_ids))
            for req_idx, (min_tok, out_tok_ids, stop_tok_ids) in self.min_toks.items()
            if stop_tok_ids
        ]

        if not entries:
            return logits

        all_rows: list[np.ndarray] = []  # row indices to mask
        all_toks: list[np.ndarray] = []  # stop-token ids at those rows

        for req_idx, min_tok, current_len, stop_toks in entries:
            remaining = min_tok - current_len
            # How many leading draft positions still need stop-token masking.
            n_mask = int(min(max(remaining, 0), num_draft_arr[req_idx]))

            if n_mask > 0:
                offset = cumsum[req_idx]
                row_indices = np.arange(offset, offset + n_mask, dtype=np.int64)
                n_stop = len(stop_toks)
                all_rows.append(np.repeat(row_indices, n_stop))
                all_toks.append(np.tile(stop_toks, n_mask))

        if all_rows:
            rows_arr = np.concatenate(all_rows)
            toks_arr = np.concatenate(all_toks)
            # (row_indices, token_indices) for index_put_ to set -inf.
            logits_slice = (
                async_tensor_h2d(rows_arr, device=self.device),
                async_tensor_h2d(toks_arr, device=self.device),
            )
            logits.index_put_(logits_slice, self.neg_inf_tensor)

        return logits


def process_dict_updates(
    req_entries: dict[int, T],
    batch_update: BatchUpdate | None,
    new_state: Callable[[SamplingParams, list[int] | None, list[int]], T | None],
) -> bool:
    """Utility function to update dict state for sparse LogitsProcessors."""

    if not batch_update:
        # Nothing to do.
        return False

    updated = False
    for index, params, prompt_tok_ids, output_tok_ids in batch_update.added:
        if (state := new_state(params, prompt_tok_ids, output_tok_ids)) is not None:
            req_entries[index] = state
            updated = True
        elif req_entries.pop(index, None) is not None:
            updated = True

    if req_entries:
        # Process removed requests.
        for index in batch_update.removed:
            if req_entries.pop(index, None):
                updated = True

        # Process moved requests, unidirectional (a->b) and
        # swapped (a<->b)
        for a_index, b_index, direct in batch_update.moved:
            a_entry = req_entries.pop(a_index, None)
            b_entry = req_entries.pop(b_index, None)
            if a_entry is not None:
                req_entries[b_index] = a_entry
                updated = True
            if b_entry is not None:
                updated = True
                if direct == MoveDirectionality.SWAP:
                    req_entries[a_index] = b_entry

    return updated
