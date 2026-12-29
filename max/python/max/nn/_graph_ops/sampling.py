# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Sampling graph ops: speculative-decoding acceptance and logit penalties."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from max.dtype import DType
from max.graph import (
    BufferType,
    DeviceRef,
    Dim,
    DimLike,
    TensorType,
    TensorValue,
    ops,
)
from max.graph.dim import StaticDim
from max.nn._graph_ops import (
    apply_packed_bitmask,
    apply_packed_bitmask_with_penalties,
    apply_penalties_to_logits,
    gumbel_argmax_from_pool_residual,
    gumbel_argmax_from_residual,
    keyed_uniform,
    topk_fused_sampling,
    topk_fused_sampling_with_dist,
    topk_topp_masked_probs,
)
from max.nn._request_pools import PoolRows

logger = logging.getLogger("max.pipelines")

# Constant for masking invalid tokens in logits.
# Using -10000 to match the existing sampling code pattern.
_MASKED_LOGIT_VALUE = -10000.0

_GREEDY_TEMPERATURE_EPS = 1e-5

# SplitMix64's golden gamma: spreads consecutive integers into
# well-separated uint64 seeds (odd, so multiplication is bijective mod
# 2**64).
_SEED_GOLDEN_GAMMA = 0x9E3779B97F4A7C15

# SplitMix64's first mixing constant, reused here purely as a domain tag for
# the residual-recovery stream so a recovery draw can never share a key with a
# draft-proposal draw that happens to sit at the same index.
_SEED_DOMAIN_RECOVERY = 0xBF58476D1CE4E5B9

# SplitMix64's second mixing constant, the same kind of domain tag for the
# sampled verdict's implicit RNG stream: without it, the stream is keyed on
# the bare per-execute seed, which is also the key a sampled draft proposal
# draws its own token with -- so row 0's accept coin is the very draw the
# proposal inverted. See the commit message for the derivation and impact.
_SEED_DOMAIN_VERDICT = 0x94D049BB133111EB

# MurmurHash3 fmix64's second constant, tagging the bonus-token draw. In
# sampled mode the bonus slot samples off the bare per-execute seed, which is
# also the key a sampled draft proposal's step 0 draws with -- so without a tag
# the committed bonus token and the very next proposal reselect the same
# quantile off two near-identical distributions, and adjacent tokens correlate.
_SEED_DOMAIN_BONUS = 0xC4CEB9FE1A85EC53

# xxHash64's second prime, tagging the accept coin. The coin used to come
# from the implicit graph-level stream, which ``set_seed`` keys off row 0
# alone, so one request's token count drove every co-resident request's
# accept decisions. An explicitly keyed draw needs its own domain.
_SEED_DOMAIN_COIN = 0xC2B2AE3D27D4EB4F

# MurmurHash3 fmix64's first constant, tagging the synthetic verdict's accept
# draws. Synthetic acceptance never reads the drafted token, so nothing here
# can invert against it the way the sampled verdict's coin did -- but keeping
# every keyed family on its own domain tag is cheap insurance against a future
# caller adding one.
_SEED_DOMAIN_SYNTHETIC = 0xFF51AFD7ED558CCD

_INDEX_GLUE_MAX_ELEMENTS = 4096
"""Static element ceiling above which the graph-side chains stay.

The tensors the folded ops replace whole-tensor chains over are
``batch``-sized or ``batch x drafts`` and hold a few dozen elements at
decode sizes, where each chain costs one launch floor per member. This is a
build-time gate only, and it applies where the size is known: the accept
path's own graphs carry ``batch_size`` and ``num_steps`` as symbolic dims, so
their element count is not, and a symbolic shape takes the fold by
construction -- the ops are one thread per row of the mask, so their cost
scales with that count either way. A static shape past the ceiling is a
caller this fold was not written for and keeps the chain.
"""


def mask_padded_tail(
    logits: TensorValue, vocab_size: int, unpadded_vocab_size: int | None
) -> TensorValue:
    """Sends the padding rows of a padded vocabulary to negative infinity.

    A head padded past its tokenizer has live weights in those rows, so a
    sampler could pick a token id no tokenizer decodes.
    """
    if unpadded_vocab_size is None or unpadded_vocab_size >= vocab_size:
        return logits
    device = logits.device
    # Two broadcast scalars rather than a materialized row: keeps a
    # vocab-sized fp32 constant out of the graph.
    keep = ops.broadcast_to(
        ops.constant(0.0, DType.float32, device=device), [unpadded_vocab_size]
    )
    drop = ops.broadcast_to(
        ops.constant(float("-inf"), DType.float32, device=device),
        [vocab_size - unpadded_vocab_size],
    )
    return logits + ops.cast(ops.concat([keep, drop]), logits.dtype)


@dataclass(frozen=True)
class LogitPenalties:
    """Presence/frequency penalties, one CSR row per logit row.

    Logit row ``i`` owns ``data[offsets[i]:offsets[i+1]]``, ``[token, count]``
    pairs counted over the tokens generated before that row's position. A
    negative token is padding.
    """

    data: TensorValue
    offsets: TensorValue
    frequency: TensorValue
    presence: TensorValue

    @staticmethod
    def input_types(device: DeviceRef) -> list[TensorType]:
        """Declares the four inputs, in the order :meth:`from_inputs` reads."""
        return [
            TensorType(DType.int32, ["penalty_entries", 2], device=device),
            TensorType(DType.uint32, ["penalty_offsets"], device=device),
            TensorType(DType.float32, ["penalty_rows"], device=device),
            TensorType(DType.float32, ["penalty_rows"], device=device),
        ]

    @classmethod
    def from_inputs(cls, values: Sequence[TensorValue]) -> LogitPenalties:
        """Binds the four values :meth:`input_types` declared."""
        data, offsets, frequency, presence = values
        return cls(data, offsets, frequency, presence)

    def apply(self, logits: TensorValue) -> TensorValue:
        """Returns 2-D ``logits`` with the penalties subtracted.

        Costs a copy of the logits; prefer :meth:`apply_with_bitmask` wherever
        a grammar mask is applied anyway.
        """
        rows = logits.shape[0]
        buffer = ops.buffer_create(
            BufferType(logits.dtype, logits.shape, logits.device)
        )
        ops.buffer_store(buffer, logits)
        apply_penalties_to_logits(
            buffer,
            self.data,
            self.offsets,
            frequency_penalty=ops.rebind(self.frequency, [rows]),
            presence_penalty=ops.rebind(self.presence, [rows]),
        )
        return ops.buffer_load(buffer)

    def apply_with_bitmask(
        self, logits: TensorValue, packed: TensorValue, fill_val: float
    ) -> TensorValue:
        """Masks ``logits`` and subtracts penalties from the tokens it keeps.

        Masks like ``apply_packed_bitmask``, applying the penalties in the
        mask's own pass.
        """
        return apply_packed_bitmask_with_penalties(
            logits,
            packed,
            fill_val,
            self.data,
            self.offsets,
            self.frequency,
            self.presence,
        )


def _seed_offset(index: int, domain: int = 0) -> int:
    """Returns the RNG-seed offset for ``index`` in the family tagged ``domain``.

    A request's per-execute seed is its base seed plus its generated-token
    count, so it advances by however many tokens the last iteration committed
    -- under speculation anywhere from 1 to ``num_speculative_tokens + 1``,
    rather than always 1. A family walking consecutive integers off that base
    therefore lands the next iteration's index ``i`` on the key this iteration
    used at ``i + c`` for a commit of ``c`` tokens, and a key reused against an
    adjacent position's near-identical distribution reselects the same
    quantile -- which, since an accepted draft token is a committed token,
    reaches the output as repetition.

    Spacing by the golden gamma makes such a collision require the token count
    to jump by a whole multiple of the gamma; ``domain`` separates families
    that would otherwise walk the same offsets off the same base. Any distinct
    seed draws from the same distribution, so this changes correlation between
    draws, never a marginal.
    """
    return (domain + index * _SEED_GOLDEN_GAMMA) % (1 << 64)


def _draft_step_seed(seed: TensorValue, step: int) -> TensorValue:
    """Returns the RNG seed a sampled draft proposal uses at ``step``."""
    if step == 0:
        return seed
    return seed + _seed_offset(step)


def _recovery_row_offset(row: int) -> int:
    """Returns the seed offset the residual-recovery stream uses for ``row``.

    The row term applies only to a batch sharing one seed. A per-row seed is
    already distinct per request, so its recovery key spends the domain tag
    alone -- this function at ``row=0``.
    """
    return _seed_offset(row, _SEED_DOMAIN_RECOVERY)


def _set_domain_seed(seed: TensorValue, domain: int) -> None:
    """Seeds the implicit-RNG ops of a batch-level draw under ``domain``.

    ``ops.random.set_seed`` keys one stream for the whole graph, so a rank-1
    per-row seed contributes only its row-0 value.
    """
    if seed.rank == 1:
        pad = ops.constant([0], dtype=seed.dtype, device=seed.device)
        scalar = ops.concat([seed, pad], axis=0)[0]
    else:
        scalar = seed
    ops.random.set_seed(scalar + domain)


def _multinomial(
    probs: TensorValue, residual_rand: TensorValue | None = None
) -> TensorValue:
    """Samples from a categorical distribution using the Gumbel-max trick."""
    if residual_rand is not None:
        eps = float(np.finfo(probs.dtype.to_numpy()).eps)
        clamped_uniform = ops.max(residual_rand, eps)
        q = -ops.log(clamped_uniform)
    else:
        eps = float(np.finfo(probs.dtype.to_numpy()).eps)
        uniform_rand_generated = ops.random.uniform(
            like=probs.type,
            range=(eps, 1.0 - eps),
        )
        q = -ops.log(uniform_rand_generated)

    divided = ops.div(probs, q)
    return ops.squeeze(ops.argmax(divided, axis=-1), axis=-1)


def repeat_per_draft_step(
    value: TensorValue, batch_dim: Dim, steps_dim: Dim
) -> TensorValue:
    """Flattens a per-request value to one entry per (request, position).

    Sampling params arrive per request, but draft verification evaluates one
    flattened row per position, so each param is repeated across a request's
    positions first.

    Args:
        value: Per-request values ``[batch]``.
        batch_dim: The batch dimension of the result.
        steps_dim: How many positions each request contributes.

    Returns:
        The repeated values, ``[batch * steps]``.
    """
    return ops.reshape(
        ops.broadcast_to(ops.unsqueeze(value, axis=-1), [batch_dim, steps_dim]),
        [batch_dim * steps_dim],
    )


def _gamma_iota(count: Dim, device: DeviceRef) -> TensorValue:
    """Returns ``[0, gamma, 2 * gamma, ...]``, ``count`` entries long."""
    return (
        ops.range(0, count, 1, out_dim=count, device=device, dtype=DType.uint64)
        * _SEED_GOLDEN_GAMMA
    )


def _is_shared_seed(seed: TensorValue) -> bool:
    """Whether ``seed`` is one key for the whole batch rather than one per row.

    A rank-1 ``[1]`` tensor is the graph-level
    :func:`~max.graph.ops.random.SeedType` input, not a batch of one.
    """
    return seed.rank == 0 or (seed.rank == 1 and seed.shape[0] == 1)


def _shared_scalar(seed: TensorValue) -> TensorValue:
    """Returns the single key a shared seed carries."""
    return seed[0] if seed.rank == 1 else seed


def _static_numel(value: TensorValue) -> int | None:
    """Returns ``value``'s element count, or None if a dim is not static."""
    total = 1
    for dim in value.shape:
        if not isinstance(dim, StaticDim):
            return None
        total *= dim.dim
    return total


def _first_rejected_index_fused(
    rejected: TensorValue, rows: DimLike = "batch_size"
) -> TensorValue:
    """Returns each row's first rejected position, in one launch."""
    return ops.custom(
        "sampler.first_rejected",
        device=rejected.device,
        values=[rejected],
        out_types=[
            TensorType(DType.int64, [Dim(rows), 1], device=rejected.device)
        ],
    )[0].tensor


def _accept_pair_fused(
    target_masked: TensorValue,
    dist: TensorValue,
    token_indices: TensorValue,
    coins: TensorValue,
) -> tuple[TensorValue, TensorValue]:
    """Returns the verdict's rejection mask and residual fallback, one launch."""
    bk_shape = [target_masked.shape[0], target_masked.shape[1]]
    results = ops.custom(
        "sampler.accept_pair",
        device=target_masked.device,
        values=[target_masked, dist, token_indices, coins],
        out_types=[
            TensorType(DType.bool, bk_shape, device=target_masked.device),
            TensorType(DType.int64, bk_shape, device=target_masked.device),
        ],
    )
    return results[0].tensor, results[1].tensor


def _accept_pair_pool(
    target_masked: TensorValue,
    proposal: PoolRows,
    token_indices: TensorValue,
    coins: TensorValue,
) -> tuple[TensorValue, TensorValue]:
    """:func:`_accept_pair_fused` over proposals kept in a pool.

    Each position reads its proposal in place, at the pool row ``proposal``
    names for it, ``[rows, steps]``. One that names a negative row has none
    and rejects, with a ``fallback`` of ``-1``.
    """
    bk_shape = [target_masked.shape[0], target_masked.shape[1]]
    results = ops.inplace_custom(
        "sampler.accept_pair_rows",
        device=target_masked.device,
        values=[
            proposal.pool,
            target_masked,
            proposal.rows,
            token_indices.cast(DType.int64),
            coins,
        ],
        out_types=[
            TensorType(DType.bool, bk_shape, device=target_masked.device),
            TensorType(DType.int64, bk_shape, device=target_masked.device),
        ],
    )
    return results[0].tensor, results[1].tensor


def _keyed_seed_rows(
    seed: TensorValue, rows: Dim, device: DeviceRef, domain: int
) -> TensorValue:
    """Returns one RNG key per row, in the family tagged ``domain``.

    A per-row seed already carries the request's own key in every entry, so
    the rows need nothing but the tag: adding the row index back would key the
    draw on the physical batch slot, which is exactly what the per-request key
    exists to remove. A shared seed has no per-request identity to spread the
    rows apart, so there the index is spent -- without it every row would draw
    the same token, since the sampling kernel's RNG counter no longer varies
    with the slot.
    """
    if _is_shared_seed(seed):
        return _shared_scalar(seed) + domain + _gamma_iota(rows, device)
    # The caller's seed input may carry a static or differently-named batch
    # dim; rebind so it unifies with everything else derived from ``rows``.
    return ops.rebind(seed, [rows]) + domain


def _keyed_step_seeds(
    seed: TensorValue,
    batch_size: Dim,
    num_steps: Dim,
    device: DeviceRef,
    domain: int,
) -> TensorValue:
    """Returns one RNG key per (request, position), in the ``domain`` family.

    Unlike :func:`_keyed_seed_rows` every position consumes a draw of its own,
    so the keys within a request must differ. A per-row seed spaces them by
    the position *within* the request -- an offset that travels with the
    request rather than with its slot -- while a shared seed spaces them by
    the flattened row, the only index it has.
    """
    flat_rows = batch_size * num_steps
    if _is_shared_seed(seed):
        return _shared_scalar(seed) + domain + _gamma_iota(flat_rows, device)
    per_row = repeat_per_draft_step(
        ops.rebind(seed, [batch_size]), batch_size, num_steps
    )
    step_offsets = ops.reshape(
        ops.broadcast_to(
            ops.unsqueeze(_gamma_iota(num_steps, device), axis=0),
            [batch_size, num_steps],
        ),
        [flat_rows],
    )
    return per_row + domain + step_offsets


def _bonus_seed_rows(
    seed: TensorValue, batch_size: Dim, device: DeviceRef
) -> TensorValue:
    """Returns the bonus-token seeds, one per request.

    The domain tag keeps the draw off the next proposal's key; the per-row
    keying keeps one request's bonus token out of another's stream.
    """
    return _keyed_seed_rows(seed, batch_size, device, _SEED_DOMAIN_BONUS)


def _coin_seed_rows(
    seed: TensorValue,
    batch_size: Dim,
    num_steps: Dim,
    device: DeviceRef,
) -> TensorValue:
    """Returns the accept-coin seeds, one per (request, draft position).

    :func:`_recovery_seed_rows` shares one noise row across a request's draft
    positions because at most one recovered token -- the first rejection -- is
    ever committed. Every position's coin is consumed, so each needs a key.
    Shaped per (request, position), the shape the verdict works in, so the
    coin draw does not have to reshape around it; :func:`_keyed_step_seeds`
    itself stays flat for the argmax verdict, which samples per flat row.
    """
    return ops.reshape(
        _keyed_step_seeds(
            seed, batch_size, num_steps, device, _SEED_DOMAIN_COIN
        ),
        [batch_size, num_steps],
    )


def _recovery_seed_rows(
    seed: TensorValue,
    batch_size: Dim,
    num_steps: Dim,
    device: DeviceRef,
) -> TensorValue:
    """Returns the residual-recovery seeds, one per (request, draft position).

    One noise row per request, shared by its draft positions, for ``num_steps``
    times less RNG. Sharing is sound because at most one recovered token per
    request (the first rejection) is ever committed.

    The domain tag is what keeps a row's recovery draw off its own proposal
    draws: both families hang off the same base, so untagged they would meet
    wherever the row index and the draft step agreed.
    """
    return repeat_per_draft_step(
        _keyed_seed_rows(seed, batch_size, device, _SEED_DOMAIN_RECOVERY),
        batch_size,
        num_steps,
    )


def _find_first_rejected(
    rejected: TensorValue,
    device: DeviceRef,
    rows: DimLike = "batch_size",
    *,
    fold_index_glue: bool = False,
) -> TensorValue:
    """Finds the index of the first True in each row of a boolean mask.

    A sentinel True is appended so that "all accepted" maps to
    ``num_steps`` rather than producing an undefined result.

    ``fold_index_glue`` opts the caller into answering in one launch, an
    opt-in only the K3 accept path sets; every other caller keeps the chain.
    """
    numel = _static_numel(rejected)
    if (
        fold_index_glue
        and device != DeviceRef.CPU()
        and rejected.rank == 2
        and (numel is None or numel <= _INDEX_GLUE_MAX_ELEMENTS)
    ):
        # One launch instead of the sentinel concat, int32 cast, descending
        # range, multiply and argmax this otherwise lowers to. The mask is
        # `[batch, drafts]` by construction, so a symbolic batch dim -- which is
        # what the accept graph carries -- is no reason to decline; the size
        # bound only applies where the count is static.
        return _first_rejected_index_fused(rejected, rows)
    with_sentinel = ops.rebind(
        ops.concat(
            [
                rejected,
                ops.broadcast_to(
                    ops.constant(True, dtype=DType.bool, device=device),
                    shape=[Dim(rows), 1],
                ),
            ],
            axis=1,
        ),
        shape=[Dim(rows), Dim("total_num_steps")],
    )
    int_mask = with_sentinel.cast(DType.int32)
    weights = ops.range(
        with_sentinel.shape[1],
        stop=0,
        step=-1,
        out_dim=with_sentinel.shape[1],
        dtype=DType.int64,
        device=device,
    )
    return ops.argmax(int_mask * weights, axis=-1)


def _reshape_target_logits(
    target_logits: TensorValue,
    rows: DimLike = "batch_size",
    steps: DimLike = "num_steps",
) -> TensorValue:
    """Reshapes flat target logits to [batch, num_steps+1, vocab]."""
    return ops.reshape(
        ops.rebind(
            target_logits,
            shape=[
                Dim(rows) * (Dim(steps) + 1),
                Dim("vocab_size"),
            ],
        ),
        shape=[Dim(rows), Dim(steps) + 1, Dim("vocab_size")],
    )


def _compute_target_tokens(
    draft_tokens: TensorValue,
    target_logits: TensorValue,
    token_bitmasks: TensorValue | None = None,
    rows: DimLike = "batch_size",
) -> tuple[TensorValue, TensorValue, DeviceRef]:
    """Computes target argmax tokens at draft and bonus positions.

    When ``token_bitmasks`` is provided, masked-out logits are filled with
    ``-inf`` before the argmax, so a grammar-invalid token can never win
    regardless of how negative the valid logits are (a finite fill value
    would not guarantee that).

    Returns ``(target_tokens_draft, bonus_tokens, device)``.
    """
    if draft_tokens.device != target_logits.device:
        raise ValueError(
            "Draft tokens and target logits must be on the same device"
        )
    device = draft_tokens.device
    steps = Dim(draft_tokens.shape[1])
    target_logits_3d = _reshape_target_logits(target_logits, rows, steps)
    if token_bitmasks is not None:
        bitmask_rebound = ops.rebind(
            token_bitmasks,
            shape=[
                Dim(rows),
                steps + 1,
                Dim("packed_vocab_size"),
            ],
        )
        target_logits_3d = apply_packed_bitmask(
            target_logits_3d, bitmask_rebound, fill_val=float("-inf")
        )
    all_target_tokens = ops.squeeze(
        ops.argmax(target_logits_3d, axis=-1), axis=-1
    )
    target_tokens_draft = all_target_tokens[:, :-1]
    bonus_tokens = all_target_tokens[:, -1:]
    return target_tokens_draft, bonus_tokens, device


def compute_synthetic_acceptance_base_rate(
    p_avg: float,
    n: int,
    tol: float = 1e-9,
) -> float:
    """Solves for the per-position base acceptance rate that matches a target mean.

    Under independent per-position Bernoulli acceptance with cascading
    rejection, the mean joint acceptance across ``n`` positions is
    ``sum_{i=1..n} base ** i / n``. This function binary-searches for
    the ``base`` that produces a mean of ``p_avg``.

    Args:
        p_avg: Desired mean acceptance rate in [0, 1].
        n: Number of speculative draft steps.
        tol: Binary search tolerance.

    Returns:
        The per-position base acceptance rate.
    """

    def _mean_joint_prob(a_0: float, n: int) -> float:
        total = 0.0
        for i in range(n):
            total += a_0 ** (i + 1)
        return total / n

    if p_avg <= 0.0:
        return 0.0
    if p_avg >= 1.0:
        return 1.0

    lo, hi = 0.0, 1.0
    while (hi - lo) > tol:
        mid = (lo + hi) / 2
        if _mean_joint_prob(mid, n) >= p_avg:
            hi = mid
        else:
            lo = mid
    return hi


def synthetic_acceptance_rates_for_length(
    acceptance_length: float, num_draft_steps: int
) -> list[float]:
    """Returns per-position acceptance rates whose mean accepted length is a target.

    Uses vLLM's minimum-variance schedule for ``synthetic_acceptance_length``:
    with ``d = acceptance_length - 1`` expected accepted drafts, the first
    ``floor(d)`` positions always accept, the next accepts with probability
    ``d - floor(d)``, and the rest reject. The accepted length counts the
    target's bonus token, so it lies in ``[1, num_draft_steps + 1]``.

    Each rate is conditional on every earlier position accepting, which is
    the form :func:`synthetic_acceptance_sampler` compares against. Under
    this schedule the conditional and unconditional rates coincide.

    Args:
        acceptance_length: Target mean accepted length, bonus token included.
        num_draft_steps: Number of speculative draft steps.

    Returns:
        One acceptance rate per draft position.

    Raises:
        ValueError: If ``acceptance_length`` is outside
            ``[1, num_draft_steps + 1]``.
    """
    if not 1.0 <= acceptance_length <= num_draft_steps + 1:
        raise ValueError(
            "synthetic acceptance length must be in"
            f" [1, {num_draft_steps + 1}], got {acceptance_length}"
        )
    accepted_drafts = acceptance_length - 1.0
    always_accepted = min(int(accepted_drafts), num_draft_steps)
    rates = [1.0] * always_accepted + [accepted_drafts - always_accepted]
    rates += [0.0] * (num_draft_steps - len(rates))
    return rates[:num_draft_steps]


def synthetic_acceptance_sampler(
    draft_tokens: TensorValue,
    target_logits: TensorValue,
    acceptance_rates: Sequence[float],
    seed: TensorValue,
    *,
    temperature: TensorValue | None = None,
    top_k: TensorValue | None = None,
    max_k: TensorValue | None = None,
    top_p: TensorValue | None = None,
    min_top_p: TensorValue | None = None,
    fold_index_glue: bool = False,
    rows: DimLike = "batch_size",
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """Synthetic sampler for speculative decoding benchmarking.

    Accepts draft position ``i`` with probability ``acceptance_rates[i]``,
    independent of the logits. Once a position is rejected all subsequent
    positions are also rejected. Accepted positions commit the draft token,
    so generated text is not a faithful speculative decode.

    With sampling params, recovered and bonus tokens are the draws of
    :func:`stochastic_acceptance_sampler`, whose position 0 uses the same
    kernel and seed as plain decoding: at rate 0 the output matches decoding
    without speculation. Without them, they are the target argmax.

    Args:
        draft_tokens: Draft token ids ``[batch, num_steps]``.
        target_logits: Verified target logits.
        acceptance_rates: Acceptance probability of each draft position,
            conditional on every earlier position accepting. A step that
            verifies fewer drafts reads the leading entries.
        seed: Per-execute seed tensor. Each accept draw is keyed by its
            row's seed and draft position, so a row gets the same verdict in
            any slice of the batch. A shared seed keys the rows by index.
        temperature: Per-row temperature used to scale logits before
            sampling. Set together with the other sampling params or
            not at all.
        top_k: Per-row number of top tokens to keep.
        max_k: Largest ``top_k`` in the batch, or ``-1`` when a row sets
            no limit.
        top_p: Per-row nucleus threshold.
        min_top_p: Smallest ``top_p`` across the batch, as a scalar for
            the kernel's scalar threshold.
        fold_index_glue: Whether to answer the per-step index glue in one
            launch, an opt-in only the K3 accept path sets; the default
            keeps the chain.
        rows: The batch dimension of the verdict, read off the draft tokens
            when left at its default.

    Returns ``(first_rejected_idx, recovered_tokens, bonus_tokens)``
    """
    if temperature is None:
        target_tokens_draft, bonus_tokens, device = _compute_target_tokens(
            draft_tokens, target_logits, rows=rows
        )
    else:
        assert top_k is not None
        assert max_k is not None
        assert top_p is not None
        assert min_top_p is not None
        device = draft_tokens.device
        _, target_tokens_draft, bonus_tokens = stochastic_acceptance_sampler(
            draft_tokens,
            target_logits,
            temperature=temperature,
            top_k=top_k,
            max_k=max_k,
            top_p=top_p,
            min_top_p=min_top_p,
            seed=seed,
            rows=rows,
        )

    # Each row draws from its own key, not from the graph stream, which reads
    # row 0's seed: a replica's slice can be empty, and its rows must not use
    # another request's key.
    batch_size, num_steps = draft_tokens.shape
    random_values = keyed_uniform(
        ops.reshape(
            _keyed_step_seeds(
                seed, batch_size, num_steps, device, _SEED_DOMAIN_SYNTHETIC
            ),
            [batch_size, num_steps],
        )
    )

    # Positions come from the draws' own shape, so the verify width stays
    # symbolic.
    positions = ops.cumsum(
        ops.constant(1, DType.int64, device=device).broadcast_to(
            draft_tokens.type.shape
        ),
        axis=1,
        exclusive=True,
    )
    position_rates = ops.gather(
        ops.constant(
            np.asarray(acceptance_rates, dtype=np.float32),
            DType.float32,
            device=device,
        ),
        positions,
        axis=0,
    )
    synthetic_rejected = random_values >= position_rates
    first_rejected_idx = ops.squeeze(
        _find_first_rejected(
            synthetic_rejected, device, rows, fold_index_glue=fold_index_glue
        ),
        axis=-1,
    )
    # Callers feed ``recovered`` back to the draft as the committed tokens.
    shape = [Dim(rows), Dim(draft_tokens.shape[1])]
    recovered = ops.where(
        ops.rebind(synthetic_rejected, shape),
        ops.rebind(target_tokens_draft, shape),
        ops.rebind(draft_tokens, shape).cast(target_tokens_draft.dtype),
    )
    return first_rejected_idx, recovered, bonus_tokens


def greedy_acceptance_sampler(
    draft_tokens: TensorValue,
    target_logits: TensorValue,
    token_bitmasks: TensorValue | None = None,
    *,
    fold_index_glue: bool = False,
    rows: DimLike = "batch_size",
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """Target-only rejection sampler for speculative decoding.

    Accepts a draft token only when it matches the argmax of the
    target logits.  Recovered tokens are the target argmax at every
    draft position; the bonus token is the argmax at the final (+1)
    position.

    When ``token_bitmasks`` is provided, grammar constraints mask the target
    logits (fill ``-inf``) before the argmax, so a grammar-invalid draft is
    always rejected and recovered and bonus tokens always satisfy
    structured-output constraints — same contract as the stochastic path.

    Returns ``(first_rejected_idx, recovered_tokens, bonus_tokens)``
    """
    target_tokens_draft, bonus_tokens, device = _compute_target_tokens(
        draft_tokens, target_logits, token_bitmasks, rows
    )

    shape = [Dim(rows), Dim(draft_tokens.shape[1])]
    draft_tokens_rb = ops.rebind(draft_tokens, shape)
    rejected = ops.not_equal(
        draft_tokens_rb,
        ops.rebind(target_tokens_draft, shape),
    )

    first_rejected_idx = ops.squeeze(
        _find_first_rejected(
            rejected, device, rows, fold_index_glue=fold_index_glue
        ),
        axis=-1,
    )

    return first_rejected_idx, target_tokens_draft, bonus_tokens


@dataclass(frozen=True)
class TargetSelection:
    """Token IDs and a boolean selection mask, both ``[rows, steps + 1]``.

    The token IDs are int64, like the draft tokens.
    """

    tokens: TensorValue
    mask: TensorValue


@runtime_checkable
class TargetSelector(Protocol):
    """Optional capability of a watermark that chooses before verification."""

    def select_targets(
        self,
        logits: TensorValue,
        drafts: TensorValue,
        verify_lengths: TensorValue,
        *,
        temperature: TensorValue,
        top_k: TensorValue,
        top_p: TensorValue,
    ) -> TargetSelection:
        """Selects targets from masked logits without advancing persistent state.

        Position j assumes drafts before j were accepted. The profile masks
        inactive rows and ineligible contexts. Only ``emit()`` sees which of
        these tentative choices survived verification.
        """
        ...


@dataclass(frozen=True)
class SampledStep:
    """One replica's sampled verdict and the distributions behind it.

    The target and proposal have shape ``[rows, steps, vocab]``, or the
    proposal is the pool rows that hold it, ``[rows, steps]``, a negative row
    holding none. A nonnegative entry in ``fallback`` replaces that proposal
    with a point mass at the given token. At positions at or beyond each
    row's ``verified`` count, the proposal is zero and ``fallback`` is
    ``-1``, so the residual is the full target distribution. The bonus
    distribution has shape ``[rows, vocab]``. These distributions are the
    ordinary sampler's.

    For a target selector, ``selected`` marks its choices on the committed
    path only, including the final token at ``accepted``. The selector commits
    state in ``emit()`` and returns ``next_tokens`` unchanged.
    """

    drafts: TensorValue
    verified: TensorValue
    accepted: TensorValue
    target: TensorValue
    proposal: TensorValue | PoolRows
    fallback: TensorValue
    bonus: TensorValue
    next_tokens: TensorValue
    seed: TensorValue
    selected: TensorValue | None = None


class AcceptanceWatermark(Protocol):
    """A text watermark's hooks into the acceptance of a sampled block."""

    def limits(
        self, top_k: TensorValue, drafts: TensorValue
    ) -> tuple[TensorValue, TensorValue]:
        """Returns per-row top-k and a boolean block-end mask shaped like drafts."""
        ...

    def emit(self, step: SampledStep) -> TensorValue:
        """Returns the token following each row's accepted prefix."""
        ...


class AcceptanceSampler:
    """Dispatches between greedy, synthetic, and stochastic acceptance.

    - ``synthetic_acceptance_rate`` set → synthetic (benchmarking) mode.
      The per-position acceptance probability is calibrated so that
      the mean joint acceptance across ``num_draft_steps`` matches
      the configured rate, via
      :func:`compute_synthetic_acceptance_base_rate`.
      ``synthetic_acceptance_schedule="minimum_variance"`` instead
      matches the same mean accepted length, ``1 + rate * num_draft_steps``,
      with vLLM's minimum-variance schedule, via
      :func:`synthetic_acceptance_rates_for_length`.
    - ``use_stochastic=True`` → stochastic rejection
      sampling. The caller must then pass per-row sampling params
      (``temperature``, ``top_k``, ``max_k``, ``top_p``, ``min_top_p``)
      at call time.
    - Otherwise → greedy (accept iff draft token == target argmax).

    Synthetic mode takes priority over stochastic when both are
    configured, but still samples with the stochastic params.

    ``relaxed_topk`` / ``relaxed_delta`` require ``draft_proposal="argmax"``;
    the relaxed rule assumes the drafted token is the draft's own argmax, so
    it does not carry over to a sampled proposal.

    ``fold_index_glue`` opts the accept path into answering its per-step
    index glue in one launch. It is an opt-in only the K3 accept path sets;
    the default keeps the whole-tensor op chains every other caller built
    before the fold existed.
    """

    def __init__(
        self,
        synthetic_acceptance_rate: float | None = None,
        num_draft_steps: int = 1,
        use_stochastic: bool = False,
        draft_proposal: Literal["argmax", "sampled"] = "argmax",
        vocab_size: int | None = None,
        relaxed_topk: int | None = None,
        relaxed_delta: float | None = None,
        fold_index_glue: bool = False,
        synthetic_acceptance_schedule: Literal[
            "geometric", "minimum_variance"
        ] = "geometric",
    ) -> None:
        self._num_draft_steps = num_draft_steps
        self._use_stochastic = use_stochastic
        self._draft_proposal = draft_proposal
        self._vocab_size = vocab_size
        self._fold_index_glue = fold_index_glue
        if draft_proposal == "sampled" and vocab_size is None:
            raise ValueError(
                "vocab_size is required when draft_proposal='sampled'"
            )
        if draft_proposal == "sampled" and (
            relaxed_topk is not None or relaxed_delta is not None
        ):
            raise ValueError(
                "relaxed acceptance requires draft_proposal='argmax': it"
                " accepts a draft token whenever the target ranks it near the"
                " top, which is only a sound approximation when that token is"
                " the draft's own argmax"
            )
        self._synthetic_rates: list[float] | None = None
        self._synthetic_acceptance_length: float | None = None
        self._relaxed_topk = relaxed_topk
        self._relaxed_delta = relaxed_delta

        if synthetic_acceptance_rate is not None and num_draft_steps > 0:
            self._synthetic_acceptance_length = (
                1.0 + synthetic_acceptance_rate * num_draft_steps
            )
            if synthetic_acceptance_schedule == "minimum_variance":
                self._synthetic_rates = synthetic_acceptance_rates_for_length(
                    self._synthetic_acceptance_length, num_draft_steps
                )
            else:
                base_rate = compute_synthetic_acceptance_base_rate(
                    synthetic_acceptance_rate,
                    num_draft_steps,
                )
                self._synthetic_rates = [base_rate] * num_draft_steps

        logger.info(
            "Speculative acceptance rule: %s (draft_proposal=%s, relaxed=%s)",
            self.acceptance_rule,
            self._draft_proposal,
            self._relaxed_topk is not None or self._relaxed_delta is not None,
        )

    @property
    def use_stochastic(self) -> bool:
        """Whether the sampler was built to verify stochastically.

        The acceptance mode an export records. A synthetic rate cannot
        combine with greedy acceptance, so ``False`` always means greedy.
        """
        return self._use_stochastic

    @property
    def acceptance_rule(self) -> Literal["synthetic", "stochastic", "greedy"]:
        """The rule :meth:`__call__` dispatches to, in its precedence order."""
        if self._synthetic_rates is not None:
            return "synthetic"
        if self._use_stochastic:
            return "stochastic"
        return "greedy"

    @property
    def synthetic_acceptance_length(self) -> float | None:
        """The mean accepted length the synthetic verdict targets, if any.

        The length counts the bonus token; ``None`` outside synthetic mode.
        An export records it so the engine can refuse to serve a
        benchmarking-only graph it was not told about.
        """
        return self._synthetic_acceptance_length

    @property
    def draft_proposal(self) -> Literal["argmax", "sampled"]:
        """How the draft chose its tokens, which its verdict's math reads."""
        return self._draft_proposal

    def __call__(
        self,
        draft_tokens: TensorValue,
        target_logits: TensorValue,
        *,
        seed: TensorValue | None = None,
        temperature: TensorValue | None = None,
        top_k: TensorValue | None = None,
        max_k: TensorValue | None = None,
        top_p: TensorValue | None = None,
        min_top_p: TensorValue | None = None,
        in_thinking_phase: TensorValue | None = None,
        token_bitmasks: TensorValue | None = None,
        draft_probs_full: TensorValue | PoolRows | None = None,
        penalties: LogitPenalties | None = None,
        rows: DimLike = "batch_size",
        verify_lengths: TensorValue | None = None,
        watermark: AcceptanceWatermark | None = None,
    ) -> tuple[TensorValue, TensorValue, TensorValue]:
        """Returns ``(first_rejected_idx, recovered_tokens, bonus_tokens)``.

        Args:
            draft_tokens: Draft token ids from the draft model.
            target_logits: Verified target logits.
            seed: Per-execute seed tensor. Required by the synthetic and
                stochastic paths; ignored by greedy. Rank-0, or a rank-1
                ``[batch_size]`` per-row seed tensor in either stochastic
                draft proposal, ``argmax`` or ``sampled`` -- every draw is
                then keyed off the row's own seed and its position within the
                request, never off a co-resident's seed or the row's batch
                slot. A rank-1 ``[1]`` tensor is the graph-level
                :func:`~max.graph.ops.random.SeedType` input and keeps its
                shared-seed (scalar) semantics, where the rows have no
                per-request key and are spread by batch index instead.
            temperature: Per-row temperature used to scale logits before
                sampling. Required when the sampler was built with
                ``use_stochastic=True`` and synthetic mode is off;
                optional in synthetic mode, ignored in greedy mode.
            top_k: Per-row number of top tokens to keep.
            max_k: Largest ``top_k`` in the batch, or ``-1`` when a row
                sets no limit.
            top_p: Per-row nucleus threshold.
            min_top_p: Smallest ``top_p`` across the batch, as a scalar
                for the kernel's scalar threshold.
            in_thinking_phase: Optional ``[batch_size]`` bool tensor
                marking rows currently inside a ``<think>...</think>``
                span. Required when the sampler was built with
                ``relaxed_topk`` / ``relaxed_delta``; rows where this is
                True use the relaxed acceptance rule, others use the
                strict stochastic rule. Relaxed acceptance is available
                only under ``draft_proposal="argmax"``.
            token_bitmasks: Optional packed int32 grammar constraint bitmask
                ``[batch, num_steps+1, ceil(vocab_size/32)]``. Used in
                stochastic and greedy modes (not in synthetic mode); masked
                logits guarantee committed tokens satisfy the constraint.
            draft_probs_full: ``[batch, num_steps, vocab_size]`` distributions
                the draft sampled from, or the pool rows that hold them,
                ``[batch, num_steps]``. Required when the sampler was built
                with ``draft_proposal="sampled"``; forbidden otherwise.
            penalties: Presence/frequency penalties, one CSR row per row of
                ``target_logits``, subtracted before anything is sampled.
            rows: The name of the batch dimension, for a caller that verifies
                a slice of the batch.
            watermark: The replica's text watermark, for sampled proposals.
            verify_lengths: Each row's verified draft count ``[batch]``
                int32, in ``0..=num_steps`` (the sampled-proposal stochastic
                path only). Argmax-family callers mask the draft ids past
                ``k_r`` instead under a real verdict, so passing it there
                raises; a synthetic rate refuses the pair at config
                validation.
        """
        if watermark is not None and self.acceptance_rule != "stochastic":
            raise ValueError("a watermark requires stochastic acceptance")
        if verify_lengths is not None and self._draft_proposal != "sampled":
            raise ValueError(
                "verify_lengths needs draft_proposal='sampled': the"
                " argmax-family verdicts reject a masked draft id instead"
            )
        if verify_lengths is not None and self._synthetic_rates is not None:
            raise ValueError(
                "verify_lengths cannot be combined with"
                " synthetic_acceptance_rate: the synthetic verdict draws"
                " from the constructor's uniform step count, not each"
                " row's length"
            )
        if rows == "batch_size":
            # Read the batch off the inputs, so a pinned graph keeps its
            # static row count through the verdict.
            rows = draft_tokens.shape[0]
        if penalties is not None and (
            not self._use_stochastic
            or self._synthetic_rates is not None
            or token_bitmasks is None
        ):
            # Only the stochastic path's mask pass can carry them for free.
            target_logits = penalties.apply(target_logits)
            penalties = None
        if self._synthetic_rates is not None:
            assert seed is not None, "synthetic acceptance requires a seed"
            return synthetic_acceptance_sampler(
                draft_tokens,
                target_logits,
                acceptance_rates=self._synthetic_rates,
                seed=seed,
                temperature=temperature,
                top_k=top_k,
                max_k=max_k,
                top_p=top_p,
                min_top_p=min_top_p,
                fold_index_glue=self._fold_index_glue,
                rows=rows,
            )
        if self._use_stochastic:
            assert seed is not None, "stochastic acceptance requires a seed"
            assert temperature is not None
            assert top_k is not None
            assert max_k is not None
            assert top_p is not None
            assert min_top_p is not None
            return stochastic_acceptance_sampler(
                draft_tokens,
                target_logits,
                temperature=temperature,
                top_k=top_k,
                max_k=max_k,
                top_p=top_p,
                min_top_p=min_top_p,
                seed=seed,
                in_thinking_phase=in_thinking_phase,
                relaxed_topk=self._relaxed_topk,
                relaxed_delta=self._relaxed_delta,
                token_bitmasks=token_bitmasks,
                draft_proposal=self._draft_proposal,
                draft_probs_full=draft_probs_full,
                vocab_size=self._vocab_size,
                penalties=penalties,
                rows=rows,
                fold_index_glue=self._fold_index_glue,
                verify_lengths=verify_lengths,
                watermark=watermark,
            )
        return greedy_acceptance_sampler(
            draft_tokens,
            target_logits,
            token_bitmasks,
            fold_index_glue=self._fold_index_glue,
            rows=rows,
        )


def _sampled_draft_verdict(
    draft_verification_logits: TensorValue,
    token_indices: TensorValue,
    draft_probs_full: TensorValue | PoolRows,
    vocab_size: int,
    top_k: TensorValue,
    temperature: TensorValue,
    top_p: TensorValue,
    seed: TensorValue,
    batch_size: Dim,
    num_steps: Dim,
    device: DeviceRef,
    rows: DimLike = "batch_size",
    *,
    fold_index_glue: bool = False,
    verify_lengths: TensorValue | None = None,
) -> tuple[
    TensorValue, TensorValue, TensorValue, TensorValue | PoolRows, TensorValue
]:
    """Judges sampled draft proposals with the exact rejection-sampling test.

    Accepts each draft token with probability ``min(1, p_target / q_draft)``
    over the truncated target distribution and, on rejection, recovers from
    the residual ``max(0, p_target - q_draft)``.

    ``fold_index_glue`` opts the caller into answering the verdict's index
    glue in one launch, an opt-in only the K3 accept path sets; every other
    caller keeps the chain.

    With ``verify_lengths`` set, each row judges only its first ``k_r``
    positions: position ``k_r`` (when ``k_r < num_steps``) rejects and
    draws from the target's own distribution, because no draft was
    verified there.

    A proposal of :class:`~max.nn._request_pools.PoolRows` stays in its pool:
    the accept test and the residual read each position's row in place.

    Returns:
        The rejection mask (bool) and recovered token ids (int64), both
        ``[rows, num_steps]``, followed by the target and proposal used for
        recovery: float32 ``[rows, num_steps, vocab_size]`` each, or, for a
        pooled proposal, the pool rows that hold it, ``[rows, num_steps]``.
        The final value holds int64 fallback ids ``[rows * num_steps]``. A
        nonnegative id substitutes a one-hot proposal at that token. A value
        of ``-1`` uses the returned proposal unchanged.
    """
    bk_shape = [Dim(rows), Dim(num_steps)]
    bkv_shape: list[Dim] = [
        Dim(rows),
        Dim(num_steps),
        Dim(vocab_size),
    ]
    flat_rows = batch_size * num_steps
    logits_3d = ops.rebind(draft_verification_logits, bkv_shape)

    # The masked renormalized target distribution under the request's own
    # sampling params. The accept test and the residual below read this
    # one tensor, so they cannot disagree.
    target_masked = ops.reshape(
        topk_topp_masked_probs(
            ops.reshape(logits_3d, [flat_rows, vocab_size]),
            top_k=repeat_per_draft_step(top_k, batch_size, num_steps).cast(
                DType.int64
            ),
            temperature=repeat_per_draft_step(
                temperature, batch_size, num_steps
            ).cast(DType.float32),
            top_p=repeat_per_draft_step(top_p, batch_size, num_steps).cast(
                DType.float32
            ),
        ),
        bkv_shape,
    )
    # One key per (request, draft position), rather than the implicit stream
    # that ``set_seed`` keys off row 0 of the seed tensor alone.
    coins = keyed_uniform(_coin_seed_rows(seed, batch_size, num_steps, device))

    if isinstance(draft_probs_full, PoolRows):
        return _pooled_draft_verdict(
            draft_probs_full,
            target_masked,
            token_indices,
            coins,
            seed,
            batch_size,
            num_steps,
            device,
            bk_shape,
            verify_lengths,
        )
    dist = ops.rebind(draft_probs_full, bkv_shape)

    numel = _static_numel(token_indices)
    # A row masked past k_r needs the chain's step index, so it never fuses.
    if (
        verify_lengths is None
        and fold_index_glue
        and device != DeviceRef.CPU()
        and (numel is None or numel <= _INDEX_GLUE_MAX_ELEMENTS)
    ):
        # The two masses live at one vocabulary index each, so the gather, the
        # compare, the select and the reject test are one launch instead of
        # nine: the index tensor they shared was a `[rows, steps, 3]` stack of
        # two ranges and two broadcasts built only to feed them.
        rejected, fallback_ids = _accept_pair_fused(
            target_masked, dist, token_indices, coins
        )
        fallback = ops.reshape(fallback_ids, [flat_rows])
    else:
        batch_indices = ops.broadcast_to(
            ops.reshape(
                ops.range(
                    0,
                    batch_size,
                    1,
                    out_dim=Dim(rows),
                    device=device,
                    dtype=DType.int64,
                ),
                shape=[Dim(rows), 1],
            ),
            shape=[Dim(rows), Dim(num_steps)],
        )
        step_indices = ops.broadcast_to(
            ops.reshape(
                ops.range(
                    0,
                    num_steps,
                    1,
                    out_dim=Dim(num_steps),
                    device=device,
                    dtype=DType.int64,
                ),
                shape=[1, Dim(num_steps)],
            ),
            shape=[Dim(rows), Dim(num_steps)],
        )
        gather_indices = ops.stack(
            [batch_indices, step_indices, token_indices], axis=2
        )
        p_target = ops.gather_nd(target_masked, gather_indices)

        # The draft sampled its token out of this distribution, so the mass it
        # carries there is q. Zero means the scheduler had no distribution for
        # the row, and q = 1 degrades the test to typical acceptance. Reading q
        # from the same tensor the residual subtracts keeps the two consistent,
        # which is what rejection sampling needs.
        q_draft = ops.gather_nd(dist, gather_indices)
        has_dist = q_draft > ops.constant(0.0, DType.float32, device)
        q_eff = ops.where(
            has_dist, q_draft, ops.constant(1.0, DType.float32, device)
        )
        # ``coin >= min(1, p_target / q)`` without dividing, so a q that
        # underflows to 0 degrades toward reject rather than accept.
        rejected = (coins * q_eff) >= p_target
        fallback = ops.reshape(
            ops.where(
                has_dist,
                ops.constant(-1, DType.int64, device),
                token_indices,
            ),
            [flat_rows],
        )

        if verify_lengths is not None:
            # Past k_r no draft was verified: the slot rejects, and its empty
            # draft mass leaves the residual with the target's full mass.
            verified = step_indices < ops.cast(
                ops.unsqueeze(verify_lengths, axis=-1), DType.int64
            )
            rejected = ops.logical_or(rejected, ops.logical_not(verified))
            dist = ops.where(
                ops.unsqueeze(verified, axis=-1),
                dist,
                ops.constant(0.0, DType.float32, device),
            )
            # An unverified slot has no draft to remove, so its fallback
            # one-hot must not subtract the placeholder id from the target.
            fallback = ops.where(
                ops.reshape(verified, [flat_rows]),
                fallback,
                ops.constant(-1, DType.int64, device),
            )

    # Residual: max(masked target - proposal, 0), both already normalized.
    # A row without a distribution subtracts a one-hot of its drafted
    # token instead, which removes exactly the token the target just
    # rejected. Both the subtract and that per-row choice happen inside the
    # sampling pass, so the residual -- and the selected proposal mass that
    # fed it -- never occupy a [rows, vocab] buffer.
    seed_rows = _recovery_seed_rows(seed, batch_size, num_steps, device)
    recovered = ops.reshape(
        gumbel_argmax_from_residual(
            ops.reshape(target_masked, [flat_rows, vocab_size]),
            ops.reshape(dist, [flat_rows, vocab_size]),
            fallback=fallback,
            seed=seed_rows,
        ),
        bk_shape,
    )
    return rejected, recovered, target_masked, dist, fallback


def _pooled_draft_verdict(
    proposal: PoolRows,
    target_masked: TensorValue,
    token_indices: TensorValue,
    coins: TensorValue,
    seed: TensorValue,
    batch_size: Dim,
    num_steps: Dim,
    device: DeviceRef,
    bk_shape: list[Dim],
    verify_lengths: TensorValue | None,
) -> tuple[TensorValue, TensorValue, TensorValue, PoolRows, TensorValue]:
    """:func:`_sampled_draft_verdict` over proposals kept in a pool.

    A position with no proposal, which includes each past a row's ``k_r``,
    names a negative pool row. It rejects, and its residual is the target's
    full mass.
    """
    rows = proposal.rows.rebind(bk_shape)
    if verify_lengths is not None:
        positions = ops.range(
            0,
            num_steps,
            1,
            out_dim=Dim(num_steps),
            device=device,
            dtype=DType.int64,
        )
        verified = ops.unsqueeze(positions, 0) < ops.unsqueeze(
            verify_lengths.cast(DType.int64), -1
        )
        rows = ops.where(
            verified.rebind(bk_shape),
            rows,
            ops.constant(-1, DType.int64, device),
        )
    proposal = PoolRows(proposal.pool, rows)
    rejected, fallback = _accept_pair_pool(
        target_masked, proposal, token_indices, coins
    )
    flat_rows = batch_size * num_steps
    fallback = ops.reshape(fallback, [flat_rows])
    recovered = ops.reshape(
        gumbel_argmax_from_pool_residual(
            ops.reshape(target_masked, [flat_rows, target_masked.shape[2]]),
            proposal=PoolRows(proposal.pool, ops.reshape(rows, [flat_rows])),
            fallback=fallback,
            seed=_recovery_seed_rows(seed, batch_size, num_steps, device),
        ),
        bk_shape,
    )
    return rejected, recovered, target_masked, proposal, fallback


def _argmax_draft_verdict(
    target_logits_3d: TensorValue,
    token_indices: TensorValue,
    top_k: TensorValue,
    max_k: TensorValue,
    temperature: TensorValue,
    top_p: TensorValue,
    min_top_p: TensorValue,
    seed: TensorValue,
    device: DeviceRef,
    rows: DimLike = "batch_size",
    steps: DimLike = "num_steps",
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """Judges argmax draft proposals by matching a truncated target sample.

    Samples every position — the num_steps draft verification slots plus
    the final bonus slot — from the truncated target distribution in one
    fused call, and accepts a draft token iff it equals the sample drawn at
    its position; the sample is the recovered token otherwise.

    The committed token at each position is that sample whether or not the
    draft matched it, so the committed marginal is exactly the truncated
    target distribution regardless of how the draft proposed. The
    acceptance probability of a draft token is its truncated target
    probability.

    The bonus slot is folded into the same fused call so the flattened row
    count stays positive when a batch carries no draft tokens
    (num_steps == 0 during prefill).

    Returns:
        ``(rejected, recovered, bonus)``: rejection mask and recovered
        tokens ``[batch, num_steps]``, and the bonus token ``[batch, 1]``.
    """
    batch = Dim(rows)
    steps = Dim(steps)
    all_positions = steps + 1
    flat_all_rows = batch * all_positions

    flat_target_logits = ops.reshape(
        ops.rebind(
            target_logits_3d,
            shape=[batch, all_positions, Dim("vocab_size")],
        ),
        shape=[flat_all_rows, Dim("vocab_size")],
    )
    # Every position draws its own sample, so each needs a key of its own: two
    # positions sharing one would correlate their accept/reject decisions.
    # This verdict is the untagged family, the one a sampled draft proposal
    # also walks -- the two never co-occur, since the proposal mode picks
    # which verdict runs.
    row_seeds = _keyed_step_seeds(seed, batch, all_positions, device, 0)
    sampled_flat = topk_fused_sampling(
        logits=flat_target_logits,
        top_k=repeat_per_draft_step(top_k, batch, all_positions),
        max_k=max_k,
        temperature=repeat_per_draft_step(temperature, batch, all_positions),
        top_p=repeat_per_draft_step(top_p, batch, all_positions),
        min_top_p=min_top_p,
        seed=row_seeds,
    )
    sampled_positions = ops.reshape(sampled_flat, shape=[batch, all_positions])
    recovered = ops.rebind(
        sampled_positions[:, :-1],
        shape=[batch, steps],
    )
    bonus = sampled_positions[:, -1:]
    rejected = ops.not_equal(token_indices, recovered.cast(token_indices.dtype))
    return rejected, recovered, bonus


def _relaxed_thinking_verdict(
    draft_verification_logits: TensorValue,
    token_indices: TensorValue,
    relaxed_topk: int,
    relaxed_delta: float,
    recovered_dtype: DType,
) -> tuple[TensorValue, TensorValue]:
    """Judges drafts by target rank for rows inside a thinking region.

    Accepts a draft that appears among the target's top-N candidates whose
    probability is within ``relaxed_delta`` of the top-1 probability;
    recovery falls back to the target's top-1 argmax.

    This is only a sound approximation for argmax draft proposals: it reads
    nothing from the draft's distribution, so "the target also ranks it
    highly" implies the two models agree only when the drafted token is the
    draft's own most likely token. A sampled proposal can draw from the
    tail, where that inference breaks down.

    Worked example for one (batch, step) slot with vocab=6, N=3,
    delta=0.6, draft_token=2. ``probs`` below is the untempered
    softmax of the target's raw logits — *not* the truncated,
    temperature-scaled distribution the strict path samples from.

    .. code-block:: text

        probs[b, k] = [0.05, 0.10, 0.20, 0.50, 0.10, 0.05]

        ops.top_k(probs, k=3) →
          top_probs = [0.50, 0.20, 0.10]
          top_idx   = [   3,    2,    1]   ← vocab ids of the top 3

        top1_prob = 0.50
        threshold = 0.50 - 0.6 = -0.10   (any candidate qualifies)
        valid     = [T, T, T]

        draft_token = 2; matches = (top_idx == 2) & valid
                                 = [F, T, F] & [T, T, T]
                                 = [F, T, F]
        accepted = sum(matches) > 0  →  True   (draft is in top-3)

    Strict stochastic with the same logits would have accepted draft=2
    only with probability 0.20 (the rank-2 prob). Relaxed accepts
    deterministically because rank-2 is inside the top-N AND its prob
    0.20 ≥ threshold -0.10. If draft_token=4 instead: top_idx = [3, 2, 1]
    does not contain 4, so it is rejected. Vocab tokens outside the top-N
    are never relaxed-accepted regardless of delta.

    Returns:
        ``(rejected, recovered)``, both ``[batch, num_steps]``.
    """
    target_probs_relaxed = ops.softmax(
        ops.cast(draft_verification_logits, DType.float32)
    )
    top_probs, top_idx = ops.top_k(
        target_probs_relaxed, k=relaxed_topk, axis=-1
    )

    # Threshold = top1_prob - delta (broadcast over the N dim).
    top1_prob = top_probs[:, :, 0:1]  # [B, K, 1]
    threshold = top1_prob - float(relaxed_delta)
    valid = top_probs >= threshold  # [B, K, N] bool

    # Compare each top-N index against the draft token at that slot.
    draft_b = ops.unsqueeze(token_indices, axis=-1)  # [B, K, 1]
    matches = (
        top_idx.cast(DType.int64) == draft_b.cast(DType.int64)
    ) & valid  # [B, K, N] bool

    # No reduce-any in MAX graph ops; use sum>0 over the last axis.
    accepted = (
        ops.squeeze(ops.sum(matches.cast(DType.int32), axis=-1), axis=-1) > 0
    )  # [B, K] bool
    rejected = ops.logical_not(accepted)

    # Recovered fallback when relaxed rejects: target's top-1 argmax.
    recovered = ops.squeeze(
        top_idx[:, :, 0:1].cast(recovered_dtype), axis=-1
    )  # [B, K]
    return rejected, recovered


def _cpu_greedy_verdict(
    target_logits_3d: TensorValue,
    token_indices: TensorValue,
    rows: DimLike,
    recovered_dtype: DType,
    verify_lengths: TensorValue | None,
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """The greedy verdict for CPU runs, where no kernel answers argmax rows.

    With ``verify_lengths`` set, positions at or past each row's ``k_r``
    reject, the same mask the strict verdict applies.
    """
    device = token_indices.device
    num_steps = token_indices.shape[1]
    all_target_argmax = ops.squeeze(
        ops.argmax(target_logits_3d, axis=-1), axis=-1
    )
    target_argmax_draft = ops.rebind(
        all_target_argmax[:, :-1], [Dim(rows), Dim(num_steps)]
    )
    bonus_argmax = all_target_argmax[:, -1:]
    rejected = ops.not_equal(
        token_indices, target_argmax_draft.cast(token_indices.dtype)
    )
    if verify_lengths is not None:
        # The argmax verdict never saw the lengths, so greedy rows would
        # otherwise accept past k_r.
        step_indices = ops.broadcast_to(
            ops.reshape(
                ops.range(
                    0,
                    num_steps,
                    1,
                    out_dim=Dim(num_steps),
                    device=device,
                    dtype=DType.int64,
                ),
                shape=[1, Dim(num_steps)],
            ),
            shape=[Dim(rows), Dim(num_steps)],
        )
        past_length = step_indices >= ops.cast(
            ops.unsqueeze(verify_lengths, axis=-1), DType.int64
        )
        rejected = ops.logical_or(rejected, past_length)
    recovered = target_argmax_draft.cast(recovered_dtype)
    return rejected, recovered, bonus_argmax


def stochastic_acceptance_sampler(
    draft_tokens: TensorValue,
    target_logits: TensorValue,
    temperature: TensorValue,
    top_k: TensorValue,
    max_k: TensorValue,
    top_p: TensorValue,
    min_top_p: TensorValue,
    seed: TensorValue,
    in_thinking_phase: TensorValue | None = None,
    relaxed_topk: int | None = None,
    relaxed_delta: float | None = None,
    token_bitmasks: TensorValue | None = None,
    draft_proposal: Literal["argmax", "sampled"] = "argmax",
    draft_probs_full: TensorValue | PoolRows | None = None,
    vocab_size: int | None = None,
    penalties: LogitPenalties | None = None,
    rows: DimLike = "batch_size",
    *,
    fold_index_glue: bool = False,
    verify_lengths: TensorValue | None = None,
    watermark: AcceptanceWatermark | None = None,
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """Verifies speculative draft tokens against the target model.

    Speculative decoding is only lossless if every committed token is
    distributed exactly as if the target model had sampled it alone, under
    the request's own sampling params (temperature,
    ``top_k``/``top_p``/``min_top_p``). This graph enforces that invariant:
    it decides how many draft tokens to accept, replaces the first rejected
    position with a recovered token, and produces the bonus token that is
    committed when every draft was accepted.

    How acceptance is judged depends on how the draft chose its tokens,
    because the correct math differs:

    - ``draft_proposal="argmax"`` (the default): the draft proposed
      deterministically, so acceptance reduces to matching a sample drawn
      from the truncated target distribution. See
      :func:`_argmax_draft_verdict`.
    - ``draft_proposal="sampled"``: the draft sampled stochastically and
      ``draft_probs_full`` carries the distribution it drew from
      (``vocab_size`` required), enabling the classic ``min(1, p / q)``
      ratio test with residual recovery. See :func:`_sampled_draft_verdict`.

    Two per-row overlays deliberately trade the losslessness guarantee for
    other goals:

    - Relaxed thinking acceptance (``in_thinking_phase`` with
      ``relaxed_topk`` and ``relaxed_delta``) buys a higher acceptance rate
      inside ``<think>`` regions, where exact token identity matters less
      than throughput. It requires ``draft_proposal="argmax"`` and raises
      otherwise. See :func:`_relaxed_thinking_verdict`.
    - Rows with ~zero temperature use greedy verification: the draft is
      accepted iff it equals the target argmax, which is also the recovered
      and bonus token.

    When ``token_bitmasks`` is provided, grammar constraints mask the
    target logits before anything is sampled, so recovered and bonus tokens
    always satisfy structured-output constraints. ``penalties`` are
    subtracted from the target logits before sampling too, in the mask's
    pass when there is one.

    ``rows`` names the batch dimension of every per-row argument. A caller
    verifying one data-parallel replica's slice passes that replica's own
    name, so the slice is never asserted to equal the whole batch.

    ``fold_index_glue`` opts the caller into answering the per-step index
    glue in one launch, an opt-in only the K3 accept path sets; every other
    caller keeps the chain.

    ``verify_lengths`` caps each row's judged positions at its own ``k_r``
    (sampled proposals only); the argmax-family verdicts take masked draft
    ids instead, so passing it with ``draft_proposal="argmax"`` raises.

    A ``watermark`` can end a block at a token boundary and transform its
    final draw using the same distributions as the accept and recovery tests.

    Returns:
        Tuple of ``(first_rejected_idx, recovered_tokens, bonus_tokens)``:
        - first_rejected_idx: Index of first rejected draft position ``[batch]``
        - recovered_tokens: Tokens sampled from target distribution ``[batch, num_steps]``
        - bonus_tokens: Bonus token from final position ``[batch, 1]``
    """
    if draft_proposal == "sampled":
        if draft_probs_full is None or vocab_size is None:
            raise ValueError(
                "draft_probs_full and vocab_size are required when "
                "draft_proposal='sampled'"
            )
        if draft_tokens.device == DeviceRef.CPU():
            raise ValueError("draft_proposal='sampled' is GPU-only")
        if relaxed_topk is not None or relaxed_delta is not None:
            raise ValueError(
                "relaxed acceptance requires draft_proposal='argmax': it"
                " accepts a draft token whenever the target ranks it near the"
                " top, which is only a sound approximation when that token is"
                " the draft's own argmax"
            )
    elif draft_probs_full is not None:
        raise ValueError(
            "draft_probs_full must be None when draft_proposal='argmax'"
        )
    if verify_lengths is not None and draft_proposal != "sampled":
        raise ValueError(
            "verify_lengths needs draft_proposal='sampled': the"
            " argmax-family verdicts reject a masked draft id instead"
        )
    if watermark is not None:
        if draft_proposal != "sampled" or verify_lengths is None:
            raise ValueError(
                "a watermark needs draft_proposal='sampled' and verify_lengths"
            )
        top_k, end_block = watermark.limits(top_k, draft_tokens)

    if seed.rank == 1 and seed.shape[0] == 1:
        # A rank-1 ``[1]`` tensor is the graph-level :func:`SeedType` input —
        # ONE seed shared by the whole batch, whatever the batch size — not a
        # per-row seed tensor. Normalize to the scalar path; at batch size 1
        # the two interpretations coincide bit-for-bit.
        seed = seed[0]
    # Both verdicts key every draw per row, so a rank-1 seed reaches the draw
    # that consumes it. This stream is what remains for callers that still
    # reach the implicit RNG, and its domain tag keeps it off a proposal's key.
    _set_domain_seed(seed, _SEED_DOMAIN_VERDICT)

    device = draft_tokens.device

    is_greedy_row = temperature < _GREEDY_TEMPERATURE_EPS

    # On GPU both verdicts take greedy rows with top_k == 1, which the fused
    # sampling kernel and the masked-probs kernel answer with the row's first
    # argmax (the token ``ops.argmax`` picks: lowest index on ties, NaN never
    # wins) and without running their search. The sampled-proposal verdict
    # then accepts exactly a matching draft and recovers the argmax from the
    # residual, so for those rows both verdicts and the bonus already are the
    # greedy ones and no separate full-row argmax runs. Sampled rows keep
    # their own ``top_k`` and draw exactly as before.
    greedy_in_kernel = device != DeviceRef.CPU()
    if greedy_in_kernel:
        top_k = ops.where(
            is_greedy_row,
            ops.constant(1, top_k.dtype, device=top_k.device),
            top_k,
        )

    temperature = ops.max(temperature, 1e-6)

    # The logits keep the symbolic step dim even when the drafts are
    # declared at a fixed width, so only a pinned trace reads it off them.
    num_steps = (
        draft_tokens.shape[1]
        if isinstance(Dim(rows), StaticDim)
        else Dim("num_steps")
    )
    target_logits_3d = _reshape_target_logits(target_logits, rows, num_steps)

    # Apply grammar mask if provided
    if token_bitmasks is not None:
        # ``token_bitmasks`` is a packed int32 bitmask
        # ``[batch, num_steps+1, ceil(vocab/32)]``. Unpack and mask the logits
        # in one fused GPU pass instead of CPU-unpacking to a bool tensor.
        bitmask_rebound = ops.rebind(
            token_bitmasks,
            shape=[
                Dim(rows),
                Dim(num_steps) + 1,
                Dim("packed_vocab_size"),
            ],
        )
        # The fill is finite so a fully-masked row degrades to a uniform draw
        # instead of NaN; ``apply_packed_bitmask`` carries the model's own -inf
        # positions through it, so masking can only ever narrow the support.
        if penalties is not None:
            target_logits_3d = penalties.apply_with_bitmask(
                target_logits_3d, bitmask_rebound, _MASKED_LOGIT_VALUE
            )
        else:
            target_logits_3d = apply_packed_bitmask(
                target_logits_3d, bitmask_rebound, fill_val=_MASKED_LOGIT_VALUE
            )
    elif penalties is not None:
        target_logits_3d = ops.reshape(
            penalties.apply(target_logits), target_logits_3d.shape
        )

    selection = None
    if isinstance(watermark, TargetSelector):
        assert verify_lengths is not None
        selection = watermark.select_targets(
            target_logits_3d,
            draft_tokens,
            verify_lengths,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

    draft_verification_logits = target_logits_3d[:, :-1]

    batch_size = draft_tokens.shape[0]

    token_indices = ops.rebind(draft_tokens, [Dim(rows), Dim(num_steps)])

    sampled_bonus: TensorValue | None = None
    if draft_proposal == "sampled":
        assert draft_probs_full is not None
        assert vocab_size is not None
        rejected_strict, recovered_strict, target, proposal, fallback = (
            _sampled_draft_verdict(
                draft_verification_logits,
                token_indices,
                draft_probs_full,
                vocab_size,
                top_k,
                temperature,
                top_p,
                seed,
                batch_size,
                num_steps,
                device,
                rows,
                fold_index_glue=fold_index_glue,
                verify_lengths=verify_lengths,
            )
        )
    else:
        rejected_strict, recovered_strict, sampled_bonus = (
            _argmax_draft_verdict(
                target_logits_3d,
                token_indices,
                top_k,
                max_k,
                temperature,
                top_p,
                min_top_p,
                seed,
                device,
                rows,
                num_steps,
            )
        )

    bonus_argmax: TensorValue | None = None
    if greedy_in_kernel:
        rejected_greedy = rejected_strict
        recovered_greedy = recovered_strict
    else:
        (
            rejected_greedy,
            recovered_greedy,
            bonus_argmax,
        ) = _cpu_greedy_verdict(
            target_logits_3d,
            token_indices,
            rows,
            recovered_strict.dtype,
            verify_lengths,
        )

    use_relaxed = (
        in_thinking_phase is not None
        and relaxed_topk is not None
        and relaxed_delta is not None
    )

    if use_relaxed:
        assert in_thinking_phase is not None
        assert relaxed_topk is not None
        assert relaxed_delta is not None

        rejected_relaxed, recovered_relaxed = _relaxed_thinking_verdict(
            draft_verification_logits,
            token_indices,
            relaxed_topk,
            relaxed_delta,
            recovered_strict.dtype,
        )

        # Per-row select: rows in thinking use relaxed; others use strict.
        in_thinking_bk = ops.broadcast_to(
            ops.unsqueeze(in_thinking_phase, axis=-1),
            shape=[Dim(rows), Dim(num_steps)],
        )
        rejected = ops.where(in_thinking_bk, rejected_relaxed, rejected_strict)
        recovered_token_ids = ops.where(
            in_thinking_bk, recovered_relaxed, recovered_strict
        )
    else:
        rejected = rejected_strict
        recovered_token_ids = recovered_strict

    # With the greedy verdict from the kernel, only relaxed thinking rows can
    # differ from it.
    if not greedy_in_kernel or use_relaxed:
        is_greedy_bk = ops.broadcast_to(
            ops.unsqueeze(is_greedy_row, axis=-1),
            shape=[Dim(rows), Dim(num_steps)],
        )
        rejected = ops.where(is_greedy_bk, rejected_greedy, rejected)
        recovered_token_ids = ops.where(
            is_greedy_bk, recovered_greedy, recovered_token_ids
        )

    if selection is not None:
        assert verify_lengths is not None
        # A point target accepts exactly a matching draft. At the first
        # unverified position there is no draft, even if its placeholder
        # happens to match. Keep these overrides off the vocabulary axis.
        width = Dim(num_steps) + 1
        positions = ops.range(
            0, width, 1, out_dim=width, device=device, dtype=DType.int64
        )
        lengths = ops.unsqueeze(verify_lengths.cast(DType.int64), axis=1)
        sampled = ops.logical_and(ops.logical_not(is_greedy_row), top_k != 1)
        selected = ops.logical_and(
            selection.mask,
            ops.logical_and(
                ops.unsqueeze(sampled, axis=1), positions <= lengths
            ),
        )
        choices = selection.tokens[:, :-1].rebind(token_indices.shape)
        matches = ops.equal(choices, token_indices)
        verified = (positions[:-1] < lengths).rebind(rejected.shape)
        rejected = ops.where(
            selected[:, :-1].rebind(rejected.shape),
            ops.logical_not(ops.logical_and(verified, matches)),
            rejected,
        )

    if draft_proposal == "sampled":
        # Commit the draft token where accepted so ``recovered`` is the
        # emitted token per position: callers feed the whole vector back to
        # the draft model via ``eagle_prefill_shift_tokens``, and only the
        # first rejection is resampled -- accepted positions must keep their
        # draft token, not the residual sample computed for them.
        recovered_token_ids = ops.where(
            rejected,
            recovered_token_ids,
            token_indices.cast(recovered_token_ids.dtype),
        )

    if watermark is not None:
        # An accepted boundary becomes the last emitted token. Its recovered
        # slot already holds the draft. A rejected one keeps its recovery.
        rejected = ops.logical_or(rejected, end_block.rebind(rejected.shape))

    first_rejected_idx = ops.squeeze(
        _find_first_rejected(
            rejected, device, rows, fold_index_glue=fold_index_glue
        ),
        axis=-1,
    )

    if sampled_bonus is not None:
        bonus_token_tensor = ops.rebind(sampled_bonus, [Dim(rows), 1])
    else:
        # Sampled mode covers only the draft verification slots above, so
        # the bonus slot samples separately.
        bonus_logits = ops.rebind(
            target_logits_3d[:, -1],
            shape=[Dim(rows), Dim("vocab_size")],
        )
        # Tagged so the draw cannot share a key with the next sampled draft
        # proposal, whose step 0 uses the bare seed, and spaced by row so
        # co-resident requests do not share a quantile.
        seed_per_batch = _bonus_seed_rows(seed, batch_size, device)
        if watermark is not None:
            assert verify_lengths is not None and draft_probs_full is not None
            bonus_tokens, bonus_probs = topk_fused_sampling_with_dist(
                bonus_logits,
                top_k=top_k.cast(DType.int64).rebind([rows]),
                temperature=temperature.cast(DType.float32).rebind([rows]),
                top_p=top_p.cast(DType.float32).rebind([rows]),
                seed=seed_per_batch.rebind([rows]),
            )
            tokens = ops.concat(
                [recovered_token_ids, ops.unsqueeze(bonus_tokens, axis=1)],
                axis=1,
            )
            committed = None
            if selection is not None:
                # The residual of a rejected point target and its bonus
                # both have a single possible token.
                tokens = ops.where(selected, selection.tokens, tokens)
                committed = ops.logical_and(
                    selected,
                    positions <= ops.unsqueeze(first_rejected_idx, axis=1),
                )
            index = ops.unsqueeze(first_rejected_idx, axis=1)
            emitted = watermark.emit(
                SampledStep(
                    drafts=token_indices,
                    verified=verify_lengths,
                    accepted=first_rejected_idx,
                    target=target,
                    proposal=proposal,
                    fallback=fallback.reshape([rows, num_steps]),
                    bonus=bonus_probs,
                    next_tokens=ops.gather_nd(tokens, index, batch_dims=1),
                    seed=seed,
                    selected=committed,
                )
            )
            tokens = ops.scatter(
                tokens, ops.unsqueeze(emitted, axis=1), index, axis=1
            )
            return first_rejected_idx, tokens[:, :-1], tokens[:, -1:]
        bonus_token_tensor = topk_fused_sampling(
            logits=bonus_logits,
            top_k=top_k,
            max_k=max_k,
            temperature=temperature,
            top_p=top_p,
            min_top_p=min_top_p,
            seed=seed_per_batch,
        ).tensor
    if bonus_argmax is not None:
        is_greedy_b = ops.broadcast_to(
            ops.unsqueeze(is_greedy_row, axis=-1), shape=[Dim(rows), 1]
        )
        bonus_token_tensor = ops.where(
            is_greedy_b,
            ops.rebind(bonus_argmax, [Dim(rows), 1]).cast(
                bonus_token_tensor.dtype
            ),
            bonus_token_tensor,
        )

    return first_rejected_idx, recovered_token_ids, bonus_token_tensor
