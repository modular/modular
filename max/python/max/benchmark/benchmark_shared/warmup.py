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

"""Warmup population sampling for multi-turn benchmarks.

Provides size-biased session selection to seed the server's KV cache before
the measured benchmark window, avoiding cold-start bias in steady-state metrics.

When inter-turn delays are configured, session selection is weighted by total
think time (sum of inter-turn delays) and the starting turn within each session
is sampled proportional to its delay.  This matches the ergodic steady state:
a session is ``delay_k / sum(delays)`` likely to be sleeping through turn k,
and the resulting initial firing rate equals the steady-state rate N/E[D] rather
than the burst rate N*E[1/D] produced by uniform turn selection.

The delay-only model assumes a session spends all of its cycle time *sleeping*
between turns. When the time spent *generating* a response is non-negligible
(long outputs and/or high time-per-output-token), that assumption under-weights
long-generation turns. Supplying estimated TTFT/TPOT switches the weighting to
total *occupancy* ``R_k + D_k`` (generation time ``R_k = ttft + tpot *
output_len_k`` plus inter-turn sleep ``D_k``), so the true steady-state fraction
``(R_k + D_k) / sum(R_j + D_j)`` is used instead of ``D_k / sum(D_j)``. With
zero estimates the occupancy weight reduces exactly to ``D_k``.
"""

from __future__ import annotations

import dataclasses
import heapq
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from max.benchmark.benchmark_shared.datasets import (
    ChatSession,
    IndexedChatSession,
)
from max.benchmark.benchmark_shared.seeds import Seeds, Stream

logger = logging.getLogger(__name__)


def _prefix_occupancy_ms(
    s: ChatSession, est_ttft_ms: float = 0.0, est_tpot_ms: float = 0.0
) -> np.ndarray:
    """Return the steady-state occupancy time (ms) at each valid prefix position.

    The occupancy at position ``k`` (``prefix_turns = k``) is the time a session
    spends in turn ``k``'s window of the renewal cycle: the generation time
    ``R_k = est_ttft_ms + est_tpot_ms * output_len_k`` plus the inter-turn sleep
    ``D_k``. Both ``output_len_k`` (the assistant ``num_tokens``) and ``D_k``
    (its ``delay_until_next_message``) come from the turn-``k`` assistant message
    at ``messages[2k-1]``.

    With ``est_ttft_ms == est_tpot_ms == 0`` this reduces to the inter-turn delay
    ``D_k`` (the historical delay-only weight).

    The returned array has length ``T-1`` where ``T = s.num_turns``.  Index
    ``k`` (0-based) corresponds to ``prefix_turns = k+1``: the session has
    completed ``k+1`` turns and is currently sleeping through the delay on
    the assistant message of turn ``k`` before sending turn ``k+1``.

    The phase-spread in ``chat_session_driver`` reads
    ``messages[prefix_turns * 2 - 1]``, which is exactly ``out[prefix_turns - 1]``
    here.  Zero or missing delays are stored as 0.0; single-turn sessions return
    an empty array.
    """
    T = s.num_turns
    if T <= 1:
        return np.zeros(0, dtype=np.float64)
    out = np.zeros(T - 1, dtype=np.float64)
    for k in range(1, T):  # prefix_turns = k → assistant msg at index 2k-1
        msg_idx = 2 * k - 1
        if msg_idx < len(s.messages):
            m = s.messages[msg_idx]
            d = m.delay_until_next_message
            delay = float(d) if d is not None and d > 0.0 else 0.0
            runtime = est_ttft_ms + est_tpot_ms * m.num_tokens
            out[k - 1] = delay + runtime
    return out


def _prefix_delays_ms(s: ChatSession) -> np.ndarray:
    """Inter-turn delay (ms) per valid prefix position.

    Equivalent to :func:`_prefix_occupancy_ms` with zero runtime estimates.
    """
    return _prefix_occupancy_ms(s)


def _session_lifetime_ms(
    s: ChatSession, est_ttft_ms: float = 0.0, est_tpot_ms: float = 0.0
) -> float:
    """Return how long a session stays open, first submit to last reply.

    A turn costs its generation time plus the delay before the next turn; the
    delay after the last turn never elapses inside the session. This is the
    ``W`` of Little's law ``L = rate * W``.

    Args:
        s: The session.
        est_ttft_ms: Estimated time to first token per turn, in milliseconds.
        est_tpot_ms: Estimated time per output token, in milliseconds.

    Returns:
        The lifetime in milliseconds.
    """
    total = 0.0
    turns = s.num_turns
    for k in range(turns):
        msg_idx = 2 * k + 1  # turn k's assistant message
        if msg_idx >= len(s.messages):
            break
        assistant = s.messages[msg_idx]
        total += est_ttft_ms + est_tpot_ms * assistant.num_tokens
        if k + 1 < turns:
            total += float(assistant.delay_until_next_message or 0.0)
    return total


@dataclass(frozen=True)
class WarmupPlan:
    """The warm-up population a run opens with, and the pool split it fits."""

    # Sessions to start mid-conversation; 0 for none.
    count: int
    # Sessions the measured window keeps at the head of the task list.
    main_pool_target: int
    # Candidates per warm-up slot; 0 or 1 means a uniform pick.
    oversample_factor: int


def _cap_flag(max_concurrent_conversations: int | None) -> str:
    """Name the flag that limited the sessions the run can hold in flight."""
    if max_concurrent_conversations is not None:
        return "--max-concurrent-conversations"
    return "--max-concurrency"


def _fit_warmup_pool(
    count: int,
    available: int,
    main_pool_target: int,
    oversample_factor: int,
    rate_note: str,
) -> WarmupPlan:
    """Return the plan that fits ``count`` warm-up sessions into the dataset.

    The pick gives up length bias before it gives up sessions: a smaller
    candidate pool first, and then, when the dataset has nothing to spare, the
    measured pool's tail. Those sessions start mid-conversation, so only their
    later turns are measured.

    Args:
        count: The warm-up count to fit; this never raises it.
        available: Sessions the dataset produced.
        main_pool_target: Sessions the measured window asked for.
        oversample_factor: Candidates per slot the run configured.
        rate_note: The rate and lifetime, worded for the log line.

    Returns:
        The plan to hand to :func:`pick_warmup_population`.
    """
    per_slot = max(1, oversample_factor)
    if count <= 0:
        return WarmupPlan(0, main_pool_target, per_slot)

    spare = max(0, available - main_pool_target)
    if count * per_slot <= spare:
        logger.info("Pre-warming %d sessions (%s).", count, rate_note)
        return WarmupPlan(count, main_pool_target, per_slot)

    affordable = spare // count
    if affordable >= 1:
        logger.info(
            "Pre-warming %d sessions (%s) from %d candidates per slot rather"
            " than %d: the dataset holds %d sessions beyond the %d it measures"
            " for. Add --max-concurrency to inflate it, for a length-biased"
            " pick.",
            count,
            rate_note,
            affordable,
            per_slot,
            spare,
            main_pool_target,
        )
        return WarmupPlan(count, main_pool_target, affordable)

    count = min(count, available)
    measured = max(0, min(main_pool_target, available) - count)
    logger.info(
        "Pre-warming %d sessions (%s) out of the measured pool: the dataset"
        " holds no sessions beyond the %d it measures for, so %d of them start"
        " mid-conversation with a uniform turn pick and the measured window"
        " keeps %d. Their later turns are measured turns either way. Add"
        " --max-concurrency to inflate the dataset and keep that pool whole.",
        count,
        rate_note,
        main_pool_target,
        count,
        measured,
    )
    return WarmupPlan(count, measured, 1)


def resolve_warmup_plan(
    *,
    warmup_count: int | None,
    request_rate: float,
    sessions: Sequence[ChatSession],
    max_concurrent_conversations: int | None,
    max_concurrency: int | None,
    main_pool_target: int,
    warmup_oversample_factor: int,
    est_ttft_ms: float = 0.0,
    est_tpot_ms: float = 0.0,
) -> WarmupPlan:
    """Return how many sessions to start mid-conversation, and the pool split.

    A pre-warmed session is not an arrival: it is one of the sessions a running
    server already holds open. A rate-paced run therefore opens with Little's
    law, ``ceil(request_rate * mean session lifetime)``, which is the
    population that rate holds. Sizing it from the conversation cap or the
    turn-concurrency limit instead opens the run at that limit's load, and the
    measured window drains from there instead of measuring the offered rate.

    An unpaced run holds as many sessions as its concurrency allows, so its cap
    is its population. A workload with no inter-turn delay and no runtime
    estimate has a zero lifetime and pre-warms nothing.

    Args:
        warmup_count: The explicit ``--warmup-count``, if the user set one.
        request_rate: Session arrivals per second; ``inf`` for unpaced load.
        sessions: The workload's sessions, an unbiased sample of arrivals.
        max_concurrent_conversations: The conversation cap, if any.
        max_concurrency: The in-flight turn cap, if any.
        main_pool_target: How many sessions the measured window asks for.
        warmup_oversample_factor: Candidates the warm-up pick draws from, per
            warm-up slot.
        est_ttft_ms: Estimated time to first token per turn, in milliseconds.
        est_tpot_ms: Estimated time per output token, in milliseconds.

    Returns:
        The plan to hand to :func:`pick_warmup_population`; ``count == 0``
        pre-warms nothing.
    """
    session_cap = (
        max_concurrent_conversations
        if max_concurrent_conversations is not None
        else max_concurrency
    )
    configured = WarmupPlan(0, main_pool_target, warmup_oversample_factor)

    if warmup_count is not None:
        if session_cap is not None and warmup_count > session_cap:
            logger.warning(
                "--warmup-count (%d) is more than the %d slots this run allows"
                " (%s), so only that many are ever in flight. Raise it to"
                " pre-warm the whole population.",
                warmup_count,
                session_cap,
                _cap_flag(max_concurrent_conversations),
            )
        logger.info("Pre-warming %d sessions (--warmup-count).", warmup_count)
        return dataclasses.replace(configured, count=warmup_count)

    if request_rate == float("inf"):
        return dataclasses.replace(configured, count=session_cap or 0)

    lifetime_s = (
        sum(_session_lifetime_ms(s, est_ttft_ms, est_tpot_ms) for s in sessions)
        / (1000.0 * len(sessions))
        if sessions
        else 0.0
    )
    count = math.ceil(request_rate * lifetime_s)
    if count == 0:
        logger.info(
            "Pre-warming no sessions: this workload has no inter-turn delay"
            " and no --warmup-delay-estimated-* runtime estimate, so its"
            " steady-state population is 0. Set --warmup-count to pre-warm"
            " anyway."
        )
        return configured

    rate_note = f"{request_rate:g} sessions/s x {lifetime_s:.1f} s mean session lifetime"
    if session_cap is not None and count > session_cap:
        logger.warning(
            "%s is %d slots in flight, more than the %d this run allows (%s):"
            " pre-warming %d. Raise it to serve the offered population.",
            rate_note,
            count,
            session_cap,
            _cap_flag(max_concurrent_conversations),
            session_cap,
        )
        count = session_cap

    return _fit_warmup_pool(
        count,
        len(sessions),
        main_pool_target,
        warmup_oversample_factor,
        rate_note,
    )


def warn_if_warmup_count_ignored(
    warmup_count: int | None, *, warmup_multiturn: bool, multi_turn: bool
) -> None:
    """Warn when ``--warmup-count`` is set but this run cannot honour it.

    Args:
        warmup_count: The explicit ``--warmup-count``, if the user set one.
        warmup_multiturn: Whether the run pre-warms multi-turn sessions.
        multi_turn: Whether the workload is multi-turn at all.
    """
    if warmup_count is None:
        return
    if not warmup_multiturn:
        logger.warning(
            "--warmup-count (%d) is ignored: --no-warmup-multiturn turns"
            " pre-warming off.",
            warmup_count,
        )
    elif not multi_turn:
        logger.warning(
            "--warmup-count (%d) is ignored: it applies to multi-turn"
            " workloads only, and this run is single-turn.",
            warmup_count,
        )


def _session_weights(
    sessions: Sequence[ChatSession],
    use_delay_bias: bool,
    est_ttft_ms: float = 0.0,
    est_tpot_ms: float = 0.0,
) -> np.ndarray:
    """Size-bias weight per session: total occupancy time or turn count.

    When ``use_delay_bias`` is set, the weight is the sum of per-position
    occupancy ``R_k + D_k`` (clamped to ``>= 1`` so zero-occupancy sessions still
    draw); with zero runtime estimates this is just the sum of inter-turn delays.
    Otherwise it is the turn count (clamped to ``>= 1``). The same weighting
    drives the pick and the logged ``target_mean`` / ``realized_mean``
    diagnostics so they stay directly comparable.
    """
    if use_delay_bias:
        occupancy_sums = np.array(
            [
                _prefix_occupancy_ms(s, est_ttft_ms, est_tpot_ms).sum()
                for s in sessions
            ],
            dtype=np.float64,
        )
        return np.maximum(occupancy_sums, 1.0)
    return np.array([max(1, s.num_turns) for s in sessions], dtype=np.float64)


def _nested_size_biased_pick(
    weights: np.ndarray,
    k: int,
    streams: Sequence[Stream],
) -> list[int]:
    """Pick ``k`` distinct indices into ``weights``, size-biased and nested.

    Slot ``j`` (from 1) takes the candidate with the smallest key
    ``u_i / weights[i]`` among the first ``ceil(j * n / k)`` candidates that
    no earlier slot took, where ``u_i`` is the first uniform draw of candidate
    ``i``'s own stream. This is sequential Poisson sampling, so a candidate is
    picked with probability close to ``min(1, k * weights[i] / sum(weights))``.

    With ``n = factor * k``, slot ``j`` sees the first ``factor * j``
    candidates whatever ``k`` is. So the picks for a smaller ``k`` are the
    first picks for any larger ``k``: a higher concurrency adds sessions to
    the warmup and does not replace any.
    """
    n = len(weights)
    keys = [
        float(stream.uniform()) / float(w)
        for stream, w in zip(streams, weights, strict=True)
    ]
    heap: list[tuple[float, int]] = []
    pushed = 0
    chosen: list[int] = []
    for slot in range(1, k + 1):
        visible = -(-slot * n // k)
        while pushed < visible:
            heapq.heappush(heap, (keys[pushed], pushed))
            pushed += 1
        chosen.append(heapq.heappop(heap)[1])
    return chosen


@dataclass
class _WarmupSamplingReport:
    """Statistics about a warmup pick, logged at the start of a run."""

    # Size of the warmup-candidate sub-pool. Equals ``factor * warmup_count``;
    # bigger pools leave more cap headroom.
    warmup_pool: int
    # Size of the unbiased main sub-pool — the actual benchmark sessions.
    # Untouched by the warmup pick so it preserves natural P(T).
    main_pool: int
    # Number of in-flight warmup slots (M) seeded at t=0.
    warmup_count: int
    # The configured ``warmup_oversample_factor`` for this run.
    factor: int
    # Closed-form size-biased mean: E[T_live] = sum(T**2)/sum(T).
    target_mean: float
    # Realized mean of the sampled warmup picks.
    realized_mean: float
    # Conservative stdev of ``realized_mean`` around ``target_mean``,
    # treating each pick as an independent length-biased draw:
    #   sb_var = sum(T**3)/sum(T) - target_mean**2
    #   stdev  = sqrt(sb_var / K)
    # Picks without replacement are negatively correlated, so the true
    # stdev is smaller. Used to report ``|realized - target|`` as
    # a unitless ratio in stdev units; under this conservative bound,
    # anything below ~1 is unambiguously noise.
    realized_mean_stdev: float
    # Candidates whose ideal proportional inclusion probability would exceed 1
    # (T_i > W/K). A no-replacement scheme picks these at most once, which
    # introduces a small residual bias relative to ``target_mean``.
    cap_count: int
    # ``main_pool_target + warmup_oversample_factor * warmup_count``.
    ideal_total: int
    # ``len(chat_sessions)``. If less than ``ideal_total``, both pools shrank.
    available_total: int
    # True when delay-sum weights were used for session selection and
    # delay-proportional sampling was used for prefix-turn assignment.
    # False means the original turn-count-based behaviour was used (no delays
    # configured or all delay sums are zero).
    delay_biased: bool = False
    # Unit label for target_mean / realized_mean in log output.
    weight_unit: str = "turns"


def pick_warmup_population(
    chat_sessions: Sequence[IndexedChatSession],
    warmup_count: int,
    *,
    warmup_multiturn: bool,
    warmup_oversample_factor: int,
    main_pool_target: int,
    seeds: Seeds,
    delay_biased: bool = False,
    est_ttft_ms: float = 0.0,
    est_tpot_ms: float = 0.0,
) -> tuple[list[IndexedChatSession], _WarmupSamplingReport | None]:
    """Build the runner's task list with warmup picks at the head.

    When ``warmup_multiturn=True`` and ``warmup_count > 0``, the leading
    ``main_pool_target`` sessions are the main benchmark sessions (untouched,
    preserves natural P(T)). The helper picks ``warmup_count`` warmup
    sessions from the ``factor * warmup_count`` candidates after them
    (clamped to what's available) and assigns each a ``prefix_turns`` value.

    The main pool, the picks and their start turns depend only on the
    sessions and ``seeds``, not on ``warmup_count``: a larger warmup
    count keeps every pick of a smaller one, with the same start turn.

    Delay biasing is opt-in via ``delay_biased`` and only takes effect
    when per-position occupancy is actually non-zero; otherwise selection
    falls back to turn-count weighting. Occupancy is ``R_k + D_k`` where
    ``R_k = est_ttft_ms + est_tpot_ms * output_len_k`` is the estimated
    generation time and ``D_k`` the inter-turn delay. With zero estimates
    occupancy is just the delay ``D_k`` (the historical behavior); with
    estimates set, a no-delay-but-long-generation workload still biases by
    generation time rather than falling back to turn count.

    **Session selection**: with delay bias, sessions are selected with
    probability proportional to their total occupancy (sum of
    ``R_k + D_k``); without it, proportional to turn count.
    For ``factor >= 2`` this is done via :func:`_nested_size_biased_pick`;
    for ``factor < 2`` the picks are uniform.

    **Starting-turn selection**: with delay bias, ``prefix_turns`` is
    sampled proportional to the occupancy at each candidate position — turns
    a session spends longer in (generating or sleeping) are more likely to
    be the one "in progress." This matches the ergodic steady state (a
    session is ``(R_k + D_k) / sum(R + D)`` likely to be in turn k) and
    eliminates the initial burst produced by uniform turn selection. Without
    delay bias, falls back to the original uniform draw over ``{0, …, T-1}``.

    Returns ``(reordered_sessions, report)``. Each session keeps its index,
    and a pick draws from ``seeds.warmup`` at that index. ``report`` is
    ``None`` only when warmup is off (``warmup_multiturn=False`` or
    ``warmup_count == 0``).
    """
    n_total = len(chat_sessions)
    warmup_count = max(0, warmup_count)
    main_pool_target = max(0, main_pool_target)

    if not warmup_multiturn or warmup_count == 0:
        return list(chat_sessions), None

    if n_total < warmup_count:
        raise ValueError(
            f"Dataset produced {n_total} sessions, but the warm-up needs at"
            f" least {warmup_count}: it picks them from the"
            f" {warmup_oversample_factor * warmup_count} candidates after the"
            f" {main_pool_target} measured sessions. Raise --num-chat-sessions"
            " or --max-concurrency, or lower --warmup-count."
        )

    # When the dataset under-produces, shrink both pools by the same
    # fraction so warmup doesn't absorb the whole shortfall. Truncating
    # biases the warmup pool down rather than the main pool.
    ideal_candidate_pool = warmup_oversample_factor * warmup_count
    ideal_total = main_pool_target + ideal_candidate_pool
    if n_total >= ideal_total:
        candidate_pool = ideal_candidate_pool
        main_count = main_pool_target
    else:
        shrink = n_total / ideal_total
        candidate_pool = int(ideal_candidate_pool * shrink)
        main_count = n_total - candidate_pool
    # factor=0 leaves candidate_pool=0; floor it so the picker has M slots.
    if candidate_pool < warmup_count:
        candidate_pool = warmup_count
        main_count = min(main_pool_target, n_total - candidate_pool)

    actual_warmup_count = min(warmup_count, candidate_pool)
    # The main pool comes first so that it does not shift when the
    # candidate pool grows with the warmup count.
    main_sessions = list(chat_sessions[:main_count])
    indexed_candidates = chat_sessions[main_count : main_count + candidate_pool]
    candidates = [c.session for c in indexed_candidates]
    # A candidate draws its pick key and start turn from its own stream, so
    # both stay the same when the warmup count, and with it the pool, grows.
    streams = [seeds.warmup(c.index).stream() for c in indexed_candidates]

    # Per-session occupancy arrays (one entry per valid prefix position) drive
    # the delay-biased starting-turn selection below. Occupancy is R_k + D_k;
    # with zero runtime estimates it is just the inter-turn delay D_k. Delay
    # bias is opt-in and only meaningful when some occupancy is present;
    # otherwise weight by turn count. The same weights drive the pick and
    # the logged diagnostics.
    all_prefix_occupancy = [
        _prefix_occupancy_ms(s, est_ttft_ms, est_tpot_ms) for s in candidates
    ]
    use_delay_bias = delay_biased and any(
        o.sum() > 0.0 for o in all_prefix_occupancy
    )
    runtime_estimated = est_ttft_ms > 0.0 or est_tpot_ms > 0.0
    candidate_weights = _session_weights(
        candidates, use_delay_bias, est_ttft_ms, est_tpot_ms
    )
    full_weights = _session_weights(
        [s.session for s in chat_sessions],
        use_delay_bias,
        est_ttft_ms,
        est_tpot_ms,
    )
    if not use_delay_bias:
        weight_unit = "turns"
    elif runtime_estimated:
        weight_unit = "occupancy-ms"
    else:
        weight_unit = "delay-ms"

    # Length-biased only when factor>=2 AND we have headroom to pick from.
    # Otherwise fall back to a plain uniform pick — at factor<2 we don't
    # have enough candidates above ``actual_warmup_count`` to do a
    # meaningful weighted draw, so the report's target/realized split tells
    # the user about the residual bias.
    use_length_bias = (
        warmup_oversample_factor >= 2 and candidate_pool > actual_warmup_count
    )
    warmup_idx = _nested_size_biased_pick(
        candidate_weights
        if use_length_bias
        else np.ones(len(candidates), dtype=np.float64),
        actual_warmup_count,
        streams,
    )

    warmup_sessions: list[IndexedChatSession] = []
    for i in warmup_idx:
        s = candidates[i]
        stream = streams[i]
        total_turns = max(1, s.num_turns)
        if total_turns <= 1:
            prefix_turns = 0
        elif use_delay_bias:
            occupancy = all_prefix_occupancy[i]
            occupancy_total = float(occupancy.sum())
            if occupancy_total > 0.0:
                # Sample prefix_turns ∝ (R_k + D_k): turns a session spends
                # longer in (generating or sleeping) are proportionally more
                # likely to be the one in progress.
                probs = occupancy / occupancy_total
                prefix_turns = int(stream.choice(total_turns - 1, p=probs)) + 1
            else:
                # This session has no occupancy; use uniform over {1, …, T-1}.
                prefix_turns = int(stream.randint(1, total_turns))
        else:
            prefix_turns = int(stream.randint(0, total_turns))
        warmup_sessions.append(
            IndexedChatSession(
                indexed_candidates[i].index,
                dataclasses.replace(s, prefix_turns=prefix_turns),
            )
        )

    # ``target_mean`` uses the *full* dataset so it reflects the whole workload,
    # not just the candidate slice; ``realized_mean`` uses the same weighting
    # over what was actually drawn, so the two are directly comparable.
    full_sum = float(full_weights.sum())
    target_mean = float((full_weights**2).sum() / full_sum)
    realized_mean = float(candidate_weights[warmup_idx].mean())

    # Per-draw stdev on ``realized_mean`` under a with-replacement bound.
    # Variance of a single size-biased pick is
    #   E[w^2 | size-bias] - sb_mean^2 = sum(w^3)/sum(w) - target_mean^2;
    # K independent picks scale Var by 1/K. Picks without replacement are
    # negatively correlated, so this overestimates — that's in the
    # safe direction: if ``|realized - target| / stdev`` is below ~1 even
    # under this conservative bound, it's unambiguously noise.
    sb_var = (full_weights**3).sum() / full_sum - target_mean**2
    sb_var = max(0.0, float(sb_var))
    realized_mean_stdev = float(np.sqrt(sb_var / max(1, actual_warmup_count)))

    cap_threshold = float(candidate_weights.sum()) / actual_warmup_count
    cap_count = int((candidate_weights > cap_threshold).sum())

    report = _WarmupSamplingReport(
        warmup_pool=candidate_pool,
        main_pool=len(main_sessions),
        warmup_count=actual_warmup_count,
        factor=warmup_oversample_factor,
        target_mean=target_mean,
        realized_mean=realized_mean,
        realized_mean_stdev=realized_mean_stdev,
        cap_count=cap_count,
        ideal_total=ideal_total,
        available_total=n_total,
        delay_biased=use_delay_bias,
        weight_unit=weight_unit,
    )
    return warmup_sessions + main_sessions, report


def log_warmup_sampling_report(report: _WarmupSamplingReport) -> None:
    """Emit the per-run [warmup-sampling] log + cap-triggered warning."""

    def _pct(value: float, ref: float) -> str:
        if ref == 0:
            return "n/a"
        return f"{100.0 * (value - ref) / ref:+.1f}%"

    if report.realized_mean_stdev > 0:
        stdev_ratio = (
            abs(report.realized_mean - report.target_mean)
            / report.realized_mean_stdev
        )
        stdev_str = f"{stdev_ratio:.2f} stdev from target"
    else:
        stdev_str = "stdev n/a"

    if not report.delay_biased:
        bias_mode = "turn-biased"
    elif report.weight_unit == "occupancy-ms":
        bias_mode = "occupancy-biased"
    else:
        bias_mode = "delay-biased"
    logger.info(
        "[warmup-sampling] warmup_pool=%d main_pool=%d M=%d factor=%d"
        " mode=%s\n"
        "  target mean (%s) from samples:                 %.2f\n"
        "  realized warmup mean (one draw):               %.2f  (%s, %s)\n"
        "  always-picked sessions (too long for pool):    %d / %d",
        report.warmup_pool,
        report.main_pool,
        report.warmup_count,
        report.factor,
        bias_mode,
        report.weight_unit,
        report.target_mean,
        report.realized_mean,
        _pct(report.realized_mean, report.target_mean),
        stdev_str,
        report.cap_count,
        report.warmup_pool,
    )

    if report.available_total < report.ideal_total and report.ideal_total > 0:
        deficit = report.ideal_total - report.available_total
        pct = 100.0 * deficit / report.ideal_total
        logger.warning(
            "Dataset under-produced for warmup: %d sessions short of ideal"
            " %d (%.1f%% deficit, available=%d). Shrunk both pools"
            " proportionally to warmup_pool=%d, main_pool=%d.",
            deficit,
            report.ideal_total,
            pct,
            report.available_total,
            report.warmup_pool,
            report.main_pool,
        )

    if report.cap_count > 0:
        logger.warning(
            "Could not warm up multi-turn sessions evenly: %d session(s) are too long for "
            "a candidate pool of %d, so they get picked every time and bias "
            "the warmup. Increase --warmup-oversample-factor (currently %d) "
            "to enlarge the pool.",
            report.cap_count,
            report.warmup_pool,
            report.factor,
        )
