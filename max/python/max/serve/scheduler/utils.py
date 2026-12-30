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

"""Helpers shared by the schedulers."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from typing import NamedTuple, TypeVar

from max.nn.kv_cache.metrics import (
    ConnectorLookupAnswer,
    ConnectorLookupDrop,
    dkv_tier_degraded,
)
from max.pipelines.context import TextContext
from max.pipelines.kv_cache import (
    JengaKVCacheManager,
    PagedKVCacheManagerInterface,
)
from max.pipelines.kv_cache.paged_kv_cache.jenga_block_manager import (
    _LeafOccupancy,
    _PoolOccupancy,
)
from max.pipelines.lib.vision_encoder_cache import (
    VideoEncoderMetrics,
    VisionEncoderMetrics,
)
from max.pipelines.modeling.types import (
    BatchType,
    CompletedBatchStats,
    RequestID,
    TextGenerationInputs,
)
from max.pipelines.speculative.utils import (
    _SpeculativeDecodingMetrics,
)
from max.serve.queue import MAXPullQueue, drain_queue
from max.serve.telemetry._log_context import batch_id_ctx
from max.serve.telemetry.metrics import METRICS
from max.support.human_readable_formatter import (
    to_human_readable_bytes,
    to_human_readable_latency,
)

from .config import TokenGenerationSchedulerConfig

logger = logging.getLogger("max.serve")

# Brackets the model-execute call with dispatch/completion lines. A dispatch
# with no matching completion means the scheduler is stuck inside that one
# call, rather than its loop not running at all. Off by default: two extra
# log lines per batch is unwanted outside an active investigation.
_TRACE_BATCH = os.getenv("MAX_SERVE_TRACE_BATCH", "0") == "1"


@contextmanager
def _trace_batch(
    role: str, inputs: TextGenerationInputs[TextContext]
) -> Generator[None]:
    """Brackets one model-execute call so a stall inside it is visible."""
    if not _TRACE_BATCH:
        yield
        return
    sizes = [len(batch) for batch in inputs.batches]
    dispatch_t0 = time.monotonic()
    logger.info(
        "Dispatching %s batch: %d replica(s), sizes=%s",
        role,
        len(inputs.batches),
        sizes,
    )
    try:
        yield
    except BaseException:
        # Close the bracket on the way out, so a raised execute is not
        # mistaken for one that never returned. Readers of these lines key
        # on a dispatch that stays unmatched, which only a hang produces.
        logger.info(
            "Failed %s batch: %d replica(s), sizes=%s, after %.1fms",
            role,
            len(inputs.batches),
            sizes,
            (time.monotonic() - dispatch_t0) * 1000,
        )
        raise
    logger.info(
        "Completed %s batch: %d replica(s), sizes=%s, took %.1fms",
        role,
        len(inputs.batches),
        sizes,
        (time.monotonic() - dispatch_t0) * 1000,
    )


def _to_human_readable_throughput(tps: float) -> str:
    if tps >= 1_000:
        return f"{tps / 1e3:.1f}K tok/s"
    return f"{tps:.1f} tok/s"


def _dp_token_occupancy_pct(
    per_rank_tokens: Sequence[int],
    num_replicas: int,
) -> float | None:
    """Mean/max of per-rank token sums as a percentage.

    Ranks step together, so the heaviest rank sets the step cost; mean/max
    is the fraction of that synchronized capacity doing useful work (100 =
    perfectly balanced; the floor is 100/DP-degree). Replicas missing from
    ``per_rank_tokens`` scheduled zero tokens. ``None`` when every rank sums
    to zero.
    """
    per_rank = list(per_rank_tokens)
    per_rank.extend([0] * (num_replicas - len(per_rank)))
    max_rank_tokens = max(per_rank, default=0)
    if max_rank_tokens == 0:
        return None
    return 100.0 * sum(per_rank) / (num_replicas * max_rank_tokens)


_Count = TypeVar("_Count", int, float)


def _moved(counts: Mapping[str, _Count]) -> Iterator[tuple[str, _Count]]:
    """The labeled counts that moved this window, skipping the zeros."""
    return ((label, count) for label, count in counts.items() if count)


def _samples(times_by_value: Mapping[int, int]) -> Iterator[int]:
    """Each histogram sample, as often as it occurred this window."""
    for value, times in times_by_value.items():
        for _ in range(times):
            yield value


def _format_spec_decode_clause(
    draft_tokens_generated: int,
    draft_tokens_accepted: int,
    avg_acceptance_length: float,
    max_acceptance_length: int,
    acceptance_rate_per_position: list[float],
) -> str:
    """Formats the "Draft Tokens: ..." log clause; empty when no drafts."""
    if draft_tokens_generated <= 0:
        return ""
    acceptance_rate = draft_tokens_accepted / draft_tokens_generated
    if acceptance_rate_per_position:
        pos_rates_str = ", ".join(
            f"p{i}={rate:.0%}"
            for i, rate in enumerate(acceptance_rate_per_position)
        )
        per_pos_str = f", Per-Pos: [{pos_rates_str}]"
    else:
        per_pos_str = ""
    # "Acceptance Len: <avg> / <max> toks" is parsed by
    # analyze_batch_logs.py, so only append after "toks". The parenthetical
    # names both conventions: <avg> counts accepted drafts per verify step,
    # while "acceptance length" elsewhere often includes the bonus token (one
    # per verification).
    return (
        f"Draft Tokens: {draft_tokens_accepted}/{draft_tokens_generated} "
        f"({acceptance_rate:.2%}) accepted, "
        f"Acceptance Len: {avg_acceptance_length:.2f} / "
        f"{max_acceptance_length} toks "
        f"(accepted drafts/step; {avg_acceptance_length + 1:.2f} toks/step "
        f"incl bonus)"
        f"{per_pos_str} | "
    )


def _format_kv_leaves(occupancy: Sequence[_PoolOccupancy]) -> str:
    """Formats every Jenga leaf, summed across replicas."""
    leaves = {
        leaf_id: _LeafOccupancy(
            *(
                sum(getattr(s.leaves[leaf_id], f.name) for s in occupancy)
                for f in fields(_LeafOccupancy)
            )
        )
        for leaf_id in occupancy[0].leaves
    }
    clauses = ", ".join(
        f"{leaf_id} {leaf.pressure_pct:.1f}% ({leaf.used} used, "
        f"{leaf.evictable} evictable, {leaf.empty} empty of {leaf.total}; "
        f"{leaf.used_huge_blocks} huge used, {leaf.evictable_huge_blocks} "
        f"evictable)"
        for leaf_id, leaf in leaves.items()
    )
    return f"KV leaves: {clauses} | "


def _format_leaf_dump(replica_idx: int, snapshot: _PoolOccupancy) -> str:
    leaves = " | ".join(
        f"{leaf_id}: {leaf.pressure_pct:.1f}% full, {leaf.used} used"
        f" / {leaf.evictable} evictable / {leaf.empty} empty of {leaf.total}"
        f" small blocks, {leaf.used_huge_blocks} huge blocks used /"
        f" {leaf.evictable_huge_blocks} evictable"
        for leaf_id, leaf in snapshot.leaves.items()
    )
    return (
        f"KV leaf occupancy, replica {replica_idx}: "
        f"{snapshot.empty_huge_blocks} empty huge blocks | {leaves}"
    )


def _publish_jenga_occupancy(occupancy: Sequence[_PoolOccupancy]) -> None:
    with METRICS.transaction():
        for replica_idx, snapshot in enumerate(occupancy):
            replica = str(replica_idx)
            for leaf_id, leaf in snapshot.leaves.items():
                for state, blocks in (
                    ("used", leaf.used),
                    ("evictable", leaf.evictable),
                    ("empty", leaf.empty),
                ):
                    METRICS.cache_jenga_small_blocks(
                        blocks, replica=replica, leaf=leaf_id, state=state
                    )
                for state, blocks in (
                    ("used", leaf.used_huge_blocks),
                    ("evictable", leaf.evictable_huge_blocks),
                ):
                    METRICS.cache_jenga_huge_blocks(
                        blocks, replica=replica, leaf=leaf_id, state=state
                    )
            METRICS.cache_jenga_huge_blocks(
                snapshot.empty_huge_blocks,
                replica=replica,
                leaf="none",
                state="empty",
            )


class _ScheduledBatch(NamedTuple):
    """Executor service time and returned counts for one scheduler step."""

    terminated_reqs: int
    execution_time_s: float
    output_tokens: int


@dataclass
class BatchMetrics:
    """Measurements published for a completed batch."""

    batch_type: BatchType
    batch_size: int
    max_batch_size: int
    terminated_reqs: int
    num_pending_reqs: int
    num_input_tokens: int
    max_batch_input_tokens: int
    num_context_tokens: int
    max_batch_total_tokens: int
    batch_creation_time_s: float
    batch_execution_time_s: float
    prompt_throughput: float
    generation_throughput: float
    total_preemption_count: int

    used_kv_pct: float
    total_kv_blocks: int
    # The fullest replica's `pressure_pct`, as a fraction.
    kv_pressure_pct: float
    cache_hit_rate: float
    cache_hit_tokens: int
    cache_miss_tokens: int
    device_blocks_served: int

    used_host_kv_pct: float
    total_host_kv_bytes: int
    h2d_bytes_copied: int
    d2h_bytes_copied: int
    disk_bytes_read: int
    disk_bytes_written: int
    inflight_disk_ops: int

    used_disk_kv_pct: float
    total_disk_kv_bytes: int

    draft_tokens_generated: int
    draft_tokens_accepted: int
    avg_acceptance_length: float
    max_acceptance_length: int
    acceptance_rate_per_position: list[float]

    nixl_read_latency_avg_ms: float
    nixl_write_latency_avg_ms: float
    rpc_acquire_latency_avg_ms: float
    rpc_read_latency_avg_ms: float
    nixl_read_gib_per_s: float = 0.0
    nixl_write_gib_per_s: float = 0.0

    # Slowest single dKV read in the window this batch sampled, which the
    # average beside it cannot show. See
    # KVCacheMetrics.nixl_read_latency_max_ms.
    nixl_read_latency_max_ms: float = 0.0

    # dKV external-tier health, summed across the per-replica connector
    # clients. The connected and total counts support a degraded alert when
    # connected is below total and a dead-tier alert when connected is zero,
    # and reconnect_attempts is a lifetime cumulative counter. All three are
    # levels or cumulative rather than per-batch deltas, so they publish as
    # gauges. Zero when no dKV tier is attached.
    dkv_connected_clients: int = 0
    dkv_total_clients: int = 0
    dkv_reconnect_attempts: int = 0

    # The dKV settle worker and the owner release halt. The depth, the oldest
    # job's age and the halt are levels that publish as gauges, and
    # settle_jobs_finished is a per-window delta that publishes as a counter.
    # See KVCacheMetrics for how each folds. Zero when no dKV tier is attached.
    dkv_settle_queue_depth: int = 0
    dkv_settle_queue_oldest_age_ms: float = 0.0
    dkv_settle_jobs_finished: int = 0
    dkv_owner_releases_halted: int = 0
    # Offloads a page-managed dKV share refused for capacity: a per-window
    # delta that publishes as a counter.
    dkv_offloads_capacity_refused: int = 0

    # Cache blocks dKV landed in device memory this batch, credited from
    # transfer accounting: a block behind a hole in the request's hash chain is
    # served and then dropped untransferred, and never reaches this count. The
    # landed side of the served-versus-landed gap, whose optimistic side is
    # cache_hit_external_tokens -- summed at admission, before any bytes move.
    # Zero when no dKV tier is attached.
    dkv_read_blocks: int = 0

    # Bytes dKV read into device memory this batch. Not recoverable from what
    # was reported before: nixl_read_gib_per_s divides by the transfer-time
    # total, the line and the log carry only the average, and the sample count
    # that bridges the two is published nowhere.
    dkv_read_bytes: int = 0

    # Cross-node pull this batch. Per-window deltas, reported even when every
    # one is zero while a tier is attached, the same way the health gauges
    # above are, so a rejected hint and a failed pull are readable rather than
    # absent. All zero does not prove no hint arrived: the connector counts no
    # hints_seen, and a hint naming only co-located sources, one whose run does
    # not align with the request, and one whose peers are all
    # failure-memo-suppressed all exit without touching any of these.
    dkv_peer_attaches: int = 0
    dkv_peer_attach_failures: int = 0
    dkv_peers_dropped: int = 0
    dkv_peer_loads: int = 0
    dkv_peer_load_failures: int = 0
    dkv_peer_transfer_failures: int = 0
    dkv_peer_metadata_refreshes: int = 0
    dkv_peer_metadata_refresh_failures: int = 0
    dkv_hints_rejected: int = 0
    dkv_hints_rejected_by_reason: dict[str, int] = field(default_factory=dict)
    dkv_hints_unused: int = 0
    dkv_hints_unused_by_reason: dict[str, int] = field(default_factory=dict)
    # Recency touches the dKV client dropped because a recent one covered
    # them. A per-window delta, 0 against an extension that predates it.
    dkv_touches_deduplicated: int = 0
    # Loads the dKV connector answered as misses because it was degraded or
    # a lease expired. Per-window deltas, published on the peer counters'
    # guard so a tier serving every load as a miss is visible.
    dkv_prepare_load_degraded: int = 0
    dkv_load_with_plan_degraded: int = 0
    dkv_load_with_plan_expired: int = 0
    # leases of lookups held past their deadline that the connector released,
    # and the blocks they had pinned
    dkv_expired_leases_released: int = 0
    dkv_expired_lease_keys_released: int = 0
    # Lookups a hinted peer served while the co-located dKV was down, which
    # read against the fail-opens show how much of an outage peers covered.
    dkv_peer_rounds_while_degraded: int = 0
    # What lost cache hints and short peer pulls cost, in blocks (CLIN-2219):
    # per-window counts published as counters on the same guard, 0 against an
    # extension that predates them.
    dkv_hints_received: int = 0
    dkv_hint_blocks_forgone_by_reason: dict[str, int] = field(
        default_factory=dict
    )
    dkv_own_run_blocks_short_of_hint: int = 0
    dkv_peer_blocks_short_of_hint: int = 0
    dkv_hint_blocks_unserved: int = 0
    # The overlapped hinted lookup (CLIN-2163): per-window counts published
    # as counters on the same guard, and the window's mean hinted lookup,
    # published as a histogram the way the rpc latencies are.
    dkv_own_runs_short_of_hint: int = 0
    dkv_split_loads: int = 0
    dkv_overlapped_peer_lookups: int = 0
    dkv_overlap_reads_moved_by_probe: int = 0
    dkv_overlap_blocks_moved_by_probe: int = 0
    dkv_own_runs_short_of_probe: int = 0
    dkv_own_run_blocks_short_of_probe: int = 0
    # The peer-load write-back (MODULAR_DKV_OFFLOAD_PEER_LOADS): per-window
    # counts published as counters on the same guard, and the mean hold
    # behind a write-back, published as a histogram under its own > 0 guard
    # like the hinted lookup's.
    dkv_peer_writeback_blocks: int = 0
    dkv_peer_writeback_blocks_evicted: int = 0
    dkv_peer_writeback_blocks_dropped: int = 0
    dkv_peer_writeback_hold_expired: int = 0
    dkv_peer_writeback_hold_avg_ms: float = 0.0
    dkv_peer_writeback_held_offloads: int = 0
    dkv_hinted_lookups: int = 0
    dkv_hinted_lookup_avg_ms: float = 0.0
    # The peer attach wait: per-window counts published as counters on the
    # same guard, and the window's mean wait, published as a histogram under
    # its own > 0 guard like the hinted lookup's.
    dkv_hinted_attach_waits: int = 0
    dkv_hinted_attach_wait_avg_ms: float = 0.0
    dkv_hinted_attach_wait_timeouts: int = 0
    # The dKV orphan queue: per-window outcome counts that publish as counters
    # and a depth level that publishes as a gauge, on the same guard. See
    # KVCacheMetrics for what each counts.
    dkv_orphan_cleanups_reissued: int = 0
    dkv_orphan_cleanups_abandoned: int = 0
    dkv_orphan_cleanups_dropped: int = 0
    dkv_orphan_cleanups_refused: int = 0
    dkv_orphan_cleanups_expired: int = 0
    dkv_orphan_queue_depth: int = 0

    # Per-call dKV client counters this batch, keyed by RPC or by connector
    # entry point. Published as labeled counters, so a dashboard derives the
    # per-call mean as time over calls. Empty when no dKV tier is attached.
    dkv_rpc_calls: dict[str, int] = field(default_factory=dict)
    dkv_rpc_time_ms: dict[str, float] = field(default_factory=dict)
    dkv_rpc_socket_wait_ms: dict[str, float] = field(default_factory=dict)
    dkv_lock_waits: dict[str, int] = field(default_factory=dict)
    dkv_lock_wait_ms: dict[str, float] = field(default_factory=dict)
    # Calls into each entry point and the wall time the scheduler thread spent
    # inside it, lock wait and any RPC included. Near zero for an entry that
    # returns at once, which is how the thread is shown to have stopped
    # waiting. Empty against an extension that predates them.
    dkv_blocked_calls: dict[str, int] = field(default_factory=dict)
    dkv_blocked_ms: dict[str, float] = field(default_factory=dict)

    # Loads a connector refused, from the tiered connector's host and disk
    # tiers or from dKV. Always 0 without either.
    connector_loads_refused: int = 0
    connector_offload_blocks_dropped: int = 0

    # Connector loads whose copy failed, counted by the cache manager for any
    # connector. Each is served by recomputing the request's prefix.
    connector_load_failures: int = 0
    # Device blocks the cache manager keeps out of use for good because a
    # connector gave up on a load whose copy may still write them. A level.
    connector_quarantined_blocks: int = 0

    # Connector lookup answers the Jenga block manager dropped, for any
    # connector. Empty, or 0, when none was dropped this window. See
    # ``KVCacheMetrics`` for what each counts.
    connector_lookup_drops: dict[
        tuple[ConnectorLookupDrop, ConnectorLookupAnswer, bool], int
    ] = field(default_factory=dict)
    connector_lookup_dropped_blocks: dict[
        tuple[ConnectorLookupDrop, bool], int
    ] = field(default_factory=dict)
    connector_lookup_shrink_depths: dict[int, int] = field(default_factory=dict)
    connector_lookup_shrink_cap_blocks: int = 0
    connector_lookup_reasks_per_request: dict[int, int] = field(
        default_factory=dict
    )
    connector_lookup_hand_backs_per_request: dict[int, int] = field(
        default_factory=dict
    )

    # How many of ``cache_hit_tokens`` the KV connector served. The remainder
    # came from the device prefix cache, which is how ``cache_hits`` splits per
    # ``tier``. Always 0 without a connector.
    cache_hit_external_tokens: int = 0

    # When True, ``batch_execution_time_s`` and the throughputs describe the
    # previously enqueued batch, so ``completed`` is reported instead.
    overlap_active: bool = False

    # The batch whose outputs were synchronized this iteration. ``None`` when
    # nothing completed, or when overlap is off and this record covers both.
    completed: CompletedBatchStats | None = None

    # Data-parallel balance of this batch's active-token load: mean/max of
    # per-rank active-token sums as a percentage (100 = perfectly balanced;
    # the floor is 100/DP-degree). ``None`` when data_parallel_degree == 1 or
    # the batch is empty. DP padding dummies are excluded so this reflects the
    # batch constructor's placement decisions, not the padded shapes.
    dp_active_token_occupancy_pct: float | None = None

    # Data-parallel balance of this batch's context-token (KV / attention)
    # load: mean/max of per-rank processed-length sums as a percentage. Same
    # convention as ``dp_active_token_occupancy_pct``; ``None`` when
    # data_parallel_degree == 1 or no rank has processed tokens yet (e.g. a
    # fresh prefill batch).
    dp_context_token_occupancy_pct: float | None = None

    # Raw numerator/denominator behind ``dp_active_token_occupancy_pct``:
    # total active tokens across replicas, and the synchronized step capacity
    # (DP-degree x the heaviest rank's active tokens). Emitted as counters so
    # token-weighted occupancy = sum(tokens) / sum(capacity) over any window.
    # Both 0 when data_parallel_degree == 1 or the batch is empty.
    dp_active_tokens: int = 0
    dp_step_capacity_tokens: int = 0

    # Device-to-device KV block copies across DP replicas (a prefix-cache hit
    # resident on another replica, materialized locally). Both 0 when
    # data_parallel_degree == 1 or no such copy happened this batch.
    cross_replica_blocks_copied: int = 0
    cross_replica_bytes_copied: int = 0

    # Per-request prefix cache coverage for requests admitted in this batch
    # (cached_prefix_length / prompt_length). Empty for non-CE batches and
    # for CE batches that admit no new requests (e.g. follow-up prefill
    # chunks of an already-admitted long prefill).
    per_request_prefix_coverage: list[float] = field(default_factory=list)

    # Number of requests newly admitted in this batch. Zero for TG batches
    # and for CE batches that contain only chunked-prefill continuations of
    # already-admitted requests. The cache-hit log clause and cumulative
    # hit/miss counters are gated on this being non-zero.
    num_new_admissions: int = 0

    # Per-iteration vision encoder statistics for multimodal models. None
    # when the batch did no vision encoding (text-only model, or a batch /
    # decode step with no images). The vision log clause and vision metrics
    # are gated on this being non-None.
    vision_metrics: VisionEncoderMetrics | None = None

    # Per-iteration video encoder statistics for multimodal models. None
    # when the batch did no video encoding. The video log clause and video
    # metrics are gated on this being non-None.
    video_metrics: VideoEncoderMetrics | None = None

    # Per-replica Jenga pool snapshots. Each scans its pool, so they are
    # taken only for batches that log. None otherwise, and for other caches.
    jenga_occupancy: list[_PoolOccupancy] | None = None

    @classmethod
    def create(
        cls,
        sch_config: TokenGenerationSchedulerConfig,
        inputs: TextGenerationInputs[TextContext],
        kv_cache: PagedKVCacheManagerInterface | None,
        batch_creation_time_s: float,
        batch_execution_time_s: float,
        num_pending_reqs: int,
        num_terminated_reqs: int,
        total_preemption_count: int,
        batch_spec_decode_metrics: _SpeculativeDecodingMetrics | None = None,
        batch_vision_metrics: VisionEncoderMetrics | None = None,
        batch_video_metrics: VideoEncoderMetrics | None = None,
        overlap_active: bool = False,
        completed_batch_stats: CompletedBatchStats | None = None,
        num_output_tokens: int | None = None,
    ) -> BatchMetrics:
        """Builds the measurements for a batch."""
        num_input_tokens = inputs.input_tokens
        batch_size = inputs.batch_size
        prompt_throughput = (
            num_input_tokens / batch_execution_time_s
            if batch_execution_time_s > 0.0
            else 0.0
        )
        if batch_execution_time_s <= 0.0:
            generation_throughput = 0.0
        elif num_output_tokens is not None:
            generation_throughput = num_output_tokens / batch_execution_time_s
        elif (
            batch_spec_decode_metrics is not None
            and batch_spec_decode_metrics.num_verifications > 0
        ):
            generation_throughput = (
                batch_spec_decode_metrics.output_tokens / batch_execution_time_s
            )
        else:
            generation_throughput = batch_size / batch_execution_time_s

        total_kv_blocks = 0
        used_kv_pct = 0.0
        kv_pressure_pct = 0.0
        device_blocks_served = 0
        used_host_kv_pct = 0.0
        total_host_kv_bytes = 0
        h2d_bytes_copied = 0
        d2h_bytes_copied = 0
        cross_replica_blocks_copied = 0
        cross_replica_bytes_copied = 0
        disk_bytes_read = 0
        disk_bytes_written = 0
        inflight_disk_ops = 0
        used_disk_kv_pct = 0.0
        total_disk_kv_bytes = 0
        nixl_read_latency_avg_ms = 0.0
        nixl_write_latency_avg_ms = 0.0
        rpc_acquire_latency_avg_ms = 0.0
        rpc_read_latency_avg_ms = 0.0
        nixl_read_gib_per_s = 0.0
        nixl_write_gib_per_s = 0.0
        nixl_read_latency_max_ms = 0.0
        dkv_connected_clients = 0
        dkv_total_clients = 0
        dkv_reconnect_attempts = 0
        dkv_settle_queue_depth = 0
        dkv_settle_queue_oldest_age_ms = 0.0
        dkv_settle_jobs_finished = 0
        dkv_owner_releases_halted = 0
        dkv_offloads_capacity_refused = 0
        dkv_read_blocks = 0
        dkv_read_bytes = 0
        dkv_peer_attaches = 0
        dkv_peer_attach_failures = 0
        dkv_peers_dropped = 0
        dkv_peer_loads = 0
        dkv_peer_load_failures = 0
        dkv_peer_transfer_failures = 0
        dkv_peer_metadata_refreshes = 0
        dkv_peer_metadata_refresh_failures = 0
        dkv_hints_rejected = 0
        dkv_hints_rejected_by_reason: dict[str, int] = {}
        dkv_hints_unused = 0
        dkv_hints_unused_by_reason: dict[str, int] = {}
        dkv_hints_received = 0
        dkv_hint_blocks_forgone_by_reason: dict[str, int] = {}
        dkv_touches_deduplicated = 0
        dkv_prepare_load_degraded = 0
        dkv_load_with_plan_degraded = 0
        dkv_load_with_plan_expired = 0
        dkv_expired_leases_released = 0
        dkv_expired_lease_keys_released = 0
        dkv_peer_rounds_while_degraded = 0
        dkv_own_runs_short_of_hint = 0
        dkv_own_run_blocks_short_of_hint = 0
        dkv_peer_blocks_short_of_hint = 0
        dkv_hint_blocks_unserved = 0
        dkv_split_loads = 0
        dkv_overlapped_peer_lookups = 0
        dkv_overlap_reads_moved_by_probe = 0
        dkv_overlap_blocks_moved_by_probe = 0
        dkv_own_runs_short_of_probe = 0
        dkv_own_run_blocks_short_of_probe = 0
        dkv_peer_writeback_blocks = 0
        dkv_peer_writeback_blocks_evicted = 0
        dkv_peer_writeback_blocks_dropped = 0
        dkv_peer_writeback_hold_expired = 0
        dkv_peer_writeback_hold_avg_ms = 0.0
        dkv_peer_writeback_held_offloads = 0
        dkv_hinted_lookups = 0
        dkv_hinted_lookup_avg_ms = 0.0
        dkv_hinted_attach_waits = 0
        dkv_hinted_attach_wait_avg_ms = 0.0
        dkv_hinted_attach_wait_timeouts = 0
        dkv_orphan_cleanups_reissued = 0
        dkv_orphan_cleanups_abandoned = 0
        dkv_orphan_cleanups_dropped = 0
        dkv_orphan_cleanups_refused = 0
        dkv_orphan_cleanups_expired = 0
        dkv_orphan_queue_depth = 0
        dkv_rpc_calls: dict[str, int] = {}
        dkv_rpc_time_ms: dict[str, float] = {}
        dkv_rpc_socket_wait_ms: dict[str, float] = {}
        dkv_lock_waits: dict[str, int] = {}
        dkv_lock_wait_ms: dict[str, float] = {}
        dkv_blocked_calls: dict[str, int] = {}
        dkv_blocked_ms: dict[str, float] = {}
        connector_loads_refused = 0
        connector_offload_blocks_dropped = 0
        connector_load_failures = 0
        connector_quarantined_blocks = 0
        connector_lookup_drops: dict[
            tuple[ConnectorLookupDrop, ConnectorLookupAnswer, bool], int
        ] = {}
        connector_lookup_dropped_blocks: dict[
            tuple[ConnectorLookupDrop, bool], int
        ] = {}
        connector_lookup_shrink_depths: dict[int, int] = {}
        connector_lookup_shrink_cap_blocks = 0
        connector_lookup_reasks_per_request: dict[int, int] = {}
        connector_lookup_hand_backs_per_request: dict[int, int] = {}
        num_replicas = sch_config.data_parallel_degree

        # Data-parallel balance, along two axes: active tokens (compute load
        # this step) and context tokens (KV / attention load), computed from
        # the per-replica sums frozen at batch construction. See
        # ``_dp_token_occupancy_pct`` for the mean/max convention. Alongside
        # the per-batch percentage, accumulate the raw numerator/denominator
        # (active tokens vs. synchronized step capacity) so a token-weighted
        # occupancy can be computed over any window from counter deltas.
        dp_active_token_occupancy_pct: float | None = None
        dp_context_token_occupancy_pct: float | None = None
        dp_active_tokens = 0
        dp_step_capacity_tokens = 0
        if num_replicas > 1:
            per_rank_active = list(inputs.per_replica_input_tokens)
            per_rank_active.extend([0] * (num_replicas - len(per_rank_active)))
            max_rank_active = max(per_rank_active, default=0)
            if max_rank_active > 0:
                dp_active_tokens = sum(per_rank_active)
                dp_step_capacity_tokens = num_replicas * max_rank_active
                dp_active_token_occupancy_pct = (
                    100.0 * dp_active_tokens / dp_step_capacity_tokens
                )
            dp_context_token_occupancy_pct = _dp_token_occupancy_pct(
                inputs.per_replica_context_tokens, num_replicas
            )

        if kv_cache is not None:
            # TODO SERVOPT-939: Add some sugar
            block_counts = [
                kv_cache.block_count(replica_idx)
                for replica_idx in range(num_replicas)
            ]
            total_kv_blocks = sum(bc.total for bc in block_counts)
            used_kv_blocks = sum(bc.used for bc in block_counts)
            assert total_kv_blocks > 0
            used_kv_pct = used_kv_blocks / total_kv_blocks

            kv_pressure_pct = (
                max(
                    kv_cache.pressure_pct(replica_idx)
                    for replica_idx in range(num_replicas)
                )
                / 100
            )

            # The host and disk tiers are one pool shared by every replica,
            # so they are read once rather than summed per replica.
            host_byte_count = kv_cache.host_byte_count()
            total_host_kv_bytes = host_byte_count.total

            metrics_agg = kv_cache.take_metrics_aggregated()

            if total_host_kv_bytes > 0:
                used_host_kv_bytes = host_byte_count.used
                used_host_kv_pct = used_host_kv_bytes / total_host_kv_bytes

            device_blocks_served = metrics_agg.device_blocks_served
            h2d_bytes_copied = metrics_agg.h2d_bytes_copied
            d2h_bytes_copied = metrics_agg.d2h_bytes_copied
            cross_replica_blocks_copied = (
                metrics_agg.cross_replica_blocks_copied
            )
            cross_replica_bytes_copied = metrics_agg.cross_replica_bytes_copied
            disk_bytes_written = metrics_agg.disk_bytes_written
            disk_bytes_read = metrics_agg.disk_bytes_read
            inflight_disk_ops = metrics_agg.inflight_disk_ops
            connector_loads_refused = metrics_agg.connector_loads_refused
            connector_offload_blocks_dropped = (
                metrics_agg.connector_offload_blocks_dropped
            )
            connector_load_failures = metrics_agg.connector_load_failures
            connector_quarantined_blocks = (
                metrics_agg.connector_quarantined_blocks
            )
            connector_lookup_drops = metrics_agg.connector_lookup_drops
            connector_lookup_dropped_blocks = (
                metrics_agg.connector_lookup_dropped_blocks
            )
            connector_lookup_shrink_depths = (
                metrics_agg.connector_lookup_shrink_depths
            )
            connector_lookup_shrink_cap_blocks = (
                metrics_agg.connector_lookup_shrink_cap_blocks
            )
            connector_lookup_reasks_per_request = (
                metrics_agg.connector_lookup_reasks_per_request
            )
            connector_lookup_hand_backs_per_request = (
                metrics_agg.connector_lookup_hand_backs_per_request
            )

            disk_byte_count = kv_cache.disk_byte_count()
            total_disk_kv_bytes = disk_byte_count.total
            if total_disk_kv_bytes > 0:
                used_disk_kv_bytes = disk_byte_count.used
                used_disk_kv_pct = used_disk_kv_bytes / total_disk_kv_bytes

            # dKV latency metrics: sum across replicas then average.
            nixl_read_latency_avg_ms = metrics_agg.nixl_read_latency_avg_ms
            nixl_write_latency_avg_ms = metrics_agg.nixl_write_latency_avg_ms
            rpc_acquire_latency_avg_ms = metrics_agg.rpc_acquire_latency_avg_ms
            rpc_read_latency_avg_ms = metrics_agg.rpc_read_latency_avg_ms
            nixl_read_gib_per_s = metrics_agg.nixl_read_gib_per_s
            nixl_write_gib_per_s = metrics_agg.nixl_write_gib_per_s
            nixl_read_latency_max_ms = metrics_agg.nixl_read_latency_max_ms

            # dKV external-tier health. The connector reports these live and
            # take_metrics_aggregated leaves them in place, unlike the per-window
            # deltas above; the snapshot carries their current level.
            dkv_connected_clients = metrics_agg.dkv_connected_clients
            dkv_total_clients = metrics_agg.dkv_total_clients
            dkv_reconnect_attempts = metrics_agg.dkv_reconnect_attempts
            # The settle worker's levels stay in place the same way, and its
            # finished count is a per-window delta take_metrics_aggregated
            # cleared.
            dkv_settle_queue_depth = metrics_agg.dkv_settle_queue_depth
            dkv_settle_queue_oldest_age_ms = (
                metrics_agg.dkv_settle_queue_oldest_age_ms
            )
            dkv_settle_jobs_finished = metrics_agg.dkv_settle_jobs_finished
            dkv_owner_releases_halted = metrics_agg.dkv_owner_releases_halted
            dkv_offloads_capacity_refused = (
                metrics_agg.dkv_offloads_capacity_refused
            )
            dkv_read_blocks = metrics_agg.nixl_read_blocks
            dkv_read_bytes = metrics_agg.nixl_read_bytes

            # Cross-node pull. Per-window deltas that take_metrics_aggregated
            # cleared as it read them into this snapshot.
            dkv_peer_attaches = metrics_agg.dkv_peer_attaches
            dkv_peer_attach_failures = metrics_agg.dkv_peer_attach_failures
            dkv_peers_dropped = metrics_agg.dkv_peers_dropped
            dkv_peer_loads = metrics_agg.dkv_peer_loads
            dkv_peer_load_failures = metrics_agg.dkv_peer_load_failures
            dkv_peer_transfer_failures = metrics_agg.dkv_peer_transfer_failures
            dkv_peer_metadata_refreshes = (
                metrics_agg.dkv_peer_metadata_refreshes
            )
            dkv_peer_metadata_refresh_failures = (
                metrics_agg.dkv_peer_metadata_refresh_failures
            )
            dkv_hints_rejected = metrics_agg.dkv_hints_rejected
            dkv_hints_rejected_by_reason = (
                metrics_agg.dkv_hints_rejected_by_reason
            )
            dkv_hints_unused = metrics_agg.dkv_hints_unused
            dkv_hints_unused_by_reason = metrics_agg.dkv_hints_unused_by_reason
            dkv_hints_received = metrics_agg.dkv_hints_received
            dkv_hint_blocks_forgone_by_reason = (
                metrics_agg.dkv_hint_blocks_forgone_by_reason
            )
            dkv_touches_deduplicated = metrics_agg.dkv_touches_deduplicated
            dkv_prepare_load_degraded = metrics_agg.dkv_prepare_load_degraded
            dkv_load_with_plan_degraded = (
                metrics_agg.dkv_load_with_plan_degraded
            )
            dkv_load_with_plan_expired = metrics_agg.dkv_load_with_plan_expired
            dkv_expired_leases_released = (
                metrics_agg.dkv_expired_leases_released
            )
            dkv_expired_lease_keys_released = (
                metrics_agg.dkv_expired_lease_keys_released
            )
            dkv_peer_rounds_while_degraded = (
                metrics_agg.dkv_peer_rounds_while_degraded
            )
            dkv_own_runs_short_of_hint = metrics_agg.dkv_own_runs_short_of_hint
            dkv_own_run_blocks_short_of_hint = (
                metrics_agg.dkv_own_run_blocks_short_of_hint
            )
            dkv_peer_blocks_short_of_hint = (
                metrics_agg.dkv_peer_blocks_short_of_hint
            )
            dkv_hint_blocks_unserved = metrics_agg.dkv_hint_blocks_unserved
            dkv_split_loads = metrics_agg.dkv_split_loads
            dkv_overlapped_peer_lookups = (
                metrics_agg.dkv_overlapped_peer_lookups
            )
            dkv_overlap_reads_moved_by_probe = (
                metrics_agg.dkv_overlap_reads_moved_by_probe
            )
            dkv_overlap_blocks_moved_by_probe = (
                metrics_agg.dkv_overlap_blocks_moved_by_probe
            )
            dkv_own_runs_short_of_probe = (
                metrics_agg.dkv_own_runs_short_of_probe
            )
            dkv_own_run_blocks_short_of_probe = (
                metrics_agg.dkv_own_run_blocks_short_of_probe
            )
            dkv_peer_writeback_blocks = metrics_agg.dkv_peer_writeback_blocks
            dkv_peer_writeback_blocks_evicted = (
                metrics_agg.dkv_peer_writeback_blocks_evicted
            )
            dkv_peer_writeback_blocks_dropped = (
                metrics_agg.dkv_peer_writeback_blocks_dropped
            )
            dkv_peer_writeback_hold_expired = (
                metrics_agg.dkv_peer_writeback_hold_expired
            )
            dkv_peer_writeback_hold_avg_ms = (
                metrics_agg.dkv_peer_writeback_hold_avg_ms
            )
            dkv_peer_writeback_held_offloads = (
                metrics_agg.dkv_peer_writeback_held_offloads
            )
            dkv_hinted_lookups = metrics_agg.dkv_hinted_lookups
            # Summed across replicas then averaged, like the rpc latencies.
            dkv_hinted_lookup_avg_ms = metrics_agg.dkv_hinted_lookup_avg_ms
            dkv_hinted_attach_waits = metrics_agg.dkv_hinted_attach_waits
            dkv_hinted_attach_wait_avg_ms = (
                metrics_agg.dkv_hinted_attach_wait_avg_ms
            )
            dkv_hinted_attach_wait_timeouts = (
                metrics_agg.dkv_hinted_attach_wait_timeouts
            )
            dkv_orphan_cleanups_reissued = (
                metrics_agg.dkv_orphan_cleanups_reissued
            )
            dkv_orphan_cleanups_abandoned = (
                metrics_agg.dkv_orphan_cleanups_abandoned
            )
            dkv_orphan_cleanups_dropped = (
                metrics_agg.dkv_orphan_cleanups_dropped
            )
            dkv_orphan_cleanups_refused = (
                metrics_agg.dkv_orphan_cleanups_refused
            )
            dkv_orphan_cleanups_expired = (
                metrics_agg.dkv_orphan_cleanups_expired
            )
            dkv_orphan_queue_depth = metrics_agg.dkv_orphan_queue_depth
            dkv_rpc_calls = metrics_agg.dkv_rpc_calls
            dkv_rpc_time_ms = metrics_agg.dkv_rpc_time_ms
            dkv_rpc_socket_wait_ms = metrics_agg.dkv_rpc_socket_wait_ms
            dkv_lock_waits = metrics_agg.dkv_lock_waits
            dkv_lock_wait_ms = metrics_agg.dkv_lock_wait_ms
            dkv_blocked_calls = metrics_agg.dkv_blocked_calls
            dkv_blocked_ms = metrics_agg.dkv_blocked_ms

        # Capture per-request KV cache hit rates for newly admitted requests.
        # The block manager set ``cached_prefix_length`` on each context's
        # first admission; consume it here so chunked-prefill follow-ups do
        # not re-emit observations for the same request. Admission only
        # happens on CE batches, so skip the scan on TG entirely.
        # The same admission data feeds the batch-level cache hit/miss
        # numbers, so a continuation-only CE batch contributes nothing to
        # them and the log line drops the cache-hit clause entirely.
        per_request_prefix_coverage: list[float] = []
        admission_hit_tokens = 0
        admission_prompt_tokens = 0
        admission_external_tokens = 0
        if inputs.batch_type == BatchType.CE:
            for ctx in inputs.flat_batch:
                if (
                    ctx._cache_metrics_emitted
                    or ctx.cached_prefix_length is None
                ):
                    continue
                ctx._cache_metrics_emitted = True
                cached = ctx.cached_prefix_length
                prompt_length = ctx.tokens.prompt_length
                if prompt_length > 0:
                    per_request_prefix_coverage.append(cached / prompt_length)
                    admission_hit_tokens += cached
                    admission_prompt_tokens += prompt_length
                    # The block manager caps this at ``cached``, so the device
                    # remainder below can never go negative.
                    admission_external_tokens += (
                        ctx.cached_prefix_external_length
                    )

        cache_hit_tokens = admission_hit_tokens
        cache_miss_tokens = admission_prompt_tokens - admission_hit_tokens
        cache_hit_rate = (
            cache_hit_tokens / admission_prompt_tokens
            if admission_prompt_tokens > 0
            else 0.0
        )

        draft_tokens_generated = 0
        draft_tokens_accepted = 0
        avg_acceptance_length = 0.0
        max_acceptance_length = 0
        acceptance_rate_per_position: list[float] = []
        # Acceptance metrics describe the decode/verify step. Under the overlap
        # pipeline a CE iteration observes the previous TG batch's metrics, so
        # gate on batch type to avoid mis-attributing them to CE batches.
        if (
            batch_spec_decode_metrics is not None
            and batch_spec_decode_metrics.num_verifications > 0
        ):
            draft_tokens_generated = (
                batch_spec_decode_metrics.draft_tokens_generated
            )
            draft_tokens_accepted = (
                batch_spec_decode_metrics.draft_tokens_accepted
            )
            avg_acceptance_length = (
                batch_spec_decode_metrics.avg_acceptance_length
            )
            max_acceptance_length = (
                batch_spec_decode_metrics.num_speculative_tokens
            )
            acceptance_rate_per_position = (
                batch_spec_decode_metrics.acceptance_rate_per_position
            )

        return cls(
            batch_type=inputs.batch_type,
            batch_size=batch_size,
            max_batch_size=sch_config.max_batch_size,
            terminated_reqs=num_terminated_reqs,
            num_pending_reqs=num_pending_reqs,
            num_input_tokens=num_input_tokens,
            max_batch_input_tokens=sch_config.target_tokens_per_batch_ce,
            num_context_tokens=inputs.context_tokens,
            max_batch_total_tokens=sch_config.max_batch_total_tokens or 0,
            batch_creation_time_s=batch_creation_time_s,
            batch_execution_time_s=batch_execution_time_s,
            prompt_throughput=prompt_throughput,
            generation_throughput=generation_throughput,
            total_preemption_count=total_preemption_count,
            used_kv_pct=used_kv_pct,
            total_kv_blocks=total_kv_blocks,
            kv_pressure_pct=kv_pressure_pct,
            cache_hit_rate=cache_hit_rate,
            cache_hit_tokens=cache_hit_tokens,
            cache_miss_tokens=cache_miss_tokens,
            cache_hit_external_tokens=admission_external_tokens,
            device_blocks_served=device_blocks_served,
            used_host_kv_pct=used_host_kv_pct,
            total_host_kv_bytes=total_host_kv_bytes,
            h2d_bytes_copied=h2d_bytes_copied,
            d2h_bytes_copied=d2h_bytes_copied,
            cross_replica_blocks_copied=cross_replica_blocks_copied,
            cross_replica_bytes_copied=cross_replica_bytes_copied,
            disk_bytes_read=disk_bytes_read,
            disk_bytes_written=disk_bytes_written,
            used_disk_kv_pct=used_disk_kv_pct,
            total_disk_kv_bytes=total_disk_kv_bytes,
            inflight_disk_ops=inflight_disk_ops,
            draft_tokens_generated=draft_tokens_generated,
            draft_tokens_accepted=draft_tokens_accepted,
            avg_acceptance_length=avg_acceptance_length,
            max_acceptance_length=max_acceptance_length,
            acceptance_rate_per_position=acceptance_rate_per_position,
            nixl_read_latency_avg_ms=nixl_read_latency_avg_ms,
            nixl_write_latency_avg_ms=nixl_write_latency_avg_ms,
            rpc_acquire_latency_avg_ms=rpc_acquire_latency_avg_ms,
            rpc_read_latency_avg_ms=rpc_read_latency_avg_ms,
            nixl_read_gib_per_s=nixl_read_gib_per_s,
            nixl_write_gib_per_s=nixl_write_gib_per_s,
            dkv_connected_clients=dkv_connected_clients,
            dkv_total_clients=dkv_total_clients,
            dkv_reconnect_attempts=dkv_reconnect_attempts,
            dkv_settle_queue_depth=dkv_settle_queue_depth,
            dkv_settle_queue_oldest_age_ms=dkv_settle_queue_oldest_age_ms,
            dkv_settle_jobs_finished=dkv_settle_jobs_finished,
            dkv_owner_releases_halted=dkv_owner_releases_halted,
            dkv_offloads_capacity_refused=dkv_offloads_capacity_refused,
            dkv_read_blocks=dkv_read_blocks,
            dkv_read_bytes=dkv_read_bytes,
            dkv_peer_attaches=dkv_peer_attaches,
            dkv_peer_attach_failures=dkv_peer_attach_failures,
            dkv_peers_dropped=dkv_peers_dropped,
            dkv_peer_loads=dkv_peer_loads,
            dkv_peer_load_failures=dkv_peer_load_failures,
            dkv_peer_transfer_failures=dkv_peer_transfer_failures,
            dkv_peer_metadata_refreshes=dkv_peer_metadata_refreshes,
            dkv_peer_metadata_refresh_failures=dkv_peer_metadata_refresh_failures,
            dkv_hints_rejected=dkv_hints_rejected,
            dkv_hints_rejected_by_reason=dkv_hints_rejected_by_reason,
            dkv_hints_unused=dkv_hints_unused,
            dkv_hints_unused_by_reason=dkv_hints_unused_by_reason,
            dkv_hints_received=dkv_hints_received,
            dkv_hint_blocks_forgone_by_reason=dkv_hint_blocks_forgone_by_reason,
            dkv_touches_deduplicated=dkv_touches_deduplicated,
            dkv_prepare_load_degraded=dkv_prepare_load_degraded,
            dkv_load_with_plan_degraded=dkv_load_with_plan_degraded,
            dkv_load_with_plan_expired=dkv_load_with_plan_expired,
            dkv_expired_leases_released=dkv_expired_leases_released,
            dkv_expired_lease_keys_released=dkv_expired_lease_keys_released,
            dkv_peer_rounds_while_degraded=dkv_peer_rounds_while_degraded,
            dkv_own_runs_short_of_hint=dkv_own_runs_short_of_hint,
            dkv_own_run_blocks_short_of_hint=dkv_own_run_blocks_short_of_hint,
            dkv_peer_blocks_short_of_hint=dkv_peer_blocks_short_of_hint,
            dkv_hint_blocks_unserved=dkv_hint_blocks_unserved,
            dkv_split_loads=dkv_split_loads,
            dkv_overlapped_peer_lookups=dkv_overlapped_peer_lookups,
            dkv_overlap_reads_moved_by_probe=dkv_overlap_reads_moved_by_probe,
            dkv_overlap_blocks_moved_by_probe=dkv_overlap_blocks_moved_by_probe,
            dkv_own_runs_short_of_probe=dkv_own_runs_short_of_probe,
            dkv_own_run_blocks_short_of_probe=dkv_own_run_blocks_short_of_probe,
            dkv_peer_writeback_blocks=dkv_peer_writeback_blocks,
            dkv_peer_writeback_blocks_evicted=dkv_peer_writeback_blocks_evicted,
            dkv_peer_writeback_blocks_dropped=dkv_peer_writeback_blocks_dropped,
            dkv_peer_writeback_hold_expired=dkv_peer_writeback_hold_expired,
            dkv_peer_writeback_hold_avg_ms=dkv_peer_writeback_hold_avg_ms,
            dkv_peer_writeback_held_offloads=dkv_peer_writeback_held_offloads,
            dkv_hinted_lookups=dkv_hinted_lookups,
            dkv_hinted_lookup_avg_ms=dkv_hinted_lookup_avg_ms,
            dkv_hinted_attach_waits=dkv_hinted_attach_waits,
            dkv_hinted_attach_wait_avg_ms=dkv_hinted_attach_wait_avg_ms,
            dkv_hinted_attach_wait_timeouts=dkv_hinted_attach_wait_timeouts,
            dkv_orphan_cleanups_reissued=dkv_orphan_cleanups_reissued,
            dkv_orphan_cleanups_abandoned=dkv_orphan_cleanups_abandoned,
            dkv_orphan_cleanups_dropped=dkv_orphan_cleanups_dropped,
            dkv_orphan_cleanups_refused=dkv_orphan_cleanups_refused,
            dkv_orphan_cleanups_expired=dkv_orphan_cleanups_expired,
            dkv_orphan_queue_depth=dkv_orphan_queue_depth,
            dkv_rpc_calls=dkv_rpc_calls,
            dkv_rpc_time_ms=dkv_rpc_time_ms,
            dkv_rpc_socket_wait_ms=dkv_rpc_socket_wait_ms,
            dkv_lock_waits=dkv_lock_waits,
            dkv_lock_wait_ms=dkv_lock_wait_ms,
            dkv_blocked_calls=dkv_blocked_calls,
            dkv_blocked_ms=dkv_blocked_ms,
            connector_loads_refused=connector_loads_refused,
            connector_offload_blocks_dropped=connector_offload_blocks_dropped,
            connector_load_failures=connector_load_failures,
            connector_quarantined_blocks=connector_quarantined_blocks,
            connector_lookup_drops=connector_lookup_drops,
            connector_lookup_dropped_blocks=connector_lookup_dropped_blocks,
            connector_lookup_shrink_depths=connector_lookup_shrink_depths,
            connector_lookup_shrink_cap_blocks=connector_lookup_shrink_cap_blocks,
            connector_lookup_reasks_per_request=connector_lookup_reasks_per_request,
            connector_lookup_hand_backs_per_request=connector_lookup_hand_backs_per_request,
            nixl_read_latency_max_ms=nixl_read_latency_max_ms,
            overlap_active=overlap_active,
            completed=completed_batch_stats,
            dp_active_token_occupancy_pct=dp_active_token_occupancy_pct,
            dp_context_token_occupancy_pct=dp_context_token_occupancy_pct,
            dp_active_tokens=dp_active_tokens,
            dp_step_capacity_tokens=dp_step_capacity_tokens,
            per_request_prefix_coverage=per_request_prefix_coverage,
            num_new_admissions=len(per_request_prefix_coverage),
            vision_metrics=batch_vision_metrics,
            video_metrics=batch_video_metrics,
        )

    def _dkv_active(self) -> bool:
        """Returns whether a dKV tier did anything measurable this batch.

        One definition for the console line and the structured log, so the
        two cannot disagree about emitting the dKV clause. The block count
        is part of the test because a tier that answered instantly still
        moved cache blocks, and only that count would show it.

        The write side has no equivalent count on this record, so a
        pure-offload batch whose write timing sample was dropped still
        prints no clause at all. TODO(CLIN-1860): carry a write block count
        and close that asymmetry.
        """
        return (
            self.dkv_read_blocks > 0
            or self.nixl_read_latency_avg_ms > 0
            or self.nixl_write_latency_avg_ms > 0
            or self.rpc_acquire_latency_avg_ms > 0
            or self.rpc_read_latency_avg_ms > 0
        )

    def pretty_format(self) -> str:
        """Renders the measurements as a log line."""
        context_tokens_str = ""
        if self.max_batch_total_tokens != 0:
            context_tokens_str = f"Context Tokens: {self.num_context_tokens}/{self.max_batch_total_tokens} toks | "

        kv_str = ""
        if self.total_kv_blocks != 0:
            usage_str = (
                f"KVCache usage: {self.used_kv_pct:.1%} of "
                f"{self.total_kv_blocks} blocks "
                f"(admission pressure: {self.kv_pressure_pct:.1%})"
            )
            # Only show the cache-hit clause when this batch newly admitted
            # at least one request. CE batches that are pure chunked-prefill
            # continuations report 0 admissions and would otherwise display
            # a misleading 0.0% hit rate over their continuation tokens.
            if self.num_new_admissions > 0:
                kv_str = (
                    f"{usage_str}, "
                    f"Cache hit rate: {self.cache_hit_rate:.1%} "
                    f"({self.cache_hit_tokens} hit, {self.cache_miss_tokens} miss) | "
                )
            else:
                kv_str = f"{usage_str} | "
        if self.jenga_occupancy:
            kv_str += _format_kv_leaves(self.jenga_occupancy)

        host_kv_str = ""
        if self.total_host_kv_bytes != 0:
            disk_str = ""
            if self.disk_bytes_read > 0 or self.disk_bytes_written > 0:
                disk_str = (
                    f", Disk: {to_human_readable_bytes(self.disk_bytes_read)} "
                    f"read, "
                    f"{to_human_readable_bytes(self.disk_bytes_written)} written"
                )
            host_kv_str = (
                f"Host KVCache Usage: {self.used_host_kv_pct:.1%} of "
                f"{to_human_readable_bytes(self.total_host_kv_bytes)}, "
                f"Copied: {to_human_readable_bytes(self.h2d_bytes_copied)} H2D, "
                f"{to_human_readable_bytes(self.d2h_bytes_copied)} D2H{disk_str} | "
            )

        disk_kv_str = ""
        if self.total_disk_kv_bytes != 0:
            disk_kv_str = (
                f"Disk KVCache Usage: {self.used_disk_kv_pct:.1%} of "
                f"{to_human_readable_bytes(self.total_disk_kv_bytes)}, "
                f"Inflight Disk Ops: {self.inflight_disk_ops} | "
            )

        spec_decode_str = _format_spec_decode_clause(
            self.draft_tokens_generated,
            self.draft_tokens_accepted,
            self.avg_acceptance_length,
            self.max_acceptance_length,
            self.acceptance_rate_per_position,
        )

        dkv_str = ""
        if self._dkv_active():
            # The counts are credited from transfer accounting and the timings
            # from samples that can be dropped, so a batch can land blocks
            # having measured none of them. Printing the timings anyway reads
            # as an instant read where the truth is an unmeasured one, which is
            # the reading this clause was widened to avoid.
            read_timing_str = ""
            if (
                self.nixl_read_latency_avg_ms > 0
                or self.nixl_read_latency_max_ms > 0
            ):
                read_timing_str = (
                    f" in {self.nixl_read_latency_avg_ms:.1f}ms avg / "
                    f"{self.nixl_read_latency_max_ms:.1f}ms max "
                    f"({self.nixl_read_gib_per_s:.2f} GiB/s)"
                )
            dkv_str = (
                f"dKV: read {self.dkv_read_blocks} blocks "
                f"({to_human_readable_bytes(self.dkv_read_bytes)})"
                f"{read_timing_str}, "
                f"write {self.nixl_write_latency_avg_ms:.1f}ms"
                f" ({self.nixl_write_gib_per_s:.2f} GiB/s), "
                f"acquire {self.rpc_acquire_latency_avg_ms:.1f}ms, "
                f"pin {self.rpc_read_latency_avg_ms:.1f}ms | "
            )

        # A separate clause from dkv_str above, because a degraded tier does no
        # transfers and so would show nothing there. Emitted only while
        # degraded to keep the healthy log line quiet.
        dkv_health_str = ""
        if dkv_tier_degraded(
            self.dkv_connected_clients, self.dkv_total_clients
        ):
            dkv_health_str = (
                f"dKV degraded: {self.dkv_connected_clients}/"
                f"{self.dkv_total_clients} connected, "
                f"{self.dkv_reconnect_attempts} reconnect attempts | "
            )

        # Gated on activity so a single-node deployment's line stays quiet.
        # The zeros are still in to_log_extra and in the published counters.
        dkv_peer_str = ""
        if any(
            (
                self.dkv_peer_loads,
                self.dkv_peer_load_failures,
                self.dkv_hints_rejected,
                self.dkv_peer_attaches,
                self.dkv_peer_attach_failures,
                self.dkv_peers_dropped,
                self.dkv_peer_transfer_failures,
                self.dkv_peer_metadata_refreshes,
                self.dkv_peer_metadata_refresh_failures,
            )
        ):
            dkv_peer_str = (
                f"dKV peers: {self.dkv_peer_loads} loads "
                f"({self.dkv_peer_load_failures} failed), "
                f"{self.dkv_peer_attaches} attaches "
                f"({self.dkv_peer_attach_failures} failed, "
                f"{self.dkv_peers_dropped} dropped), "
                f"{self.dkv_hints_rejected} hints rejected, "
                f"{self.dkv_peer_transfer_failures} transfers failed, "
                f"{self.dkv_peer_metadata_refreshes} metadata refreshes "
                f"({self.dkv_peer_metadata_refresh_failures} failed) | "
            )

        vision_str = ""
        vm = self.vision_metrics
        if vm is not None and vm.num_images_total > 0:
            vision_str = (
                f"Vision Encoder: {vm.num_images_encoded} imgs, "
                f"{vm.num_patches_encoded} patches, "
                f"{vm.num_tokens_encoded} toks encoded, "
                f"cache hit rate {vm.cache_hit_rate:.1%} "
                f"({vm.num_images_cached} hit, {vm.num_images_encoded} miss) | "
            )

        video_str = ""
        vid = self.video_metrics
        if vid is not None and vid.num_clips_total > 0:
            video_str = (
                f"Video Encoder: {vid.num_clips_encoded} clips, "
                f"{sum(vid.frame_counts)} frames, "
                f"{vid.num_tokens_encoded} toks encoded, "
                f"{vid.encoding_time_ms:.1f}ms, "
                f"cache hit rate {vid.cache_hit_rate:.1%} "
                f"({vid.num_clips_cached} hit, {vid.num_clips_encoded} miss) | "
            )

        # One occupancy clause, matched to the batch's dominant load: active
        # tokens for CE (compute) and context tokens for TG (KV / attention).
        # The published metrics keep the full active/context split.
        dp_occupancy_pct = (
            self.dp_active_token_occupancy_pct
            if self.batch_type == BatchType.CE
            else self.dp_context_token_occupancy_pct
        )
        dp_str = ""
        if dp_occupancy_pct is not None:
            dp_str = f"DP Occupancy: {dp_occupancy_pct:.1f}% | "

        # Scheduler/cache state rather than a specific batch's execution, so
        # these stay valid under either path below.
        state_str = (
            f"{dp_str}{kv_str}{host_kv_str}{disk_kv_str}{dkv_str}"
            f"{dkv_health_str}{dkv_peer_str}"
        )
        encoder_str = f"{vision_str}{video_str}"

        if not self.overlap_active:
            return (
                f"Executed {self.batch_type.value} batch with {self.batch_size} reqs | "
                f"Terminated: {self.terminated_reqs} reqs, "
                f"Pending: {self.num_pending_reqs} reqs | "
                f"Input Tokens: {self.num_input_tokens}/{self.max_batch_input_tokens} toks | "
                f"{context_tokens_str}"
                f"Prompt Tput: {_to_human_readable_throughput(self.prompt_throughput)}, "
                f"Generation Tput: {_to_human_readable_throughput(self.generation_throughput)} | "
                f"Batch creation: {to_human_readable_latency(self.batch_creation_time_s)}, "
                f"Execution: {to_human_readable_latency(self.batch_execution_time_s)} | "
                f"{state_str}"
                f"{spec_decode_str}"
                f"{encoder_str}"
                f"All Preemptions: {self.total_preemption_count} reqs"
            )

        # The enqueued and completed batches are different, so each gets its
        # own clause rather than sharing one misleading identity.
        clauses = ""
        if self.batch_size > 0 or self.completed is None:
            clauses += (
                f"Enqueued {self.batch_type.value} batch with {self.batch_size} reqs | "
                f"Pending: {self.num_pending_reqs} reqs | "
                f"Input Tokens: {self.num_input_tokens}/{self.max_batch_input_tokens} toks | "
                f"{context_tokens_str}"
                f"Batch creation: {to_human_readable_latency(self.batch_creation_time_s)} | "
            )
        if self.completed is not None:
            c = self.completed
            completed_spec_str = _format_spec_decode_clause(
                c.draft_tokens_generated,
                c.draft_tokens_accepted,
                c.avg_acceptance_length,
                c.max_acceptance_length,
                c.acceptance_rate_per_position,
            )
            # "Completed Input Tokens" is deliberately distinct from the
            # enqueued clause's "Input Tokens" so both stay parseable.
            clauses += (
                f"Completed {c.batch_type.value} batch with {c.batch_size} reqs | "
                f"Terminated: {self.terminated_reqs} reqs | "
                f"Completed Input Tokens: {c.num_input_tokens} toks | "
                f"Prompt Tput: {_to_human_readable_throughput(c.prompt_throughput)}, "
                f"Generation Tput: {_to_human_readable_throughput(c.generation_throughput)} | "
                f"Execution: {to_human_readable_latency(c.execution_time_s)} | "
                f"{completed_spec_str}"
            )
        return (
            f"{clauses}"
            f"{state_str}"
            f"{encoder_str}"
            f"All Preemptions: {self.total_preemption_count} reqs"
        )

    def to_log_extra(self) -> dict[str, object]:
        """Curated flat-scalar dict for ``logger.info(..., extra=...)``.

        ``configure_logging``'s ``JsonFormatter`` merges these keys into the
        JSON payload when ``MODULAR_STRUCTURED_LOGGING=True``; the plaintext
        formatter ignores them. Conditional clauses mirror :meth:`pretty_format`
        so it doesn't emit zeros from subsystems that didn't run.

        Every quantity :meth:`pretty_format` prints appears here as its own
        key, including the denominators (``max_batch_input_tokens``,
        ``max_acceptance_length``) and the per-position acceptance rates. Log
        backends such as Datadog facet on scalar attributes only, so a value
        that lives solely in the message text is not queryable; lists are
        flattened to indexed keys rather than emitted as arrays.
        """
        extra: dict[str, object] = {
            "event": "batch_metrics",
            "batch_type": self.batch_type.value,
            "batch_size": self.batch_size,
            "max_batch_size": self.max_batch_size,
            "num_pending_reqs": self.num_pending_reqs,
            "num_input_tokens": self.num_input_tokens,
            "max_batch_input_tokens": self.max_batch_input_tokens,
            "num_context_tokens": self.num_context_tokens,
            "batch_creation_time_ms": self.batch_creation_time_s * 1000,
            "overlap_active": self.overlap_active,
            "total_preemption_count": self.total_preemption_count,
        }

        if self.max_batch_total_tokens != 0:
            extra["max_batch_total_tokens"] = self.max_batch_total_tokens

        if self.dp_active_token_occupancy_pct is not None:
            extra["dp_active_token_occupancy_pct"] = (
                self.dp_active_token_occupancy_pct
            )

        if self.dp_context_token_occupancy_pct is not None:
            extra["dp_context_token_occupancy_pct"] = (
                self.dp_context_token_occupancy_pct
            )

        # Raw DP numerator/denominator and the cross-replica copy counters,
        # under the same gate ``publish_metrics`` uses for them.
        if self.dp_step_capacity_tokens > 0:
            extra["dp_active_tokens"] = self.dp_active_tokens
            extra["dp_step_capacity_tokens"] = self.dp_step_capacity_tokens
            extra["cross_replica_blocks_copied"] = (
                self.cross_replica_blocks_copied
            )
            extra["cross_replica_bytes_copied"] = (
                self.cross_replica_bytes_copied
            )

        if not self.overlap_active:
            extra["terminated_reqs"] = self.terminated_reqs
            extra["prompt_throughput"] = self.prompt_throughput
            extra["generation_throughput"] = self.generation_throughput
            extra["batch_execution_time_ms"] = (
                self.batch_execution_time_s * 1000
            )
        elif self.completed is not None:
            # completed_* names so consumers cannot mistake these for the
            # enqueued batch. terminated_reqs already describes this batch.
            c = self.completed
            extra["completed_batch_type"] = c.batch_type.value
            extra["completed_batch_size"] = c.batch_size
            extra["completed_num_input_tokens"] = c.num_input_tokens
            extra["completed_terminated_reqs"] = self.terminated_reqs
            extra["completed_prompt_throughput"] = c.prompt_throughput
            extra["completed_generation_throughput"] = c.generation_throughput
            extra["completed_execution_time_ms"] = c.execution_time_s * 1000

        if self.total_kv_blocks != 0:
            extra["used_kv_pct"] = self.used_kv_pct
            extra["total_kv_blocks"] = self.total_kv_blocks
            extra["kv_pressure_pct"] = self.kv_pressure_pct

        if self.num_new_admissions > 0:
            extra["num_new_admissions"] = self.num_new_admissions
            extra["cache_hit_rate"] = self.cache_hit_rate
            extra["cache_hit_tokens"] = self.cache_hit_tokens
            extra["cache_miss_tokens"] = self.cache_miss_tokens
            extra["cache_hit_external_tokens"] = self.cache_hit_external_tokens
            extra["device_blocks_served"] = self.device_blocks_served

        if self.total_host_kv_bytes != 0:
            extra["total_host_kv_bytes"] = self.total_host_kv_bytes
            extra["used_host_kv_pct"] = self.used_host_kv_pct
            extra["h2d_bytes_copied"] = self.h2d_bytes_copied
            extra["d2h_bytes_copied"] = self.d2h_bytes_copied
            extra["connector_offload_blocks_dropped"] = (
                self.connector_offload_blocks_dropped
            )

        # dKV reports no host tier but refuses loads too.
        if self.total_host_kv_bytes != 0 or self.dkv_total_clients > 0:
            extra["connector_loads_refused"] = self.connector_loads_refused

        # Outside the host tier's guard: dKV reports no host tier.
        if self.connector_load_failures:
            extra["connector_load_failures"] = self.connector_load_failures

        # A level that never falls, so it is logged wherever dKV is attached,
        # zero included, and wherever any block is held.
        if self.dkv_total_clients > 0 or self.connector_quarantined_blocks:
            extra["connector_quarantined_blocks"] = (
                self.connector_quarantined_blocks
            )

        # One scalar key per label, as publish_metrics sends. The block
        # manager only keeps labels that moved.
        for key, drops in self.connector_lookup_drops.items():
            drop, answer, hinted = key
            labels = f"{drop}_answer_{answer}_hinted_{str(hinted).lower()}"
            extra[f"connector_lookup_drops_{labels}"] = drops
        for blocks_key, blocks in self.connector_lookup_dropped_blocks.items():
            drop, hinted = blocks_key
            labels = f"{drop}_hinted_{str(hinted).lower()}"
            extra[f"connector_lookup_dropped_blocks_{labels}"] = blocks
        if self.connector_lookup_shrink_cap_blocks:
            extra["connector_lookup_shrink_cap_blocks"] = (
                self.connector_lookup_shrink_cap_blocks
            )

        if self.total_disk_kv_bytes != 0:
            extra["total_disk_kv_bytes"] = self.total_disk_kv_bytes
            extra["used_disk_kv_pct"] = self.used_disk_kv_pct
            extra["disk_bytes_read"] = self.disk_bytes_read
            extra["disk_bytes_written"] = self.disk_bytes_written
            extra["inflight_disk_ops"] = self.inflight_disk_ops

        if not self.overlap_active:
            if self.draft_tokens_generated > 0:
                extra["draft_tokens_generated"] = self.draft_tokens_generated
                extra["draft_tokens_accepted"] = self.draft_tokens_accepted
                extra["draft_token_acceptance_rate"] = (
                    self.draft_tokens_accepted / self.draft_tokens_generated
                )
                extra["avg_acceptance_length"] = self.avg_acceptance_length
                extra["max_acceptance_length"] = self.max_acceptance_length
                for position, rate in enumerate(
                    self.acceptance_rate_per_position
                ):
                    extra[f"acceptance_rate_p{position}"] = rate
        elif (
            self.completed is not None
            and self.completed.draft_tokens_generated > 0
        ):
            cs = self.completed
            extra["completed_draft_tokens_generated"] = (
                cs.draft_tokens_generated
            )
            extra["completed_draft_tokens_accepted"] = cs.draft_tokens_accepted
            extra["completed_draft_token_acceptance_rate"] = (
                cs.draft_tokens_accepted / cs.draft_tokens_generated
            )
            extra["completed_avg_acceptance_length"] = cs.avg_acceptance_length
            extra["completed_max_acceptance_length"] = cs.max_acceptance_length
            for position, rate in enumerate(cs.acceptance_rate_per_position):
                extra[f"completed_acceptance_rate_p{position}"] = rate

        vm = self.vision_metrics
        if vm is not None and vm.num_images_total > 0:
            extra["vision_images_total"] = vm.num_images_total
            extra["vision_images_encoded"] = vm.num_images_encoded
            extra["vision_images_cached"] = vm.num_images_cached
            extra["vision_patches_encoded"] = vm.num_patches_encoded
            extra["vision_tokens_encoded"] = vm.num_tokens_encoded
            extra["vision_cache_hit_rate"] = vm.cache_hit_rate

        vid = self.video_metrics
        if vid is not None and vid.num_clips_total > 0:
            extra["video_clips_total"] = vid.num_clips_total
            extra["video_clips_encoded"] = vid.num_clips_encoded
            extra["video_clips_cached"] = vid.num_clips_cached
            extra["video_frames_encoded"] = sum(vid.frame_counts)
            extra["video_tokens_encoded"] = vid.num_tokens_encoded
            extra["video_encoding_time_ms"] = vid.encoding_time_ms
            extra["video_cache_hit_rate"] = vid.cache_hit_rate

        if self._dkv_active():
            # Under the same predicate as the console clause, which prints both
            # counts. A write-only batch records them as zero, and a zero is a
            # state an operator can read where a missing key is not.
            extra["dkv_read_blocks"] = self.dkv_read_blocks
            extra["dkv_read_bytes"] = self.dkv_read_bytes
            extra["nixl_read_latency_avg_ms"] = self.nixl_read_latency_avg_ms
            extra["nixl_read_latency_max_ms"] = self.nixl_read_latency_max_ms
            extra["nixl_write_latency_avg_ms"] = self.nixl_write_latency_avg_ms
            extra["nixl_read_gib_per_s"] = self.nixl_read_gib_per_s
            extra["nixl_write_gib_per_s"] = self.nixl_write_gib_per_s
            extra["rpc_acquire_latency_avg_ms"] = (
                self.rpc_acquire_latency_avg_ms
            )
            extra["rpc_read_latency_avg_ms"] = self.rpc_read_latency_avg_ms

        # Emitted whenever a dKV tier is attached, not only while transferring,
        # so a dead tier that does no transfers still records its health.
        if self.dkv_total_clients > 0:
            extra["dkv_connected_clients"] = self.dkv_connected_clients
            extra["dkv_total_clients"] = self.dkv_total_clients
            extra["dkv_reconnect_attempts"] = self.dkv_reconnect_attempts
            extra["dkv_settle_queue_depth"] = self.dkv_settle_queue_depth
            extra["dkv_settle_queue_oldest_age_ms"] = (
                self.dkv_settle_queue_oldest_age_ms
            )
            extra["dkv_settle_jobs_finished"] = self.dkv_settle_jobs_finished
            extra["dkv_owner_releases_halted"] = self.dkv_owner_releases_halted
            extra["dkv_offloads_capacity_refused"] = (
                self.dkv_offloads_capacity_refused
            )
            # Same guard as the health gauges above.
            extra["dkv_peer_attaches"] = self.dkv_peer_attaches
            extra["dkv_peer_attach_failures"] = self.dkv_peer_attach_failures
            extra["dkv_peers_dropped"] = self.dkv_peers_dropped
            extra["dkv_peer_loads"] = self.dkv_peer_loads
            extra["dkv_peer_load_failures"] = self.dkv_peer_load_failures
            extra["dkv_peer_transfer_failures"] = (
                self.dkv_peer_transfer_failures
            )
            extra["dkv_peer_metadata_refreshes"] = (
                self.dkv_peer_metadata_refreshes
            )
            extra["dkv_peer_metadata_refresh_failures"] = (
                self.dkv_peer_metadata_refresh_failures
            )
            extra["dkv_hints_rejected"] = self.dkv_hints_rejected
            extra["dkv_hints_unused"] = self.dkv_hints_unused
            extra["dkv_hints_received"] = self.dkv_hints_received
            extra["dkv_touches_deduplicated"] = self.dkv_touches_deduplicated
            extra["dkv_prepare_load_degraded"] = self.dkv_prepare_load_degraded
            extra["dkv_load_with_plan_degraded"] = (
                self.dkv_load_with_plan_degraded
            )
            extra["dkv_load_with_plan_expired"] = (
                self.dkv_load_with_plan_expired
            )
            extra["dkv_expired_leases_released"] = (
                self.dkv_expired_leases_released
            )
            extra["dkv_expired_lease_keys_released"] = (
                self.dkv_expired_lease_keys_released
            )
            extra["dkv_peer_rounds_while_degraded"] = (
                self.dkv_peer_rounds_while_degraded
            )
            extra["dkv_own_runs_short_of_hint"] = (
                self.dkv_own_runs_short_of_hint
            )
            extra["dkv_own_run_blocks_short_of_hint"] = (
                self.dkv_own_run_blocks_short_of_hint
            )
            extra["dkv_peer_blocks_short_of_hint"] = (
                self.dkv_peer_blocks_short_of_hint
            )
            extra["dkv_hint_blocks_unserved"] = self.dkv_hint_blocks_unserved
            extra["dkv_split_loads"] = self.dkv_split_loads
            extra["dkv_overlapped_peer_lookups"] = (
                self.dkv_overlapped_peer_lookups
            )
            extra["dkv_overlap_reads_moved_by_probe"] = (
                self.dkv_overlap_reads_moved_by_probe
            )
            extra["dkv_overlap_blocks_moved_by_probe"] = (
                self.dkv_overlap_blocks_moved_by_probe
            )
            extra["dkv_own_runs_short_of_probe"] = (
                self.dkv_own_runs_short_of_probe
            )
            extra["dkv_own_run_blocks_short_of_probe"] = (
                self.dkv_own_run_blocks_short_of_probe
            )
            extra["dkv_peer_writeback_blocks"] = self.dkv_peer_writeback_blocks
            extra["dkv_peer_writeback_blocks_evicted"] = (
                self.dkv_peer_writeback_blocks_evicted
            )
            extra["dkv_peer_writeback_blocks_dropped"] = (
                self.dkv_peer_writeback_blocks_dropped
            )
            extra["dkv_peer_writeback_hold_expired"] = (
                self.dkv_peer_writeback_hold_expired
            )
            extra["dkv_peer_writeback_hold_avg_ms"] = (
                self.dkv_peer_writeback_hold_avg_ms
            )
            extra["dkv_peer_writeback_held_offloads"] = (
                self.dkv_peer_writeback_held_offloads
            )
            extra["dkv_hinted_lookups"] = self.dkv_hinted_lookups
            extra["dkv_hinted_lookup_avg_ms"] = self.dkv_hinted_lookup_avg_ms
            extra["dkv_hinted_attach_waits"] = self.dkv_hinted_attach_waits
            extra["dkv_hinted_attach_wait_avg_ms"] = (
                self.dkv_hinted_attach_wait_avg_ms
            )
            extra["dkv_hinted_attach_wait_timeouts"] = (
                self.dkv_hinted_attach_wait_timeouts
            )
            extra["dkv_orphan_cleanups_reissued"] = (
                self.dkv_orphan_cleanups_reissued
            )
            extra["dkv_orphan_cleanups_abandoned"] = (
                self.dkv_orphan_cleanups_abandoned
            )
            extra["dkv_orphan_cleanups_dropped"] = (
                self.dkv_orphan_cleanups_dropped
            )
            extra["dkv_orphan_cleanups_refused"] = (
                self.dkv_orphan_cleanups_refused
            )
            extra["dkv_orphan_cleanups_expired"] = (
                self.dkv_orphan_cleanups_expired
            )
            extra["dkv_orphan_queue_depth"] = self.dkv_orphan_queue_depth
            # One scalar key per label that moved, as publish_metrics sends.
            labeled: tuple[tuple[str, Mapping[str, float]], ...] = (
                ("dkv_hints_rejected", self.dkv_hints_rejected_by_reason),
                ("dkv_hints_unused", self.dkv_hints_unused_by_reason),
                (
                    "dkv_hint_blocks_forgone",
                    self.dkv_hint_blocks_forgone_by_reason,
                ),
                ("dkv_rpc_calls", self.dkv_rpc_calls),
                ("dkv_rpc_time_ms", self.dkv_rpc_time_ms),
                ("dkv_rpc_socket_wait_ms", self.dkv_rpc_socket_wait_ms),
                ("dkv_lock_waits", self.dkv_lock_waits),
                ("dkv_lock_wait_ms", self.dkv_lock_wait_ms),
                ("dkv_blocked_calls", self.dkv_blocked_calls),
                ("dkv_blocked_ms", self.dkv_blocked_ms),
            )
            for prefix, counts in labeled:
                for label, count in _moved(counts):
                    extra[f"{prefix}_{label}"] = count

        return extra

    def publish_metrics(self, *, defer_execution_metrics: bool = False) -> None:
        """Publishes batch-level telemetry.

        Args:
            defer_execution_metrics: When True (overlap scheduling), skip the
                execution-time, throughput and termination metrics: they
                describe the batch synchronized this iteration rather than the
                one enqueued, so they are instead published from the
                pipeline's ``CompletedBatchStats`` via
                :func:`publish_completed_batch_metrics`, labeled with the
                completed batch's type.
        """
        bt = self.batch_type.value  # "CE" (prefill) or "TG" (decode)
        # This runs once per scheduler iteration and emits the whole batch of
        # measurements below together. Wrap them in a transaction so the
        # telemetry client flushes them as a single cross-process packet
        # instead of one send per measurement.
        with METRICS.transaction():
            self._publish_metrics(bt, defer_execution_metrics)

    def _publish_metrics(self, bt: str, defer_execution_metrics: bool) -> None:
        METRICS.batch_size(self.batch_size, batch_type=bt)
        METRICS.batch_input_tokens(self.num_input_tokens, batch_type=bt)
        METRICS.batch_context_tokens(self.num_context_tokens, batch_type=bt)

        # Terminations come from the synchronized outputs, so under overlap
        # they belong to the completed batch and are published there.
        if not defer_execution_metrics:
            METRICS.batch_terminated_reqs(self.terminated_reqs, batch_type=bt)
        METRICS.batch_pending_reqs(self.num_pending_reqs, batch_type=bt)
        # Publish the current scheduler queue depth as a synchronous gauge
        # (mirrors the "Pending: N reqs" value emitted in scheduler logs).
        METRICS.reqs_queued(self.num_pending_reqs)

        if not defer_execution_metrics:
            METRICS.batch_execution_time(
                self.batch_execution_time_s * 1000, batch_type=bt
            )
            if self.batch_execution_time_s > 0.0:
                METRICS.batch_prompt_throughput(
                    self.prompt_throughput, batch_type=bt
                )
                METRICS.batch_generation_throughput(
                    self.generation_throughput, batch_type=bt
                )

        METRICS.batch_creation_time(
            self.batch_creation_time_s * 1000, batch_type=bt
        )

        # DP balance describes the enqueued batch's composition, so it is
        # published every iteration regardless of overlap deferral.
        if self.dp_active_token_occupancy_pct is not None:
            METRICS.dp_active_token_occupancy(
                self.dp_active_token_occupancy_pct, batch_type=bt
            )
        if self.dp_context_token_occupancy_pct is not None:
            METRICS.dp_context_token_occupancy(
                self.dp_context_token_occupancy_pct, batch_type=bt
            )
        if self.dp_step_capacity_tokens > 0:
            METRICS.dp_active_tokens(self.dp_active_tokens, batch_type=bt)
            METRICS.dp_step_capacity_tokens(
                self.dp_step_capacity_tokens, batch_type=bt
            )
            METRICS.cache_cross_replica_blocks_copied(
                self.cross_replica_blocks_copied
            )
            METRICS.cache_cross_replica_bytes_copied(
                self.cross_replica_bytes_copied
            )

        METRICS.cache_num_used_blocks(
            int(self.total_kv_blocks * self.used_kv_pct)
        )
        METRICS.cache_num_total_blocks(self.total_kv_blocks)
        if self.total_kv_blocks != 0:
            METRICS.cache_used_kv_pct(self.used_kv_pct * 100)

        if self.batch_type == BatchType.CE and self.num_new_admissions > 0:
            # Tag each hit with the tier that served it. The two add up to
            # ``cache_hit_tokens``, so a query that does not group by ``tier``
            # still reads the same total it did before the attribute existed.
            #
            # ``g0`` fires even at zero: before the attribute an all-cold CE
            # batch recorded 0, so an ungrouped query read 0. Skipping it would
            # leave the series absent on a cold server, and rate() over an
            # absent series returns no data rather than a flat zero.
            #
            # ``external`` follows the same rule, but keyed on whether a tier is
            # ATTACHED rather than on whether it delivered: a connector that has
            # served nothing all process (dKV down at startup, or degraded
            # before its first hit) is exactly the state worth alerting on, and
            # skipping it there would publish nothing to alert on. Same
            # reasoning as the dKV health gauges below. Without a connector
            # there is no series to mint.
            device_tokens = (
                self.cache_hit_tokens - self.cache_hit_external_tokens
            )
            METRICS.cache_hits(device_tokens, tier="g0")
            if self.cache_hit_external_tokens > 0 or self.dkv_total_clients > 0:
                METRICS.cache_hits(
                    self.cache_hit_external_tokens, tier="external"
                )
            METRICS.cache_misses(self.cache_miss_tokens)
            METRICS.cache_device_blocks_served(self.device_blocks_served)
            for coverage in self.per_request_prefix_coverage:
                METRICS.cache_request_prefix_coverage(coverage * 100)

        if self.total_host_kv_bytes != 0:
            METRICS.cache_used_host_kv_pct(self.used_host_kv_pct * 100)
            METRICS.cache_h2d_bytes_copied(self.h2d_bytes_copied)
            METRICS.cache_d2h_bytes_copied(self.d2h_bytes_copied)
            METRICS.cache_connector_offload_blocks_dropped(
                self.connector_offload_blocks_dropped
            )

        # dKV reports no host tier but refuses loads too.
        if self.total_host_kv_bytes != 0 or self.dkv_total_clients > 0:
            METRICS.cache_connector_loads_refused(self.connector_loads_refused)

        # Outside the host tier's guard: dKV reports no host tier.
        if self.connector_load_failures:
            METRICS.cache_connector_load_failures(self.connector_load_failures)

        # A level, so it is sent wherever dKV is attached, zero included, and
        # a dashboard has the series before the first block is held.
        if self.dkv_total_clients > 0 or self.connector_quarantined_blocks:
            METRICS.cache_connector_quarantined_blocks(
                self.connector_quarantined_blocks
            )

        # Per-window deltas the block manager only fills when something was
        # dropped, so publishing what is there loses nothing, and a window
        # with no drop sends nothing.
        for key, drops in self.connector_lookup_drops.items():
            drop, answer, hinted = key
            METRICS.cache_connector_lookup_drops(
                drops, reason=drop, answer=answer, hinted=hinted
            )
        for blocks_key, blocks in self.connector_lookup_dropped_blocks.items():
            drop, hinted = blocks_key
            METRICS.cache_connector_lookup_dropped_blocks(
                blocks, reason=drop, hinted=hinted
            )
        if self.connector_lookup_shrink_cap_blocks:
            METRICS.cache_connector_lookup_shrink_cap_blocks(
                self.connector_lookup_shrink_cap_blocks
            )
        # Kept as counts by value, so each sample is recorded rather than
        # averaged over the window.
        for depth in _samples(self.connector_lookup_shrink_depths):
            METRICS.cache_connector_lookup_shrink_depth(depth)
        for reasks in _samples(self.connector_lookup_reasks_per_request):
            METRICS.cache_connector_lookup_reasks_per_request(reasks)
        for hand_backs in _samples(
            self.connector_lookup_hand_backs_per_request
        ):
            METRICS.cache_connector_lookup_hand_backs_per_request(hand_backs)

        if self.total_disk_kv_bytes != 0:
            METRICS.cache_used_disk_kv_pct(self.used_disk_kv_pct * 100)
            METRICS.cache_disk_bytes_read(self.disk_bytes_read)
            METRICS.cache_disk_bytes_written(self.disk_bytes_written)

        if self.nixl_read_latency_avg_ms > 0:
            METRICS.dkv_nixl_read_latency(self.nixl_read_latency_avg_ms)
            # The peak is the point of the pair: a spike on one request is
            # exactly what a per-batch console line is least likely to show
            # anyone, and a dashboard is where a tail argument is made.
            METRICS.dkv_nixl_read_latency_max(self.nixl_read_latency_max_ms)
            METRICS.dkv_nixl_read_gib_per_s(self.nixl_read_gib_per_s)
        if self.nixl_write_latency_avg_ms > 0:
            METRICS.dkv_nixl_write_latency(self.nixl_write_latency_avg_ms)
            METRICS.dkv_nixl_write_gib_per_s(self.nixl_write_gib_per_s)
        if self.rpc_acquire_latency_avg_ms > 0:
            METRICS.dkv_rpc_acquire_latency(self.rpc_acquire_latency_avg_ms)
        if self.rpc_read_latency_avg_ms > 0:
            METRICS.dkv_rpc_read_latency(self.rpc_read_latency_avg_ms)
        if self.dkv_hinted_lookup_avg_ms > 0:
            METRICS.dkv_hinted_lookup_latency(self.dkv_hinted_lookup_avg_ms)
        if self.dkv_hinted_attach_wait_avg_ms > 0:
            METRICS.dkv_hinted_attach_wait_latency(
                self.dkv_hinted_attach_wait_avg_ms
            )
        if self.dkv_peer_writeback_hold_avg_ms > 0:
            METRICS.dkv_peer_writeback_hold_latency(
                self.dkv_peer_writeback_hold_avg_ms
            )
        # Its own guard, not the cache-hit clause: this is a per-window delta
        # that ``take_metrics_aggregated`` clears after every batch, so a window
        # published under a different batch type would lose its count for good.
        # Keyed on a tier being attached rather than on it moving blocks, so a
        # dead tier reads a flat zero instead of nothing.
        if self.dkv_read_blocks > 0 or self.dkv_total_clients > 0:
            METRICS.dkv_read_blocks(self.dkv_read_blocks)

        # Publish dKV health whenever a dKV tier is attached, independent of
        # transfer activity, because a dead tier does no transfers and yet is
        # exactly the state an operator needs to alert on.
        if self.dkv_total_clients > 0:
            METRICS.dkv_connected_clients(self.dkv_connected_clients)
            METRICS.dkv_total_clients(self.dkv_total_clients)
            METRICS.dkv_reconnect_attempts(self.dkv_reconnect_attempts)
            METRICS.dkv_settle_queue_depth(self.dkv_settle_queue_depth)
            METRICS.dkv_settle_queue_oldest_age_ms(
                self.dkv_settle_queue_oldest_age_ms
            )
            METRICS.dkv_owner_releases_halted(self.dkv_owner_releases_halted)
            # A per-window delta, so a window skipped here loses its count for
            # good, the same as the peer counters below.
            METRICS.dkv_settle_jobs_finished(self.dkv_settle_jobs_finished)
            METRICS.dkv_offloads_capacity_refused(
                self.dkv_offloads_capacity_refused
            )
            # Same guard as the health gauges: per-window deltas, so a window
            # skipped here loses its count for good.
            METRICS.dkv_peer_attaches(self.dkv_peer_attaches)
            METRICS.dkv_peer_attach_failures(self.dkv_peer_attach_failures)
            METRICS.dkv_peers_dropped(self.dkv_peers_dropped)
            METRICS.dkv_peer_loads(self.dkv_peer_loads)
            METRICS.dkv_peer_load_failures(self.dkv_peer_load_failures)
            METRICS.dkv_peer_transfer_failures(self.dkv_peer_transfer_failures)
            METRICS.dkv_peer_metadata_refreshes(
                self.dkv_peer_metadata_refreshes
            )
            METRICS.dkv_peer_metadata_refresh_failures(
                self.dkv_peer_metadata_refresh_failures
            )
            METRICS.dkv_hints_rejected(self.dkv_hints_rejected)
            METRICS.dkv_hints_unused(self.dkv_hints_unused)
            METRICS.dkv_hints_received(self.dkv_hints_received)
            METRICS.dkv_touches_deduplicated(self.dkv_touches_deduplicated)
            METRICS.dkv_prepare_load_degraded(self.dkv_prepare_load_degraded)
            METRICS.dkv_load_with_plan_degraded(
                self.dkv_load_with_plan_degraded
            )
            METRICS.dkv_load_with_plan_expired(self.dkv_load_with_plan_expired)
            METRICS.dkv_expired_leases_released(
                self.dkv_expired_leases_released
            )
            METRICS.dkv_expired_lease_keys_released(
                self.dkv_expired_lease_keys_released
            )
            METRICS.dkv_peer_rounds_while_degraded(
                self.dkv_peer_rounds_while_degraded
            )
            METRICS.dkv_own_runs_short_of_hint(self.dkv_own_runs_short_of_hint)
            METRICS.dkv_own_run_blocks_short_of_hint(
                self.dkv_own_run_blocks_short_of_hint
            )
            METRICS.dkv_peer_blocks_short_of_hint(
                self.dkv_peer_blocks_short_of_hint
            )
            METRICS.dkv_hint_blocks_unserved(self.dkv_hint_blocks_unserved)
            METRICS.dkv_split_loads(self.dkv_split_loads)
            METRICS.dkv_overlapped_peer_lookups(
                self.dkv_overlapped_peer_lookups
            )
            METRICS.dkv_overlap_reads_moved_by_probe(
                self.dkv_overlap_reads_moved_by_probe
            )
            METRICS.dkv_overlap_blocks_moved_by_probe(
                self.dkv_overlap_blocks_moved_by_probe
            )
            METRICS.dkv_own_runs_short_of_probe(
                self.dkv_own_runs_short_of_probe
            )
            METRICS.dkv_own_run_blocks_short_of_probe(
                self.dkv_own_run_blocks_short_of_probe
            )
            METRICS.dkv_peer_writeback_blocks(self.dkv_peer_writeback_blocks)
            METRICS.dkv_peer_writeback_blocks_evicted(
                self.dkv_peer_writeback_blocks_evicted
            )
            METRICS.dkv_peer_writeback_blocks_dropped(
                self.dkv_peer_writeback_blocks_dropped
            )
            METRICS.dkv_peer_writeback_hold_expired(
                self.dkv_peer_writeback_hold_expired
            )
            METRICS.dkv_peer_writeback_held_offloads(
                self.dkv_peer_writeback_held_offloads
            )
            METRICS.dkv_hinted_lookups(self.dkv_hinted_lookups)
            METRICS.dkv_hinted_attach_waits(self.dkv_hinted_attach_waits)
            METRICS.dkv_hinted_attach_wait_timeouts(
                self.dkv_hinted_attach_wait_timeouts
            )
            METRICS.dkv_orphan_cleanups_reissued(
                self.dkv_orphan_cleanups_reissued
            )
            METRICS.dkv_orphan_cleanups_abandoned(
                self.dkv_orphan_cleanups_abandoned
            )
            METRICS.dkv_orphan_cleanups_dropped(
                self.dkv_orphan_cleanups_dropped
            )
            METRICS.dkv_orphan_cleanups_refused(
                self.dkv_orphan_cleanups_refused
            )
            METRICS.dkv_orphan_cleanups_expired(
                self.dkv_orphan_cleanups_expired
            )
            METRICS.dkv_orphan_queue_depth(self.dkv_orphan_queue_depth)
            # Labeled counters only move by their increment, so a zero would
            # cost a trip through the telemetry queue and change nothing.
            for reason, count in _moved(self.dkv_hints_rejected_by_reason):
                METRICS.dkv_hints_rejected_by_reason(count, reason=reason)
            for reason, count in _moved(self.dkv_hints_unused_by_reason):
                METRICS.dkv_hints_unused_by_reason(count, reason=reason)
            for reason, blocks in _moved(
                self.dkv_hint_blocks_forgone_by_reason
            ):
                METRICS.dkv_hint_blocks_forgone_by_reason(blocks, reason=reason)
            for op, calls in _moved(self.dkv_rpc_calls):
                METRICS.dkv_rpc_calls(calls, op=op)
            for op, ms in _moved(self.dkv_rpc_time_ms):
                METRICS.dkv_rpc_time_ms(ms, op=op)
            for op, ms in _moved(self.dkv_rpc_socket_wait_ms):
                METRICS.dkv_rpc_socket_wait_ms(ms, op=op)
            for entry, waits in _moved(self.dkv_lock_waits):
                METRICS.dkv_lock_waits(waits, entry=entry)
            for entry, ms in _moved(self.dkv_lock_wait_ms):
                METRICS.dkv_lock_wait_ms(ms, entry=entry)
            for entry, calls in _moved(self.dkv_blocked_calls):
                METRICS.dkv_blocked_calls(calls, entry=entry)
            for entry, ms in _moved(self.dkv_blocked_ms):
                METRICS.dkv_blocked_ms(ms, entry=entry)

        if self.draft_tokens_generated > 0:
            METRICS.spec_decode_avg_acceptance_length(
                self.avg_acceptance_length
            )

        # Emit per-position acceptance rate metrics for speculative decoding
        for position, rate in enumerate(self.acceptance_rate_per_position):
            METRICS.spec_decode_acceptance_rate_per_position(
                position=position,
                acceptance_rate=rate * 100,  # Convert to percentage
            )

        vm = self.vision_metrics
        if vm is not None and vm.num_images_total > 0:
            METRICS.vision_images_encoded(vm.num_images_encoded)
            METRICS.vision_images_cached(vm.num_images_cached)
            METRICS.vision_patches_encoded(vm.num_patches_encoded)
            METRICS.vision_tokens_encoded(vm.num_tokens_encoded)
            METRICS.vision_cache_hit_rate(vm.cache_hit_rate * 100)

        vid = self.video_metrics
        if vid is not None and vid.num_clips_total > 0:
            METRICS.video_clips_encoded(vid.num_clips_encoded)
            METRICS.video_tokens_encoded(vid.num_tokens_encoded)
            METRICS.video_encoding_time_milliseconds(vid.encoding_time_ms)
            for frame_count in vid.frame_counts:
                METRICS.video_frames_per_clip(frame_count)


def publish_completed_batch_metrics(
    stats: CompletedBatchStats, terminated_reqs: int
) -> None:
    """Publishes telemetry for a batch whose outputs were synchronized.

    Used with the overlap pipeline, where a batch's completion is observed one
    scheduler iteration after it was enqueued: these metrics must be labeled with
    the completed batch's type and computed from that same batch's token counts,
    not the current iteration's.

    Args:
        stats: Stats for the batch whose outputs were synchronized this
            iteration.
        terminated_reqs: Requests the scheduler released this iteration.
            Derived by the scheduler rather than the pipeline, but it
            describes ``stats``' batch.
    """
    bt = stats.batch_type.value
    METRICS.batch_terminated_reqs(terminated_reqs, batch_type=bt)
    METRICS.batch_execution_time(stats.execution_time_s * 1000, batch_type=bt)
    if stats.execution_time_s > 0.0:
        METRICS.batch_prompt_throughput(stats.prompt_throughput, batch_type=bt)
        METRICS.batch_generation_throughput(
            stats.generation_throughput, batch_type=bt
        )
    if stats.early_sync_duration_s is not None:
        METRICS.di_early_sync_time(stats.early_sync_duration_s * 1000)


class SchedulerLogger:
    """Class to periodically log batch-level metrics to console."""

    def __init__(
        self,
        log_interval_s: float | None = None,
        leaf_dump_interval_s: float | None = None,
    ):
        """Initializes the SchedulerLogger.

        Args:
            log_interval_s: How frequently to log CE and TG batches, in seconds.
            leaf_dump_interval_s: How frequently to log every Jenga leaf's
                occupancy, busy or idle, in seconds.
        """
        if log_interval_s is None:
            log_interval_s = float(
                os.getenv("MAX_SERVE_SCHEDULER_STATS_LOG_INTERVAL_S", "3")
            )
        logger.debug(
            f"Enabled scheduler batch statistic logging at interval of {log_interval_s:.2f}s"
        )

        # How frequently to log CE and TG batches.
        # We restrict logs to at most once every few seconds to avoid spam.
        self.log_interval_s = log_interval_s

        # The last time we last logged a CE or TG batch.
        self.time_of_last_log = 0.0

        if leaf_dump_interval_s is None:
            leaf_dump_interval_s = float(
                os.getenv("MAX_SERVE_KV_LEAF_DUMP_INTERVAL_S", "60")
            )
        self.leaf_dump_interval_s = leaf_dump_interval_s
        self.time_of_last_leaf_dump = 0.0

    def _sample_cache_occupancy(
        self,
        kv_cache: PagedKVCacheManagerInterface | None,
        num_replicas: int,
        now: float,
    ) -> list[_PoolOccupancy] | None:
        """Publishes the per-leaf gauges, logging every leaf when due."""
        if not isinstance(kv_cache, JengaKVCacheManager):
            return None
        occupancy = [kv_cache.occupancy(r) for r in range(num_replicas)]
        _publish_jenga_occupancy(occupancy)
        if self.leaf_dump_interval_s < now - self.time_of_last_leaf_dump:
            self.time_of_last_leaf_dump = now
            for replica_idx, snapshot in enumerate(occupancy):
                logger.info(_format_leaf_dump(replica_idx, snapshot))
        return occupancy

    def log_idle(
        self, kv_cache: PagedKVCacheManagerInterface | None, num_replicas: int
    ) -> None:
        """Logs every Jenga leaf while no batch runs, at the dump interval.

        Pages an idle pool still holds have no running request to explain
        them, so this is where a leak or a pinned huge block shows.
        """
        now = time.monotonic()
        if self.leaf_dump_interval_s < now - self.time_of_last_leaf_dump:
            self._sample_cache_occupancy(kv_cache, num_replicas, now)

    def log_metrics(
        self,
        sch_config: TokenGenerationSchedulerConfig,
        inputs: TextGenerationInputs[TextContext],
        kv_cache: PagedKVCacheManagerInterface | None,
        batch_creation_time_s: float,
        batch_execution_time_s: float,
        num_pending_reqs: int,
        num_terminated_reqs: int,
        total_preemption_count: int,
        batch_spec_decode_metrics: _SpeculativeDecodingMetrics | None = None,
        batch_vision_metrics: VisionEncoderMetrics | None = None,
        batch_video_metrics: VideoEncoderMetrics | None = None,
        overlap_active: bool = False,
        completed_batch_stats: CompletedBatchStats | None = None,
        num_output_tokens: int | None = None,
        batch_id: int | None = None,
    ) -> None:
        """Periodically logs batch-level metrics to console.

        Args:
            sch_config: The scheduler configuration.
            inputs: The pipeline input / batch.
            kv_cache: The PagedKVCacheManagerInterface, if any.
            batch_creation_time_s: The time it took to create the batch.
            batch_execution_time_s: The time it took to execute the batch.
            num_pending_reqs: The number of pending requests.
            num_terminated_reqs: Requests terminated in this iteration,
                published with ``completed_batch_stats``.
            total_preemption_count: The total number of preemptions.
            batch_spec_decode_metrics: Per-batch speculative decoding metrics
                for the most recent batch.
            batch_vision_metrics: Per-batch vision encoder metrics for the
                most recent batch, or None when no vision encoding ran.
            batch_video_metrics: Per-batch video encoder metrics for the
                most recent batch, or None when no video encoding ran.
            overlap_active: When True, the overlap scheduler is active:
                ``batch_execution_time_s`` measured this iteration belongs to
                the previously enqueued batch, so execution-time, throughput
                and termination telemetry for ``inputs`` is suppressed in
                favor of ``completed_batch_stats``, and the log line describes
                the enqueued and completed batches as separate clauses.
            num_output_tokens: Tokens returned by the synchronous executor,
                before filtering or advancing requests. Includes prefill outputs
                and all accepted plus bonus speculative outputs.
            completed_batch_stats: Stats for the batch whose outputs were
                synchronized this iteration (overlap scheduling), used with
                ``num_terminated_reqs`` to publish execution-time, throughput
                and termination telemetry and to render the log line's
                ``Completed`` clause. ``None`` when no batch completed this
                iteration or overlap is inactive.
            batch_id: The ID of the pass the line reports, or None.

        Returns:
            None
        """
        # Compute the batch level metrics.
        metrics = BatchMetrics.create(
            sch_config=sch_config,
            inputs=inputs,
            kv_cache=kv_cache,
            batch_creation_time_s=batch_creation_time_s,
            batch_execution_time_s=batch_execution_time_s,
            num_pending_reqs=num_pending_reqs,
            num_terminated_reqs=num_terminated_reqs,
            total_preemption_count=total_preemption_count,
            batch_spec_decode_metrics=batch_spec_decode_metrics,
            batch_vision_metrics=batch_vision_metrics,
            batch_video_metrics=batch_video_metrics,
            overlap_active=overlap_active,
            completed_batch_stats=completed_batch_stats,
            num_output_tokens=num_output_tokens,
        )

        # Always publish metrics. Under overlap scheduling the wall-clock
        # execution time measured this iteration belongs to the previously
        # enqueued batch, so the execution-time and throughput metrics are
        # published from ``completed_batch_stats`` (labeled with the completed
        # batch's type) instead of from ``inputs``. Wrap both emitters in one
        # transaction so the whole per-iteration burst — including the deferred
        # overlap metrics — coalesces into a single cross-process packet (the
        # inner transaction opened by ``publish_metrics`` nests harmlessly).
        with METRICS.transaction():
            metrics.publish_metrics(defer_execution_metrics=overlap_active)
            if completed_batch_stats is not None:
                publish_completed_batch_metrics(
                    completed_batch_stats, num_terminated_reqs
                )

        # Only periodically log batch info to the console to avoid log spam.
        now = time.monotonic()
        time_since_last_log = now - self.time_of_last_log
        if self.log_interval_s < time_since_last_log:
            # Reset the time of the last log.
            self.time_of_last_log = now
            metrics.jenga_occupancy = self._sample_cache_occupancy(
                kv_cache, sch_config.data_parallel_degree, now
            )
            if batch_id is not None:
                # Not ``extra``: the OTLP log handler exports extras.
                batch_id_token = batch_id_ctx.set(batch_id)
                logger.info(
                    metrics.pretty_format(), extra=metrics.to_log_extra()
                )
                batch_id_ctx.reset(batch_id_token)
                return
            logger.info(metrics.pretty_format(), extra=metrics.to_log_extra())


def held_blocks_per_leaf(
    kv_cache: PagedKVCacheManagerInterface, ctx: TextContext
) -> dict[str, int]:
    """Returns how many blocks the request holds in each KV leaf."""
    return {
        leaf_id: len(blocks)
        for leaf_id, blocks in kv_cache.get_req_blocks_per_leaf(ctx).items()
    }


def get_cancelled_reqs(
    cancel_q: MAXPullQueue[list[RequestID]],
) -> list[RequestID]:
    """Drains the cancel queue and returns all cancelled request IDs.

    Args:
        cancel_q: The queue containing lists of cancelled request IDs.

    Returns:
        A list of all cancelled request IDs.
    """
    cancelled_reqs = []
    for req_ids in drain_queue(cancel_q):
        for req_id in req_ids:
            cancelled_reqs.append(req_id)
    return cancelled_reqs
