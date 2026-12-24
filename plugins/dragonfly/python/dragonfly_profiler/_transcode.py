# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""Core transcode: device Chrome-trace events -> Kineto trace events.

The pipeline, applied to the merged per-queue events:

1. Pair ``B``/``E`` (begin/end) events into ``X`` (complete) events with a
   duration, using a per-``(pid, tid)`` LIFO stack. Pairing is positional, not
   by name: the profiler can hold the *same* span name open on two threads at
   once (an outer orchestration lane wrapping an inner exec lane), so matching
   by name would mis-pair them.
2. Keep ``I`` (instant) events as markers and drop flow (``s``/``f``) events by
   default (they carry no duration and clutter the timeline; re-enable via
   ``keep_flow``).
3. Remap the device profiler's ``(pid, tid)`` onto a device-track namespace
   that will not collide with the host CPU threads in the MAX trace, and inject
   a positive ``args.stream`` on device events so HTA classifies them as device
   work.
4. Rebase timestamps onto the host timeline via a :class:`ClockAnchor`.
5. With a :class:`LaunchAttributor`, stamp each launch with its host op's
   ``External id``, and add ``ac2g`` flow ends and a per-queue lane of
   ``gpu_user_annotation`` op spans.
6. Reduce each queue to the requested detail (see ``_filter``), after its
   launches are labeled and before its events are converted. Below ``"full"``
   detail, kernels take short names, and the full signatures are returned
   beside the events.

The output is a list of Kineto-compatible event dicts plus the process/thread
metadata events HTA needs to name the tracks.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from ._attribution import HostSpan, LaunchAttributor, split_recording_id
from ._categorize import categorize, is_device_category
from ._filter import (
    KERNELS_LANE_TID,
    Detail,
    KernelNames,
    LaunchId,
    reduce_queue,
)
from ._model import HOST_LANE_PID, ClockAnchor, QueueTrace, RawEvent

# Floor for the device pid namespace: above host pids in a typical libkineto
# trace, but only a default — a large /proc/sys/kernel/pid_max can exceed it,
# so merge_into_trace() raises the floor past the pids it actually sees.
DEVICE_PID_BASE = 1_000_000

# Source tid of the synthesized op-span lane in each queue's host process. The
# profiler's own tids are non-negative.
_OPS_LANE_TID = -1

_THREAD_NAMES = {_OPS_LANE_TID: "MAX ops", KERNELS_LANE_TID: "Kernels"}


class _TrackAllocator:
    """Assigns stable, collision-free Kineto ``(pid, tid)`` to device tracks.

    Each ``(qid, source_pid)`` becomes one device process; each
    ``(qid, source_pid, source_tid)`` becomes one thread within it. Allocation
    order follows first appearance, which is deterministic because the reader
    returns queues in sorted order.
    """

    def __init__(self, pid_base: int = DEVICE_PID_BASE) -> None:
        self._pid_base = pid_base
        self._pid_for: dict[tuple[str, int], int] = {}
        self._tid_for: dict[tuple[str, int, int], int] = {}
        self._next_pid = pid_base
        self._next_tid: dict[int, int] = defaultdict(int)

    @property
    def pid_base(self) -> int:
        return self._pid_base

    def pid(self, qid: str, source_pid: int) -> int:
        key = (qid, source_pid)
        if key not in self._pid_for:
            self._pid_for[key] = self._next_pid
            self._next_pid += 1
        return self._pid_for[key]

    def tid(self, qid: str, source_pid: int, source_tid: int) -> int:
        pid = self.pid(qid, source_pid)
        key = (qid, source_pid, source_tid)
        if key not in self._tid_for:
            self._tid_for[key] = self._next_tid[pid]
            self._next_tid[pid] += 1
        return self._tid_for[key]

    def process_name(self, qid: str, source_pid: int) -> str:
        # The profiler's pid-0 lane holds the runtime's host-side spans, the
        # op lane and, at launch detail, the kernels; other lanes are the
        # accelerator's compute cores.
        if source_pid == HOST_LANE_PID:
            return f"Device (queue {qid})"
        return f"Device core {source_pid} (queue {qid})"

    def allocated_processes(self) -> list[tuple[int, str]]:
        return [
            (pid, self.process_name(qid, src))
            for (qid, src), pid in sorted(
                self._pid_for.items(), key=lambda kv: kv[1]
            )
        ]

    def allocated_threads(self) -> list[tuple[int, int, str]]:
        rows: list[tuple[int, int, str]] = []
        for (qid, src_pid, src_tid), tid in self._tid_for.items():
            pid = self._pid_for[(qid, src_pid)]
            rows.append(
                (pid, tid, _THREAD_NAMES.get(src_tid, f"tid {src_tid}"))
            )
        return sorted(rows)


def _pair_complete_events(events: list[RawEvent]) -> list[RawEvent]:
    """Fold ``B``/``E`` pairs into ``X`` events using a per-(pid,tid) stack.

    Unmatched begins (no closing ``E``) and unmatched ends (``E`` with an empty
    stack) are dropped: an unterminated span has no known duration, and a
    dangling end has no start. ``X`` events already present pass through
    untouched. Non-B/E/X events are returned to the caller unchanged for
    separate handling.
    """
    stacks: dict[tuple[int, int], list[RawEvent]] = defaultdict(list)
    out: list[RawEvent] = []
    for ev in events:
        if ev.ph == "B":
            stacks[(ev.pid, ev.tid)].append(ev)
        elif ev.ph == "E":
            stack = stacks[(ev.pid, ev.tid)]
            if not stack:
                continue  # dangling end
            begin = stack.pop()
            out.append(
                RawEvent(
                    ph="X",
                    name=begin.name,
                    pid=begin.pid,
                    tid=begin.tid,
                    ts=begin.ts,
                    dur=max(0.0, ev.ts - begin.ts),
                    cat=begin.cat,
                    args={**begin.args, **ev.args},
                    qid=begin.qid,
                )
            )
        else:
            out.append(ev)
    return out


def _to_kineto_event(
    ev: RawEvent,
    alloc: _TrackAllocator,
    anchor: ClockAnchor,
) -> dict[str, object]:
    """Convert one paired device event into a Kineto trace-event dict."""
    category = categorize(ev.name)
    pid = alloc.pid(ev.qid, ev.pid)
    tid = alloc.tid(ev.qid, ev.pid, ev.tid)
    ts_us = anchor.to_host_us(ev.ts)

    args: dict[str, object] = dict(ev.args)
    if is_device_category(category):
        # HTA treats an event as device work only with a positive stream id.
        args.setdefault("stream", pid - alloc.pid_base + 1)
        # TODO(MXTOOLS-589): the dumps carry no device ordinal, so a
        # multi-accelerator capture attributes every lane to device 0, which
        # skews HTA's per-device aggregation.
        args.setdefault("device", 0)

    out: dict[str, object] = {
        "ph": ev.ph,
        "name": ev.name,
        "cat": category,
        "pid": pid,
        "tid": tid,
        "ts": ts_us,
        "args": args,
    }
    if ev.ph == "X":
        out["dur"] = ev.dur if ev.dur is not None else 0.0
    elif ev.ph == "I":
        # Instant markers scope to the thread.
        out["s"] = "t"
    elif ev.ph in ("s", "f") and ev.id is not None:
        out["id"] = ev.id
    return out


def _label_launches(
    events: list[RawEvent],
    attributor: LaunchAttributor | None,
    launch_ids: dict[int, LaunchId],
) -> dict[int, HostSpan]:
    """Strips recording ids from span names and resolves each launch's op.

    Returns the host op span of each attributed event, keyed by ``id()`` of
    the event, and fills ``launch_ids`` with the launch of each labeled event.
    Occurrences are counted per source lane in time order, matching the order
    the lane executed its submissions.
    """
    lanes: dict[tuple[int, int], list[tuple[RawEvent, int]]] = defaultdict(list)
    for ev in events:
        if ev.ph != "X":
            continue
        base, recording_id = split_recording_id(ev.name)
        if recording_id is None:
            continue
        ev.name = base
        lanes[(ev.pid, ev.tid)].append((ev, recording_id))

    host_spans: dict[int, HostSpan] = {}
    for lane in lanes.values():
        lane.sort(key=lambda item: item[0].ts)
        seen: dict[int, int] = defaultdict(int)
        for ev, recording_id in lane:
            occurrence = seen[recording_id]
            seen[recording_id] += 1
            launch_ids[id(ev)] = (recording_id, occurrence)
            if attributor is None:
                continue
            span = attributor.host_span(recording_id, occurrence)
            attributor.labeled_spans += 1
            if span is not None:
                attributor.attributed_spans += 1
                host_spans[id(ev)] = span
        if attributor is not None:
            for recording_id, count in seen.items():
                attributor.check_lane_count(recording_id, count)
    return host_spans


def _op_lane_events(
    qid: str,
    extents: dict[HostSpan, tuple[float, float]],
    alloc: _TrackAllocator,
) -> list[dict[str, object]]:
    """One span per host op, covering that op's kernels on this queue."""
    pid = alloc.pid(qid, HOST_LANE_PID)
    tid = alloc.tid(qid, HOST_LANE_PID, _OPS_LANE_TID)
    return [
        {
            "ph": "X",
            "name": span.name,
            "cat": "gpu_user_annotation",
            "pid": pid,
            "tid": tid,
            "ts": start,
            "dur": end - start,
            "args": {
                "External id": span.external_id,
                "stream": pid - alloc.pid_base + 1,
                "device": 0,
            },
        }
        for span, (start, end) in sorted(extents.items(), key=lambda kv: kv[1])
    ]


@dataclass
class Transcoded:
    """Device events in Kineto form, and what a reader needs to decode them."""

    events: list[dict[str, object]] = field(default_factory=list)
    kernel_signatures: dict[str, str] = field(default_factory=dict)
    """The full signature behind each shortened kernel name."""


def transcode_queues(
    queues: list[QueueTrace],
    anchor: ClockAnchor,
    *,
    keep_flow: bool = False,
    pid_base: int = DEVICE_PID_BASE,
    attributor: LaunchAttributor | None = None,
    detail: Detail = "launch",
) -> Transcoded:
    """Transcode merged per-queue device traces into Kineto event dicts.

    Args:
        queues: Per-queue device traces from the reader.
        anchor: Host/device clock alignment.
        keep_flow: If True, retain flow (``s``/``f``) events as-is; by default
            they are dropped.
        pid_base: Floor for the synthesized device pid namespace. Raise it
            above the host trace's pids to guarantee no collision.
        attributor: Resolves labeled kernel launches to the host ops that
            issued them. Without it, launches keep no ``External id``.
        detail: How much of the device dump to keep: ``"launch"`` gives one
            span per kernel launch, ``"core"`` one per core per launch, and
            ``"full"`` every span the dump holds.

    Returns:
        Kineto-compatible trace-event dicts, including the
        ``process_name``/``thread_name`` metadata events that name the device
        tracks, and the full signatures behind shortened kernel names.
    """
    alloc = _TrackAllocator(pid_base)
    names = KernelNames()
    out: list[dict[str, object]] = []
    # The earliest attributed device span of each op, where its flow ends.
    # Keyed by span, not External id, which a batch and an op can share.
    flow_ends: dict[HostSpan, tuple[float, dict[str, object]]] = {}

    for queue in queues:
        paired = _pair_complete_events(queue.events)
        launch_ids: dict[int, LaunchId] = {}
        host_spans = _label_launches(paired, attributor, launch_ids)
        paired, host_spans = reduce_queue(
            paired,
            host_spans,
            launch_ids,
            detail,
            names,
            attributor.mismatched_recordings
            if attributor is not None
            else frozenset[int](),
        )
        extents: dict[HostSpan, tuple[float, float]] = {}
        for ev in paired:
            # Input metadata is dropped: the synthesized track names replace
            # it and keep the profiler's internal labels out of the trace.
            keep = ev.ph in ("X", "I") or (keep_flow and ev.ph in ("s", "f"))
            if not keep:
                continue
            kev = _to_kineto_event(ev, alloc, anchor)
            span = host_spans.get(id(ev))
            if span is not None:
                args = kev["args"]
                assert isinstance(args, dict)
                args["External id"] = span.external_id
                start = anchor.to_host_us(ev.ts)
                end = start + (ev.dur or 0.0)
                lo, hi = extents.get(span, (start, end))
                extents[span] = (min(lo, start), max(hi, end))
                first = flow_ends.get(span)
                if first is None or start < first[0]:
                    flow_ends[span] = (start, kev)
            out.append(kev)
        if attributor is not None and extents:
            out.extend(_op_lane_events(queue.qid, extents, alloc))

    for span, (_, kev) in flow_ends.items():
        out.append(
            {
                "ph": "f",
                "bp": "e",
                "id": span.external_id,
                "name": "ac2g",
                "cat": "ac2g",
                "pid": kev["pid"],
                "tid": kev["tid"],
                "ts": kev["ts"],
            }
        )
    out.extend(_metadata_events(alloc))
    return Transcoded(out, names.signatures)


def _metadata_events(alloc: _TrackAllocator) -> list[dict[str, object]]:
    """Synthesize ``process_name``/``thread_name`` metadata for device tracks.

    The device profiler ships process-name metadata but not thread names;
    without thread names HTA/Perfetto render "Unnamed SliceTrack". We emit both
    so every device track is labeled.
    """
    meta: list[dict[str, object]] = []
    for pid, name in alloc.allocated_processes():
        meta.append(
            {
                "ph": "M",
                "name": "process_name",
                "pid": pid,
                "tid": 0,
                "args": {"name": name},
            }
        )
    for pid, tid, name in alloc.allocated_threads():
        meta.append(
            {
                "ph": "M",
                "name": "thread_name",
                "pid": pid,
                "tid": tid,
                "args": {"name": name},
            }
        )
    return meta
