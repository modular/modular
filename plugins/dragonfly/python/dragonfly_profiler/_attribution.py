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

"""Attributes device kernel launches to the host op spans that issued them.

The runtime names each recording's device spans ``<kernel>#r<id>`` and logs
every submission, with host clock and thread, to ``launches_*.tsv`` beside the
dump. A device lane runs its submissions in order, so the k-th span of a
recording on a lane is its k-th submission, which falls inside the innermost
host op span open on that thread. Runtime layers below the op record
span-only ranges, which claim no device work; the trace marks the ranges that
do ``"correlated"``. Like the vendor tracer, the merge gives a launch to the
innermost correlated range.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

_RECORDING_SUFFIX = re.compile(r"#r(\d+)$")

HOST_OP_CATEGORY = "user_annotation"

# The span arg the profiler sets on a range that pushed a correlation id, and so
# claims the device work launched inside it. Span-only ranges (SpanScope) and
# traces from profilers that predate the arg carry no mark.
CORRELATED_ARG = "correlated"


@dataclass(frozen=True)
class Submission:
    """One logged submission of a recording."""

    recording_id: int
    host_epoch_ns: int
    thread_id: int


@dataclass(frozen=True)
class LaunchLogs:
    """The launch logs of one run directory."""

    by_recording: dict[int, list[Submission]]
    """Submissions of each recording, in submission order."""
    submit_times_ns: dict[str, list[int]]
    """Host time of each submission per queue (``q<qid>``), in order."""
    malformed_rows: int
    """Rows skipped because they did not parse, such as a truncated last row."""


@dataclass(frozen=True)
class HostSpan:
    """A host op span, identified by all its fields.

    ``external_id`` alone is not unique: batch ranges take the batch id and op
    ranges a counter, so a batch and an op can share one.
    """

    start: float
    end: float
    tid: int
    external_id: int
    name: str
    correlated: bool = False


def split_recording_id(name: str) -> tuple[str, int | None]:
    """Splits ``<kernel>#r<id>`` into the kernel name and the recording id."""
    match = _RECORDING_SUFFIX.search(name)
    if match is None:
        return name, None
    return name[: match.start()], int(match.group(1))


def read_launch_logs(run_dir: str | Path) -> LaunchLogs:
    """Reads every launch log in ``run_dir``.

    Each recording belongs to one device context and so to one log file, which
    lists its submissions in submission order. Rows of one submission share a
    timestamp.
    The runtime writes the log best-effort, so a row that is not three
    tab-separated integers is skipped and counted rather than failing the
    merge.
    """
    by_recording: dict[int, list[Submission]] = defaultdict(list)
    submit_times_ns: dict[str, list[int]] = defaultdict(list)
    malformed_rows = 0
    for path in sorted(Path(run_dir).glob("launches_*.tsv")):
        times = submit_times_ns[path.stem.split("_")[1]]
        lines = path.read_text(encoding="utf-8").splitlines()
        for line in lines:
            if not line or line.startswith("#"):
                continue
            try:
                recording_id, host_epoch_ns, thread_id = (
                    int(field) for field in line.split("\t")
                )
            except ValueError:
                malformed_rows += 1
                continue
            if not times or times[-1] != host_epoch_ns:
                times.append(host_epoch_ns)
            sub = Submission(recording_id, host_epoch_ns, thread_id)
            by_recording[sub.recording_id].append(sub)
    for times in submit_times_ns.values():
        times.sort()
    return LaunchLogs(dict(by_recording), dict(submit_times_ns), malformed_rows)


def _host_op_spans(host_events: list[object]) -> dict[int, list[HostSpan]]:
    spans: dict[int, list[HostSpan]] = defaultdict(list)
    for ev in host_events:
        if not isinstance(ev, dict) or ev.get("cat") != HOST_OP_CATEGORY:
            continue
        args = ev.get("args")
        if not isinstance(args, dict):
            continue
        ext = args.get("External id")
        ts, dur, tid = ev.get("ts"), ev.get("dur"), ev.get("tid")
        if not (
            isinstance(ext, int)
            and isinstance(ts, (int, float))
            and isinstance(dur, (int, float))
            and isinstance(tid, int)
        ):
            continue
        spans[tid].append(
            HostSpan(
                float(ts),
                float(ts) + float(dur),
                tid,
                ext,
                str(ev["name"]),
                args.get(CORRELATED_ARG) is True,
            )
        )
    for lane in spans.values():
        # Outer spans before the inner spans that start with them.
        lane.sort(key=lambda s: (s.start, -s.end))
    return spans


def _innermost(
    spans: list[HostSpan], times: list[float]
) -> list[HostSpan | None]:
    """Returns the innermost span of ``spans`` containing each of ``times``.

    Spans on one thread nest, so a single sweep over both sorted lists with a
    stack of open spans finds them.
    """
    order = sorted(range(len(times)), key=times.__getitem__)
    result: list[HostSpan | None] = [None] * len(times)
    stack: list[HostSpan] = []
    i = 0
    for idx in order:
        t = times[idx]
        while i < len(spans) and spans[i].start <= t:
            while stack and stack[-1].end < spans[i].start:
                stack.pop()
            stack.append(spans[i])
            i += 1
        while stack and stack[-1].end < t:
            stack.pop()
        result[idx] = stack[-1] if stack else None
    return result


class LaunchAttributor:
    """Maps the k-th device span of a recording to its host op span."""

    def __init__(
        self,
        host_events: list[object],
        launches: dict[int, list[Submission]],
        base_time_ns: int,
    ) -> None:
        spans_by_thread = _host_op_spans(host_events)
        # Device spans that named a recording, and those resolved to an op.
        self.labeled_spans = 0
        self.attributed_spans = 0
        # Recordings whose span count on some lane differs from their
        # submission count, including spans with no logged submission at all
        # (work in flight across a session boundary): a dropped or extra span
        # shifts the join, so their launches may be attributed to the wrong op.
        self.mismatched_recordings: set[int] = set()
        self._span_for: dict[int, list[HostSpan | None]] = {}

        # Batch submissions per thread so each thread is swept once.
        pending: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
        for recording_id, subs in launches.items():
            self._span_for[recording_id] = [None] * len(subs)
            for k, sub in enumerate(subs):
                # libkineto writes event timestamps in microseconds relative to
                # baseTimeNanoseconds.
                host_us = (sub.host_epoch_ns - base_time_ns) / 1000.0
                pending[sub.thread_id].append((recording_id, k, host_us))
        for thread_id, entries in pending.items():
            spans = spans_by_thread.get(thread_id, [])
            times = [e[2] for e in entries]
            ops = _innermost([s for s in spans if s.correlated], times)
            # A launch that no correlated range encloses keeps its innermost
            # range, so it stays attributed rather than dropping out of the op
            # lane.
            any_range = _innermost(spans, times)
            for (recording_id, k, _), op, fallback in zip(
                entries, ops, any_range, strict=True
            ):
                self._span_for[recording_id][k] = op or fallback

    def check_lane_count(self, recording_id: int, spans_on_lane: int) -> None:
        """Flags a recording whose lane saw a different number of launches."""
        spans = self._span_for.get(recording_id)
        if spans is None or len(spans) != spans_on_lane:
            self.mismatched_recordings.add(recording_id)

    def host_span(self, recording_id: int, occurrence: int) -> HostSpan | None:
        """The host op span behind a recording's k-th launch."""
        spans = self._span_for.get(recording_id)
        if spans is None or occurrence >= len(spans):
            return None
        return spans[occurrence]
