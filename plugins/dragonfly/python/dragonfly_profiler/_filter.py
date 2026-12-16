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

"""Reduces a queue's device spans to the detail a reader asked for.

The device dump repeats each kernel launch once per core and hardware thread,
names it by its full mangled signature, and surrounds it with per-core setup
and cleanup stages and runtime bookkeeping. At ``"full"`` detail all of it is
kept. ``"core"`` detail keeps one span per core per launch under a short kernel
name and drops the stages and bookkeeping, along with the dump's own flow
events, which link bookkeeping spans to each other. ``"launch"`` detail goes
further and
merges the cores, giving one span per launch, as a GPU trace has.

A core runs its launches one after another, and every thread of a launch runs
inside the launch's orchestration span, so the spans of one launch on a core
are the same-named spans that overlap. Across cores, a launch the runtime
labeled is identified exactly by its recording id and its occurrence on the
core's orchestration thread. The cores need not overlap: one can start after
another has finished. Kernels without a label, such as collectives, fall back
to grouping overlapping spans across cores, and so does a recording a
lane-count mismatch has flagged: a dropped or extra span shifts every
occurrence after it, which would merge spans of different launches into one.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from collections.abc import Set as AbstractSet
from typing import Literal

from ._attribution import HostSpan
from ._categorize import (
    is_kept_host_lane_span,
    is_kernel,
    is_launch_stage,
    short_kernel_name,
)
from ._model import HOST_LANE_PID, RawEvent

Detail = Literal["launch", "core", "full"]

LaunchId = tuple[int, int]
"""A labeled launch: its recording id, and its occurrence on a source lane."""

DETAILS: tuple[Detail, ...] = ("launch", "core", "full")

# Source tid of the per-queue kernel lane that ``"launch"`` detail writes in the
# queue's host process. The profiler's own tids are non-negative.
KERNELS_LANE_TID = -2


class KernelNames:
    """Gives each kernel signature a short, unique span name."""

    def __init__(self) -> None:
        self.signatures: dict[str, str] = {}
        """The full signature behind each short name that differs from it."""
        self._short_for: dict[str, str] = {}

    def shorten(self, name: str) -> str:
        """Returns the short name of ``name``, numbering a repeated one.

        Kernels from different specializations share a module path, so the
        second signature to reach a short name gets `` (2)`` and so on.
        """
        short = self._short_for.get(name)
        if short is not None:
            return short
        base = short_kernel_name(name)
        short = base
        if base != name:
            n = 2
            while short in self.signatures:
                short = f"{base} ({n})"
                n += 1
            self.signatures[short] = name
        self._short_for[name] = short
        return short


def _end(ev: RawEvent) -> float:
    return ev.ts + (ev.dur or 0.0)


def _group_overlapping(
    spans: list[RawEvent], member_key: Callable[[RawEvent], Hashable]
) -> list[list[RawEvent]]:
    """Groups same-named spans that overlap, one span per member at most.

    A span whose member is already in the open group of its name starts a new
    group, so back-to-back launches stay apart even if their spans touch.
    """
    spans = sorted(spans, key=lambda ev: (ev.ts, -(ev.dur or 0.0)))
    groups: list[list[RawEvent]] = []
    open_group: dict[str, tuple[list[RawEvent], float, set[Hashable]]] = {}
    for ev in spans:
        current = open_group.get(ev.name)
        key = member_key(ev)
        if current is not None:
            group, end, members = current
            if ev.ts < end and key not in members:
                group.append(ev)
                members.add(key)
                open_group[ev.name] = (group, max(end, _end(ev)), members)
                continue
        group = [ev]
        groups.append(group)
        open_group[ev.name] = (group, _end(ev), {key})
    return groups


def _merge(
    group: list[RawEvent],
    host_spans: dict[int, HostSpan],
    merged_spans: dict[int, HostSpan],
    pid: int,
    tid: int,
    args: dict[str, object],
) -> RawEvent:
    start = min(ev.ts for ev in group)
    end = max(_end(ev) for ev in group)
    # The longest span is the launch's orchestration span, whose args describe
    # the launch rather than one thread's share of it.
    outer = max(group, key=lambda ev: ev.dur or 0.0)
    merged = RawEvent(
        ph="X",
        name=outer.name,
        pid=pid,
        tid=tid,
        ts=start,
        dur=end - start,
        cat=outer.cat,
        args={**outer.args, **args},
        qid=outer.qid,
    )
    span = next(
        (host_spans[id(ev)] for ev in group if id(ev) in host_spans), None
    )
    if span is not None:
        merged_spans[id(merged)] = span
    return merged


def reduce_queue(
    events: list[RawEvent],
    host_spans: dict[int, HostSpan],
    launch_ids: dict[int, LaunchId],
    detail: Detail,
    names: KernelNames,
    mismatched_recordings: AbstractSet[int],
) -> tuple[list[RawEvent], dict[int, HostSpan]]:
    """Reduces one queue's paired events to ``detail``.

    Args:
        events: The queue's events after pairing and launch labeling.
        host_spans: The host op of each attributed event, keyed by ``id()``.
        launch_ids: The launch of each labeled event, keyed by ``id()``.
        detail: How much of the device dump to keep.
        names: Collects the short kernel names across queues.
        mismatched_recordings: Recording ids whose span count on a lane
            disagreed with the launch log, so their occurrences are
            untrustworthy and their cores merge by overlap, not by label.

    Returns:
        The kept events, and the host op of each attributed kept event.
    """
    if detail == "full":
        return events, host_spans

    kept: list[RawEvent] = []
    kernels_by_core: dict[int, list[RawEvent]] = {}
    for ev in events:
        if ev.pid == HOST_LANE_PID:
            if is_kept_host_lane_span(ev.name):
                kept.append(ev)
        elif ev.ph == "X" and is_kernel(ev.name):
            ev.name = names.shorten(ev.name)
            kernels_by_core.setdefault(ev.pid, []).append(ev)
        elif not is_launch_stage(ev.name):
            kept.append(ev)

    per_core: list[RawEvent] = []
    core_spans: dict[int, HostSpan] = {}
    # The launch of each per-core span, from its orchestration span's label.
    core_launch: dict[int, LaunchId] = {}
    for core, spans in kernels_by_core.items():
        for group in _group_overlapping(spans, lambda ev: ev.tid):
            outer = max(group, key=lambda ev: ev.dur or 0.0)
            merged = _merge(
                group,
                host_spans,
                core_spans,
                core,
                outer.tid,
                {"threads": len(group)},
            )
            per_core.append(merged)
            launch = launch_ids.get(id(outer))
            if launch is not None:
                core_launch[id(merged)] = launch

    kept_spans = {
        id(ev): host_spans[id(ev)] for ev in kept if id(ev) in host_spans
    }
    if detail == "core":
        kept_spans.update(core_spans)
        return kept + per_core, kept_spans

    labeled: dict[tuple[str, LaunchId], list[RawEvent]] = {}
    # A flagged recording's occurrences are untrustworthy, so its cores group
    # by overlap within the recording rather than by label.
    mismatched: dict[int, list[RawEvent]] = {}
    unlabeled: list[RawEvent] = []
    for ev in per_core:
        launch = core_launch.get(id(ev))
        if launch is None:
            unlabeled.append(ev)
        elif launch[0] in mismatched_recordings:
            mismatched.setdefault(launch[0], []).append(ev)
        else:
            labeled.setdefault((ev.name, launch), []).append(ev)
    groups = list(labeled.values())
    for spans in mismatched.values():
        groups += _group_overlapping(spans, lambda ev: ev.pid)
    groups += _group_overlapping(unlabeled, lambda ev: ev.pid)
    for group in groups:
        durations = [ev.dur or 0.0 for ev in group]
        merged = _merge(
            group,
            core_spans,
            kept_spans,
            HOST_LANE_PID,
            KERNELS_LANE_TID,
            {
                "cores": len(group),
                "core_dur_min_us": min(durations),
                "core_dur_max_us": max(durations),
            },
        )
        # Each member carries its core's thread count from the core merge,
        # which no longer describes a span covering several cores.
        merged.args.pop("threads", None)
        kept.append(merged)
    return kept, kept_spans
