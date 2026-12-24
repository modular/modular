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

"""Top-level entry points for the deferred accelerator trace transcoder.

Three use cases:

* :func:`merge_from_sidecar` is the one most callers want: point it at the host
  trace the MAX profiler wrote and it reads the ``.qaictrace.json`` sidecar the
  backend left beside it, honours the clock anchor recorded there if any, and
  splices the device spans in.
* :func:`merge_into_trace` / :func:`merge_trace_file` do the same merge when the
  caller already knows the dump directory, so CPU ``Range`` spans and device
  spans share one timeline.
* :func:`convert_run_dir` produces a standalone Kineto/Chrome-trace document
  from a directory of per-queue device dumps — useful for offline inspection.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, TypedDict

from ._attribution import LaunchAttributor, read_launch_logs
from ._clock import measure_anchor
from ._filter import DETAILS, Detail
from ._model import ClockAnchor, QueueTrace
from ._reader import read_run_dir
from ._transcode import DEVICE_PID_BASE, Transcoded, transcode_queues

# Suffix the backend appends to the host trace path to name its sidecar. Must
# match sidecarPath() in max/internal/profiler/lib/RangeKinetoQaic.cpp.
SIDECAR_SUFFIX = ".qaictrace.json"

# Top-level key stamped on a merged document so a repeat merge is refused. Being
# a top-level key rather than a trace event, it never renders as a span.
MERGED_MARKER = "dragonflyDeviceSpansMerged"

# Names the backend used before the plugin was renamed. Traces captured then
# still carry them; the backend deletes a stale legacy sidecar whenever it
# writes a trace, so one found beside a trace belongs to that trace.
LEGACY_SIDECAR_SUFFIX = ".skyetrace.json"
LEGACY_MERGED_MARKER = "skyeDeviceSpansMerged"

# Top-level key recording how many labeled device spans were attributed to a
# host op, so a partially attributed trace is visible as such.
ATTRIBUTION_KEY = "dragonflyLaunchAttribution"

# Top-level key recording how device time was placed on the host timeline.
CLOCK_ANCHOR_KEY = "dragonflyClockAnchor"

# Top-level key mapping each shortened kernel span name to its full signature,
# which is stored once here rather than on every span.
KERNEL_SIGNATURES_KEY = "dragonflyKernelSignatures"

# Top-level key recording the detail the device spans were reduced to.
DETAIL_KEY = "dragonflyDeviceDetail"


class _ClockAnchorMethod(TypedDict):
    method: Literal["given", "submit-pairing", "aligned-earliest"]


class ClockAnchorInfo(_ClockAnchorMethod, total=False):
    """How a merge placed device time, written under ``CLOCK_ANCHOR_KEY``."""

    pairs: int
    """Submissions paired, for ``submit-pairing``."""
    queue_offset_spread_us: float
    """Spread of the per-queue offsets, for ``submit-pairing`` over more than
    one queue."""


# Safe for a device-only trace, which is internally consistent. A merge without
# an anchor uses _align_to_host instead, since the device clock is a different
# epoch.
_IDENTITY_ANCHOR = ClockAnchor(host_us=0.0, device_us=0.0)


def _align_to_host(
    host_events: list[object], queues: list[QueueTrace]
) -> ClockAnchor:
    """Derive an alignment anchor when no true clock sync was captured.

    The device clock is a separate epoch from libkineto's host clock, and they
    can differ by years; merging them unshifted spans that gap, which hangs
    Perfetto/HTA. Since the device work runs inside the host profiling window,
    aligning the earliest device timestamp to the earliest host timestamp puts
    both lanes in one window while preserving device-relative timing. Falls
    back to identity if either side has no numeric timestamps.
    """
    host_ts = [
        e["ts"]
        for e in host_events
        if isinstance(e, dict) and isinstance(e.get("ts"), (int, float))
    ]
    # Metadata and events missing a ts read as 0.0 and would drag the minimum
    # far below the device epoch.
    device_ts = [
        ev.ts
        for q in queues
        for ev in q.events
        if ev.ph in ("B", "X", "I")
        and isinstance(ev.ts, (int, float))
        and ev.ts > 0
    ]
    if not host_ts or not device_ts:
        return _IDENTITY_ANCHOR
    return ClockAnchor(
        host_us=float(min(host_ts)), device_us=float(min(device_ts))
    )


def _check_detail(detail: str, keep_flow: bool) -> None:
    if detail not in DETAILS:
        raise ValueError(
            f"unknown device trace detail {detail!r}; expected one of {DETAILS}"
        )
    # The dump's flows bind to runtime bookkeeping spans, which only full
    # detail keeps, so below it they would point at nothing.
    if keep_flow and detail != "full":
        raise ValueError(
            f"keep_flow needs detail='full', not {detail!r}: the device "
            "dump's flows link spans that reduced detail drops"
        )


def _stamp_device_keys(
    doc: dict[str, object], transcoded: Transcoded, detail: Detail
) -> None:
    doc[DETAIL_KEY] = detail
    if transcoded.kernel_signatures:
        doc[KERNEL_SIGNATURES_KEY] = transcoded.kernel_signatures


def convert_run_dir(
    run_dir: str | Path,
    *,
    anchor: ClockAnchor | None = None,
    keep_flow: bool = False,
    detail: Detail = "launch",
) -> dict[str, object]:
    """Transcode a device trace run directory into a standalone Kineto doc.

    ``detail`` is as for :func:`merge_into_trace`.
    """
    _check_detail(detail, keep_flow)
    transcoded = transcode_queues(
        read_run_dir(run_dir),
        anchor if anchor is not None else _IDENTITY_ANCHOR,
        keep_flow=keep_flow,
        detail=detail,
    )
    doc: dict[str, object] = {
        "schemaVersion": 1,
        "displayTimeUnit": "ns",
        "traceEvents": transcoded.events,
    }
    _stamp_device_keys(doc, transcoded, detail)
    return doc


def _device_pid_base(host_events: list[object]) -> int:
    """Pick a device pid floor that cannot collide with the host trace.

    ``DEVICE_PID_BASE`` clears a typical host pid, but a host configured with a
    large ``/proc/sys/kernel/pid_max`` can issue pids above it, which would put
    a device lane inside a host process's track. Clear the largest pid actually
    present instead. Non-integer pids (libkineto labels its span track
    ``"Spans"``) cannot collide with an int pid and are ignored.
    """
    host_pids = [
        e["pid"]
        for e in host_events
        if isinstance(e, dict)
        and isinstance(e.get("pid"), int)
        and not isinstance(e.get("pid"), bool)
    ]
    if not host_pids:
        return DEVICE_PID_BASE
    return max(DEVICE_PID_BASE, max(host_pids) + 1)


def merge_into_trace(
    host_trace: dict[str, object],
    run_dir: str | Path,
    *,
    anchor: ClockAnchor | None = None,
    keep_flow: bool = False,
    detail: Detail = "launch",
) -> dict[str, object]:
    """Append transcoded device spans to an in-memory libkineto trace doc.

    The host document is mutated in place (and returned) so device tracks join
    the CPU ``Range`` spans already present. Device ``(pid, tid)`` values are
    remapped by the transcoder into a namespace above every pid in
    ``host_trace``, so they cannot collide with the host's own tracks.

    The device dump repeats each kernel launch on every core and hardware
    thread, so ``detail`` sets how much of it to keep: ``"launch"`` gives one
    span per launch, as a GPU trace has; ``"core"`` one span per core per
    launch, to see skew between cores; and ``"full"`` every span in the dump.
    Below ``"full"``, kernels take short names, with the full signatures under
    the ``KERNEL_SIGNATURES_KEY`` top-level key.

    Raises:
        ValueError: If ``host_trace`` has no list-typed ``traceEvents``, if
            it already carries merged device spans (merging twice would double
            every device event), if ``detail`` is unknown, or if ``keep_flow``
            is set below ``"full"`` detail.
    """
    _check_detail(detail, keep_flow)
    events = host_trace.get("traceEvents")
    if not isinstance(events, list):
        raise ValueError(
            "host trace has no 'traceEvents' list to merge device spans into"
        )
    if host_trace.get(MERGED_MARKER) or host_trace.get(LEGACY_MERGED_MARKER):
        raise ValueError(
            "host trace already contains merged device spans; merging again "
            "would duplicate them"
        )
    pid_base = _device_pid_base(events)
    queues = read_run_dir(run_dir)
    logs = read_launch_logs(run_dir)
    base_time_ns = host_trace.get("baseTimeNanoseconds")
    anchor_info: ClockAnchorInfo = {"method": "given"}
    if anchor is None and isinstance(base_time_ns, int):
        measured = measure_anchor(queues, logs.submit_times_ns, base_time_ns)
        if measured is not None:
            anchor = measured.anchor
            anchor_info = {"method": "submit-pairing", "pairs": measured.pairs}
            if measured.queue_offset_spread_us is not None:
                anchor_info["queue_offset_spread_us"] = (
                    measured.queue_offset_spread_us
                )
    if anchor is None:
        anchor = _align_to_host(events, queues)
        anchor_info = {"method": "aligned-earliest"}
    attributor: LaunchAttributor | None = None
    if logs.by_recording and isinstance(base_time_ns, int):
        attributor = LaunchAttributor(events, logs.by_recording, base_time_ns)
    transcoded = transcode_queues(
        queues,
        anchor,
        keep_flow=keep_flow,
        pid_base=pid_base,
        attributor=attributor,
        detail=detail,
    )
    events.extend(transcoded.events)
    host_trace[MERGED_MARKER] = True
    _stamp_device_keys(host_trace, transcoded, detail)
    host_trace[CLOCK_ANCHOR_KEY] = anchor_info
    if attributor is not None:
        host_trace[ATTRIBUTION_KEY] = {
            "labeled_spans": attributor.labeled_spans,
            "attributed_spans": attributor.attributed_spans,
            "mismatched_recordings": len(attributor.mismatched_recordings),
            "malformed_launch_rows": logs.malformed_rows,
        }
    elif logs.malformed_rows:
        host_trace[ATTRIBUTION_KEY] = {
            "labeled_spans": 0,
            "attributed_spans": 0,
            "mismatched_recordings": 0,
            "malformed_launch_rows": logs.malformed_rows,
        }
    return host_trace


def merge_trace_file(
    host_trace_path: str | Path,
    run_dir: str | Path,
    *,
    anchor: ClockAnchor | None = None,
    output_path: str | Path | None = None,
    keep_flow: bool = False,
    detail: Detail = "launch",
) -> Path:
    """Merge device spans into a libkineto trace file on disk.

    Reads the libkineto trace at ``host_trace_path``, splices in the transcoded
    device spans from ``run_dir`` at ``detail`` (see :func:`merge_into_trace`),
    and writes the result to ``output_path`` (or back over ``host_trace_path``
    when omitted). Returns the written path.
    """
    host_trace_path = Path(host_trace_path)
    with host_trace_path.open("r", encoding="utf-8") as fh:
        host_trace = json.load(fh)
    if not isinstance(host_trace, dict):
        raise ValueError(
            f"{host_trace_path}: expected a Kineto object document, got "
            f"{type(host_trace).__name__}"
        )

    merged = merge_into_trace(
        host_trace, run_dir, anchor=anchor, keep_flow=keep_flow, detail=detail
    )

    out = Path(output_path) if output_path is not None else host_trace_path
    with out.open("w", encoding="utf-8") as fh:
        # The default ensure_ascii escapes non-ASCII to surrogate pairs, which
        # Perfetto's importer stalls on.
        json.dump(merged, fh, ensure_ascii=False)
    return out


def merge_from_sidecar(
    host_trace_path: str | Path,
    *,
    output_path: str | Path | None = None,
    keep_flow: bool = False,
    detail: Detail = "launch",
) -> Path | None:
    """Merge a host trace with the device dump its sidecar names.

    The backend writes ``<host_trace_path>.qaictrace.json`` when it armed a
    device for that trace, recording the dump directory and, once the device
    exposes a readable clock, a ``(host, device)`` anchor pair. ``detail`` is
    as for :func:`merge_into_trace`.

    Returns the written path, or ``None`` when there is no sidecar: a trace that
    armed no device is host-only by design, not an error.

    Raises:
        ValueError: If the sidecar exists but is not a JSON object naming a
            ``device_dump_dir``.
    """
    host_trace_path = Path(host_trace_path)
    sidecar = Path(str(host_trace_path) + SIDECAR_SUFFIX)
    if not sidecar.is_file():
        sidecar = Path(str(host_trace_path) + LEGACY_SIDECAR_SUFFIX)
        if not sidecar.is_file():
            return None

    info = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(info, dict) or not isinstance(
        info.get("device_dump_dir"), str
    ):
        raise ValueError(f"{sidecar}: no 'device_dump_dir' string")

    anchor: ClockAnchor | None = None
    raw_anchor = info.get("anchor")
    if isinstance(raw_anchor, dict):
        host_us = raw_anchor.get("host_us")
        device_us = raw_anchor.get("device_us")
        if isinstance(host_us, (int, float)) and isinstance(
            device_us, (int, float)
        ):
            anchor = ClockAnchor(
                host_us=float(host_us), device_us=float(device_us)
            )

    return merge_trace_file(
        host_trace_path,
        info["device_dump_dir"],
        anchor=anchor,
        output_path=output_path,
        keep_flow=keep_flow,
        detail=detail,
    )
