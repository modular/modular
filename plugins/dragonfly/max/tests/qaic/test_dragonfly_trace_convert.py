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

"""Unit tests for the deferred accelerator trace transcoder.

These are pure-Python and hardware-independent: they exercise the transcode
pipeline against synthetic per-queue Chrome-trace dumps shaped like the device
profiler's output (multiple queue files, B/E span pairs, instant + flow events,
role-named spans). A separate hardware-gated test validates a real capture.
"""

from __future__ import annotations

import json
from dataclasses import fields, is_dataclass
from pathlib import Path
from types import UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

import pytest
from dragonfly_profiler import (
    DETAIL_KEY,
    KERNEL_SIGNATURES_KEY,
    SIDECAR_SUFFIX,
    ClockAnchor,
    Detail,
    _model,
    convert_run_dir,
    merge_from_sidecar,
    merge_into_trace,
    merge_trace_file,
)
from dragonfly_profiler.__main__ import main as cli_main
from dragonfly_profiler._categorize import (
    categorize,
    is_device_category,
    short_kernel_name,
)
from dragonfly_profiler._transcode import DEVICE_PID_BASE
from dragonfly_profiler.convert import (
    LEGACY_MERGED_MARKER,
    LEGACY_SIDECAR_SUFFIX,
)


def _write_queue(
    dir_path: Path, qid: str, events: list[dict[str, object]]
) -> None:
    doc = {"displayTimeUnit": "ns", "traceEvents": events}
    (dir_path / f"{qid}.json").write_text(json.dumps(doc), encoding="utf-8")


def _events(trace: dict[str, object]) -> list[dict[str, Any]]:
    events = trace["traceEvents"]
    assert isinstance(events, list)
    return events


def _complete_events(trace: dict[str, object]) -> list[dict[str, Any]]:
    return [e for e in _events(trace) if e.get("ph") == "X"]


def _by_name(trace: dict[str, object], name: str) -> list[dict[str, Any]]:
    return [e for e in _events(trace) if e.get("name") == name]


# JSON primitives, plus ``object`` as the opaque "any JSON value" escape hatch
# a Chrome-trace event's ``args`` payload needs -- the transcoder passes that
# mapping through without inspecting its values.
_JSON_SCALARS = (str, int, float, bool, type(None), object)


def _is_json_shaped(ann: object) -> bool:
    if ann in _JSON_SCALARS:
        return True
    origin = get_origin(ann)
    if origin is dict:
        key, value = get_args(ann)
        return key is str and _is_json_shaped(value)
    if origin is list:
        (item,) = get_args(ann)
        return _is_json_shaped(item) or _is_model_dataclass(item)
    if origin in (Union, UnionType):
        return all(_is_json_shaped(a) for a in get_args(ann))
    return False


def _is_model_dataclass(obj: object) -> bool:
    return (
        isinstance(obj, type)
        and is_dataclass(obj)
        and obj.__module__ == _model.__name__
    )


def test_model_types_stay_json_shaped() -> None:
    """Enforces the field-shape rule _model's docstring states.

    A field needing conversion logic to serialize would pull the intermediate
    representation away from the on-disk event dicts, which is what keeps the
    reader and emitter cheap to test. Nested model types are covered because
    each is discovered and checked in its own right.
    """
    models = [obj for obj in vars(_model).values() if _is_model_dataclass(obj)]

    # Guards against a vacuous pass if discovery breaks; not an exhaustive list.
    discovered = {m.__name__ for m in models}
    assert {"ClockAnchor", "RawEvent", "QueueTrace"} <= discovered, (
        f"dataclass discovery found only {sorted(discovered)}"
    )

    for model in models:
        hints = get_type_hints(model)
        for f in fields(model):
            ann = hints[f.name]
            assert _is_json_shaped(ann), (
                f"{model.__name__}.{f.name} is annotated {ann!r}, which is not"
                " JSON-shaped; see the rule in dragonfly_profiler/_model.py"
            )


@pytest.mark.parametrize(
    ("name", "expected", "is_device"),
    [
        ("C-Exec_matmul_kernel", "kernel", True),
        ("C-Prep", "kernel", True),
        ("C-Cleanup", "kernel", True),
        ("COPY_BUFFER_CMD", "gpu_memcpy", True),
        ("BUFFER_OP_MEMCPY", "gpu_memcpy", True),
        # A memset is device work but not a transfer.
        ("BUFFER_OP_MEMSET", "gpu_memset", True),
        ("CMD_BUFFERS_SUBMIT", "cuda_runtime", False),
        ("SEMAPHORE_WAIT_START", "cpu_op", False),
        ("something_unknown", "cpu_op", False),
    ],
)
def test_categorize(name: str, expected: str, is_device: bool) -> None:
    assert categorize(name) == expected
    assert is_device_category(expected) is is_device


def test_multiple_queue_files_are_merged(tmp_path: Path) -> None:
    _write_queue(
        tmp_path,
        "q0",
        [
            {"ph": "B", "name": "C-Exec_k0", "pid": 1, "tid": 0, "ts": 10.0},
            {"ph": "E", "name": "C-Exec_k0", "pid": 1, "tid": 0, "ts": 20.0},
        ],
    )
    _write_queue(
        tmp_path,
        "q1",
        [
            {"ph": "B", "name": "C-Exec_k1", "pid": 1, "tid": 0, "ts": 30.0},
            {"ph": "E", "name": "C-Exec_k1", "pid": 1, "tid": 0, "ts": 55.0},
        ],
    )
    trace = convert_run_dir(tmp_path)
    completes = _complete_events(trace)
    names = {e["name"] for e in completes}
    assert names == {"C-Exec_k0", "C-Exec_k1"}
    # Distinct queues -> distinct device processes (pids).
    pids = {e["pid"] for e in completes}
    assert len(pids) == 2


def test_empty_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        convert_run_dir(tmp_path)


def test_begin_end_pairs_into_complete_with_duration(tmp_path: Path) -> None:
    _write_queue(
        tmp_path,
        "q0",
        [
            {"ph": "B", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 100.0},
            {"ph": "E", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 175.0},
        ],
    )
    trace = convert_run_dir(tmp_path)
    (ev,) = _complete_events(trace)
    assert ev["ts"] == 100.0
    assert ev["dur"] == 75.0


def test_same_name_concurrent_on_two_threads_pairs_positionally(
    tmp_path: Path,
) -> None:
    """The same span name open on two threads must pair per-(pid,tid), not by
    name. An outer orchestration lane (tid 0) wraps an inner exec lane (tid 1),
    both named C-Exec_k; name-matching would swap their ends and corrupt both
    durations.
    """
    _write_queue(
        tmp_path,
        "q0",
        [
            {"ph": "B", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 0.0},
            {"ph": "B", "name": "C-Exec_k", "pid": 1, "tid": 1, "ts": 5.0},
            {"ph": "E", "name": "C-Exec_k", "pid": 1, "tid": 1, "ts": 15.0},
            {"ph": "E", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 100.0},
        ],
    )
    trace = convert_run_dir(tmp_path, detail="full")
    durations = sorted(e["dur"] for e in _complete_events(trace))
    # inner: 15-5=10 (tid1), outer: 100-0=100 (tid0)
    assert durations == [10.0, 100.0]


def test_nested_begin_end_lifo(tmp_path: Path) -> None:
    _write_queue(
        tmp_path,
        "q0",
        [
            {"ph": "B", "name": "outer", "pid": 1, "tid": 0, "ts": 0.0},
            {"ph": "B", "name": "inner", "pid": 1, "tid": 0, "ts": 10.0},
            {"ph": "E", "name": "inner", "pid": 1, "tid": 0, "ts": 20.0},
            {"ph": "E", "name": "outer", "pid": 1, "tid": 0, "ts": 40.0},
        ],
    )
    trace = convert_run_dir(tmp_path)
    got = {e["name"]: e["dur"] for e in _complete_events(trace)}
    assert got == {"inner": 10.0, "outer": 40.0}


def test_dangling_begin_and_end_are_dropped(tmp_path: Path) -> None:
    _write_queue(
        tmp_path,
        "q0",
        [
            {"ph": "E", "name": "orphan_end", "pid": 1, "tid": 0, "ts": 5.0},
            {"ph": "B", "name": "orphan_begin", "pid": 1, "tid": 0, "ts": 10.0},
        ],
    )
    trace = convert_run_dir(tmp_path)
    assert _complete_events(trace) == []


def test_instant_kept_flow_dropped(tmp_path: Path) -> None:
    _write_queue(
        tmp_path,
        "q0",
        [
            {
                "ph": "I",
                "name": "SEMAPHORE_SIGNALED",
                "pid": 0,
                "tid": 0,
                "ts": 1.0,
            },
            {
                "ph": "s",
                "name": "CMD_BUFFER_THREAD_WAIT",
                "pid": 0,
                "tid": 0,
                "ts": 2.0,
                "id": "1",
            },
            {
                "ph": "f",
                "name": "CMD_BUFFER_THREAD_WAIT",
                "pid": 0,
                "tid": 0,
                "ts": 3.0,
                "id": "1",
            },
        ],
    )
    trace = convert_run_dir(tmp_path, detail="full")
    phases = {e["ph"] for e in _events(trace) if e["ph"] != "M"}
    assert "I" in phases
    assert "s" not in phases and "f" not in phases

    kept = convert_run_dir(tmp_path, keep_flow=True, detail="full")
    phases_kept = {e["ph"] for e in _events(kept)}
    assert {"s", "f"} <= phases_kept


def test_clock_anchor_offset_applied(tmp_path: Path) -> None:
    _write_queue(
        tmp_path,
        "q0",
        [
            {"ph": "B", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 1000.0},
            {"ph": "E", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 1010.0},
        ],
    )
    # host = device + 500
    anchor = ClockAnchor(host_us=1500.0, device_us=1000.0)
    trace = convert_run_dir(tmp_path, anchor=anchor)
    (ev,) = _complete_events(trace)
    assert ev["ts"] == 1500.0
    assert ev["dur"] == 10.0  # duration is invariant under a constant offset


def test_device_events_get_stream_and_device_args(tmp_path: Path) -> None:
    _write_queue(
        tmp_path,
        "q0",
        [
            {"ph": "B", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 0.0},
            {"ph": "E", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 10.0},
        ],
    )
    trace = convert_run_dir(tmp_path)
    (ev,) = _complete_events(trace)
    assert isinstance(ev["args"], dict)
    assert ev["args"].get("stream", 0) >= 1
    # One physical accelerator: lanes are separated by `stream`, not by
    # pretending each is its own device.
    assert ev["args"]["device"] == 0


def test_all_lanes_share_one_device_id(tmp_path: Path) -> None:
    """Lanes are separated by ``stream``, not by a device id each.

    MXTOOLS-589 will narrow this to one accelerator's dumps.
    """
    for qid in ("q0", "q1"):
        _write_queue(
            tmp_path,
            qid,
            [
                {"ph": "B", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 0.0},
                {"ph": "E", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 10.0},
            ],
        )
    trace = convert_run_dir(tmp_path)
    completes = _complete_events(trace)
    assert len(completes) == 2
    assert {e["args"]["device"] for e in completes} == {0}
    assert len({e["args"]["stream"] for e in completes}) == 2


def test_metadata_events_name_device_tracks(tmp_path: Path) -> None:
    _write_queue(
        tmp_path,
        "q0",
        [
            {"ph": "B", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 0.0},
            {"ph": "E", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 10.0},
        ],
    )
    trace = convert_run_dir(tmp_path)
    meta = [e for e in _events(trace) if e["ph"] == "M"]
    kinds = {e["name"] for e in meta}
    assert "process_name" in kinds
    assert "thread_name" in kinds


def _host_trace() -> dict[str, object]:
    return {
        "schemaVersion": 1,
        "traceEvents": [
            # A CPU Range span on a real OS pid/tid, as the profiler emits.
            {
                "ph": "X",
                "name": "graph.execute",
                "cat": "user_annotation",
                "pid": 4321,
                "tid": 4321,
                "ts": 0.0,
                "dur": 500.0,
            },
        ],
    }


def test_merge_appends_device_spans_without_pid_collision(
    tmp_path: Path,
) -> None:
    _write_queue(
        tmp_path,
        "q0",
        [
            {"ph": "B", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 0.0},
            {"ph": "E", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 10.0},
        ],
    )
    host = _host_trace()
    merged = merge_into_trace(host, tmp_path)
    assert any(e["name"] == "graph.execute" for e in _events(merged))
    device = [e for e in _events(merged) if e.get("name") == "C-Exec_k"]
    assert device and all(e["pid"] >= DEVICE_PID_BASE for e in device)
    assert all(e["pid"] != 4321 for e in device)


def test_merge_into_trace_rejects_bad_host(tmp_path: Path) -> None:
    _write_queue(
        tmp_path,
        "q0",
        [{"ph": "I", "name": "x", "pid": 0, "tid": 0, "ts": 0.0}],
    )
    with pytest.raises(ValueError):
        merge_into_trace({"no": "events"}, tmp_path)


def _one_kernel_queue(dir_path: Path, qid: str = "q0") -> None:
    _write_queue(
        dir_path,
        qid,
        [
            {"ph": "B", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 0.0},
            {"ph": "E", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 10.0},
        ],
    )


def test_device_pids_clear_a_host_pid_above_the_default_base(
    tmp_path: Path,
) -> None:
    """A host pid above DEVICE_PID_BASE must still not collide.

    A host with ``/proc/sys/kernel/pid_max`` at 4194304 can issue one, which
    would land a device lane inside a host process's track.
    """
    _one_kernel_queue(tmp_path)
    big = DEVICE_PID_BASE + 4_000
    host: dict[str, object] = {
        "traceEvents": [
            {
                "ph": "X",
                "name": "graph.execute",
                "cat": "user_annotation",
                "pid": big,
                "tid": big,
                "ts": 0.0,
                "dur": 500.0,
            },
            # libkineto names its span track with a string pid; it cannot
            # collide with an int pid and must not perturb the floor.
            {
                "ph": "M",
                "name": "process_sort_index",
                "pid": "Spans",
                "tid": "0",
                "args": {"sort_index": 1},
            },
        ]
    }
    merged = merge_into_trace(host, tmp_path)
    device = [e for e in _events(merged) if e.get("name") == "C-Exec_k"]
    assert device and all(e["pid"] > big for e in device)
    # Stream ids stay 1-based off whatever floor was chosen.
    assert all(e["args"]["stream"] >= 1 for e in device)


def test_merging_twice_is_refused(tmp_path: Path) -> None:
    """Re-merging would double every device span, so it must not be silent."""
    _one_kernel_queue(tmp_path)
    merged = merge_into_trace(_host_trace(), tmp_path)
    before = len(_events(merged))
    with pytest.raises(ValueError, match="already contains merged device"):
        merge_into_trace(merged, tmp_path)
    assert len(_events(merged)) == before


def test_merge_from_sidecar_without_sidecar_is_a_noop(tmp_path: Path) -> None:
    """A trace that armed no device is host-only by design, not an error."""
    host_path = tmp_path / "max-trace.json"
    host_path.write_text(json.dumps(_host_trace()), encoding="utf-8")
    assert merge_from_sidecar(host_path) is None


def test_merge_from_sidecar_honours_the_recorded_anchor(tmp_path: Path) -> None:
    """A recorded anchor wins over the start-to-start fallback."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_queue(
        run_dir,
        "q0",
        [
            {"ph": "B", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 1000.0},
            {"ph": "E", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 1010.0},
        ],
    )
    host_path = tmp_path / "max-trace.json"
    host_path.write_text(json.dumps(_host_trace()), encoding="utf-8")
    Path(str(host_path) + SIDECAR_SUFFIX).write_text(
        json.dumps(
            {
                "device_dump_dir": str(run_dir),
                "anchor": {"host_us": 5000, "device_us": 1000},
            }
        ),
        encoding="utf-8",
    )

    out = merge_from_sidecar(host_path)
    assert out == host_path
    merged = json.loads(host_path.read_text(encoding="utf-8"))
    kernels = [e for e in merged["traceEvents"] if e.get("cat") == "kernel"]
    # host = device + (5000 - 1000); start-to-start alignment would put this
    # kernel at the host trace's own earliest ts (0.0) instead.
    assert [e["ts"] for e in kernels] == [5000.0]


def test_merge_from_sidecar_reads_a_legacy_sidecar(tmp_path: Path) -> None:
    """A trace captured before the rename names its dump in the old sidecar."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_queue(
        run_dir,
        "q0",
        [
            {"ph": "B", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 1000.0},
            {"ph": "E", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 1010.0},
        ],
    )
    host_path = tmp_path / "max-trace.json"
    host_path.write_text(json.dumps(_host_trace()), encoding="utf-8")
    Path(str(host_path) + LEGACY_SIDECAR_SUFFIX).write_text(
        json.dumps({"device_dump_dir": str(run_dir)}), encoding="utf-8"
    )

    assert merge_from_sidecar(host_path) == host_path
    merged = json.loads(host_path.read_text(encoding="utf-8"))
    assert any(e.get("cat") == "kernel" for e in merged["traceEvents"])


def test_merging_a_legacy_merged_trace_is_refused(tmp_path: Path) -> None:
    """A trace merged before the rename carries the old marker."""
    _one_kernel_queue(tmp_path)
    host = _host_trace()
    host[LEGACY_MERGED_MARKER] = True
    with pytest.raises(ValueError, match="already contains merged device"):
        merge_into_trace(host, tmp_path)


def test_merge_trace_file_roundtrip(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_queue(
        run_dir,
        "q0",
        [
            {"ph": "B", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 0.0},
            {"ph": "E", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 10.0},
        ],
    )
    host_path = tmp_path / "max-trace.json"
    host_path.write_text(json.dumps(_host_trace()), encoding="utf-8")

    out = merge_trace_file(host_path, run_dir)
    assert out == host_path
    merged = json.loads(host_path.read_text(encoding="utf-8"))
    assert any(e.get("name") == "C-Exec_k" for e in merged["traceEvents"])
    assert any(e.get("name") == "graph.execute" for e in merged["traceEvents"])


# A faithful slice of an on-device TRACE dump: quoted-string microsecond
# timestamps (with sub-µs decimals on the host lane, integer on the device
# lane), a pre-set "jit" category, host lane pid 0 / device lane pid 1, the
# same exec span open on two device threads at once, a DMA copy, and process
# metadata that names the device lane with a vendor-internal label.
_REAL_EVENTS: list[dict[str, object]] = [
    {
        "cat": "jit",
        "name": "process_name",
        "ph": "M",
        "pid": 0,
        "args": {"name": "Host"},
    },
    {
        "cat": "jit",
        "name": "process_name",
        "ph": "M",
        "pid": 1,
        "args": {"name": "NSP_0"},
    },
    {
        "cat": "jit",
        "name": "CMD_BUFFERS_SUBMIT",
        "ph": "B",
        "pid": 0,
        "tid": 0,
        "ts": "205173025996600.062500",
    },
    {
        "cat": "jit",
        "name": "CMD_BUFFERS_SUBMIT",
        "ph": "E",
        "pid": 0,
        "tid": 0,
        "ts": "205173025996604.562500",
    },
    {
        "cat": "jit",
        "name": "SEMAPHORE_WAIT_START",
        "ph": "I",
        "pid": 0,
        "tid": 0,
        "ts": "205173025996605.468750",
    },
    {
        "cat": "jit",
        "id": 0,
        "name": "CMD_BUFFER_PREP_THREAD_WAIT",
        "ph": "s",
        "pid": 0,
        "tid": 1,
        "ts": "205173025996632.812500",
    },
    {
        "cat": "jit",
        "id": 0,
        "name": "CMD_BUFFER_PREP_THREAD_WAIT",
        "ph": "f",
        "pid": 0,
        "tid": 2,
        "ts": "205173025996646.437500",
    },
    {
        "cat": "jit",
        "name": "SUBMIT_KERNEL_IOCTL",
        "ph": "B",
        "pid": 0,
        "tid": 2,
        "ts": "205173025996739.812500",
    },
    {
        "cat": "jit",
        "name": "SUBMIT_KERNEL_IOCTL",
        "ph": "E",
        "pid": 0,
        "tid": 2,
        "ts": "205173025996754.437500",
    },
    {
        "cat": "jit",
        "name": "COPY_BUFFER_CMD",
        "ph": "B",
        "pid": 0,
        "tid": 2,
        "ts": "205173025996755.000000",
        "args": {"dir": "H2D", "size": 4096},
    },
    {
        "cat": "jit",
        "name": "COPY_BUFFER_CMD",
        "ph": "E",
        "pid": 0,
        "tid": 2,
        "ts": "205173025996760.000000",
    },
    {
        "cat": "jit",
        "name": "C-Prep",
        "ph": "B",
        "pid": 1,
        "tid": 5,
        "ts": "205173025996801",
    },
    {
        "cat": "jit",
        "name": "C-Prep",
        "ph": "E",
        "pid": 1,
        "tid": 5,
        "ts": "205173025996893",
    },
    {
        "cat": "jit",
        "name": "C-Exec_SingleThreadElemWiseMuladd",
        "ph": "B",
        "pid": 1,
        "tid": 5,
        "ts": "205173025996893",
    },
    {
        "cat": "jit",
        "name": "C-Exec_SingleThreadElemWiseMuladd",
        "ph": "B",
        "pid": 1,
        "tid": 0,
        "ts": "205173025996898",
    },
    {
        "cat": "jit",
        "name": "C-Exec_SingleThreadElemWiseMuladd",
        "ph": "E",
        "pid": 1,
        "tid": 0,
        "ts": "205173025996950",
    },
    {
        "cat": "jit",
        "name": "C-Exec_SingleThreadElemWiseMuladd",
        "ph": "E",
        "pid": 1,
        "tid": 5,
        "ts": "205173025996954",
    },
    {
        "cat": "jit",
        "name": "C-Cleanup",
        "ph": "B",
        "pid": 1,
        "tid": 5,
        "ts": "205173025996954",
    },
    {
        "cat": "jit",
        "name": "C-Cleanup",
        "ph": "E",
        "pid": 1,
        "tid": 5,
        "ts": "205173025996970",
    },
]


def test_real_capture_slice_transcodes(tmp_path: Path) -> None:
    _write_queue(tmp_path, "0_device_0", _REAL_EVENTS)
    trace = convert_run_dir(tmp_path, detail="full")
    events = _events(trace)

    submit = _by_name(trace, "CMD_BUFFERS_SUBMIT")
    assert submit and submit[0]["ph"] == "X"
    assert submit[0]["dur"] == pytest.approx(4.5, abs=0.1)

    # Open on two device threads at once; durations must not swap.
    execs = _by_name(trace, "C-Exec_SingleThreadElemWiseMuladd")
    assert sorted(e["dur"] for e in execs) == pytest.approx([52.0, 61.0])
    assert all(e["cat"] == "kernel" for e in execs)
    assert all(e["args"].get("stream", 0) >= 1 for e in execs)

    copies = _by_name(trace, "COPY_BUFFER_CMD")
    assert copies and all(e["cat"] == "gpu_memcpy" for e in copies)

    assert _by_name(trace, "SUBMIT_KERNEL_IOCTL")[0]["cat"] == "cuda_runtime"

    # The vendor-internal lane label must not reach the output.
    blob = json.dumps(trace)
    assert "NSP_0" not in blob
    meta_names = {
        e["args"]["name"]
        for e in events
        if e["ph"] == "M" and e["name"] == "process_name"
    }
    assert any("Device core" in n for n in meta_names)


def test_merge_auto_aligns_device_epoch_to_host(tmp_path: Path) -> None:
    """Device clock is a far epoch from the host; merge must collapse the gap.

    Left unshifted, the ~2e14 us device epoch against the ~3.8e11 us host
    clock would make the trace span years and hang Perfetto/HTA.
    """
    dev_epoch = 205_519_246_000_000.0
    _write_queue(
        tmp_path,
        "q0",
        [
            # Device metadata with ts 0 must NOT drag the alignment min to ~0.
            {
                "ph": "M",
                "name": "process_name",
                "pid": 1,
                "tid": 0,
                "args": {"name": "NSP_0"},
            },
            {
                "ph": "B",
                "name": "C-Exec_k",
                "pid": 1,
                "tid": 0,
                "ts": dev_epoch,
            },
            {
                "ph": "E",
                "name": "C-Exec_k",
                "pid": 1,
                "tid": 0,
                "ts": dev_epoch + 1000.0,
            },
        ],
    )
    host_ts = 388_258_733_722.0
    host_trace: dict[str, object] = {
        "traceEvents": [
            {
                "ph": "X",
                "name": "range",
                "cat": "user_annotation",
                "pid": 42,
                "tid": 42,
                "ts": host_ts,
                "dur": 5000.0,
            },
        ]
    }
    merged = merge_into_trace(host_trace, tmp_path)
    ts = [
        e["ts"]
        for e in _events(merged)
        if isinstance(e, dict) and isinstance(e.get("ts"), (int, float))
    ]
    # Span must be the ~1ms device window, not the ~2e14 epoch gap.
    assert max(ts) - min(ts) < 1_000_000, "epoch gap not collapsed"
    kernels = [
        e
        for e in _events(merged)
        if isinstance(e, dict) and e.get("cat") == "kernel"
    ]
    assert kernels and abs(kernels[0]["ts"] - host_ts) < 1.0


def test_merge_trace_file_writes_raw_utf8_not_surrogate(tmp_path: Path) -> None:
    """Non-ASCII (e.g. emoji thread names) must stay raw UTF-8 on disk.

    Perfetto's JSON importer stalls on the surrogate pairs that json.dump's
    default ensure_ascii=True writes.
    """
    _write_queue(
        tmp_path,
        "q0",
        [
            {"ph": "B", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 0.0},
            {"ph": "E", "name": "C-Exec_k", "pid": 1, "tid": 0, "ts": 10.0},
        ],
    )
    fire = "\U0001f525"
    host = tmp_path / "host.json"
    host.write_text(
        json.dumps(
            {
                "traceEvents": [
                    {
                        "ph": "M",
                        "name": "thread_name",
                        "pid": 7,
                        "tid": 7,
                        "args": {"name": "thread (" + fire + " Fire)"},
                    },
                    {
                        "ph": "X",
                        "name": "r",
                        "pid": 7,
                        "tid": 7,
                        "ts": 0.0,
                        "dur": 5.0,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    out = merge_trace_file(host, tmp_path)
    raw = Path(out).read_bytes()
    assert rb"\ud83d" not in raw, "emoji was escaped to a surrogate pair"
    assert fire.encode("utf-8") in raw, "emoji not preserved as UTF-8"


_BASE_NS = 1_000_000_000_000
_HOST_TID = 77


def _op(name: str, ext: int, ts: float, dur: float) -> dict[str, object]:
    return {
        "ph": "X",
        "name": name,
        "cat": "user_annotation",
        "pid": 4321,
        "tid": _HOST_TID,
        "ts": ts,
        "dur": dur,
        "args": {"External id": ext},
    }


def _launch_log(dir_path: Path, rows: list[tuple[int, float, int]]) -> None:
    """Writes a launch log; each row is (recording id, host µs, thread id)."""
    lines = ["# recording_id\thost_epoch_ns\tthread_id"]
    lines += [
        f"{rec}\t{int(_BASE_NS + host_us * 1000)}\t{tid}"
        for rec, host_us, tid in rows
    ]
    (dir_path / "launches_q0_1.tsv").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def _span(
    name: str, pid: int, ts: float, dur: float
) -> list[dict[str, object]]:
    return [
        {"ph": "B", "name": name, "pid": pid, "tid": 0, "ts": ts},
        {"ph": "E", "name": name, "pid": pid, "tid": 0, "ts": ts + dur},
    ]


def _attribution_case(
    tmp_path: Path, detail: Detail = "launch"
) -> dict[str, object]:
    # Recording 7 is replayed under two different ops; recording 8 launches
    # once inside a nested op and once in its parent; recording 9 is
    # submitted from a thread with no open op.
    host = {
        "schemaVersion": 1,
        "baseTimeNanoseconds": _BASE_NS,
        "traceEvents": [
            _op("op_a", 1, 100.0, 50.0),
            _op("op_b", 2, 200.0, 50.0),
            _op("outer", 3, 300.0, 100.0),
            _op("inner", 4, 320.0, 20.0),
        ],
    }
    _launch_log(
        tmp_path,
        [
            (7, 110.0, _HOST_TID),
            (7, 210.0, _HOST_TID),
            (8, 330.0, _HOST_TID),
            (8, 390.0, _HOST_TID),
            (9, 120.0, 99),
        ],
    )
    device: list[dict[str, object]] = []
    for core in (1, 2):
        device += _span("C-Exec_k#r7", core, 1000.0 + core, 5.0)
        device += _span("C-Exec_k#r7", core, 1100.0 + core, 5.0)
    device += _span("C-Exec_m#r8", 1, 1200.0, 5.0)
    device += _span("C-Exec_m#r8", 1, 1300.0, 5.0)
    device += _span("C-Exec_n#r9", 1, 1400.0, 5.0)
    _write_queue(tmp_path, "q0", device)
    return merge_into_trace(
        host, tmp_path, anchor=ClockAnchor(0.0, 0.0), detail=detail
    )


def _kernels(trace: dict[str, object], name: str) -> list[dict[str, Any]]:
    return sorted(
        (e for e in _complete_events(trace) if e["name"] == name),
        key=lambda e: (e["ts"], e["pid"]),
    )


def test_launches_take_the_external_id_of_their_host_op(
    tmp_path: Path,
) -> None:
    merged = _attribution_case(tmp_path)
    k = _kernels(merged, "C-Exec_k")
    # The two cores of each launch merge into one span.
    assert [e["args"].get("External id") for e in k] == [1, 2]
    assert [e["args"]["cores"] for e in k] == [2, 2]
    m = _kernels(merged, "C-Exec_m")
    assert [e["args"].get("External id") for e in m] == [4, 3]
    (n,) = _kernels(merged, "C-Exec_n")
    assert "External id" not in n["args"]
    assert not any("#r" in str(e.get("name")) for e in _events(merged))
    assert merged["dragonflyLaunchAttribution"] == {
        "labeled_spans": 7,
        "attributed_spans": 6,
        "mismatched_recordings": 0,
        "malformed_launch_rows": 0,
    }


def test_attributed_ops_get_a_device_lane_and_flow_ends(
    tmp_path: Path,
) -> None:
    merged = _attribution_case(tmp_path)
    ops = {
        e["args"]["External id"]: e
        for e in _events(merged)
        if e.get("cat") == "gpu_user_annotation"
    }
    assert {ext: e["name"] for ext, e in ops.items()} == {
        1: "op_a",
        2: "op_b",
        3: "outer",
        4: "inner",
    }
    # op_a covers both cores of its launch: 1001..1007.
    assert ops[1]["ts"] == 1001.0 and ops[1]["dur"] == 6.0
    flows = [e for e in _events(merged) if e.get("ph") == "f"]
    assert sorted(e["id"] for e in flows) == [1, 2, 3, 4]
    lanes = [
        e["args"]["name"]
        for e in _events(merged)
        if e.get("name") == "thread_name"
    ]
    assert "MAX ops" in lanes


def _correlated(
    name: str, ext: int, ts: float, dur: float
) -> dict[str, object]:
    ev = _op(name, ext, ts, dur)
    ev["args"] = {"External id": ext, "correlated": True}
    return ev


def test_launches_take_the_innermost_correlated_range(tmp_path: Path) -> None:
    # Recording 7 is submitted inside span-only ranges nested in an op, one of
    # them plain-named; recording 8 inside a correlated range whose name looks
    # like a runtime function; recording 9 inside span-only ranges alone.
    host = {
        "schemaVersion": 1,
        "baseTimeNanoseconds": _BASE_NS,
        "traceEvents": [
            _correlated("matmul", 1, 100.0, 50.0),
            _op("Invoke Mojo function", 2, 102.0, 45.0),
            _op("QAICDeviceContext::submitRecorded", 3, 108.0, 4.0),
            _correlated("ModelHandle::executeDeviceTensors", 4, 200.0, 20.0),
            _op("QAICDeviceContext::submitRecorded", 5, 205.0, 5.0),
            _op(
                "AsyncRT_DeviceContext_qaic_enqueueJitFunction", 6, 300.0, 20.0
            ),
            _op("QAICDeviceContext::submitRecorded", 7, 305.0, 5.0),
        ],
    }
    _launch_log(
        tmp_path,
        [(7, 110.0, _HOST_TID), (8, 207.0, _HOST_TID), (9, 307.0, _HOST_TID)],
    )
    _write_queue(
        tmp_path,
        "q0",
        _span("C-Exec_k#r7", 1, 1000.0, 5.0)
        + _span("C-Exec_m#r8", 1, 1100.0, 5.0)
        + _span("C-Exec_n#r9", 1, 1200.0, 5.0),
    )
    merged = merge_into_trace(host, tmp_path, anchor=ClockAnchor(0.0, 0.0))
    (k,) = _kernels(merged, "C-Exec_k")
    assert k["args"]["External id"] == 1
    # A correlated range claims device work, whatever its name.
    (m,) = _kernels(merged, "C-Exec_m")
    assert m["args"]["External id"] == 4
    # With no correlated range around it, a launch keeps its innermost range.
    (n,) = _kernels(merged, "C-Exec_n")
    assert n["args"]["External id"] == 7
    ops = {
        e["args"]["External id"]: e["name"]
        for e in _events(merged)
        if e.get("cat") == "gpu_user_annotation"
    }
    assert ops == {
        1: "matmul",
        4: "ModelHandle::executeDeviceTensors",
        7: "QAICDeviceContext::submitRecorded",
    }
    attribution = merged["dragonflyLaunchAttribution"]
    assert isinstance(attribution, dict)
    assert attribution["attributed_spans"] == 3


def test_recording_suffix_is_stripped_without_a_launch_log(
    tmp_path: Path,
) -> None:
    _write_queue(tmp_path, "q0", _span("C-Exec_k#r7", 1, 0.0, 5.0))
    merged = merge_into_trace(_host_trace(), tmp_path)
    (k,) = _kernels(merged, "C-Exec_k")
    assert "External id" not in k["args"]
    assert "dragonflyLaunchAttribution" not in merged


def test_a_lane_missing_a_launch_is_flagged(tmp_path: Path) -> None:
    host = {
        "schemaVersion": 1,
        "baseTimeNanoseconds": _BASE_NS,
        "traceEvents": [
            _op("op_a", 1, 100.0, 50.0),
            _op("op_b", 2, 200.0, 50.0),
        ],
    }
    _launch_log(tmp_path, [(7, 110.0, _HOST_TID), (7, 210.0, _HOST_TID)])
    # Core 2 dropped its first span of recording 7.
    device = _span("C-Exec_k#r7", 1, 1000.0, 5.0)
    device += _span("C-Exec_k#r7", 1, 1100.0, 5.0)
    device += _span("C-Exec_k#r7", 2, 1101.0, 5.0)
    _write_queue(tmp_path, "q0", device)
    merged = merge_into_trace(host, tmp_path, anchor=ClockAnchor(0.0, 0.0))
    attribution = merged["dragonflyLaunchAttribution"]
    assert isinstance(attribution, dict)
    assert attribution["mismatched_recordings"] == 1


def test_a_flagged_recording_merges_by_overlap_not_occurrence(
    tmp_path: Path,
) -> None:
    """A truncated core dump shifts every occurrence after the cut, so
    grouping by label would join two different launches into one span that
    covers the idle gap between them. The flagged recording's cores must
    group by overlap instead.
    """
    host = {
        "schemaVersion": 1,
        "baseTimeNanoseconds": _BASE_NS,
        "traceEvents": [
            _op("op_a", 1, 100.0, 50.0),
            _op("op_b", 2, 200.0, 50.0),
        ],
    }
    _launch_log(tmp_path, [(7, 110.0, _HOST_TID), (7, 210.0, _HOST_TID)])
    # Core 2 dropped its first span of recording 7.
    device = _span("C-Exec_k#r7", 1, 1000.0, 5.0)
    device += _span("C-Exec_k#r7", 1, 1100.0, 5.0)
    device += _span("C-Exec_k#r7", 2, 1101.0, 5.0)
    _write_queue(tmp_path, "q0", device)
    merged = merge_into_trace(host, tmp_path, anchor=ClockAnchor(0.0, 0.0))
    k = _kernels(merged, "C-Exec_k")
    # The first launch ran on core 1 alone; the second still merges the two
    # cores that ran it. Label grouping would instead report one 106 µs
    # launch spanning both.
    assert [(e["ts"], e["dur"], e["args"]["cores"]) for e in k] == [
        (1000.0, 5.0, 1),
        (1100.0, 6.0, 2),
    ]
    assert [e["args"].get("External id") for e in k] == [1, 2]


def test_spans_of_a_recording_with_no_logged_submission_are_flagged(
    tmp_path: Path,
) -> None:
    host = {
        "schemaVersion": 1,
        "baseTimeNanoseconds": _BASE_NS,
        "traceEvents": [_op("op_a", 1, 100.0, 50.0)],
    }
    _launch_log(tmp_path, [(7, 110.0, _HOST_TID)])
    # Recording 8 ran in the dump but was submitted outside the session.
    device = _span("C-Exec_k#r7", 1, 1000.0, 5.0)
    device += _span("C-Exec_m#r8", 1, 900.0, 5.0)
    _write_queue(tmp_path, "q0", device)
    merged = merge_into_trace(host, tmp_path, anchor=ClockAnchor(0.0, 0.0))
    attribution = merged["dragonflyLaunchAttribution"]
    assert isinstance(attribution, dict)
    assert attribution["mismatched_recordings"] == 1


def test_a_truncated_launch_log_row_is_skipped(tmp_path: Path) -> None:
    host = {
        "schemaVersion": 1,
        "baseTimeNanoseconds": _BASE_NS,
        "traceEvents": [_op("op_a", 1, 100.0, 50.0)],
    }
    _launch_log(tmp_path, [(7, 110.0, _HOST_TID)])
    # A teardown write cut short mid-row.
    with (tmp_path / "launches_q0_1.tsv").open("a", encoding="utf-8") as f:
        f.write("7\t17000")
    _write_queue(tmp_path, "q0", _span("C-Exec_k#r7", 1, 1000.0, 5.0))
    merged = merge_into_trace(host, tmp_path, anchor=ClockAnchor(0.0, 0.0))
    (k,) = _kernels(merged, "C-Exec_k")
    assert k["args"]["External id"] == 1
    attribution = merged["dragonflyLaunchAttribution"]
    assert isinstance(attribution, dict)
    assert attribution["malformed_launch_rows"] == 1


def test_a_batch_and_an_op_sharing_an_external_id_stay_separate(
    tmp_path: Path,
) -> None:
    # Batch ranges take the batch id and op ranges a counter, so batch 5 and
    # op 5 can coexist. A launch inside the batch but outside any op must not
    # merge with op 5's kernels.
    host = {
        "schemaVersion": 1,
        "baseTimeNanoseconds": _BASE_NS,
        "traceEvents": [
            _op("max.batch", 5, 100.0, 50.0),
            _op("matmul", 5, 300.0, 50.0),
        ],
    }
    _launch_log(tmp_path, [(7, 110.0, _HOST_TID), (8, 310.0, _HOST_TID)])
    device = _span("C-Exec_copy#r7", 1, 1000.0, 5.0)
    device += _span("C-Exec_mm#r8", 1, 2000.0, 5.0)
    _write_queue(tmp_path, "q0", device)
    merged = merge_into_trace(host, tmp_path, anchor=ClockAnchor(0.0, 0.0))
    ops = sorted(
        (e for e in _events(merged) if e.get("cat") == "gpu_user_annotation"),
        key=lambda e: e["ts"],
    )
    assert [(e["name"], e["ts"], e["dur"]) for e in ops] == [
        ("max.batch", 1000.0, 5.0),
        ("matmul", 2000.0, 5.0),
    ]
    flows = sorted(
        (e for e in _events(merged) if e.get("ph") == "f"),
        key=lambda e: e["ts"],
    )
    assert [(e["id"], e["ts"]) for e in flows] == [(5, 1000.0), (5, 2000.0)]


def _submit_span(ts: float) -> list[dict[str, object]]:
    return [
        {"ph": "B", "name": "CMD_BUFFERS_SUBMIT", "pid": 0, "tid": 0, "ts": ts},
        {
            "ph": "E",
            "name": "CMD_BUFFERS_SUBMIT",
            "pid": 0,
            "tid": 0,
            "ts": ts + 1,
        },
    ]


def _anchor_case(
    tmp_path: Path,
    logged_us: list[float],
    submits: tuple[float, ...] = (5000.0, 6000.0),
) -> dict[str, object]:
    # Device clock = host clock + 4900 µs; the host logs each submission a few
    # µs after the device records it.
    host = {
        "schemaVersion": 1,
        "baseTimeNanoseconds": _BASE_NS,
        "traceEvents": [_op("op_a", 1, 100.0, 50.0)],
    }
    _launch_log(tmp_path, [(7, us, _HOST_TID) for us in logged_us])
    device = [ev for ts in submits for ev in _submit_span(ts)]
    device += _span("C-Exec_k#r7", 1, 5010.0, 5.0)
    device += _span("C-Exec_k#r7", 1, 6010.0, 5.0)
    _write_queue(tmp_path, "q0", device)
    return merge_into_trace(host, tmp_path)


def test_clock_anchor_is_measured_from_paired_submissions(
    tmp_path: Path,
) -> None:
    merged = _anchor_case(tmp_path, [100.002, 1100.010])
    assert merged["dragonflyClockAnchor"] == {
        "method": "submit-pairing",
        "pairs": 2,
    }
    first = _kernels(merged, "C-Exec_k")[0]
    # The smallest host-minus-device gap sets the offset: 100.002 - 5000.
    assert first["ts"] == pytest.approx(110.002, abs=1e-3)
    assert first["args"]["External id"] == 1


def test_clock_anchor_ignores_submissions_the_log_missed_at_the_end(
    tmp_path: Path,
) -> None:
    merged = _anchor_case(
        tmp_path, [100.002, 1100.010], (5000.0, 6000.0, 7000.0)
    )
    assert merged["dragonflyClockAnchor"] == {
        "method": "submit-pairing",
        "pairs": 2,
    }
    assert _kernels(merged, "C-Exec_k")[0]["ts"] == pytest.approx(
        110.002, abs=1e-3
    )


def test_clock_anchor_falls_back_when_the_log_has_more_submissions(
    tmp_path: Path,
) -> None:
    merged = _anchor_case(tmp_path, [100.002, 1100.010, 2100.0])
    assert merged["dragonflyClockAnchor"] == {"method": "aligned-earliest"}


def _two_dump_case(tmp_path: Path, logged_us: list[float]) -> dict[str, object]:
    host = {
        "schemaVersion": 1,
        "baseTimeNanoseconds": _BASE_NS,
        "traceEvents": [_op("op_a", 1, 100.0, 50.0)],
    }
    _launch_log(tmp_path, [(7, us, _HOST_TID) for us in logged_us])
    _write_queue(
        tmp_path,
        "q0_1_0",
        _submit_span(5000.0) + _span("C-Exec_k#r7", 1, 5010.0, 5.0),
    )
    _write_queue(tmp_path, "q0_2_0", _submit_span(6000.0))
    return merge_into_trace(host, tmp_path)


def test_clock_anchor_pools_dumps_of_one_queue(tmp_path: Path) -> None:
    merged = _two_dump_case(tmp_path, [100.002, 1100.010])
    assert merged["dragonflyClockAnchor"] == {
        "method": "submit-pairing",
        "pairs": 2,
    }


def test_clock_anchor_needs_an_exact_count_across_dumps_of_one_queue(
    tmp_path: Path,
) -> None:
    merged = _two_dump_case(tmp_path, [100.002])
    assert merged["dragonflyClockAnchor"] == {"method": "aligned-earliest"}


def test_clock_anchor_reports_the_spread_across_queues(tmp_path: Path) -> None:
    # q1's device clock runs 300 µs behind q0's, so their offsets disagree.
    host = {
        "schemaVersion": 1,
        "baseTimeNanoseconds": _BASE_NS,
        "traceEvents": [_op("op_a", 1, 100.0, 50.0)],
    }
    _launch_log(tmp_path, [(7, 100.002, _HOST_TID)])
    (tmp_path / "launches_q1_1.tsv").write_text(
        f"9\t{_BASE_NS + 1_000_010}\t{_HOST_TID}\n", encoding="utf-8"
    )
    _write_queue(
        tmp_path,
        "q0_1_0",
        _submit_span(5000.0) + _span("C-Exec_k#r7", 1, 5010.0, 5.0),
    )
    _write_queue(tmp_path, "q1_1_0", _submit_span(5600.0))
    merged = merge_into_trace(host, tmp_path)
    info = merged["dragonflyClockAnchor"]
    assert isinstance(info, dict)
    assert info["method"] == "submit-pairing" and info["pairs"] == 2
    assert info["queue_offset_spread_us"] == pytest.approx(300.008, abs=1e-3)


_SIG_A = (
    "C-Exec_mojo_pkg_0123abcd::gemv::gemv_kernel[::DType,::Bool]"
    "(::Pointer[True],::SIMD[DType.int, 1]),dtype=f16,num_cores=16"
)
_SIG_B = (
    "C-Exec_mojo_pkg_0123abcd::gemv::gemv_kernel[::DType,::Bool]"
    "(::Pointer[False],::SIMD[DType.int, 1]),dtype=f16,num_cores=16"
)


def _launch_on_core(
    name: str, core: int, ts: float, threads: int = 3
) -> list[dict[str, object]]:
    """One launch on one core, laid out as the device dump writes it.

    The orchestration thread (the last tid) runs the setup stage, a kernel
    span that wraps the worker threads' kernel spans, and the cleanup stages.
    """
    outer = threads
    events = _stage("C-Prep", core, outer, ts - 3.0, 2.0)
    events += [
        {"ph": "B", "name": name, "pid": core, "tid": outer, "ts": ts},
        {"ph": "E", "name": name, "pid": core, "tid": outer, "ts": ts + 10.0},
    ]
    for tid in range(threads):
        events += [
            {"ph": "B", "name": name, "pid": core, "tid": tid, "ts": ts + 1},
            {"ph": "E", "name": name, "pid": core, "tid": tid, "ts": ts + 9},
        ]
    events += _stage("C-PartialClean", core, outer, ts + 11.0, 1.0)
    events += _stage("C-ExitPrep", core, outer, ts + 12.5, 1.0)
    return events


def _stage(
    name: str, pid: int, tid: int, ts: float, dur: float
) -> list[dict[str, object]]:
    return [
        {"ph": "B", "name": name, "pid": pid, "tid": tid, "ts": ts},
        {"ph": "E", "name": name, "pid": pid, "tid": tid, "ts": ts + dur},
    ]


def _host_lane_events() -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for name in (
        "SUBMIT_KERNEL_IOCTL",
        "WAIT_KERNEL_IOCTL",
        "CMD_BUFFERS_SUBMIT",
        "BUFFER_OP_MEMCPY",
        "BUFFER_OP_SYNC",
        "QCCL_ALL_REDUCE",
        "QCCL_RESERVE_RESOURCES",
        "ALLOC_BUFFER",
    ):
        events += _stage(name, 0, 0, 1.0, 1.0)
    events.append(
        {"ph": "I", "name": "SEMAPHORE_SIGNALED", "pid": 0, "tid": 0, "ts": 3}
    )
    return events


def _detail_case(tmp_path: Path, detail: Detail) -> dict[str, object]:
    # Two back-to-back launches of signature A on cores 1-3, a launch of
    # signature B on core 1, and a collective that runs on core 1 alone.
    device = _host_lane_events()
    for launch_ts in (100.0, 120.0):
        for core in (1, 2, 3):
            device += _launch_on_core(_SIG_A, core, launch_ts + core * 0.5)
    device += _launch_on_core(_SIG_B, 1, 140.0)
    device += _launch_on_core("C-Exec_QCCL_ALL_REDUCE_Rank1", 1, 160.0)
    _write_queue(tmp_path, "q0", device)
    return convert_run_dir(tmp_path, detail=detail)


def _names(trace: dict[str, object]) -> list[str]:
    return sorted(e["name"] for e in _complete_events(trace))


def test_launch_detail_gives_one_span_per_launch(tmp_path: Path) -> None:
    trace = _detail_case(tmp_path, "launch")
    kernels = sorted(
        (e for e in _complete_events(trace) if e["cat"] == "kernel"),
        key=lambda e: e["ts"],
    )
    assert [(e["name"], e["args"]["cores"]) for e in kernels] == [
        ("C-Exec_gemv::gemv_kernel", 3),
        ("C-Exec_gemv::gemv_kernel", 3),
        ("C-Exec_gemv::gemv_kernel (2)", 1),
        ("C-Exec_QCCL_ALL_REDUCE_Rank1", 1),
    ]
    first = kernels[0]
    # Cores 1-3 start 0.5 µs apart and each runs for 10 µs.
    assert first["ts"] == 100.5 and first["dur"] == 11.0
    assert first["args"]["core_dur_min_us"] == 10.0
    assert first["args"]["core_dur_max_us"] == 10.0
    # A launch spans cores with different thread counts, so no one core's
    # count describes it.
    assert all("threads" not in e["args"] for e in kernels)
    # All launches share one lane, in the queue's device process.
    assert len({(e["pid"], e["tid"]) for e in kernels}) == 1
    meta = {
        (e["name"], e["args"]["name"]) for e in _events(trace) if e["ph"] == "M"
    }
    assert ("process_name", "Device (queue q0)") in meta
    assert ("thread_name", "Kernels") in meta
    assert not any("Device core" in name for _, name in meta)
    assert trace[DETAIL_KEY] == "launch"


def test_short_kernel_names_keep_their_signatures(tmp_path: Path) -> None:
    trace = _detail_case(tmp_path, "launch")
    assert trace[KERNEL_SIGNATURES_KEY] == {
        "C-Exec_gemv::gemv_kernel": _SIG_A,
        "C-Exec_gemv::gemv_kernel (2)": _SIG_B,
    }
    assert "mojo_pkg" not in json.dumps(_events(trace))


def test_core_detail_gives_one_span_per_core_per_launch(
    tmp_path: Path,
) -> None:
    trace = _detail_case(tmp_path, "core")
    kernels = [e for e in _complete_events(trace) if e["cat"] == "kernel"]
    # 3 cores x 2 launches of A, then B and the collective on core 1.
    assert len(kernels) == 8
    assert {e["args"]["threads"] for e in kernels} == {4}
    # One lane per core, named for the core.
    assert len({e["pid"] for e in kernels}) == 3
    assert len({(e["pid"], e["tid"]) for e in kernels}) == 3
    # The orchestration span covers its workers, so it sets the extent.
    assert {e["dur"] for e in kernels} == {10.0}
    signatures = trace[KERNEL_SIGNATURES_KEY]
    assert isinstance(signatures, dict)
    assert signatures["C-Exec_gemv::gemv_kernel"] == _SIG_A


@pytest.mark.parametrize("detail", ["launch", "core"])
def test_reduced_detail_drops_stages_and_runtime_bookkeeping(
    tmp_path: Path, detail: Detail
) -> None:
    trace = _detail_case(tmp_path, detail)
    names = set(_names(trace))
    assert not any(
        n.startswith(("C-Prep", "C-Partial", "C-Exit")) for n in names
    )
    assert names - {n for n in names if n.startswith("C-Exec_")} == {
        "SUBMIT_KERNEL_IOCTL",
        "BUFFER_OP_MEMCPY",
        "QCCL_ALL_REDUCE",
        "ALLOC_BUFFER",
    }
    assert not any(e["ph"] == "I" for e in _events(trace))


def test_full_detail_keeps_the_whole_dump(tmp_path: Path) -> None:
    trace = _detail_case(tmp_path, "full")
    names = _names(trace)
    # 8 launch-cores, each with 4 kernel spans and 3 stages.
    assert sum(n.startswith("C-Exec_") for n in names) == 32
    assert names.count("C-Prep") == 8
    assert _SIG_A in names and "WAIT_KERNEL_IOCTL" in names
    assert any(e["ph"] == "I" for e in _events(trace))
    assert KERNEL_SIGNATURES_KEY not in trace
    assert trace[DETAIL_KEY] == "full"


def test_core_detail_attributes_each_core(tmp_path: Path) -> None:
    merged = _attribution_case(tmp_path, "core")
    k = _kernels(merged, "C-Exec_k")
    assert [e["args"].get("External id") for e in k] == [1, 1, 2, 2]


def test_unknown_detail_is_refused(tmp_path: Path) -> None:
    _one_kernel_queue(tmp_path)
    # Typed loosely, as a value from a command line or env var would be.
    detail: Any = "threads"
    with pytest.raises(ValueError, match="detail"):
        merge_into_trace(_host_trace(), tmp_path, detail=detail)


@pytest.mark.parametrize("detail", ["launch", "core"])
def test_dump_flows_need_full_detail(tmp_path: Path, detail: Detail) -> None:
    # The dump's flows bind to bookkeeping spans that reduced detail drops.
    _one_kernel_queue(tmp_path)
    with pytest.raises(ValueError, match="keep_flow"):
        convert_run_dir(tmp_path, keep_flow=True, detail=detail)
    with pytest.raises(ValueError, match="keep_flow"):
        merge_into_trace(_host_trace(), tmp_path, keep_flow=True, detail=detail)


@pytest.mark.parametrize(
    ("name", "short"),
    [
        (_SIG_A, "C-Exec_gemv::gemv_kernel"),
        (
            "C-Exec___npuw_mojo_pkg_4367fec6::embedding::emb_kernel[::Int]()",
            "C-Exec_embedding::emb_kernel",
        ),
        (
            "C-Exec_closure$_gather_impl",
            "C-Exec_closure$_gather_impl",
        ),
    ],
)
def test_short_kernel_name(name: str, short: str) -> None:
    assert short_kernel_name(name) == short


def test_labeled_cores_merge_even_when_they_do_not_overlap(
    tmp_path: Path,
) -> None:
    # Core 2 starts each launch after core 1 has finished it. The recording
    # id and occurrence still tie the cores together; overlap alone would
    # not. The unlabeled kernel has only overlap to go by.
    device = _span("C-Exec_k#r7", 1, 1000.0, 5.0)
    device += _span("C-Exec_k#r7", 2, 1010.0, 5.0)
    device += _span("C-Exec_k#r7", 1, 1100.0, 5.0)
    device += _span("C-Exec_k#r7", 2, 1110.0, 5.0)
    device += _span("C-Exec_u", 1, 1200.0, 5.0)
    device += _span("C-Exec_u", 2, 1210.0, 5.0)
    _write_queue(tmp_path, "q0", device)
    trace = convert_run_dir(tmp_path)
    k = _kernels(trace, "C-Exec_k")
    assert [(e["ts"], e["dur"], e["args"]["cores"]) for e in k] == [
        (1000.0, 15.0, 2),
        (1100.0, 15.0, 2),
    ]
    u = _kernels(trace, "C-Exec_u")
    assert [e["args"]["cores"] for e in u] == [1, 1]


def _sidecar_case(tmp_path: Path) -> Path:
    run_dir = tmp_path / "dump"
    run_dir.mkdir()
    device = _span("C-Exec_k", 1, 0.0, 5.0) + _span("C-Exec_k", 2, 1.0, 5.0)
    _write_queue(run_dir, "q0", device)
    host_path = tmp_path / "trace.json"
    host_path.write_text(json.dumps(_host_trace()), encoding="utf-8")
    Path(str(host_path) + SIDECAR_SUFFIX).write_text(
        json.dumps({"device_dump_dir": str(run_dir)}), encoding="utf-8"
    )
    return host_path


@pytest.mark.parametrize(("detail", "spans"), [("launch", 1), ("core", 2)])
def test_cli_merges_at_the_requested_detail(
    tmp_path: Path, detail: str, spans: int
) -> None:
    host_path = _sidecar_case(tmp_path)
    out = tmp_path / "merged.json"
    assert cli_main([str(host_path), "--detail", detail, "-o", str(out)]) == 0
    merged = json.loads(out.read_text(encoding="utf-8"))
    assert merged[DETAIL_KEY] == detail
    assert len(_kernels(merged, "C-Exec_k")) == spans


def test_cli_defaults_to_launch_detail_in_place(tmp_path: Path) -> None:
    host_path = _sidecar_case(tmp_path)
    assert cli_main([str(host_path)]) == 0
    merged = json.loads(host_path.read_text(encoding="utf-8"))
    assert merged[DETAIL_KEY] == "launch"


def test_cli_reports_a_trace_without_a_sidecar(tmp_path: Path) -> None:
    host_path = tmp_path / "trace.json"
    host_path.write_text(json.dumps(_host_trace()), encoding="utf-8")
    assert cli_main([str(host_path)]) == 1


def test_cli_rejects_an_unknown_detail(tmp_path: Path) -> None:
    host_path = _sidecar_case(tmp_path)
    with pytest.raises(SystemExit):
        cli_main([str(host_path), "--detail", "threads"])


def test_cli_keeps_flows_only_at_full_detail(tmp_path: Path) -> None:
    host_path = _sidecar_case(tmp_path)
    with pytest.raises(SystemExit):
        cli_main([str(host_path), "--keep-flow"])
    out = tmp_path / "merged.json"
    argv = [str(host_path), "--keep-flow", "--detail", "full", "-o", str(out)]
    assert cli_main(argv) == 0
