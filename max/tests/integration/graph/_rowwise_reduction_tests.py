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
"""Correctness tests for the row-wise reduction ops (Row API).

Covers every reduction that runs as a Mojo Row API kernel:
the pure reductions (``reduce_sum/max/min/mean/product``, ``argmax``,
``argmin``) and the last-axis norm-type ops
(``softmax``, ``logsoftmax``, ``layer_norm``, ``rms_norm``,
``row_mean_of_squares``), plus graphs that fuse elementwise ops around a
reduction into one generated kernel (``FUSED_OPS``). Each op is checked against
a float32 torch reference
across a few small column counts (even + odd), on the inner axis and -- for the
pure arbitrary-axis reductions -- on a non-inner axis, in bfloat16, float16 and
float32 where precision makes it meaningful, plus a CPU-only 8-byte-element
group (see :data:`WIDE_CPU_SPECS`) for what only the widest element can reach.
``rms_norm``, ``layer_norm``, ``softmax``, ``logsoftmax`` and the residual
rms_norm pair (``rms_norm(rms_norm(x) + residual)``) also run on edge-case
shapes (:data:`RMS_NORM_SPECS`, :data:`LAYER_NORM_SPECS`,
:data:`SOFTMAX_SPECS`, :data:`RESIDUAL_RMS_NORM_SPECS`): no rows, odd, many and long
rows (the GPU split-K and CPU split-axis tiers), and ranks 1 and 5; for
``rms_norm``, static row widths and both ``multiply_before_cast`` orders with a
weight offset.

The core matrices cover both CPU and GPU -- the GPU is where the cooperative
tiers, the cross-thread combine and the split-K path live, so it is the priority
target rather than an afterthought. Four further inner-axis groups are
GPU-only: the ops whose monoid state is narrower than the 4-byte word that
combine exchanges (:data:`GPU_SUBWORD_SPECS`), the split-K cross-block join
(:data:`GPU_SPLITK_SPECS`), static-shape argmax/argmin, whose 32-bit index
runs each GPU tier at width 8 (:data:`GPU_STATIC_ARG_SPECS`), and static-shape
short rows, which share a warp in lane groups (:data:`LANE_GROUP_SPECS`).

These are small, fast CI shapes. The bandwidth-oriented perf grid for the same
ops lives in the manual benchmark at
``//utils/benchmarking/kepler/graph:reductions`` and is not run here.

This module is shared by two thin entrypoint files that re-export all
``test_*`` functions from it: ``test_rowwise_reductions.py`` runs the GPU
subset (``-m gpu``, with ``precompile_mefs = True`` so CPU build actions
record compiles and the GPU worker only initializes and executes) and
``test_rowwise_reductions_cpu.py`` runs the CPU subset (``-m cpu``, compiling
in-process on CPU workers). Every test or parameter carries a ``cpu`` or
``gpu`` pytest marker derived from ``spec.device`` via :func:`_tag_specs`,
enforced by :func:`test_every_rowwise_test_has_device_marker`.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence

import numpy as np
import pytest
import torch
from _rowwise_reduction_specs import (
    FUSED_OPS,
    GPU_SPLITK_SPECS,
    GPU_STATIC_ARG_SPECS,
    GPU_SUBWORD_SPECS,
    INNER_SPECS,
    LANE_GROUP_SPECS,
    LAYER_NORM_SPECS,
    NONINNER_SPECS,
    RESIDUAL_RMS_NORM_EPS2,
    RESIDUAL_RMS_NORM_SPECS,
    RESIDUAL_RMS_NORM_WEIGHT_OFFSET2,
    RMS_NORM_SPECS,
    RMS_NORM_WEIGHT_OFFSET,
    SOFTMAX_SPECS,
    WIDE_CPU_SPECS,
    LaneGroupSpec,
    LayerNormSpec,
    ResidualRmsNormSpec,
    RmsNormSpec,
    RowwiseSpec,
    SoftmaxSpec,
    build_graph,
    build_lane_group_graph,
    build_layer_norm_graph,
    build_residual_rms_norm_graph,
    build_rms_norm_graph,
    build_softmax_graph,
)
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType, ops
from test_common.reduction_graphs import LAYER_NORM_EPS, RMS_NORM_EPS

# Ops whose output is integer indices.
_INT_OUT = {"argmax", "argmin"}

# Small inner-axis column counts: even + odd, small + a wider row.
_INNER_COLS = [32, 127, 128, 512]
_INNER_ROWS = 8
# Non-inner (reduce over axis 0): (reduce_len, cols). Even + odd reduce length,
# even + odd cols, and short reduce axes crossed with SIMD-divisible and
# non-SIMD-divisible cols at small and large output counts. The widest one is
# one slice that the CPU tier splits into column blocks.
_NONINNER_SHAPES = [
    (33, 16),
    (64, 33),
    (8, 8192),
    (8, 8193),
    (8, 9),
    (4, 65537),
]


def _torch_dtype(dtype: DType) -> torch.dtype:
    return {
        DType.bfloat16: torch.bfloat16,
        DType.float16: torch.float16,
        DType.bool: torch.bool,
        DType.int8: torch.int8,
        DType.int16: torch.int16,
        DType.int64: torch.int64,
        DType.float64: torch.float64,
    }.get(dtype, torch.float32)


def _make_input(op: str, rows: int, cols: int, dtype: DType) -> torch.Tensor:
    """Random [rows, cols] input; near-1 for product to avoid under/overflow."""
    torch.manual_seed(0)
    if dtype == DType.bool:
        # Sparse enough that a dropped element flips the row's max/min: most
        # rows are all-False with a single True (and vice versa for min).
        f = torch.rand(rows, cols, dtype=torch.float32)
        return (f > 1.0 - 2.0 / cols) | (f < 1.0 / cols)
    if dtype in (DType.int8, DType.int16, DType.int64):
        return torch.randint(-100, 100, (rows, cols), dtype=torch.int32).to(
            _torch_dtype(dtype)
        )
    if op == "reduce_product":
        f = 1.0 + 0.02 * torch.randn(rows, cols, dtype=torch.float32)
    else:
        f = torch.randn(rows, cols, dtype=torch.float32)
    return f.to(_torch_dtype(dtype))


def _make_weight(rows_seed: int, cols: int, dtype: DType) -> torch.Tensor:
    torch.manual_seed(rows_seed)
    w = 0.1 * torch.randn(cols, dtype=torch.float32) + 1.0
    return w.to(_torch_dtype(dtype))


def _feed(model: Model, tensors: list[torch.Tensor]) -> list[Buffer]:
    bufs = [
        Buffer.from_dlpack(t).to(model.input_devices[i])
        for i, t in enumerate(tensors)
    ]
    return model.execute(*bufs)


def _read_f32(buf: Buffer) -> np.ndarray:
    """Device buffer -> float32 numpy (bf16 read via torch, numpy lacks bf16)."""
    b = buf if buf.device.is_host else buf.to(CPU())
    if b.dtype == DType.bfloat16:
        return torch.from_dlpack(b).to(torch.float32).numpy()
    return b.to_numpy().astype(np.float32)


def _tol(op: str, dtype: DType) -> tuple[float, float, float]:
    """(atol, rtol, frac_allowed) comparing in float32; half looser than fp32.

    Tolerances follow the validated benchmark harness: bf16 reductions
    accumulate in-dtype, so a small fraction of large-magnitude rows can exceed
    a per-term tolerance (a broken kernel fails ~all elements, not a few). fp16
    shares the bf16 budget -- it accumulates in-dtype just the same, with a
    wider mantissa, so the bf16 numbers bound it.
    """
    half = dtype in (DType.bfloat16, DType.float16)
    if op in (
        "reduce_max",
        "reduce_min",
        "argmax",
        "argmin",
    ):
        # max/min and the selected argmax/argmin value are representable
        # exactly, so both dtypes match to a tight absolute tolerance.
        return 1e-3, 0.0, 0.0
    if op in ("reduce_sum", "sum_plus_bias"):
        return (0.15, 5e-2, 2e-2) if half else (1e-2, 1e-3, 0.0)
    if op in ("reduce_mean", "row_mean_of_squares"):
        return (2e-2, 3e-2, 2e-2) if half else (1e-3, 1e-3, 0.0)
    if op in ("softmax", "softmax_spelled"):
        return (3e-3, 6e-2, 5e-3) if half else (1e-4, 1e-3, 0.0)
    if op == "logsoftmax":
        return (5e-2, 6e-2, 5e-3) if half else (1e-3, 1e-3, 0.0)
    if op in (
        "layer_norm",
        "rms_norm",
        "rms_norm_spelled",
        "rms_norm_of_product",
    ):
        return (4e-2, 6e-2, 1e-2) if half else (2e-3, 2e-3, 0.0)
    raise ValueError(f"no tolerance for {op!r}")


def _assert_close(
    got: np.ndarray, ref: np.ndarray, op: str, dtype: DType, label: str
) -> None:
    atol, rtol, frac = _tol(op, dtype)
    got = got.reshape(-1)
    ref = ref.reshape(-1)
    abs_err = np.abs(got - ref)
    over = abs_err > (atol + rtol * np.abs(ref))
    n_bad = int(over.sum())
    allowed = math.ceil(frac * got.size)
    assert n_bad <= allowed, (
        f"{op} {label}: {n_bad}/{got.size} over tol "
        f"(allowed {allowed}); max_abs_err={abs_err.max():.4g}"
    )


def _reference_and_check(
    op: str,
    dtype: DType,
    model: Model,
    x: torch.Tensor,
    axis: int,
    weights: list[torch.Tensor],
    label: str,
) -> None:
    """Run the model and compare to a float32 torch reference for `op`."""
    xf = x.to(torch.float32)
    outs = _feed(model, [x, *weights])

    if op in _INT_OUT:
        idx = (
            outs[0] if outs[0].device.is_host else outs[0].to(CPU())
        ).to_numpy()
        idx = idx.astype(np.int64)
        got_val = np.take_along_axis(xf.numpy(), idx, axis=axis)
        ref = (
            xf.amax(dim=axis, keepdim=True)
            if op == "argmax"
            else xf.amin(dim=axis, keepdim=True)
        ).numpy()
        # Tie-safe: the value at the chosen index must equal the true extremum.
        assert np.array_equal(got_val, ref), (
            f"{op} {label}: index selected a non-extreme value"
        )
        return

    if op == "reduce_product":
        got = _read_f32(outs[0]).reshape(-1)
        ref = xf.prod(dim=axis).numpy().reshape(-1)
        assert np.isfinite(got).all(), f"{op} {label}: non-finite output"
        denom = np.maximum(np.abs(ref), 1e-3)
        med_rel = float(np.median(np.abs(got - ref) / denom))
        # bf16 in-dtype accumulation vs the fp32 reference differs by tree order;
        # a directional check (finite, right order of magnitude) is enough.
        assert med_rel < 0.5, f"{op} {label}: median rel err {med_rel:.3f}"
        return

    got = _read_f32(outs[0])
    if op == "reduce_sum":
        ref = xf.sum(dim=axis).numpy()
    elif op == "sum_plus_bias":
        bias = weights[0].to(torch.float32)
        ref = (xf.sum(dim=axis, keepdim=True) + bias).numpy()
    elif op == "reduce_max":
        ref = xf.amax(dim=axis).numpy()
    elif op == "reduce_min":
        ref = xf.amin(dim=axis).numpy()
    elif op == "reduce_mean":
        ref = xf.mean(dim=axis).numpy()
    elif op in ("softmax", "softmax_spelled"):
        ref = torch.softmax(xf, dim=axis).numpy()
    elif op == "logsoftmax":
        ref = torch.log_softmax(xf, dim=axis).numpy()
    elif op == "row_mean_of_squares":
        ref = (xf**2).mean(dim=-1).numpy()
    elif op == "layer_norm":
        gamma, beta = weights[0].to(torch.float32), weights[1].to(torch.float32)
        ref = torch.nn.functional.layer_norm(
            xf, (xf.shape[-1],), gamma, beta, eps=LAYER_NORM_EPS
        ).numpy()
    elif op == "rms_norm":
        weight = weights[0].to(torch.float32)
        ms = xf.pow(2).mean(dim=-1, keepdim=True)
        ref = (xf * torch.rsqrt(ms + RMS_NORM_EPS) * weight).numpy()
    elif op in ("rms_norm_spelled", "rms_norm_of_product"):
        if op == "rms_norm_of_product":
            # The product rounds to the input dtype before the norm.
            xf = (x * weights[0]).to(torch.float32)
        gamma = weights[-1].to(torch.float32)
        ms = xf.pow(2).mean(dim=axis, keepdim=True)
        ref = (xf * torch.rsqrt(ms + RMS_NORM_EPS) * gamma).numpy()
    else:
        raise ValueError(f"no reference for {op!r}")
    _assert_close(got, ref, op, dtype, label)


_AnySpec = (
    RowwiseSpec
    | RmsNormSpec
    | LayerNormSpec
    | ResidualRmsNormSpec
    | SoftmaxSpec
    | LaneGroupSpec
)


def _tag_specs(specs: Sequence[_AnySpec]) -> list[object]:
    """Wraps each spec with a ``cpu`` or ``gpu`` pytest marker from its device."""
    marked: list[object] = []
    for s in specs:
        if isinstance(s, LaneGroupSpec) or s.device in (DeviceRef.GPU(), "gpu"):
            mark = pytest.mark.gpu
        elif s.device in (DeviceRef.CPU(), "cpu"):
            mark = pytest.mark.cpu
        else:
            raise AssertionError(f"Unrecognized device on spec {s!r}")
        marked.append(pytest.param(s, id=s.name, marks=mark))
    return marked


@pytest.mark.parametrize("spec", _tag_specs(INNER_SPECS))
def test_rowwise_inner(session: InferenceSession, spec: RowwiseSpec) -> None:
    model = session.load(build_graph(spec))
    for cols in _INNER_COLS:
        x = _make_input(spec.op, _INNER_ROWS, cols, spec.dtype)
        weights: list[torch.Tensor] = []
        if spec.op == "layer_norm":
            weights = [
                _make_weight(1, cols, spec.dtype),
                (0.1 * torch.randn(cols)).to(_torch_dtype(spec.dtype)),
            ]
        elif spec.op == "rms_norm":
            weights = [_make_weight(1, cols, spec.dtype)]
        elif spec.op in FUSED_OPS:
            weights = _fused_inputs(spec.op, _INNER_ROWS, cols, -1, spec.dtype)
        _reference_and_check(
            spec.op, spec.dtype, model, x, -1, weights, f"cols={cols}"
        )


def _fused_inputs(
    op: str, rows: int, cols: int, axis: int, dtype: DType
) -> list[torch.Tensor]:
    """The inputs a fused graph takes besides the reduced one."""
    if op == "sum_plus_bias":
        shape = (rows, 1) if axis == -1 else (1, cols)
        torch.manual_seed(1)
        return [torch.randn(shape).to(_torch_dtype(dtype))]
    if op in ("rms_norm_spelled", "rms_norm_of_product"):
        gamma = (
            _make_weight(1, cols, dtype)
            if axis == -1
            else _make_weight(1, rows, dtype).reshape(rows, 1)
        )
        if op == "rms_norm_spelled":
            return [gamma]
        torch.manual_seed(2)
        return [torch.randn(rows, cols).to(_torch_dtype(dtype)), gamma]
    if op == "softmax_spelled":
        return []
    raise ValueError(f"no inputs for {op!r}")


@pytest.mark.parametrize("spec", _tag_specs(NONINNER_SPECS))
def test_rowwise_noninner(session: InferenceSession, spec: RowwiseSpec) -> None:
    model = session.load(build_graph(spec))
    for rows, cols in _NONINNER_SHAPES:
        x = _make_input(spec.op, rows, cols, spec.dtype)
        inputs = (
            _fused_inputs(spec.op, rows, cols, 0, spec.dtype)
            if spec.op in FUSED_OPS
            else []
        )
        _reference_and_check(
            spec.op, spec.dtype, model, x, 0, inputs, f"shape={rows}x{cols}"
        )


@pytest.mark.parametrize("spec", _tag_specs(WIDE_CPU_SPECS))
def test_rowwise_wide_element_cpu(
    session: InferenceSession, spec: RowwiseSpec
) -> None:
    model = session.load(build_graph(spec))
    shapes = (
        [(_INNER_ROWS, cols) for cols in _INNER_COLS]
        if spec.axis == -1
        else _NONINNER_SHAPES
    )
    for rows, cols in shapes:
        x = _make_input(spec.op, rows, cols, spec.dtype)
        _reference_and_check(
            spec.op,
            spec.dtype,
            model,
            x,
            spec.axis,
            [],
            f"shape={rows}x{cols}",
        )


@pytest.mark.parametrize("spec", _tag_specs(GPU_SUBWORD_SPECS))
def test_rowwise_inner_gpu_subword_state(
    session: InferenceSession, spec: RowwiseSpec
) -> None:
    model = session.load(build_graph(spec))
    for cols in _INNER_COLS:
        x = _make_input(spec.op, _INNER_ROWS, cols, spec.dtype)
        _reference_and_check(
            spec.op, spec.dtype, model, x, -1, [], f"cols={cols}"
        )


# A few-row, long-row shape is what routes the inner-axis reduction through the
# split-K tier (`num_rows` under the SM count and at least `_SPLITK_MIN_ROW` =
# 32768 elements per row at `simd_width <= 4`, i.e. float32 here), whose
# cross-block finish in `rowwise.pjoin` is the only place the scaffolder combines
# whole per-block monoid states. Every other case in this file is orders of
# magnitude below that element floor, so nothing else reaches it.
_SPLITK_ROWS = 8
_SPLITK_COLS = 40960


@pytest.mark.parametrize("spec", _tag_specs(GPU_SPLITK_SPECS))
def test_rowwise_inner_gpu_splitk(
    session: InferenceSession, spec: RowwiseSpec
) -> None:
    model = session.load(build_graph(spec))
    x = _make_input(spec.op, _SPLITK_ROWS, _SPLITK_COLS, spec.dtype)
    inputs = (
        _fused_inputs(spec.op, _SPLITK_ROWS, _SPLITK_COLS, -1, spec.dtype)
        if spec.op in FUSED_OPS
        else []
    )
    _reference_and_check(
        spec.op, spec.dtype, model, x, -1, inputs, f"cols={_SPLITK_COLS}"
    )


@pytest.mark.parametrize("spec", _tag_specs(GPU_STATIC_ARG_SPECS))
def test_rowwise_inner_gpu_static_arg(
    session: InferenceSession, spec: RowwiseSpec
) -> None:
    assert spec.shape is not None
    rows, cols = spec.shape
    model = session.load(build_graph(spec))
    x = _make_input(spec.op, rows, cols, spec.dtype)
    _reference_and_check(
        spec.op, spec.dtype, model, x, -1, [], f"{rows}x{cols}"
    )


# Shapes for the rms_norm and softmax graphs, by input rank: no rows, short and
# odd rows, widths on either side of powers of two, many rows, and few long
# rows, which take the GPU split-K tier (rows of at least 224 KB) and the CPU
# split-axis tier (rows of at least 262144 elements).
_EDGE_SHAPES: dict[int, list[tuple[int, ...]]] = {
    1: [(5,), (557,), (8193,)],
    2: [
        (0, 128),
        (2, 5),
        (2, 55),
        (7, 557),
        (2, 8191),
        (2, 8192),
        (2, 8193),
        (2, 16384),
        (2, 16385),
        (3001, 128),
        (24576, 256),
        (1, 65536),
        (3, 100003),
        (16, 262144),
        (1, 262147),
        (2, 524288),
    ],
    5: [(3, 4, 10, 20, 8), (1, 5, 6, 10, 128)],
}
# Outer dims for a static row width: several rows per block, and a row count
# that doesn't divide the block.
_STATIC_OUTER = [(3, 41), (1, 513)]


def _edge_case_shapes(
    spec: RmsNormSpec | LayerNormSpec,
) -> list[tuple[int, ...]]:
    if spec.static_cols:
        return [(*outer, spec.static_cols) for outer in _STATIC_OUTER]
    return _EDGE_SHAPES[spec.rank]


@pytest.mark.parametrize("spec", _tag_specs(RMS_NORM_SPECS))
def test_rms_norm_edges(session: InferenceSession, spec: RmsNormSpec) -> None:
    model = session.load(build_rms_norm_graph(spec))
    for shape in _edge_case_shapes(spec):
        torch.manual_seed(0)
        x = torch.randn(shape).to(_torch_dtype(spec.dtype))
        weight = _make_weight(1, shape[-1], spec.dtype)
        got = _read_f32(_feed(model, [x, weight])[0])
        xf = x.to(torch.float32)
        ms = xf.pow(2).mean(dim=-1, keepdim=True)
        scale = weight.to(torch.float32) + RMS_NORM_WEIGHT_OFFSET
        ref = (xf * torch.rsqrt(ms + RMS_NORM_EPS) * scale).numpy()
        _assert_close(got, ref, "rms_norm", spec.dtype, f"shape={shape}")


@pytest.mark.parametrize("spec", _tag_specs(LAYER_NORM_SPECS))
def test_layer_norm_edges(
    session: InferenceSession, spec: LayerNormSpec
) -> None:
    model = session.load(build_layer_norm_graph(spec))
    for shape in _edge_case_shapes(spec):
        torch.manual_seed(0)
        x = torch.randn(shape).to(_torch_dtype(spec.dtype))
        gamma = _make_weight(1, shape[-1], spec.dtype)
        beta = _make_weight(2, shape[-1], spec.dtype)
        got = _read_f32(_feed(model, [x, gamma, beta])[0])
        ref = torch.nn.functional.layer_norm(
            x.to(torch.float32),
            (shape[-1],),
            gamma.to(torch.float32),
            beta.to(torch.float32),
            eps=LAYER_NORM_EPS,
        ).numpy()
        _assert_close(got, ref, "layer_norm", spec.dtype, f"shape={shape}")


def _rms_norm_ref(
    x: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    offset: float,
    multiply_before_cast: bool,
) -> torch.Tensor:
    """rms_norm in ``x``'s dtype, rounding where the kernel does."""
    xf = x.to(torch.float32)
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if multiply_before_cast:
        return (normed * (w.to(torch.float32) + offset)).to(x.dtype)
    return normed.to(x.dtype) * (w + torch.tensor(offset, dtype=x.dtype))


@pytest.mark.parametrize("spec", _tag_specs(RESIDUAL_RMS_NORM_SPECS))
def test_residual_rms_norm_edges(
    session: InferenceSession, spec: ResidualRmsNormSpec
) -> None:
    model = session.load(build_residual_rms_norm_graph(spec))
    # One generated kernel computes both norms, as the hand-written one did.
    rowwise = [s for s in model.kernel_summaries if "Rowwise(" in s]
    assert len(rowwise) == 1, model.kernel_summaries
    shapes = (
        [(rows, spec.static_cols) for rows in (3, 513)]
        if spec.static_cols
        else _EDGE_SHAPES[2]
    )
    for shape in shapes:
        torch.manual_seed(0)
        dtype = _torch_dtype(spec.dtype)
        x = torch.randn(shape).to(dtype)
        residual = torch.randn(shape).to(dtype)
        w1 = _make_weight(1, shape[-1], spec.dtype)
        w2 = _make_weight(2, shape[-1], spec.dtype)
        outs = [_read_f32(b) for b in _feed(model, [x, residual, w1, w2])]
        h = (
            _rms_norm_ref(
                x,
                w1,
                RMS_NORM_EPS,
                RMS_NORM_WEIGHT_OFFSET,
                spec.multiply_before_cast,
            )
            + residual
        )
        y = _rms_norm_ref(
            h,
            w2,
            RESIDUAL_RMS_NORM_EPS2,
            RESIDUAL_RMS_NORM_WEIGHT_OFFSET2,
            spec.multiply_before_cast,
        )
        label = f"shape={shape}"
        _assert_close(
            outs[0], y.to(torch.float32).numpy(), "rms_norm", spec.dtype, label
        )
        if spec.sum_output:
            _assert_close(
                outs[1],
                h.to(torch.float32).numpy(),
                "rms_norm",
                spec.dtype,
                label,
            )


@pytest.mark.parametrize("spec", _tag_specs(SOFTMAX_SPECS))
def test_softmax_edges(session: InferenceSession, spec: SoftmaxSpec) -> None:
    model = session.load(build_softmax_graph(spec))
    shapes = (
        [(*outer, spec.static_cols) for outer in _STATIC_OUTER]
        if spec.static_cols
        else _EDGE_SHAPES[spec.rank]
    )
    for shape in shapes:
        torch.manual_seed(0)
        x = torch.randn(shape).to(_torch_dtype(spec.dtype))
        got = _read_f32(_feed(model, [x])[0])
        xf = x.to(torch.float32)
        ref = (
            torch.softmax(xf, dim=-1)
            if spec.op == "softmax"
            else torch.log_softmax(xf, dim=-1)
        ).numpy()
        _assert_close(got, ref, spec.op, spec.dtype, f"shape={shape}")


@pytest.mark.parametrize("spec", _tag_specs(LANE_GROUP_SPECS))
def test_lane_groups(session: InferenceSession, spec: LaneGroupSpec) -> None:
    model = session.load(build_lane_group_graph(spec))
    torch.manual_seed(0)
    x = torch.randn(spec.shape).to(_torch_dtype(spec.dtype))
    num_weights = {"rms_norm": 1, "layer_norm": 2}.get(spec.op, 0)
    weights = [
        _make_weight(seed, spec.shape[-1], spec.dtype)
        for seed in range(1, num_weights + 1)
    ]
    _reference_and_check(spec.op, spec.dtype, model, x, -1, weights, spec.name)


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.cpu),
        pytest.param("gpu", marks=pytest.mark.gpu),
    ],
)
def test_per_row_output_next_to_a_map_phase(
    session: InferenceSession, device: str
) -> None:
    """A sum the graph outputs, also read by a per-element and a per-row
    consumer, fuses into one rowwise kernel: the per-row outputs are written
    once per row, next to the map phase that writes every element."""
    dev = DeviceRef.CPU() if device == "cpu" else DeviceRef.GPU()
    x_t = TensorType(DType.float32, ["r", "c"], device=dev)
    with Graph(f"per_row_output_{device}", input_types=[x_t]) as graph:
        x = graph.inputs[0].tensor
        s = ops.sum(x, axis=-1)
        graph.output(x / s, s, s * 2.0)
    model = session.load(graph)
    # Without the fusion, the division runs in a kernel of its own.
    summaries = model.kernel_summaries
    rowwise = [k for k in summaries if "Rowwise(" in k]
    assert len(rowwise) == 1, summaries
    assert "mo.div" in rowwise[0] and "mo.mul" in rowwise[0], rowwise
    assert sum("mo.div" in k for k in summaries) == 1, summaries

    for shape in ((3, 129), (64, 4096)):
        torch.manual_seed(0)
        x_in = torch.randn(shape) + 2.0
        y, s_out, t = (_read_f32(b) for b in _feed(model, [x_in]))
        s_ref = x_in.sum(-1, keepdim=True).numpy()
        label = f"device={device} shape={shape}"
        np.testing.assert_allclose(s_out, s_ref, rtol=1e-4, err_msg=label)
        np.testing.assert_allclose(t, s_ref * 2.0, rtol=1e-4, err_msg=label)
        np.testing.assert_allclose(
            y, x_in.numpy() / s_ref, rtol=1e-4, atol=1e-6, err_msg=label
        )


@pytest.mark.cpu
def test_every_rowwise_test_has_device_marker() -> None:
    """Ensures every test in this module is assigned to ``cpu`` or ``gpu``."""
    device_marks = {"cpu", "gpu"}
    for name, fn in vars(sys.modules[__name__]).items():
        if not name.startswith("test_") or not callable(fn):
            continue
        marks = getattr(fn, "pytestmark", [])
        if {m.name for m in marks} & device_marks:
            continue
        param_marks = [m for m in marks if m.name == "parametrize"]
        assert param_marks, (
            f"{name} must carry @pytest.mark.cpu / @pytest.mark.gpu "
            "or parametrize with _tag_specs so it runs in a target."
        )
        for pm in param_marks:
            for val in pm.args[1]:
                val_mark_names = {m.name for m in getattr(val, "marks", ())}
                assert val_mark_names & device_marks, (
                    f"{name} has parameter {val!r} without a cpu/gpu marker."
                )
