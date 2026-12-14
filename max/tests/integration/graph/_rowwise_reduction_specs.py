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
"""Shared spec list and graph construction for the row-wise reduction tests.

``test_rowwise_reductions`` compiles each spec's graph, and Bazel records those
compiles in CPU build actions (``precompile_mefs``) so the GPU worker only
initializes and executes. Keeping the spec list and the construction in one
place is what guarantees the recorded artifact and the runtime inputs can't
drift apart.

Every graph here is weightless: the ``layer_norm`` and ``rms_norm`` parameters
are graph *inputs*, not weights, so the consumer initializes with no weights
registry.
"""

from __future__ import annotations

from dataclasses import dataclass

from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType, TensorValue, ops
from test_common.reduction_graphs import (
    LAYER_NORM_EPS,
    PURE_REDUCTIONS,
    RMS_NORM_EPS,
    build_reduction,
)


@dataclass(frozen=True)
class RowwiseSpec:
    """One compiled-graph parametrization of a row-wise reduction."""

    name: str
    """Stable identifier used for the MEF filename and the test id."""

    op: str
    """Reduction op name, as understood by ``build_reduction``."""

    dtype: DType
    """Element type of the graph input."""

    axis: int
    """Reduction axis: ``-1`` for the inner axis, ``0`` for a non-inner one."""

    device: DeviceRef
    """Device the graph is pinned to."""

    shape: tuple[int, int] | None = None
    """Static `[rows, cols]` input shape, or `None` for symbolic dimensions."""


_DTYPE_TAGS = {
    DType.bfloat16: "bf16",
    DType.float16: "f16",
    DType.float32: "f32",
    DType.float64: "f64",
    DType.int64: "i64",
    DType.bool: "bool",
}
_AXIS_TAGS = {-1: "inner", 0: "noninner"}
_DEVICE_REFS = {"cpu": DeviceRef.CPU(), "gpu": DeviceRef.GPU()}


def _spec(op: str, dtype: DType, axis: int, device: str) -> RowwiseSpec:
    return RowwiseSpec(
        f"{op}_{_DTYPE_TAGS[dtype]}_{_AXIS_TAGS[axis]}_{device}",
        op,
        dtype,
        axis,
        _DEVICE_REFS[device],
    )


# GPU is the priority target: every cooperative tier (warp / block), the
# cross-thread combine and the split-K path exist only there, while the CPU path
# is a serial per-row walk. So the inner and non-inner matrices below are built
# for both devices.
_BOTH_DEVICES = ("cpu", "gpu")

# Inner-axis matrix: precision-sensitive ops in both dtypes; exact
# selection/compare ops (max/arg) in bfloat16 only.
#
# reduce_min/argmin are deliberately absent: each is redundant with a sibling
# already in this matrix (reduce_max, argmax respectively) -- same
# monoid/combine mechanics, differing only in comparison direction. reduce_mean
# stays: it is a sum with a division by the symbolic axis length fused in. A bug in the
# shared scaffolder path shows up in the sibling that's still tested; the two
# confirmed bugs that genuinely needed both directions tested (the bool
# subword-state crash, the split-K join_parallel bug) have their own narrow
# regression coverage below (`_GPU_SUBWORD_CASES`, `_SPLITK_OPS`) that still
# exercises both regardless of this trim.
_INNER_BOTH = [
    "reduce_sum",
    "reduce_mean",
    "reduce_product",
    "softmax",
    "logsoftmax",
    "layer_norm",
    "rms_norm",
    "row_mean_of_squares",
]
_INNER_BF16_ONLY = [
    "reduce_max",
    "argmax",
]
_INNER_CASES = (
    [(op, DType.bfloat16) for op in _INNER_BOTH + _INNER_BF16_ONLY]
    + [(op, DType.float32) for op in _INNER_BOTH]
    + [(op, DType.float16) for op in _INNER_BOTH]
)

# Fused graphs: a reduction with the elementwise ops around it, which the graph
# compiler fuses into one rowwise kernel. `sum_plus_bias` adds a per-row input
# to the sum, which the kernel loads once per row; on the non-inner axis the
# GPU's tiled tier holds one output per lane. `rms_norm_spelled` is rms_norm
# written as graph ops, which fuses into a fold and a per-element phase;
# `rms_norm_of_product` normalizes x * s, which the kernel's load computes once
# per element. `softmax_spelled` is softmax written as graph ops, which fuses
# into two dependent folds and a per-element phase.
FUSED_OPS = (
    "sum_plus_bias",
    "rms_norm_spelled",
    "rms_norm_of_product",
    "softmax_spelled",
)
_FUSED_CASES = [
    (op, dtype) for op in FUSED_OPS for dtype in (DType.float32, DType.bfloat16)
]

INNER_SPECS = [
    _spec(op, dtype, -1, device)
    for device in _BOTH_DEVICES
    for op, dtype in _INNER_CASES + _FUSED_CASES
]

# Non-inner (reduce over axis 0): the pure arbitrary-axis reductions. Precision-
# sensitive sum in both dtypes; the rest in bfloat16 only. See the inner-axis
# matrix above for why reduce_min/argmin are absent (redundant with
# reduce_max/argmax).
_NONINNER_CASES = [
    (op, DType.bfloat16)
    for op in [
        "reduce_sum",
        "reduce_max",
        "reduce_product",
        "argmax",
    ]
] + [(op, DType.float32) for op in ["reduce_sum"]]

NONINNER_SPECS = [
    _spec(op, dtype, 0, device)
    for device in _BOTH_DEVICES
    for op, dtype in _NONINNER_CASES + _FUSED_CASES
]

# 8-byte elements, both axes -- CPU only (MAX's reduce dtype set has no 64-bit
# element on GPU). The widest element is what turns a wrong tile alignment into a
# crash rather than a slow path: the alignment a body claims per tile is scaled
# by the element size before it reaches the backend, so only on the widest
# element can an off-by-a-factor claim reach a whole SIMD register and select an
# alignment-checked instruction. Nothing narrower can catch that, which is why
# every dtype above passed while float64 segfaulted. Both axes, since the claim
# rides every load, and both 8-byte dtypes, since the claim is a function of the
# element's width and not of its kind -- int64 faulted on the same ops.
#
# int64 skips reduce_mean and reduce_product: integer division and integer
# overflow make them a comparison against the float32 reference rather than
# against the alignment claim, which every other op here already pins.
_WIDE_CASES = [(op, DType.float64) for op in PURE_REDUCTIONS] + [
    (op, DType.int64)
    for op in PURE_REDUCTIONS
    if op not in ("reduce_mean", "reduce_product")
]

WIDE_CPU_SPECS = [
    _spec(op, dtype, axis, "cpu")
    for axis in (-1, 0)
    for op, dtype in _WIDE_CASES
]

# Sub-word monoid state, on an accelerator. The Row scaffolder's cross-thread
# combine (`Reducer.generic`, max/kernels/src/algorithm/gpu/rowwise.mojo) exists
# only on GPU and exchanges the monoid's width-1 state in whole 4-byte words, so
# a monoid whose state is narrower than one word is reachable only here -- the
# CPU cases above cannot see it, and it is silent memory corruption rather than a
# crash. Only the inner axis reaches the combine: a non-inner reduction lands on
# the tiled tier, where `rowwise.pjoin` no-ops because each thread owns its own
# output column.
#
# Which (op, dtype) pairs have a sub-word state, per each monoid's
# `join_parallel` in max/kernels/src/graph_compiler/builtin_kernels/monoids.mojo:
#   reduce_product  -- no hardware-fast scalar product exists, so every dtype
#                      takes the combine; fp16/bf16 make the state 2 bytes.
#   reduce_max/min  -- the fast-reducer dtype list covers only the 32/64-bit
#                      dtypes, so `bool` (1 byte) falls through.
#
# The sub-word integers are the same bug class -- `int8`/`int16` are legal graph
# op inputs for `reduce_max`/`reduce_min` and sit outside
# every fast-reducer dtype list -- but the legacy kernels that still handle
# these ops cannot compile them, so those cases arrive with the change that
# routes each op through the Row API.
_GPU_SUBWORD_CASES = [
    ("reduce_product", DType.float16),
    ("reduce_product", DType.bfloat16),
    ("reduce_max", DType.bool),
    ("reduce_min", DType.bool),
]

GPU_SUBWORD_SPECS = [
    _spec(op, dtype, -1, "gpu") for op, dtype in _GPU_SUBWORD_CASES
]

# Split-K cross-block join, on an accelerator. argmax/argmin are what catch a
# mistake there: their cross-thread step ends by publishing the winning index
# into the field the emit reads, so a finish that skips it returns a
# real-but-not-extreme index -- a wrong answer that still looks like a plausible
# one. reduce_max rides the same call with an exactly representable result, so
# it pins the non-arg monoids on that path too. rms_norm_spelled and
# softmax_spelled split their rows across blocks and write every element in the
# last pass.
_SPLITK_OPS = [
    "argmax",
    "argmin",
    "reduce_max",
    "rms_norm_spelled",
    "softmax_spelled",
]

GPU_SPLITK_SPECS = [_spec(op, DType.float32, -1, "gpu") for op in _SPLITK_OPS]

# Static shapes, so argmax/argmin fold an si32 index (a symbolic axis keeps
# si64) and the bf16 kernel runs at width 8. One shape per GPU tier that a heavy
# reduce-shaped body takes at that width: the warp tier at its 2-chunk cap, the
# block tier at half width (one full-width pass needs 2048 elements), and split
# K above `_SPLITK_MAX_SIMD` on few long rows.
_GPU_STATIC_ARG_CASES = [
    ("argmax", (4, 512)),
    ("argmax", (1, 1024)),
    ("argmin", (1, 1536)),
    ("argmax", (1, 262144)),
    ("argmin", (16, 196608)),
]

GPU_STATIC_ARG_SPECS = [
    RowwiseSpec(
        f"{op}_bf16_inner_gpu_{rows}x{cols}",
        op,
        DType.bfloat16,
        -1,
        _DEVICE_REFS["gpu"],
        (rows, cols),
    )
    for op, (rows, cols) in _GPU_STATIC_ARG_CASES
]


@dataclass(frozen=True)
class RmsNormSpec:
    """One compiled ``ops.rms_norm`` graph for the edge-case shapes."""

    dtype: DType
    """Element type of the input and the weight."""

    rank: int
    """Rank of the input."""

    multiply_before_cast: bool
    """Whether the weight multiplies before the cast back to ``dtype``."""

    device: str
    """``"cpu"`` or ``"gpu"``."""

    static_cols: int | None = None
    """The row width when the graph knows it, symbolic otherwise."""

    @property
    def name(self) -> str:
        order = "mul_cast" if self.multiply_before_cast else "cast_mul"
        cols = f"_c{self.static_cols}" if self.static_cols else ""
        return (
            f"rms_norm_{_DTYPE_TAGS[self.dtype]}_rank{self.rank}{cols}"
            f"_{order}_{self.device}"
        )


# Non-zero, so a dropped or misplaced offset changes the result.
RMS_NORM_WEIGHT_OFFSET = 1.0

# rms_norm compiles to a generated rowwise kernel. Rank 2 covers both
# `multiply_before_cast` branches in both precisions; ranks 1 and 5 check the
# row indexing. On a GPU, a static row width keeps the row in registers when
# the SIMD width divides it (4096) and streams it otherwise (2050, 557).
RMS_NORM_SPECS = (
    [
        RmsNormSpec(dtype, 2, multiply_before_cast, device)
        for device in _BOTH_DEVICES
        for dtype in (DType.float32, DType.bfloat16)
        for multiply_before_cast in (False, True)
    ]
    + [RmsNormSpec(DType.float32, 1, False, d) for d in _BOTH_DEVICES]
    + [RmsNormSpec(DType.bfloat16, 5, True, d) for d in _BOTH_DEVICES]
    + [
        RmsNormSpec(DType.bfloat16, 3, True, "gpu", static_cols=4096),
        RmsNormSpec(DType.bfloat16, 3, False, "gpu", static_cols=2050),
        RmsNormSpec(DType.float32, 3, False, "gpu", static_cols=557),
    ]
)


@dataclass(frozen=True)
class LayerNormSpec:
    """One compiled ``ops.layer_norm`` graph for the edge-case shapes."""

    dtype: DType
    """Element type of the input, gamma and beta."""

    rank: int
    """Rank of the input."""

    device: str
    """``"cpu"`` or ``"gpu"``."""

    static_cols: int | None = None
    """The row width when the graph knows it, symbolic otherwise."""

    @property
    def name(self) -> str:
        cols = f"_c{self.static_cols}" if self.static_cols else ""
        return (
            f"layer_norm_{_DTYPE_TAGS[self.dtype]}_rank{self.rank}{cols}"
            f"_{self.device}"
        )


# layer_norm compiles to a generated rowwise kernel over Welford's statistics.
# Ranks 1, 2 and 5 check the row indexing; on a GPU, a static row width keeps
# the row in registers (4096) or streams it (2050, 557). A static width of 1
# reduces nothing: each element is its own row.
LAYER_NORM_SPECS = (
    [
        LayerNormSpec(dtype, 2, device)
        for device in _BOTH_DEVICES
        for dtype in (DType.float32, DType.bfloat16)
    ]
    + [LayerNormSpec(DType.float32, 1, d) for d in _BOTH_DEVICES]
    + [LayerNormSpec(DType.bfloat16, 5, d) for d in _BOTH_DEVICES]
    + [
        LayerNormSpec(DType.bfloat16, 3, "gpu", static_cols=4096),
        LayerNormSpec(DType.bfloat16, 3, "gpu", static_cols=2050),
        LayerNormSpec(DType.float32, 3, "gpu", static_cols=557),
    ]
    + [LayerNormSpec(DType.float32, 3, d, static_cols=1) for d in _BOTH_DEVICES]
)


@dataclass(frozen=True)
class ResidualRmsNormSpec:
    """One compiled ``rms_norm(rms_norm(x) + residual)`` graph, which the
    graph compiler fuses into one rowwise kernel that outputs both the result
    and the sum."""

    dtype: DType
    """Element type of the inputs and the weights."""

    multiply_before_cast: bool
    """Whether each weight multiplies before the cast back to ``dtype``."""

    device: str
    """``"cpu"`` or ``"gpu"``."""

    static_cols: int | None = None
    """The row width when the graph knows it, symbolic otherwise."""

    residual_first: bool = False
    """Whether the add is written ``residual + rms_norm(x)``, as the Gemma
    layers write it."""

    sum_output: bool = True
    """Whether the graph also outputs the sum, or only the second norm reads
    it."""

    @property
    def name(self) -> str:
        order = "mul_cast" if self.multiply_before_cast else "cast_mul"
        cols = f"_c{self.static_cols}" if self.static_cols else ""
        add = "_residual_first" if self.residual_first else ""
        sum_out = "" if self.sum_output else "_no_sum"
        return (
            f"residual_rms_norm_{_DTYPE_TAGS[self.dtype]}{cols}_{order}"
            f"{add}{sum_out}_{self.device}"
        )


# The second norm's weight offset differs from the first's, so swapping the
# two norms' parameters changes the result.
RESIDUAL_RMS_NORM_EPS2 = 1e-5
RESIDUAL_RMS_NORM_WEIGHT_OFFSET2 = 0.0

# The residual op compiles to one generated rowwise kernel that caches the sum.
# Rank 2 covers both `multiply_before_cast` orders in both precisions. On a
# GPU, a static row width keeps the cache in registers when the SIMD width
# divides it (4096) and recomputes it otherwise (557).
RESIDUAL_RMS_NORM_SPECS = (
    [
        ResidualRmsNormSpec(dtype, multiply_before_cast, device)
        for device in _BOTH_DEVICES
        for dtype in (DType.float32, DType.bfloat16)
        for multiply_before_cast in (False, True)
    ]
    + [
        ResidualRmsNormSpec(DType.bfloat16, True, "gpu", static_cols=4096),
        ResidualRmsNormSpec(DType.float32, False, "gpu", static_cols=557),
    ]
    + [
        spec
        for device in _BOTH_DEVICES
        for spec in (
            ResidualRmsNormSpec(
                DType.bfloat16, True, device, residual_first=True
            ),
            ResidualRmsNormSpec(DType.bfloat16, True, device, sum_output=False),
        )
    ]
)


@dataclass(frozen=True)
class SoftmaxSpec:
    """One compiled softmax-like graph for the edge-case shapes."""

    op: str
    """``"softmax"`` or ``"logsoftmax"``."""

    dtype: DType
    """Element type of the input."""

    rank: int
    """Rank of the input."""

    device: str
    """``"cpu"`` or ``"gpu"``."""

    static_cols: int | None = None
    """The row width when the graph knows it, symbolic otherwise."""

    @property
    def name(self) -> str:
        cols = f"_c{self.static_cols}" if self.static_cols else ""
        return (
            f"{self.op}_{_DTYPE_TAGS[self.dtype]}_rank{self.rank}{cols}"
            f"_{self.device}"
        )


# softmax and logsoftmax compile to a generated rowwise kernel with two folds.
# Rank 2 runs in both precisions; ranks 1 and 5 check the row indexing. On a
# GPU, a static row width keeps the row in registers when the SIMD width
# divides it (4096) and streams it otherwise (557).
SOFTMAX_SPECS = (
    [
        SoftmaxSpec(op, dtype, 2, device)
        for op in ("softmax", "logsoftmax")
        for device in _BOTH_DEVICES
        for dtype in (DType.float32, DType.bfloat16)
    ]
    + [SoftmaxSpec("softmax", DType.float32, 1, d) for d in _BOTH_DEVICES]
    + [SoftmaxSpec("softmax", DType.bfloat16, 5, d) for d in _BOTH_DEVICES]
    + [
        SoftmaxSpec("softmax", DType.bfloat16, 3, "gpu", static_cols=4096),
        SoftmaxSpec("softmax", DType.float32, 3, "gpu", static_cols=557),
    ]
)


@dataclass(frozen=True)
class LaneGroupSpec:
    """One static-shape GPU graph whose rows are shorter than a warp's span."""

    op: str
    """``"softmax"``, ``"rms_norm"``, ``"layer_norm"``, ``"reduce_max"`` or
    ``"reduce_min"``."""

    dtype: DType
    """Element type of the input."""

    shape: tuple[int, int, int]
    """The input shape; the op reduces the last dim."""

    @property
    def name(self) -> str:
        dims = "x".join(str(d) for d in self.shape)
        return f"{self.op}_{_DTYPE_TAGS[self.dtype]}_{dims}_lane_groups_gpu"


# On a GPU, rows shorter than a warp's span share a warp, one aligned group of
# lanes per row (64-lane warps too). The shapes are static, so the row decode
# divides by the middle dim at compile time. At a 16-byte SIMD width a row
# takes 8 lanes (softmax, which caches the row), 2, 4 (layer_norm, whose state
# is several words), 16, and 1 (a row of one SIMD vector). The last two row
# counts leave the last warp part empty.
LANE_GROUP_SPECS = [
    LaneGroupSpec("softmax", DType.bfloat16, (4, 64, 64)),
    LaneGroupSpec("rms_norm", DType.bfloat16, (2, 96, 16)),
    LaneGroupSpec("layer_norm", DType.bfloat16, (4, 32, 32)),
    LaneGroupSpec("reduce_max", DType.float32, (8, 12, 64)),
    LaneGroupSpec("reduce_min", DType.float32, (2, 64, 4)),
    LaneGroupSpec("softmax", DType.bfloat16, (3, 5, 64)),
    LaneGroupSpec("layer_norm", DType.bfloat16, (1, 7, 128)),
]

SPECS_BY_NAME: dict[str, RowwiseSpec] = {
    spec.name: spec
    for spec in (
        *INNER_SPECS,
        *NONINNER_SPECS,
        *WIDE_CPU_SPECS,
        *GPU_SUBWORD_SPECS,
        *GPU_SPLITK_SPECS,
        *GPU_STATIC_ARG_SPECS,
    )
}


def build_graph(spec: RowwiseSpec) -> Graph:
    """Builds ``spec``'s single-reduction graph, with symbolic dimensions
    unless ``spec.shape`` fixes them.

    This is the single construction path the CPU producer compiles and the GPU
    consumer initializes.

    Args:
        spec: The parametrization to build.

    Returns:
        The constructed :class:`~max.graph.Graph`, ready to compile.
    """
    x_t = TensorType(
        spec.dtype,
        list(spec.shape) if spec.shape else ["r", "c"],
        device=spec.device,
    )
    w_t = TensorType(spec.dtype, ["c"], device=spec.device)
    # A per-row input: one value per row of the reduction.
    row_t = TensorType(
        spec.dtype,
        ["r", 1] if spec.axis == -1 else [1, "c"],
        device=spec.device,
    )
    if spec.op == "layer_norm":
        input_types = [x_t, w_t, w_t]  # x, gamma, beta
    elif spec.op == "rms_norm":
        input_types = [x_t, w_t]
    elif spec.op == "sum_plus_bias":
        input_types = [x_t, row_t]
    elif spec.op in ("rms_norm_spelled", "rms_norm_of_product"):
        # Gamma along the reduced axis.
        gamma_shape = ["c"] if spec.axis == -1 else ["r", 1]
        gamma_t = TensorType(spec.dtype, gamma_shape, device=spec.device)
        input_types = [x_t, gamma_t]
        if spec.op == "rms_norm_of_product":
            input_types = [x_t, x_t, gamma_t]
    else:
        input_types = [x_t]

    with Graph(spec.name, input_types=input_types) as graph:
        x = graph.inputs[0].tensor
        weights = [inp.tensor for inp in graph.inputs[1:]]
        if spec.op in FUSED_OPS:
            graph.output(_build_fused(spec.op, x, spec.axis, weights))
        else:
            graph.output(
                build_reduction(spec.op, x, spec.axis, weights=weights)
            )
    return graph


def build_rms_norm_graph(spec: RmsNormSpec) -> Graph:
    """Builds ``spec``'s ``ops.rms_norm`` graph with symbolic dimensions.

    Args:
        spec: The parametrization to build.

    Returns:
        The constructed :class:`~max.graph.Graph`, ready to compile.
    """
    dims: list[str | int] = [f"d{i}" for i in range(spec.rank)]
    if spec.static_cols:
        dims[-1] = spec.static_cols
    device = _DEVICE_REFS[spec.device]
    x_t = TensorType(spec.dtype, dims, device=device)
    w_t = TensorType(spec.dtype, dims[-1:], device=device)
    with Graph(spec.name, input_types=[x_t, w_t]) as graph:
        x, w = (inp.tensor for inp in graph.inputs)
        graph.output(
            ops.rms_norm(
                x,
                w,
                epsilon=RMS_NORM_EPS,
                weight_offset=RMS_NORM_WEIGHT_OFFSET,
                multiply_before_cast=spec.multiply_before_cast,
            )
        )
    return graph


def build_layer_norm_graph(spec: LayerNormSpec) -> Graph:
    """Builds ``spec``'s ``ops.layer_norm`` graph with symbolic dimensions.

    Args:
        spec: The parametrization to build.

    Returns:
        The constructed :class:`~max.graph.Graph`, ready to compile.
    """
    dims: list[str | int] = [f"d{i}" for i in range(spec.rank)]
    if spec.static_cols:
        dims[-1] = spec.static_cols
    device = _DEVICE_REFS[spec.device]
    x_t = TensorType(spec.dtype, dims, device=device)
    w_t = TensorType(spec.dtype, dims[-1:], device=device)
    with Graph(spec.name, input_types=[x_t, w_t, w_t]) as graph:
        x, gamma, beta = (inp.tensor for inp in graph.inputs)
        graph.output(ops.layer_norm(x, gamma, beta, epsilon=LAYER_NORM_EPS))
    return graph


def build_residual_rms_norm_graph(spec: ResidualRmsNormSpec) -> Graph:
    """Builds ``spec``'s residual ``ops.rms_norm`` graph, rank 2 with symbolic
    dimensions; it outputs the result, and the sum when ``spec.sum_output``.

    Args:
        spec: The parametrization to build.

    Returns:
        The constructed :class:`~max.graph.Graph`, ready to compile.
    """
    dims: list[str | int] = ["rows", spec.static_cols or "cols"]
    device = _DEVICE_REFS[spec.device]
    x_t = TensorType(spec.dtype, dims, device=device)
    w_t = TensorType(spec.dtype, dims[-1:], device=device)
    with Graph(spec.name, input_types=[x_t, x_t, w_t, w_t]) as graph:
        x, residual, w1, w2 = (inp.tensor for inp in graph.inputs)
        n1 = ops.rms_norm(
            x,
            w1,
            epsilon=RMS_NORM_EPS,
            weight_offset=RMS_NORM_WEIGHT_OFFSET,
            multiply_before_cast=spec.multiply_before_cast,
        )
        h = residual + n1 if spec.residual_first else n1 + residual
        y = ops.rms_norm(
            h,
            w2,
            epsilon=RESIDUAL_RMS_NORM_EPS2,
            weight_offset=RESIDUAL_RMS_NORM_WEIGHT_OFFSET2,
            multiply_before_cast=spec.multiply_before_cast,
        )
        if spec.sum_output:
            graph.output(y, h)
        else:
            graph.output(y)
    return graph


def build_softmax_graph(spec: SoftmaxSpec) -> Graph:
    """Builds ``spec``'s softmax-like graph with symbolic dimensions.

    Args:
        spec: The parametrization to build.

    Returns:
        The constructed :class:`~max.graph.Graph`, ready to compile.
    """
    dims: list[str | int] = [f"d{i}" for i in range(spec.rank)]
    if spec.static_cols:
        dims[-1] = spec.static_cols
    x_t = TensorType(spec.dtype, dims, device=_DEVICE_REFS[spec.device])
    with Graph(spec.name, input_types=[x_t]) as graph:
        x = graph.inputs[0].tensor
        op = ops.softmax if spec.op == "softmax" else ops.logsoftmax
        graph.output(op(x))
    return graph


def _build_fused(
    op: str, x: TensorValue, axis: int, inputs: list[TensorValue]
) -> TensorValue:
    if op == "sum_plus_bias":
        (bias,) = inputs
        return ops.sum(x, axis=axis) + bias
    if op == "rms_norm_of_product":
        scale, gamma = inputs
        return _build_fused("rms_norm_spelled", x * scale, axis, [gamma])
    if op == "rms_norm_spelled":
        (gamma,) = inputs
        xf = ops.cast(x, DType.float32)
        inv = ops.rsqrt(ops.mean(xf * xf, axis=axis) + RMS_NORM_EPS)
        return ops.cast(xf * inv * ops.cast(gamma, DType.float32), x.dtype)
    if op == "softmax_spelled":
        xf = ops.cast(x, DType.float32)
        e = ops.exp(xf - ops.max(xf, axis=axis))
        return ops.cast(e * (1.0 / ops.sum(e, axis=axis)), x.dtype)
    raise ValueError(f"unknown fused graph {op!r}")


def build_lane_group_graph(spec: LaneGroupSpec) -> Graph:
    """Builds ``spec``'s graph, with ``spec.shape`` static.

    Args:
        spec: The parametrization to build.

    Returns:
        The constructed :class:`~max.graph.Graph`, ready to compile.
    """
    device = _DEVICE_REFS["gpu"]
    input_types = [TensorType(spec.dtype, list(spec.shape), device=device)]
    num_weights = {"rms_norm": 1, "layer_norm": 2}.get(spec.op, 0)
    input_types += [
        TensorType(spec.dtype, [spec.shape[-1]], device=device)
    ] * num_weights
    with Graph(spec.name, input_types=input_types) as graph:
        x, *weights = (inp.tensor for inp in graph.inputs)
        graph.output(build_reduction(spec.op, x, -1, weights=weights))
    return graph
