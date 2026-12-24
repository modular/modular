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
"""GLM-5.3-Flash op probe (harness H2): generic graph ops on one SoC.

Lowers each generic op GLM-5.3-Flash emits outside its dedicated kernels at
the model's per-SoC TP8 shape and dtype, runs it on one SoC, and compares it
with numpy. Every case prints one row of the op table (op, shape, dtype,
pass or fail, max abs error); the whole table prints when the module ends.
An op that fails here needs a kernel; the probe tries nothing else.

Per-SoC widths are the published config divided by TP8: 64 KDA heads of 128
(8 per SoC, 1024 channels per projection, 3072 conv channels), dense MLP
width 12288 (1536 per SoC), expert width 2048 (256 per SoC, every SoC holding
a column slice of every expert, so it sees all ``8 T`` token-expert rows).
The router (288 experts over the 4096 hidden width) is replicated. Token
counts 1, 64 and 2048 are decode, a prefill chunk, and the 2048-token
context ceiling.

The precision follows the reference: KDA's gate, l2norm and output norm run
in float32 at every weight dtype, the router runs in float32
(``moe_router_dtype``), and activations GLM keeps in bf16 run in fp16 here.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import pytest
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, TensorValue, ops

_TENSOR_PARALLEL = 8
_HIDDEN = 4096
_KDA_HEADS = 64 // _TENSOR_PARALLEL
_KDA_HEAD_DIM = 128
_KDA_WIDTH = _KDA_HEADS * _KDA_HEAD_DIM
_DENSE_FFN_WIDTH = 12288 // _TENSOR_PARALLEL
_EXPERT_FFN_WIDTH = 2048 // _TENSOR_PARALLEL
_NUM_EXPERTS = 288
_EXPERTS_PER_TOKEN = 8
_SWIGLU_LIMIT = 10.0
_RMS_NORM_EPS = 1e-5
_L2NORM_EPS = 1e-6
_TOKEN_COUNTS = (1, 64, 2048)

# A float32 lowering is accurate to a few ulp (about 1e-7 relative); one that
# rounds through fp16 is off by about 5e-4. The bound sits between the two.
_FLOAT32_RTOL = 1e-5
_FLOAT32_ATOL = 1e-6
# The router GEMV accumulates 4096 products, so its bound is relative to the
# output's magnitude rather than per element; fp16 inputs land near 1e-3.
_GEMV_RTOL_OF_MAX = 1e-4

_TABLE: list[tuple[str, ...]] = []


@dataclass(frozen=True)
class _Probe:
    """One op at one GLM site."""

    case_id: str
    op: str
    site: str
    dtype: DType
    input_shapes: Callable[[int], list[list[int]]]
    make_inputs: Callable[[np.random.Generator, int], list[np.ndarray]]
    build: Callable[[list[TensorValue]], list[TensorValue]]
    reference: Callable[[list[np.ndarray]], list[np.ndarray]]
    comparison: str
    """``float32``, ``exact``, ``top_k`` or ``gemv``."""


def _uniform(
    rng: np.random.Generator, low: float, high: float, shape: Sequence[int]
) -> np.ndarray:
    return rng.uniform(low, high, shape).astype(np.float32)


def _kda_shape(t: int) -> list[int]:
    return [t, _KDA_HEADS, _KDA_HEAD_DIM]


def _f64(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float64)


def _scalar(value: float, like: TensorValue) -> TensorValue:
    return ops.constant(value, like.dtype, device=like.device)


def _softplus(x: TensorValue) -> TensorValue:
    # MAX has no softplus op; this is the stable form the DeepSeek-V4 router
    # uses (``deepseekV4_modulev3/layers/moe.py``).
    zero, one = _scalar(0.0, x), _scalar(1.0, x)
    return ops.max(x, zero) + ops.log(one + ops.exp(-ops.abs(x)))


def _l2norm(x: TensorValue) -> TensorValue:
    # The reference adds eps under the root, not ``max(norm, eps)``.
    return x * ops.rsqrt(ops.sum(x * x, axis=-1) + _scalar(_L2NORM_EPS, x))


def _l2norm_reference(x: np.ndarray) -> np.ndarray:
    x = _f64(x)
    return x / np.sqrt((x * x).sum(axis=-1, keepdims=True) + _L2NORM_EPS)


def _gated_rms_norm(
    y: TensorValue, gate: TensorValue, weight: TensorValue
) -> TensorValue:
    # Normalize, scale, then gate: the order of ``o_norm`` in the KDA
    # reference, not MAX's fused ``gated_group_rmsnorm``.
    normed = ops.rms_norm(
        y,
        weight,
        epsilon=_RMS_NORM_EPS,
        weight_offset=0.0,
        multiply_before_cast=False,
    )
    return normed * ops.sigmoid(gate)


def _gated_rms_norm_reference(
    y: np.ndarray, gate: np.ndarray, weight: np.ndarray
) -> np.ndarray:
    y, gate, weight = _f64(y), _f64(gate), _f64(weight)
    rms = np.sqrt((y * y).mean(axis=-1, keepdims=True) + _RMS_NORM_EPS)
    return weight * (y / rms) / (1.0 + np.exp(-gate))


def _sigmoid_reference(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-_f64(x)))


def _clamp(x: TensorValue) -> TensorValue:
    lower = _scalar(-_SWIGLU_LIMIT, x)
    upper = _scalar(_SWIGLU_LIMIT, x)
    return ops.min(ops.max(x, lower), upper)


def _clamp_reference(x: np.ndarray) -> np.ndarray:
    limit = np.float16(_SWIGLU_LIMIT)
    return np.clip(x, -limit, limit)


def _expert_rows(t: int) -> list[int]:
    return [_EXPERTS_PER_TOKEN * t, _EXPERT_FFN_WIDTH]


def _router_scores(rng: np.random.Generator, t: int) -> np.ndarray:
    # Sigmoid scores plus the selection bias; the checkpoint's
    # ``e_score_correction_bias`` spans about 5 to 14.5.
    scores = 1.0 / (1.0 + np.exp(-rng.normal(0.0, 2.0, (t, _NUM_EXPERTS))))
    bias = rng.uniform(5.0, 14.5, _NUM_EXPERTS)
    return (scores + bias).astype(np.float32)


def _top_k_reference(x: np.ndarray) -> list[np.ndarray]:
    order = np.argsort(-x, axis=-1, kind="stable")[:, :_EXPERTS_PER_TOKEN]
    return [np.take_along_axis(x, order, axis=-1), order]


def _swiglu_preactivation(
    rng: np.random.Generator, shape: Sequence[int]
) -> np.ndarray:
    # Wide enough that a good share of entries sits past the +-10 limit.
    return rng.normal(0.0, 6.0, shape).astype(np.float16)


def _router_matmul(x: TensorValue, weight: TensorValue) -> TensorValue:
    return ops.custom(
        "moe.glm53.router.matmul_f32",
        device=x.device,
        values=[x, weight],
        out_types=[
            TensorType(DType.float32, [x.shape[0], weight.shape[0]], x.device)
        ],
    )[0].tensor


def _probes() -> list[_Probe]:
    f32, f16 = DType.float32, DType.float16
    return [
        _Probe(
            case_id="exp",
            op="exp",
            site="KDA forget gate: exp(A_log), exp(log_alpha)",
            dtype=f32,
            input_shapes=lambda t: [_kda_shape(t)],
            # log_alpha lies in (-5, 0]; the checkpoint's A_log in
            # [-0.07, 2.83].
            make_inputs=lambda rng, t: [
                _uniform(rng, -5.0, 3.0, _kda_shape(t))
            ],
            build=lambda x: [ops.exp(x[0])],
            reference=lambda x: [np.exp(_f64(x[0]))],
            comparison="float32",
        ),
        _Probe(
            case_id="softplus",
            op="softplus",
            site="KDA softplus gate (unbounded form)",
            dtype=f32,
            input_shapes=lambda t: [_kda_shape(t)],
            make_inputs=lambda rng, t: [
                _uniform(rng, -20.0, 20.0, _kda_shape(t))
            ],
            build=lambda x: [_softplus(x[0])],
            reference=lambda x: [np.logaddexp(0.0, _f64(x[0]))],
            comparison="float32",
        ),
        _Probe(
            case_id="sigmoid_kda",
            op="sigmoid",
            site="KDA forget gate, beta, output gate",
            dtype=f32,
            input_shapes=lambda t: [_kda_shape(t)],
            make_inputs=lambda rng, t: [
                _uniform(rng, -20.0, 20.0, _kda_shape(t))
            ],
            build=lambda x: [ops.sigmoid(x[0])],
            reference=lambda x: [_sigmoid_reference(x[0])],
            comparison="float32",
        ),
        _Probe(
            case_id="sigmoid_router",
            op="sigmoid",
            site="router scores",
            dtype=f32,
            input_shapes=lambda t: [[t, _NUM_EXPERTS]],
            make_inputs=lambda rng, t: [
                _uniform(rng, -8.0, 8.0, [t, _NUM_EXPERTS])
            ],
            build=lambda x: [ops.sigmoid(x[0])],
            reference=lambda x: [_sigmoid_reference(x[0])],
            comparison="float32",
        ),
        # The NSP's exp is wrong above an argument of about 88.03 (a finding
        # of the kernel lane); these rows probe the generic ops past +-88.
        _Probe(
            case_id="exp_overflow_edge",
            op="exp",
            site="fp32 range edge, arguments 80 to 88.7",
            dtype=f32,
            input_shapes=lambda t: [_kda_shape(t)],
            make_inputs=lambda rng, t: [
                _uniform(rng, 80.0, 88.7, _kda_shape(t))
            ],
            build=lambda x: [ops.exp(x[0])],
            reference=lambda x: [np.exp(_f64(x[0]))],
            comparison="float32",
        ),
        _Probe(
            case_id="sigmoid_wide",
            op="sigmoid",
            site="KDA gates and output gate, arguments -200 to 200",
            dtype=f32,
            input_shapes=lambda t: [_kda_shape(t)],
            make_inputs=lambda rng, t: [
                _uniform(rng, -200.0, 200.0, _kda_shape(t))
            ],
            build=lambda x: [ops.sigmoid(x[0])],
            reference=lambda x: [_sigmoid_reference(x[0])],
            comparison="float32",
        ),
        _Probe(
            case_id="silu_wide",
            op="silu",
            site="clamped SwiGLU gate, dense MLP, arguments -200 to 10",
            dtype=f32,
            input_shapes=lambda t: [[t, _DENSE_FFN_WIDTH]],
            make_inputs=lambda rng, t: [
                _uniform(rng, -200.0, 10.0, [t, _DENSE_FFN_WIDTH])
            ],
            build=lambda x: [ops.silu(x[0])],
            reference=lambda x: [_f64(x[0]) * _sigmoid_reference(x[0])],
            comparison="float32",
        ),
        _Probe(
            case_id="l2norm",
            op="l2norm",
            site="KDA q and k over head_dim",
            dtype=f32,
            input_shapes=lambda t: [_kda_shape(t)],
            make_inputs=lambda rng, t: [
                rng.normal(0.0, 1.0, _kda_shape(t)).astype(np.float32)
            ],
            build=lambda x: [_l2norm(x[0])],
            reference=lambda x: [_l2norm_reference(x[0])],
            comparison="float32",
        ),
        _Probe(
            case_id="rsqrt",
            op="rsqrt",
            site="per-head l2norm and RMS denominators",
            dtype=f32,
            input_shapes=lambda t: [[t, _KDA_HEADS, 1]],
            make_inputs=lambda rng, t: [
                (10.0 ** rng.uniform(-5.0, 3.0, [t, _KDA_HEADS, 1])).astype(
                    np.float32
                )
            ],
            build=lambda x: [ops.rsqrt(x[0])],
            reference=lambda x: [1.0 / np.sqrt(_f64(x[0]))],
            comparison="float32",
        ),
        _Probe(
            case_id="gated_rms_norm",
            op="gated RMSNorm",
            site="KDA o_norm: rms_norm(y) * w * sigmoid(gate)",
            dtype=f32,
            input_shapes=lambda t: [
                _kda_shape(t),
                _kda_shape(t),
                [_KDA_HEAD_DIM],
            ],
            # The checkpoint's o_norm weights span about 0.04 to 1.01.
            make_inputs=lambda rng, t: [
                rng.normal(0.0, 0.5, _kda_shape(t)).astype(np.float32),
                rng.normal(0.0, 2.0, _kda_shape(t)).astype(np.float32),
                _uniform(rng, 0.04, 1.01, [_KDA_HEAD_DIM]),
            ],
            build=lambda x: [_gated_rms_norm(x[0], x[1], x[2])],
            reference=lambda x: [_gated_rms_norm_reference(*x)],
            comparison="float32",
        ),
        _Probe(
            case_id="min_dense",
            op="min",
            site="clamped SwiGLU gate, dense MLP",
            dtype=f16,
            input_shapes=lambda t: [[t, _DENSE_FFN_WIDTH]],
            make_inputs=lambda rng, t: [
                _swiglu_preactivation(rng, [t, _DENSE_FFN_WIDTH])
            ],
            build=lambda x: [ops.min(x[0], _scalar(_SWIGLU_LIMIT, x[0]))],
            reference=lambda x: [np.minimum(x[0], np.float16(_SWIGLU_LIMIT))],
            comparison="exact",
        ),
        _Probe(
            case_id="min_experts",
            op="min",
            site="clamped SwiGLU gate, routed experts",
            dtype=f16,
            input_shapes=lambda t: [_expert_rows(t)],
            make_inputs=lambda rng, t: [
                _swiglu_preactivation(rng, _expert_rows(t))
            ],
            build=lambda x: [ops.min(x[0], _scalar(_SWIGLU_LIMIT, x[0]))],
            reference=lambda x: [np.minimum(x[0], np.float16(_SWIGLU_LIMIT))],
            comparison="exact",
        ),
        _Probe(
            case_id="clamp_dense",
            op="clamp",
            site="clamped SwiGLU up, dense MLP",
            dtype=f16,
            input_shapes=lambda t: [[t, _DENSE_FFN_WIDTH]],
            make_inputs=lambda rng, t: [
                _swiglu_preactivation(rng, [t, _DENSE_FFN_WIDTH])
            ],
            build=lambda x: [_clamp(x[0])],
            reference=lambda x: [_clamp_reference(x[0])],
            comparison="exact",
        ),
        _Probe(
            case_id="clamp_experts",
            op="clamp",
            site="clamped SwiGLU up, routed experts",
            dtype=f16,
            input_shapes=lambda t: [_expert_rows(t)],
            make_inputs=lambda rng, t: [
                _swiglu_preactivation(rng, _expert_rows(t))
            ],
            build=lambda x: [_clamp(x[0])],
            reference=lambda x: [_clamp_reference(x[0])],
            comparison="exact",
        ),
        _Probe(
            case_id="top_k",
            op="top_k",
            site="router selection, k = 8 of 288",
            dtype=f32,
            input_shapes=lambda t: [[t, _NUM_EXPERTS]],
            make_inputs=lambda rng, t: [_router_scores(rng, t)],
            build=lambda x: list(
                ops.top_k(x[0], k=_EXPERTS_PER_TOKEN, axis=-1)
            ),
            reference=lambda x: _top_k_reference(x[0]),
            comparison="top_k",
        ),
        _Probe(
            case_id="fp32_gemv",
            op="fp32 GEMV (K5)",
            site="router logits, [T, 4096] x [288, 4096]^T",
            dtype=f32,
            input_shapes=lambda t: [[t, _HIDDEN], [_NUM_EXPERTS, _HIDDEN]],
            # The checkpoint's router weight has mean |w| of about 0.025.
            make_inputs=lambda rng, t: [
                rng.normal(0.0, 1.0, [t, _HIDDEN]).astype(np.float32),
                rng.normal(0.0, 0.03, [_NUM_EXPERTS, _HIDDEN]).astype(
                    np.float32
                ),
            ],
            # `mo.matmul` is fp16 only on Dragonfly; kernel K5 is the router's
            # fp32 product, the op the model calls.
            build=lambda x: [_router_matmul(x[0], x[1])],
            reference=lambda x: [_f64(x[0]) @ _f64(x[1]).T],
            comparison="gemv",
        ),
        _Probe(
            case_id="concat",
            op="concat",
            site="KDA q, k, v projections to the conv input",
            dtype=f16,
            input_shapes=lambda t: [[t, _KDA_WIDTH]] * 3,
            make_inputs=lambda rng, t: [
                rng.normal(0.0, 1.0, [t, _KDA_WIDTH]).astype(np.float16)
                for _ in range(3)
            ],
            build=lambda x: [ops.concat(x, axis=-1)],
            reference=lambda x: [np.concatenate(x, axis=-1)],
            comparison="exact",
        ),
        _Probe(
            case_id="split",
            op="split",
            site="KDA conv output to q, k, v",
            dtype=f32,
            input_shapes=lambda t: [[t, 3 * _KDA_WIDTH]],
            make_inputs=lambda rng, t: [
                rng.normal(0.0, 1.0, [t, 3 * _KDA_WIDTH]).astype(np.float32)
            ],
            build=lambda x: list(ops.split(x[0], [_KDA_WIDTH] * 3, axis=-1)),
            reference=lambda x: np.split(x[0], 3, axis=-1),
            comparison="exact",
        ),
    ]


_PROBES = _probes()


def _shape_label(shapes: list[list[int]]) -> str:
    return ", ".join("x".join(str(d) for d in s) for s in shapes)


def _compare(
    comparison: str, device: list[np.ndarray], expected: list[np.ndarray]
) -> tuple[bool, float]:
    """Returns ``(passed, max_abs_error)`` over every output."""
    if comparison == "top_k":
        values, indices = device[0], device[1].astype(np.int64)
        ref_values, ref_indices = expected
        # The router consumes the selected set, so the order within the k
        # selected need not match; the values and the set must.
        order = np.argsort(-values, axis=-1, kind="stable")
        values = np.take_along_axis(values, order, axis=-1)
        indices = np.take_along_axis(indices, order, axis=-1)
        error = float(np.max(np.abs(_f64(values) - _f64(ref_values))))
        same_set = np.array_equal(
            np.sort(indices, axis=-1), np.sort(ref_indices, axis=-1)
        )
        return same_set and error == 0.0, error

    passed, error = True, 0.0
    for out, ref in zip(device, expected, strict=True):
        diff = np.abs(_f64(out) - _f64(ref))
        error = max(error, float(np.max(diff)))
        if comparison == "exact":
            passed &= np.array_equal(out, ref)
        elif comparison == "float32":
            bound = _FLOAT32_ATOL + _FLOAT32_RTOL * np.abs(_f64(ref))
            passed &= bool(np.all(diff <= bound))
        elif comparison == "gemv":
            passed &= error <= _GEMV_RTOL_OF_MAX * float(np.max(np.abs(ref)))
        else:
            raise ValueError(comparison)
    return passed, error


@pytest.fixture(scope="module")
def device() -> Accelerator:
    return Accelerator(0)


@pytest.fixture(scope="module")
def session(device: Accelerator) -> InferenceSession:
    return InferenceSession(devices=[device])


@pytest.fixture(scope="module", autouse=True)
def _print_table() -> Iterator[None]:
    yield
    header = ("op", "site", "shape", "dtype", "result", "max abs error")
    print("\nGLM-5.3-Flash op probe, one SoC, per-SoC TP8 shapes")
    print(" | ".join(header))
    for row in _TABLE:
        print(" | ".join(row))


@pytest.mark.parametrize("tokens", _TOKEN_COUNTS, ids=lambda t: f"T{t}")
@pytest.mark.parametrize(
    "probe",
    _PROBES,
    ids=[p.case_id for p in _PROBES],
)
def test_glm53_op(
    probe: _Probe,
    tokens: int,
    device: Accelerator,
    session: InferenceSession,
) -> None:
    """Lowers one op at one GLM site and token count, and checks it."""
    rng = np.random.default_rng(seed=tokens)
    shapes = probe.input_shapes(tokens)
    inputs = probe.make_inputs(rng, tokens)
    expected = probe.reference(inputs)
    device_ref = DeviceRef.from_device(device)
    input_types = [
        TensorType(DType.from_numpy(x.dtype), shape, device=device_ref)
        for x, shape in zip(inputs, shapes, strict=True)
    ]
    row = (probe.op, probe.site, _shape_label(shapes), str(probe.dtype))

    try:
        with Graph(
            f"glm53_probe_{probe.case_id}_{tokens}",
            input_types=input_types,
        ) as graph:
            graph.output(*probe.build([v.tensor for v in graph.inputs]))
        model = session.load(graph)
        buffers = [
            Buffer.from_numpy(x).to(model.input_devices[i])
            for i, x in enumerate(inputs)
        ]
        outputs = [out.to_numpy() for out in model.execute(*buffers)]
    except Exception as error:
        message = str(error).strip().splitlines()
        reason = message[0] if message else type(error).__name__
        _TABLE.append((*row, f"fail: {reason[:160]}", "n/a"))
        print("ROW", " | ".join(_TABLE[-1]))
        raise

    finite = all(
        np.all(np.isfinite(out))
        for out in outputs
        if np.issubdtype(out.dtype, np.floating)
    )
    passed, error = _compare(probe.comparison, outputs, expected)
    result = "pass" if passed and finite else "fail"
    error_text = f"{error:.3e}"
    if not finite:
        out, arg = outputs[0], inputs[0]
        bad = ~np.isfinite(out)
        result = (
            f"fail: {int(np.isnan(out).sum())} NaN, {int(np.isinf(out).sum())}"
            f" inf, at inputs {float(arg[bad].min()):.2f} to"
            f" {float(arg[bad].max()):.2f}"
        )
        error_text = "n/a"
    _TABLE.append((*row, result, error_text))
    print("ROW", " | ".join(_TABLE[-1]))
    assert finite, f"{probe.op} at T={tokens} produced inf or NaN"
    assert passed, f"{probe.op} at T={tokens}: max abs error {error:.3e}"
