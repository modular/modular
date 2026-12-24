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
"""`attention.dsa_layer` and `attention.dsa_layer.indexed` through
`ops.inplace_custom` on one SoC, at the 744B layer's per-device shapes of
`glm53_dsa_layer_plain_golden.py` (hidden 6144, 8 heads, 256 experts, no
SwiGLU clamp): pins the names, operand order, parameters and in-place caches
the GLM-5 pipeline calls.

A shared layer (a given selection, MoE) runs a decode and a ragged prefill; a
full layer (its own token-level indexer) runs a decode and a ragged prefill
with the dense MLP and with the MoE. Each case grades the layer output and
the new latent cache rows with the golden's `check`, a full layer's over the
selection it wrote. `test_glm53_dsa_layer_plain` grades the same entries,
called directly, on these cases, its full layers' selections and index keys
also against the standalone indexer.

`DSA_LAYER_GRAPH_CASES` (comma-separated case names) runs a subset.
"""

from __future__ import annotations

import os

import glm53_dsa_layer_plain_golden as golden
import numpy as np
import pytest
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

_F16, _F32, _U8, _I8 = DType.float16, DType.float32, DType.uint8, DType.int8
_U32, _I32 = DType.uint32, DType.int32

# (op, moe, cases), small cases first.
_KINDS = {
    "shared_moe": (
        "attention.dsa_layer",
        True,
        ["l744_moe_decode_2600", "l744_moe_prefill_131_29"],
    ),
    "full_dense": (
        "attention.dsa_layer.indexed",
        False,
        ["l744_dense_full_decode_37", "l744_dense_full_prefill_90_70"],
    ),
    "full_moe": (
        "attention.dsa_layer.indexed",
        True,
        ["l744_moe_full_decode_2600", "l744_moe_full_prefill_90_70"],
    ),
}

_WEIGHTS = [
    "a_gamma",
    "w_qa",
    "w_kva",
    "qa_gamma",
    "kva_gamma",
    "w_qb",
    "kv_b",
    "w_o",
]
_FFN = [
    "f_gamma",
    "gate_weight",
    "bias",
    "shared_gate",
    "shared_up",
    "shared_down",
    "experts_gate",
    "experts_up",
    "experts_down",
]
_INDEX_WEIGHTS = ["w_wk", "w_wp", "kn_gamma", "kn_beta", "w_wqb"]
# A dense layer's router and routed experts are one-element placeholders of
# the ranks the op takes.
_PLACEHOLDER_SHAPES = {
    "gate_weight": (1, 1),
    "experts_gate": (1, 1, 1),
    "experts_up": (1, 1, 1),
    "experts_down": (1, 1, 1),
}


def _cases(names: list[str]) -> list[str]:
    only = os.environ.get("DSA_LAYER_GRAPH_CASES")
    if not only:
        return names
    return [n for n in names if n in only.split(",")]


def _weights(moe: bool, indexed: bool) -> dict[str, np.ndarray]:
    w = dict(golden.weights())
    if not moe:
        for key, shape in _PLACEHOLDER_SHAPES.items():
            w[key] = w[key].reshape(shape)
    if indexed:
        w.update(golden.index_weights())
    return w


def _inputs(
    case: dict[str, np.ndarray], w: dict[str, np.ndarray], indexed: bool
) -> list[np.ndarray]:
    """The op's values in graph order, the host scalars last."""
    # The op needs `freqs` rows for every position up to max_cache_length +
    # max_prompt_length; the golden draws them up to the longest sequence.
    max_prompt, max_cache = int(case["max_prompt"]), int(case["max_cache"])
    freqs = golden.freqs(max(case["freqs"].shape[0], max_cache + max_prompt))
    values = [case["x"]] + [w[k] for k in _WEIGHTS]
    values += [
        case["pool"],
        case["cache_lengths"],
        case["latent_lut"],
        case["row_offsets"],
    ]
    values += [w[k] for k in _FFN]
    if indexed:
        values += [w[k] for k in _INDEX_WEIGHTS]
        values += [
            case["index_codes"],
            case["index_scales"],
            case["lut"],
            case["cache_lengths"],
        ]
    else:
        values.append(case["selection_in"])
    values += [
        freqs,
        np.array([max_prompt], dtype=np.uint32),
        np.array([max_cache], dtype=np.uint32),
    ]
    return [np.ascontiguousarray(v) for v in values]


def _graph(
    kind: str,
    op: str,
    moe: bool,
    indexed: bool,
    host: list[np.ndarray],
    dev: DeviceRef,
) -> Graph:
    """The layer op over graph inputs shaped as `host` (the caches as
    buffers, the step's dims symbolic)."""
    dims = {
        "x": ["T", golden.HIDDEN],
        "pool": ["N", 1, golden.LAYERS, golden.PAGE, 1, golden.ROW],
        "cache_lengths": ["B"],
        "latent_lut": ["B", "P"],
        "row_offsets": ["R"],
        "selection": ["T", golden.WIDTH],
        "index_codes": ["N", 1, golden.LAYERS, golden.PAGE, 1, golden.ID],
        "index_scales": ["N", 1, golden.LAYERS, golden.PAGE, 1, 1],
        "freqs": ["F", golden.ROPE],
    }
    names = ["x"] + _WEIGHTS + ["pool", "cache_lengths", "latent_lut"]
    names += ["row_offsets"] + _FFN
    if indexed:
        names += _INDEX_WEIGHTS + ["index_codes", "index_scales"]
        names += ["latent_lut", "cache_lengths"]
    else:
        names.append("selection")
    names += ["freqs"]
    buffers = {"pool", "index_codes", "index_scales"}
    types: list[TensorType | BufferType] = []
    for name, array in zip(names, host, strict=False):
        shape = dims.get(name, list(array.shape))
        dtype = DType.from_numpy(array.dtype)
        kind_type = BufferType if name in buffers else TensorType
        types.append(kind_type(dtype, shape, dev))
    cpu = DeviceRef.CPU()
    types += [TensorType(_U32, [1], cpu), TensorType(_U32, [1], cpu)]

    with Graph(f"dsa_layer_{kind}", input_types=types) as graph:
        values = [
            v.buffer if isinstance(t, BufferType) else v.tensor
            for v, t in zip(graph.inputs, types, strict=True)
        ]
        layer = ops.constant(golden.LAYER_IDX, dtype=_U32, device=cpu)
        values.insert(len(_WEIGHTS) + 5, layer)
        x = values[0]
        out_types = [TensorType(_F16, x.shape, dev)]
        parameters: dict[str, bool | int | float] = {
            "num_heads": golden.HEADS,
            "qk_head_dim": golden.QK,
            "v_head_dim": golden.V,
            "rope_dim": golden.ROPE,
            "scale": golden.SCALE,
            "epsilon": golden.EPSILON,
            "rms_norm_eps": golden.RMS_NORM_EPS,
            "top_k": golden.TOP_K,
            "inter_dim": golden.SHARED_DIM if moe else golden.DENSE_DIM,
            "moe_dim": golden.MOE_DIM,
            "swiglu_limit": 0.0,
            "routed_scaling_factor": 2.5,
            "moe": moe,
            "rank_id": 0,
            "num_ranks": 1,
        }
        if indexed:
            out_types.append(TensorType(_I32, [x.shape[0], golden.WIDTH], dev))
            parameters["qs_head_scale"] = golden.QS_HEAD_SCALE
            parameters["qs_dim_scale"] = golden.QS_DIM_SCALE
        outs = ops.inplace_custom(
            op,
            device=dev,
            values=values,
            out_types=out_types,
            parameters=parameters,
        )
        graph.output(*outs)
    return graph


def _host(buffer: Buffer) -> np.ndarray:
    return buffer.to(CPU()).to_numpy()


@pytest.mark.parametrize("kind", list(_KINDS))
def test_dsa_layer_graph(kind: str) -> None:
    op, moe, names = _KINDS[kind]
    names = _cases(names)
    if not names:
        pytest.skip("no case selected")
    indexed = op.endswith(".indexed")
    golden.use("744b", not moe)
    w = _weights(moe, indexed)
    accel = Accelerator(0)
    session = InferenceSession(devices=[accel])
    dev = DeviceRef.from_device(accel)
    model = None
    failed = []
    for name in names:
        case = golden.make_case(name)
        assert int(case["layer"]) == golden.LAYER_IDX
        host = _inputs(case, w, indexed)
        if model is None:
            model = session.load(_graph(kind, op, moe, indexed, host, dev))
        bufs = [
            Buffer.from_numpy(a).to(model.input_devices[i])
            for i, a in enumerate(host)
        ]
        outs = model.execute(*bufs)
        out = _host(outs[0])
        pool = _host(bufs[len(_WEIGHTS) + 1])
        checked = case
        if indexed:
            checked = dict(case, selection=_host(outs[1]))
        ok, line = golden.check(name, checked, out, pool)
        print(line, flush=True)
        if not ok:
            failed.append(name)
    assert not failed, failed
