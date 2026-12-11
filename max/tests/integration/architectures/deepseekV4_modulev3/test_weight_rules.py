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
"""The DeepSeek-V4 weight rules against the converter, per operation.

The rules path loads the checkpoint as stored: rules only rename, relabel
and drop, and the graph does the data changes. Each case adapts one
L8-shaped random tensor through the rules, runs the graph op the module
runs on the rules path, and compares the result with the converter's
tensor for the same weight: same name, dtype, shape and bytes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TypeVar
from unittest.mock import NonCallableMock

import numpy as np
from max import functional as F
from max import tree
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph
from max.graph.type import Shape
from max.graph.weights import WeightData
from max.nn._weight_utils import _ExternalWeight, name_weights
from max.nn.quant_config import QuantConfig
from max.pipelines.architectures.deepseekV4_modulev3 import weight_adapters
from max.pipelines.architectures.deepseekV4_modulev3.layers.compressor import (
    ConcatenatedCompressorProjections,
)
from max.pipelines.architectures.deepseekV4_modulev3.layers.moe import (
    DeepseekV4RoutedExperts,
)
from max.pipelines.architectures.deepseekV4_modulev3.layers.quantization import (
    ConcatenatedFp8Linear,
)
from max.pipelines.architectures.deepseekV4_modulev3.model_config import (
    DeepseekV4Config,
)
from max.pipelines.architectures.deepseekV4_modulev3.weight_adapters import (
    deepseek_v4_weight_rules,
)
from max.pipelines.lib.weight_transform import WeightTransform
from max.tensor import Tensor, default_device

# Any module type, for the declaration helper.
_M = TypeVar("_M")

_LAYERS = 8
_EXPERTS = 8  # count-agnostic stacking; the real count is gate-covered
_HIDDEN = 4096
_Q_LORA = 1024
_HEAD_DIM = 512
_INTER = 2048
_BLOCK = 128

_RNG = np.random.default_rng(0)


def _weight(name: str, dtype: DType, shape: tuple[int, ...]) -> WeightData:
    """A random checkpoint tensor of the stored dtype."""
    if dtype == DType.float8_e8m0fnu:
        # Codes near 127, so the widened scales stay in f32 range.
        bits: np.ndarray = _RNG.integers(120, 136, size=shape, dtype=np.uint8)
    elif dtype == DType.float8_e4m3fn:
        bits = _RNG.integers(0, 200, size=shape, dtype=np.uint8)
    elif dtype == DType.int8:
        bits = _RNG.integers(0, 256, size=shape, dtype=np.uint8)
    elif dtype == DType.bfloat16:
        bits = _RNG.integers(0, 1 << 16, size=shape, dtype=np.uint16)
    elif dtype == DType.float32:
        bits = _RNG.standard_normal(shape, dtype=np.float32)
    elif dtype == DType.int64:
        bits = _RNG.integers(0, 64, size=shape, dtype=np.int64)
    else:
        raise ValueError(f"no fixture bytes for {dtype}")
    buffer = Buffer.from_numpy(np.ascontiguousarray(bits))
    if dtype != DType.from_numpy(bits.dtype):
        buffer = buffer.view(dtype)
    return WeightData(buffer, name, dtype, Shape(shape))


def _checkpoint() -> dict[str, WeightData]:
    """One L8-shaped layer of every tensor kind, plus a DSpark stage."""
    l = "layers.0"
    t: dict[str, WeightData] = {}
    t[f"{l}.hc_attn_fn"] = _weight(
        f"{l}.hc_attn_fn", DType.float32, (24, 4 * _HIDDEN)
    )
    t[f"{l}.hc_ffn_base"] = _weight(f"{l}.hc_ffn_base", DType.float32, (24,))
    t["hc_head_scale"] = _weight("hc_head_scale", DType.float32, (1,))
    t[f"{l}.attn_norm.weight"] = _weight(
        f"{l}.attn_norm.weight", DType.bfloat16, (_HIDDEN,)
    )
    t[f"{l}.attn.wq_a.weight"] = _weight(
        f"{l}.attn.wq_a.weight", DType.float8_e4m3fn, (_Q_LORA, _HIDDEN)
    )
    t[f"{l}.attn.wq_a.scale"] = _weight(
        f"{l}.attn.wq_a.scale",
        DType.float8_e8m0fnu,
        (_Q_LORA // _BLOCK, _HIDDEN // _BLOCK),
    )
    t[f"{l}.attn.wkv.weight"] = _weight(
        f"{l}.attn.wkv.weight", DType.float8_e4m3fn, (_HEAD_DIM, _HIDDEN)
    )
    t[f"{l}.attn.wkv.scale"] = _weight(
        f"{l}.attn.wkv.scale",
        DType.float8_e8m0fnu,
        (_HEAD_DIM // _BLOCK, _HIDDEN // _BLOCK),
    )
    t[f"{l}.attn.compressor.wkv.weight"] = _weight(
        f"{l}.attn.compressor.wkv.weight",
        DType.bfloat16,
        (2 * _HEAD_DIM, _HIDDEN),
    )
    t[f"{l}.attn.compressor.wgate.weight"] = _weight(
        f"{l}.attn.compressor.wgate.weight",
        DType.bfloat16,
        (2 * _HEAD_DIM, _HIDDEN),
    )
    t[f"{l}.ffn.gate.tid2eid"] = _weight(
        f"{l}.ffn.gate.tid2eid", DType.int64, (129280, 6)
    )
    t[f"{l}.ffn.shared_experts.w1.weight"] = _weight(
        f"{l}.ffn.shared_experts.w1.weight",
        DType.float8_e4m3fn,
        (_INTER, _HIDDEN),
    )
    t[f"{l}.ffn.shared_experts.w1.scale"] = _weight(
        f"{l}.ffn.shared_experts.w1.scale",
        DType.float8_e8m0fnu,
        (_INTER // _BLOCK, _HIDDEN // _BLOCK),
    )
    t[f"{l}.ffn.shared_experts.w3.weight"] = _weight(
        f"{l}.ffn.shared_experts.w3.weight",
        DType.float8_e4m3fn,
        (_INTER, _HIDDEN),
    )
    t[f"{l}.ffn.shared_experts.w3.scale"] = _weight(
        f"{l}.ffn.shared_experts.w3.scale",
        DType.float8_e8m0fnu,
        (_INTER // _BLOCK, _HIDDEN // _BLOCK),
    )
    for e in range(_EXPERTS):
        for proj, n, k in (
            ("w1", _INTER, _HIDDEN),
            ("w2", _HIDDEN, _INTER),
            ("w3", _INTER, _HIDDEN),
        ):
            t[f"{l}.ffn.experts.{e}.{proj}.weight"] = _weight(
                f"{l}.ffn.experts.{e}.{proj}.weight",
                DType.int8,
                (n, k // 2),
            )
            t[f"{l}.ffn.experts.{e}.{proj}.scale"] = _weight(
                f"{l}.ffn.experts.{e}.{proj}.scale",
                DType.float8_e8m0fnu,
                (n, k // 32),
            )
    t["mtp.0.attn.wkv.weight"] = _weight(
        "mtp.0.attn.wkv.weight", DType.float8_e4m3fn, (_HEAD_DIM, _HIDDEN)
    )
    return t


def _rules_adapted(
    checkpoint: dict[str, WeightData],
) -> dict[str, WeightData]:
    return WeightTransform(deepseek_v4_weight_rules(object())).apply_data(
        checkpoint
    )


def _converted(checkpoint: dict[str, WeightData]) -> dict[str, WeightData]:
    return weight_adapters.convert_weight_data(checkpoint)


def _bytes(weight: WeightData) -> bytes:
    # fp8, e8m0 and bf16 buffers carry no numpy dtype; compare raw bytes.
    buffer = weight.to_buffer()
    if weight.dtype != DType.float32 and weight.dtype != DType.int64:
        buffer = buffer.view(
            DType.uint16 if weight.dtype.size_in_bytes == 2 else DType.uint8
        )
    return bytes(np.from_dlpack(buffer).tobytes())


def _graph_op(
    adapted: dict[str, WeightData],
    name: str,
    build: Callable[[], tuple[Tensor, ...]],
) -> list[np.ndarray]:
    """Runs weight-only graph ops on CPU and returns their outputs.

    ``build`` maps the op's input tensors to its output tensors, as the
    module's forward does on the rules path. One-byte outputs come back
    as uint8, which numpy cannot spell as fp8.
    """
    session = InferenceSession(devices=[CPU()])
    with Graph(f"rules_op_{name}", input_types=[]) as graph:
        outs = build()
        graph.output(*outs)
    compiled = session.load(graph, weights_registry=adapted)
    arrays = []
    for out, tensor in zip(compiled.execute(), outs, strict=True):
        if tensor.dtype.size_in_bytes == 1:
            out = out.view(DType.uint8)
        arrays.append(np.from_dlpack(out))
    return arrays


_QUANT_CONFIG = QuantConfig.blockscaled_fp8(
    mlp_quantized_layers=range(_LAYERS),
    attn_quantized_layers=range(_LAYERS),
    block_size=_BLOCK,
)


def _rules_config() -> DeepseekV4Config:
    """The L8-shaped config the rules path serves, flag on."""
    return DeepseekV4Config(
        dtype=DType.bfloat16,
        kv_params=NonCallableMock(),
        devices=[DeviceRef.CPU()],
        max_seq_len=128,
        num_hidden_layers=_LAYERS,
        compress_ratios=[0] * _LAYERS,
        quantization_encoding="float8_e4m3fn",
        raw_checkpoint_weights=True,
        quant_config=_QUANT_CONFIG,
        n_routed_experts=_EXPERTS,
    )


def _declared(
    module: _M, adapted: Mapping[str, WeightData], prefix: str
) -> tuple[_M, dict[str, WeightData]]:
    """Declares ``module``'s parameters and rekeys the fixture to them.

    The same declaration ``Module.stage`` makes: every tensor leaf becomes
    a named external weight. The fixture is rekeyed from its checkpoint
    names to the module's parameter paths, which the prefix strips.
    """
    declared = tree.map(_ExternalWeight.like, module, leaf=Tensor, shared=True)
    name_weights(declared)
    registry = {}
    for name, parameter in declared.parameters:
        source = adapted[f"{prefix}{name}"]
        assert source.dtype == parameter.dtype, name
        assert [int(d) for d in source.shape] == [
            int(d) for d in parameter.shape
        ], name
        registry[name] = source
    return declared, registry


def test_the_rules_bind_the_trunk_as_stored() -> None:
    """The rules keep every trunk tensor under the module's stored names.

    Call chain: this test -> deepseek_v4_weight_rules
    (weight_adapters.py) -> WeightTransform.apply_data
    (max/pipelines/lib/weight_transform.py:207) -> the rules' renames.
    The deciding assert is the name-set equality below: the rules keep
    the checkpoint's own unstacked names, which the module tests below
    bind into the converter's stacked tensors.
    """
    checkpoint = _checkpoint()
    adapted = _rules_adapted(checkpoint)

    # Every trunk tensor survives, under its rule-renamed name, with the
    # checkpoint's own dtype, shape and bytes.
    assert sorted(adapted) == sorted(
        _adapted_name(name)
        for name in checkpoint
        if not name.startswith("mtp.")
    )
    for source, data in adapted.items():
        original = (
            checkpoint[source]
            if source in checkpoint
            else checkpoint[_renamed_back(source)]
        )
        # The expert bitcast relabels int8 storage as uint8; the bytes
        # are unchanged and the shape check below still applies.
        assert data.dtype == original.dtype or {
            data.dtype,
            original.dtype,
        } == {DType.int8, DType.uint8}, source
        assert tuple(data.shape) == tuple(original.shape), source
        assert _bytes(data) == _bytes(original), source


def _adapted_name(checkpoint_name: str) -> str:
    """The name the rules produce for ``checkpoint_name``."""
    if checkpoint_name.endswith(".scale"):
        return checkpoint_name.removesuffix(".scale") + ".weight_scale"
    if ".hc_attn_" in checkpoint_name or ".hc_ffn_" in checkpoint_name:
        head, part = checkpoint_name.rsplit("_", 1)
        return f"{head}.hc_{part}"
    return checkpoint_name


def _renamed_back(adapted_name: str) -> str:
    """The checkpoint name a rule-renamed tensor came from."""
    if adapted_name.endswith(".weight_scale"):
        return adapted_name.removesuffix(".weight_scale") + ".scale"
    if ".hc_attn.hc_" in adapted_name or ".hc_ffn.hc_" in adapted_name:
        site = "attn" if ".hc_attn." in adapted_name else "ffn"
        prefix, part = adapted_name.rsplit(f".hc_{site}.hc_", 1)
        return f"{prefix}.hc_{site}_{part}"
    raise ValueError(f"unexpected adapted name {adapted_name}")


def test_the_fp8_module_binds_the_stored_projections() -> None:
    """``ConcatenatedFp8Linear`` declares and binds both stored parts.

    Call chain: this test -> ConcatenatedFp8Linear.__init__ ->
    DeepseekV4Fp8Linear per part -> the e8m0 scale declaration. The
    deciding asserts are the registry binding (each part's declared
    dtype, shape and name match the adapted checkpoint tensor) and the
    part order the container holds.
    """
    checkpoint = _checkpoint()
    adapted = _rules_adapted(checkpoint)
    with F.lazy(), default_device(CPU()):
        module = ConcatenatedFp8Linear(
            _HIDDEN,
            ("wq_a", _Q_LORA),
            ("wkv", _HEAD_DIM),
            _QUANT_CONFIG,
        )
    _declared(module, adapted, "layers.0.attn.")

    # The container's own part order is the checkpoint's projection order.
    assert module._first_name == "wq_a"
    assert module._second_name == "wkv"
    first = getattr(module, module._first_name)
    second = getattr(module, module._second_name)
    assert first.weight.dtype == DType.float8_e4m3fn
    assert second.weight.dtype == DType.float8_e4m3fn
    assert first.weight_scale.dtype == DType.float8_e8m0fnu
    assert second.weight_scale.dtype == DType.float8_e8m0fnu


def test_the_compressor_module_stacks_the_stored_projections() -> None:
    """``ConcatenatedCompressorProjections.weight`` upcasts in the graph.

    Call chain: this test -> ConcatenatedCompressorProjections.weight ->
    F.concat + cast over the declared bf16 leaves. The deciding assert is
    array equality with the converter's f32 stack.
    """
    checkpoint = _checkpoint()
    adapted = _rules_adapted(checkpoint)
    converted = _converted(checkpoint)
    with F.lazy(), default_device(CPU()):
        module = ConcatenatedCompressorProjections(_HIDDEN, 2 * _HEAD_DIM)
    declared, registry = _declared(module, adapted, "layers.0.attn.compressor.")

    def build() -> tuple[Tensor]:
        return (declared.weight,)

    (stacked,) = _graph_op(registry, "compressor_module", build)
    want = np.from_dlpack(
        converted["layers.0.attn.compressor.wkv_wgate.weight"].data
    )
    np.testing.assert_array_equal(stacked, want)


def test_the_routed_experts_module_stacks_the_stored_leaves() -> None:
    """``DeepseekV4RoutedExperts._stacked`` runs the real stacks in the graph.

    Call chain: this test -> DeepseekV4RoutedExperts.__init__ (the
    ``StoredExperts`` leaves) -> _stacked -> F.concat + F.stack over
    the declared leaves, bound to the adapted fixture. The deciding assert
    is byte equality with the converter's two stacked weights. The e8m0
    scale stacks stay in numpy: CPU graphs refuse the e8m0 cast.
    """
    checkpoint = _checkpoint()
    adapted = _rules_adapted(checkpoint)
    converted = _converted(checkpoint)
    with F.lazy(), default_device(CPU()):
        experts = DeepseekV4RoutedExperts(_rules_config())
    declared, registry = _declared(experts, adapted, "layers.0.ffn.experts.")

    def build() -> tuple[Tensor, Tensor]:
        gate_up, _gate_up_scale = declared._stacked(("w1", "w3"))
        down, _down_scale = declared._stacked(("w2",))
        return (gate_up, down)

    gate_up, down = _graph_op(registry, "experts_module", build)
    assert gate_up.tobytes() == _bytes(
        converted["layers.0.ffn.experts.gate_up_proj.weight"]
    )
    assert down.tobytes() == _bytes(
        converted["layers.0.ffn.experts.down_proj.weight"]
    )
    # The graph's f32 cast decodes the e8m0 scale bytes; CPU graphs
    # refuse the dtype, so the decode is mirrored in numpy.
    for parts, stacked in (
        (("w1", "w3"), "gate_up_proj"),
        (("w2",), "down_proj"),
    ):
        want = converted[f"layers.0.ffn.experts.{stacked}.weight_scale"]
        assert want.dtype == DType.float8_e8m0fnu
        stacked_bytes = bytearray()
        for e in range(_EXPERTS):
            for part in parts:
                stacked_bytes += _bytes(
                    adapted[f"layers.0.ffn.experts.{e}.{part}.weight_scale"]
                )
        assert bytes(stacked_bytes) == _bytes(want), stacked

        codes = np.frombuffer(bytes(stacked_bytes), dtype=np.uint8)
        widened = np.exp2(codes.astype(np.float32) - 127.0)
        stacked_scale = np.from_dlpack(want.to_buffer().view(DType.uint8))
        np.testing.assert_array_equal(
            widened,
            np.exp2(stacked_scale.reshape(-1).astype(np.float32) - 127.0),
        )


if __name__ == "__main__":
    raise SystemExit("run via bazel or pytest")
