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
"""The ``quantization_config`` that ``max quantize`` writes, as loaders read it.

The checkpoint here is a small MoE: layer 0 has a dense MLP that the targets
left alone, and layers 1-3 have quantized routed experts beside a bf16 router
and bf16 attention. Nothing is compiled: each test hands the written config
to a loader's parser.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
import pytest
from max._entrypoints.cli.quantize import (
    _ignore_pattern,
    checkpoint_quantization_config,
)
from max.dtype import DType
from max.graph.weights import WeightData
from max.nn.quant_config import QuantConfig, QuantFormat
from max.pipelines.architectures.qwen3_5_modulev3.quantization import (
    parse_quant_scheme,
)
from max.pipelines.weights.quant import (
    parse_quant_config,
    read_modelopt_quantized_layers,
)

NUM_LAYERS = 4
PREFIX = "model.language_model"
_ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
_MLP = ("gate_proj", "up_proj", "down_proj")


def _moe_checkpoint() -> tuple[list[str], list[str]]:
    """Quantized module names and unchanged tensor names, as export sees them."""
    quantized: list[str] = []
    copied = [f"{PREFIX}.embed_tokens.weight", "lm_head.weight"]
    for i in range(NUM_LAYERS):
        layer = f"{PREFIX}.layers.{i}"
        copied += [f"{layer}.self_attn.{p}.weight" for p in _ATTENTION]
        copied.append(f"{layer}.input_layernorm.weight")
        if i == 0:
            copied += [f"{layer}.mlp.{p}.weight" for p in _MLP]
            continue
        copied.append(f"{layer}.mlp.gate.weight")
        quantized += [
            f"{layer}.mlp.experts.{e}.{p}" for e in range(2) for p in _MLP
        ]
    return quantized, copied


def _dense_checkpoint() -> tuple[list[str], list[str]]:
    """A dense decoder with every MLP but layer 0's quantized."""
    quantized: list[str] = []
    copied = [f"{PREFIX}.embed_tokens.weight"]
    for i in range(NUM_LAYERS):
        layer = f"{PREFIX}.layers.{i}"
        copied += [f"{layer}.self_attn.{p}.weight" for p in _ATTENTION]
        mlp = [f"{layer}.mlp.{p}" for p in _MLP]
        if i == 0:
            copied += [f"{name}.weight" for name in mlp]
        else:
            quantized += mlp
    return quantized, copied


def _written(
    fmt: str, checkpoint: tuple[list[str], list[str]]
) -> dict[str, object]:
    """The config export writes, built the way export builds it."""
    quantized, copied = checkpoint
    ignore = {_ignore_pattern(name, quantized) for name in copied}
    return checkpoint_quantization_config(
        fmt, sorted(p for p in ignore if p is not None), quantized
    )


def _hf_config(quantization_config: Mapping[str, object]) -> SimpleNamespace:
    return SimpleNamespace(
        num_hidden_layers=NUM_LAYERS, quantization_config=quantization_config
    )


def _state_dict(scales: Sequence[str] = ()) -> dict[str, WeightData]:
    names = ["embed_tokens.weight", *scales]
    return {
        name: WeightData.from_numpy(np.zeros((2, 2), np.float32), name)
        for name in names
    }


@pytest.mark.parametrize(
    "fmt, algo, group_size",
    [("nvfp4", "NVFP4", 16), ("mxfp8", "MXFP8", 32), ("mxfp4", "MXFP4", 32)],
)
def test_every_format_lists_each_quantized_module(
    fmt: str, algo: str, group_size: int
) -> None:
    quantized, _ = _moe_checkpoint()
    config = _written(fmt, _moe_checkpoint())
    assert config["quantized_layers"] == {
        module: {"quant_algo": algo, "group_size": group_size}
        for module in quantized
    }
    ignore = config["ignore"]
    assert isinstance(ignore, list)
    assert f"{PREFIX}.layers.0.mlp*" in ignore
    assert f"{PREFIX}.layers.1.mlp.gate*" in ignore


@pytest.mark.parametrize("fmt, algo", [("nvfp4", "NVFP4"), ("mxfp8", "MXFP8")])
def test_modelopt_formats_are_flat_with_one_algorithm(
    fmt: str, algo: str
) -> None:
    config = _written(fmt, _moe_checkpoint())
    assert config["quant_method"] == "modelopt"
    assert config["quant_algo"] == algo
    assert "quantization" not in config


def test_mxfp4_keeps_the_method_its_loaders_dispatch_on() -> None:
    assert _written("mxfp4", _moe_checkpoint())["quant_method"] == "mxfp4"


def test_the_generic_nvfp4_parser_skips_the_dense_layer() -> None:
    config = parse_quant_config(
        _hf_config(_written("nvfp4", _moe_checkpoint())),
        _state_dict(),
        DType.uint8,
    )
    assert config is not None
    assert config.format == QuantFormat.NVFP4
    assert config.mlp_quantized_layers == {1, 2, 3}
    assert config.attn_quantized_layers == set()


def test_the_generic_mxfp8_parser_skips_the_dense_layer() -> None:
    config = parse_quant_config(
        _hf_config(_written("mxfp8", _moe_checkpoint())),
        _state_dict(),
        DType.float8_e4m3fn,
    )
    assert config is not None
    assert config.format == QuantFormat.MXFP8
    assert config.mlp_quantized_layers == {1, 2, 3}
    assert config.attn_quantized_layers == set()


def _layer_sets(config: QuantConfig | None) -> tuple[object, ...]:
    assert config is not None
    return (
        config.format,
        set(config.mlp_quantized_layers),
        set(config.attn_quantized_layers),
        config.shared_experts_weight_dtype,
        config.embedding_output_dtype,
    )


def test_the_per_module_map_does_not_change_a_plain_nvfp4_parse() -> None:
    """A published modelopt NVFP4 config with only ``ignore`` parses alike."""
    written = _written("nvfp4", _moe_checkpoint())
    plain = {
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
        "ignore": written["ignore"],
    }
    assert _layer_sets(
        parse_quant_config(_hf_config(plain), _state_dict(), DType.uint8)
    ) == _layer_sets(
        parse_quant_config(_hf_config(written), _state_dict(), DType.uint8)
    )


def test_the_written_mxfp4_config_parses_as_gpt_oss_does() -> None:
    gpt_oss = {
        "quant_method": "mxfp4",
        "modules_to_not_convert": [
            "model.layers.*.self_attn",
            "model.layers.*.mlp.router",
            "model.embed_tokens",
            "lm_head",
        ],
    }
    written = _written("mxfp4", _moe_checkpoint())
    assert _layer_sets(
        parse_quant_config(_hf_config(gpt_oss), _state_dict(), DType.uint8)
    ) == _layer_sets(
        parse_quant_config(_hf_config(written), _state_dict(), DType.uint8)
    )


def test_a_per_module_reader_takes_the_nvfp4_map() -> None:
    quantized, _ = _moe_checkpoint()
    modules = read_modelopt_quantized_layers(
        _written("nvfp4", _moe_checkpoint()),
        allowed={("NVFP4", 16)},
        expected_modules=quantized,
        quant_algos=("NVFP4",),
    )
    assert set(modules) == set(quantized)


def test_qwen3_5_reads_the_written_nvfp4_mlps() -> None:
    scales = [
        f"layers.{i}.mlp.{p}.{s}"
        for i in range(1, NUM_LAYERS)
        for p in ("gate_proj", "up_proj")
        for s in ("weight_scale_2", "input_scale")
    ]
    scheme = parse_quant_scheme(
        _written("nvfp4", _dense_checkpoint()),
        _state_dict(scales),
        NUM_LAYERS,
    )
    assert scheme is not None
    assert scheme.mlp is not None
    assert scheme.mlp.format == QuantFormat.NVFP4
    assert scheme.mlp_layers == frozenset({1, 2, 3})
    assert scheme.attn is None
    assert not scheme.quantize_lm_head
