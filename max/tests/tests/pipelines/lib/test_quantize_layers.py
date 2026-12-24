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
"""Layer substitution, and the format ``--quantization-format`` resolves to."""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from max import functional as F
from max import tree
from max._entrypoints.cli import quantize as quantize_cli
from max._entrypoints.cli.quantize import (
    _ignore_pattern,
    _quantized_leaves,
    _require_whole_blocks,
    _write_checkpoint_metadata,
    check_device_support,
    checkpoint_quantization_config,
    export_quantized_checkpoint,
    warn_if_unservable,
)
from max.driver import Buffer, accelerator_count
from max.dtype import DType
from max.graph.weights import WeightData
from max.nn import Embedding, Linear, Module
from max.nn._weight_utils import (
    _ExternalWeight,
    declaring_parameters,
    name_weights,
)
from max.nn.common_layers.linear import QKVLinear
from max.nn.common_layers.mlp import MLP
from max.nn.common_layers.moe import MoE
from max.nn.common_layers.quant_linear import (
    QuantizedLinear,
    QuantizedMLP,
    QuantizedQKVLinear,
)
from max.nn.common_layers.quant_moe import QuantizedMoE
from max.nn.common_layers.quant_tensor import (
    FP8BlockTensor,
    MXFP4Quantizer,
    MXFP8Quantizer,
    NVFP4Tensor,
    NVFP4TensorQuantizer,
)
from max.nn.ep_config import EPConfig
from max.nn.quant_config import QuantConfig, QuantFormat, WeightSource
from max.nn.sequential import ModuleList
from max.pipelines.lib import HuggingFaceRepo, SupportedEncoding
from max.pipelines.lib.interfaces.pipeline_model import (
    ModuleV3PipelineModelWithKVCache,
)
from max.pipelines.lib.quantization import (
    _check_expert_parallel_target,
    _enable_error_prints,
    _graphs_without_compile,
    _retarget_dispatch,
    fused_quantizer_groups,
    insert_quantized_linears,
    on_the_fly_config,
    quant_formats,
    quantizing_factory,
)
from max.pipelines.weights.checkpoint_files import (
    ShardWriter,
    _host_tensor,
    _read_saved_tensor,
    _write_safetensors,
)
from max.tensor import Tensor, compilation, default_dtype


class _Block(Module[[Tensor], Tensor]):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = Linear(32, 64, bias=True)
        self.k_proj = Linear(32, 64, bias=False)
        self.mlp = Linear(32, 128, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return x


class _OwnLinear(Module[[Tensor], Tensor]):
    """A projection that is not :class:`Linear`."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = Tensor.zeros((64, 32), dtype=DType.bfloat16)

    def forward(self, x: Tensor) -> Tensor:
        return x


def test_insert_replaces_a_models_own_linear(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A plain rank-2 projection becomes a QuantizedLinear, like any other."""

    class Holder(Module[[Tensor], Tensor]):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = _OwnLinear()
            self.down_proj = Linear(32, 64, bias=False)

        def forward(self, x: Tensor) -> Tensor:
            return x

    with F.lazy():
        block = Holder()
        with caplog.at_level(logging.WARNING):
            insert_quantized_linears(
                block,
                [r"gate_proj", r"down_proj"],
                on_the_fly_config("nvfp4"),
            )

        assert type(block.gate_proj) is QuantizedLinear
        assert type(block.down_proj) is QuantizedLinear
        assert isinstance(block.gate_proj.weight, NVFP4TensorQuantizer)
        assert list(block.gate_proj.weight.shape) == [64, 32]
        assert (
            "Replaced a custom _OwnLinear with a common QuantizedLinear. "
            "This should be ok for weights-only export but is likely "
            "to break on-the-fly quantization."
        ) in caplog.text


def test_insert_quantized_linears_wraps_only_matching_layers() -> None:
    """Matching linears become quant containers."""
    with F.lazy():
        block = _Block()
        insert_quantized_linears(
            block, [r"q_proj", r"k_proj"], on_the_fly_config("nvfp4")
        )

        assert type(block.q_proj) is QuantizedLinear
        assert type(block.k_proj) is QuantizedLinear
        assert type(block.mlp) is Linear
        assert isinstance(block.q_proj.weight, NVFP4TensorQuantizer)

        for layer, out_dim, has_bias in (
            (block.q_proj, 64, True),
            (block.k_proj, 64, False),
        ):
            assert layer.in_dim == 32
            assert layer.out_dim == out_dim
            assert isinstance(layer.bias, Tensor) is has_bias
            assert isinstance(layer.weight, NVFP4TensorQuantizer)
            assert layer.weight.block_size == (1, 16)
            assert list(layer.weight.shape) == [out_dim, 32]


@pytest.mark.parametrize("name", quant_formats())
def test_every_offered_format_builds_a_quantize_on_load_config(
    name: str,
) -> None:
    """``--quantization-format`` accepts exactly what it can deliver.

    The source is the point: a config this command hands out must say the
    bytes arrive in native precision, or the weight loader would look for
    packed data that the checkpoint does not hold.
    """
    config = on_the_fly_config(name)
    assert config.source is WeightSource.QUANTIZE
    assert config.quantizes_on_load
    assert config.format.value == name


@pytest.mark.parametrize(
    ("name", "quantizer_cls", "block_k"),
    [
        ("nvfp4", NVFP4TensorQuantizer, 16),
        ("mxfp8", MXFP8Quantizer, 32),
        ("mxfp4", MXFP4Quantizer, 32),
    ],
)
def test_insert_builds_the_formats_quantizer(
    name: str, quantizer_cls: type[object], block_k: int
) -> None:
    """Each offered format wraps the linear in that format's quantizer."""
    with F.lazy():
        block = _Block()
        insert_quantized_linears(block, [r"mlp"], on_the_fly_config(name))

    weight = cast(
        NVFP4TensorQuantizer | MXFP8Quantizer | MXFP4Quantizer, block.mlp.weight
    )
    assert isinstance(weight, quantizer_cls)
    assert weight.block_size == (1, block_k)


def test_export_configs_use_the_keys_the_loaders_read() -> None:
    """Each format records ``ignore`` and the per-module map."""
    ignored = ["model.layers.0.self_attn*"]
    quantized = ["model.layers.0.mlp.down_proj"]
    mxfp8 = checkpoint_quantization_config("mxfp8", ignored, quantized)
    assert mxfp8["quant_method"] == "modelopt"
    assert mxfp8["quant_algo"] == "MXFP8"
    assert mxfp8["ignore"] == ignored

    assert checkpoint_quantization_config("mxfp4", ignored, quantized) == {
        "quant_method": "mxfp4",
        "ignore": ignored,
        "quantized_layers": {
            "model.layers.0.mlp.down_proj": {
                "quant_algo": "MXFP4",
                "group_size": 32,
            }
        },
    }

    nvfp4 = checkpoint_quantization_config("nvfp4", ignored, quantized)
    assert nvfp4["quant_method"] == "modelopt"
    assert nvfp4["quant_algo"] == "NVFP4"
    assert nvfp4["group_size"] == 16
    assert nvfp4["ignore"] == ignored


def test_an_unknown_format_names_the_ones_that_work() -> None:
    """A typo should not surface as a KeyError from a private dict."""
    with pytest.raises(ValueError, match="unknown quantization format") as exc:
        on_the_fly_config("fp4-but-faster")
    for name in quant_formats():
        assert name in str(exc.value)


def test_insert_swaps_fused_mlp_and_qkv() -> None:
    """A full fused group becomes the quant fuser, members and all."""
    with F.lazy():
        config = on_the_fly_config("nvfp4")
        source = MLP(32, 64, activation_function="gelu_tanh")
        activation = source.activation_function
        mlp = insert_quantized_linears(
            source,
            [r"^gate_proj$", r"^up_proj$", r"^down_proj$"],
            config,
        )
        qkv = insert_quantized_linears(
            QKVLinear(32, 32, 32),
            [r"^q_proj$", r"^k_proj$", r"^v_proj$"],
            config,
        )

        assert type(mlp) is QuantizedMLP
        assert mlp.activation_function is activation
        assert type(qkv) is QuantizedQKVLinear
        for layer in (
            mlp.gate_proj,
            mlp.up_proj,
            mlp.down_proj,
            qkv.q_proj,
            qkv.k_proj,
            qkv.v_proj,
        ):
            assert isinstance(layer.weight, NVFP4TensorQuantizer)


def test_insert_leaves_down_proj_on_the_plain_mlp() -> None:
    """``down_proj`` is its own matmul, so the MLP fuser stays put."""
    with F.lazy():
        mlp = MLP(32, 64)
        insert_quantized_linears(
            mlp, [r"^down_proj$"], on_the_fly_config("nvfp4")
        )

        assert type(mlp) is MLP
        assert type(mlp.down_proj) is QuantizedLinear
        assert isinstance(mlp.down_proj.weight, NVFP4TensorQuantizer)
        assert type(mlp.gate_proj.weight) is Tensor
        assert type(mlp.up_proj.weight) is Tensor


def test_insert_verbose_prints_the_patched_module(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--verbose`` prints the module after the swap, before the count log."""
    with F.lazy():
        mlp = MLP(32, 64)
        insert_quantized_linears(
            mlp, [r"^down_proj$"], on_the_fly_config("nvfp4"), verbose=True
        )

    assert "down_proj" in capsys.readouterr().out


def test_quantizer_path_omits_the_weight_segment() -> None:
    """The packed weight is transparent, so the quantizer's path has no ``.weight``."""

    class Holder(Module[[Tensor], Tensor]):
        def __init__(self) -> None:
            super().__init__()
            self.down_proj = QuantizedLinear(
                32, 64, bias=False, quant_config=on_the_fly_config("nvfp4")
            )

        def forward(self, x: Tensor) -> Tensor:
            return x

    with F.lazy():
        module = Holder()
    assert list(tree.nodes(module, NVFP4TensorQuantizer)) == ["down_proj"]


def _moe() -> MoE:
    return MoE(
        hidden_dim=32,
        num_experts=2,
        num_experts_per_token=1,
        moe_dim=64,
        has_shared_experts=True,
        shared_experts_dim=64,
    )


class _MoeBlock(Module[[Tensor], Tensor]):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = _moe()

    def forward(self, x: Tensor) -> Tensor:
        return x


def test_insert_swaps_a_moe_whose_experts_all_match() -> None:
    """Every routed expert weight is wrapped, and the MoE becomes quantized."""
    with F.lazy():
        block = _MoeBlock()
        insert_quantized_linears(
            block,
            [r"^mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$"],
            on_the_fly_config("nvfp4"),
        )

        assert type(block.mlp) is QuantizedMoE
        expert = block.mlp.experts[0]
        assert isinstance(expert.gate_proj.weight, NVFP4TensorQuantizer)
        assert isinstance(expert.down_proj.weight, NVFP4TensorQuantizer)
        # The shared expert was not targeted, so its weight stays plain.
        assert type(block.mlp.shared_experts.gate_proj.weight) is Tensor


def test_insert_quantizes_declared_bf16_weights() -> None:
    """A model built for a checkpoint declares its weights instead of valuing them."""

    class Holder(Module[[Tensor], Tensor]):
        def __init__(self) -> None:
            super().__init__()
            self.moe = QuantizedMoE(
                hidden_dim=32,
                num_experts=2,
                num_experts_per_token=1,
                moe_dim=64,
                has_shared_experts=True,
                shared_experts_dim=64,
            )
            self.mlp = QuantizedMLP(32, 64)

        def forward(self, x: Tensor) -> Tensor:
            return x

    with F.lazy():
        with declaring_parameters():
            block = Holder()
        insert_quantized_linears(
            block,
            [r"^moe\.(experts\.\d+|shared_experts)\.", r"^mlp\."],
            on_the_fly_config("nvfp4"),
            source_format="bf16",
        )

        shared = block.moe.shared_experts
        assert shared is not None
        for mlp in (*block.moe.experts, shared, block.mlp):
            for layer in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
                assert isinstance(layer.weight, NVFP4TensorQuantizer)


def test_insert_leaves_a_moe_when_only_its_name_matches() -> None:
    """``mlp.gate_proj`` is not an expert projection, so the MoE stays put."""
    with F.lazy():
        block = _MoeBlock()
        insert_quantized_linears(
            block,
            [r"^mlp\.(gate_proj|up_proj)$"],
            on_the_fly_config("nvfp4"),
        )

        assert type(block.mlp) is MoE
        assert all(type(expert) is MLP for expert in block.mlp.experts)


def test_insert_rejects_quantizing_some_experts() -> None:
    """A QuantizedMoE stacks every expert, so a subset cannot be swapped."""
    with F.lazy():
        block = _MoeBlock()
        with pytest.raises(ValueError, match="all experts"):
            insert_quantized_linears(
                block,
                [r"^mlp\.experts\.0\.(gate_proj|up_proj)$"],
                on_the_fly_config("nvfp4"),
            )
        assert type(block.mlp) is MoE


def test_insert_rejects_half_of_a_fused_group() -> None:
    """One side of a fused matmul cannot pick a global scale by itself."""
    with F.lazy():
        mlp = MLP(32, 64)
        qkv = QKVLinear(32, 32, 32)
        config = on_the_fly_config("nvfp4")
        with pytest.raises(ValueError, match="one matmul"):
            insert_quantized_linears(mlp, [r"^gate_proj$"], config)
        with pytest.raises(ValueError, match="one matmul"):
            insert_quantized_linears(qkv, [r"^q_proj$", r"^k_proj$"], config)
        assert type(mlp) is MLP
        assert type(qkv) is QKVLinear


def _reports_error(layer: Any) -> bool:
    """Whether ``layer``'s weight is a quantizer that reports its error."""
    assert isinstance(layer.weight, NVFP4TensorQuantizer)
    return layer.weight.reports_error


def _sweeps(layer: Any) -> bool:
    """Whether ``layer``'s weight is an NVFP4 quantizer that sweeps the clip."""
    assert isinstance(layer.weight, NVFP4TensorQuantizer)
    return layer.weight._mse_sweep_scales


def test_report_error_builds_reporting_quantizers() -> None:
    """With ``report_error`` every inserted quantizer reports; others do not."""
    with F.lazy():
        block = _Block()
        insert_quantized_linears(
            block,
            [r"q_proj", r"k_proj"],
            on_the_fly_config("nvfp4", report_error=True),
        )

        assert _reports_error(block.q_proj)
        assert _reports_error(block.k_proj)
        assert isinstance(block.mlp, Linear)


def test_mse_sweep_scales_reaches_the_quantizer() -> None:
    """The CLI flag is the quantizer's sweep, and a rebuild keeps it."""
    with F.lazy():
        default_block = _Block()
        insert_quantized_linears(
            default_block, [r"q_proj"], on_the_fly_config("nvfp4")
        )
        on_block = _Block()
        insert_quantized_linears(
            on_block,
            [r"q_proj"],
            on_the_fly_config("nvfp4", mse_sweep_scales=True),
        )
        rebuilt = tree.map(lambda tensor: tensor, on_block, leaf=Tensor)

        assert not _sweeps(default_block.q_proj)
        assert _sweeps(on_block.q_proj)
        assert _sweeps(rebuilt.q_proj)


def test_error_prints_drop_stale_dumps(tmp_path: Path) -> None:
    """Arming the print directory clears the previous run's dumps."""
    stale = tmp_path / "quant_error.old.weight.max"
    stale.write_bytes(b"stale")
    calls: dict[str, Any] = {}

    class _Session:
        def set_debug_print_options(self, **kwargs: Any) -> None:
            calls.update(kwargs)

    session = cast(Any, _Session())
    _enable_error_prints(session, tmp_path)

    assert not stale.exists()
    assert calls["output_directory"] == tmp_path
    _enable_error_prints(session, None)
    assert calls["output_directory"] == tmp_path


def test_export_arms_error_dumps_before_any_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The export creates the dump directory and arms the shared session."""
    calls: dict[str, Any] = {}

    class _Session:
        def set_debug_print_options(self, **kwargs: Any) -> None:
            calls.update(kwargs)

    monkeypatch.setattr(
        "max._entrypoints.cli.quantize._session", lambda: _Session()
    )

    class _Host:
        nn_module: Module[..., Any] = Module()
        final_state_dict: dict[str, Any] = {}

    errors = tmp_path / "errors"
    export_quantized_checkpoint(
        _Host(), tmp_path / "out", "nvfp4", error_report_dir=errors
    )

    assert errors.is_dir()
    assert calls["output_directory"] == errors


def test_report_error_is_off_by_default() -> None:
    with F.lazy():
        block = _Block()
        insert_quantized_linears(block, [r"q_proj"], on_the_fly_config("nvfp4"))
        assert not _reports_error(block.q_proj)


def test_report_error_covers_the_members_of_fused_groups() -> None:
    """Gate and up are one matmul but each member still reports."""
    with F.lazy():
        mlp = insert_quantized_linears(
            MLP(32, 64),
            [r"^gate_proj$", r"^up_proj$", r"^down_proj$"],
            on_the_fly_config("nvfp4", report_error=True),
        )

        assert type(mlp) is QuantizedMLP
        assert _reports_error(mlp.gate_proj)
        assert _reports_error(mlp.up_proj)
        assert _reports_error(mlp.down_proj)


def test_report_error_survives_the_compile_rebuild() -> None:
    """``compile`` rebuilds the module by tree-mapping it; the flag rides along."""
    with F.lazy():
        block = _Block()
        insert_quantized_linears(
            block, [r"q_proj"], on_the_fly_config("nvfp4", report_error=True)
        )
        rebuilt = tree.map(lambda tensor: tensor, block, leaf=Tensor)

        assert _reports_error(rebuilt.q_proj)


def test_report_error_rejects_a_format_that_cannot_measure() -> None:
    """A format without a measuring hook fails before compile, by name."""
    config = on_the_fly_config("nvfp4", report_error=True)
    config.format = QuantFormat.BLOCKSCALED_FP8
    with F.lazy():
        block = _Block()
        with pytest.raises(ValueError, match="only implemented for"):
            insert_quantized_linears(block, [r"q_proj"], config)


def test_report_error_reaches_layers_built_from_the_config() -> None:
    """A layer built straight from ``quant_config`` reports, with no wiring."""
    config = on_the_fly_config("nvfp4", report_error=True)
    with F.lazy():
        mlp = QuantizedMLP(32, 64, quant_config=config)

        assert _reports_error(mlp.gate_proj)
        assert _reports_error(mlp.up_proj)
        assert _reports_error(mlp.down_proj)


def test_report_error_needs_a_weight_quantized_on_load() -> None:
    config = on_the_fly_config("nvfp4", report_error=True)
    config.source = WeightSource.CHECKPOINT
    with F.lazy(), pytest.raises(ValueError, match="quantized on load"):
        QuantizedLinear(32, 64, quant_config=config)


def test_ignore_pattern_keeps_a_quantized_sibling() -> None:
    """A copied router does not mark the experts beside it unquantized."""
    stems = ("model.layers.3.mlp.experts.0.gate_proj",)
    assert (
        _ignore_pattern("model.layers.3.mlp.gate.weight", stems)
        == "model.layers.3.mlp.gate*"
    )
    assert (
        _ignore_pattern("model.layers.3.self_attn.q_a_proj.weight", stems)
        == "model.layers.3.self_attn*"
    )
    assert _ignore_pattern("model.embed_tokens.weight", stems) is None


def test_shard_writer_flushes_a_full_shard_before_the_next(
    tmp_path: Path,
) -> None:
    """A shard is a real file once it fills, and close adds the of-count."""
    dest = tmp_path / "out"
    writer = ShardWriter(dest, shard_bytes=8)
    blobs = (
        ("a", (DType.uint8, [6], b"aaaaaa")),
        ("b", (DType.uint8, [6], b"bbbbbb")),
        ("c", (DType.uint8, [6], b"cccccc")),
    )
    for index, (name, blob) in enumerate(blobs, start=1):
        writer.add(name, blob)
        assert len(list(dest.glob("model-?????.safetensors"))) == index - 1
    writer.close()
    assert sorted(path.name for path in dest.glob("*.safetensors")) == [
        "model-00001-of-00003.safetensors",
        "model-00002-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
    ]
    assert list(dest.glob("model-?????.safetensors")) == []


def test_export_metadata_comes_from_the_model_repo(tmp_path: Path) -> None:
    """config.json and tokenizer files are read from the model repo.

    The weight shards' directory does not hold them here, as for a Hub cache
    snapshot that holds only the files one process downloaded.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "config.json").write_text(json.dumps({"model_type": "test"}))
    (repo / "tokenizer_config.json").write_text("{}")
    weights = tmp_path / "weights"
    weights.mkdir()

    class _ModelConfig:
        huggingface_model_repo = HuggingFaceRepo(str(repo))

        def resolved_weight_paths(self) -> list[Path]:
            return [weights / "model.safetensors"]

    model = SimpleNamespace(
        pipeline_config=SimpleNamespace(model=_ModelConfig())
    )
    dest = tmp_path / "out"
    dest.mkdir()
    quantization_config = checkpoint_quantization_config("mxfp4", [])
    _write_checkpoint_metadata(model, dest, quantization_config)

    config = json.loads((dest / "config.json").read_text())
    assert config["model_type"] == "test"
    assert config["quantization_config"] == quantization_config
    assert (dest / "tokenizer_config.json").is_file()


def test_export_keeps_weights_from_every_graph() -> None:
    """The export mapping is the decoder. Other graphs are still built."""
    vision = object()
    decoder = object()

    class _Spec:
        def __init__(self, module: object, weights: dict[str, object]) -> None:
            self.module = module
            self.weights = weights

    class _Model:
        def _load_state_dict(self) -> dict[str, Any]:
            return {}

        def _create_model_config(self, state_dict: dict[str, Any]) -> object:
            del state_dict
            return object()

        def graph_specs(self, model_config: object) -> dict[str, _Spec]:
            del model_config
            return {
                "vision": _Spec(
                    "vision-module",
                    {"patch_embedder.input_proj.weight": vision},
                ),
                "decoder": _Spec(
                    "decoder-module",
                    {"language_model.embed_tokens.weight": decoder},
                ),
            }

    model = _Model()
    assert _graphs_without_compile(model, cast(Any, None)) == {}
    assert model._export_state_dict == {  # type: ignore[attr-defined]
        "language_model.embed_tokens.weight": decoder,
    }
    assert model.compiled_modules == {  # type: ignore[attr-defined]
        "vision": "vision-module",
        "decoder": "decoder-module",
    }


@pytest.mark.skipif(accelerator_count() == 0, reason="requires a GPU")
def test_export_quantizes_one_weight_and_copies_the_rest(
    tmp_path: Path,
) -> None:
    """One quantizer is packed. The untouched weights are copied beside it."""

    class Holder(Module[[Tensor], Tensor]):
        def __init__(self) -> None:
            super().__init__()
            self.down_proj = QuantizedLinear(
                32, 64, bias=True, quant_config=on_the_fly_config("nvfp4")
            )
            self.norm = Linear(32, 32, bias=False)

        def forward(self, x: Tensor) -> Tensor:
            return x

    def entry(tensor: Tensor, name: str) -> WeightData:
        return WeightData(
            tensor.driver_tensor, name, tensor.dtype, tensor.shape
        )

    with F.lazy():
        module = Holder()
    weight = Tensor.zeros((64, 32), dtype=DType.bfloat16)
    bias = Tensor.zeros((64,), dtype=DType.bfloat16)
    norm = Tensor.ones((32,), dtype=DType.bfloat16)
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "test"}))
    (src / "tokenizer_config.json").write_text("{}")
    source_raw = b"\x00\x00\x80\x3f"
    source_name = "vision_tower.vision_model.embeddings.patch_embedding.weight"
    source_writer = ShardWriter(src)
    source_writer.add(
        "model.layers.0.mlp.down_proj.weight", _host_tensor(weight)
    )
    source_writer.add("model.layers.0.mlp.down_proj.bias", _host_tensor(bias))
    source_writer.add("model.norm.weight", _host_tensor(norm))
    source_writer.add(source_name, (DType.float32, [1], source_raw))
    source_writer.close()

    class _Paths:
        huggingface_model_repo = HuggingFaceRepo(str(src))

        def resolved_weight_paths(self) -> list[Path]:
            return [src / "model.safetensors"]

    class _Pipeline:
        model = _Paths()

    class _Host:
        nn_module = module
        final_state_dict = {
            "down_proj.weight": entry(
                weight, "model.layers.0.mlp.down_proj.weight"
            ),
            "down_proj.bias": entry(bias, "model.layers.0.mlp.down_proj.bias"),
            "norm.weight": entry(norm, "model.norm.weight"),
        }
        pipeline_config = _Pipeline()
        weights = None

    dest = tmp_path / "out"
    export_quantized_checkpoint(_Host(), dest, "nvfp4")

    index = json.loads((dest / "model.safetensors.index.json").read_text())
    names = set(index["weight_map"])
    assert "model.layers.0.mlp.down_proj.weight" in names
    assert "model.layers.0.mlp.down_proj.weight_scale" in names
    assert "model.layers.0.mlp.down_proj.weight_scale_2" in names
    assert "model.layers.0.mlp.down_proj.input_scale" in names
    assert "model.layers.0.mlp.down_proj.bias" in names
    assert "model.norm.weight" in names
    assert source_name in names
    assert "vision_model.embeddings.patch_embedding.weight" not in names
    restored = _read_saved_tensor(
        dest / index["weight_map"][source_name], source_name
    )
    assert restored[2] == source_raw
    config = json.loads((dest / "config.json").read_text())
    assert config["quantization_config"]["quant_algo"] == "NVFP4"
    assert "model.layers.0.mlp*" not in config["quantization_config"]["ignore"]
    assert (dest / "tokenizer_config.json").is_file()
    with F.lazy(), pytest.raises(ValueError, match="quantized on load"):
        QuantizedLinear(32, 64, quant_config=config)


# --------------------------------------------------------------------------- #
# Fused NVFP4 groups share one global scale in checkpoint export
# --------------------------------------------------------------------------- #


def test_fused_groups_are_full_sibling_sets() -> None:
    """Gate/up and q/k/v pair up under one parent; a lone member does not."""
    paths = [
        "layers.0.mlp.gate_proj",
        "layers.0.mlp.up_proj",
        "layers.0.mlp.down_proj",
        "layers.0.self_attn.q_proj",
        "layers.0.self_attn.k_proj",
        "layers.0.self_attn.v_proj",
        "layers.0.self_attn.o_proj",
        "layers.1.mlp.gate_proj",
        "layers.1.mlp.experts.0.gate_proj.weight",
        "layers.1.mlp.experts.0.up_proj.weight",
        "layers.1.mlp.experts.1.up_proj.weight",
        "layers.1.mlp.experts.1.gate_proj.weight",
    ]
    assert fused_quantizer_groups(paths) == [
        ["layers.0.mlp.gate_proj", "layers.0.mlp.up_proj"],
        [
            "layers.0.self_attn.q_proj",
            "layers.0.self_attn.k_proj",
            "layers.0.self_attn.v_proj",
        ],
        [
            "layers.1.mlp.experts.0.gate_proj.weight",
            "layers.1.mlp.experts.0.up_proj.weight",
        ],
        [
            "layers.1.mlp.experts.1.gate_proj.weight",
            "layers.1.mlp.experts.1.up_proj.weight",
        ],
    ]


class _Attention(Module[[Tensor], Tensor]):
    def __init__(self) -> None:
        super().__init__()
        # Name-transparent: its q/k/v sit at ``self_attn.q_proj`` and so on.
        self.qkv_proj = QKVLinear(32, 32, 32)

    def forward(self, x: Tensor) -> Tensor:
        return x


class _FusedBlock(Module[[Tensor], Tensor]):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = MLP(32, 64)
        self.self_attn = _Attention()

    def forward(self, x: Tensor) -> Tensor:
        return x


def _fused_nvfp4_block() -> Module[Any, Any]:
    """A bf16 block with NVFP4 quantizers on its gate/up and q/k/v."""
    with F.lazy(), default_dtype(DType.bfloat16):
        return insert_quantized_linears(
            _FusedBlock(),
            [r"mlp\.", r"self_attn\."],
            on_the_fly_config("nvfp4"),
        )


def test_export_pins_one_amax_per_fused_group() -> None:
    """The export trace pins each group's amax on the declared copies.

    The checkpoint path never runs the forward, where ``concat_nvfp4`` would
    pin it, so gate/up and q/k/v would each get their own global scale.
    """
    block = _fused_nvfp4_block()
    declared = tree.map(_ExternalWeight.like, block, leaf=Tensor, shared=True)
    name_weights(declared)
    leaves: dict[str, dict[str, Tensor]] = {}

    def export_quants() -> None:
        leaves.update(_quantized_leaves(declared))

    compilation.stage(export_quants)()

    quantizers = tree.nodes(declared, NVFP4TensorQuantizer)
    assert sorted(leaves) == sorted(quantizers)
    gate = quantizers["mlp.gate_proj"]._pinned_amax
    assert gate is not None
    assert gate is quantizers["mlp.up_proj"]._pinned_amax
    qkv = {
        id(quantizers[f"self_attn.{name}"]._pinned_amax)
        for name in ("q_proj", "k_proj", "v_proj")
    }
    assert len(qkv) == 1
    assert id(gate) not in qkv
    assert quantizers["mlp.down_proj"]._pinned_amax is None
    # The model's own quantizers stay unpinned for a later trace.
    for quantizer in tree.nodes(block, NVFP4TensorQuantizer).values():
        assert quantizer._pinned_amax is None


def test_export_quantizes_a_fused_group_split_across_files_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate and up in different source files share one batch.

    The group's amax is taken in a single trace, in the first file's batch.
    The up leaves wait for their own file and replace its bf16 weight there.
    """
    block = _fused_nvfp4_block()
    prefix = "model.layers.0."
    names = {
        "a.safetensors": ["mlp.gate_proj"],
        "b.safetensors": [
            "mlp.up_proj",
            "mlp.down_proj",
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
        ],
    }
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "test"}))
    weight_map: dict[str, str] = {}
    for filename, paths in names.items():
        tensors = []
        for path in paths:
            # Export reads only names here; the shapes are not checked.
            name = f"{prefix}{path}.weight"
            tensors.append((name, (DType.bfloat16, [2], bytes(4))))
            weight_map[name] = filename
        _write_safetensors(src / filename, tensors)
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )

    batches: list[list[str]] = []
    packed = np.full([4], 7, np.uint8)

    def fake_materialize(
        module: Module[..., Any], state_dict: Any
    ) -> dict[str, dict[str, Buffer]]:
        del state_dict
        paths = sorted(tree.nodes(module, NVFP4TensorQuantizer))
        batches.append(paths)
        leaves = ("weight", "weight_scale", "weight_scale_2", "input_scale")
        return {
            path: {leaf: Buffer.from_numpy(packed) for leaf in leaves}
            for path in paths
        }

    monkeypatch.setattr(
        quantize_cli, "_materialize_quantizers", fake_materialize
    )
    monkeypatch.setattr(quantize_cli, "_session", lambda: None)

    class _Paths:
        huggingface_model_repo = HuggingFaceRepo(str(src))

        def resolved_weight_paths(self) -> list[Path]:
            return [src / "a.safetensors"]

    class _Pipeline:
        model = _Paths()

    class _Host:
        nn_module = block
        final_state_dict = {
            f"{path}.weight": SimpleNamespace(name=f"{prefix}{path}.weight")
            for paths in names.values()
            for path in paths
        }
        pipeline_config = _Pipeline()
        weights = None

    dest = tmp_path / "out"
    export_quantized_checkpoint(_Host(), dest, "nvfp4")

    assert batches == [
        ["mlp.gate_proj", "mlp.up_proj"],
        [
            "mlp.down_proj",
            "self_attn.k_proj",
            "self_attn.q_proj",
            "self_attn.v_proj",
        ],
    ]
    index = json.loads((dest / "model.safetensors.index.json").read_text())
    up = f"{prefix}mlp.up_proj.weight"
    for leaf in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
        assert f"{prefix}mlp.up_proj.{leaf}" in index["weight_map"]
    restored = _read_saved_tensor(dest / index["weight_map"][up], up)
    assert restored[0] == DType.uint8
    assert restored[2] == packed.tobytes()


# --------------------------------------------------------------------------- #
# A model built from a block-scaled FP8 checkpoint
# --------------------------------------------------------------------------- #

_ANY_QUANTIZER = (NVFP4TensorQuantizer, MXFP8Quantizer, MXFP4Quantizer)


def _is_fp8_source(weight: Any) -> bool:
    """Whether a quantizer wraps a block-scaled FP8 container."""
    return isinstance(weight._tensor, FP8BlockTensor)


def _source_block(weight: Any) -> tuple[int, int]:
    """The block of the FP8 container a quantizer wraps."""
    container = weight._tensor
    assert isinstance(container, FP8BlockTensor)
    return container.block_size


def _fp8_config() -> QuantConfig:
    """What a block-scaled FP8 checkpoint's config builds its layers from."""
    return QuantConfig.blockscaled_fp8(
        mlp_quantized_layers=(), attn_quantized_layers=()
    )


class _Fp8Block(Module[[Tensor], Tensor]):
    """FP8 projections, as GLM's checkpoint builds them, and one bf16 one."""

    def __init__(self) -> None:
        super().__init__()
        self.q_proj = QuantizedLinear(
            128, 256, bias=False, quant_config=_fp8_config()
        )
        self.k_proj = QuantizedLinear(
            128, 256, bias=False, quant_config=_fp8_config()
        )
        self.o_proj = QuantizedLinear(256, 128, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return x


def test_an_fp8_layer_is_quantized_from_its_decoded_weight() -> None:
    """The quantizer holds the FP8 weight and scales; ``k_proj`` stays FP8."""
    with F.lazy():
        block = _Fp8Block()
        insert_quantized_linears(block, [r"q_proj"], on_the_fly_config("nvfp4"))

        weight = block.q_proj.weight
        assert isinstance(weight, NVFP4TensorQuantizer)
        assert _is_fp8_source(weight)
        assert _source_block(weight) == (128, 128)
        assert list(weight.shape) == [256, 128]
        assert {name for name, _ in block.q_proj.parameters} == {
            "weight",
            "weight_scale_inv",
        }
        assert isinstance(block.k_proj.weight, FP8BlockTensor)


@pytest.mark.parametrize("name", quant_formats())
def test_an_fp8_source_quantizes_to_every_offered_format(name: str) -> None:
    with F.lazy():
        block = _Fp8Block()
        insert_quantized_linears(block, [r"q_proj"], on_the_fly_config(name))

        weight = block.q_proj.weight
        assert isinstance(weight, _ANY_QUANTIZER)
        assert _is_fp8_source(weight)


def test_a_bf16_quantized_linear_gets_a_plain_quantizer() -> None:
    """A layer without a checkpoint config holds a bf16 weight to quantize."""
    with F.lazy():
        block = _Fp8Block()
        insert_quantized_linears(block, [r"o_proj"], on_the_fly_config("nvfp4"))

        weight = block.o_proj.weight
        assert isinstance(weight, NVFP4TensorQuantizer)
        assert not _is_fp8_source(weight)
        assert {name for name, _ in block.o_proj.parameters} == {"weight"}


def test_plain_linears_and_fp8_layers_are_quantized_together() -> None:
    class _Mixed(_Fp8Block):
        def __init__(self) -> None:
            super().__init__()
            self.v_proj = Linear(128, 256, bias=False)

    with F.lazy():
        block = _Mixed()
        insert_quantized_linears(block, [r"_proj$"], on_the_fly_config("nvfp4"))

        for layer in (block.q_proj, block.k_proj, block.o_proj, block.v_proj):
            assert isinstance(layer, QuantizedLinear)
            assert isinstance(layer.weight, NVFP4TensorQuantizer)
        fp8_weight = block.q_proj.weight
        plain_weight = block.v_proj.weight
        assert isinstance(fp8_weight, NVFP4TensorQuantizer)
        assert isinstance(plain_weight, NVFP4TensorQuantizer)
        assert _is_fp8_source(fp8_weight)
        assert not _is_fp8_source(plain_weight)


def test_a_gate_up_group_of_fp8_layers_is_quantized_whole() -> None:
    with F.lazy():
        mlp = QuantizedMLP(128, 256, quant_config=_fp8_config())
        insert_quantized_linears(
            mlp,
            [r"^gate_proj$", r"^up_proj$", r"^down_proj$"],
            on_the_fly_config("nvfp4"),
        )

        for layer in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
            assert isinstance(layer.weight, NVFP4TensorQuantizer)
            assert _is_fp8_source(layer.weight)


def test_half_a_group_of_fp8_layers_is_rejected() -> None:
    with F.lazy():
        mlp = QuantizedMLP(128, 256, quant_config=_fp8_config())
        with pytest.raises(ValueError, match="quantize all of them"):
            insert_quantized_linears(
                mlp, [r"^gate_proj$"], on_the_fly_config("nvfp4")
            )


def test_a_weight_that_is_already_packed_cannot_be_quantized_again() -> None:
    nvfp4 = QuantConfig.nvfp4(mlp_quantized_layers=(), attn_quantized_layers=())
    with F.lazy():
        block = _Fp8Block()
        block.q_proj = QuantizedLinear(128, 256, bias=False, quant_config=nvfp4)
        assert isinstance(block.q_proj.weight, NVFP4Tensor)
        with pytest.raises(ValueError, match="cannot be quantized again"):
            insert_quantized_linears(
                block, [r"q_proj"], on_the_fly_config("nvfp4")
            )


def test_a_layer_that_already_quantizes_is_left_alone() -> None:
    """Inserting twice does not wrap a quantizer in another quantizer."""
    with F.lazy():
        block = _Fp8Block()
        config = on_the_fly_config("nvfp4")
        insert_quantized_linears(block, [r"q_proj"], config)
        first = block.q_proj.weight

        insert_quantized_linears(block, [r"q_proj"], config)

        assert block.q_proj.weight is first


def test_an_fp8_source_reports_its_error_when_asked() -> None:
    with F.lazy():
        block = _Fp8Block()
        insert_quantized_linears(
            block, [r"q_proj"], on_the_fly_config("nvfp4", report_error=True)
        )

        assert _reports_error(block.q_proj)


def test_an_fp8_source_survives_the_compile_rebuild_through_the_swap() -> None:
    with F.lazy():
        block = _Fp8Block()
        insert_quantized_linears(block, [r"q_proj"], on_the_fly_config("nvfp4"))

        rebuilt = tree.map(lambda tensor: tensor, block, leaf=Tensor)

        weight = rebuilt.q_proj.weight
        assert isinstance(weight, NVFP4TensorQuantizer)
        assert _is_fp8_source(weight)
        assert _source_block(weight) == (128, 128)


def _fp8_moe() -> QuantizedMoE:
    return QuantizedMoE(
        hidden_dim=128,
        num_experts=2,
        num_experts_per_token=1,
        moe_dim=128,
        has_shared_experts=True,
        shared_experts_dim=128,
        quant_config=_fp8_config(),
    )


def test_a_shared_expert_of_an_fp8_moe_is_quantized() -> None:
    with F.lazy():
        moe = _fp8_moe()
        insert_quantized_linears(
            moe, [r"^shared_experts\."], on_the_fly_config("nvfp4")
        )

        shared = moe.shared_experts
        assert shared is not None
        for layer in (shared.gate_proj, shared.up_proj, shared.down_proj):
            assert isinstance(layer.weight, NVFP4TensorQuantizer)
            assert _is_fp8_source(layer.weight)
        assert isinstance(moe.experts[0].gate_proj.weight, FP8BlockTensor)


_ALL_EXPERT_PROJECTIONS = r"^experts\.\d+\.(gate_proj|up_proj|down_proj)$"


def test_the_routed_experts_of_an_fp8_moe_are_quantized_together() -> None:
    with F.lazy():
        moe = _fp8_moe()
        config = on_the_fly_config("nvfp4")
        insert_quantized_linears(moe, [_ALL_EXPERT_PROJECTIONS], config)

        for expert in moe.experts:
            for layer in (expert.gate_proj, expert.up_proj, expert.down_proj):
                weight = layer.weight
                assert isinstance(weight, NVFP4TensorQuantizer)
                assert _is_fp8_source(weight)
                assert _source_block(weight) == (128, 128)
        # The grouped matmuls dispatch on the MoE's config.
        assert moe.quant_config is config
        # The shared expert was not targeted, so it stays FP8.
        shared = moe.shared_experts
        assert shared is not None
        assert isinstance(shared.gate_proj.weight, FP8BlockTensor)


def test_fp8_routed_experts_quantize_to_every_offered_format() -> None:
    expected = {
        "nvfp4": NVFP4TensorQuantizer,
        "mxfp8": MXFP8Quantizer,
        "mxfp4": MXFP4Quantizer,
    }
    for name, quantizer in expected.items():
        with F.lazy():
            moe = _fp8_moe()
            insert_quantized_linears(
                moe, [_ALL_EXPERT_PROJECTIONS], on_the_fly_config(name)
            )
            assert isinstance(moe.experts[1].down_proj.weight, quantizer)


def test_fp8_routed_experts_and_the_shared_expert_are_quantized_together() -> (
    None
):
    with F.lazy():
        moe = _fp8_moe()
        insert_quantized_linears(
            moe,
            [_ALL_EXPERT_PROJECTIONS, r"^shared_experts\."],
            on_the_fly_config("nvfp4"),
        )

        shared = moe.shared_experts
        assert shared is not None
        assert isinstance(shared.down_proj.weight, NVFP4TensorQuantizer)
        assert isinstance(moe.experts[0].up_proj.weight, NVFP4TensorQuantizer)


def test_fp8_routed_experts_survive_the_compile_rebuild() -> None:
    with F.lazy():
        moe = _fp8_moe()
        insert_quantized_linears(
            moe, [_ALL_EXPERT_PROJECTIONS], on_the_fly_config("nvfp4")
        )

        rebuilt = tree.map(lambda tensor: tensor, moe, leaf=Tensor)

        weight = rebuilt.experts[1].gate_proj.weight
        assert isinstance(weight, NVFP4TensorQuantizer)
        assert _source_block(weight) == (128, 128)
        assert rebuilt.quant_config.format is QuantFormat.NVFP4


def test_an_fp8_moe_with_no_expert_match_is_left_alone() -> None:
    with F.lazy():
        moe = _fp8_moe()
        before = moe.quant_config
        insert_quantized_linears(
            moe, [r"^shared_experts\.down_proj$"], on_the_fly_config("nvfp4")
        )

        assert moe.quant_config is before
        assert isinstance(moe.experts[0].gate_proj.weight, FP8BlockTensor)


def test_some_experts_of_an_fp8_moe_are_rejected() -> None:
    with F.lazy():
        moe = _fp8_moe()
        with pytest.raises(ValueError, match="all experts"):
            insert_quantized_linears(
                moe,
                [r"^experts\.0\.(gate_proj|up_proj|down_proj)$"],
                on_the_fly_config("nvfp4"),
            )
        assert isinstance(moe.experts[0].gate_proj.weight, FP8BlockTensor)


def test_some_projections_of_an_fp8_expert_are_rejected() -> None:
    with F.lazy():
        moe = _fp8_moe()
        with pytest.raises(ValueError, match="all three"):
            insert_quantized_linears(
                moe,
                [r"^experts\.\d+\.(gate_proj|up_proj)$"],
                on_the_fly_config("nvfp4"),
            )
        assert isinstance(moe.experts[0].down_proj.weight, FP8BlockTensor)


def test_a_stated_fp8_source_quantizes_fp8_layers() -> None:
    with F.lazy():
        block = _Fp8Block()
        insert_quantized_linears(
            block,
            [r"q_proj"],
            on_the_fly_config("nvfp4"),
            source_format="fp8",
        )

        assert isinstance(block.q_proj.weight, NVFP4TensorQuantizer)


def test_a_stated_fp8_source_rejects_a_targeted_bf16_layer() -> None:
    with F.lazy():
        block = _Fp8Block()
        with pytest.raises(ValueError, match="o_proj is stored as bf16"):
            insert_quantized_linears(
                block,
                [r"o_proj"],
                on_the_fly_config("nvfp4"),
                source_format="fp8",
            )


def test_a_stated_bf16_source_rejects_a_targeted_fp8_layer() -> None:
    with F.lazy():
        block = _Fp8Block()
        with pytest.raises(ValueError, match="q_proj is stored as fp8"):
            insert_quantized_linears(
                block,
                [r"q_proj"],
                on_the_fly_config("nvfp4"),
                source_format="bf16",
            )
        assert isinstance(block.q_proj.weight, FP8BlockTensor)


def test_mixed_bf16_and_fp8_targets_need_no_stated_source() -> None:
    """Targets may mix FP8 and bf16 layers; a stated source may not."""
    config = on_the_fly_config("nvfp4")
    with F.lazy():
        block = _Fp8Block()
        insert_quantized_linears(block, [r"q_proj", r"o_proj"], config)

        q, o = block.q_proj.weight, block.o_proj.weight
        assert isinstance(q, NVFP4TensorQuantizer)
        assert isinstance(o, NVFP4TensorQuantizer)
        assert _is_fp8_source(q)
        assert not _is_fp8_source(o)
        assert isinstance(block.k_proj.weight, FP8BlockTensor)

        mixed = _Fp8Block()
        with pytest.raises(ValueError, match="is stored as"):
            insert_quantized_linears(
                mixed, [r"q_proj", r"o_proj"], config, source_format="fp8"
            )


def test_a_stated_bf16_source_quantizes_bf16_layers() -> None:
    with F.lazy():
        block = _Fp8Block()
        insert_quantized_linears(
            block,
            [r"o_proj"],
            on_the_fly_config("nvfp4"),
            source_format="bf16",
        )

        assert isinstance(block.o_proj.weight, NVFP4TensorQuantizer)


def test_a_stated_fp8_source_rejects_plain_linears_and_fused_members() -> None:
    config = on_the_fly_config("nvfp4")
    with F.lazy():
        linear = _Block()
        with pytest.raises(ValueError, match="stored as bf16"):
            insert_quantized_linears(
                linear, [r"mlp"], config, source_format="fp8"
            )
        mlp = MLP(32, 64)
        with pytest.raises(ValueError, match="gate_proj is stored as bf16"):
            insert_quantized_linears(
                mlp,
                [r"^(gate_proj|up_proj)$"],
                config,
                source_format="fp8",
            )
        assert type(mlp) is MLP


def test_an_unknown_source_format_is_rejected() -> None:
    with F.lazy():
        with pytest.raises(ValueError, match="unknown source format"):
            insert_quantized_linears(
                _Fp8Block(),
                [r"q_proj"],
                on_the_fly_config("nvfp4"),
                source_format="fp16",
            )


def test_a_stated_source_is_checked_against_fp8_routed_experts() -> None:
    with F.lazy():
        moe = _fp8_moe()
        with pytest.raises(ValueError, match="stored as fp8"):
            insert_quantized_linears(
                moe,
                [_ALL_EXPERT_PROJECTIONS],
                on_the_fly_config("nvfp4"),
                source_format="bf16",
            )
        assert isinstance(moe.experts[0].gate_proj.weight, FP8BlockTensor)

        insert_quantized_linears(
            moe,
            [_ALL_EXPERT_PROJECTIONS],
            on_the_fly_config("nvfp4"),
            source_format="fp8",
        )
        weight = moe.experts[0].gate_proj.weight
        assert isinstance(weight, NVFP4TensorQuantizer)


def _stub_ep_moe() -> Any:
    """What the expert-parallel checks read: no shared expert, bf16 dispatch."""
    config = EPConfig(
        dispatch_dtype=DType.bfloat16,
        combine_dtype=DType.bfloat16,
        hidden_size=128,
        top_k=2,
        n_experts=8,
        max_tokens_per_rank=16,
        n_gpus_per_node=4,
        n_nodes=1,
    )
    return SimpleNamespace(
        shared_experts=None,
        ep_config=config,
    )


@pytest.mark.parametrize("name", ["nvfp4", "mxfp4"])
def test_expert_parallel_accepts_the_fp4_targets(name: str) -> None:
    _check_expert_parallel_target(
        "moe", _stub_ep_moe(), on_the_fly_config(name), []
    )


def test_expert_parallel_rejects_mxfp8() -> None:
    with pytest.raises(ValueError, match="nvfp4 or mxfp4"):
        _check_expert_parallel_target(
            "moe", _stub_ep_moe(), on_the_fly_config("mxfp8"), []
        )


@pytest.mark.parametrize(
    ("name", "is_nvfp4"), [("nvfp4", True), ("mxfp4", False)]
)
def test_the_dispatch_follows_the_experts_to_an_fp4_format(
    name: str, is_nvfp4: bool
) -> None:
    moe = _stub_ep_moe()
    config = dataclasses.replace(
        on_the_fly_config(name), source=WeightSource.CHECKPOINT
    )

    _retarget_dispatch(moe, config)

    dispatch = moe.ep_config
    assert dispatch.dispatch_dtype == DType.uint8
    assert dispatch.dispatch_quant_config is config
    assert dispatch.dispatch_quant_config.is_nvfp4 is is_nvfp4
    assert dispatch.dispatch_quant_config.is_mxfp4 is not is_nvfp4


#: The defaults ``max export --quantization-format`` uses. They name Gemma 4
#: ModuleV3's down and output projections.
_GEMMA4_EXPORT_TARGETS = (
    r"^language_model\.layers\.\d+\.mlp\.down_proj$",
    r"^language_model\.layers\.\d+\.self_attn\.o_proj$",
)


class _OutputProj(Module[[Tensor], Tensor]):
    def __init__(self) -> None:
        super().__init__()
        self.o_proj = Linear(32, 32, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.o_proj(x)


class _GemmaLayer(Module[[Tensor], Tensor]):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _OutputProj()
        self.mlp = MLP(32, 64, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return x


class _GemmaText(Module[[Tensor], Tensor]):
    def __init__(self) -> None:
        super().__init__()
        self.layers = ModuleList([_GemmaLayer()])

    def forward(self, x: Tensor) -> Tensor:
        return x


class _GemmaShape(Module[[Tensor], Tensor]):
    """The slice of Gemma 4 the export targets name."""

    def __init__(self) -> None:
        super().__init__()
        self.language_model = _GemmaText()

    def forward(self, x: Tensor) -> Tensor:
        return x


def test_gemma4_export_targets_quantize_bf16_weights() -> None:
    """Export targets wrap Gemma 4's down and o projections.

    The wrapped parameter stays bfloat16, which is the dtype the MEF binds
    from the unquantized checkpoint.
    """
    with F.lazy():
        model = _GemmaShape()
        insert_quantized_linears(
            model, _GEMMA4_EXPORT_TARGETS, on_the_fly_config("nvfp4")
        )

    layer = model.language_model.layers[0]
    assert isinstance(layer.mlp.down_proj, QuantizedLinear)
    assert isinstance(layer.self_attn.o_proj, QuantizedLinear)
    assert isinstance(layer.mlp.gate_proj, Linear)
    assert not isinstance(layer.mlp.gate_proj, QuantizedLinear)
    for proj in (layer.mlp.down_proj, layer.self_attn.o_proj):
        assert isinstance(proj.weight, NVFP4TensorQuantizer)
        leaves, _ = proj.weight.__tree_flatten__()
        assert leaves["weight"].dtype == DType.bfloat16


def test_quantizing_factory_compiles_modulev3_graphs() -> None:
    """The MEF factory inserts quantizers and leaves compilation on."""

    class _Model(ModuleV3PipelineModelWithKVCache[Any, Any]):
        pass

    factory = functools.partial(lambda **_kwargs: None, pipeline_model=_Model)
    wrapped = quantizing_factory(
        factory,
        on_the_fly_config("nvfp4", targets=_GEMMA4_EXPORT_TARGETS),
    )
    assert isinstance(wrapped, functools.partial)
    model_cls = wrapped.keywords["pipeline_model"]
    assert model_cls.__name__ == "Quantizing_Model"
    assert getattr(model_cls, "_export_only", False) is False


def _closed_over(fn: Any) -> list[Any]:
    return [cell.cell_contents for cell in (fn.__closure__ or ())]


def test_quantizing_factory_puts_error_reporting_in_the_graph(
    tmp_path: Path,
) -> None:
    """An error-report directory builds quantizers that print from the graph."""

    class _Model(ModuleV3PipelineModelWithKVCache[Any, Any]):
        pass

    factory = functools.partial(lambda **_kwargs: None, pipeline_model=_Model)
    wrapped = quantizing_factory(
        factory,
        on_the_fly_config(
            "nvfp4",
            targets=_GEMMA4_EXPORT_TARGETS,
            error_report_dir=tmp_path,
        ),
    )
    assert isinstance(wrapped, functools.partial)
    model_cls = wrapped.keywords["pipeline_model"]
    configs = [
        value
        for value in _closed_over(model_cls._instantiate_module)
        if isinstance(value, QuantConfig)
    ]
    assert len(configs) == 1
    assert configs[0].report_error
    assert tmp_path in _closed_over(model_cls.load_graphs)


def test_quantizing_factory_leaves_error_reporting_out_by_default() -> None:
    class _Model(ModuleV3PipelineModelWithKVCache[Any, Any]):
        pass

    factory = functools.partial(lambda **_kwargs: None, pipeline_model=_Model)
    wrapped = quantizing_factory(
        factory,
        on_the_fly_config("nvfp4", targets=_GEMMA4_EXPORT_TARGETS),
    )
    assert isinstance(wrapped, functools.partial)
    model_cls = wrapped.keywords["pipeline_model"]
    configs = [
        value
        for value in _closed_over(model_cls._instantiate_module)
        if isinstance(value, QuantConfig)
    ]
    assert len(configs) == 1
    assert not configs[0].report_error


def test_quantizing_factory_refuses_a_graph_api_model() -> None:
    class _GraphModel:
        pass

    factory = functools.partial(
        lambda **_kwargs: None, pipeline_model=_GraphModel
    )
    with pytest.raises(TypeError, match="ModuleV3"):
        quantizing_factory(
            factory,
            on_the_fly_config("nvfp4", targets=_GEMMA4_EXPORT_TARGETS),
        )


def test_warns_when_architecture_cannot_serve_the_format(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An architecture serving only bf16 cannot load any exported format."""
    for fmt in quant_formats():
        caplog.clear()
        assert warn_if_unservable("Lfm3ForCausalLM", {"bfloat16"}, fmt)
        assert "Lfm3ForCausalLM" in caplog.text
        assert fmt in caplog.text


@pytest.mark.parametrize(
    ("fmt", "encoding"),
    [
        ("nvfp4", "float4_e2m1fnx2"),
        ("mxfp4", "float4_e2m1fnx2"),
        ("mxfp8", "float8_e4m3fn"),
    ],
)
def test_no_warning_when_architecture_serves_the_format(
    fmt: str,
    encoding: SupportedEncoding,
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert not warn_if_unservable("Arch", {"bfloat16", encoding}, fmt)
    assert not caplog.text


def test_every_offered_format_has_a_serving_encoding() -> None:
    """A format added to the command needs a row in the serving table."""
    for fmt in quant_formats():
        assert warn_if_unservable("Arch", set(), fmt)


@pytest.mark.parametrize(
    ("fmt", "arch"),
    [
        ("nvfp4", "sm_100a"),
        ("nvfp4", "sm_120a"),
        ("mxfp8", "sm_100a"),
        ("mxfp8", "sm_120a"),
        ("mxfp8", "gfx950"),
        ("mxfp4", "gfx950"),
    ],
)
def test_check_device_support_allows_supported_device(
    fmt: str, arch: str
) -> None:
    check_device_support(fmt, device_arch=arch)


@pytest.mark.parametrize(
    ("fmt", "arch"),
    [
        ("mxfp4", "sm_100a"),
        ("mxfp4", "sm_90a"),
        ("nvfp4", "gfx950"),
        ("nvfp4", "sm_90a"),
        ("mxfp8", "sm_90a"),
        ("mxfp8", "gfx942"),
    ],
)
def test_check_device_support_rejects_unsupported_device(
    fmt: str, arch: str
) -> None:
    with pytest.raises(ValueError, match=arch) as exc_info:
        check_device_support(fmt, device_arch=arch)
    assert fmt in str(exc_info.value)


def test_every_offered_format_has_device_support_entry() -> None:
    """A format added to the command needs a row in the device table."""
    for fmt in quant_formats():
        with pytest.raises(ValueError, match="not supported on this device"):
            check_device_support(fmt, device_arch="unknown_arch")


class _MlpBlock(Module[[Tensor], Tensor]):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = MLP(32, 64)

    def forward(self, x: Tensor) -> Tensor:
        return x


def test_part_of_a_block_is_rejected_with_a_whole_block_target() -> None:
    with F.lazy():
        layers = ModuleList([_MlpBlock(), _MlpBlock()])
    with pytest.raises(
        ValueError, match=r"0\.mlp is built with one dtype"
    ) as e:
        _require_whole_blocks(layers, [r"mlp\.down_proj$"])
    assert r"'mlp\.(down_proj|gate_proj|up_proj)$'" in str(e.value)
    _require_whole_blocks(layers, [r"mlp\.(down_proj|gate_proj|up_proj)$"])


def test_part_of_the_experts_is_rejected() -> None:
    with F.lazy():
        layers = ModuleList([_MoeBlock()])
    with pytest.raises(ValueError, match=r"0\.mlp\.experts is built"):
        _require_whole_blocks(layers, [r"experts\.0\.\w+_proj$"])
    _require_whole_blocks(layers, [r"experts\.\d+\.\w+_proj$"])


def test_an_embedding_is_not_part_of_a_block() -> None:
    """``lm_head`` alone is whole, though ``embed_tokens`` is its sibling."""

    class Head(Module[[Tensor], Tensor]):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = Embedding(128, dim=32)
            self.lm_head = Linear(32, 128, bias=False)

        def forward(self, x: Tensor) -> Tensor:
            return x

    with F.lazy():
        head = Head()
    _require_whole_blocks(head, [r"lm_head$"])
