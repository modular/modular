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
"""The V4.1 DFly2 drafter's weight rules on its checkpoint's headers.

Headers: AngelSlim/DS-V4.1-Flash-DFly2-B6 at d08e55a6897b, 2392 tensors.
The rules run through ``WeightTransform``, the Python mirror Mach applies
the encoded rules with, so a name or dtype the rules misstate fails here.
No graph, no GPU.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TypedDict, cast
from unittest.mock import NonCallableMock

import numpy as np
import pytest
from dfly_test_support import dfly_config, paged_leaf, rope
from max import functional as F
from max.driver import CPU, DeviceSpec
from max.dtype import DType
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    Graph,
    Shape,
    TensorType,
    TensorValue,
    ops,
)
from max.graph.weights import WeightData
from max.nn import RMSNorm
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kv_cache import (
    KVCacheInputsPerDevice,
    KVCacheParamInterface,
    MultiKVCacheParams,
)
from max.nn.legacy.layer import Module as LegacyModule
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.architectures.deepseekV41 import spec_adapters
from max.pipelines.architectures.deepseekV41.deepseekV41 import DeepseekV41
from max.pipelines.architectures.deepseekV41.dfly import (
    V41DFlyConfig,
    V41DFlyDrafter,
)
from max.pipelines.architectures.deepseekV41.dfly_arch import (
    DeepseekV41DFlyDraft,
    DeepseekV41DFlyDraftArchConfig,
    configure_dfly_draft,
    deepseekV41_dfly_draft_arch,
)
from max.pipelines.architectures.deepseekV41.dfly_spec_adapters import (
    ADAPTER,
    DFLY_ADAPTER,
    DeepseekV41DFlyBlockTarget,
    DFlyDeepseekV41Proposer,
    V41DFlyTaps,
)
from max.pipelines.architectures.deepseekV41.dfly_spec_adapters import (
    block_proposer as dfly_block_proposer,
)
from max.pipelines.architectures.deepseekV41.dfly_spec_adapters import (
    verify as dfly_verify,
)
from max.pipelines.architectures.deepseekV41.interface import (
    PAGE_SIZE,
    V41Config,
    build_kv_params,
)
from max.pipelines.architectures.deepseekV41.weight_adapters import (
    deepseek_v41_dfly_weight_rules,
)
from max.pipelines.architectures.hf_config_shims import DeepseekV41HFConfig
from max.pipelines.lib import (
    KVCacheConfig,
    PipelineConfig,
    WeightTransform,
)
from max.pipelines.lib.config.model_config import MAXModelConfig
from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext
from max.pipelines.lib.module_registration import construct_module
from max.pipelines.lib.registration_dfly import NoOwnKvDraftConfig
from max.pipelines.speculative import SpeculativeConfig
from max.pipelines.speculative.block_driver import Accepted, BlockBatch
from max.pipelines.speculative.dfly import MTPFusion
from max.pipelines.speculative.spec_adapters import verify_for
from max.pipelines.speculative.spec_target import NORMALIZED_FINAL_TAP
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.realization_context import GraphRealizationContext
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated
from max.tensor.tensor import realization_context
from transformers import PreTrainedConfig

_TESTDATA = Path(__file__).parent / "testdata"


class _Manifest(TypedDict):
    tensors: dict[str, list[object]]


_MANIFEST: _Manifest = json.loads(
    (_TESTDATA / "deepseekV41_dfly_checkpoint.json").read_text()
)

_SAFETENSORS_DTYPES = {
    "BF16": DType.bfloat16,
    "F32": DType.float32,
    "F8_E8M0": DType.float8_e8m0fnu,
    "I8": DType.int8,
}

_LAYERS = 3
_EXPERTS = 128

_LAYER_LEAVES = {
    "attn_norm.weight": DType.bfloat16,
    "ffn_norm.weight": DType.bfloat16,
    "attn.query_proj.wq_a.weight": DType.bfloat16,
    "attn.query_proj.wkv.weight": DType.bfloat16,
    "attn.query_proj.wq_b.weight": DType.bfloat16,
    "attn.query_proj.q_norm.weight": DType.bfloat16,
    "attn.kv_norm.weight": DType.bfloat16,
    "attn.wo_a.weight": DType.bfloat16,
    "attn.wo_b.weight": DType.bfloat16,
    "attn.attn_sink": DType.float32,
    "ffn.gate.weight": DType.bfloat16,
    "ffn.gate.bias": DType.float32,
    "ffn.shared_experts.w1.weight": DType.bfloat16,
    "ffn.shared_experts.w3.weight": DType.bfloat16,
    "ffn.shared_experts.w2.weight": DType.bfloat16,
    "hc_attn_fn": DType.float32,
    "hc_attn_base": DType.float32,
    "hc_attn_scale": DType.float32,
    "hc_ffn_fn": DType.float32,
    "hc_ffn_base": DType.float32,
    "hc_ffn_scale": DType.float32,
}

_TOP_LEVEL_LEAVES = {
    "final_norm.weight": DType.bfloat16,
    "mtp_fusion.enorm.weight": DType.bfloat16,
    "mtp_fusion.hnorm.weight": DType.bfloat16,
    "mtp_fusion.eh_proj.weight": DType.bfloat16,
    "mtp_fusion.gate": DType.bfloat16,
}

_CORRECTION_LEAVES = {
    "hidden_correction.attn_sink": DType.float32,
    "hidden_correction.block_gate_bias": DType.float32,
    "hidden_correction.block_rel_bias": DType.float32,
    "hidden_correction.block_sink": DType.float32,
    "hidden_correction.block_gate.weight": DType.bfloat16,
    "hidden_correction.kv_in.weight": DType.bfloat16,
    "hidden_correction.kv_norm.weight": DType.bfloat16,
    "hidden_correction.q_in.weight": DType.bfloat16,
    "hidden_correction.q_norm.weight": DType.bfloat16,
    "hidden_correction.wo_a.weight": DType.bfloat16,
    "hidden_correction.wo_b.weight": DType.bfloat16,
    "hidden_correction.wq_b.weight": DType.bfloat16,
    "hidden_correction.down_proj.weight": DType.bfloat16,
    "hidden_correction.embed_norm.weight": DType.bfloat16,
    "hidden_correction.gate_proj.weight": DType.bfloat16,
    "hidden_correction.hidden_norm.weight": DType.bfloat16,
    "hidden_correction.up_proj.weight": DType.bfloat16,
}

# Shapes are the checkpoint's headers at revision d08e55a6897b.
_EXPECTED_SHAPES = {
    "layers.0.attn.query_proj.wq_a.weight": [1280, 5120],
    "layers.0.attn.query_proj.wkv.weight": [512, 5120],
    "layers.0.attn.query_proj.wq_b.weight": [32768, 1280],
    "layers.0.attn.query_proj.q_norm.weight": [1280],
    "layers.0.ffn.experts.0.w1.weight": [2304, 2560],
    "layers.0.ffn.experts.0.w2.weight": [5120, 1152],
    "layers.0.ffn.experts.0.w3.weight": [2304, 2560],
    "layers.0.ffn.experts.0.w1.scale": [2304, 160],
    "layers.0.ffn.experts.0.w2.scale": [5120, 72],
    "layers.0.ffn.experts.0.w3.scale": [2304, 160],
}


def _leaf_map() -> dict[str, DType]:
    """The drafter's declared leaves, by the dtype the module declares."""
    leaves = {**_TOP_LEVEL_LEAVES, **_CORRECTION_LEAVES}
    for layer in range(_LAYERS):
        for suffix, dtype in _LAYER_LEAVES.items():
            leaves[f"layers.{layer}.{suffix}"] = dtype
        for expert in range(_EXPERTS):
            for projection in ("w1", "w2", "w3"):
                prefix = f"layers.{layer}.ffn.experts.{expert}.{projection}"
                leaves[f"{prefix}.weight"] = DType.uint8
                leaves[f"{prefix}.scale"] = DType.float8_e8m0fnu
    return leaves


def _headers() -> dict[str, WeightData]:
    """The fixture's tensors as header-only weights, keyed by name."""
    headers: dict[str, WeightData] = {}
    for name, entry in _MANIFEST["tensors"].items():
        dtype, shape = entry
        assert isinstance(dtype, str)
        assert isinstance(shape, list)
        headers[name] = WeightData(
            data=np.empty(0, np.uint8),
            name=name,
            dtype=_SAFETENSORS_DTYPES[dtype],
            shape=Shape(shape),
        )
    return headers


def _header(name: str, dtype: DType) -> WeightData:
    """A header-only weight for a name the fixture does not hold."""
    return WeightData(
        data=np.empty(0, np.uint8), name=name, dtype=dtype, shape=Shape([1])
    )


def _transform() -> WeightTransform:
    return WeightTransform(deepseek_v41_dfly_weight_rules(PreTrainedConfig()))


def test_the_rules_bind_every_tensor_to_the_leaf_map() -> None:
    adapted = _transform().apply_data(_headers())
    leaves = _leaf_map()
    assert len(_MANIFEST["tensors"]) == 2392
    assert len(leaves) == 2389
    assert set(adapted) == set(leaves)
    assert {name: data.dtype for name, data in adapted.items()} == leaves
    assert {
        leaf: [int(dim) for dim in adapted[leaf].shape]
        for leaf in _EXPECTED_SHAPES
    } == _EXPECTED_SHAPES
    # The three vision biases are the only dropped tensors.
    assert [
        name for name in _headers() if name.endswith(".ffn.gate.bias_vl")
    ] == [f"model.layers.{layer}.ffn.gate.bias_vl" for layer in range(_LAYERS)]
    # The query ladder renames before the layer strip, so no bare wq_a leaf
    # appears, and the expert ids survive the strip.
    assert (
        adapted["layers.0.attn.query_proj.wq_a.weight"].name
        == "model.layers.0.attn.wq_a.weight"
    )
    assert (
        adapted["layers.0.attn.query_proj.wkv.weight"].name
        == "model.layers.0.attn.wkv.weight"
    )
    assert "layers.0.attn.wq_a.weight" not in adapted
    assert (
        adapted["layers.1.ffn.experts.7.w2.weight"].name
        == "model.layers.1.ffn.experts.7.w2.weight"
    )
    # The specific correction rename precedes the general one.
    assert (
        adapted["hidden_correction.attn_sink"].name
        == "model.hidden_correction.attention.attn_sink"
    )
    assert (
        adapted["mtp_fusion.eh_proj.weight"].name
        == "model.mtp_fusion.eh_proj.weight"
    )
    assert adapted["final_norm.weight"].name == "model.final_norm.weight"
    # The expert weights bitcast: the I8 headers land as U8, and the
    # guard relabels only U8, so the E8M0 scales keep their dtype.
    assert adapted["layers.0.ffn.experts.0.w1.weight"].dtype == DType.uint8
    assert (
        adapted["layers.0.ffn.experts.0.w1.scale"].dtype == DType.float8_e8m0fnu
    )
    # The artifact carries the rules; the encoded form relabels the same way.
    restored = WeightTransform.__deserialize__(_transform().__serialize__())
    again = restored.apply_data(
        {
            "model.layers.0.ffn.experts.0.w1.weight": _headers()[
                "model.layers.0.ffn.experts.0.w1.weight"
            ]
        }
    )
    assert again["layers.0.ffn.experts.0.w1.weight"].dtype == DType.uint8


def test_two_spellings_that_adapt_to_one_leaf_are_refused() -> None:
    headers = _headers()
    wq_a = "model.layers.0.attn.wq_a.weight"
    already = "layers.0.attn.query_proj.wq_a.weight"
    with pytest.raises(ValueError, match="both adapt to"):
        _transform().apply_data(
            {
                wq_a: headers[wq_a],
                already: _header(already, DType.bfloat16),
            }
        )


def test_an_unexpected_tensor_keeps_its_name_instead_of_being_dropped() -> None:
    """No catch-all ignore: an unknown ``model.`` tensor stays unbound.

    The graph binds the names its modules declare and skips the rest
    (``mach/crates/engine-core/src/pipeline_artifact/weight_loader.rs``),
    so the rule set must surface the name, not swallow it.
    """
    name = "model.foo.weight"
    adapted = _transform().apply_data({name: _header(name, DType.bfloat16)})
    assert set(adapted) == {name}


# ===----------------------------------------------------------------------=== #
# The drafter's wiring: the entry, the by_method adapter, the verify and
# proposer, the rules closure, the encoding resolution and the config.
# ===----------------------------------------------------------------------=== #

_HIDDEN = 5120
_HEADS = 64
_HEAD_DIM = 512
_Q_LORA = 1280
_O_GROUPS = 8
_O_LORA = 1024
_INTER = 2304
_TOP_K = 3
_HC = 4
_WIDTH = 6
_ROPE_DIM = 64
_DRAFT_LAYERS = (0, 1, 2)
_TABLE_COLS = 16


def _dfly_config() -> V41DFlyConfig:
    """The shipped drafter's block at the checkpoint's widths."""
    return dfly_config(
        width=_WIDTH,
        layers=list(_DRAFT_LAYERS),
        experts=_EXPERTS,
        top_k=_TOP_K,
        table_cols=_TABLE_COLS,
        intermediate_size=_HIDDEN,
        mask_token_id=128799,
    )


def _arch_config(
    *, dspark_layers: list[int] | None = None
) -> DeepseekV41DFlyDraftArchConfig:
    """The drafter's config at the checkpoint's widths, on CPU."""
    return DeepseekV41DFlyDraftArchConfig(
        dtype=DType.bfloat16,
        kv_params=cast(
            "KVCacheParamInterface",
            SimpleNamespace(num_draft_tokens=0, num_draft_tokens_per_step=0),
        ),
        devices=[DeviceRef.CPU()],
        max_seq_len=1024,
        max_batch_rows=1024,
        quantization_encoding="bfloat16",
        hidden_size=_HIDDEN,
        num_hidden_layers=len(_DRAFT_LAYERS),
        num_attention_heads=_HEADS,
        head_dim=_HEAD_DIM,
        q_lora_rank=_Q_LORA,
        o_groups=_O_GROUPS,
        o_lora_rank=_O_LORA,
        hc_mult=_HC,
        sliding_window=128,
        moe_intermediate_size=_INTER,
        n_shared_experts=1,
        n_routed_experts=_EXPERTS,
        num_experts_per_tok=_TOP_K,
        dspark_n_routed_experts=_EXPERTS,
        dspark_num_experts_per_tok=_TOP_K,
        compress_ratios=[1] * len(_DRAFT_LAYERS),
        index_topk=512,
        compress_rope_theta=160000.0,
        rope_scaling={
            "rope_type": "yarn",
            "factor": 16.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "original_max_position_embeddings": 65536,
        },
        raw_checkpoint_weights=True,
        dspark_target_layer_ids=list(dspark_layers or []),
        dfly=_dfly_config(),
        rope=rope(_ROPE_DIM),
    )


def _drafter_hf_config() -> DeepseekV41HFConfig:
    """The real drafter checkpoint config, as the shim loads it."""
    return DeepseekV41HFConfig(
        **json.loads((_TESTDATA / "config.json").read_text())
    )


def test_the_dfly_entry_reads_the_targets_own_taps() -> None:
    """The drafter asks the trunk only for its configured tap list, and
    keeps no cache of its own, so the engine sizes no pool for it."""
    arch = deepseekV41_dfly_draft_arch
    assert arch.draft is not None
    assert issubclass(DeepseekV41DFlyDraftArchConfig, NoOwnKvDraftConfig)
    speculative = SpeculativeConfig(
        speculative_method="dfly", num_speculative_tokens=_WIDTH - 1
    )
    # The shipped target card's own ids: the trunk builds only its
    # configured DSpark tap list.
    reads = arch.draft.target_hidden_states(
        speculative, _arch_config(dspark_layers=[37, 38, 39])
    )
    assert reads.tap == TapSpec(
        (37, 38, 39), rows=LogitRows.ALL, per_device=True
    )
    assert reads.layer_ids == (37, 38, 39)


def test_the_dfly_entry_resolves_the_trained_draft_width() -> None:
    """The checkpoint fixes the width: its trained block less the bonus
    token, resolved before the target's builder sizes the pool."""
    resolve = deepseekV41_dfly_draft_arch.checkpoint_draft_width
    assert resolve is not None
    card = _drafter_hf_config()
    assert resolve(
        SpeculativeConfig(speculative_method="dfly"), None, card
    ) == (_WIDTH - 1)
    # A drafter that ships inside its target's checkpoint has no config
    # of its own, so the resolver falls back to the target's card.
    assert resolve(
        SpeculativeConfig(speculative_method="dfly"), card, None
    ) == (_WIDTH - 1)
    with pytest.raises(ValueError, match="block_size - 1"):
        resolve(
            SpeculativeConfig(
                speculative_method="dfly", num_speculative_tokens=_WIDTH - 2
            ),
            None,
            card,
        )


def test_the_adapter_dispatches_dfly_and_leaves_dspark_unchanged() -> None:
    """The dfly method selects the dfly adapter; dspark falls back to the
    base adapter with its own verify and proposer."""
    base = ADAPTER
    assert base.verify is spec_adapters.verify
    assert base.block_proposer is spec_adapters.block_proposer
    assert base.per_row_verify_methods == frozenset({"dspark"})
    assert "dspark" not in base.by_method
    dfly = base.by_method["dfly"]
    assert dfly is DFLY_ADAPTER
    assert dfly.per_row_verify_methods == frozenset({"dfly"})
    # DSV's `image_token_mask` input already pins the merged extent, so the
    # DFly adapter declares no merged-rows marker.
    assert not dfly.merged_rows_marker_methods
    assert dfly.verify is dfly_verify
    assert dfly.block_proposer is dfly_block_proposer
    assert dfly.primary_kv == spec_adapters.WINDOW_LEAF
    # The trunk's signature variants are the DSpark ones; only the verify
    # and the proposer change.
    assert dfly.verify_takes_prefill_rows is base.verify_takes_prefill_rows
    assert dfly.takes_vision_inputs is base.takes_vision_inputs
    assert dfly.trailing_input_types is base.trailing_input_types


def test_the_registered_dfly_verify_refuses_a_payload_it_cannot_tap() -> None:
    """Through the registry, a hidden-state mode the trunk was not built
    for, and a draft config with no dfly block, are refused before any
    trunk run; the trunk's verify would refuse neither."""
    config = _arch_config(dspark_layers=[37, 38, 39])
    with pytest.raises(ValueError, match="selected layers"):
        verify_for(
            "DeepseekV41ForCausalLM",
            cast("LegacyModule", SimpleNamespace()),
            None,
            NORMALIZED_FINAL_TAP,
            config,
            "dfly",
        )
    with pytest.raises(ValueError, match="dfly plan"):
        verify_for(
            "DeepseekV41ForCausalLM",
            cast("LegacyModule", SimpleNamespace()),
            None,
            TapSpec((37, 38, 39), rows=LogitRows.ALL, per_device=True),
            replace(config, dfly=None),
            "dfly",
        )


def _dfly_verify_target(
    layers: tuple[int, ...] = _DRAFT_LAYERS,
) -> NonCallableMock:
    target = NonCallableMock(spec=DeepseekV41)
    target.layers = [
        SimpleNamespace(
            layer_id=layer,
            group="full_r1_cand",
            compress_ratio=1,
            plan=SimpleNamespace(comp=0, slots=[0]),
        )
        for layer in layers
    ]
    target.decoder_start = 0
    target.dp = 1
    target.kv_params = None
    return target


def test_the_registered_dfly_verify_accepts_the_trunk_tap_beside_kv_layers() -> (
    None
):
    """The trunk tap names the target's DSpark layers, not its KV layers."""
    config = _arch_config(dspark_layers=[37, 38, 39])
    assert config.dfly is not None
    assert tuple(config.dfly.target_kv_layers) == _DRAFT_LAYERS
    assert deepseekV41_dfly_draft_arch.draft is not None
    tap = deepseekV41_dfly_draft_arch.draft.target_hidden_states(
        SpeculativeConfig(speculative_method="dfly"), config
    ).tap
    target = _dfly_verify_target()
    verify_fn = verify_for(
        "DeepseekV41ForCausalLM",
        target,
        None,
        tap,
        config,
        "dfly",
    )
    assert isinstance(verify_fn, DeepseekV41DFlyBlockTarget)


def test_the_registered_dfly_verify_refuses_a_foreign_or_reversed_tap() -> None:
    config = _arch_config(dspark_layers=[37, 38, 39])
    target = _dfly_verify_target()
    for layers in (_DRAFT_LAYERS, (39, 38, 37)):
        with pytest.raises(ValueError, match="selected layers"):
            verify_for(
                "DeepseekV41ForCausalLM",
                target,
                None,
                TapSpec(layers, rows=LogitRows.ALL, per_device=True),
                config,
                "dfly",
            )


def test_a_direct_dfly_pairing_without_dspark_layers_takes_paired_layers() -> (
    None
):
    """A direct DFly2 pairing with no DSpark ids taps the paired layers."""
    config = _arch_config()
    target = _dfly_verify_target()
    verify_fn = verify_for(
        "DeepseekV41ForCausalLM",
        target,
        None,
        TapSpec(_DRAFT_LAYERS, rows=LogitRows.ALL, per_device=True),
        config,
        "dfly",
    )
    assert isinstance(verify_fn, DeepseekV41DFlyBlockTarget)


class _RecordingDrafter:
    """Returns the per-layer selections the proposer hands it."""

    def __init__(self) -> None:
        self.width = 3
        self.mask_token_id = 127
        self.kv_layers = _DRAFT_LAYERS
        self.comp_layer = 0
        self.config = SimpleNamespace(compress_ratios=[1])
        self.hidden: Tensor | None = None

    def mtp_fusion(self, first: Tensor, source: Tensor) -> Tensor:
        self.hidden = source
        return first

    def forward(
        self,
        embeds: Tensor,
        selections: list[Tensor],
        swa: PagedCacheValues,
        comp: PagedCacheValues,
        anchor: Tensor,
    ) -> Tensor:
        del embeds, swa, comp, anchor
        return F.stack(selections, axis=0)


def _stub_target(mesh: DeviceMesh, hidden: int) -> DeepseekV41:
    """A target stand-in: the mesh, its replica count and the embedding."""
    return cast(
        "DeepseekV41",
        SimpleNamespace(
            mesh=mesh,
            dp=1,
            config=SimpleNamespace(hidden_size=hidden),
            embed=lambda ids: Tensor.zeros(
                [*ids.shape, hidden], dtype=DType.bfloat16, device=mesh
            ),
        ),
    )


_MERGED_OFFSETS = np.array([0, 4, 8], np.uint32)


def _block_shapes() -> tuple[list[int], list[int]]:
    """Traces forward_block over two requests whose trunk rows sit at
    ``_MERGED_OFFSETS``; returns the shapes of what the drafter read of the
    selections and of the states."""
    batch = 2
    rows = int(_MERGED_OFFSETS[-1])
    selections = [
        np.arange(rows * 2, dtype=np.int32).reshape(-1, 2) + 100 * layer
        for layer in _DRAFT_LAYERS
    ]
    cpu = DeviceRef.CPU()
    leaf_inputs = [
        TensorType(DType.uint8, [1, 1, 3, 128, 1, 1], cpu),
        TensorType(DType.uint32, [batch], cpu),
        TensorType(DType.int64, [batch, 1], cpu),
        TensorType(DType.uint32, [1], cpu),
        TensorType(DType.uint32, [1], cpu),
        TensorType(DType.int64, [1], cpu),
    ]
    with Graph(
        "dfly_block",
        input_types=[
            TensorType(DType.uint32, [3], cpu),
            TensorType(DType.uint32, [batch], cpu),
            *[
                TensorType(DType.int32, list(selection.shape), cpu)
                for selection in selections
            ],
            TensorType(DType.float32, [rows, 4], cpu),
            TensorType(DType.int64, [batch * 3], cpu),
            BufferType(DType.uint8, [1, 1, 3, 128, 1, 1], cpu),
            *leaf_inputs[1:],
            BufferType(DType.uint8, [1, 1, 1, 128, 1, 1], cpu),
            *leaf_inputs[1:],
            TensorType(DType.uint32, [3], cpu),
        ],
    ) as graph:
        ctx = GraphRealizationContext(graph)
        with realization_context(ctx), ctx:
            mesh = DeviceMesh((CPU(),), (1,), ("tp",))
            values = list(graph.inputs)
            # The blocks are staged as buffers: the row builder writes them.
            tv = {
                index: value.tensor
                for index, value in enumerate(values)
                if index not in (7, 13)
            }
            swa_blocks = cast("BufferValue", values[7])
            comp_blocks = cast("BufferValue", values[13])
            swa = paged_leaf(swa_blocks, tv[8], tv[9], tv[10], tv[11], tv[12])
            # The verify's pre-iteration lengths ride the target's own
            # collections; the block cache's length is the anchor.
            swa_pre = paged_leaf(
                swa_blocks, tv[1], tv[9], tv[10], tv[11], tv[12]
            )
            comp = paged_leaf(
                comp_blocks, tv[14], tv[15], tv[16], tv[17], tv[18]
            )
            taps = V41DFlyTaps(
                states=[Tensor.from_graph_value(tv[5])],
                selections=[
                    [
                        Tensor.from_graph_value(tv[2 + layer])
                        for layer in _DRAFT_LAYERS
                    ]
                ],
                row_offsets=[Tensor.from_graph_value(tv[19])],
                kept=(False,) * len(_DRAFT_LAYERS),
            )
            batch_view = cast(
                "BlockBatch",
                SimpleNamespace(
                    merged_offsets=tv[0],
                    merged_offsets_per_dev=[tv[0]],
                    kv_collections=[swa_pre],
                    passthrough_kv={"c1a": [comp]},
                ),
            )
            drafter = _RecordingDrafter()
            proposer = DFlyDeepseekV41Proposer(
                cast("V41DFlyDrafter", drafter), _stub_target(mesh, 4)
            )
            state = proposer.materialize(batch_view, taps, [])
            block = proposer.forward_block(
                batch_view, [tv[6]], [], [swa], state
            )
            assert drafter.hidden is not None
            return (
                [int(d) for d in block.shape],
                [int(d) for d in drafter.hidden.shape],
            )


def test_forward_block_reads_one_row_per_request_for_each_layer() -> None:
    """forward_block hands each drafter layer one selection row per
    request, and the fusion one state row per request."""
    block, hidden = _block_shapes()
    assert block == [len(_DRAFT_LAYERS), 2, 2]
    assert hidden == [2, 4]


def test_the_rules_bind_every_parameter_of_the_built_drafter() -> None:
    """The registered drafter declares exactly the leaves the rules produce
    from the checkpoint's 2392 headers, dtype and shape included."""
    adapted = _transform().apply_data(_headers())
    mesh = DeviceMesh((CPU(),), (1,), ("tp",))
    with F.lazy():
        drafter = construct_module(DeepseekV41DFlyDraft, _arch_config(), mesh)
    got = {
        name: (leaf.dtype, tuple(int(dim) for dim in leaf.shape))
        for name, leaf in drafter.parameters
    }
    want = {
        name: (data.dtype, tuple(int(dim) for dim in data.shape))
        for name, data in adapted.items()
    }
    assert set(got) == set(want), (
        sorted(set(got) - set(want))[:8],
        sorted(set(want) - set(got))[:8],
    )
    wrong = {
        name: (got[name], want[name]) for name in got if got[name] != want[name]
    }
    assert not wrong, dict(list(wrong.items())[:8])


def test_the_draft_config_masks_with_the_drafter_token() -> None:
    """The draft config's mask token is the drafter's dfly token, never the
    target's dspark noise token."""
    dfly = _dfly_config()
    config = replace(_arch_config(), dspark_noise_token_id=1, dfly=dfly)
    assert config.mask_token_id == dfly.mask_token_id
    with pytest.raises(ValueError, match="no dfly block"):
        _ = replace(config, dfly=None).mask_token_id


def _configure_fixture(
    *, num_speculative_tokens: int = _WIDTH - 2
) -> tuple[SimpleNamespace, MultiKVCacheParams, dict[str, WeightData]]:
    """The card's pipeline and KV params, as ``configure_dfly_draft`` reads
    them; the served width defaults one draft below the trained block."""
    card = json.loads((_TESTDATA / "config.json").read_text())
    model = MAXModelConfig.model_construct(
        model_path=str(_TESTDATA),
        quantization_encoding="bfloat16",
        device_specs=[DeviceSpec.cpu()],
        kv_cache=KVCacheConfig(kv_cache_page_size=PAGE_SIZE),
        vision_config_overrides={"max_images_per_request": 0},
    )
    model._huggingface_config = DeepseekV41HFConfig(**card)
    pipeline = SimpleNamespace(
        model=model,
        draft_model=None,
        speculative=SpeculativeConfig(
            speculative_method="dfly",
            num_speculative_tokens=num_speculative_tokens,
        ),
        artifact_export=False,
        runtime=SimpleNamespace(
            max_num_input_tokens=None,
            max_batch_input_tokens=512,
            # The served lane's bound; a block draft needs it to size the
            # verify rows.
            max_batch_size=16,
        ),
    )
    # The interface's engram extents are the only unbounded row counts, and
    # nothing under test reads their rows.
    interface = replace(
        V41Config.from_hf({"text_config": card["text_config"]}),
        engram_num_embeddings=(4, 4),
    )
    kv = build_kv_params(
        interface,
        KVCacheConfig(kv_cache_page_size=PAGE_SIZE),
        [DeviceRef.CPU()],
    )
    gate = WeightData(
        data=np.empty(0, np.uint8),
        name="layers.0.ffn.gate.weight",
        dtype=DType.bfloat16,
        shape=Shape([_EXPERTS, _HIDDEN]),
    )
    return pipeline, kv, {"layers.0.ffn.gate.weight": gate}


def _load_context(
    pipeline: SimpleNamespace, kv_params: object, *, max_seq_len: int = 1024
) -> ModelLoadContext:
    """The ``ModelLoadContext`` fields ``configure_dfly_draft`` reads."""
    return cast(
        "ModelLoadContext",
        SimpleNamespace(
            pipeline_config=cast("PipelineConfig", pipeline),
            kv_params=kv_params,
            max_seq_len=max_seq_len,
        ),
    )


def test_configure_dfly_draft_narrows_the_card_config() -> None:
    """The drafter's block, raw leaves and rope come off the card, narrowed
    to the served width; the trunk supplies the rest."""
    pipeline, kv, state = _configure_fixture()
    config = cast(
        "DeepseekV41DFlyDraftArchConfig",
        configure_dfly_draft(_load_context(pipeline, kv), state),
    )
    assert config.dfly is not None
    assert config.dfly.block_size == _WIDTH - 1
    assert config.dfly.routed_experts == _EXPERTS
    assert config.raw_checkpoint_weights is True
    assert config.rope == rope(_ROPE_DIM)
    assert config.num_hidden_layers == len(config.dfly.target_kv_layers)
    assert config.dtype == DType.bfloat16


def test_the_registered_dfly_declares_the_final_tap_without_dspark_layers() -> (
    None
):
    """A registered draft with no DSpark ids declares the final normalized
    tap, and the verify accepts it."""
    pipeline, kv, state = _configure_fixture()
    config = cast(
        "DeepseekV41DFlyDraftArchConfig",
        configure_dfly_draft(_load_context(pipeline, kv), state),
    )
    assert config.dfly is not None
    assert config.target_layer_ids == []
    arch = deepseekV41_dfly_draft_arch
    assert arch.draft is not None
    reads = arch.draft.target_hidden_states(
        SpeculativeConfig(speculative_method="dfly"), config
    )
    assert reads.layer_ids == ()
    assert reads.tap == NORMALIZED_FINAL_TAP
    verify_fn = verify_for(
        "DeepseekV41ForCausalLM",
        _dfly_verify_target(tuple(config.dfly.target_kv_layers)),
        None,
        reads.tap,
        config,
        "dfly",
    )
    assert isinstance(verify_fn, DeepseekV41DFlyBlockTarget)


def test_configure_dfly_draft_refuses_each_missing_input() -> None:
    """A missing pairing, KV leaves or checkpoint config is refused."""
    pipeline, kv, state = _configure_fixture()
    pipeline.speculative = None
    with pytest.raises(ValueError, match="spec pairing"):
        configure_dfly_draft(_load_context(pipeline, kv), state)

    pipeline, kv, state = _configure_fixture()
    with pytest.raises(ValueError, match="KV leaves"):
        configure_dfly_draft(
            _load_context(pipeline, cast("MultiKVCacheParams", None)), state
        )

    pipeline, kv, state = _configure_fixture()
    pipeline.draft_model = SimpleNamespace(huggingface_config=None)
    with pytest.raises(ValueError, match="carries no config"):
        configure_dfly_draft(_load_context(pipeline, kv), state)


_DP_HIDDEN = 4
_DP_WIDTH = 3
_DP = 2
_DP_DEVICE_ROWS = (12, 6)


class _DPRecordingDrafter:
    """Records the block the driver federates to each replica.

    The fusion is the real zero-gated one, so the block it returns is the
    embedded block unchanged.
    """

    def __init__(self) -> None:
        self.width = _DP_WIDTH
        self.mask_token_id = 127
        self.kv_layers = _DRAFT_LAYERS
        # The proposer reads the layer count to size its per-layer gathers.
        self.layers = [object()] * len(_DRAFT_LAYERS)
        self.comp_layer = 0
        self.config = SimpleNamespace(compress_ratios=[1])
        self.mtp_fusion = MTPFusion(
            hidden_size=_DP_HIDDEN, rms_norm_eps=1e-6, norm_factory=RMSNorm
        )
        self.blocks: Tensor | None = None

    def forward(
        self,
        embeds: Tensor,
        selections: list[Tensor],
        swa: PagedCacheValues,
        comp: PagedCacheValues,
        anchor: Tensor,
    ) -> Tensor:
        del swa, comp, anchor
        self.blocks = embeds
        # The layer axis trails the sharded row axis, so the per-replica
        # shards stay on axis 0.
        return F.concat(selections, axis=-1)


class _DPGraphTarget:
    """A two-replica target whose embedding marks each row by its index."""

    def __init__(self, mesh: DeviceMesh, hidden: int) -> None:
        self.mesh = mesh
        self.dp = 2
        self.config = SimpleNamespace(hidden_size=hidden)

    def embed(self, ids: Tensor) -> Tensor:
        rows = int(ids.shape[0])
        index = F.range(
            0, rows, 1, out_dim=rows, dtype=DType.float32, device=CPU()
        )
        values = F.broadcast_to(
            F.reshape(index, [-1, 1]), [rows, self.config.hidden_size]
        )
        shard = values.cast(DType.bfloat16)
        return Tensor.from_shard_values(
            [shard, shard], DeviceMapping(self.mesh, (Replicated(),))
        )


def _graph_leaf(
    blocks: BufferValue,
    lengths: TensorValue,
    lookup: np.ndarray,
    cpu: DeviceRef,
) -> KVCacheInputsPerDevice[TensorValue, BufferValue]:
    """One device's cache leaf over graph inputs and a constant table."""
    return paged_leaf(
        blocks,
        lengths,
        ops.constant(lookup.astype(np.int64), DType.int64, cpu),
        ops.constant([1], DType.int64, cpu),
        ops.constant([64], DType.int64, cpu),
        ops.constant([1], DType.int64, cpu),
    )


def test_the_dp2_proposer_builds_one_block_per_replica() -> None:
    """Under data parallelism the proposer gathers and fuses on each rank
    and hands the drafter one block shard per replica."""
    window_lookup = [
        np.array([[0, 1, 2, 3], [4, 5, 6, 7]], np.int64),
        np.array([[0, 1, 2, 3]], np.int64),
    ]
    comp_lookup = [
        np.array([[0, 1], [2, 3]], np.int64),
        np.array([[0, 1]], np.int64),
    ]
    frames = [np.array([0, 6, 12], np.uint32), np.array([0, 6], np.uint32)]
    selections_np = [
        [
            (
                np.arange(rows * 2).reshape(-1, 2) + 100 * layer + 10 * device
            ).astype(np.int32)
            for layer in range(len(_DRAFT_LAYERS))
        ]
        for device, rows in enumerate(_DP_DEVICE_ROWS)
    ]
    cpu = DeviceRef.CPU()
    window_blocks = (8, 1, 3, 4, 1, 8)
    comp_blocks = (4, 1, 1, 4, 1, 8)
    with Graph(
        "dfly_dp2",
        input_types=[
            BufferType(DType.uint8, list(window_blocks), cpu),
            BufferType(DType.uint8, list(window_blocks), cpu),
            BufferType(DType.uint8, list(comp_blocks), cpu),
            BufferType(DType.uint8, list(comp_blocks), cpu),
            TensorType(DType.uint32, [4], cpu),
            TensorType(DType.int64, [3], cpu),
            TensorType(DType.int32, [2], cpu),
            TensorType(DType.int32, [1], cpu),
            TensorType(DType.int32, [2], cpu),
            TensorType(DType.int32, [1], cpu),
        ],
    ) as graph:
        ctx = GraphRealizationContext(graph)
        # The step runs on CPU; on a GPU host the default device would
        # place the drafter's weights on the GPU.
        with realization_context(ctx), ctx, default_device(CPU()):
            ops.random.set_seed(0)
            mesh = DeviceMesh((CPU(), CPU()), (2,), ("dp",))
            values = list(graph.inputs)
            swa_leaves = [
                _graph_leaf(
                    values[0].buffer, values[6].tensor, window_lookup[0], cpu
                ),
                _graph_leaf(
                    values[1].buffer, values[7].tensor, window_lookup[1], cpu
                ),
            ]
            pre_leaves = [
                _graph_leaf(
                    values[0].buffer, values[8].tensor, window_lookup[0], cpu
                ),
                _graph_leaf(
                    values[1].buffer, values[9].tensor, window_lookup[1], cpu
                ),
            ]
            comp_leaves = [
                _graph_leaf(
                    values[2].buffer, values[6].tensor, comp_lookup[0], cpu
                ),
                _graph_leaf(
                    values[3].buffer, values[7].tensor, comp_lookup[1], cpu
                ),
            ]
            selections = [
                [
                    Tensor.from_graph_value(
                        ops.constant(block, DType.int32, cpu)
                    )
                    for block in device_blocks
                ]
                for device_blocks in selections_np
            ]
            taps = V41DFlyTaps(
                states=[
                    Tensor.from_graph_value(
                        ops.constant(
                            np.zeros((int(frame[-1]), _DP_HIDDEN), np.float32),
                            DType.float32,
                            cpu,
                        )
                    ).cast(DType.bfloat16)
                    for frame in frames
                ],
                selections=selections,
                row_offsets=[
                    Tensor.from_graph_value(
                        ops.constant(frame, DType.uint32, cpu)
                    )
                    for frame in frames
                ],
                kept=(False,) * len(_DRAFT_LAYERS),
            )
            batch = BlockBatch[TensorValue, BufferValue, TensorValue](
                tokens=values[4].tensor,
                input_row_offsets=values[4].tensor,
                draft_tokens=values[4].tensor,
                kv_collections=pre_leaves,
                draft_kv_collections=pre_leaves,
                passthrough_kv={"c1a": comp_leaves},
                return_n_logits=values[4].tensor,
                devices=[DeviceRef.CPU(), DeviceRef.CPU()],
                signal_buffers=[],
                ep_inputs=None,
                merged_tokens=values[4].tensor,
                merged_offsets=values[4].tensor,
                merged_offsets_per_dev=[values[4].tensor, values[4].tensor],
                host_merged_offsets=None,
                data_parallel_splits=values[5].tensor,
                data_parallel_degree=2,
                batch_context_lengths=[values[6].tensor, values[7].tensor],
                vision_embeddings=[],
                vision_scatter_indices=[],
                extra={},
                num_accepted=None,
            )
            with default_dtype(DType.bfloat16):
                drafter = _DPRecordingDrafter()
            proposer = DFlyDeepseekV41Proposer(
                cast("V41DFlyDrafter", drafter),
                cast(
                    "DeepseekV41",
                    _DPGraphTarget(mesh, _DP_HIDDEN),
                ),
            )
            state = proposer.materialize(batch, taps, [])
            ids = ops.constant(
                np.arange(3 * _DP_WIDTH, dtype=np.int64), DType.int64, cpu
            )
            block = proposer.forward_block(batch, [ids], [], swa_leaves, state)
            blocks = drafter.blocks
            assert blocks is not None
            assert len(block.local_shards) == _DP
            assert len(blocks.local_shards) == _DP
            for shard in blocks.local_shards:
                assert shard.dtype == DType.bfloat16
                assert int(shard.shape[-1]) == _DP_HIDDEN


class _NoSamples:
    """A sampler the refusal paths never reach."""

    def sample_all(self, logits: TensorValue) -> TensorValue:
        raise AssertionError("no sample expected")

    def sample_next(
        self,
        logits: TensorValue,
        position: int,
        token_ids: TensorValue | None = None,
    ) -> TensorValue:
        raise AssertionError("no sample expected")


def test_the_proposer_refuses_to_draft_before_its_inputs_exist() -> None:
    """The head drafts only after the block forward, which builds the
    correction's leaves and rows on the threaded state."""
    mesh = DeviceMesh((CPU(),), (1,), ("tp",))
    proposer = DFlyDeepseekV41Proposer(
        cast("V41DFlyDrafter", _RecordingDrafter()),
        _stub_target(mesh, _HIDDEN),
    )
    batch = cast("BlockBatch", SimpleNamespace())
    state = proposer.materialize(
        batch,
        V41DFlyTaps(states=[], selections=[], row_offsets=[], kept=()),
        [],
    )
    block_hs = Tensor.from_dlpack(np.zeros((1, 1), np.float32))
    accepted = cast("Accepted", SimpleNamespace(next_tokens=None))
    with pytest.raises(ValueError, match="only after its block forward"):
        proposer.head(batch, block_hs, accepted, _NoSamples(), state)
