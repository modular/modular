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
"""Checks Hy4's registered decoder graph contract."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import NonCallableMock

import pytest
from hy4_dfly_fixtures import (
    DFLY_LAYERS,
    NUM_DRAFTS,
    dfly_hf_config,
    tiny_config,
)
from max import tree
from max.dtype import DType
from max.graph import BufferType, DeviceRef, TensorType
from max.nn.legacy.graph_groups import BatchContext
from max.nn.outputs import LogitRows, TapSpec
from max.nn.quant_config import QuantConfig
from max.pipelines.architectures.hy_v4.arch import hy_v4_arch
from max.pipelines.architectures.hy_v4.decoder import HYV4Decoder
from max.pipelines.architectures.hy_v4.dfly import draft_config
from max.pipelines.architectures.hy_v4.model_config import (
    HYV4Config,
    HYV4DFlyConfig,
    HYV4VLConfig,
    check_parallelism,
)
from max.pipelines.architectures.hy_v4.spec_adapters import verify
from max.pipelines.lib.module_registration import (
    ModuleV3DecoderPipelineModel,
    decoder_input_types,
)
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    spec_decode_architecture,
)
from max.pipelines.lib.registration_runtime import batch_context_length_types
from max.pipelines.speculative import spec_adapters
from max.pipelines.speculative.spec_target import NORMALIZED_FINAL_TAP


def test_the_registration_uses_the_shared_decoder_runtime() -> None:
    model = hy_v4_arch.pipeline_model
    assert isinstance(model, type)
    assert issubclass(model, ModuleV3DecoderPipelineModel)
    assert model.decoder_cls is HYV4Decoder
    assert HYV4Config.expert_parallel_communication is False


def test_the_registered_input_order_keeps_the_prefill_length_before_kv() -> (
    None
):
    cache = BufferType(DType.float32, [2], device=DeviceRef.CPU())
    types = decoder_input_types(
        NonCallableMock(get_symbolic_inputs=lambda: (cache,)),
        DeviceRef.CPU(),
        batch_context_lengths=BatchContext(
            length=batch_context_length_types(1)
        ),
        input_layout=HYV4Decoder.input_layout,
    )
    leaves = tree.leaves(types)
    # The layout names the count and the rows; a graph takes one of them.
    assert tuple(types) == tuple(
        name for name in HYV4Decoder.input_layout if name != "logit_rows"
    )
    assert isinstance(leaves[3], TensorType)
    assert leaves[3].dtype == DType.int32
    assert leaves[3].shape == [1]
    assert leaves[3].device == DeviceRef.CPU()
    assert leaves[4] == cache


def test_only_mach_serves_hy4() -> None:
    assert hy_v4_arch.mach_only


@pytest.mark.parametrize("ep_size", [1, 4])
def test_local_expert_sharding_accepts_both_existing_ep_settings(
    ep_size: int,
) -> None:
    pipeline: Any = SimpleNamespace(
        model=SimpleNamespace(data_parallel_degree=1),
        runtime=SimpleNamespace(ep_size=ep_size),
    )
    check_parallelism(pipeline, 4)


@pytest.mark.parametrize(("dp", "ep_size"), [(2, 4), (1, 2)])
def test_local_expert_sharding_rejects_other_multi_device_layouts(
    dp: int, ep_size: int
) -> None:
    pipeline: Any = SimpleNamespace(
        model=SimpleNamespace(data_parallel_degree=dp),
        runtime=SimpleNamespace(ep_size=ep_size),
    )
    with pytest.raises(ValueError, match="tensor-parallel attention"):
        check_parallelism(pipeline, 4)


def test_the_mtp_target_adapter_accepts_the_registered_decoder() -> None:
    target = object.__new__(HYV4Decoder)
    language = NonCallableMock()
    object.__setattr__(target, "language_model", language)
    verified = verify(target, None, NORMALIZED_FINAL_TAP, None)
    assert verified.target is language


def test_the_mtp_target_adapter_refuses_a_tap_the_draft_cannot_read() -> None:
    target = object.__new__(HYV4Decoder)
    object.__setattr__(target, "language_model", NonCallableMock())
    shared = TapSpec((-1,), final_norm=True, rows=LogitRows.ALL)
    with pytest.raises(ValueError, match="every device"):
        verify(target, None, shared, None)


def test_hy4_vl_pairs_with_its_dfly2_drafter() -> None:
    arch = spec_decode_architecture(
        "HYV4VLForConditionalGeneration", "dfly", None, prefer_module_v3=True
    )
    assert arch is not None
    assert arch.name == "HYV4VLForConditionalGeneration_ModuleV3+dfly"
    assert (
        spec_adapters.primary_kv(
            "HYV4VLForConditionalGeneration_ModuleV3", "dfly"
        )
        == "mla"
    )


def test_hy4_vl_refuses_a_dfly_width_past_the_trained_block() -> None:
    """Six drafts and the bonus token pass a trained block of 6, so the
    draft config refuses them before any graph builds."""
    config = SimpleNamespace(
        dfly=HYV4DFlyConfig(
            num_hidden_layers=5,
            block_size=6,
            mask_token_id=0,
            target_index_topk=2048,
            target_index_layer=[],
            target_kv_layers=[],
        ),
        quant_config=None,
    )
    with pytest.raises(ValueError, match="trained block is 6"):
        draft_config(cast("HYV4VLConfig", config), 6, dfly_hf_config())


def _block_fp8() -> QuantConfig:
    return QuantConfig.blockscaled_fp8(
        mlp_quantized_layers=(), attn_quantized_layers=()
    )


def test_hy4_vl_draft_config_quantizes_every_drafter_attention_layer() -> None:
    """The block-FP8 drafter quantizes all its attention projections,
    unlike the target's coverage; an unquantized config stays so."""
    target = tiny_config([DeviceRef.GPU(0)])
    drafted = draft_config(
        replace(target, quant_config=_block_fp8()), NUM_DRAFTS, dfly_hf_config()
    )
    assert drafted.quant_config is not None
    assert drafted.quant_config.attn_quantized_layers == set(range(DFLY_LAYERS))
    unquantized = draft_config(
        replace(target, quant_config=None), NUM_DRAFTS, dfly_hf_config()
    )
    assert unquantized.quant_config is None
