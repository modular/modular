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
"""The Hy4 VL fused dfly graph's ``mo.`` name sequence, pinned as a golden.

Hy4 VL builds its DFly2 drafter, fusion and serial head from the shared
module in ``max.pipelines.speculative.dfly``, which other DFly2 targets
also change. A shared change that alters the fused dfly spec graph fails
here, so the author either fixes it or regenerates the golden in the
same change and says why. The check is the order of ``mo.`` names in the
staged text (ops and type names), not operands, shapes or attributes.
The golden's header says how to regenerate it.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import cast

from max import functional as F
from max.driver import (
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache import MultiKVCacheParams
from max.nn.legacy.transformer import ReturnHiddenStates
from max.pipelines.architectures.hy_v4.decoder import HYV4VLDecoder
from max.pipelines.architectures.hy_v4.dfly import HYV4DFlyDrafter, draft_config
from max.pipelines.architectures.hy_v4.model_config import (
    HYV4DFlyConfig,
    HYV4VLConfig,
    HYV4VLVisionConfig,
)
from max.pipelines.lib import KVCacheConfig, PipelineConfig
from max.pipelines.lib.module_registration import device_mesh
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    spec_decode_module,
)
from max.pipelines.speculative.config import SpeculativeConfig
from max.tensor import default_device, default_dtype

_TESTDATA = Path(__file__).parent / "testdata"

_TARGET_ARCH = "HYV4VLForConditionalGeneration"
"""The checkpoint's architecture name, as a served config resolves it."""

_LAYERS = 4
"""A full layer, a shared layer, a full layer and a sparse-MLP layer, so
both indexer kinds and both MLP kinds appear in the pinned graph."""

_INDEXER_TYPES = ["full", "shared", "full", "full"]
_MLP_TYPES = ["dense", "dense", "dense", "sparse"]
_HEADS = 4
_HIDDEN = 256
_Q_LORA_RANK = 128
_KV_LORA_RANK = 128
_QK_NOPE_HEAD_DIM = 128
_QK_ROPE_HEAD_DIM = 64
_V_HEAD_DIM = 128
_INDEX_HEAD_DIM = 128
_INDEX_N_HEADS = 2
_INDEX_TOPK = 64
_PAGE_SIZE = 128
_EXPERTS = 4
_SHARED_EXPERTS = 1
_INTERMEDIATE = 512
_MOE_INTERMEDIATE = 128
_VOCAB = 512
_MAX_SEQ_LEN = 256
_DRAFT_TOKENS = 5
"""The recipe's draft width: five masks beside the bonus token."""

_DFLY_LAYERS = 2
"""Two drafter layers, each reading a target layer's top-k and cache."""

_DFLY_KV_LAYERS = [2, 3]
"""The drafter's target layers, inside the four staged target layers."""


def _vision_config() -> HYV4VLVisionConfig:
    return HYV4VLVisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_channels=3,
        patch_size=14,
        spatial_merge_size=2,
        out_hidden_size=_HIDDEN,
        max_image_size=64,
        interpolate_mode="bilinear",
        hidden_act="gelu",
        rms_norm_eps=1e-5,
    )


def _dfly_config() -> HYV4DFlyConfig:
    return HYV4DFlyConfig(
        num_hidden_layers=_DFLY_LAYERS,
        block_size=_DRAFT_TOKENS + 1,
        mask_token_id=_VOCAB - 1,
        target_index_topk=_INDEX_TOPK,
        target_index_layer=_DFLY_KV_LAYERS,
        target_kv_layers=_DFLY_KV_LAYERS,
    )


def _kv_params(devices: list[DeviceRef]) -> MultiKVCacheParams:
    """The mla and indexer cache leaves, as the config's constructor builds
    them, sized for a dfly verify."""
    hf = SimpleNamespace(
        kv_lora_rank=_KV_LORA_RANK,
        qk_rope_head_dim=_QK_ROPE_HEAD_DIM,
        index_head_dim=_INDEX_HEAD_DIM,
        num_attention_heads=_HEADS,
        num_hidden_layers=_LAYERS,
        indexer_types=_INDEXER_TYPES,
    )
    hf.get_text_config = lambda: hf
    pipeline = SimpleNamespace(
        model=SimpleNamespace(data_parallel_degree=1),
        speculative=SimpleNamespace(
            speculative_method="dfly",
            num_speculative_tokens=_DRAFT_TOKENS,
        ),
    )
    return HYV4VLConfig.construct_kv_params(
        huggingface_config=hf,
        pipeline_config=cast("PipelineConfig", pipeline),
        devices=devices,
        kv_cache_config=KVCacheConfig(kv_cache_page_size=_PAGE_SIZE),
        cache_dtype=DType.bfloat16,
    )


def _config(devices: list[DeviceRef]) -> HYV4VLConfig:
    """A tiny Hy4 VL config, placed on one virtual GPU."""
    return HYV4VLConfig(
        dtype=DType.bfloat16,
        kv_params=_kv_params(devices),
        devices=devices,
        max_seq_len=_MAX_SEQ_LEN,
        vocab_size=_VOCAB,
        hidden_size=_HIDDEN,
        intermediate_size=_INTERMEDIATE,
        moe_intermediate_size=_MOE_INTERMEDIATE,
        num_hidden_layers=_LAYERS,
        num_attention_heads=_HEADS,
        n_shared_experts=_SHARED_EXPERTS,
        n_routed_experts=_EXPERTS,
        num_experts_per_tok=2,
        routed_scaling_factor=1.0,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        swiglu_limit=10.0,
        q_lora_rank=_Q_LORA_RANK,
        kv_lora_rank=_KV_LORA_RANK,
        qk_nope_head_dim=_QK_NOPE_HEAD_DIM,
        qk_rope_head_dim=_QK_ROPE_HEAD_DIM,
        v_head_dim=_V_HEAD_DIM,
        index_n_heads=_INDEX_N_HEADS,
        index_head_dim=_INDEX_HEAD_DIM,
        index_topk=_INDEX_TOPK,
        indexer_types=list(_INDEXER_TYPES),
        mlp_layer_types=list(_MLP_TYPES),
        hc_mult=4,
        hc_magnitude=2.0,
        hc_eps=1e-6,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        max_position_embeddings=_MAX_SEQ_LEN,
        num_nextn_predict_layers=0,
        mrope_section=[16, 8, 8],
        mrope_interleaved=False,
        vision=_vision_config(),
        dfly=_dfly_config(),
    )


@contextmanager
def _virtual_gpu() -> Iterator[None]:
    """One virtual B200, so the trace needs no GPU."""
    set_virtual_device_api("cuda")
    set_virtual_device_target_arch("sm_100a")
    set_virtual_device_count(1)
    try:
        yield
    finally:
        set_virtual_device_count(0)


def _op_sequence(staged: object) -> list[str]:
    return re.findall(r"mo\.[a-z_.]+", str(staged))


def _first_diff(got: list[str], expected: list[str]) -> str:
    for i, (g, e) in enumerate(zip(got, expected, strict=False)):
        if g != e:
            return f"first differing index {i}: got {g!r}, golden {e!r}"
    if len(got) != len(expected):
        return f"lengths differ: got {len(got)}, golden {len(expected)}"
    return "sequences match"


def _expected(golden: str) -> list[str]:
    return [
        line
        for line in (_TESTDATA / golden).read_text().splitlines()
        if line and not line.startswith("#")
    ]


def _fused_graph() -> object:
    """Builds the fused Hy4 VL + dfly graph through the module the
    ModuleV3 pairing compiles, staged rather than compiled."""
    devices = [DeviceRef.GPU(0)]
    target_config = _config(devices)
    draft_cfg = draft_config(target_config, _DRAFT_TOKENS)
    mesh = device_mesh([d.to_device() for d in devices], 1)
    with F.lazy(), default_device(mesh), default_dtype(DType.bfloat16):
        target = HYV4VLDecoder(target_config)
        draft = HYV4DFlyDrafter(draft_cfg)
    pipeline_config = SimpleNamespace(
        models=SimpleNamespace(main_architecture_name=_TARGET_ARCH),
        draft_model=None,
        speculative=SpeculativeConfig(
            speculative_method="dfly",
            num_speculative_tokens=_DRAFT_TOKENS,
        ),
        needs_bitmask_constraints=False,
        runtime=SimpleNamespace(reasoning_parser=None, prefer_module_v3=True),
        model=SimpleNamespace(
            data_parallel_degree=1,
            pipeline_stage=None,
            huggingface_config=SimpleNamespace(
                get_text_config=lambda: SimpleNamespace(
                    vocab_size=_VOCAB, hidden_size=_HIDDEN
                )
            ),
        ),
    )
    module = spec_decode_module(
        cast("PipelineConfig", pipeline_config),
        MultiKVCacheParams.from_params({"target": target_config.kv_params}),
        devices,
        target=target,
        target_config=target_config,
        draft=draft,
        draft_config=draft_cfg,
        hidden_states=ReturnHiddenStates.ALL_NORMALIZED,
    )
    call = module.driver_call()
    with default_dtype(DType.bfloat16), F.lazy():
        staged, _registry = module.stage(
            *call.input_types,
            name="HYV4VLdfly",
            signal_buffer_index=call.driver.input_spec.signal_buffer_index,
        )
    return staged


def test_the_fused_dfly_op_sequence_matches_the_golden() -> None:
    """The fused graph emits the golden's ``mo.`` names in its order."""
    with _virtual_gpu():
        got = _op_sequence(_fused_graph())
    expected = _expected("hy4_vl_dfly_fused_op_sequence.txt")
    assert got == expected, _first_diff(got, expected)
