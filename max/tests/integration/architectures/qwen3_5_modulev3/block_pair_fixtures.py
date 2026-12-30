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
"""Stages a hybrid target with a registered block drafter."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from copy import copy
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import NonCallableMock, patch

from beam_dflash2_fixtures import fake_weights
from block_proposal_fixtures import CONFIG_27B
from fixture import H, L, R, V
from fixture import config as reference_config
from max import functional as F
from max.driver import CPU, DeviceSpec
from max.dtype import DType
from max.graph import BufferValue, DeviceRef, TensorValue
from max.graph.weights import Weights
from max.nn import Module
from max.nn import _graph_ops as kernels
from max.nn.kv_cache import MultiKVCacheParams
from max.nn.outputs import LogitRows
from max.pipelines.architectures import register_all_models
from max.pipelines.architectures.qwen3_5_modulev3 import (
    Qwen3_5Config,
    Qwen3_5Decoder,
)
from max.pipelines.lib import GraphRole, KVCacheConfig, PipelineConfig
from max.pipelines.lib.interfaces.arch_config import ModelOutputConfig
from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext
from max.pipelines.lib.module_registration import construct_module, device_mesh
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    _check_pairing,
    _driver_call,
    _graph_name,
    _kv_tree,
    _Modules,
    _Pairing,
    _share_target_slots,
    _SpecDecodeModule,
)
from max.pipelines.speculative import SpeculativeConfig, unified_graph_ops
from max.tensor import default_device, default_dtype
from max.tensor.compilation import StagedGraph
from transformers import AutoConfig, PreTrainedConfig

HIDDEN = 256
VOCAB = 512
MAX_LENGTH = 128
FusedGraph = StagedGraph[..., Mapping[str, object]]

TargetConfigBuilder = Callable[..., Any]
"""Builds the target's config from the pipeline config, at ``MAX_LENGTH``."""

TargetDecoderBuilder = Callable[[Any], Module[Any, Any]]
"""Builds the target's decoder module from its finalized config."""

LoadContextHook = Callable[[Any, PipelineConfig], Any]
"""Completes a target's config from its load context, before it finalizes."""


def target_hf_config(
    *, hidden_size: int = HIDDEN, vocab_size: int = VOCAB
) -> PreTrainedConfig:
    """The target's config, at the width the fused tests stage it."""
    return PreTrainedConfig(
        dtype="bfloat16",
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        head_dim=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=512,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
    )


def tiny_dflash2_checkpoint() -> PreTrainedConfig:
    """The DFlash2 drafter's config, at the tiny fixture's widths."""
    return PreTrainedConfig(
        hidden_size=HIDDEN,
        vocab_size=VOCAB,
        num_hidden_layers=1,
        num_target_layers=2,
        head_dim=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=512,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        sliding_window=2048,
        dflash_config={
            "block_size": 4,
            "target_layer_ids": [0, 1],
            "mask_token_id": VOCAB - 1,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 16,
            "selector_top_k": 4,
        },
    )


def tiny_draft_hf_config() -> PreTrainedConfig:
    """The published draft config at the tiny fixture's widths and two taps."""
    raw = json.loads(CONFIG_27B.read_text())
    tiny = reference_config()
    raw.update(
        hidden_size=H,
        vocab_size=V,
        draft_vocab_size=V,
        intermediate_size=tiny.intermediate_size,
        num_attention_heads=tiny.num_attention_heads,
        num_key_value_heads=tiny.num_key_value_heads,
        head_dim=tiny.head_dim,
        num_hidden_layers=L,
        max_window_layers=L,
        num_target_layers=2,
        layer_types=["sliding_attention"] * L,
    )
    raw["dflash_config"].update(
        mask_token_id=tiny.mask_token_id,
        target_layer_ids=[0, 1],
        selected_prefix_feature_layers=list(range(1, L + 1)),
        selected_prefix_code_bridge={
            "code_size": tiny.bridge_code_size,
            "rank": R,
            "eps": tiny.bridge_eps,
        },
    )
    raw["code_bridge_second_pass"].update(
        first_exact=L - 1, head_topk=tiny.head_topk
    )
    raw["dflash_config"]["selected_prefix_last_write_refine"]["head_topk"] = (
        tiny.head_topk
    )
    return AutoConfig.for_model(**raw)


def pipeline_config(
    draft_arch: str, draft_hf: PreTrainedConfig, speculative: SpeculativeConfig
) -> PipelineConfig:
    # Fills ARCH_LOOKUP, which the pairing resolves the target and draft from.
    register_all_models()
    target = target_hf_config()
    draft_hf = copy(draft_hf)
    draft_hf.architectures = [draft_arch]
    return NonCallableMock(
        spec=PipelineConfig,
        models=SimpleNamespace(main_architecture_name="Qwen3_5ForCausalLM"),
        model=SimpleNamespace(
            huggingface_config=target,
            quantization_encoding="bfloat16",
            weight_path=[],
            huggingface_weight_repo=SimpleNamespace(
                supported_encodings={"bfloat16"}
            ),
            data_parallel_degree=1,
            device_specs=[DeviceSpec.cpu()],
            kv_cache=KVCacheConfig(kv_cache_page_size=128),
            pipeline_stage=None,
            use_subgraphs=False,
        ),
        draft_model=SimpleNamespace(
            huggingface_config=draft_hf,
            max_length=MAX_LENGTH + 2 * (speculative.draft_width + 1),
            header_only_weights=False,
        ),
        speculative=speculative,
        needs_bitmask_constraints=True,
        runtime=SimpleNamespace(reasoning_parser=None, prefer_module_v3=True),
        artifact_export=False,
    )


@dataclass
class BlockPair:
    config: PipelineConfig

    def graph_name(self) -> str:
        speculative = self.config.speculative
        assert speculative is not None
        assert speculative.speculative_method is not None
        return _graph_name(
            _Pairing.from_pipeline_config(self.config),
            speculative.speculative_method,
        )

    def build_module(
        self,
        *,
        checkpoint: Weights | None = None,
        target_config_builder: TargetConfigBuilder = Qwen3_5Config.initialize,
        target_decoder_builder: TargetDecoderBuilder = Qwen3_5Decoder,
        load_context_hook: LoadContextHook | None = None,
        n_devices: int = 1,
    ) -> _SpecDecodeModule:
        pc = self.config
        pairing = _Pairing.from_pipeline_config(pc)
        registration = pairing.draft.draft
        assert registration is not None and pc.speculative is not None
        target = target_config_builder(pc, max_seq_len=MAX_LENGTH)
        kv_tree = _kv_tree(pc, pairing, target.kv_params)
        draft_config = registration.configure(
            NonCallableMock(
                spec=ModelLoadContext,
                pipeline_config=pc,
                kv_params=kv_tree.children["draft"],
                weights=checkpoint,
                max_seq_len=MAX_LENGTH,
            ),
            {},
        )
        reads = registration.target_hidden_states(pc.speculative, draft_config)
        hf = pc.model.huggingface_config
        _check_pairing(
            pc.speculative, draft_config, hf.get_text_config(), reads.layer_ids
        )
        target.kv_params = kv_tree.child("target", MultiKVCacheParams)
        if load_context_hook is not None:
            # A target that completes its config from the load context, such
            # as one capturing replay inputs, does so before it finalizes.
            target = load_context_hook(target, pc)
        target.finalize(
            hf,
            {},
            ModelOutputConfig(
                logit_row_kind=LogitRows.VERIFY,
                taps=(reads.tap,),
                target_layer_ids=reads.layer_ids,
            ),
        )
        mesh = device_mesh([CPU() for _ in range(n_devices)], 1)
        draft_cls = pairing.draft.modules[GraphRole.DRAFT]
        assert issubclass(draft_cls, Module)
        with F.lazy(), default_dtype(DType.bfloat16), default_device(mesh):
            decoder = target_decoder_builder(target)
            drafter = construct_module(draft_cls, draft_config, mesh)
            _share_target_slots(
                _Modules(decoder, target, drafter, draft_config, reads.tap, {})
            )
            return _SpecDecodeModule(
                decoder,
                drafter,
                partial(
                    _driver_call,
                    pc,
                    kv_tree,
                    target.devices,
                    include_signal_buffers=True,
                    target_config=target,
                    draft_config=draft_config,
                    tap=reads.tap,
                ),
            )

    def stage(self, module: _SpecDecodeModule) -> tuple[FusedGraph, str]:
        with (
            F.lazy(),
            default_device(CPU()),
            default_dtype(DType.bfloat16),
            patch.object(kernels, "_is_sm10x_gpu", return_value=True),
            patch.object(
                unified_graph_ops, "wait_host_value_with_dep", _stage_host_wait
            ),
        ):
            graph, _ = module.stage(
                *module.driver_call().arguments,
                weights=fake_weights(module),
                name=self.graph_name(),
                allow_subgraphs=True,
            )
        return graph, graph.graph.module._to_mlir_str(source_locations=False)


def _stage_host_wait(
    payload: TensorValue, dep: BufferValue, *, device: DeviceRef
) -> None:
    # The CPU trace needs the stream dependency even though it never executes.
    with patch.object(device, "is_gpu", return_value=True):
        kernels.wait_host_value_with_dep(payload, dep, device=device)


def write_mlir(filename: str, mlir_text: str) -> None:
    if output_dir := os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR"):
        (Path(output_dir) / filename).write_text(mlir_text)
