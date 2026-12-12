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
"""Configures the draft cache and validates checkpoint capabilities."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from max.driver import bfloat16_as_uint16_to_float32
from max.dtype import DType
from max.graph import DeviceRef
from max.graph.weights import WeightData
from max.nn.kv_cache import KVCacheParams
from max.pipelines.architectures.qwen3_5_modulev3 import Qwen3_5Decoder
from max.pipelines.lib import (
    GraphRole,
    KVCacheConfig,
    MAXModelConfig,
    PipelineConfig,
    SupportedArchitecture,
)
from max.pipelines.lib.interfaces.arch_config import (
    ArchConfigWithBoundedMaxSeqLen,
)
from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext
from max.pipelines.lib.registration_draft import DraftRegistration
from max.pipelines.speculative import DrafterExport
from transformers import AutoConfig
from typing_extensions import Self

from .dspine import DSpineDraft
from .model_config import (
    DSpineModuleConfig,
    parse_dspine_config,
    require_full_width_for_artifact,
)
from .proposer import dspine_proposer


@dataclass
class DSpineDraftArchConfig(ArchConfigWithBoundedMaxSeqLen):
    """Configures the draft sequence bound and cache geometry."""

    max_seq_len: int

    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> Self:
        """Records the sequence length the pipeline resolved."""
        del pipeline_config, model_config
        return cls(max_seq_len=max_seq_len)

    @classmethod
    def construct_kv_params(
        cls,
        huggingface_config: AutoConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
    ) -> KVCacheParams:
        """Sizes the cache for every key reachable by the checkpoint's mask."""
        del cache_dtype
        dspine = parse_dspine_config(huggingface_config)
        if (
            pipeline_config.artifact_export
            and (speculative := pipeline_config.speculative) is not None
        ):
            require_full_width_for_artifact(
                speculative.draft_width, dspine.block_size
            )
        return kv_cache_config.to_params(
            dtype=DType.bfloat16,
            n_kv_heads=dspine.num_key_value_heads,
            head_dim=dspine.head_dim,
            num_layers=dspine.num_hidden_layers,
            devices=devices,
            data_parallel_degree=pipeline_config.model.data_parallel_degree,
            window_size=dspine.sliding_window,
            # The pool shares the target's unset method, so its block-draft
            # correction does not reserve the anchor for this write.
            num_draft_tokens=dspine.block_size,
        )


_VERSION_SCALARS = (
    "draft_block_causal_version",
    "last_write_refine_version",
    "selected_prefix_bridge.independent_write_version",
    "selected_prefix_bridge.terminal_disabled_version",
)
_TERMINAL_WEIGHT = "selected_prefix_bridge.out.weight"


def _checked_weights(context: ModelLoadContext) -> dict[str, WeightData]:
    """Reads the tensors the weight transform excludes from module loading."""
    checked: dict[str, WeightData] = {}
    missing: list[str] = []
    for name in _VERSION_SCALARS + (_TERMINAL_WEIGHT,):
        weight = context.weights[name]
        if not weight.exists():
            missing.append(name)
        else:
            checked[name] = weight.data()
    if missing:
        raise ValueError(f"DSpine draft checkpoint is missing {missing}.")
    return checked


def _host_values(data: WeightData) -> npt.NDArray[np.generic]:
    """Reads checkpoint values on the host, with no device conversion."""
    if data.dtype == DType.bfloat16:
        bits = data.to_buffer().view(DType.uint16)
        return bfloat16_as_uint16_to_float32(
            np.from_dlpack(bits).astype(np.uint16, copy=False)
        )
    return np.from_dlpack(data)


def _require_one(data: WeightData, name: str) -> None:
    """Refuses a version scalar the served graph does not implement."""
    arr = _host_values(data)
    if arr.item() != 1:
        raise ValueError(f"Unsupported DSpine {name}: {arr.item()}.")


def _require_zero(data: WeightData, name: str) -> None:
    """Refuses a terminal projection the served graph does not run."""
    arr = _host_values(data)
    if arr.any():
        raise ValueError(
            f"Unsupported DSpine {name}: a terminal-disabled checkpoint must"
            " store it as zeros."
        )


def configure_dspine_draft(
    context: ModelLoadContext, state_dict: Mapping[str, WeightData]
) -> DSpineModuleConfig:
    """Checks the raw checkpoint and finalizes the draft module config.

    Args:
        context: Draft checkpoint, resolved length, and planned cache leaf.
        state_dict: Adapted weights, which omit the checked tensors.

    Raises:
        ValueError: If the draft is absent or unresolved in length, the
            cache leaf is not a single KV leaf, the draft spans multiple
            devices, its checkpoint violates the version or terminal
            projection contract, or its checkpoint omits a checked tensor.
    """
    del state_dict
    draft_model = context.pipeline_config.draft_model
    if draft_model is None or draft_model.max_length is None:
        raise ValueError("The drafter requires a draft model with a length.")
    kv_params = context.kv_params
    if not isinstance(kv_params, KVCacheParams):
        raise ValueError("The drafter requires a single-leaf KV cache.")
    if len(kv_params.devices) != 1:
        raise ValueError("The drafter requires exactly one device.")
    dspine = parse_dspine_config(draft_model.huggingface_config)
    checked = _checked_weights(context)
    # A header-only run has no values to check and compiles the same graph.
    if not draft_model.header_only_weights:
        for name in _VERSION_SCALARS:
            _require_one(checked[name], name)
        _require_zero(checked[_TERMINAL_WEIGHT], _TERMINAL_WEIGHT)
    return DSpineModuleConfig(
        dspine=dspine, kv_params=kv_params, max_seq_len=draft_model.max_length
    )


def _accepts_target(target: SupportedArchitecture) -> bool:
    return target.modules.get(GraphRole.DECODER) is Qwen3_5Decoder


def _drafter_export(
    context: ModelLoadContext, config: DSpineModuleConfig
) -> DrafterExport:
    """Records the draft checkpoint a built graph baked in, for the sidecar."""
    draft_model = context.pipeline_config.draft_model
    if draft_model is None:
        raise ValueError("The drafter requires a draft model checkpoint.")
    paths = draft_model.resolved_weight_paths()
    if not paths:
        raise ValueError(
            "The drafter checkpoint resolves no weight files to record."
        )
    speculative = context.pipeline_config.speculative
    if speculative is None:
        raise ValueError("The drafter exports only beside a speculative graph.")
    return DrafterExport(
        directory=paths[0].parent,
        target_layer_ids=list(config.target_layer_ids),
        num_speculative_tokens=speculative.draft_width,
        spec_block_size=config.block_size,
    )


dspine_draft_registration = DraftRegistration[DSpineDraft, DSpineModuleConfig](
    pairs_with=_accepts_target,
    method="dspine",
    configure=configure_dspine_draft,
    create_config_aware_proposer=dspine_proposer,
    shared_modules=("embed_tokens", "lm_head"),
    drafter_export=_drafter_export,
    export_requires_checkpoint_width=True,
    registered_only=True,
    state_pool_dtype=DType.float32,
    separate_checkpoint_drafter=True,
)
