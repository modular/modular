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
"""Checkpoint-backed module fixtures for block and selection parity."""

from collections.abc import Mapping

import torch
from fixture import config as reference_config
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache import MHAKVCacheParams
from max.pipelines.architectures.dspine_modulev3.dspine import (
    DSpineBridge,
    DSpineDraft,
)
from max.pipelines.architectures.dspine_modulev3.model_config import (
    DSpineConfig,
    DSpineModuleConfig,
)
from max.tensor import Tensor, default_device


def module_config(
    dspine: DSpineConfig | None = None, *, device: DeviceRef | None = None
) -> DSpineModuleConfig:
    """Builds the single-device config shared by the parity tests.

    Args:
        dspine: Draft geometry, defaulting to the backbone fixture.
        device: Cache location, defaulting to the CPU.
    """
    if dspine is None:
        ref = reference_config()
        dspine = DSpineConfig(
            hidden_size=ref.hidden_size,
            num_hidden_layers=ref.num_hidden_layers,
            intermediate_size=ref.intermediate_size,
            num_attention_heads=ref.num_attention_heads,
            num_key_value_heads=ref.num_key_value_heads,
            head_dim=ref.head_dim,
            vocab_size=ref.vocab_size,
            rms_norm_eps=ref.rms_norm_eps,
            rope_theta=ref.rope_theta,
            max_position_embeddings=ref.max_position_embeddings,
            block_size=ref.block_size,
            mask_token_id=ref.mask_token_id,
            target_layer_ids=ref.target_layer_ids,
            num_target_layers=ref.num_target_layers,
            code_size=ref.bridge_code_size,
            rank=ref.bridge_rank,
            bridge_eps=ref.bridge_eps,
            feature_layers=ref.feature_layers,
            head_topk=ref.head_topk,
            sliding_window=ref.sliding_window,
        )
    return DSpineModuleConfig(
        dspine=dspine,
        kv_params=MHAKVCacheParams(
            dtype=DType.bfloat16,
            n_kv_heads=dspine.num_key_value_heads,
            head_dim=dspine.head_dim,
            num_layers=dspine.num_hidden_layers,
            devices=[device or DeviceRef.CPU()],
            window_size=dspine.sliding_window,
        ),
        max_seq_len=dspine.max_position_embeddings,
    )


def bridge_module(
    sd: Mapping[str, torch.Tensor], config: DSpineModuleConfig | None = None
) -> DSpineBridge:
    """Loads the bridge tensors from a fixture checkpoint on the CPU.

    Args:
        sd: Full or bridge-only checkpoint with prefixed tensor names.
        config: Module geometry, defaulting to the backbone fixture.
    """
    prefix = "selected_prefix_bridge."
    with F.lazy(), default_device(CPU()):
        bridge = DSpineBridge(config or module_config())
        bridge.load_state_dict(
            {
                name.removeprefix(prefix): Tensor.from_dlpack(value)
                for name, value in sd.items()
                if name.startswith(prefix)
            }
        )
    return bridge


def draft_module(
    sd: Mapping[str, torch.Tensor], config: DSpineModuleConfig | None = None
) -> DSpineDraft:
    """Loads a fixture checkpoint and any supplied target slots on the CPU.

    Args:
        sd: Fixture state dict with optional embedding and head weights.
        config: Module geometry, defaulting to the backbone fixture.
    """
    with F.lazy(), default_device(CPU()):
        draft = DSpineDraft(config or module_config())
        state = {name: Tensor.from_dlpack(value) for name, value in sd.items()}
        state.setdefault("embed_tokens.weight", draft.embed_tokens.weight)
        state.setdefault("lm_head.weight", draft.lm_head.weight)
        draft.load_state_dict(state)
    return draft
