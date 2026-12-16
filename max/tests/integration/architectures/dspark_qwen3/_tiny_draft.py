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
"""A tiny DSpark draft, built lazily as the draft registration builds one."""

from __future__ import annotations

from typing import Any

import numpy as np
from max import functional as F
from max.driver import CPU, Buffer, Device, float32_array_to_buffer
from max.dtype import DType
from max.graph import DeviceRef
from max.nn import Module
from max.nn.kv_cache import MHAKVCacheParams
from max.pipelines.architectures.dspark_qwen3.dspark_qwen3 import (
    DSparkQwen3,
    DSparkQwen3DraftConfig,
)
from max.tensor import default_device, default_dtype


def random_weights(
    module: Module[..., Any], seed: int, *, prefix: str = ""
) -> dict[str, Buffer]:
    """Builds small random host weights matching each parameter's dtype."""
    rng = np.random.default_rng(seed)
    cpu = CPU()
    return {
        f"{prefix}{name}": float32_array_to_buffer(
            rng.standard_normal([int(d) for d in param.shape], dtype=np.float32)
            * 0.05,
            dtype=param.dtype,
            device=cpu,
        )
        for name, param in module.parameters
    }


def draft_config(
    hidden_size: int, vocab_size: int, block_size: int
) -> DSparkQwen3DraftConfig:
    """A one-layer draft config small enough to run on the CPU.

    Args:
        hidden_size: The target's hidden size, which the draft shares.
        vocab_size: The target's vocabulary, which the draft's Markov head
            and the target's head share.
        block_size: The draft's block size; the block carries
            ``block_size - 1`` drafts.
    """
    return DSparkQwen3DraftConfig(
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=hidden_size // 2,
        rms_norm_eps=1e-6,
        vocab_size=vocab_size,
        rope_theta=10000.0,
        sliding_window=16,
        max_position_embeddings=64,
        block_size=block_size,
        mask_token_id=vocab_size - 1,
        target_layer_ids=(0, 1),
        markov_rank=2,
        sample_from_anchor=False,
        quantized=False,
    )


def tiny_draft(
    config: DSparkQwen3DraftConfig, device: Device | None = None
) -> DSparkQwen3:
    """Builds the draft module lazily, as the draft registration builds
    it: BF16 by default, one device.

    Args:
        config: The draft's hyperparameters.
        device: The device the draft runs on; the host by default.
    """
    device = device or CPU()
    device_ref = DeviceRef.from_device(device)
    kv_params = MHAKVCacheParams(
        dtype=DType.bfloat16,
        n_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        num_layers=config.num_hidden_layers,
        devices=[device_ref],
    )
    with F.lazy(), default_device(device), default_dtype(DType.bfloat16):
        return DSparkQwen3(
            config,
            kv_params,
            num_devices=1,
            max_seq_len=4096,
            device=device,
        )
