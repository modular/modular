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
"""The fused indexer key store is taken only where its op accepts the keys.

``indexer_k_norm_quant_store`` rejects, at graph build, anything but 128-wide
BF16 keys with one scale per key. The layer's gate must admit exactly those, so
a checkpoint with another head width or granularity keeps the unfused chain
instead of failing to stage.
"""

from __future__ import annotations

from max.dtype import DType
from max.pipelines.architectures.deepseekV3_2_modulev3.layers.indexer import (
    Indexer,
)


def _indexer(head_dim: int) -> Indexer:
    return Indexer(
        dim=256,
        index_n_heads=4,
        index_head_dim=head_dim,
        qk_rope_head_dim=0,
        index_topk=16,
        q_lora_rank=64,
        quant_config=None,
    )


def test_the_k31_geometry_takes_the_fused_store() -> None:
    assert _indexer(128)._fuses_norm_quant_store(DType.bfloat16, 128)


def test_a_256_wide_key_keeps_the_unfused_chain() -> None:
    # `head_dim == granularity` alone is not enough: the fused op takes only
    # 128-wide keys.
    assert not _indexer(256)._fuses_norm_quant_store(DType.bfloat16, 256)


def test_a_partial_granularity_keeps_the_unfused_chain() -> None:
    assert not _indexer(128)._fuses_norm_quant_store(DType.bfloat16, 64)


def test_a_non_bf16_key_keeps_the_unfused_chain() -> None:
    assert not _indexer(128)._fuses_norm_quant_store(DType.float32, 128)
