# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""The stock MLA cache resolves its decode key on a Dragonfly device.

The Dragonfly MLA kernels read no dispatch record,
so the key is one partition at the step's own batch size and query width.
"""

from __future__ import annotations

import pytest
from max.driver import accelerator_count
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache import (
    KVCacheQuantizationConfig,
    MLAAttnKey,
    MLAKVCacheParams,
)


def _params(dtype: DType, head_dim: int) -> MLAKVCacheParams:
    quant = None
    if dtype == DType.int8:
        quant = KVCacheQuantizationConfig(
            scale_dtype=DType.float16, quantization_granularity=head_dim
        )
    return MLAKVCacheParams(
        dtype=dtype,
        head_dim=head_dim,
        num_layers=1,
        devices=[DeviceRef.GPU(0)],
        page_size=128,
        num_q_heads=16,
        kvcache_quant_config=quant,
    )


@pytest.mark.parametrize(
    ("dtype", "head_dim"), [(DType.float16, 576), (DType.int8, 128)]
)
@pytest.mark.parametrize(
    ("batch_size", "max_prompt_length", "max_cache_valid_length"),
    [(1, 1, 8), (4, 2, 4096), (32, 1, 16384)],
)
def test_resolve_attn_key(
    dtype: DType,
    head_dim: int,
    batch_size: int,
    max_prompt_length: int,
    max_cache_valid_length: int,
) -> None:
    if accelerator_count() < 1:
        pytest.fail("requires a Dragonfly device", pytrace=False)

    key = _params(dtype, head_dim).resolve_attn_key(
        batch_size, max_prompt_length, max_cache_valid_length
    )
    assert key == MLAAttnKey(
        batch_size=batch_size,
        max_prompt_length=max_prompt_length,
        num_partitions=1,
    )
