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
"""Tests the verify ring lengths a speculative cache declares."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, NonCallableMock

import pytest
from max.dtype import DType
from max.nn.kv_cache import (
    MultiKVCacheParams,
    RecurrentStateParams,
    RecurrentStateRegion,
)
from max.pipelines.architectures.qwen3_5_modulev3.model_config import (
    Qwen3_5Config,
)
from max.pipelines.architectures.qwen3_5_modulev3.state_cache import (
    RING_LEAF_ID,
    STATE_CACHE_KEY,
    linear_state_regions,
    ring_len_for_window,
)
from max.pipelines.lib import PipelineConfig
from max.pipelines.speculative import SpeculativeConfig

NUM_DRAFTS = 8


@pytest.mark.parametrize(
    ("window", "ring_len"),
    [(2, 2), (3, 4), (4, 4), (5, 8), (8, 8), (9, 16), (16, 16)],
)
def test_the_verify_window_rounds_up_to_a_compiled_ring(
    window: int, ring_len: int
) -> None:
    assert ring_len_for_window(window) == ring_len


def test_a_window_past_the_longest_ring_is_refused() -> None:
    with pytest.raises(ValueError, match="longer than any"):
        ring_len_for_window(17)


@pytest.mark.parametrize("num_drafts", [1, 3, 7, 15])
@pytest.mark.parametrize("num_devices", [1, 2])
def test_the_ring_page_divides_the_live_page_lcm(
    num_drafts: int, num_devices: int
) -> None:
    ring_len = ring_len_for_window(1 + num_drafts)
    *live, ring = linear_state_regions(
        num_linear_layers=48,
        key_head_dim=128,
        num_key_heads=16,
        value_head_dim=128,
        num_value_heads=48,
        conv_kernel_dim=4,
        dtype=DType.bfloat16,
        num_devices=num_devices,
        ring_len=ring_len,
    )
    assert ring.leaf_id == RING_LEAF_ID and ring.scratch
    assert ring.row_shape == (16 // num_devices, ring_len, 640)
    live_lcm = math.lcm(*(region.bytes_per_page for region in live))
    assert live_lcm % ring.bytes_per_page == 0


def test_a_speculative_cache_holds_the_ring() -> None:
    speculative = SpeculativeConfig(
        speculative_method="mtp", num_speculative_tokens=NUM_DRAFTS
    )
    with_spec = NonCallableMock(spec=PipelineConfig, speculative=speculative)
    without = NonCallableMock(spec=PipelineConfig, speculative=None)
    assert Qwen3_5Config._verify_ring_len(with_spec) == 16
    assert Qwen3_5Config._verify_ring_len(without) == 0
    # The cache the model builds must carry the ring the length implies:
    # the argument construct_kv_params passes is the only link from
    # _verify_ring_len to the state regions, so pin it end to end.
    text_config = SimpleNamespace(
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        head_dim=128,
        num_key_value_heads=4,
        linear_key_head_dim=128,
        linear_num_key_heads=16,
        linear_value_head_dim=128,
        linear_num_value_heads=48,
        linear_conv_kernel_dim=4,
        dtype=None,
        torch_dtype=None,
    )
    huggingface_config = SimpleNamespace(text_config=text_config)
    kv_cache_config = MagicMock()
    kv_cache_config.state_pool_dtype = None
    kv_cache_config.kv_cache_page_size = 16
    attn = kv_cache_config.to_params.return_value
    attn.page_size = 16
    attn.data_parallel_degree = 1
    attn.devices = [MagicMock()]

    def state_regions_of(
        spec: SpeculativeConfig | None,
    ) -> tuple[RecurrentStateRegion, ...]:
        pipeline_config = MagicMock(spec=PipelineConfig)
        pipeline_config.speculative = spec
        pipeline_config.model.data_parallel_degree = 1
        cache = Qwen3_5Config.construct_kv_params(
            huggingface_config=huggingface_config,
            pipeline_config=pipeline_config,
            devices=attn.devices,
            kv_cache_config=kv_cache_config,
            cache_dtype=DType.bfloat16,
        )
        assert isinstance(cache, MultiKVCacheParams)
        return cache.child(STATE_CACHE_KEY, RecurrentStateParams).regions

    with_ring = state_regions_of(speculative)
    ring = [r for r in with_ring if r.leaf_id == RING_LEAF_ID]
    assert len(ring) == 1
    assert ring[0].row_shape[1] == 16
    assert all(r.leaf_id != RING_LEAF_ID for r in state_regions_of(None))
