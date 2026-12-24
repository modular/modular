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
"""An MHA cache's dispatch descriptor carries what SM100 FA4's launch reads."""

from __future__ import annotations

from max._kv_cache_ops import ATTN_DISPATCH_UNSET, AttnKVDType
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache import MHAKVCacheParams


def _mha(
    *,
    num_q_heads: int | None = None,
    attention_mask_window: int | None = None,
    window_size: int | None = None,
) -> MHAKVCacheParams:
    return MHAKVCacheParams(
        dtype=DType.bfloat16,
        num_layers=2,
        n_kv_heads=8,
        head_dim=64,
        page_size=128,
        devices=[DeviceRef.CPU(), DeviceRef.CPU()],
        num_q_heads=num_q_heads,
        attention_mask_window=attention_mask_window,
        window_size=window_size,
    )


def test_the_descriptor_carries_the_query_heads_on_one_device() -> None:
    desc = _mha(num_q_heads=64).dispatch_desc
    assert (desc.num_q_heads, desc.num_kv_heads) == (32, 4)
    assert _mha().dispatch_desc.num_q_heads == ATTN_DISPATCH_UNSET
    # Fewer query heads than devices still records one a device, never 0.
    assert _mha(num_q_heads=1).dispatch_desc.num_q_heads == 1


def test_the_descriptor_window_is_the_mask_window() -> None:
    # The kernel shows the mask's window, which sizes its split, so it wins
    # over the storage window.
    both = _mha(attention_mask_window=2048, window_size=1024)
    assert both.dispatch_desc.window_size == 2048
    assert _mha(attention_mask_window=2048).dispatch_desc.window_size == 2048
    assert _mha(window_size=1024).dispatch_desc.window_size == 1024
    assert _mha().dispatch_desc.window_size == ATTN_DISPATCH_UNSET


def test_the_descriptor_carries_the_kv_dtype() -> None:
    assert _mha().dispatch_desc.kv_dtype == AttnKVDType.OTHER
    fp8 = MHAKVCacheParams(
        dtype=DType.float8_e4m3fn,
        num_layers=2,
        n_kv_heads=8,
        head_dim=64,
        page_size=128,
        devices=[DeviceRef.CPU()],
    )
    assert fp8.dispatch_desc.kv_dtype == AttnKVDType.FP8
