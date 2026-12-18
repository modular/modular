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
"""Tests for when the Gemma4 ModuleV3 attention emits declarative KV ops."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from max.driver import Device
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache import KVCacheQuantizationConfig, MHAKVCacheParams
from max.pipelines.architectures.gemma4_modulev3.layers.attention import (
    _uses_declarative_kv_ops,
)


def _device(api: str) -> MagicMock:
    """Returns a stand-in device, since no host has a device of every API."""
    device = MagicMock(spec=Device)
    device.api = api
    return device


def _kv_params(dtype: DType) -> MHAKVCacheParams:
    return MHAKVCacheParams(
        dtype=dtype,
        devices=[DeviceRef.GPU()],
        n_kv_heads=2,
        head_dim=128,
        num_layers=1,
        page_size=128,
        kvcache_quant_config=KVCacheQuantizationConfig(
            scale_dtype=DType.float16, quantization_granularity=128
        )
        if dtype == DType.int8
        else None,
    )


@pytest.mark.parametrize(
    ("apis", "activation_dtype", "kv_dtype", "expected"),
    [
        pytest.param(["qaic"], DType.float16, DType.float16, True, id="qaic"),
        pytest.param(
            ["qaic"] * 4, DType.float16, DType.float16, True, id="qaic-4dev"
        ),
        pytest.param(["cuda"], DType.float16, DType.float16, False, id="cuda"),
        pytest.param(
            ["qaic", "cpu"],
            DType.float16,
            DType.float16,
            False,
            id="mixed-mesh",
        ),
        pytest.param(
            ["qaic"],
            DType.bfloat16,
            DType.float16,
            False,
            id="bf16-activations",
        ),
        pytest.param(
            ["qaic"], DType.float16, DType.int8, False, id="int8-cache"
        ),
    ],
)
def test_uses_declarative_kv_ops(
    apis: list[str],
    activation_dtype: DType,
    kv_dtype: DType,
    expected: bool,
) -> None:
    devices = [_device(api) for api in apis]
    assert (
        _uses_declarative_kv_ops(
            devices, activation_dtype, _kv_params(kv_dtype)
        )
        is expected
    )
