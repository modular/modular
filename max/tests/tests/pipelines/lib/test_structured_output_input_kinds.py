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
"""The structured-output wait payload declares how a device graph reads it.

A device graph keys an immutable host tensor on its bytes. The wait op reads
``wait_payload`` on the host while the graph records, so it declares as a
tensor.
"""

from __future__ import annotations

from max.dtype import DType
from max.graph import BufferType, DeviceRef, TensorType
from max.nn.kv_cache import MHAKVCacheParams
from max.pipelines.speculative.spec_input_types import (
    SpecDecodeInputTypeSpec,
    declared_spec_decode_inputs,
    spec_decode_input_tree,
)

CPU = DeviceRef.CPU()


def test_the_payload_is_a_host_tensor() -> None:
    spec = SpecDecodeInputTypeSpec(
        devices=[CPU],
        distributed=False,
        enable_structured_output=True,
        num_draft_positions=3,
    )
    kv_params = MHAKVCacheParams(
        dtype=DType.bfloat16,
        head_dim=64,
        num_layers=2,
        devices=[CPU],
        n_kv_heads=8,
    )
    named = spec_decode_input_tree(
        spec, declared_spec_decode_inputs(spec, kv_params=kv_params)
    )
    bitmask = named["bitmask"]
    pinned = bitmask["pinned_bitmask"]
    payload = bitmask["wait_payload"]
    assert isinstance(pinned, TensorType) and pinned.device == CPU
    assert isinstance(payload, TensorType) and payload.device == CPU
    assert isinstance(bitmask["device_bitmask_scratch"], BufferType)
