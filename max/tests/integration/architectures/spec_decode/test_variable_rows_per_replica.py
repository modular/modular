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
"""The data-parallel verify rows a vocab-sharded head joins, staged on CPU.

A data-parallel verify that scores with a vocab-sharded head needs the whole
batch on every device, as DeepSeek-V3.2's does. Each replica builds its rows
in its local frame, gathers from its own hidden rows, and
``gather_replica_rows`` joins them.
"""

from __future__ import annotations

from typing import Any

from max import functional as F
from max.driver import (
    CPU,
    Accelerator,
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)
from max.dtype import DType
from max.nn.common_layers.lm_head import gather_replica_rows
from max.pipelines.speculative.draft_prefix import verify_rows
from max.tensor import Tensor, compilation
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    Replicated,
    Sharded,
    TensorLayout,
)

_DP = 2


def _joined_rows(with_lengths: bool) -> dict[str, Any]:
    set_virtual_device_api("cuda")
    set_virtual_device_target_arch("sm_100a")
    set_virtual_device_count(_DP)
    devices = tuple(Accelerator(i) for i in range(_DP))
    mesh = DeviceMesh(devices, (_DP,), ("dp",))
    replica_rows = DeviceMapping(mesh, (Sharded(0),))
    seen: dict[str, Any] = {}

    def gather(
        h: Tensor,
        input_row_offsets: Tensor,
        verify_lengths: Tensor,
        data_parallel_splits: Tensor,
        return_n_logits: Tensor,
    ) -> Tensor:
        frames = verify_rows(
            input_row_offsets,
            return_n_logits,
            lengths=verify_lengths if with_lengths else None,
            splits=data_parallel_splits,
            degree=_DP,
            mesh=mesh,
            # The driver's replica gathers built one range and broadcast it.
            broadcast_range=True,
        )
        own = Tensor.from_shard_values(
            [
                F.gather(shard, frame, axis=0)
                for shard, frame in zip(
                    h.local_shards, frames.local_shards, strict=True
                )
            ],
            h.mapping,
        )
        rows = gather_replica_rows(own)
        seen["rows"] = rows.mapping
        return rows

    staged = compilation.stage(gather, signal_devices=devices)(
        TensorLayout(DType.bfloat16, ["rows", 8], replica_rows),
        TensorLayout(DType.uint32, ["offsets_len"], devices[0]),
        TensorLayout(DType.int32, ["requests"], devices[0]),
        TensorLayout(DType.int64, [_DP + 1], CPU()),
        TensorLayout(DType.int64, [1], CPU()),
    )
    assert staged is not None
    return seen


def test_each_replicas_trailing_rows_join_the_whole_batch() -> None:
    seen = _joined_rows(with_lengths=False)
    assert all(isinstance(p, Replicated) for p in seen["rows"].placements)


def test_each_replicas_prefix_rows_join_the_whole_batch() -> None:
    seen = _joined_rows(with_lengths=True)
    assert all(isinstance(p, Replicated) for p in seen["rows"].placements)
