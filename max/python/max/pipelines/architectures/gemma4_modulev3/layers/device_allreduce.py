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

"""The tensor-parallel all-reduce of a Gemma4 block."""

from __future__ import annotations

import math

from max import functional as F
from max.dtype import DType
from max.graph import DeviceRef, StaticDim, TensorType
from max.nn._graph_group import CollectiveRegions
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, Partial

_DEVICE_ALLREDUCE_MAX_BYTES = 1 << 17
"""The largest payload ``dragonfly.allreduce.sum`` takes, which is the
kernel's own limit."""


def _runs_per_device(x: Tensor) -> bool:
    """Returns whether a per-device ``dragonfly.allreduce.sum`` can sum ``x``.

    That needs a float16 or bfloat16 partial sum on one mesh axis of QAIC
    devices, with a static shape of at most the kernel's limit.
    """
    if x.placements != (Partial(),):
        return False
    if not all(device.api == "qaic" for device in x.mesh.devices):
        return False
    if x.dtype not in (DType.float16, DType.bfloat16):
        return False
    shape = x.local_shards[0].shape
    if not all(isinstance(dim, StaticDim) for dim in shape):
        return False
    nbytes = math.prod(int(dim) for dim in shape) * x.dtype.size_in_bytes
    return 0 < nbytes <= _DEVICE_ALLREDUCE_MAX_BYTES


def replicated(
    x: Tensor, collective_regions: CollectiveRegions[Tensor] | None = None
) -> Tensor:
    """Sums the devices' partial results, leaving each device the sum.

    Args:
        x: The tensor to reduce, a partial sum under tensor parallelism.
        collective_regions: The collective group's DATA, SIGNAL and TCM
            regions, one buffer per device each. Defaults to ``None``, for a
            graph that takes none.

    Returns:
        ``x`` replicated on every device of its mesh.
    """
    mapping = DeviceMapping.replicated(x.mesh)
    # TODO(GEX-4723): Remove when the shared all-reduce runs per device on
    # QAIC without region inputs.
    if collective_regions is None or not _runs_per_device(x):
        return F.transfer_to(x, mapping)
    # A QAIC launch reads only the memory of its own buffer operands, so each
    # device's op takes that device's regions.
    sums = [
        F.inplace_custom(
            "dragonfly.allreduce.sum",
            device=shard.device,
            values=[
                shard,
                data.__buffervalue__(),
                signal.__buffervalue__(),
                tcm.__buffervalue__(),
            ],
            out_types=[
                TensorType(
                    shard.dtype,
                    shard.shape,
                    device=DeviceRef.from_device(shard.device),
                )
            ],
        )[0]
        for shard, data, signal, tcm in zip(
            x.local_shards,
            collective_regions["data"],
            collective_regions["signal"],
            collective_regions["tcm"],
            strict=True,
        )
    ]
    return Tensor.from_shard_values(sums, mapping)
