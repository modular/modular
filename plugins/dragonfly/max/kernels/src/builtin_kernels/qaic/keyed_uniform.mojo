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

"""
Dragonfly overlay of `sampler.keyed_uniform`.

Generates one float32 uniform sample for each uint64 seed.
Each seed initializes its own random-number generator. Results are
written in seed order. If `n` is zero, kernel is not launched.
"""

from .declarative import LaunchConfig
from qaic_max.sync import sync_threads
from qaic_max.target import (
    dma_thread_id,
    npu_core_idx,
    npu_thread_idx,
    num_hvx_threads,
)
from qaic_max.vtcm import VTCMAllocator
from std.collections import Array
from std.math import ceildiv, max, min
from std.random import Random
from std.sys import size_of

from ._device import DRAGONFLY
from .utils import DMAOps, DoubleBufferState, DRAGONFLY_NUM_CORES

import extensibility
from extensibility import (
    Input,
    Output,
    Tensor,
    TileTensorable,
    Workspace,
)

comptime _NUM_COMPUTE_THREADS: Int = num_hvx_threads()
comptime _dma_thread = UInt32(dma_thread_id())

comptime _tile_bytes = 64 * 1024
"""Bytes in each of a core's two VTCM tiles."""


def keyed_uniform_value(seed: UInt64) -> Float32:
    var rng = Random(seed=seed)
    return rng.step_uniform()[0]


@inline(.always)
def _submit_seed_tile(
    input: ImmPointer[UInt64, _],
    dst: MutPointer[UInt64, _],
    core_start: Int,
    data_len: Int,
    step: Int,
) -> UInt32:
    comptime tile = _tile_bytes // size_of[UInt64]()
    var tile_start = step * tile
    var count = min(tile, data_len - tile_start)
    var size = count * size_of[UInt64]()
    # SAFETY: the tile is inside this core's input range, and `dst` holds
    # `tile` elements.
    var src = input.unsafe_offset(core_start + tile_start)
    return DMAOps.submit_linear_copy(
        _dma_thread,
        src.unsafe_bitcast[UInt8](),
        size,
        dst.unsafe_bitcast[UInt8](),
        0,
    )


@inline(.never)
def keyed_uniform_kernel(
    input: ImmPointer[UInt64, ImmUnsafeUntrackedOrigin],
    output: MutPointer[Scalar[.float32], MutUnsafeUntrackedOrigin],
    n: Int,
    active_cores: Int,
):
    var core = npu_core_idx()
    var thread_id = UInt32(npu_thread_idx())
    var core_start = n * core // active_cores
    var core_end = n * (core + 1) // active_cores
    var data_len = core_end - core_start

    comptime tile = _tile_bytes // size_of[UInt64]()
    var num_tiles = ceildiv(data_len, tile)

    var vtcm = VTCMAllocator[UInt64]()
    var buf0 = vtcm.alloc(tile).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var buf1 = vtcm.alloc(tile).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var handles = Array[UInt32, 2](fill=0)
    var buf = DoubleBufferState()

    if thread_id == _dma_thread:
        handles[buf.curr] = _submit_seed_tile(
            input, buf0, core_start, data_len, 0
        )

    for tile_idx in range(num_tiles):
        var cur_buf = buf0 if buf.curr == 0 else buf1
        var next_buf = buf0 if buf.next == 0 else buf1

        if thread_id == _dma_thread:
            if tile_idx + 1 < num_tiles:
                handles[buf.next] = _submit_seed_tile(
                    input, next_buf, core_start, data_len, tile_idx + 1
                )
            _ = DMAOps.wait(handles[buf.curr])

        sync_threads(thread_id)

        if thread_id < UInt32(_NUM_COMPUTE_THREADS):
            var tile_count = min(tile, data_len - tile_idx * tile)
            for j in range(Int(thread_id), tile_count, _NUM_COMPUTE_THREADS):
                var seed = cur_buf.unsafe_load(j)
                var value = keyed_uniform_value(seed)
                var output_idx = core_start + tile_idx * tile + j
                # SAFETY: `j < tile_count`, so `output_idx` is within this
                # core's assigned output range.
                output.unsafe_offset(output_idx).unsafe_store(value)

        sync_threads(thread_id)
        buf.toggle()


@extensibility.register("sampler.keyed_uniform", DRAGONFLY)
struct QaicKeyedUniform:
    @staticmethod
    def workspace_size(seed: Some[Tensor]) -> Int:
        """A zero-byte workspace has a null address, which the launch rejects.

        Returning 0 for an empty input would make the launch itself fail,
        instead of letting `execute_device` run it as a no-op.
        """
        return 1

    @staticmethod
    def execute_configuration(
        output: Some[Tensor],
        seed: Some[Tensor],
    ) -> LaunchConfig:
        var n = Int(seed.shape()[0].value())
        return LaunchConfig(num_cores=min(DRAGONFLY_NUM_CORES, max(1, n)))

    @staticmethod
    def execute_device[
        _trace_name: StaticString
    ](
        output: Some[Output & TileTensorable],
        seed: Some[Input & TileTensorable],
        workspace: Some[Workspace],
    ):
        comptime assert conforms_to(type_of(seed), TileTensorable)
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert type_of(seed).rank == 1
        comptime assert type_of(output).rank == 1
        comptime assert type_of(seed).dtype == DType.uint64
        comptime assert type_of(output).dtype == DType.float32

        var n = Int(seed.shape()[0].value())
        if n == 0:
            return

        var active_cores = min(DRAGONFLY_NUM_CORES, max(1, n))
        assert (
            Int(npu_core_idx()) < active_cores
        ), "QaicKeyedUniform.execute_device ran on a core outside its config"
        var input_tile = (
            seed.to_tile_tensor[.uint64]()
            .unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        var output_tile = (
            output.to_tile_tensor[.float32]()
            .unsafe_ptr()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        keyed_uniform_kernel(input_tile, output_tile, n, active_cores)
