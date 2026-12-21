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
"""Launches one kernel with four grid and block shapes and checks every
work-item's indices on the host.

The driver passes all three dimensions to `clEnqueueNDRangeKernel`, with
`global = grid * block` and `local = block`. The shapes cover 1D, 2D and 3D
launches, a prime grid size, a block that is not square, and block sizes that
are odd and not powers of two. Every block has at most 1024 work-items, the
B580's limit; the Intel CPU allows 8192 and PoCL 4096.

Each work-item computes its global coordinates `g = block_idx * block_dim +
thread_idx` and the global extents `N = grid_dim * block_dim`, then writes at
its linear index `p = gz * Nx * Ny + gy * Nx + gx`:

- `pos[p] = p`
- `blk[p]` = its linear block index
- `thr[p]` = its linear thread index in the block

The host knows each shape, so it checks without trusting the device:

1. Every slot `i < T`, where `T` is the work-item count, holds `pos[i] == i`,
   and the guard slots after `T` still hold -1. Given that the launch has `T`
   work-items and each writes one slot, all `T` slots being written makes the
   map from work-item to slot a bijection: no work-item is missed and no two
   share a slot.
2. For each `i`, the host decodes `gx = i mod Nx`, `gy = (i div Nx) mod Ny` and
   `gz = i div (Nx * Ny)`, splits each into a block and a thread coordinate
   (`b = g div block`, `t = g mod block`), and checks `blk[i]` and `thr[i]`. A
   wrong `grid_dim` or `block_dim` moves `p`; a wrong `block_idx` or
   `thread_idx` breaks `g = b * block + t`.
"""

from std.sys import has_accelerator
from std.testing import assert_equal

from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext

comptime _I32Ptr = Pointer[Int32, MutUnsafeUntrackedOrigin]

comptime _GUARD = 32


def shape_kernel(pos: _I32Ptr, blk: _I32Ptr, thr: _I32Ptr):
    var nx = grid_dim.x * block_dim.x
    var ny = grid_dim.y * block_dim.y
    var gx = block_idx.x * block_dim.x + thread_idx.x
    var gy = block_idx.y * block_dim.y + thread_idx.y
    var gz = block_idx.z * block_dim.z + thread_idx.z
    var p = gz * (nx * ny) + gy * nx + gx
    pos.unsafe_offset(p)[] = Int32(p)
    blk.unsafe_offset(p)[] = Int32(
        block_idx.z * (grid_dim.x * grid_dim.y)
        + block_idx.y * grid_dim.x
        + block_idx.x
    )
    thr.unsafe_offset(p)[] = Int32(
        thread_idx.z * (block_dim.x * block_dim.y)
        + thread_idx.y * block_dim.x
        + thread_idx.x
    )


@fieldwise_init
struct _Shape(Copyable, Writable):
    var gx: Int
    var gy: Int
    var gz: Int
    var bx: Int
    var by: Int
    var bz: Int

    def blocks(self) -> Int:
        return self.gx * self.gy * self.gz

    def threads_per_block(self) -> Int:
        return self.bx * self.by * self.bz

    def total(self) -> Int:
        return self.blocks() * self.threads_per_block()

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "grid=(",
            self.gx,
            ",",
            self.gy,
            ",",
            self.gz,
            ") block=(",
            self.bx,
            ",",
            self.by,
            ",",
            self.bz,
            ") total=",
            self.total(),
        )


def _run(ctx: DeviceContext, index: Int, shape: _Shape) raises:
    var total = shape.total()
    var size = total + _GUARD
    var pos = ctx.enqueue_create_buffer[DType.int32](size)
    var blk = ctx.enqueue_create_buffer[DType.int32](size)
    var thr = ctx.enqueue_create_buffer[DType.int32](size)
    pos.enqueue_fill(-1)
    blk.enqueue_fill(-1)
    thr.enqueue_fill(-1)

    var compiled = ctx.compile_function[shape_kernel]()
    ctx.enqueue_function(
        compiled,
        pos,
        blk,
        thr,
        grid_dim=(shape.gx, shape.gy, shape.gz),
        block_dim=(shape.bx, shape.by, shape.bz),
    )

    var nx = shape.gx * shape.bx
    var ny = shape.gy * shape.by
    var label = String("shape ", index, " ", shape)
    with pos.map_to_host() as pos_host:
        with blk.map_to_host() as blk_host:
            with thr.map_to_host() as thr_host:
                for i in range(total):
                    # 1. Every work-item wrote exactly its own slot.
                    assert_equal(
                        pos_host[i], Int32(i), String(label, " pos ", i)
                    )

                    # 2. The slot's coordinates give its block and thread indices.
                    var gx = i % nx
                    var gy = (i // nx) % ny
                    var gz = i // (nx * ny)
                    var bx = gx // shape.bx
                    var by = gy // shape.by
                    var bz = gz // shape.bz
                    var tx = gx % shape.bx
                    var ty = gy % shape.by
                    var tz = gz % shape.bz
                    var block = bz * (shape.gx * shape.gy) + by * shape.gx + bx
                    var thread = tz * (shape.bx * shape.by) + ty * shape.bx + tx
                    assert_equal(
                        blk_host[i], Int32(block), String(label, " blk ", i)
                    )
                    assert_equal(
                        thr_host[i], Int32(thread), String(label, " thr ", i)
                    )

                # No work-item computed an index past the launch.
                for i in range(total, size):
                    assert_equal(
                        pos_host[i], Int32(-1), String(label, " guard ", i)
                    )
                    assert_equal(
                        blk_host[i], Int32(-1), String(label, " guard ", i)
                    )
                    assert_equal(
                        thr_host[i], Int32(-1), String(label, " guard ", i)
                    )

    print(label, "ok")


def main() raises:
    comptime if not has_accelerator():
        # The BUILD file makes this incompatible outside
        # `--config=opencl-<dev>`, which supplies the accelerator name.
        raise Error(
            "no accelerator at compile time -- the copts toolchain did not"
            " supply --target-accelerator. Build with"
            " --config=opencl-<dev>."
        )
    else:
        var num_devices = DeviceContext.number_of_devices(api="opencl")
        print("Total available devices:", num_devices)
        if num_devices < 1:
            raise Error("no OpenCL device visible")

        var shapes: List[_Shape] = [
            # 1D, a prime grid size.
            _Shape(37, 1, 1, 64, 1, 1),
            # 2D, a block that is not square.
            _Shape(5, 3, 1, 16, 8, 1),
            # 3D in both the grid and the block.
            _Shape(2, 3, 4, 4, 4, 4),
            # 3D, block sizes that are odd and not powers of two.
            _Shape(4, 1, 2, 3, 5, 7),
        ]
        var ctx = DeviceContext()
        for i in range(len(shapes)):
            _run(ctx, i + 1, shapes[i])
