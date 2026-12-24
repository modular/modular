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
# The corrected launch for `footgun.mojo` (via `host_args=`).
# See max/docs/internal/max-serve/device-passable-closures.md.

from layout import TileTensor, row_major
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.testing import assert_equal

comptime N = 8


# The only kernel. `CbType` is deliberately not `DevicePassable`: this kernel is
# compiled over the host callable, and `host_args=` delivers exactly that.
def read_host_closure[
    CbType: ImplicitlyCopyable & RegisterPassable & def(Int) -> Float32
](dst: MutPointer[Float32, MutUnsafeUntrackedOrigin], n: Int32, cb: CbType):
    var i = global_idx.x
    if i >= Int(n):
        return
    dst.unsafe_offset(i)[] = cb(i)


def check(label: String, buf: DeviceBuffer[.float32]) raises:
    with buf.map_to_host() as h:
        for i in range(N):
            assert_equal(h[i], Float32(i))
    print(label, ": OK")


def make_source(ctx: DeviceContext) raises -> DeviceBuffer[.float32]:
    var src_buf = ctx.enqueue_create_buffer[.float32](N)
    with src_buf.map_to_host() as h:
        for i in range(N):
            h[i] = Float32(i)
    return src_buf


def corrected_not_rewrite_when_should(ctx: DeviceContext) raises:
    var src_buf = make_source(ctx)
    var out = ctx.enqueue_create_buffer[.float32](N)
    out.enqueue_fill(Float32(-1))

    # `unsafe_ptr()` is already the device address, so the capture needs no
    # rewrite. `device_ptr()` would hand the GPU a host handle.
    var tile = TileTensor(src_buf.unsafe_ptr(), row_major[N]())

    def read_fn(i: Int) {var tile} -> Float32:
        return tile[i][0]

    ctx.enqueue_function[read_host_closure[type_of(read_fn)]](
        out,
        Int32(N),
        host_args=(read_fn,),
        grid_dim=1,
        block_dim=N,
    )
    check("not_rewrite_when_should", out)
    _ = src_buf


def main() raises:
    with DeviceContext() as ctx:
        corrected_not_rewrite_when_should(ctx)
