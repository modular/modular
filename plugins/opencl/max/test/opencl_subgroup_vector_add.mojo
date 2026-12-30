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
"""Runs a vector add on the OpenCL device in which one OpenCL sub-group
processes one `SIMD[float32, W]` vector, with `W` pinned at compile time.

Each element of the SIMD maps to one lane: lane `l` of sub-group `v` computes
element `l` of vector `v`. No work-item holds the whole vector. Lane 0 owns the
vector index and broadcasts it to the sub-group. The last block has idle
sub-groups, a guard vector after the data starts as -1, and lane 0 of each
sub-group records the sub-group size the runtime used, so the host checks the
pin was honoured. See plugins/opencl/docs/subgroups.md.
"""

from std.ffi import external_call
from std.math import ceildiv
from std.sys import has_accelerator
from std.sys.info import _accelerator_arch
from std.testing import assert_equal

from max.gpu import block_dim, block_idx
from max.gpu.host import DeviceContext

comptime _F32Ptr = Pointer[Float32, MutUnsafeUntrackedOrigin]
comptime _I32Ptr = Pointer[Int32, MutUnsafeUntrackedOrigin]

comptime _N = 1000
# Sub-groups per work-group, so a block is `_SUBGROUPS * W` work-items.
comptime _SUBGROUPS = 4


# TODO(opencl): these call the OpenCL C sub-group builtins directly.
# Move them behind a `lane_id` std hook and the MAX shuffle hooks once those
# exist for OpenCL; see docs/subgroups.md.
@always_inline
def _sub_group_local_id() -> UInt32:
    return external_call["_Z22get_sub_group_local_idv", UInt32]()


@always_inline
def _sub_group_id() -> UInt32:
    return external_call["_Z16get_sub_group_idv", UInt32]()


@always_inline
def _sub_group_size() -> UInt32:
    return external_call["_Z18get_sub_group_sizev", UInt32]()


@always_inline
def _sub_group_broadcast(value: UInt32, lane: UInt32) -> UInt32:
    # A collective: the OpenCL lowering marks it convergent.
    return external_call["_Z19sub_group_broadcastjj", UInt32](value, lane)


# TODO(opencl): `intel_reqd_sub_group_size` is the Intel-named LLVM key
# that the SPIR-V backend lowers to the core `OpExecutionMode SubgroupSize`.
# Replace it once Mojo has a vendor-neutral kernel attribute for it.
@__llvm_metadata(`llvm.intel_reqd_sub_group_size`=SIMDLength(W))
def subgroup_vadd[
    W: Int
](a: _F32Ptr, b: _F32Ptr, c: _F32Ptr, n_vecs: Int32, sizes: _I32Ptr):
    comptime Vec = SIMD[DType.float32, W]
    var lane = Int(_sub_group_local_id())
    # Every lane computes the same index; lane 0's copy is the one used. The
    # broadcast stays ahead of the guard so every lane reaches it.
    var v = _sub_group_broadcast(
        UInt32(block_idx.x * (block_dim.x // W)) + _sub_group_id(), 0
    )
    if Int(v) < Int(n_vecs):
        var a_vecs = a.unsafe_bitcast[Vec]()
        var b_vecs = b.unsafe_bitcast[Vec]()
        var c_vecs = c.unsafe_bitcast[Vec]()
        var x = a_vecs.unsafe_offset(v).unsafe_bitcast[Float32]()
        var y = b_vecs.unsafe_offset(v).unsafe_bitcast[Float32]()
        var z = c_vecs.unsafe_offset(v).unsafe_bitcast[Float32]()
        z.unsafe_offset(lane)[] = (
            x.unsafe_offset(lane)[] + y.unsafe_offset(lane)[]
        )
        if lane == 0:
            sizes.unsafe_offset(v)[] = Int32(_sub_group_size())


def _run[W: Int](ctx: DeviceContext) raises:
    var n_vecs = ceildiv(_N, W)
    var padded = n_vecs * W
    var a = ctx.enqueue_create_buffer[DType.float32](padded)
    var b = ctx.enqueue_create_buffer[DType.float32](padded)
    # One guard vector after the data catches a write past `n_vecs`.
    var c = ctx.enqueue_create_buffer[DType.float32](padded + W)
    var sizes = ctx.enqueue_create_buffer[DType.int32](n_vecs)
    with a.map_to_host() as a_host, b.map_to_host() as b_host:
        for i in range(padded):
            a_host[i] = Float32(i + 1)
            b_host[i] = Float32(2 * (i + 1))
    c.enqueue_fill(-1.0)
    sizes.enqueue_fill(-1)

    var compiled = ctx.compile_function[subgroup_vadd[W]]()
    ctx.enqueue_function(
        compiled,
        a,
        b,
        c,
        Int32(n_vecs),
        sizes,
        grid_dim=ceildiv(n_vecs, _SUBGROUPS),
        block_dim=_SUBGROUPS * W,
    )

    with c.map_to_host() as c_host, sizes.map_to_host() as sizes_host:
        for i in range(padded):
            assert_equal(
                c_host[i], Float32(3 * (i + 1)), String("W=", W, " element ", i)
            )
        for i in range(padded, padded + W):
            assert_equal(
                c_host[i], Float32(-1.0), String("W=", W, " guard ", i)
            )
        for v in range(n_vecs):
            assert_equal(
                sizes_host[v], Int32(W), String("W=", W, " vector ", v)
            )
    print("subgroup vector add W =", W, ": all", padded, "elements match")


def main() raises:
    comptime if not has_accelerator():
        raise Error(
            "no accelerator at compile time -- the copts toolchain did not"
            " supply --target-accelerator. Build with --config=opencl-b580."
        )
    else:
        # TODO(opencl): B580 only. Its sub-group sizes are 16 and 32
        # (CL_DEVICE_SUB_GROUP_SIZES_INTEL), and the Intel runtime honours the
        # pin through cl_intel_required_subgroup_size. Take the sizes from the
        # target's GPUInfo once PoCL's sub-group support is checked on device.
        # The arch is `<api>:<arch>`, for example `opencl:bmg-g21`.
        comptime assert (
            "bmg-g21" in _accelerator_arch()
        ), "the sub-group vector add runs on the B580 (bmg-g21) only"
        var num_devices = DeviceContext.number_of_devices()
        print("Total available devices:", num_devices)
        if num_devices < 1:
            raise Error("no OpenCL device visible")

        var ctx = DeviceContext()
        _run[32](ctx)
        _run[16](ctx)
