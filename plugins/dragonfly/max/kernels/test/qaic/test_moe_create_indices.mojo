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
#
# Device-dispatch correctness tests for the moe_create_indices kernel.
#
# Each test builds a `topk_ids` routing tensor, runs an INDEPENDENT reference
# (an O(num_experts * n) group-by-expert pass — deliberately not the kernel's
# single-pass counting-sort scatter, so it is a true oracle), dispatches to the
# device, copies back all five outputs, and compares them exactly.
#
# Cases exercise the shapes/edges flagged for `moe_create_indices`: decode-sized
# and prefill-sized n, all-tokens-to-one-expert, all-experts-active, a single
# expert, interleaved empty experts, and a large num_experts (cursor array over
# the whole expert dimension).
#
# Run (local HW):
#   ./bazelw test --config=local-ai100 --local_test_jobs=1 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_moe_create_indices.mojo.test
from max.gpu.host import DeviceContext
from std.sys import exit

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.moe_create_indices import _moe_create_indices_kernel


# ===--------------------------------------------------------------------------===
# Utilities
# ===--------------------------------------------------------------------------===


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_expert(mut self, num_experts: Int) -> Int:
        return Int(self.next_u32() % UInt32(num_experts))


# ===--------------------------------------------------------------------------===
# Independent reference: group-by-expert (stable ascending).
#
# Ordering matches the kernel's committed order and `np.argsort(kind="stable")`:
# experts ascending, and within each expert the slots in ascending index order.
# Computed here by scanning experts outer / slots inner — a different mechanism
# from the kernel's cursor scatter, so agreement is meaningful.
# ===--------------------------------------------------------------------------===


def ref_moe_create_indices(
    topk_ids: ImmPointer[Int32, _],
    token_expert_order: MutPointer[UInt32, _],
    expert_start_indices: MutPointer[UInt32, _],
    restore_token_order: MutPointer[UInt32, _],
    expert_ids: MutPointer[Int32, _],
    expert_usage_stats: MutPointer[UInt32, _],
    n: Int,
    num_experts: Int,
):
    var counts = List(length=num_experts, fill=UInt32(0))
    for i in range(n):
        var e = Int(topk_ids.unsafe_offset(i)[])
        counts[e] = counts[e] + UInt32(1)

    # expert_start_indices: exclusive prefix sum; [num_experts] == n.
    var offset: UInt32 = 0
    for e in range(num_experts):
        expert_start_indices.unsafe_offset(e)[] = offset
        offset = offset + counts[e]
    expert_start_indices.unsafe_offset(num_experts)[] = offset

    # token_expert_order / restore_token_order via group-by-expert scan.
    var pos = 0
    for e in range(num_experts):
        for i in range(n):
            if Int(topk_ids.unsafe_offset(i)[]) == e:
                token_expert_order.unsafe_offset(pos)[] = UInt32(i)
                restore_token_order.unsafe_offset(i)[] = UInt32(pos)
                pos = pos + 1

    for e in range(num_experts):
        expert_ids.unsafe_offset(e)[] = Int32(e)

    var max_count: UInt32 = 0
    var num_active: UInt32 = 0
    for e in range(num_experts):
        var c = counts[e]
        if c > max_count:
            max_count = c
        if c > UInt32(0):
            num_active = num_active + UInt32(1)
    expert_usage_stats.unsafe_offset(0)[] = max_count
    expert_usage_stats.unsafe_offset(1)[] = num_active


# ===--------------------------------------------------------------------------===
# Device dispatch check
# ===--------------------------------------------------------------------------===


def check(
    label: String,
    topk_ids: ImmPointer[Int32, _],
    n: Int,
    num_experts: Int,
) raises -> Bool:
    """Run the reference and the device kernel on `topk_ids`, compare all five
    outputs exactly."""
    var teo_ref = List(length=n, fill=UInt32(0))
    var esi_ref = List(length=num_experts + 1, fill=UInt32(0))
    var rto_ref = List(length=n, fill=UInt32(0))
    var eid_ref = List(length=num_experts, fill=Int32(0))
    var stats_ref = List(length=2, fill=UInt32(0))

    ref_moe_create_indices(
        topk_ids,
        teo_ref.unsafe_ptr(),
        esi_ref.unsafe_ptr(),
        rto_ref.unsafe_ptr(),
        eid_ref.unsafe_ptr(),
        stats_ref.unsafe_ptr(),
        n,
        num_experts,
    )

    var teo_host = List(length=n, fill=UInt32(0))
    var esi_host = List(length=num_experts + 1, fill=UInt32(0))
    var rto_host = List(length=n, fill=UInt32(0))
    var eid_host = List(length=num_experts, fill=Int32(0))
    var stats_host = List(length=2, fill=UInt32(0))

    with DeviceContext.qaic() as ctx:
        var topk_dev = ctx.enqueue_create_buffer[.int32](n)
        var teo_dev = ctx.enqueue_create_buffer[.uint32](n)
        var esi_dev = ctx.enqueue_create_buffer[.uint32](num_experts + 1)
        var rto_dev = ctx.enqueue_create_buffer[.uint32](n)
        var eid_dev = ctx.enqueue_create_buffer[.int32](num_experts)
        var stats_dev = ctx.enqueue_create_buffer[.uint32](2)
        ctx.enqueue_copy(topk_dev, topk_ids)
        ctx.synchronize()

        comptime func = _moe_create_indices_kernel
        var compiled = ctx.compile_function[func]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=1),
            compiled,
            topk_dev,
            teo_dev,
            esi_dev,
            rto_dev,
            eid_dev,
            stats_dev,
            n,
            num_experts,
        )
        ctx.synchronize()
        ctx.enqueue_copy(teo_host, teo_dev)
        ctx.enqueue_copy(esi_host, esi_dev)
        ctx.enqueue_copy(rto_host, rto_dev)
        ctx.enqueue_copy(eid_host, eid_dev)
        ctx.enqueue_copy(stats_host, stats_dev)
        ctx.synchronize()

    var mism = 0
    for i in range(n):
        if teo_host[i] != teo_ref[i]:
            mism += 1
        if rto_host[i] != rto_ref[i]:
            mism += 1
    for e in range(num_experts + 1):
        if esi_host[e] != esi_ref[e]:
            mism += 1
    for e in range(num_experts):
        if eid_host[e] != eid_ref[e]:
            mism += 1
    for j in range(2):
        if stats_host[j] != stats_ref[j]:
            mism += 1

    var passed = mism == 0
    print("== ", label, "n=", n, "experts=", num_experts, " ->", end=" ")
    print("PASS" if passed else "FAIL (" + String(mism) + " mismatches)")
    return passed


# ===--------------------------------------------------------------------------===
# Individual test cases
# ===--------------------------------------------------------------------------===


def test_baseline() raises -> Bool:
    # N=16, 4 experts, ids in [0,3) so expert 3 is inactive (empty tail range).
    comptime n = 16
    comptime num_experts = 4
    var rng = Rng(s=UInt32(0xDEADBEEF))
    var ids = List(length=n, fill=Int32(0))
    for i in range(n):
        ids[i] = Int32(rng.next_expert(num_experts - 1))
    var ok = check("baseline       ", ids.unsafe_ptr(), n, num_experts)
    return ok


def test_decode() raises -> Bool:
    # Decode: 1 token, top_k=2 -> n=2, over 8 experts.
    comptime n = 2
    comptime num_experts = 8
    var rng = Rng(s=UInt32(0xC0FFEE01))
    var ids = List(length=n, fill=Int32(0))
    for i in range(n):
        ids[i] = Int32(rng.next_expert(num_experts))
    var ok = check("decode         ", ids.unsafe_ptr(), n, num_experts)
    return ok


def test_prefill_large() raises -> Bool:
    # Prefill-sized routing tensor over 8 experts.
    comptime n = 4096
    comptime num_experts = 8
    var rng = Rng(s=UInt32(0xBEEFCAFE))
    var ids = List(length=n, fill=Int32(0))
    for i in range(n):
        ids[i] = Int32(rng.next_expert(num_experts))
    var ok = check("prefill_large  ", ids.unsafe_ptr(), n, num_experts)
    return ok


def test_all_one_expert() raises -> Bool:
    # Every slot routes to a single middle expert: max_count == n, one active
    # expert, and empty ranges both before and after it.
    comptime n = 64
    comptime num_experts = 8
    var ids = List(length=n, fill=Int32(3))
    var ok = check("all_one_expert ", ids.unsafe_ptr(), n, num_experts)
    return ok


def test_all_experts_active() raises -> Bool:
    # Round-robin: every expert active with equal counts.
    comptime n = 64
    comptime num_experts = 8
    var ids = List(
        length=n, fill_with=lambda (i: Int) -> Int32: Int32(i % num_experts)
    )
    var ok = check("all_active     ", ids.unsafe_ptr(), n, num_experts)
    return ok


def test_single_expert() raises -> Bool:
    # num_experts == 1: the whole tensor collapses to expert 0.
    comptime n = 32
    comptime num_experts = 1
    var ids = List(length=n, fill=Int32(0))
    var ok = check("single_expert  ", ids.unsafe_ptr(), n, num_experts)
    return ok


def test_interleaved_gaps() raises -> Bool:
    # Only even experts active (0,2,4,6); odd experts empty between them,
    # exercising empty ranges interleaved with active ones.
    comptime n = 64
    comptime num_experts = 8
    var ids = List(
        length=n, fill_with=lambda (i: Int) -> Int32: Int32((i % 4) * 2)
    )
    var ok = check("interleaved    ", ids.unsafe_ptr(), n, num_experts)
    return ok


def test_many_experts() raises -> Bool:
    # Large expert dimension with a sparse routing tensor: most experts get zero
    # tokens, exercising the full-width cursor array and arange/prefix over 256.
    comptime n = 100
    comptime num_experts = 256
    var rng = Rng(s=UInt32(0x0BADF00D))
    var ids = List(length=n, fill=Int32(0))
    for i in range(n):
        ids[i] = Int32(rng.next_expert(num_experts))
    var ok = check("many_experts   ", ids.unsafe_ptr(), n, num_experts)
    return ok


# ===--------------------------------------------------------------------------===
# Main
# ===--------------------------------------------------------------------------===


def main() raises:
    var t_base = test_baseline()
    var t_decode = test_decode()
    var t_prefill = test_prefill_large()
    var t_one = test_all_one_expert()
    var t_active = test_all_experts_active()
    var t_single = test_single_expert()
    var t_gaps = test_interleaved_gaps()
    var t_many = test_many_experts()

    var all_ok = (
        t_base
        and t_decode
        and t_prefill
        and t_one
        and t_active
        and t_single
        and t_gaps
        and t_many
    )

    print("")
    print("==== summary ====")
    print("  baseline        :", "PASS" if t_base else "FAIL")
    print("  decode          :", "PASS" if t_decode else "FAIL")
    print("  prefill_large   :", "PASS" if t_prefill else "FAIL")
    print("  all_one_expert  :", "PASS" if t_one else "FAIL")
    print("  all_active      :", "PASS" if t_active else "FAIL")
    print("  single_expert   :", "PASS" if t_single else "FAIL")
    print("  interleaved     :", "PASS" if t_gaps else "FAIL")
    print("  many_experts    :", "PASS" if t_many else "FAIL")

    if not all_ok:
        exit(1)
