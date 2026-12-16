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

# Multicast smoke: prove that N PARALLEL multicast groups of K NSPs each
# work concurrently.
#
# The matmul backend uses one multicast group spanning all 16 NSPs.
# fa_decode_hvx + multicast needs multiple disjoint groups in parallel —
# one per kv_h — each on its own syncpoint with its own sender/receiver
# set. This test validates that pattern before any kernel work depends
# on it.
#
# Configurations tested:
#   Config A: 8 groups of 2 NSPs each, syncpoints MCSP_0..MCSP_7.
#             Groups: (0,1), (2,3), ..., (14,15). Mirrors Gemma 4
#             sliding (n_kv_heads=8, 2 cores/kv_h at H=32/NSP=16).
#   Config B: 4 groups of 4 NSPs each, syncpoints MCSP_0..MCSP_3.
#             Groups: (0..3), (4..7), (8..11), (12..15). Mirrors Gemma
#             4 global (n_kv_heads=4, 4 cores/kv_h).
#
# In each config:
#   - Leader (lowest-core in group) writes a UNIQUE pattern keyed by
#     (group_id, byte_idx) into its VTCM.
#   - Leader multicasts to its receivers using its own syncpoint.
#   - Receivers wait on their group's syncpoint, then verify their
#     destination VTCM matches the leader's pattern for THEIR group_id.
#   - Cross-talk detection: if group X's receiver sees group Y's
#     pattern (Y != X), we know parallel multicasts interfered.
#
# Each NSP writes a result record to DDR; host verifies all groups
# passed (every receiver matched its own leader, no cross-talk, no
# deadlock).

from qaic_max import NPUExecutionConfiguration

from qaic_std.qshim import (
    MCSP_0,
    qshim_get_base_vtcm_addr,
    qshim_multicast_xfer,
    qshim_sync_nsps,
    qshim_wait_on_multicast,
)
from qaic_std.target import (
    npu_core_idx,
    npu_thread_idx,
)
from qaic_max.sync import sync_threads

from max.gpu.host import DeviceContext
from std.sys import exit


comptime NUM_NSPS = 16
comptime XFER_BYTES = 4096
# Result record per NSP, in UInt32 words:
#   [0] = core_id
#   [1] = group_id
#   [2] = role (0=leader, 1=receiver)
#   [3] = bytes_matched (only meaningful for receivers; leader sets to XFER_BYTES)
#   [4] = first_fail_byte (RESULT_OK if all bytes match)
#   [5] = xfer_status (return from qshim_multicast_xfer, 0 = OK)
#   [6] = wait_status (return from qshim_wait_on_multicast, 0 = OK)
#   [7] = sentinel (must be MAGIC at end for "kernel ran" detection)
comptime RESULT_WORDS_PER_NSP = 8
comptime RESULT_OK: UInt32 = 0xFFFFFFFF
comptime MAGIC: UInt32 = 0xDEADBEEF


@inline(.always)
def _pattern_byte(group_id: UInt32, idx: UInt32) -> UInt8:
    # Unique per (group_id, byte_idx). Two different group_ids produce
    # different patterns at the same byte_idx, so cross-talk is
    # detectable.
    return UInt8(((group_id * 0x9E3779B9) ^ (idx * 17) ^ 0xA5) & 0xFF)


def multicast_probe_kernel[
    group_size: Int,
](result_ddr: Pointer[UInt32, MutUnsafeAnyOrigin],):
    """Runs one multicast probe round with `group_size` NSPs per group.

    Group count = NUM_NSPS / group_size. Each group's leader is the
    lowest core in the group; the others are receivers. Each group uses
    syncpoint = group_id (so MCSP_0..MCSP_{num_groups-1}). All groups
    run concurrently — that's the gate this test exists to validate.
    """
    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())
    var group_id = core_id // group_size
    var is_leader = (core_id % group_size) == 0
    var syncpoint = UInt32(group_id)

    # Multicast must be issued by exactly ONE thread per NSP — otherwise
    # all 5 threads call XFER/WAIT on the same syncpoint, which the API
    # explicitly forbids. T0 is the multicast-active thread; T1..T4 just
    # do barrier participation + result writeback.
    var is_mc_thread = thread_id == UInt32(0)

    # VTCM layout: [src buffer (XFER_BYTES) | dst buffer (XFER_BYTES)].
    var vtcm = qshim_get_base_vtcm_addr()
    var src = vtcm
    var dst = vtcm.unsafe_offset(XFER_BYTES)

    # Zero dst so a missing multicast is visible as bytes_matched=0.
    if is_mc_thread:
        for i in range(XFER_BYTES):
            dst.unsafe_offset(i)[] = UInt8(0)
        if is_leader:
            for i in range(XFER_BYTES):
                src.unsafe_offset(i)[] = _pattern_byte(
                    UInt32(group_id), UInt32(i)
                )

    # Build the per-NSP destination-offset table. Only entries for NSPs
    # in dst_mask are read. All destinations land at the same VTCM
    # offset (XFER_BYTES) on their NSP.
    var dst_offsets = Array[UInt32, NUM_NSPS](fill=UInt32(XFER_BYTES))
    var dst_ptrs = Array[Pointer[UInt32, MutUnsafeAnyOrigin], NUM_NSPS](
        fill=Pointer[UInt32, MutUnsafeAnyOrigin].unsafe_dangling()
    )
    for i in range(NUM_NSPS):
        dst_ptrs[i] = Pointer(to=dst_offsets[i]).as_unsafe_any_origin()

    # Per-group dst mask: all NSPs in this group EXCEPT the leader.
    var group_base = group_id * group_size
    var dst_mask: UInt32 = 0
    for i in range(1, group_size):
        dst_mask |= UInt32(1) << UInt32(group_base + i)

    var xfer_status: UInt32 = 0
    var wait_status: UInt32 = 0

    # Full-NSP barriers around the multicast pair. Mask = 0xFFFF (all 16
    # NSPs).
    comptime ALL_NSPS_MASK: UInt32 = 0xFFFF

    if is_mc_thread:
        _ = qshim_sync_nsps(ALL_NSPS_MASK)
        if is_leader:
            xfer_status = qshim_multicast_xfer(
                thread_id,
                src,
                dst_ptrs.ptr(),
                dst_mask,
                syncpoint,
                UInt32(XFER_BYTES),
            )
        _ = qshim_sync_nsps(ALL_NSPS_MASK)
        if not is_leader:
            wait_status = qshim_wait_on_multicast(syncpoint)
        _ = qshim_sync_nsps(ALL_NSPS_MASK)

    # Make sure all the threads wait for the leader
    sync_threads(thread_id)

    # Receivers verify their dst matches THEIR group's leader's pattern.
    # Cross-talk shows up here: if dst on receiver R in group X matches
    # group Y's pattern (Y != X), bytes_matched will be near zero.
    var bytes_matched: UInt32 = 0
    var first_fail_byte = RESULT_OK
    if is_leader:
        bytes_matched = UInt32(XFER_BYTES)
    else:
        for i in range(XFER_BYTES):
            var expected = _pattern_byte(UInt32(group_id), UInt32(i))
            if dst.unsafe_offset(i)[] == expected:
                bytes_matched += 1
            elif first_fail_byte == RESULT_OK:
                first_fail_byte = UInt32(i)

    var rec_base = core_id * RESULT_WORDS_PER_NSP
    result_ddr.unsafe_offset(rec_base + 0)[] = UInt32(core_id)
    result_ddr.unsafe_offset(rec_base + 1)[] = UInt32(group_id)
    result_ddr.unsafe_offset(rec_base + 2)[] = UInt32(0 if is_leader else 1)
    result_ddr.unsafe_offset(rec_base + 3)[] = bytes_matched
    result_ddr.unsafe_offset(rec_base + 4)[] = first_fail_byte
    result_ddr.unsafe_offset(rec_base + 5)[] = xfer_status
    result_ddr.unsafe_offset(rec_base + 6)[] = wait_status
    result_ddr.unsafe_offset(rec_base + 7)[] = MAGIC


def run_config[
    group_size: Int
](ctx: DeviceContext, label: String) raises -> Bool:
    comptime num_groups = NUM_NSPS // group_size

    var result_host = List(
        length=NUM_NSPS * RESULT_WORDS_PER_NSP, fill=UInt32(0)
    )
    var result_dev = ctx.enqueue_create_buffer[.uint32](
        NUM_NSPS * RESULT_WORDS_PER_NSP
    )
    ctx.enqueue_copy(result_dev, result_host)

    comptime kernel = multicast_probe_kernel[group_size=group_size]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=NUM_NSPS),
        compiled,
        result_dev,
    )
    ctx.enqueue_copy(result_host, result_dev)
    ctx.synchronize()

    print("  ==", label, "(", num_groups, "groups of", group_size, "NSPs ) ==")
    var all_ok = True
    for core_id in range(NUM_NSPS):
        var b = core_id * RESULT_WORDS_PER_NSP
        var got_core = Int(result_host[b + 0])
        var got_group = Int(result_host[b + 1])
        var got_role = Int(result_host[b + 2])
        var got_bytes = Int(result_host[b + 3])
        var got_first_fail = result_host[b + 4]
        var got_xfer = result_host[b + 5]
        var got_wait = result_host[b + 6]
        var got_magic = result_host[b + 7]
        var role_str = String("leader  ") if got_role == 0 else String(
            "receiver"
        )
        var ok = (
            got_magic == MAGIC
            and got_xfer == UInt32(0)
            and got_wait == UInt32(0)
            and got_bytes == XFER_BYTES
            and got_first_fail == RESULT_OK
            and got_core == core_id
        )
        if not ok:
            all_ok = False
            print(
                "    FAIL core=",
                got_core,
                " group=",
                got_group,
                " role=",
                role_str,
                " bytes_matched=",
                got_bytes,
                "/",
                XFER_BYTES,
                " first_fail=",
                got_first_fail,
                " xfer_status=",
                got_xfer,
                " wait_status=",
                got_wait,
                " magic_ok=",
                got_magic == MAGIC,
            )
    if all_ok:
        print(
            "    PASS — all",
            NUM_NSPS,
            "NSPs matched their group's leader, no cross-talk",
        )
    return all_ok


def main() raises:
    print("== test_multicast_parallel_groups: N parallel multicast groups ==")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        # Config A: 8 groups of 2 NSPs (sliding-shaped).
        var ok_a = run_config[group_size=2](
            ctx, String("Config A: 8 groups x 2 NSPs")
        )
        all_ok = all_ok and ok_a

        # Config B: 4 groups of 4 NSPs (global-shaped).
        var ok_b = run_config[group_size=4](
            ctx, String("Config B: 4 groups x 4 NSPs")
        )
        all_ok = all_ok and ok_b

    if not all_ok:
        raise Error(
            "multicast smoke failed — parallel groups don't work as expected"
        )
