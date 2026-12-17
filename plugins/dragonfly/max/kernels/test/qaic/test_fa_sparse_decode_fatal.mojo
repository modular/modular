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

# A sparse decode launch the kernels cannot run must fail, not return with the
# output unwritten. Each device FATAL aborts the command buffer, so a case passes
# only if the launch fails AND the device log carries that case's FATAL message
# (the runtime's per-device log file under QAIC_DUMP_DIR is searched), so a
# compile error, a timeout or a crash from another cause does not pass. Case -1
# is the control: the same launch with valid arguments must complete, so a pass
# for the others is not an environment that fails every launch.
#
# One target (`manual`, run it alone) runs every case, each in its own process,
# one after the other. A FATAL leaves the device failing every open with ENODEV
# until it has reset, so the isolation is serial: each case waits at its start
# until the device accepts a launch. The control runs last: it is a valid
# launch, so the target ends with the device healthy.
#
#   -1  valid launch (control)
#    0  HVX fp16: total_rows differs from q_offsets[batch_size]
#    1  HVX fp16: total_rows past SPARSE_MAX_QUERY_ROWS
#    2  HVX fp16: batch_size past the kernel's max_batch
#    3  HVX MXINT8: total_rows differs from q_offsets[batch_size]
#    4  HMX: q_offsets[batch_size] past SPARSE_MAX_QUERY_ROWS
#    5  HMX: batch_size past the kernel's max_batch
#    6  HVX MXINT8: batch_size past the kernel's max_batch
#    7  HVX MXINT8: total_rows past SPARSE_MAX_QUERY_ROWS
#    8  HMX with draft_len = 2: a request has 3 query rows
#    9  HVX fp16: a selected block id past the request's last block
#   10  HVX MXINT8: a selected block id past the request's last block
#   11  HMX: a selected block id past the request's last block

from max.gpu.host import DeviceContext
from std.os import getenv, listdir
from std.os.path import isdir
from std.subprocess import run
from std.sys import argv
from std.time import monotonic, sleep

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.attention._mha_per_tile import SPARSE_MAX_QUERY_ROWS
from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged import (
    FA_DECODE_THREAD_MASK,
)
from builtin_kernels.qaic.attention.mha_ragged_paged import (
    _FA_PAGED_MAX_BATCH,
    _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
    _mxint8_block_or_zero,
    _sparse_decode_hmx_entry,
    _sparse_decode_hvx_entry,
    _sparse_decode_hvx_int8_entry,
    fa_ragged_paged_thread_mask,
    flash_attention_ragged_paged,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime H = 16
comptime Hkv = 1
comptime D = 128
comptime PAGE = 128
comptime TOPK = 16
comptime PAGES = 2
comptime MAX_BATCH = 32
comptime DRAFT_LEN = 2

# Seconds a poisoned device may take to accept a launch again.
comptime RECOVERY_BUDGET_SECONDS = 600

comptime MESSAGE_LIMITS = (
    "sparse decode: batch size or page table beyond the kernel limits"
)
comptime MESSAGE_ROWS = "sparse decode: query rows beyond SPARSE_MAX_QUERY_ROWS"
comptime MESSAGE_TOTAL_ROWS = (
    "sparse decode: total_rows differs from q_offsets[batch_size]"
)
comptime MESSAGE_ID = "sparse decode: a selected block id is past the sequence"
comptime MESSAGE_ID_HVX = (
    "sparse decode: a selected block id is past the sequence (HVX fp16)"
)
comptime MESSAGE_ID_QUANTISED = (
    "sparse decode: a selected block id is past the sequence (HVX quantised)"
)
comptime MESSAGE_ID_HMX = (
    "sparse decode: a selected block id is past the sequence (HMX)"
)
comptime MESSAGE_DRAFT = (
    "sparse decode: a request has more query rows than draft_len"
)


def expected_message[fatal_case: Int]() -> String:
    comptime if fatal_case == 0 or fatal_case == 3:
        return String(MESSAGE_TOTAL_ROWS)
    elif fatal_case == 1 or fatal_case == 4 or fatal_case == 7:
        return String(MESSAGE_ROWS)
    elif fatal_case == 2 or fatal_case == 5 or fatal_case == 6:
        return String(MESSAGE_LIMITS)
    elif fatal_case == 8:
        return String(MESSAGE_DRAFT)
    elif fatal_case == 9:
        return String(MESSAGE_ID_HVX)
    elif fatal_case == 10:
        return String(MESSAGE_ID_QUANTISED)
    elif fatal_case == 11:
        return String(MESSAGE_ID_HMX)
    else:
        return String("")


def draft_decode_hmx_entry[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    selected_block_count: Int,
    draft_len: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float16,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    rope_cache_unused: Pointer[Float16, MutUnsafeAnyOrigin],
    rope_scales_unused: Pointer[Float16, MutUnsafeAnyOrigin],
    sinks_unused: Pointer[Float16, MutUnsafeAnyOrigin],
    selected_blocks: Pointer[Int32, MutUnsafeAnyOrigin],
):
    """`_sparse_decode_hmx_entry` with a speculative-verify `draft_len`, the one
    way to reach the kernel's draft_len FATAL."""
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        max_batch=_FA_PAGED_MAX_BATCH,
        max_lut_pages_per_seq=_FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
        kv_is_int8=False,
        mx_block=_mxint8_block_or_zero[False, head_dim](),
        fa_decode_hmx_kv_split=True,
        selected_block_count=selected_block_count,
        draft_len=draft_len,
    ](
        q,
        kv_blocks,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        kv_scales,
        rope_cache_unused,
        rope_scales_unused,
        sinks_unused,
        selected_blocks,
    )


def wait_for_healthy_device() raises -> Int:
    """Opens the device and runs a copy until that works; returns the seconds
    it took. A FATAL abort leaves the device failing every open with ENODEV
    until it has recovered."""
    var start = monotonic()
    while True:
        try:
            with DeviceContext.qaic() as ctx:
                var buffer = ctx.enqueue_create_buffer[.uint32](16)
                var host = ctx.enqueue_create_host_buffer[.uint32](16)
                for i in range(16):
                    host[i] = UInt32(i)
                ctx.enqueue_copy(buffer, host)
                ctx.synchronize()
            return (monotonic() - start) // 1_000_000_000
        except e:
            var waited = (monotonic() - start) // 1_000_000_000
            if waited >= RECOVERY_BUDGET_SECONDS:
                raise Error(
                    "the device did not recover within ",
                    RECOVERY_BUDGET_SECONDS,
                    " s: ",
                    shortened(String(e)),
                )
            sleep(5)


def shortened(text: String) -> String:
    if text.byte_length() <= 160:
        return text
    return String(text[byte=:160])


def read_device_logs(dump_dir: String) raises -> String:
    """Returns the text of every per-device log file under `dump_dir`. The
    runtime writes `<dump_dir>/device_<qid>/<unique>.log` when
    QAIC_LOG_LEVEL is set; with it unset the runtime drops the device log."""
    var text = String("")
    if not isdir(dump_dir):
        return text
    for device_name in listdir(dump_dir):
        var device_dir = String(dump_dir, "/", device_name)
        if not isdir(device_dir):
            continue
        for log_name in listdir(device_dir):
            with open(String(device_dir, "/", log_name), "r") as file:
                text += file.read()
    return text


def count_occurrences(text: String, needle: String) -> Int:
    var count = 0
    var start = 0
    while True:
        guard case .some(at) = text.find(needle, start) else:
            return count
        count += 1
        start = at + needle.byte_length()


def run_case[fatal_case: Int]() raises -> Bool:
    print("== test_fa_sparse_decode_fatal case", fatal_case, "==")
    var waited_before = wait_for_healthy_device()
    print("device healthy at start after", waited_before, "s")
    var dump_dir = getenv("QAIC_DUMP_DIR")
    var launch_failed = False
    var error_text = String("")
    with DeviceContext.qaic() as ctx:
        # One request, `PAGES` pages, one row; `rows` is what the offsets
        # claim.
        var rows_claimed = 1
        comptime if fatal_case == 4:
            rows_claimed = SPARSE_MAX_QUERY_ROWS + 1
        comptime if fatal_case == 8:
            rows_claimed = DRAFT_LEN + 1
        var q_elems = max(rows_claimed, 1) * H * D
        var kv_elems = PAGES * 2 * PAGE * Hkv * D
        var q = ctx.enqueue_create_buffer[.float16](q_elems)
        var kv = ctx.enqueue_create_buffer[.float16](kv_elems)
        var kv8 = ctx.enqueue_create_buffer[.uint8](kv_elems)
        var out = ctx.enqueue_create_buffer[.float16](q_elems)
        var scales = ctx.enqueue_create_buffer[.float16](PAGES * 2 * PAGE * Hkv)
        var qoff_dev = ctx.enqueue_create_buffer[.uint32](2)
        var clen_dev = ctx.enqueue_create_buffer[.uint32](1)
        var lut_dev = ctx.enqueue_create_buffer[.uint32](PAGES)
        var sel = ctx.enqueue_create_buffer[.int32](
            Hkv * max(rows_claimed, 1) * TOPK
        )
        var host_qoff = ctx.enqueue_create_host_buffer[.uint32](2)
        host_qoff[0] = UInt32(0)
        host_qoff[1] = UInt32(rows_claimed)
        ctx.enqueue_copy(qoff_dev, host_qoff)
        var host_clen = ctx.enqueue_create_host_buffer[.uint32](1)
        host_clen[0] = UInt32(PAGES * PAGE - 1)
        ctx.enqueue_copy(clen_dev, host_clen)
        var host_lut = ctx.enqueue_create_host_buffer[.uint32](PAGES)
        for i in range(PAGES):
            host_lut[i] = UInt32(PAGES - 1 - i)
        ctx.enqueue_copy(lut_dev, host_lut)
        var host_sel = ctx.enqueue_create_host_buffer[.int32](
            Hkv * max(rows_claimed, 1) * TOPK
        )
        for i in range(Hkv * max(rows_claimed, 1) * TOPK):
            host_sel[i] = Int32(-1)
        host_sel[0] = Int32(0)
        host_sel[1] = Int32(1)
        comptime if fatal_case >= 9:
            host_sel[1] = Int32(PAGES + 5)
        ctx.enqueue_copy(sel, host_sel)
        ctx.synchronize()
        try:
            comptime if fatal_case == 0 or fatal_case == 1 or fatal_case == 2 or fatal_case == 9 or fatal_case == -1:
                comptime hvx = _sparse_decode_hvx_entry[
                    num_cores=DRAGONFLY_NUM_CORES,
                    n_heads=H,
                    head_dim=D,
                    n_kv_heads=Hkv,
                    page_size=PAGE,
                    selected_block_count=TOPK,
                    unit_cores=0,
                ]
                var total_rows = 1
                var batch = 1
                comptime if fatal_case == 0:
                    total_rows = 2
                comptime if fatal_case == 1:
                    total_rows = SPARSE_MAX_QUERY_ROWS + 1
                comptime if fatal_case == 2:
                    batch = MAX_BATCH + 1
                ctx.enqueue_function(
                    NPUExecutionConfiguration(
                        num_cores=DRAGONFLY_NUM_CORES,
                        core_thread_mask=UInt32(FA_DECODE_THREAD_MASK),
                    ),
                    ctx.compile_function[hvx](),
                    q,
                    kv,
                    out,
                    qoff_dev,
                    clen_dev,
                    lut_dev,
                    PAGES,
                    1,
                    UInt32(0),
                    batch,
                    Float16(0.0884),
                    kv,
                    sel,
                    total_rows,
                )
            elif fatal_case == 3 or fatal_case == 6 or fatal_case == 7 or fatal_case == 10:
                comptime hvx8 = _sparse_decode_hvx_int8_entry[
                    num_cores=DRAGONFLY_NUM_CORES,
                    n_heads=H,
                    head_dim=D,
                    n_kv_heads=Hkv,
                    page_size=PAGE,
                    selected_block_count=TOPK,
                    unit_cores=0,
                ]
                var total_rows = 2
                var batch = 1
                comptime if fatal_case == 6:
                    batch = MAX_BATCH + 1
                comptime if fatal_case == 10:
                    total_rows = 1
                comptime if fatal_case == 7:
                    total_rows = SPARSE_MAX_QUERY_ROWS + 1
                ctx.enqueue_function(
                    NPUExecutionConfiguration(
                        num_cores=DRAGONFLY_NUM_CORES,
                        core_thread_mask=UInt32(FA_DECODE_THREAD_MASK),
                    ),
                    ctx.compile_function[hvx8](),
                    q,
                    kv8,
                    out,
                    qoff_dev,
                    clen_dev,
                    lut_dev,
                    PAGES,
                    1,
                    UInt32(0),
                    batch,
                    Float16(0.0884),
                    scales,
                    scales,
                    sel,
                    total_rows,
                )
            elif fatal_case == 8:
                comptime hmx_draft = draft_decode_hmx_entry[
                    num_cores=DRAGONFLY_NUM_CORES,
                    n_heads=H,
                    head_dim=D,
                    n_kv_heads=Hkv,
                    page_size=PAGE,
                    selected_block_count=TOPK,
                    draft_len=DRAFT_LEN,
                ]
                ctx.enqueue_function(
                    NPUExecutionConfiguration(
                        num_cores=DRAGONFLY_NUM_CORES,
                        core_thread_mask=UInt32(
                            fa_ragged_paged_thread_mask[n_kv_heads=Hkv]()
                        ),
                    ),
                    ctx.compile_function[hmx_draft](),
                    q,
                    kv,
                    out,
                    qoff_dev,
                    clen_dev,
                    lut_dev,
                    PAGES,
                    1,
                    UInt32(0),
                    1,
                    Float16(0.0884),
                    kv,
                    kv,
                    kv,
                    kv,
                    sel,
                )
            else:
                comptime hmx = _sparse_decode_hmx_entry[
                    num_cores=DRAGONFLY_NUM_CORES,
                    n_heads=H,
                    head_dim=D,
                    n_kv_heads=Hkv,
                    page_size=PAGE,
                    selected_block_count=TOPK,
                    kv_is_int8=False,
                    unit_cores=0,
                ]
                var batch = 1
                comptime if fatal_case == 5:
                    batch = MAX_BATCH + 1
                ctx.enqueue_function(
                    NPUExecutionConfiguration(
                        num_cores=DRAGONFLY_NUM_CORES,
                        core_thread_mask=UInt32(
                            fa_ragged_paged_thread_mask[n_kv_heads=Hkv]()
                        ),
                    ),
                    ctx.compile_function[hmx](),
                    q,
                    kv,
                    out,
                    qoff_dev,
                    clen_dev,
                    lut_dev,
                    PAGES,
                    1,
                    UInt32(0),
                    batch,
                    Float16(0.0884),
                    kv,
                    kv,
                    kv,
                    kv,
                    sel,
                )
            ctx.synchronize()
        except e:
            launch_failed = True
            error_text = shortened(String(e))
    var waited_after = wait_for_healthy_device()
    print("device healthy again after", waited_after, "s")
    var captured = read_device_logs(dump_dir)
    print("launch error:", error_text)

    comptime if fatal_case == -1:
        if launch_failed:
            print("FAIL: the control launch (valid arguments) failed")
            return False
        if "ERROR FATAL" in captured:
            print("FAIL: the control launch logged a FATAL")
            return False
        print("control launch completed: PASS")
        return True
    else:
        var expected = expected_message[fatal_case]()
        var hits = count_occurrences(captured, expected)
        print(
            "FATAL message expected:",
            expected,
            "| logged by",
            hits,
            "NSP threads",
        )
        if not launch_failed:
            print("FAIL: an unsupported launch completed without failing")
            return False
        if hits == 0:
            print("--- captured device log ---")
            print(captured)
            print("FAIL: the device log does not carry the expected FATAL")
            return False
        print("unsupported launch failed with the expected FATAL: PASS")
        return True


def main() raises:
    var args = argv()
    comptime for case_index in range(13):
        comptime fatal_case = case_index if case_index < 12 else -1
        if len(args) > 1 and atol(String(args[1])) == fatal_case:
            # One case in this process: the parent started it.
            var passed = False
            try:
                passed = run_case[fatal_case]()
            except e:
                print("case", fatal_case, "raised:", shortened(String(e)))
            print(
                "CASE RESULT",
                fatal_case,
                "PASS" if passed else "FAIL",
            )
            return
    # Parent: one process per case, one after the other. A second launch after
    # a FATAL in the same process hung (the device reset is not over when the
    # health check passes), while a new process waits at its start until the
    # device accepts a launch. The parent never opens the device.
    var dump_base = getenv("QAIC_DUMP_DIR")
    if dump_base.byte_length() == 0:
        raise Error("QAIC_DUMP_DIR is not set (the BUILD target sets it)")
    var failures = 0
    comptime for case_index in range(13):
        comptime fatal_case = case_index if case_index < 12 else -1
        var case_dump_dir = String(dump_base, "/case_", fatal_case)
        var output = run(
            String(
                "QAIC_DUMP_DIR=",
                case_dump_dir,
                " ",
                args[0],
                " ",
                fatal_case,
                " 2>&1",
            )
        )
        print(output)
        if String("CASE RESULT ", fatal_case, " PASS") not in output:
            failures += 1
    if failures > 0:
        raise Error(failures, " of 13 cases failed")
