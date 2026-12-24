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
"""EP/SP qshmem regions, sequence-parallel split, allgather and
reduce-scatter, and a get throughput microbenchmark, on four ranks.

Cases, in the order `main` runs them:

1. `qshmem_setup` at the configured size; again with the same config and
   with a smaller one (both no-ops, the regions unchanged); with a larger one
   (raises). The allgather and the reduce-scatter of rows that are not whole
   words (both raise).
2. split + allgather for S in {1, 5, 4*M}: three epochs back to back with no
   host synchronization between them and a 1-stage allreduce between each
   pair, all verified afterwards. Every rank's progress marker must read DONE
   and the ranks' sequence counters must agree.
3. reduce-scatter for S in {1, 5, 4*M}: three epochs back to back with no
   host synchronization, each reduce-scatter followed by an allgather of its
   output, which rebuilds the whole sum on every rank. Every real row must
   equal a host sum in the kernel's order, own rows first, then each peer's in
   rank order, in fp32, and every padding row must be zero; every rank's
   progress marker must read DONE and its reduce-scatter counter the call
   count.

The default config is gemma4's 2048-token prefill chunk: hidden 2816, top-k 8,
128 experts, 512 tokens per rank. `QSHMEM_SP_TEST_MAX_TOKENS` overrides the
tokens per rank (2 for a decode-sized config). `qshmem_setup` builds the
process's shared qshmem set with the EP/SP regions before anything else uses
qshmem.

Every value is exact in fp16, so the comparisons are bit-exact. The
reduce-scatter's inputs are multiples of 1/256, whose sums round in fp16.
"""

from std.collections.string import atol
from std.os import getenv
from std.testing import assert_equal, assert_raises
from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer, DeviceContextArray
from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator

from builtin_kernels.qaic.qshmem_allreduce import (
    QshmemEpConfig,
    _AR_PROGRESS_DONE,
    _qshmem_ep_set,
    qshmem_allreduce_1stage,
)
from builtin_kernels.qaic.qshmem_setup import qshmem_setup
from builtin_kernels.qaic.qshmem_sp import (
    _SP_HDR_AG_SEQ,
    _SP_HDR_RS_SEQ,
    qshmem_sp_allgather_rank,
    qshmem_sp_reduce_scatter_rank,
    qshmem_sp_read_header_word,
    qshmem_sp_read_progress,
    sp_rows,
    sp_split_rank,
    sp_valid_rows,
)

from qshmem_test_utils import qshmem_test_has_devices, qshmem_test_ptrs

comptime NUM_DEVICES: Int = 4
comptime DTYPE: DType = DType.float16
comptime HIDDEN: Int = 2816
comptime TOP_K: Int = 8
comptime N_EXPERTS: Int = 128
comptime EPOCHS: Int = 3
comptime AR_NELEMS: Int = 5376
"""The interleaved 1-stage allreduce's payload: gemma4's decode size."""


def _alloc_bufs[
    dtype: DType, n: Int
](dev_ctxs: DeviceContextArray, elems: Int) raises -> Array[
    DeviceBuffer[dtype], n
]:
    """`n` buffers of `elems` elements, buffer `k` on device
    `k % NUM_DEVICES`, so index `e * NUM_DEVICES + r` is epoch `e`, rank `r`.
    """

    def make_buf(k: Int) raises {imm} -> DeviceBuffer[dtype]:
        return dev_ctxs[k % NUM_DEVICES].enqueue_create_buffer[dtype](elems)

    return Array[DeviceBuffer[dtype], n](fill_with=make_buf)


def _sync_all(dev_ctxs: DeviceContextArray) raises:
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()


def _none_ptr[
    dtype: DType
](mut buf: DeviceBuffer[dtype]) -> MutPointer[NoneType, MutAnyOrigin]:
    return (
        buf.unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )


# ===-----------------------------------------------------------------------===#
# Case: setup
# ===-----------------------------------------------------------------------===#


def _case_ep_init(dev_ctxs: DeviceContextArray, cfg: QshmemEpConfig) raises:
    print("\n==== setup: EP/SP regions ====")
    print(
        "  config",
        cfg,
        "sp_data",
        cfg.sp_data_bytes(NUM_DEVICES),
        "B, ep_data",
        cfg.ep_data_bytes(NUM_DEVICES),
        "B",
    )
    var t0 = perf_counter_ns()
    qshmem_setup(dev_ctxs, cfg)
    print("  allocated in", (perf_counter_ns() - t0) // 1_000_000, "ms")

    # The test's group is devices 0-3, so rank 0 runs on device 0.
    var set = _qshmem_ep_set(UInt32(NUM_DEVICES), base=0)
    assert_equal(Int(set[].sp_data_bytes), cfg.sp_data_bytes(NUM_DEVICES))
    assert_equal(Int(set[].ep_data_bytes), cfg.ep_data_bytes(NUM_DEVICES))
    var sp_bufs = Array[Int, NUM_DEVICES](fill=0)
    var ep_bufs = Array[Int, NUM_DEVICES](fill=0)
    for i in range(NUM_DEVICES):
        sp_bufs[i] = Int(set[].sp_data_bufs[i])
        ep_bufs[i] = Int(set[].ep_data_bufs[i])

    qshmem_setup(dev_ctxs, cfg)
    qshmem_setup(dev_ctxs, QshmemEpConfig(HIDDEN, TOP_K, N_EXPERTS, 1))
    for i in range(NUM_DEVICES):
        assert_equal(Int(set[].sp_data_bufs[i]), sp_bufs[i])
        assert_equal(Int(set[].ep_data_bufs[i]), ep_bufs[i])
    print("  same config and a smaller one: no-ops")

    with assert_raises(contains="too small"):
        qshmem_setup(
            dev_ctxs,
            QshmemEpConfig(
                HIDDEN, TOP_K, N_EXPERTS, 2 * cfg.max_tokens_per_rank
            ),
        )
    print("  larger config: raises")

    with assert_raises(contains="top_k exceeds"):
        qshmem_setup(
            dev_ctxs, QshmemEpConfig(HIDDEN, N_EXPERTS + 1, N_EXPERTS, 1)
        )
    print("  top_k > n_experts: raises")

    var buf = dev_ctxs[0].enqueue_create_buffer[DTYPE](HIDDEN)
    with assert_raises(contains="not whole words"):
        qshmem_sp_allgather_rank[DTYPE](
            _none_ptr(buf),
            _none_ptr(buf),
            1,
            NUM_DEVICES,
            HIDDEN - 1,
            UInt32(0),
            UInt32(NUM_DEVICES),
            dev_ctxs[0],
        )
    with assert_raises(contains="not whole words"):
        qshmem_sp_reduce_scatter_rank[DTYPE](
            _none_ptr(buf),
            _none_ptr(buf),
            1,
            NUM_DEVICES,
            HIDDEN - 1,
            UInt32(0),
            UInt32(NUM_DEVICES),
            dev_ctxs[0],
        )
    print("  allgather and reduce-scatter of odd-width rows: raise")
    print("PASS")


# ===-----------------------------------------------------------------------===#
# Case: split + allgather ladder
# ===-----------------------------------------------------------------------===#


def _x_value(t: Int, h: Int, epoch: Int) -> Scalar[DTYPE]:
    """Row `t` carries its index in column 0 and the epoch in column 1, so a
    row landed at the wrong position or from the wrong epoch is named in the
    failure; the period-7 rest catches column shifts, since 7 divides no
    block or chunk size here."""
    if h == 0:
        return Scalar[DTYPE](t + 1)
    if h == 1:
        return Scalar[DTYPE](epoch + 1)
    return Scalar[DTYPE](((t + h + epoch) % 7) + 1)


def _check_rows(
    host: ImmPointer[Scalar[DTYPE], _],
    what: StaticString,
    rank: Int,
    epoch: Int,
    first_row: Int,
    nrows: Int,
    host_row0: Int,
) raises -> Int:
    """Counts mismatches of rows `[host_row0, host_row0 + nrows)` of `host`
    against `x` rows `[first_row, first_row + nrows)`."""
    var errors = 0
    for j in range(nrows):
        for h in range(HIDDEN):
            var got = host.unsafe_offset((host_row0 + j) * HIDDEN + h)[]
            var want = _x_value(first_row + j, h, epoch)
            if got != want:
                if errors < 4:
                    print(
                        "  MISMATCH",
                        what,
                        "rank",
                        rank,
                        "epoch",
                        epoch,
                        "row",
                        host_row0 + j,
                        "col",
                        h,
                        "got",
                        got,
                        "want",
                        want,
                    )
                errors += 1
    return errors


def _run_ladder_step(
    dev_ctxs: DeviceContextArray,
    total_rows: Int,
    mut ar_in: Array[DeviceBuffer[DTYPE], NUM_DEVICES],
    mut ar_out: Array[DeviceBuffer[DTYPE], (EPOCHS - 1) * NUM_DEVICES],
) raises -> Int:
    comptime n = EPOCHS * NUM_DEVICES
    comptime row_bytes = HIDDEN * 2
    var p_rows = sp_rows(total_rows, NUM_DEVICES)

    var x = _alloc_bufs[DTYPE, n](dev_ctxs, total_rows * HIDDEN)
    var x_sp = _alloc_bufs[DTYPE, n](dev_ctxs, p_rows * HIDDEN)
    var valid = _alloc_bufs[DType.uint32, n](dev_ctxs, 1)
    var out = _alloc_bufs[DTYPE, n](dev_ctxs, total_rows * HIDDEN)

    # Also receives the AR_NELEMS-element allreduce readback below.
    var host = List(
        length=max(total_rows * HIDDEN, AR_NELEMS), fill=Scalar[DTYPE](-1)
    )
    var host_u32 = List(length=1, fill=UInt32(0xFFFFFFFF))

    # Poison everything the call writes: padding must come back zero and
    # every output row overwritten.
    for k in range(n):
        dev_ctxs[k % NUM_DEVICES].enqueue_copy(x_sp[k], host)
        dev_ctxs[k % NUM_DEVICES].enqueue_copy(out[k], host)
        dev_ctxs[k % NUM_DEVICES].enqueue_copy(valid[k], host_u32)
    _sync_all(dev_ctxs)

    # Every rank holds the same full `x`, as the residual does before a split.
    for e in range(EPOCHS):
        for t in range(total_rows):
            for h in range(HIDDEN):
                host[t * HIDDEN + h] = _x_value(t, h, e)
        for r in range(NUM_DEVICES):
            dev_ctxs[r].enqueue_copy(x[e * NUM_DEVICES + r], host)
        _sync_all(dev_ctxs)

    var ar_in_ptrs = qshmem_test_ptrs(ar_in)
    var counts = Array[Int, NUM_DEVICES](fill=AR_NELEMS)
    for e in range(EPOCHS):
        for r in range(NUM_DEVICES):
            var k = e * NUM_DEVICES + r
            sp_split_rank(
                x_sp[k]
                .unsafe_ptr()
                .unsafe_bitcast[UInt8]()
                .as_unsafe_any_origin(),
                valid[k].unsafe_ptr().as_unsafe_any_origin(),
                x[k]
                .unsafe_ptr()
                .unsafe_bitcast[UInt8]()
                .as_unsafe_any_origin(),
                total_rows,
                row_bytes,
                r,
                NUM_DEVICES,
                dev_ctxs[r],
            )
        for r in range(NUM_DEVICES):
            var k = e * NUM_DEVICES + r
            qshmem_sp_allgather_rank[DTYPE](
                _none_ptr(out[k]),
                _none_ptr(x_sp[k]),
                p_rows,
                total_rows,
                HIDDEN,
                UInt32(r),
                UInt32(NUM_DEVICES),
                dev_ctxs[r],
            )
        if e + 1 < EPOCHS:
            comptime RawPtr = MutPointer[NoneType, MutAnyOrigin]
            var ar_out_ptrs = Array[RawPtr, NUM_DEVICES](
                fill_with=lambda i {ref ar_out, imm}: _none_ptr(
                    ar_out[e * NUM_DEVICES + i]
                )
            )
            qshmem_allreduce_1stage[DTYPE](
                ar_in_ptrs, ar_out_ptrs, counts, dev_ctxs
            )
    _sync_all(dev_ctxs)

    var errors = 0
    for e in range(EPOCHS):
        for r in range(NUM_DEVICES):
            var k = e * NUM_DEVICES + r
            dev_ctxs[r].enqueue_copy(host, out[k])
            dev_ctxs[r].synchronize()
            errors += _check_rows(
                host.unsafe_ptr(), "out", r, e, 0, total_rows, 0
            )

            var v = sp_valid_rows(r, p_rows, total_rows)
            dev_ctxs[r].enqueue_copy(host_u32, valid[k])
            dev_ctxs[r].enqueue_copy(host, x_sp[k])
            dev_ctxs[r].synchronize()
            if Int(host_u32[0]) != v:
                print("  MISMATCH valid_rows rank", r, "got", host_u32[0])
                errors += 1
            errors += _check_rows(
                host.unsafe_ptr(), "x_sp", r, e, r * p_rows, v, 0
            )
            for i in range(v * HIDDEN, p_rows * HIDDEN):
                if host[i] != 0:
                    errors += 1

    # Ranks contribute 1..4 everywhere, so every element sums to 10.
    for k in range((EPOCHS - 1) * NUM_DEVICES):
        dev_ctxs[k % NUM_DEVICES].enqueue_copy(host, ar_out[k])
        dev_ctxs[k % NUM_DEVICES].synchronize()
        for i in range(AR_NELEMS):
            if host[i] != Scalar[DTYPE](10):
                errors += 1

    _ = x^
    _ = x_sp^
    _ = valid^
    _ = out^
    return errors


def _case_allgather_ladder(
    dev_ctxs: DeviceContextArray, cfg: QshmemEpConfig
) raises:
    print("\n==== sp.split + sp.allgather: 4-PE epoch ladder ====")
    var ar_in = _alloc_bufs[DTYPE, NUM_DEVICES](dev_ctxs, AR_NELEMS)
    var ar_out = _alloc_bufs[DTYPE, (EPOCHS - 1) * NUM_DEVICES](
        dev_ctxs, AR_NELEMS
    )
    var host = List(length=AR_NELEMS, fill=Scalar[DTYPE](0))
    for r in range(NUM_DEVICES):
        for i in range(AR_NELEMS):
            host[i] = Scalar[DTYPE](r + 1)
        dev_ctxs[r].enqueue_copy(ar_in[r], host)
        dev_ctxs[r].synchronize()

    # The allreduce writes its payload size into its header only when the
    # size changes, under a drain; doing it once here keeps that drain out of
    # the ladder, whose epochs must run with no host synchronization.
    comptime RawPtr = MutPointer[NoneType, MutAnyOrigin]
    var ar_out_ptrs = Array[RawPtr, NUM_DEVICES](
        fill_with=lambda i {ref}: _none_ptr(ar_out[i])
    )
    qshmem_allreduce_1stage[DTYPE](
        qshmem_test_ptrs(ar_in),
        ar_out_ptrs,
        Array[Int, NUM_DEVICES](fill=AR_NELEMS),
        dev_ctxs,
    )
    _sync_all(dev_ctxs)

    var sizes: Array[Int, 3] = [1, 5, NUM_DEVICES * cfg.max_tokens_per_rank]
    var calls = 0
    for step in range(3):
        var total_rows = sizes[step]
        print(
            "  S =",
            total_rows,
            " P =",
            sp_rows(total_rows, NUM_DEVICES),
            " valid rows per rank:",
            sp_valid_rows(0, sp_rows(total_rows, NUM_DEVICES), total_rows),
            sp_valid_rows(1, sp_rows(total_rows, NUM_DEVICES), total_rows),
            sp_valid_rows(2, sp_rows(total_rows, NUM_DEVICES), total_rows),
            sp_valid_rows(3, sp_rows(total_rows, NUM_DEVICES), total_rows),
        )
        var errors = _run_ladder_step(dev_ctxs, total_rows, ar_in, ar_out)
        calls += EPOCHS
        var progress = qshmem_sp_read_progress[NUM_DEVICES](dev_ctxs)
        var seqs = qshmem_sp_read_header_word[NUM_DEVICES](
            dev_ctxs, _SP_HDR_AG_SEQ
        )
        for r in range(NUM_DEVICES):
            if progress[r] != _AR_PROGRESS_DONE or Int(seqs[r]) != calls:
                print(
                    "  rank",
                    r,
                    "progress",
                    progress[r],
                    "sequence",
                    seqs[r],
                    "expected",
                    _AR_PROGRESS_DONE,
                    calls,
                )
                errors += 1
        print("    errors:", errors)
        assert_equal(errors, 0)

    _ = ar_in^
    _ = ar_out^
    print("PASS")


# ===-----------------------------------------------------------------------===#
# Case: reduce-scatter ladder
# ===-----------------------------------------------------------------------===#


def _rs_value(rank: Int, row: Int, h: Int, epoch: Int) -> Scalar[DTYPE]:
    var v = (rank * 7919 + row * 131 + h * 31 + epoch * 17) % 2048 - 1024
    return Scalar[DTYPE](Float32(v) / 256.0)


def _rs_sum(owner: Int, row: Int, h: Int, epoch: Int) -> Scalar[DTYPE]:
    """Row `row` of the sum as `owner` computes it."""
    var acc = _rs_value(owner, row, h, epoch).cast[DType.float32]()
    for p in range(NUM_DEVICES):
        if p != owner:
            acc += _rs_value(p, row, h, epoch).cast[DType.float32]()
    return acc.cast[DTYPE]()


def _run_rs_step(
    dev_ctxs: DeviceContextArray, total_rows: Int, mut rs_calls: Int
) raises -> Int:
    comptime n = EPOCHS * NUM_DEVICES
    var p_rows = sp_rows(total_rows, NUM_DEVICES)
    var x = _alloc_bufs[DTYPE, n](dev_ctxs, total_rows * HIDDEN)
    var x_sp = _alloc_bufs[DTYPE, n](dev_ctxs, p_rows * HIDDEN)
    var full = _alloc_bufs[DTYPE, n](dev_ctxs, total_rows * HIDDEN)
    var host = List(length=total_rows * HIDDEN, fill=Scalar[DTYPE](-1))

    for k in range(n):
        dev_ctxs[k % NUM_DEVICES].enqueue_copy(x_sp[k], host)
        dev_ctxs[k % NUM_DEVICES].enqueue_copy(full[k], host)
    _sync_all(dev_ctxs)
    for k in range(n):
        var e, r = divmod(k, NUM_DEVICES)
        for row in range(total_rows):
            for h in range(HIDDEN):
                host[row * HIDDEN + h] = _rs_value(r, row, h, e)
        dev_ctxs[r].enqueue_copy(x[k], host)
        dev_ctxs[r].synchronize()

    for e in range(EPOCHS):
        for r in range(NUM_DEVICES):
            var k = e * NUM_DEVICES + r
            qshmem_sp_reduce_scatter_rank[DTYPE](
                _none_ptr(x_sp[k]),
                _none_ptr(x[k]),
                p_rows,
                total_rows,
                HIDDEN,
                UInt32(r),
                UInt32(NUM_DEVICES),
                dev_ctxs[r],
            )
        for r in range(NUM_DEVICES):
            var k = e * NUM_DEVICES + r
            qshmem_sp_allgather_rank[DTYPE](
                _none_ptr(full[k]),
                _none_ptr(x_sp[k]),
                p_rows,
                total_rows,
                HIDDEN,
                UInt32(r),
                UInt32(NUM_DEVICES),
                dev_ctxs[r],
            )
    _sync_all(dev_ctxs)
    rs_calls += EPOCHS

    var errors = 0
    for k in range(n):
        var e, r = divmod(k, NUM_DEVICES)
        var v = sp_valid_rows(r, p_rows, total_rows)
        dev_ctxs[r].enqueue_copy(host, x_sp[k])
        dev_ctxs[r].synchronize()
        var bits = host.unsafe_ptr().unsafe_bitcast[UInt16]()
        for t in range(p_rows):
            for h in range(HIDDEN):
                var ok: Bool
                if t < v:
                    ok = host[t * HIDDEN + h] == _rs_sum(
                        r, r * p_rows + t, h, e
                    )
                else:
                    ok = bits.unsafe_offset(t * HIDDEN + h)[] == 0
                if not ok:
                    if errors < 4:
                        print(
                            "  MISMATCH x_sp rank",
                            r,
                            "epoch",
                            e,
                            "row",
                            t,
                            "col",
                            h,
                            "got",
                            host[t * HIDDEN + h],
                        )
                    errors += 1
                    break
        dev_ctxs[r].enqueue_copy(host, full[k])
        dev_ctxs[r].synchronize()
        for row in range(total_rows):
            var owner = row // p_rows
            for h in range(HIDDEN):
                if host[row * HIDDEN + h] != _rs_sum(owner, row, h, e):
                    if errors < 4:
                        print(
                            "  MISMATCH sum rank",
                            r,
                            "epoch",
                            e,
                            "row",
                            row,
                            "col",
                            h,
                            "got",
                            host[row * HIDDEN + h],
                        )
                    errors += 1
                    break

    var progress = qshmem_sp_read_progress[NUM_DEVICES](
        dev_ctxs, reduce_scatter=True
    )
    var gather_progress = qshmem_sp_read_progress[NUM_DEVICES](dev_ctxs)
    var seqs = qshmem_sp_read_header_word[NUM_DEVICES](dev_ctxs, _SP_HDR_RS_SEQ)
    for r in range(NUM_DEVICES):
        if (
            progress[r] != _AR_PROGRESS_DONE
            or gather_progress[r] != _AR_PROGRESS_DONE
            or Int(seqs[r]) != rs_calls
        ):
            print(
                "  rank",
                r,
                "progress",
                progress[r],
                "reduce-scatter sequence",
                seqs[r],
                "expected",
                _AR_PROGRESS_DONE,
                rs_calls,
            )
            errors += 1
    _ = x^
    _ = x_sp^
    _ = full^
    return errors


def _case_reduce_scatter_ladder(
    dev_ctxs: DeviceContextArray, cfg: QshmemEpConfig
) raises:
    print("\n==== sp.reduce_scatter + sp.allgather: 4-PE epoch ladder ====")
    var sizes: Array[Int, 3] = [1, 5, NUM_DEVICES * cfg.max_tokens_per_rank]
    var rs_calls = 0
    for step in range(3):
        var total_rows = sizes[step]
        var p_rows = sp_rows(total_rows, NUM_DEVICES)
        print(
            "  S =",
            total_rows,
            " P =",
            p_rows,
            " valid rows per rank:",
            sp_valid_rows(0, p_rows, total_rows),
            sp_valid_rows(1, p_rows, total_rows),
            sp_valid_rows(2, p_rows, total_rows),
            sp_valid_rows(3, p_rows, total_rows),
        )
        var errors = _run_rs_step(dev_ctxs, total_rows, rs_calls)
        print("    errors:", errors)
        assert_equal(errors, 0)
    print("PASS")


# ===-----------------------------------------------------------------------===#
# Runner
# ===-----------------------------------------------------------------------===#


def main() raises:
    if not qshmem_test_has_devices("test_qshmem_sp_4pe", NUM_DEVICES):
        print("\nALL CASES PASS")
        return

    var max_tokens = atol(getenv("QSHMEM_SP_TEST_MAX_TOKENS", "512"))
    var cfg = QshmemEpConfig(HIDDEN, TOP_K, N_EXPERTS, max_tokens)

    var ctx0 = DeviceContext.qaic(0)
    var ctx1 = DeviceContext.qaic(1)
    var ctx2 = DeviceContext.qaic(2)
    var ctx3 = DeviceContext.qaic(3)
    var dev_ctxs = DeviceContextArray[NUM_DEVICES, default_qaic_accelerator()](
        ctx0, ctx1, ctx2, ctx3
    )

    _case_ep_init(dev_ctxs, cfg)
    _case_allgather_ladder(dev_ctxs, cfg)
    _case_reduce_scatter_ladder(dev_ctxs, cfg)
    print("\nALL CASES PASS")
