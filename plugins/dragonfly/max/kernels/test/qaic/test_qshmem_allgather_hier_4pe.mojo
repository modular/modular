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

# mojo --target-accelerator=qaic:aic100 \
#      -I ~/modular/plugins/dragonfly/max/kernels/src \
#      ~/modular/plugins/dragonfly/max/kernels/test/qaic/test_qshmem_allgather_hier_4pe.mojo

"""Two-level allgathers over four ranks: groups {0, 1} and {2, 3}, then the
spaced groups {0, 2} and {1, 3}.

Its own file because a full four-rank qshmem set cannot share a process with
the split groups on the same SoCs (`_qshmem_set_for_rank` raises), so it cannot
join `test_qshmem_collectives_4pe`. It covers both gathers a graph reaches: the
concatenating one, including the shapes that make it chain several calls, and
the discrete one that `mo.distributed.allgather` takes.

Every element carries its rank and position, all exact in fp16, so a piece
landing in the wrong rank's columns, or a row in the wrong place, changes a
checked value.

Skips if fewer than 4 QAIC devices are visible. `manual` + `exclusive`.
"""

from std.testing import assert_equal

from max.gpu.host import DeviceBuffer, DeviceContext, DeviceContextArray
from qaic_max._qaic_target_info import default_qaic_accelerator

from builtin_kernels.qaic.allgather import (
    _qshmem_allgather_concat_hier,
    _qshmem_allgather_hier,
)
from builtin_kernels.qaic.qshmem_allreduce import (
    QSHMEM_ALLGATHER_MAX_ELEMS,
)

from qshmem_test_utils import (
    qshmem_test_contexts,
    qshmem_test_has_devices,
    qshmem_test_ptrs,
)

comptime N: Int = 4
comptime GROUP: Int = 2
comptime DTYPE: DType = DType.float16


def _value(rank: Int, i: Int) -> Scalar[DTYPE]:
    return Scalar[DTYPE]((i + 7 * rank) % 256 + 256 * rank)


def _case_concat(
    dev_ctxs: DeviceContextArray[N, default_qaic_accelerator()],
    rows: Int,
    piece_row: Int,
) raises:
    """Gathers `rows x piece_row` pieces into `rows x (N * piece_row)` and
    compares with the concatenation along the last axis."""
    var piece = rows * piece_row
    var host = List(length=piece * N, fill=Scalar[DTYPE](0))

    def make_in_dev(i: Int) raises {mut host, imm} -> DeviceBuffer[DTYPE]:
        var b = dev_ctxs[i].enqueue_create_buffer[DTYPE](piece)
        for j in range(piece):
            host[j] = _value(i, j)
        dev_ctxs[i].enqueue_copy(b, host)
        return b^

    var in_devs = Array[DeviceBuffer[DTYPE], N](fill_with=make_in_dev)

    def make_out_dev(i: Int) raises {mut host, imm} -> DeviceBuffer[DTYPE]:
        var b = dev_ctxs[i].enqueue_create_buffer[DTYPE](piece * N)
        for j in range(piece * N):
            host[j] = Scalar[DTYPE](-1)
        dev_ctxs[i].enqueue_copy(b, host)
        return b^

    var out_devs = Array[DeviceBuffer[DTYPE], N](fill_with=make_out_dev)
    for i in range(N):
        dev_ctxs[i].synchronize()

    _qshmem_allgather_concat_hier[DTYPE, GROUP](
        qshmem_test_ptrs(in_devs),
        qshmem_test_ptrs(out_devs),
        rows,
        piece_row,
        dev_ctxs,
    )

    var errors = 0
    for d in range(N):
        dev_ctxs[d].synchronize()
        dev_ctxs[d].enqueue_copy(host, out_devs[d])
        dev_ctxs[d].synchronize()
        for row in range(rows):
            for r in range(N):
                for c in range(piece_row):
                    var got = host[(row * N + r) * piece_row + c]
                    if got != _value(r, row * piece_row + c):
                        errors += 1
    print("  concat", rows, "x", piece_row, "errors:", errors)
    assert_equal(errors, 0)


def _case_discrete(
    dev_ctxs: DeviceContextArray[N, default_qaic_accelerator()], nelems: Int
) raises:
    """Gathers `nelems` elements per rank into one buffer per (device, rank)."""
    var host = List(length=nelems, fill=Scalar[DTYPE](0))
    var counts = Array[Int, N](fill=nelems)

    def make_in_dev(i: Int) raises {mut host, imm} -> DeviceBuffer[DTYPE]:
        var b = dev_ctxs[i].enqueue_create_buffer[DTYPE](nelems)
        for j in range(nelems):
            host[j] = _value(i, j)
        dev_ctxs[i].enqueue_copy(b, host)
        return b^

    var in_devs = Array[DeviceBuffer[DTYPE], N](fill_with=make_in_dev)

    # Element `i` is device `i // N`'s buffer for rank `i % N`.
    def make_out_dev(i: Int) raises {mut host, imm} -> DeviceBuffer[DTYPE]:
        var b = dev_ctxs[i // N].enqueue_create_buffer[DTYPE](nelems)
        for j in range(nelems):
            host[j] = Scalar[DTYPE](-1)
        dev_ctxs[i // N].enqueue_copy(b, host)
        return b^

    var out_devs = Array[DeviceBuffer[DTYPE], N * N](fill_with=make_out_dev)
    for i in range(N):
        dev_ctxs[i].synchronize()

    comptime RawPtr = MutPointer[NoneType, MutAnyOrigin]
    var out_ptrs = Array[RawPtr, N * N](
        fill_with=lambda i {ref}: out_devs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    _qshmem_allgather_hier[DTYPE, GROUP](
        qshmem_test_ptrs(in_devs), out_ptrs, counts, dev_ctxs
    )

    var errors = 0
    for d in range(N):
        dev_ctxs[d].synchronize()
        for r in range(N):
            dev_ctxs[d].enqueue_copy(host, out_devs[d * N + r])
            dev_ctxs[d].synchronize()
            for j in range(nelems):
                if host[j] != _value(r, j):
                    errors += 1
    print("  discrete", nelems, "errors:", errors)
    assert_equal(errors, 0)


def main() raises:
    if not qshmem_test_has_devices("test_qshmem_allgather_hier_4pe", N):
        return
    var dev_ctxs = qshmem_test_contexts[N]()

    print("==== two-level allgather concat ====")
    # An axis-0 gather, rows off any vector boundary, a block that fills a
    # slot at the inner level but not the outer one, and one row wider than
    # a slot (column chunks at both levels).
    _case_concat(dev_ctxs, 1, 100)
    _case_concat(dev_ctxs, 4, 100)
    _case_concat(dev_ctxs, 5, 30000)
    _case_concat(dev_ctxs, 2, QSHMEM_ALLGATHER_MAX_ELEMS + 1000)

    print("==== two-level discrete allgather ====")
    _case_discrete(dev_ctxs, 100)
    _case_discrete(dev_ctxs, 65536)
    _case_discrete(dev_ctxs, QSHMEM_ALLGATHER_MAX_ELEMS + 1000)
    print("\nALL CASES PASS")
