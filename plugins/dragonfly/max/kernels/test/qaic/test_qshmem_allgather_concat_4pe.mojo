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
#      ~/modular/plugins/dragonfly/max/kernels/test/qaic/test_qshmem_allgather_concat_4pe.mojo

"""The concatenating allgather over four ranks, with a different row count on
every launch.

The row count is a launch argument, so a new shape must not drain the host.
Each call is checked bit-exact against a host reference. A block past one slot
chains launches with different row counts: a row chain ends in a short tail,
and a row wider than a slot runs as a column chain.

Apart from `test_qshmem_collectives_4pe`, so a failure in another collective
does not hide this one.

Skips if fewer than 4 QAIC devices are visible. `manual` + `exclusive`.
"""

from std.testing import assert_equal

from max.gpu.host import DeviceBuffer, DeviceContextArray
from qaic_max._qaic_target_info import default_qaic_accelerator

from builtin_kernels.qaic.qshmem_allreduce import (
    QSHMEM_ALLGATHER_MAX_ELEMS,
    qshmem_allgather_concat,
    qshmem_drain_count,
)

from qshmem_test_utils import (
    qshmem_test_contexts,
    qshmem_test_has_devices,
    qshmem_test_ptrs,
)

comptime NUM_DEVICES: Int = 4
comptime DTYPE: DType = DType.float16


def _drains() -> Array[Int, NUM_DEVICES]:
    var d = Array[Int, NUM_DEVICES](fill=0)
    for i in range(NUM_DEVICES):
        d[i] = qshmem_drain_count(NUM_DEVICES, 0, i)
    return d^


def _assert_no_drains(before: Array[Int, NUM_DEVICES]) raises:
    for i in range(NUM_DEVICES):
        var delta = qshmem_drain_count(NUM_DEVICES, 0, i) - before[i]
        print("    rank", i, "host drains:", delta)
        assert_equal(delta, 0)


def _agc_value(rank: Int, row: Int, c: Int, salt: Int) -> Scalar[DTYPE]:
    return Scalar[DTYPE]((row * 5 + c) % 61 + 64 * rank + salt)


def _agc_once(
    dev_ctxs: DeviceContextArray[NUM_DEVICES, default_qaic_accelerator()],
    rows: Int,
    piece_row: Int,
    salt: Int,
) raises -> Int:
    var piece = rows * piece_row
    var host = List(length=piece * NUM_DEVICES, fill=Scalar[DTYPE](0))

    def make_in_dev(i: Int) raises {mut host, imm} -> DeviceBuffer[DTYPE]:
        var b = dev_ctxs[i].enqueue_create_buffer[DTYPE](piece)
        for row in range(rows):
            for c in range(piece_row):
                host[row * piece_row + c] = _agc_value(i, row, c, salt)
        dev_ctxs[i].enqueue_copy(b, host)
        return b^

    var in_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_in_dev)

    def make_out_dev(i: Int) raises {mut host, imm} -> DeviceBuffer[DTYPE]:
        var b = dev_ctxs[i].enqueue_create_buffer[DTYPE](piece * NUM_DEVICES)
        for j in range(piece * NUM_DEVICES):
            host[j] = Scalar[DTYPE](-1)
        dev_ctxs[i].enqueue_copy(b, host)
        return b^

    var out_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](
        fill_with=make_out_dev
    )
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    qshmem_allgather_concat[DTYPE](
        qshmem_test_ptrs(in_devs),
        qshmem_test_ptrs(out_devs),
        rows,
        piece_row,
        dev_ctxs,
    )

    var errors = 0
    for d in range(NUM_DEVICES):
        dev_ctxs[d].synchronize()
        dev_ctxs[d].enqueue_copy(host, out_devs[d])
        dev_ctxs[d].synchronize()
        for row in range(rows):
            for r in range(NUM_DEVICES):
                for c in range(piece_row):
                    var got = host[(row * NUM_DEVICES + r) * piece_row + c]
                    if got != _agc_value(r, row, c, salt):
                        errors += 1
    return errors


def main() raises:
    print(
        "\n==== qshmem allgather concat: ",
        NUM_DEVICES,
        "-PE changing row counts ====",
    )
    if not qshmem_test_has_devices(
        "test_qshmem_allgather_concat_4pe", NUM_DEVICES
    ):
        return
    var dev_ctxs = qshmem_test_contexts[NUM_DEVICES]()

    # The first call builds the set; drains are counted from there on.
    assert_equal(_agc_once(dev_ctxs, 1, 320, 0), 0)

    # A one-row gather, rows off any vector boundary, a row chain of 2, 2
    # and 1 rows, and a row wider than a slot (a column chain).
    var rows: List[Int] = [1, 4, 5, 2]
    var piece_rows: List[Int] = [
        320,
        100,
        QSHMEM_ALLGATHER_MAX_ELEMS // 3 + 1,
        QSHMEM_ALLGATHER_MAX_ELEMS + 1000,
    ]
    var before = _drains()
    for step in range(2 * len(rows)):
        var k = step % len(rows)
        var errors = _agc_once(dev_ctxs, rows[k], piece_rows[k], step % 4 + 1)
        print(
            "    call", step + 1, rows[k], "x", piece_rows[k], "errors:", errors
        )
        assert_equal(errors, 0)
    _assert_no_drains(before)

    print("PASS")
