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
"""`mo.distributed.allgather.concat` and `mo.distributed.allreduce.sum` with
`group_size=2` on four ranks: two independent groups, as two data-parallel
replicas run them.

Each group gets its own shape and data, and one case leaves a group idle. The
results are checked against a host reference per group; an idle group's
outputs and, after a shape mismatch in group 1, group 0's outputs must keep
their sentinel. The values are small integers, so the fp16 sums are exact.

Skips if fewer than 4 QAIC devices are visible. `manual` + `exclusive`.
"""

from std.testing import assert_equal, assert_raises

from extensibility import Input, Output, TensorTuple, TileTensorable
from layout import RowMajorLayout, TensorLayout, TileTensor, row_major
from layout.coord import Coord, DynamicCoord
from max.gpu.host import DeviceBuffer, DeviceContextArray
from qaic_max._qaic_target_info import default_qaic_accelerator

from builtin_kernels.qaic.allgather import DistributedAllGatherConcat
from builtin_kernels.qaic.allreduce import DistributedAllReduceSum

from qshmem_test_utils import qshmem_test_contexts, qshmem_test_has_devices

comptime N_PES: Int = 4
comptime GROUP: Int = 2
comptime COLS: Int = 4
comptime DT: DType = DType.float16
comptime SENTINEL = Scalar[DT](-1000)
comptime L2 = RowMajorLayout[*DynamicCoord[.int, 2].Ts]
comptime Contexts = DeviceContextArray[N_PES, default_qaic_accelerator()]


@fieldwise_init
struct Operand(
    ImplicitlyCopyable, Input, Output, RegisterPassable, TileTensorable
):
    """A device buffer as a registration's rank-2 tensor argument."""

    comptime dtype: DType = DT
    comptime rank: Int = 2
    comptime __shape_types = L2.__shape_types
    comptime _shape_types = L2._shape_types
    comptime LayoutType: TensorLayout = L2
    comptime alignment: Int = 16
    comptime mut: Bool = True

    var tile: TileTensor[DT, L2, MutUnsafeUntrackedOrigin]

    def shape(self) -> Coord[*Self._shape_types]:
        return self.tile.layout.shape_coord()

    def layout(self) -> Self.LayoutType:
        return self.tile.layout

    def _to_tile_tensor(
        self,
    ) -> TileTensor[
        Self.dtype,
        LayoutType=Self.LayoutType,
        origin=MutUnsafeUntrackedOrigin,
        Engine=Self.Engine,
    ]:
        return rebind[
            TileTensor[
                Self.dtype,
                LayoutType=Self.LayoutType,
                origin=MutUnsafeUntrackedOrigin,
                Engine=Self.Engine,
            ]
        ](self.tile)


def _operand(buf: DeviceBuffer[DT], rows: Int, cols: Int) -> Operand:
    var ptr = (
        buf.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    return {TileTensor(ptr, row_major(DynamicCoord[.int, 2](rows, cols)))}


def _value(tag: Int, g: Int, j: Int, i: Int) -> Scalar[DT]:
    """Rank `j` of group `g`'s element `i`: an integer in [-30, 30]."""
    return Scalar[DT](Float64(((tag * 7 + g * 3 + j) * 13 + i) % 61 - 30))


def _upload(
    ctxs: Contexts, d: Int, var host: List[Scalar[DT]]
) raises -> DeviceBuffer[DT]:
    var buf = ctxs[d].enqueue_create_buffer[DT](len(host))
    ctxs[d].enqueue_copy(buf, host)
    # The copy reads `host` asynchronously.
    ctxs[d].synchronize()
    return buf


def _inputs(
    ctxs: Contexts, tag: Int, counts: List[Int]
) raises -> List[DeviceBuffer[DT]]:
    """Each rank's input; a zero count still gets one element."""
    var bufs = List[DeviceBuffer[DT]]()
    for d in range(N_PES):
        var g = d // GROUP
        var host = List(length=max(1, counts[g]), fill=SENTINEL)
        for i in range(counts[g]):
            host[i] = _value(tag, g, d % GROUP, i)
        bufs.append(_upload(ctxs, d, host^))
    return bufs^


def _sentinels(
    ctxs: Contexts, counts: List[Int]
) raises -> List[DeviceBuffer[DT]]:
    var bufs = List[DeviceBuffer[DT]]()
    for d in range(N_PES):
        var n = max(1, counts[d // GROUP])
        bufs.append(_upload(ctxs, d, List(length=n, fill=SENTINEL)))
    return bufs^


def _read(
    ctxs: Contexts, d: Int, buf: DeviceBuffer[DT], n: Int
) raises -> List[Scalar[DT]]:
    var host = List(length=n, fill=Scalar[DT](0))
    ctxs[d].enqueue_copy(host, buf)
    ctxs[d].synchronize()
    return host^


def _count_wrong(
    ctxs: Contexts,
    name: StaticString,
    outs: List[DeviceBuffer[DT]],
    want: List[List[Scalar[DT]]],
) raises -> Int:
    var errors = 0
    for d in range(N_PES):
        var got = _read(ctxs, d, outs[d], len(want[d]))
        for i in range(len(want[d])):
            if got[i] != want[d][i]:
                if errors < 8:
                    print(
                        "  MISMATCH",
                        name,
                        "rank",
                        d,
                        "elem",
                        i,
                        "got",
                        got[i],
                        "want",
                        want[d][i],
                    )
                errors += 1
    print("  ", name, "errors", errors, flush=True)
    return errors


def _gather_want(tag: Int, rows: List[Int]) -> List[List[Scalar[DT]]]:
    """Each device's concatenation of its group's inputs, or the sentinel
    for an idle group."""
    var want = List[List[Scalar[DT]]]()
    for d in range(N_PES):
        var g = d // GROUP
        var n = rows[g] * COLS
        var w = List(length=max(1, n * GROUP), fill=SENTINEL)
        for j in range(GROUP):
            for i in range(n):
                w[j * n + i] = _value(tag, g, j, i)
        want.append(w^)
    return want^


def _allgather(
    ctxs: Contexts,
    ins: List[DeviceBuffer[DT]],
    outs: List[DeviceBuffer[DT]],
    in_rows: List[Int],
    out_rows: List[Int],
) raises:
    """Gathers along axis 0; `in_rows` and `out_rows` are per device."""
    DistributedAllGatherConcat.execute[
        _trace_name="", axis=0, group_size=GROUP
    ](
        TensorTuple(
            _operand(outs[0], out_rows[0], COLS),
            _operand(outs[1], out_rows[1], COLS),
            _operand(outs[2], out_rows[2], COLS),
            _operand(outs[3], out_rows[3], COLS),
        ),
        TensorTuple(
            _operand(ins[0], in_rows[0], COLS),
            _operand(ins[1], in_rows[1], COLS),
            _operand(ins[2], in_rows[2], COLS),
            _operand(ins[3], in_rows[3], COLS),
        ),
        TensorTuple(),
        ctxs,
    )
    for d in range(N_PES):
        ctxs[d].synchronize()


def _run_allgather(
    ctxs: Contexts, tag: Int, name: StaticString, rows: List[Int]
) raises -> Int:
    """Group `g` gathers `rows[g]` rows per rank."""
    var ins = _inputs(ctxs, tag, [rows[0] * COLS, rows[1] * COLS])
    var outs = _sentinels(
        ctxs, [rows[0] * COLS * GROUP, rows[1] * COLS * GROUP]
    )
    var in_rows: List[Int] = [rows[0], rows[0], rows[1], rows[1]]
    var out_rows: List[Int] = [x * GROUP for x in in_rows]
    _allgather(ctxs, ins, outs, in_rows, out_rows)
    return _count_wrong(ctxs, name, outs, _gather_want(tag, rows))


def _run_mismatch(ctxs: Contexts, tag: Int) raises -> Int:
    """A shape mismatch in group 1 raises before group 0 launches."""
    var rows: List[Int] = [3, 2]
    var ins = _inputs(ctxs, tag, [rows[0] * COLS, (rows[1] + 1) * COLS])
    var outs = _sentinels(
        ctxs, [rows[0] * COLS * GROUP, (rows[1] + 1) * COLS * GROUP]
    )
    var in_rows: List[Int] = [rows[0], rows[0], rows[1], rows[1] + 1]
    var out_rows: List[Int] = [
        x * GROUP for x in [rows[0], rows[0], rows[1], rows[1]]
    ]
    with assert_raises(contains="every input of a group must have the same"):
        _allgather(ctxs, ins, outs, in_rows, out_rows)
    var want = List[List[Scalar[DT]]]()
    for d in range(N_PES):
        var n = rows[d // GROUP] * COLS * GROUP
        want.append(List(length=n, fill=SENTINEL))
    return _count_wrong(ctxs, "allgather mismatch untouched", outs, want)


def _run_allreduce(
    ctxs: Contexts, tag: Int, name: StaticString, counts: List[Int]
) raises -> Int:
    """Group `g` sums `counts[g]` elements per rank."""
    var ins = _inputs(ctxs, tag, counts)
    var outs = _sentinels(ctxs, counts)
    var n: List[Int] = [counts[0], counts[0], counts[1], counts[1]]
    DistributedAllReduceSum.execute[_trace_name="", group_size=GROUP](
        TensorTuple(
            _operand(outs[0], 1, n[0]),
            _operand(outs[1], 1, n[1]),
            _operand(outs[2], 1, n[2]),
            _operand(outs[3], 1, n[3]),
        ),
        TensorTuple(
            _operand(ins[0], 1, n[0]),
            _operand(ins[1], 1, n[1]),
            _operand(ins[2], 1, n[2]),
            _operand(ins[3], 1, n[3]),
        ),
        TensorTuple(),
        ctxs,
    )
    for d in range(N_PES):
        ctxs[d].synchronize()
    var want = List[List[Scalar[DT]]]()
    for d in range(N_PES):
        var g = d // GROUP
        var w = List(length=max(1, counts[g]), fill=SENTINEL)
        for i in range(counts[g]):
            w[i] = _value(tag, g, 0, i) + _value(tag, g, 1, i)
        want.append(w^)
    return _count_wrong(ctxs, name, outs, want)


def main() raises:
    if not qshmem_test_has_devices("test_grouped_collectives_4pe", N_PES):
        return
    var ctxs = qshmem_test_contexts[N_PES]()
    var errors = _run_allgather(ctxs, 1, "allgather rows 3/5", [3, 5])
    errors += _run_allgather(ctxs, 2, "allgather group 0 idle", [0, 4])
    errors += _run_allgather(ctxs, 3, "allgather group 1 idle", [2, 0])
    errors += _run_mismatch(ctxs, 4)
    errors += _run_allreduce(ctxs, 5, "allreduce counts 6/10", [6, 10])
    errors += _run_allreduce(ctxs, 6, "allreduce group 0 idle", [0, 8])
    print("grouped collectives:", "PASS" if errors == 0 else "FAIL")
    assert_equal(errors, 0)
