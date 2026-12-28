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
# `glm53_moe_decode_kernel` as `moe.glm53.decode` launches it (with
# `overlap_loads`, the static widths and `prefetch_code`) against the same
# kernel without them on one SoC, bit for bit: the DeepSeek-V4.1-Flash TP8
# share (`sqrtsoftplus` router, `moe_sqrt_softplus_golden.py`) at 1 and 4 rows
# and the GLM-5.3-Flash TP8 share (sigmoid router, `glm53_moe_golden.py`) at 1
# and 8 rows. The first share's down grids are 288 wide, so their last
# chunk is padded. Before every launch of the op's configuration its output
# and fp16 scratch are poisoned, so a stage that skips a write fails the
# compare. The last one-row case of each share then relaunches `_REPEATS`
# times in the same context, each output equal to the reference.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_moe_decode_overlap.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer, DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.glm53.moe_decode import (
    glm53_moe_decode_kernel,
    glm53_moe_rows_per_pass,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _TILE_ROWS = 32
comptime _REPEATS = 100


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    return buffer^


def _p[
    dtype: DType
](mut buffer: DeviceBuffer[dtype]) -> Pointer[
    Scalar[dtype], MutUnsafeAnyOrigin
]:
    return buffer.unsafe_ptr().as_unsafe_any_origin()


def _host[
    dtype: DType
](
    ctx: DeviceContext, np: PythonObject, buf: DeviceBuffer[dtype], n: Int
) raises -> PythonObject:
    var out = np.empty(Python.list(n), String(dtype))
    ctx.enqueue_copy(out.ctypes.data.unsafe_get_as_pointer[dtype](), buf)
    ctx.synchronize()
    return out


struct _Scratch(Movable):
    """One launch's output and DDR scratch for `rows` rows."""

    var out: DeviceBuffer[DType.float16]
    var shared: DeviceBuffer[DType.float16]
    var partials: DeviceBuffer[DType.float16]
    var scores: DeviceBuffer[DType.float32]
    var router_idx: DeviceBuffer[DType.int32]
    var router_weight: DeviceBuffer[DType.float16]
    var esi: DeviceBuffer[DType.uint32]
    var eid: DeviceBuffer[DType.int32]
    var restore: DeviceBuffer[DType.uint32]
    var teo: DeviceBuffer[DType.uint32]
    var expert_in: DeviceBuffer[DType.float16]
    var gu_s: DeviceBuffer[DType.float16]
    var gu_e: DeviceBuffer[DType.float16]

    def __init__(
        out self,
        ctx: DeviceContext,
        rows: Int,
        hidden: Int,
        E: Int,
        top_k: Int,
        inter: Int,
        moe_dim: Int,
    ) raises:
        var total = rows * top_k
        var n_shared = 2 * ((inter + _TILE_ROWS - 1) // _TILE_ROWS) * _TILE_ROWS
        var n_expert = (
            2 * ((moe_dim + _TILE_ROWS - 1) // _TILE_ROWS) * _TILE_ROWS
        )
        self.out = ctx.enqueue_create_buffer[.float16](rows * hidden)
        self.shared = ctx.enqueue_create_buffer[.float16](rows * hidden)
        self.partials = ctx.enqueue_create_buffer[.float16](total * hidden)
        self.scores = ctx.enqueue_create_buffer[.float32](rows * E)
        self.router_idx = ctx.enqueue_create_buffer[.int32](total)
        self.router_weight = ctx.enqueue_create_buffer[.float16](total)
        self.esi = ctx.enqueue_create_buffer[.uint32](E + 1)
        self.eid = ctx.enqueue_create_buffer[.int32](E)
        self.restore = ctx.enqueue_create_buffer[.uint32](total)
        self.teo = ctx.enqueue_create_buffer[.uint32](total)
        self.expert_in = ctx.enqueue_create_buffer[.float16](total * hidden)
        self.gu_s = ctx.enqueue_create_buffer[.float16](rows * n_shared)
        self.gu_e = ctx.enqueue_create_buffer[.float16](total * n_expert)

    def poison(mut self, ctx: DeviceContext) raises:
        ctx.enqueue_memset(self.out, Float16.max)
        ctx.enqueue_memset(self.shared, Float16.max)
        ctx.enqueue_memset(self.partials, Float16.max)
        ctx.enqueue_memset(self.expert_in, Float16.max)
        ctx.enqueue_memset(self.gu_s, Float16.max)
        ctx.enqueue_memset(self.gu_e, Float16.max)


def _run_config[
    top_k: Int,
    limit: Float32,
    scaling: Float32,
    sqrt_softplus: Bool,
    static_inter: Int,
    static_moe_dim: Int,
](
    ctx: DeviceContext,
    np: PythonObject,
    golden: PythonObject,
    name: String,
    cases: List[Tuple[Int, Int]],
) raises -> Bool:
    """Each case is `(rows, seed)`; the last one-row case repeats."""
    var hidden = Int(py=golden.HIDDEN)
    var E = Int(py=golden.EXPERTS)
    var inter = Int(py=golden.SHARED_DIM)
    var moe_dim = Int(py=golden.MOE_DIM)
    if inter != static_inter or moe_dim != static_moe_dim:
        raise Error(name, ": the golden's widths differ from the static ones")
    var rows_per_pass = glm53_moe_rows_per_pass(
        DRAGONFLY_NUM_CORES, E, top_k, hidden, inter, moe_dim
    )
    comptime plain = glm53_moe_decode_kernel[
        DRAGONFLY_NUM_CORES, top_k, limit, scaling, False, sqrt_softplus
    ]
    comptime overlap = glm53_moe_decode_kernel[
        DRAGONFLY_NUM_CORES,
        top_k,
        limit,
        scaling,
        False,
        sqrt_softplus,
        overlap_loads=True,
        static_inter=static_inter,
        static_moe_dim=static_moe_dim,
        prefetch_code=True,
    ]
    var plain_fn = ctx.compile_function[plain]()
    var overlap_fn = ctx.compile_function[overlap]()
    var all_ok = True
    for i in range(len(cases)):
        var rows = cases[i][0]
        var seed = cases[i][1]
        var inputs = golden.make_case(rows, seed)
        var x = _to_device[.float16](ctx, inputs["x"])
        var gw = _to_device[.float16](ctx, inputs["gate_weight"])
        var bias = _to_device[.float32](ctx, inputs["bias"])
        var sg = _to_device[.uint8](ctx, inputs["shared_gate"])
        var su = _to_device[.uint8](ctx, inputs["shared_up"])
        var sd = _to_device[.uint8](ctx, inputs["shared_down"])
        var eg = _to_device[.uint8](ctx, inputs["experts_gate"])
        var eu = _to_device[.uint8](ctx, inputs["experts_up"])
        var ed = _to_device[.uint8](ctx, inputs["experts_down"])
        var a = _Scratch(ctx, rows, hidden, E, top_k, inter, moe_dim)
        var b = _Scratch(ctx, rows, hidden, E, top_k, inter, moe_dim)
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
            plain_fn,
            _p(a.out),
            _p(a.shared),
            _p(a.partials),
            _p(a.scores),
            _p(a.router_idx),
            _p(a.router_weight),
            _p(a.esi),
            _p(a.eid),
            _p(a.restore),
            _p(a.teo),
            _p(a.expert_in),
            _p(a.gu_s),
            _p(a.gu_e),
            _p(x),
            _p(gw),
            _p(bias),
            _p(sg),
            _p(su),
            _p(sd),
            _p(eg),
            _p(eu),
            _p(ed),
            rows,
            rows_per_pass,
            E,
            hidden,
            inter,
            moe_dim,
        )
        var want = _host(ctx, np, a.out, rows * hidden).view("uint16")
        var last_one_row = rows == 1
        for j in range(i + 1, len(cases)):
            if cases[j][0] == 1:
                last_one_row = False
        var launches = _REPEATS if last_one_row else 1
        var case_ok = True
        for _ in range(launches):
            b.poison(ctx)
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                overlap_fn,
                _p(b.out),
                _p(b.shared),
                _p(b.partials),
                _p(b.scores),
                _p(b.router_idx),
                _p(b.router_weight),
                _p(b.esi),
                _p(b.eid),
                _p(b.restore),
                _p(b.teo),
                _p(b.expert_in),
                _p(b.gu_s),
                _p(b.gu_e),
                _p(x),
                _p(gw),
                _p(bias),
                _p(sg),
                _p(su),
                _p(sd),
                _p(eg),
                _p(eu),
                _p(ed),
                rows,
                rows_per_pass,
                E,
                hidden,
                inter,
                moe_dim,
            )
            var got = _host(ctx, np, b.out, rows * hidden).view("uint16")
            case_ok = case_ok and np.array_equal(want, got).__bool__()
        print(
            name,
            " rows=",
            rows,
            " seed=",
            seed,
            " launches=",
            launches,
            " exact=",
            case_ok,
            sep="",
        )
        all_ok = all_ok and case_ok
    return all_ok


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var np = Python.import_module("numpy")
    var dsv = Python.import_module("moe_sqrt_softplus_golden")
    var glm = Python.import_module("glm53_moe_golden")
    var ok = True
    with DeviceContext.qaic() as ctx:
        ok = (
            _run_config[6, 10.0, 1.5, True, 288, 288](
                ctx, np, dsv, "sqrtsoftplus", [(1, 11), (4, 12), (1, 13)]
            )
            and ok
        )
        ok = (
            _run_config[8, 10.0, 2.5, False, 256, 256](
                ctx, np, glm, "sigmoid", [(1, 21), (8, 22), (1, 23)]
            )
            and ok
        )
    if not ok:
        print("FAIL: the op's configuration changed an output")
        exit(1)
    print("PASS")
