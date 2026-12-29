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
# The stock op `attention.mla.graph.decode.paged.sparse` in fp16, as the stock
# `glm5_next` layer calls it, through its launcher `glm53_mla_sparse_stock`:
# the latent norm and store, `w_uk`, the rope columns, the attention over the
# 2051-wide selection, and `w_uv`, against the float64 golden
# `stock_mla_ref` in `glm53_golden.py`.
#
# The output and the whole cache are checked, so a write outside the step's
# own rows fails too.
#
# One target covers one head count (`-D GLM53_STOCK_MLA_HEADS`), since a module
# holds only so many attention kernels before the device compile drops one:
# 16 heads (four SoCs) run every case,
# and 8 (eight SoCs) and 64 (one SoC) one step of each kind.
# A large `-D GLM53_STOCK_MLA_HMX_MIN_ROWS` keeps the weight products on HVX,
# where HMX otherwise takes over at `GLM53_ABSORB_HMX_MIN_ROWS` rows.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_stock_mla.mojo.test
# One case: --test_env=GLM53_STOCK_MLA_CASES=decode_8 (comma separated).

from std.os import getenv
from std.python import Python, PythonObject
from std.sys import exit
from std.sys.defines import get_defined_int

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.absorb import GLM53_ABSORB_HMX_MIN_ROWS
from builtin_kernels.qaic.glm53.stock_mla import glm53_mla_sparse_stock

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _HEADS = get_defined_int["GLM53_STOCK_MLA_HEADS", 16]()
comptime _HMX_MIN_ROWS = get_defined_int[
    "GLM53_STOCK_MLA_HMX_MIN_ROWS", GLM53_ABSORB_HMX_MIN_ROWS
]()


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    # A step with no rows has empty inputs, and a buffer needs an element.
    var size = Int(py=array.size)
    var buffer = ctx.enqueue_create_buffer[dtype](max(size, 1))
    if size:
        ctx.enqueue_copy(
            buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]()
        )
    return buffer^


def _to_host[
    dtype: DType
](ctx: DeviceContext, buffer: DeviceBuffer[dtype], array: PythonObject) raises:
    if Int(py=array.size):
        ctx.enqueue_copy(
            array.ctypes.data.unsafe_get_as_pointer[dtype](), buffer
        )
    ctx.synchronize()


struct _Step:
    """One step's inputs on the host and the device."""

    var host: PythonObject
    var q: DeviceBuffer[DType.float16]
    var kv: DeviceBuffer[DType.float16]
    var gamma: DeviceBuffer[DType.float16]
    var freqs: DeviceBuffer[DType.float16]
    var w_uk: DeviceBuffer[DType.float16]
    var w_uv: DeviceBuffer[DType.float16]
    var pool: DeviceBuffer[DType.float16]
    var lut: DeviceBuffer[DType.uint32]
    var row_offsets: DeviceBuffer[DType.uint32]
    var cache_lengths: DeviceBuffer[DType.uint32]
    var selection: DeviceBuffer[DType.int32]
    var output: DeviceBuffer[DType.float16]

    def __init__(
        out self, ctx: DeviceContext, golden: PythonObject, name: String
    ) raises:
        self.host = golden.stock_mla_named(name, _HEADS)
        self.q = _to_device[.float16](ctx, self.host["q"])
        self.kv = _to_device[.float16](ctx, self.host["kv"])
        self.gamma = _to_device[.float16](ctx, self.host["gamma"])
        self.freqs = _to_device[.float16](ctx, self.host["freqs"])
        self.w_uk = _to_device[.float16](ctx, self.host["w_uk"])
        self.w_uv = _to_device[.float16](ctx, self.host["w_uv"])
        self.pool = _to_device[.float16](ctx, self.host["pool"])
        self.lut = _to_device[.uint32](ctx, self.host["lut"])
        self.row_offsets = _to_device[.uint32](ctx, self.host["row_offsets"])
        self.cache_lengths = _to_device[.uint32](
            ctx, self.host["cache_lengths"]
        )
        self.selection = _to_device[.int32](ctx, self.host["selection"])
        self.output = ctx.enqueue_create_buffer[.float16](
            max(Int(py=self.host["out_ref"].size), 1)
        )
        ctx.synchronize()


def _launch(ctx: DeviceContext, golden: PythonObject, mut step: _Step) raises:
    glm53_mla_sparse_stock[_HEADS, hmx_min_rows=_HMX_MIN_ROWS](
        ctx,
        output=step.output.unsafe_ptr().as_unsafe_any_origin(),
        q=step.q.unsafe_ptr().as_unsafe_any_origin(),
        kv=step.kv.unsafe_ptr().as_unsafe_any_origin(),
        row_offsets=step.row_offsets.unsafe_ptr().as_unsafe_any_origin(),
        freqs=step.freqs.unsafe_ptr().as_unsafe_any_origin(),
        gamma=step.gamma.unsafe_ptr().as_unsafe_any_origin(),
        w_uk=step.w_uk.unsafe_ptr().as_unsafe_any_origin(),
        w_uv=step.w_uv.unsafe_ptr().as_unsafe_any_origin(),
        kv_blocks=step.pool.unsafe_ptr().as_unsafe_any_origin(),
        cache_lengths=step.cache_lengths.unsafe_ptr().as_unsafe_any_origin(),
        lookup_table=step.lut.unsafe_ptr().as_unsafe_any_origin(),
        selection=step.selection.unsafe_ptr().as_unsafe_any_origin(),
        max_pages_per_seq=Int(py=step.host["lut"].shape[1]),
        num_layers=Int(py=golden.MLA_LAYERS),
        layer_idx=Int(py=golden.MLA_LAYER),
        batch=Int(py=step.host["cache_lengths"].size),
        total_rows=Int(py=step.host["q"].shape[0]),
        qk=Int(py=golden.STOCK_MLA_QK),
        v=Int(py=golden.STOCK_MLA_V),
        scale=Float32(py=golden.MLA_SCALE),
        epsilon=Float32(py=golden.MLA_EPS),
    )


def _run_case(
    ctx: DeviceContext, golden: PythonObject, name: String
) raises -> Bool:
    var step = _Step(ctx, golden, name)
    _launch(ctx, golden, step)
    ctx.synchronize()
    var output = golden.empty(step.host["out_ref"].shape, "float16")
    var pool = golden.empty(step.host["pool"].shape, "float16")
    _to_host(ctx, step.output, output)
    _to_host(ctx, step.pool, pool)

    var label = String("stock mla ", _HEADS, " heads ", name)
    var out_report = golden.stock_mla_out_report(
        label + " out", output, step.host["out_ref"]
    )
    var pool_report = golden.stock_mla_pool_report(
        label + " cache", pool, step.host
    )
    print(out_report[1])
    print(pool_report[1])
    return out_report[0].__bool__() and pool_report[0].__bool__()


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_golden")
    var cases = golden.stock_mla_case_names(
        _HEADS, getenv("GLM53_STOCK_MLA_CASES")
    )
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        for name in cases:
            if not _run_case(ctx, golden, String(py=name)):
                all_ok = False
    print("glm53 stock mla", _HEADS, "heads:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
