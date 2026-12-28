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
# `moe.glm53.prefill`'s launches (`glm53_moe_prefill_chunked`) past one
# launch's mapping window, at Mistral Large 4's sharded shape (hidden 6144, 128
# experts, top 4, widths 768, softmax router, pipelined experts): 3500 rows,
# one launch just under its row cap, then 4096 and 8192 rows, which one
# launch cannot map. The op's output must be
# bit-identical to `glm53_moe_prefill` launched on each of its chunks, and
# each chunk is graded against the float64 golden of
# `ml4_moe_softmax_golden.py` on its own selection (read back from its
# scratch), as `test_moe_softmax_prefill.mojo` grades one launch. Then the
# 4096-row step 300 times in one device context, alternating two
# activations, every output bit-identical to the first one of its
# activation.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_moe_softmax_prefill_rows.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.moe_prefill import (
    MoePrefillScratch,
    glm53_moe_prefill,
    glm53_moe_prefill_chunked,
    glm53_moe_prefill_rows_cap,
)

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _HIDDEN = 6144
comptime _EXPERTS = 128
comptime _TOP_K = 4
comptime _MOE_DIM = 768
comptime _SHARED_DIM = 768
comptime _TOL = 4e-3
comptime REPEATS = 300


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    ctx.synchronize()
    return buffer^


struct _Case:
    var inputs: PythonObject
    var tokens: Int
    var weight_bytes: Int
    var x: DeviceBuffer[DType.float16]
    var x_alt: DeviceBuffer[DType.float16]
    var gate_weight: DeviceBuffer[DType.float16]
    var bias: DeviceBuffer[DType.float32]
    var shared_gate: DeviceBuffer[DType.uint8]
    var shared_up: DeviceBuffer[DType.uint8]
    var shared_down: DeviceBuffer[DType.uint8]
    var experts_gate: DeviceBuffer[DType.uint8]
    var experts_up: DeviceBuffer[DType.uint8]
    var experts_down: DeviceBuffer[DType.uint8]
    var out: DeviceBuffer[DType.float16]

    def __init__(
        out self, ctx: DeviceContext, moe: PythonObject, tokens: Int, seed: Int
    ) raises:
        self.inputs = moe.make_case(tokens, seed)
        self.tokens = tokens
        self.weight_bytes = 0
        for name in [
            "gate_weight",
            "bias",
            "shared_gate",
            "shared_up",
            "shared_down",
            "experts_gate",
            "experts_up",
            "experts_down",
        ]:
            self.weight_bytes += Int(py=self.inputs[name].nbytes)
        self.x = _to_device[.float16](ctx, self.inputs["x"])
        self.x_alt = _to_device[.float16](ctx, self.inputs["x_alt"])
        self.gate_weight = _to_device[.float16](ctx, self.inputs["gate_weight"])
        self.bias = _to_device[.float32](ctx, self.inputs["bias"])
        self.shared_gate = _to_device[.uint8](ctx, self.inputs["shared_gate"])
        self.shared_up = _to_device[.uint8](ctx, self.inputs["shared_up"])
        self.shared_down = _to_device[.uint8](ctx, self.inputs["shared_down"])
        self.experts_gate = _to_device[.uint8](ctx, self.inputs["experts_gate"])
        self.experts_up = _to_device[.uint8](ctx, self.inputs["experts_up"])
        self.experts_down = _to_device[.uint8](ctx, self.inputs["experts_down"])
        self.out = ctx.enqueue_create_buffer[.float16](tokens * _HIDDEN)
        ctx.synchronize()

    def launch(mut self, ctx: DeviceContext, alt: Bool) raises -> PythonObject:
        glm53_moe_prefill_chunked[
            _TOP_K, 65504.0, 1.0, softmax=True, multi_n=True
        ](
            ctx,
            self.out.unsafe_ptr().as_unsafe_any_origin(),
            (self.x_alt if alt else self.x).unsafe_ptr().as_unsafe_any_origin(),
            self.gate_weight.unsafe_ptr().as_unsafe_any_origin(),
            self.bias.unsafe_ptr().as_unsafe_any_origin(),
            self.shared_gate.unsafe_ptr().as_unsafe_any_origin(),
            self.shared_up.unsafe_ptr().as_unsafe_any_origin(),
            self.shared_down.unsafe_ptr().as_unsafe_any_origin(),
            self.experts_gate.unsafe_ptr().as_unsafe_any_origin(),
            self.experts_up.unsafe_ptr().as_unsafe_any_origin(),
            self.experts_down.unsafe_ptr().as_unsafe_any_origin(),
            self.tokens,
            _EXPERTS,
            _HIDDEN,
            _SHARED_DIM,
            _MOE_DIM,
            self.weight_bytes,
        )
        ctx.synchronize()
        var got = Python.import_module("numpy").empty(
            Python.list(self.tokens, _HIDDEN), "float16"
        )
        ctx.enqueue_copy(
            got.ctypes.data.unsafe_get_as_pointer[.float16](), self.out
        )
        ctx.synchronize()
        return got


def _chunk(
    mut c: _Case,
    ctx: DeviceContext,
    moe: PythonObject,
    r0: Int,
    n: Int,
    alloc_rows: Int,
) raises -> Tuple[Bool, PythonObject]:
    """`glm53_moe_prefill` on rows `r0 .. r0 + n` in an arena of
    `alloc_rows` rows, graded on its own selection; returns the verdict and
    the chunk's output."""
    var np = Python.import_module("numpy")
    var layout = MoePrefillScratch(
        n, _EXPERTS, _TOP_K, _HIDDEN, _SHARED_DIM, _MOE_DIM
    )
    var scratch = ctx.enqueue_create_buffer[.uint8](
        MoePrefillScratch(
            alloc_rows, _EXPERTS, _TOP_K, _HIDDEN, _SHARED_DIM, _MOE_DIM
        ).total
    )
    var out = ctx.enqueue_create_buffer[.float16](n * _HIDDEN)
    ctx.synchronize()
    glm53_moe_prefill[_TOP_K, 65504.0, 1.0, softmax=True, multi_n=True](
        ctx,
        out.unsafe_ptr().as_unsafe_any_origin(),
        scratch.unsafe_ptr().as_unsafe_any_origin(),
        c.x.unsafe_ptr().as_unsafe_any_origin().unsafe_offset(r0 * _HIDDEN),
        c.gate_weight.unsafe_ptr().as_unsafe_any_origin(),
        c.bias.unsafe_ptr().as_unsafe_any_origin(),
        c.shared_gate.unsafe_ptr().as_unsafe_any_origin(),
        c.shared_up.unsafe_ptr().as_unsafe_any_origin(),
        c.shared_down.unsafe_ptr().as_unsafe_any_origin(),
        c.experts_gate.unsafe_ptr().as_unsafe_any_origin(),
        c.experts_up.unsafe_ptr().as_unsafe_any_origin(),
        c.experts_down.unsafe_ptr().as_unsafe_any_origin(),
        n,
        _EXPERTS,
        _HIDDEN,
        _SHARED_DIM,
        _MOE_DIM,
    )
    ctx.synchronize()
    var got = np.empty(Python.list(n, _HIDDEN), "float16")
    ctx.enqueue_copy(got.ctypes.data.unsafe_get_as_pointer[.float16](), out)
    # The copy moves the whole arena.
    var scratch_h = np.zeros(
        Python.list(
            MoePrefillScratch(
                alloc_rows, _EXPERTS, _TOP_K, _HIDDEN, _SHARED_DIM, _MOE_DIM
            ).total
        ),
        "uint8",
    )
    ctx.enqueue_copy(
        scratch_h.ctypes.data.unsafe_get_as_pointer[.uint8](), scratch
    )
    ctx.synchronize()
    var got_idx = (
        scratch_h[
            Python.import_module("builtins").slice(
                layout.router_idx, layout.router_idx + n * _TOP_K * 4
            )
        ]
        .view("int32")
        .reshape(n, _TOP_K)
        .copy()
    )
    var sub = Python.dict()
    for item in c.inputs.items():
        sub[item[0]] = item[1]
    sub["x"] = c.inputs["x"][Python.import_module("builtins").slice(r0, r0 + n)]
    var report = moe.grade(
        sub,
        got,
        got_idx,
        String("  chunk rows ", r0, "..", r0 + n),
        _TOL,
    )
    print(report[1])
    return (report[0].__bool__(), got)


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var moe = Python.import_module("ml4_moe_softmax_golden")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var tokens: List[Int] = [3500, 4096, 8192]
        for i in range(len(tokens)):
            var c = _Case(ctx, moe, tokens[i], 871 + i)
            var cap = glm53_moe_prefill_rows_cap(
                _EXPERTS,
                _TOP_K,
                _HIDDEN,
                _SHARED_DIM,
                _MOE_DIM,
                2 * tokens[i] * _HIDDEN * 2 + c.weight_bytes,
            )
            var got = c.launch(ctx, False)
            var chunks = (tokens[i] + cap - 1) // cap
            var per = (tokens[i] + chunks - 1) // chunks
            var parts = Python.list()
            var ok = True
            var r0 = 0
            while r0 < tokens[i]:
                var n = min(per, tokens[i] - r0)
                var res = _chunk(c, ctx, moe, r0, n, per)
                ok = ok and res[0]
                parts.append(res[1])
                r0 += n
            var np = Python.import_module("numpy")
            var same = moe.bit_identical(got, np.concatenate(parts)).__bool__()
            print(
                "moe softmax prefill T",
                tokens[i],
                ": rows cap ",
                cap,
                ", ",
                chunks,
                " launches; op output bit-identical to the chunk launches: ",
                same,
                " -> ",
                "PASS" if ok and same else "FAIL",
            )
            if not (ok and same):
                all_ok = False
        var c = _Case(ctx, moe, 4096, 899)
        var first = c.launch(ctx, False)
        var first_alt = c.launch(ctx, True)
        var differing = 0
        for i in range(REPEATS):
            var alt = i % 2 == 1
            var got = c.launch(ctx, alt)
            if not moe.bit_identical(
                got, first_alt if alt else first
            ).__bool__():
                differing += 1
        print(
            "moe softmax prefill T4096 repeat: steps=",
            REPEATS + 2,
            " differing=",
            differing,
            " -> ",
            "PASS" if differing == 0 else "FAIL",
        )
        if differing != 0:
            all_ok = False
    print("moe softmax prefill rows:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
