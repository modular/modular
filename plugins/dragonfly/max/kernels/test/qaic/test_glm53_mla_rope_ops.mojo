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
# The rope tails of Mistral Large 4's rope layers on one device, against
# `glm53_golden.py`: `mla_store_latent_rope[64]` (`attention.glm53.mla.
# store_latent_rope`: the 512-wide latent RMS-normalized, the 64-wide rope key
# rotated, into a 576-wide paged cache row) and `mla_rope_q[64]`
# (`attention.glm53.mla.rope_q`: the query's rope part rotated into the tail
# of the 576-wide absorbed query, whose leading 512 must stay bit-exact).
# Cases, smallest first: decode at contexts 1 and 2048, a ragged batch of 3,
# 1 and 61 rows, and 131 rows on a cache of 1990. Then each op 300 times in
# one device context, alternating two inputs, every output bit-identical to
# the first one of its input.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_mla_rope_ops.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.mla import mla_rope_q, mla_store_latent_rope

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _ROPE = 64
comptime REPEATS = 300


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    ctx.synchronize()
    return buffer^


def _to_host[
    dtype: DType
](ctx: DeviceContext, buffer: DeviceBuffer[dtype], array: PythonObject) raises:
    ctx.enqueue_copy(array.ctypes.data.unsafe_get_as_pointer[dtype](), buffer)
    ctx.synchronize()


def _store(
    ctx: DeviceContext, golden: PythonObject, name: String, repeats: Int
) raises -> Bool:
    var c = golden.ml4_rope_case("store", name)
    var kv_d = _to_device[.float16](ctx, c["kv"])
    var kv_alt_d = _to_device[.float16](ctx, c["kv_alt"])
    var gamma_d = _to_device[.float16](ctx, c["gamma"])
    var pool = c["pool"].copy()
    var pool_d = _to_device[.float16](ctx, pool)
    var offsets_d = _to_device[.uint32](ctx, c["row_offsets"])
    var cache_d = _to_device[.uint32](ctx, c["cache_lengths"])
    var lut_d = _to_device[.uint32](ctx, c["lut"])
    var freqs_d = _to_device[.float16](ctx, c["freqs"])
    var lut = c["lut"]
    var total = Int(py=c["kv"].shape[0])

    def launch(
        alt: Bool,
    ) raises {
        mut kv_d,
        mut kv_alt_d,
        mut gamma_d,
        mut pool_d,
        mut offsets_d,
        mut cache_d,
        mut lut_d,
        mut freqs_d,
        imm,
    }:
        mla_store_latent_rope[_ROPE](
            (kv_alt_d if alt else kv_d).unsafe_ptr().as_unsafe_any_origin(),
            gamma_d.unsafe_ptr().as_unsafe_any_origin(),
            pool_d.unsafe_ptr().as_unsafe_any_origin(),
            offsets_d.unsafe_ptr().as_unsafe_any_origin(),
            cache_d.unsafe_ptr().as_unsafe_any_origin(),
            lut_d.unsafe_ptr().as_unsafe_any_origin(),
            Int(py=lut.shape[1]),
            Int(py=golden.MLA_LAYERS),
            Int(py=golden.MLA_LAYER),
            Int(py=c["cache_lengths"].size),
            total,
            Int(py=golden.MLA_DIM),
            Float32(1e-6),
            freqs_d.unsafe_ptr().as_unsafe_any_origin(),
            ctx,
        )
        ctx.synchronize()
        _to_host(ctx, pool_d, pool)

    launch(False)
    var got = golden.ml4_stored_rows(pool, c["slot"])
    var report = golden.within(
        String("store_latent_rope ", name), got, c["rows_ref"], c["rows_tol"]
    )
    print(report[1])
    var ok = report[0].__bool__()
    if repeats > 0:
        var first = got.copy()
        launch(True)
        var first_alt = golden.ml4_stored_rows(pool, c["slot"]).copy()
        var differing = 0
        for i in range(repeats):
            var alt = i % 2 == 0
            launch(alt)
            var rows = golden.ml4_stored_rows(pool, c["slot"])
            if not golden.bit_identical(
                rows, first_alt if alt else first
            ).__bool__():
                differing += 1
        print(
            "store_latent_rope repeat: launches=",
            repeats + 2,
            " differing=",
            differing,
            " -> ",
            "PASS" if differing == 0 else "FAIL",
        )
        ok = ok and differing == 0
    return ok


def _rope_q(
    ctx: DeviceContext, golden: PythonObject, name: String, repeats: Int
) raises -> Bool:
    var c = golden.ml4_rope_case("q", name)
    var q = c["q"]
    var q_d = _to_device[.float16](ctx, q)
    var q_alt_d = _to_device[.float16](ctx, c["q_alt"])
    var out = c["q_latent"].copy()
    var out_d = _to_device[.float16](ctx, out)
    var freqs_d = _to_device[.float16](ctx, c["freqs"])
    var offsets_d = _to_device[.uint32](ctx, c["row_offsets"])
    var cache_d = _to_device[.uint32](ctx, c["cache_lengths"])

    def launch(
        alt: Bool,
    ) raises {
        mut q_d,
        mut q_alt_d,
        mut out_d,
        mut freqs_d,
        mut offsets_d,
        mut cache_d,
        imm,
    }:
        mla_rope_q[_ROPE](
            (q_alt_d if alt else q_d).unsafe_ptr().as_unsafe_any_origin(),
            out_d.unsafe_ptr().as_unsafe_any_origin(),
            freqs_d.unsafe_ptr().as_unsafe_any_origin(),
            offsets_d.unsafe_ptr().as_unsafe_any_origin(),
            cache_d.unsafe_ptr().as_unsafe_any_origin(),
            Int(py=q.shape[0]),
            Int(py=q.shape[1]),
            Int(py=q.shape[2]),
            Int(py=golden.MLA_DIM),
            ctx,
        )
        ctx.synchronize()
        _to_host(ctx, out_d, out)

    launch(False)
    var report = golden.within(String("rope_q ", name), out, c["ref"], c["tol"])
    print(report[1])
    var ok = report[0].__bool__()
    if repeats > 0:
        var first = out.copy()
        launch(True)
        var first_alt = out.copy()
        var differing = 0
        for i in range(repeats):
            var alt = i % 2 == 0
            launch(alt)
            if not golden.bit_identical(
                out, first_alt if alt else first
            ).__bool__():
                differing += 1
        print(
            "rope_q repeat: launches=",
            repeats + 2,
            " differing=",
            differing,
            " -> ",
            "PASS" if differing == 0 else "FAIL",
        )
        ok = ok and differing == 0
    return ok


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_golden")
    var cases: List[String] = [
        "decode_ctx1",
        "decode_ctx2048",
        "ragged",
        "prefill_T131_ctx1990",
    ]
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        for i in range(len(cases)):
            var repeats = REPEATS if cases[i] == "ragged" else 0
            if not _store(ctx, golden, cases[i], repeats):
                all_ok = False
            if not _rope_q(ctx, golden, cases[i], repeats):
                all_ok = False
    print("glm53 mla rope ops:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
