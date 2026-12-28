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
# The gated KV compressor (`attention.csa.compress_store[.carry]`) on one SoC
# against the float64 GPU math in `csa_compress_golden.py`: each case feeds
# its requests' rows over several forwards (prefill chunks starting at odd
# and even positions, decode steps, empty requests), checks every forward's
# latents, and at the end every closed group's record in a shuffled paged
# cache and that no other cache entry moved. Ratio 2 pairs that straddle
# forwards go through the carry ring. CSA_COMPRESS_CASES (comma-separated
# names) runs only those cases, smallest first by default.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_csa_compress_store.mojo.test

from std.os import getenv
from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.qsa.compress_store import compress_store

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](max(Int(py=array.size), 1))
    if Int(py=array.size) > 0:
        ctx.enqueue_copy(
            buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]()
        )
    return buffer^


def _to_host[
    dtype: DType
](ctx: DeviceContext, buffer: DeviceBuffer[dtype], array: PythonObject) raises:
    ctx.enqueue_copy(array.ctypes.data.unsafe_get_as_pointer[dtype](), buffer)
    ctx.synchronize()


def _run[
    ratio: Int
](ctx: DeviceContext, golden: PythonObject, c: PythonObject) raises -> Bool:
    var layers = Int(py=golden.LAYERS)
    var comp_d = _to_device[.float16](ctx, c.comp)
    var state_d = _to_device[.float16](ctx, c.state)
    var lut_d = _to_device[.uint32](ctx, c.lut)
    var state_lut_d = _to_device[.uint32](ctx, c.state_lut)
    var weight_d = _to_device[.float16](ctx, c.weight)
    var freqs_d = _to_device[.float32](ctx, c.freqs)
    for s in range(Int(py=c.nsteps)):
        var st = c.step(s)
        var total = Int(py=st["total"])
        var latent = golden.latent_buf(total)
        if total > 0:
            var raw_d = _to_device[.float16](ctx, st["raw"])
            var off_d = _to_device[.uint32](ctx, st["offsets"])
            var cl_d = _to_device[.uint32](ctx, st["cache_lengths"])
            var latent_d = _to_device[.float16](ctx, latent)
            ctx.synchronize()
            compress_store[ratio](
                ctx,
                latent_d.unsafe_ptr().as_unsafe_any_origin(),
                raw_d.unsafe_ptr().as_unsafe_any_origin(),
                off_d.unsafe_ptr().as_unsafe_any_origin(),
                cl_d.unsafe_ptr().as_unsafe_any_origin(),
                weight_d.unsafe_ptr().as_unsafe_any_origin(),
                freqs_d.unsafe_ptr().as_unsafe_any_origin(),
                comp_d.unsafe_ptr().as_unsafe_any_origin(),
                lut_d.unsafe_ptr().as_unsafe_any_origin(),
                Int(py=c.max_pages),
                Int(py=golden.PAGE),
                layers,
                state_d.unsafe_ptr().as_unsafe_any_origin(),
                state_lut_d.unsafe_ptr().as_unsafe_any_origin(),
                1,
                layers,
                Int(py=golden.RING),
                Int(py=golden.LAYER),
                Int(py=c.batch),
                Float32(py=golden.EPS),
            )
            ctx.synchronize()
            _to_host(ctx, latent_d, latent)
        c.check_step(s, latent[0:total])
    _to_host(ctx, comp_d, c.comp)
    c.check_cache(c.comp)
    return c.ok.__bool__()


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("csa_compress_golden")
    var names = golden.names()
    var only = getenv("CSA_COMPRESS_CASES")
    if only:
        names = Python.str(only).split(",")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        for name in names:
            var c = golden.case(name)
            var ok: Bool
            if Int(py=c.ratio) == 1:
                ok = _run[1](ctx, golden, c)
            else:
                ok = _run[2](ctx, golden, c)
            all_ok = all_ok and ok
    print("csa compress_store:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
