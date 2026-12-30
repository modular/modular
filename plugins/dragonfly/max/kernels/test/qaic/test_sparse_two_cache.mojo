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
# The sparse two-cache attention ops (`attention/sparse_two_cache.mojo`) on one
# SoC against the float64 goldens in `sparse_two_cache_golden.py`, at the TP8
# shape (8 heads x 512): the index list bit for bit, the attention with sinks
# over the window and compressed caches, and the window record store, at
# ragged and prime sizes, smallest first.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_sparse_two_cache.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.sparse_two_cache import (
    sparse_index_list,
    sparse_two_cache_attention,
    sparse_window_store,
)

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _HEADS = 8
comptime _ATTN_ATOL = 1e-2
comptime _ATTN_RTOL = 1e-2
# fp16 attention against float64: about 1.5e-3 measured.
comptime _ATTN_REL_RMS = 5e-3
comptime _STORE_ATOL = 4e-3
comptime _STORE_RTOL = 4e-3


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    return buffer^


def _to_host[
    dtype: DType
](ctx: DeviceContext, buffer: DeviceBuffer[dtype], array: PythonObject) raises:
    ctx.enqueue_copy(array.ctypes.data.unsafe_get_as_pointer[dtype](), buffer)
    ctx.synchronize()


def _run(ctx: DeviceContext, golden: PythonObject, name: String) raises -> Bool:
    var np = Python.import_module("numpy")
    var inputs = golden.named(name)
    var q = inputs["q"]
    var batch = Int(py=inputs["cache_lengths"].size)
    var total = Int(py=q.shape[0])
    var ratio = Int(py=inputs["ratio"])
    var k = Int(py=inputs["k"])
    var window_lut = inputs["window_lut"]
    var comp_lut = inputs["comp_lut"]

    var q_d = _to_device[.float16](ctx, q)
    var window_d = _to_device[.float16](ctx, inputs["window"])
    var comp_d = _to_device[.float16](ctx, inputs["comp"])
    var offsets_d = _to_device[.uint32](ctx, inputs["row_offsets"])
    var lengths_d = _to_device[.uint32](ctx, inputs["cache_lengths"])
    var window_lut_d = _to_device[.uint32](ctx, window_lut)
    var comp_lut_d = _to_device[.uint32](ctx, comp_lut)
    var selected_d = _to_device[.int32](ctx, inputs["selected"])
    var sinks_d = _to_device[.float16](ctx, inputs["sinks"])
    var idx_d = ctx.enqueue_create_buffer[.int32](total * 640)
    var out_d = ctx.enqueue_create_buffer[.float16](Int(py=q.size))
    ctx.synchronize()

    var sel_p = selected_d.unsafe_ptr().as_unsafe_any_origin()
    var wlut_p = window_lut_d.unsafe_ptr().as_unsafe_any_origin()
    var clut_p = comp_lut_d.unsafe_ptr().as_unsafe_any_origin()
    var off_p = offsets_d.unsafe_ptr().as_unsafe_any_origin()
    var len_p = lengths_d.unsafe_ptr().as_unsafe_any_origin()
    var idx_p = idx_d.unsafe_ptr().as_unsafe_any_origin()
    var wpages = Int(py=window_lut.shape[1])
    var cpages = Int(py=comp_lut.shape[1])
    var wlayers = Int(py=inputs["window_layers"])
    var wlayer = Int(py=inputs["window_layer"])
    var clayers = Int(py=inputs["comp_layers"])
    var clayer = Int(py=inputs["comp_layer"])
    if ratio == 0:
        sparse_index_list[False, 1](
            ctx,
            sel_p,
            wlut_p,
            clut_p,
            off_p,
            len_p,
            idx_p,
            batch,
            total,
            k,
            wpages,
            wlayers,
            wlayer,
            cpages,
            clayers,
            clayer,
        )
    elif ratio == 1:
        sparse_index_list[True, 1](
            ctx,
            sel_p,
            wlut_p,
            clut_p,
            off_p,
            len_p,
            idx_p,
            batch,
            total,
            k,
            wpages,
            wlayers,
            wlayer,
            cpages,
            clayers,
            clayer,
        )
    else:
        sparse_index_list[True, 2](
            ctx,
            sel_p,
            wlut_p,
            clut_p,
            off_p,
            len_p,
            idx_p,
            batch,
            total,
            k,
            wpages,
            wlayers,
            wlayer,
            cpages,
            clayers,
            clayer,
        )
    ctx.synchronize()
    var idx = golden.empty(inputs["idx"].shape, "int32")
    _to_host(ctx, idx_d, idx)
    var r_idx = golden.exact(String("index_list ", name), idx, inputs["idx"])
    print(r_idx[1])
    var ok = r_idx[0].__bool__()

    sparse_two_cache_attention[_HEADS](
        ctx,
        q_d.unsafe_ptr().as_unsafe_any_origin(),
        idx_p,
        sinks_d.unsafe_ptr().as_unsafe_any_origin(),
        window_d.unsafe_ptr().as_unsafe_any_origin(),
        comp_d.unsafe_ptr().as_unsafe_any_origin(),
        out_d.unsafe_ptr().as_unsafe_any_origin(),
        off_p,
        len_p,
        batch,
        total,
        Float16(Float64(py=golden.SCALE)),
    )
    ctx.synchronize()
    var out = golden.empty(q.shape, "float16")
    _to_host(ctx, out_d, out)
    var r_out = golden.report(
        String("two_cache ", name),
        out,
        inputs["out_ref"],
        _ATTN_ATOL,
        _ATTN_RTOL,
        _ATTN_REL_RMS,
    )
    # Negative control: the output must sit several times closer to the
    # reference than to the reference without the sink, or the check cannot
    # tell a dropped sink from rounding.
    var err = Float64(py=golden.rel_rms(out, inputs["out_ref"]))
    var nosink = Float64(py=golden.rel_rms(out, inputs["out_nosink"]))
    print(r_out[1], " rel_rms_vs_no_sink=", nosink)
    if not r_out[0].__bool__() or nosink <= 4 * err:
        ok = False

    var store_d = _to_device[.float16](ctx, inputs["window"])
    var kv_d = _to_device[.float16](ctx, inputs["kv"])
    var gamma_d = _to_device[.float16](ctx, inputs["gamma"])
    var freqs_d = _to_device[.float32](ctx, inputs["freqs"])
    ctx.synchronize()
    sparse_window_store(
        ctx,
        kv_d.unsafe_ptr().as_unsafe_any_origin(),
        gamma_d.unsafe_ptr().as_unsafe_any_origin(),
        freqs_d.unsafe_ptr().as_unsafe_any_origin(),
        store_d.unsafe_ptr().as_unsafe_any_origin(),
        off_p,
        len_p,
        wlut_p,
        wpages,
        wlayers,
        wlayer,
        batch,
        total,
        Float32(Float64(py=golden.EPS)),
    )
    ctx.synchronize()
    var stored = golden.empty(inputs["window"].shape, "float16")
    _to_host(ctx, store_d, stored)
    var r_store = golden.report(
        String("window_store ", name),
        stored.reshape(-1, 512),
        golden.stored_window(inputs),
        _STORE_ATOL,
        _STORE_RTOL,
    )
    print(r_store[1])
    if not r_store[0].__bool__():
        ok = False
    # The launches above hold raw pointers: keep every buffer alive past them.
    _ = q_d^
    _ = window_d^
    _ = comp_d^
    _ = offsets_d^
    _ = lengths_d^
    _ = window_lut_d^
    _ = comp_lut_d^
    _ = selected_d^
    _ = sinks_d^
    _ = idx_d^
    _ = out_d^
    _ = store_d^
    _ = kv_d^
    _ = gamma_d^
    _ = freqs_d^
    _ = np
    return ok


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("sparse_two_cache_golden")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var cases: List[String] = [
            "decode_p0_r2",
            "decode_p37_r1",
            "decode_p1031_r2",
            "decode_ragged_r1",
            "decode_ragged_window_only",
            "decode_p2053_r1_k512",
            "prefill_T37_r2",
            "prefill_ragged_r1",
            "prefill_T263_r2_k97",
        ]
        for name in cases:
            if not _run(ctx, golden, name):
                all_ok = False
    print("sparse two cache:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
