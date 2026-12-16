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
# GLM-5.3-Flash sparse MLA with every visible key selected, against the dense
# kernels on one SoC, at the TP8 shape of `test_glm53_mla_sparse.mojo`. Up to
# 2051 visible keys the k-pool selection names every one, so sparse attention
# is dense attention there:
#
# - against the dense HMX kernel at the same cores per unit, the one launch
#   that differs from the sparse one only in its key load: bit for bit
#   (decode, where the dense HMX kernel takes one row per request);
# - against the dense op `mla_attention` (decode on its HVX kernel version,
#   prefill on its draft_len = 2048 HMX version, which splits a pass's keys
#   over all 16 cores where a sparse prefill row walks its keys on one): at
#   the golden tolerance, with the dense op's own error against the golden
#   printed beside it. Kernel versions that add in another order differ by
#   rounding, not by one fixed bound.
#
# The sparse kernel is launched at the cores per unit
# `mla_sparse_attention` picks, through its entry, so this module holds six
# D = 512 kernel instantiations rather than the dispatcher's five plus these.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_mla_sparse_dense.mojo.test

from std.math import ceildiv
from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer, DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.attention.mha_ragged_paged import (
    _mla_decode_hmx_launch,
    fa_ragged_paged_thread_mask,
    flash_attention_ragged_paged,
    sparse_decode_cores_per_unit,
)
from builtin_kernels.qaic.glm53.mla import (
    GLM53_MLA_LATENT_DIM,
    GLM53_MLA_PAGE,
    GLM53_MLA_SELECTION_WIDTH,
    _mla_sparse_hmx_entry,
    mla_attention,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _HEADS = 8
# Cores per unit the sparse dispatch picks: for decode_ctx2048_all's one row
# over 2048 keys (8 of 16 cores, 4 of 4), and 1 from 16 rows.
comptime _DECODE_UNIT = sparse_decode_cores_per_unit(
    1, 1, ceildiv(2048, GLM53_MLA_PAGE), DRAGONFLY_NUM_CORES, True
)
comptime _PREFILL_UNIT = 1


def _unit_parameter(unit: Int) -> Int:
    """The kernel's `hmx_dec_unit_cores` for `unit` cores per unit, as
    `mla_sparse_attention` passes it: 0 when one unit takes every core."""
    return 0 if unit == DRAGONFLY_NUM_CORES else unit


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


def _dense_hmx_unit_entry[
    unit_cores: Int
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch: Int,
    scale: Float16,
):
    """`_mla_sparse_hmx_entry` without the token-sparse load."""
    flash_attention_ragged_paged[
        num_cores=DRAGONFLY_NUM_CORES,
        n_heads=_HEADS,
        head_dim=GLM53_MLA_LATENT_DIM,
        n_kv_heads=1,
        page_size=GLM53_MLA_PAGE,
        fa_decode_hmx_kv_split=True,
        kv_pair_dim=1,
        out_dim=GLM53_MLA_LATENT_DIM,
        hmx_dec_head_groups=0,
        hmx_dec_unit_cores=unit_cores,
    ](
        q,
        kv_blocks,
        output,
        row_offsets,
        cache_lengths,
        lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch,
        scale,
    )


@fieldwise_init
struct _Buffers(Copyable, Movable):
    var q: DeviceBuffer[DType.float16]
    var pool: DeviceBuffer[DType.float16]
    var offsets: DeviceBuffer[DType.uint32]
    var cache: DeviceBuffer[DType.uint32]
    var lut: DeviceBuffer[DType.uint32]
    var selection: DeviceBuffer[DType.int32]
    var pages: Int
    var batch: Int
    var rows: Int
    var size: Int


def _launch_sparse[
    unit_cores: Int
](
    ctx: DeviceContext,
    bufs: _Buffers,
    output: DeviceBuffer[DType.float16],
    num_layers: Int,
    layer: UInt32,
    scale: Float16,
) raises:
    var compiled = ctx.compile_function[
        _mla_sparse_hmx_entry[
            DRAGONFLY_NUM_CORES, _HEADS, _unit_parameter(unit_cores)
        ]
    ]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=DRAGONFLY_NUM_CORES,
            core_thread_mask=UInt32(
                fa_ragged_paged_thread_mask[n_kv_heads=1]()
            ),
        ),
        compiled,
        bufs.q.unsafe_ptr().as_unsafe_any_origin(),
        bufs.pool.unsafe_ptr().as_unsafe_any_origin(),
        output.unsafe_ptr().as_unsafe_any_origin(),
        bufs.offsets.unsafe_ptr().as_unsafe_any_origin(),
        bufs.cache.unsafe_ptr().as_unsafe_any_origin(),
        bufs.lut.unsafe_ptr().as_unsafe_any_origin(),
        bufs.pages,
        num_layers,
        layer,
        bufs.batch,
        scale,
        bufs.selection.unsafe_ptr().as_unsafe_any_origin(),
    )
    ctx.synchronize()


def _run(ctx: DeviceContext, golden: PythonObject, name: String) raises -> Bool:
    var inputs = golden.mla_sparse_named(name)
    var q = inputs["q"]
    var lut = inputs["lut"]
    var bufs = _Buffers(
        _to_device[.float16](ctx, q),
        _to_device[.float16](ctx, inputs["pool"]),
        _to_device[.uint32](ctx, inputs["row_offsets"]),
        _to_device[.uint32](ctx, inputs["cache_lengths"]),
        _to_device[.uint32](ctx, lut),
        _to_device[.int32](ctx, inputs["selection"]),
        Int(py=lut.shape[1]),
        Int(py=inputs["cache_lengths"].size),
        Int(py=q.shape[0]),
        Int(py=q.size),
    )
    ctx.synchronize()
    var num_layers = Int(py=golden.MLA_LAYERS)
    var layer = UInt32(Int(py=golden.MLA_LAYER))
    var scale = Float16(Float64(py=golden.MLA_SCALE))

    var unit = sparse_decode_cores_per_unit(
        bufs.rows,
        1,
        min(ceildiv(GLM53_MLA_SELECTION_WIDTH, GLM53_MLA_PAGE), bufs.pages),
        DRAGONFLY_NUM_CORES,
        True,
    )
    var sparse_d = ctx.enqueue_create_buffer[.float16](bufs.size)
    if unit == _DECODE_UNIT:
        _launch_sparse[_DECODE_UNIT](
            ctx, bufs, sparse_d, num_layers, layer, scale
        )
    elif unit == _PREFILL_UNIT:
        _launch_sparse[_PREFILL_UNIT](
            ctx, bufs, sparse_d, num_layers, layer, scale
        )
    else:
        raise Error(name, ": the sparse dispatch picked ", unit, " cores")
    var sparse = golden.empty(q.shape, "float16")
    _to_host(ctx, sparse_d, sparse)
    var ok = True

    var golden_report = golden.report(
        String("mla_sparse ", name, " vs golden"),
        sparse,
        inputs["out_ref"],
        1e-2,
        1e-2,
    )
    print(golden_report[1])
    if not golden_report[0].__bool__():
        ok = False

    var dense_d = ctx.enqueue_create_buffer[.float16](bufs.size)
    mla_attention[_HEADS](
        ctx,
        bufs.q.unsafe_ptr().as_unsafe_any_origin(),
        bufs.pool.unsafe_ptr().as_unsafe_any_origin(),
        dense_d.unsafe_ptr().as_unsafe_any_origin(),
        bufs.offsets.unsafe_ptr().as_unsafe_any_origin(),
        bufs.cache.unsafe_ptr().as_unsafe_any_origin(),
        bufs.lut.unsafe_ptr().as_unsafe_any_origin(),
        bufs.pages,
        num_layers,
        layer,
        bufs.batch,
        Int(py=inputs["max_prompt_length"][0]),
        scale,
    )
    ctx.synchronize()
    var dense = golden.empty(q.shape, "float16")
    _to_host(ctx, dense_d, dense)
    var dense_golden = golden.report(
        String("mla dense op ", name, " vs golden"),
        dense,
        inputs["out_ref"],
        1e-2,
        1e-2,
    )
    print(dense_golden[1])
    if not dense_golden[0].__bool__():
        ok = False
    var dense_report = golden.kernel_compare(
        String("mla_sparse ", name, " vs dense op"), sparse, dense, 1e-2, 1e-2
    )
    print(dense_report[1])
    if not dense_report[0].__bool__():
        ok = False

    if bufs.rows == bufs.batch and unit == _DECODE_UNIT:
        var same_d = ctx.enqueue_create_buffer[.float16](bufs.size)
        comptime if _unit_parameter(_DECODE_UNIT) > 0:
            var compiled = ctx.compile_function[
                _dense_hmx_unit_entry[_DECODE_UNIT]
            ]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(
                    num_cores=DRAGONFLY_NUM_CORES,
                    core_thread_mask=UInt32(
                        fa_ragged_paged_thread_mask[n_kv_heads=1]()
                    ),
                ),
                compiled,
                bufs.q.unsafe_ptr().as_unsafe_any_origin(),
                bufs.pool.unsafe_ptr().as_unsafe_any_origin(),
                same_d.unsafe_ptr().as_unsafe_any_origin(),
                bufs.offsets.unsafe_ptr().as_unsafe_any_origin(),
                bufs.cache.unsafe_ptr().as_unsafe_any_origin(),
                bufs.lut.unsafe_ptr().as_unsafe_any_origin(),
                bufs.pages,
                num_layers,
                layer,
                bufs.batch,
                scale,
            )
        else:
            # One unit over every core is the kernel `mla_attention` already
            # holds for HMX decode; a second entry around that instantiation
            # fails the offload compile ("missing kernelId"), so launch it.
            _mla_decode_hmx_launch[
                DRAGONFLY_NUM_CORES,
                _HEADS,
                GLM53_MLA_LATENT_DIM,
                GLM53_MLA_LATENT_DIM,
                GLM53_MLA_PAGE,
                False,
                hmx_dec_head_groups=0,
            ](
                ctx,
                bufs.q.unsafe_ptr().as_unsafe_any_origin(),
                bufs.pool.unsafe_ptr().as_unsafe_any_origin(),
                same_d.unsafe_ptr().as_unsafe_any_origin(),
                bufs.offsets.unsafe_ptr().as_unsafe_any_origin(),
                bufs.cache.unsafe_ptr().as_unsafe_any_origin(),
                bufs.lut.unsafe_ptr().as_unsafe_any_origin(),
                bufs.pages,
                num_layers,
                layer,
                bufs.batch,
                scale,
                bufs.pool.unsafe_ptr().as_unsafe_any_origin(),
            )
        ctx.synchronize()
        var same = golden.empty(q.shape, "float16")
        _to_host(ctx, same_d, same)
        var exact = golden.kernel_compare(
            String("mla_sparse ", name, " vs dense HMX, same units"),
            sparse,
            same,
            0.0,
            0.0,
        )
        print(exact[1])
        if not exact[0].__bool__():
            ok = False
    return ok


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_golden")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var cases: List[String] = [
            "decode_ctx2048_all",
            "prefill_T64_all",
            "prefill_T2048_all",
        ]
        for name in cases:
            if not _run(ctx, golden, name):
                all_ok = False
    print("glm53 mla sparse vs dense:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
