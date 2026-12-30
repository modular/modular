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
# The DSA layer composite with one plain residual stream, MLA's rope part in
# the layer and a given dense selection (`dsa_layer_kernel[mhc=False,
# rope_dim=64, selection_width=2048]`), one launch per step on one SoC,
# against the numpy golden of `glm53_dsa_layer_plain_golden.py` at its reduced
# config (hidden 4096, 8 heads of 192 + 64, 32 experts).
#
# Cases: decode at cache lengths 37, 128 (a new page), 2047 (the selection
# width) and 2600 (past it), and a ragged two-sequence prefill (131 rows from
# 5, 29 rows from 2033) whose rows cross page boundaries and the width. Each
# grades the new latent cache rows and the layer output's delta from its
# input; see `check` for the tolerances and the wrong goldens.
#
# The `full_*` cases run the same layer as a "full" DSA layer
# (`token_indexer=True`): its own token-level indexer writes the selection it
# then reads. Its stored index keys and its selection are compared with the
# standalone indexer's (`glm53_index_rope_store`, `glm53_index_score_topk` at
# `kpool` 1) on the golden's indexer inputs, the selections as sets with
# near-tie swaps allowed, and its output with the golden over its own
# selection (`check_full`). Decode at 37, 128, 2047, 2600, 16500, 32767 (the
# select's one-pass chunk, 32768 keys), 131070 and 131071 (past it: 16 chunks
# whose winners merge), and a ragged two-sequence prefill (90 rows from 2040,
# 70 from 100) crossing pages and 2048, its score rows in three chunks of 64,
# and a prefill of 22 rows from 131050 (chunked select and merge).
#
# Every selection holds physical rows of the latent cache (`block_id * 128 +
# offset` through the case's shuffled page table), the B200 contract; the
# goldens read keys at those rows. The `pair_*` cases follow a full layer
# (slot 1 of the cache) with a shared layer (slot 0) that takes the full
# layer's output and its selection unchanged. GLM53_DSA_PLAIN_IDENTITY_REMAP=1
# gives the given-selection layers positions instead of rows (the remap
# missing), which those cases must FAIL: the negative control.
#
# The `l744_*` cases run GLM-5's 744B layer at its per-device shapes on an
# TP=8 deployment (hidden 6144, 8 of 64 heads, all 256 experts
# ranked, no SwiGLU clamp: `swiglu_clamp=False`): `l744_moe_*` a MoE layer
# over a given selection, decode at 2600 and the ragged prefill above;
# `l744_dense_full_*` a first layer (`moe=False`, a full indexer and the dense
# MLP, 1536 of its 12288 a device), decode at 37 and 2600 and the full
# prefill above, and past the attention's former 131072-key page-table cap:
# decode at 140000 and 200000 and a prefill of 22 rows up to 200001 keys;
# `l744_moe_full_*` a full MoE layer (layers 6, 10, ...), decode at 2600;
# decode at 524291 keys (past one merge of 16 chunks: two merge levels) and
# at 1048576 (B200's `max_position_embeddings`) and a prefill of 22 rows up
# to 1048576; and a decode and a ragged prefill whose latent page table has
# unmapped pages, whose kept keys must be -1 as B200 writes them.
#
# The `*_rows_*` cases decode several sequences of one token each in one
# launch (the decode entry's rows, up to `DSA_DECODE_ROWS_LIMIT` here, past
# the launcher's default), then each sequence alone over the same
# caches: every row's output, and a full layer's selection row, must be
# bit-identical to its sequence's own launch. The `*_2600_x*` cases are the
# benchmark's steps of 2, 4 and 8 rows.
#
# `DSA_PLAIN_CASES` (comma-separated case names) runs a subset.
# `DSA_PLAIN_BENCH_ITERS` > 0 instead times each case's step (`_bench`) and
# checks nothing.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_dsa_layer_plain.mojo.test

from std.os import getenv
from std.python import Python, PythonObject
from std.sys import exit
from std.time import perf_counter_ns
from std.utils import StaticTuple

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.host._qaic_profiling import (
    QAIC_PROFILING_INFERENCE_TRACE_TYPE,
    qaic_start_profiling,
    qaic_stop_profiling,
)

from builtin_kernels.qaic.glm53.dsa_layer import (
    DSA_DECODE_ROWS_LIMIT,
    _dsa_layer_launch,
)
from builtin_kernels.qaic.glm53.indexer import (
    F32Ptr,
    GLM53_INDEX_TOKEN_SEL_MAXC,
    glm53_index_rope_store,
    glm53_index_score_topk,
)

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _Q_LORA = 2048
comptime _HEADS = 8
comptime _QK = 256
comptime _V = 256
comptime _ROPE = 64
comptime _TOP_K = 8
comptime _WIDTH = 2048
comptime _LAYERS = 2
comptime _LAYER_IDX = 1
comptime _NPTR = 47
comptime _CASES = (
    "decode_37,decode_128,decode_2047,decode_2600,prefill_131_29,"
    "full_decode_37,full_decode_128,full_decode_2047,full_decode_2600,"
    "full_decode_16500,full_decode_32767,full_decode_131070,"
    "full_decode_131071,full_prefill_90_70,full_prefill_22_long,"
    "pair_decode_2600,pair_prefill_90_70,pair_decode_200000,"
    "l744_dense_full_decode_37,l744_dense_full_decode_2600,"
    "l744_dense_full_prefill_90_70,l744_moe_decode_2600,"
    "l744_moe_prefill_131_29,l744_dense_full_decode_140000,"
    "l744_dense_full_decode_200000,l744_dense_full_prefill_22_200k,"
    "l744_moe_full_decode_2600,l744_dense_full_unmapped_decode_5000,"
    "l744_dense_full_unmapped_prefill_90_70,l744_dense_full_decode_524290,"
    "l744_dense_full_decode_1048575,l744_dense_full_prefill_22_1m,"
    "l744_moe_decode_rows_4,l744_moe_decode_rows_9,"
    "l744_dense_full_decode_rows_4,l744_moe_full_decode_rows_9,"
    "l744_dense_full_decode_rows_2_long"
)
comptime _FLASH_LIMIT = Float32(10.0)

comptime VPtr = Pointer[NoneType, MutUnsafeAnyOrigin]


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    return buffer^


def _vp[dtype: DType](buffer: DeviceBuffer[dtype]) -> VPtr:
    return (
        buffer.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType]()
    )


@fieldwise_init
struct _Weights(Movable):
    var a_gamma: DeviceBuffer[DType.float16]
    var f_gamma: DeviceBuffer[DType.float16]
    var qa_gamma: DeviceBuffer[DType.float16]
    var kva_gamma: DeviceBuffer[DType.float16]
    var w_qa: DeviceBuffer[DType.uint8]
    var w_kva: DeviceBuffer[DType.uint8]
    var w_qb: DeviceBuffer[DType.uint8]
    var w_o: DeviceBuffer[DType.uint8]
    var kv_b: DeviceBuffer[DType.float16]
    var gate_weight: DeviceBuffer[DType.float16]
    var bias: DeviceBuffer[DType.float32]
    var shared_gate: DeviceBuffer[DType.uint8]
    var shared_up: DeviceBuffer[DType.uint8]
    var shared_down: DeviceBuffer[DType.uint8]
    var experts_gate: DeviceBuffer[DType.uint8]
    var experts_up: DeviceBuffer[DType.uint8]
    var experts_down: DeviceBuffer[DType.uint8]


def _weights(ctx: DeviceContext, w: PythonObject) raises -> _Weights:
    return _Weights(
        _to_device[.float16](ctx, w["a_gamma"]),
        _to_device[.float16](ctx, w["f_gamma"]),
        _to_device[.float16](ctx, w["qa_gamma"]),
        _to_device[.float16](ctx, w["kva_gamma"]),
        _to_device[.uint8](ctx, w["w_qa"]),
        _to_device[.uint8](ctx, w["w_kva"]),
        _to_device[.uint8](ctx, w["w_qb"]),
        _to_device[.uint8](ctx, w["w_o"]),
        _to_device[.float16](ctx, w["kv_b"]),
        _to_device[.float16](ctx, w["gate_weight"]),
        _to_device[.float32](ctx, w["bias"]),
        _to_device[.uint8](ctx, w["shared_gate"]),
        _to_device[.uint8](ctx, w["shared_up"]),
        _to_device[.uint8](ctx, w["shared_down"]),
        _to_device[.uint8](ctx, w["experts_gate"]),
        _to_device[.uint8](ctx, w["experts_up"]),
        _to_device[.uint8](ctx, w["experts_down"]),
    )


def _identity() -> Bool:
    return getenv("GLM53_DSA_PLAIN_IDENTITY_REMAP") == "1"


def _bench_iters() -> Int:
    try:
        return Int(getenv("DSA_PLAIN_BENCH_ITERS", "0"))
    except:
        return 0


def _bench[
    F: def() raises -> None
](ctx: DeviceContext, name: String, launch: F) raises:
    """`DSA_PLAIN_BENCH_ITERS` launches of the case's step after two warm-up
    ones, under the QAIC JIT profiler when `DSA_PLAIN_BENCH_DIR` names its
    output directory (each launch's device time is in its trace); prints the
    host wall time of each launch, min and mean."""
    var iters = _bench_iters()
    for _ in range(2):
        launch()
        ctx.synchronize()
    var dir = getenv("DSA_PLAIN_BENCH_DIR", "")
    if dir:
        qaic_start_profiling(
            ctx,
            profiling_type=QAIC_PROFILING_INFERENCE_TRACE_TYPE,
            file_name_prefix=name.replace(" ", "_"),
            profiling_dir=dir,
        )
    var lo = Float64(0)
    var total = Float64(0)
    for i in range(iters):
        var t0 = perf_counter_ns()
        launch()
        ctx.synchronize()
        var us = Float64(perf_counter_ns() - t0) * 1e-3
        lo = us if i == 0 else min(lo, us)
        total += us
    if dir:
        qaic_stop_profiling(ctx)
    print(
        "bench",
        name,
        "iters",
        iters,
        "host_wall_us min",
        lo,
        "mean",
        total / Float64(iters),
    )


def _rows_alone[
    limit: Float32, moe: Bool, clamp: Bool, token_indexer: Bool
](
    ctx: DeviceContext,
    golden: PythonObject,
    inputs: PythonObject,
    var ptrs: StaticTuple[VPtr, _NPTR],
    batched_out: PythonObject,
    batched_sel: PythonObject,
    name: String,
) raises -> Bool:
    """Each sequence of a decode step of several (one token each) as a launch
    of its own over the same weights and caches (`golden.row_alone`): its
    output row, and a full layer's selection row, against the batched
    step's (`golden.check_row_alone`)."""
    var batch = Int(py=inputs["batch"])
    var hidden = Int(py=inputs["hidden"])
    var max_pages = Int(py=inputs["max_pages"])
    var ok = True
    for b in range(batch):
        var row = golden.row_alone(inputs, b)
        var x = _to_device[.float16](ctx, row["x"])
        var row_out = ctx.enqueue_create_buffer[.float16](hidden)
        var cache_lengths = _to_device[.uint32](ctx, row["cache_lengths"])
        var row_offsets = _to_device[.uint32](ctx, row["row_offsets"])
        var lut = _to_device[.uint32](ctx, row["lut"])
        var latent_lut = _to_device[.uint32](ctx, row["latent_lut"])
        var row_sel = _to_device[.int32](ctx, row["selection_in"])
        ctx.synchronize()
        ptrs[0] = _vp(x)
        ptrs[1] = _vp(row_out)
        ptrs[22] = _vp(cache_lengths)
        ptrs[23] = _vp(latent_lut)
        ptrs[24] = _vp(row_offsets)
        ptrs[45] = _vp(row_sel)
        comptime if token_indexer:
            ptrs[29] = _vp(lut)
        _dsa_layer_launch[
            _HEADS,
            _QK,
            _V,
            _TOP_K,
            limit,
            Float32(2.5),
            Float32(0.0625),
            20,
            Float32(1e-6),
            Float32(1e-5),
            Float32(1e-6),
            Float32(0.17677669529663687),
            Float32(0.08838834764831845),
            mhc=False,
            rope_dim=_ROPE,
            selection_width=_WIDTH,
            token_indexer=token_indexer,
            moe=moe,
            swiglu_clamp=clamp,
            num_ptrs=_NPTR,
        ](
            ctx,
            ptrs,
            hidden,
            _Q_LORA,
            Int(py=inputs["experts"]),
            Int(py=inputs["inter"]),
            Int(py=inputs["moe_dim"]),
            max_pages,
            _LAYERS,
            max_pages if token_indexer else 1,
            _LAYERS if token_indexer else 1,
            Int(py=inputs["layer"]),
            0,
            1,
            1,
            1,
            1,
            Int(py=row["max_cache"]),
            0,
            Int(py=inputs["latent_blocks"]),
        )
        ctx.synchronize()
        var got = golden.empty(Python.list(1, hidden), "float16")
        var got_sel = golden.empty(Python.list(1, _WIDTH), "int32")
        _to_host(ctx, row_out, got)
        _to_host(ctx, row_sel, got_sel)
        # The launch read these through `ptrs`.
        _ = x^
        _ = cache_lengths^
        _ = row_offsets^
        _ = lut^
        _ = latent_lut^
        var report = golden.check_row_alone(
            name, b, batched_out, batched_sel, got, got_sel, token_indexer
        )
        print(report[1])
        ok = report[0].__bool__() and ok
    return ok


def _is_decode_rows(inputs: PythonObject) raises -> Bool:
    var batch = Int(py=inputs["batch"])
    return batch > 1 and Int(py=inputs["tokens"]) == batch


def _run_case[
    limit: Float32, clamp: Bool = True
](
    ctx: DeviceContext,
    golden: PythonObject,
    w: _Weights,
    name: String,
) raises -> Bool:
    return _run_given[limit, clamp](
        ctx, golden, w, name, golden.make_case(name, _identity())
    )


def _run_given[
    limit: Float32, clamp: Bool = True
](
    ctx: DeviceContext,
    golden: PythonObject,
    w: _Weights,
    name: String,
    inputs: PythonObject,
) raises -> Bool:
    """A layer over the given selection `inputs["selection_in"]` at layer
    slot `inputs["layer"]`."""
    var tokens = Int(py=inputs["tokens"])
    var batch = Int(py=inputs["batch"])
    var hidden = Int(py=inputs["hidden"])
    var x = _to_device[.float16](ctx, inputs["x"])
    var out = ctx.enqueue_create_buffer[.float16](tokens * hidden)
    var pool = _to_device[.float16](ctx, inputs["pool"])
    var cache_lengths = _to_device[.uint32](ctx, inputs["cache_lengths"])
    var row_offsets = _to_device[.uint32](ctx, inputs["row_offsets"])
    var lut = _to_device[.uint32](ctx, inputs["lut"])
    var latent_lut = _to_device[.uint32](ctx, inputs["latent_lut"])
    var latent_blocks = Int(py=inputs["latent_blocks"])
    var selection = _to_device[.int32](ctx, inputs["selection_in"])
    var freqs = _to_device[.float16](ctx, inputs["freqs"])
    ctx.synchronize()

    # The layer kernel's pointer arguments in signature order; the mHC and
    # indexer slots this layer does not read hold a live buffer.
    var unused = _vp(x)
    var ptrs = StaticTuple[VPtr, _NPTR](fill=unused)
    ptrs[0] = _vp(x)
    ptrs[1] = _vp(out)
    ptrs[6] = _vp(w.a_gamma)
    ptrs[7] = _vp(w.w_qa)
    ptrs[8] = _vp(w.w_kva)
    ptrs[9] = _vp(w.qa_gamma)
    ptrs[10] = _vp(w.kva_gamma)
    ptrs[18] = _vp(w.w_qb)
    ptrs[19] = _vp(w.kv_b)
    ptrs[20] = _vp(w.w_o)
    ptrs[21] = _vp(pool)
    ptrs[22] = _vp(cache_lengths)
    ptrs[23] = _vp(latent_lut)
    ptrs[24] = _vp(row_offsets)
    ptrs[36] = _vp(w.f_gamma)
    ptrs[37] = _vp(w.gate_weight)
    ptrs[38] = _vp(w.bias)
    ptrs[39] = _vp(w.shared_gate)
    ptrs[40] = _vp(w.shared_up)
    ptrs[41] = _vp(w.shared_down)
    ptrs[42] = _vp(w.experts_gate)
    ptrs[43] = _vp(w.experts_up)
    ptrs[44] = _vp(w.experts_down)
    ptrs[45] = _vp(selection)
    ptrs[46] = _vp(freqs)

    @__allow_legacy_any_origin_fields
    def launch() raises {imm}:
        _dsa_layer_launch[
            _HEADS,
            _QK,
            _V,
            _TOP_K,
            limit,
            Float32(2.5),
            Float32(0.0625),
            20,
            Float32(1e-6),
            Float32(1e-5),
            Float32(1e-6),
            Float32(1.0),
            Float32(1.0),
            mhc=False,
            rope_dim=_ROPE,
            selection_width=_WIDTH,
            swiglu_clamp=clamp,
            num_ptrs=_NPTR,
        ](
            ctx,
            ptrs,
            hidden,
            _Q_LORA,
            Int(py=inputs["experts"]),
            Int(py=inputs["inter"]),
            Int(py=inputs["moe_dim"]),
            Int(py=inputs["max_pages"]),
            _LAYERS,
            1,
            1,
            Int(py=inputs["layer"]),
            0,
            1,
            tokens,
            batch,
            Int(py=inputs["max_prompt"]),
            Int(py=inputs["max_cache"]),
            latent_blocks=latent_blocks,
            decode_rows=DSA_DECODE_ROWS_LIMIT,
        )

    launch()
    ctx.synchronize()
    if _bench_iters() > 0:
        _bench(ctx, name, launch)
        # The launches read these buffers through `ptrs`.
        _ = x^
        _ = out^
        _ = pool^
        _ = cache_lengths^
        _ = row_offsets^
        _ = lut^
        _ = latent_lut^
        _ = selection^
        _ = freqs^
        return True

    var got = golden.empty(Python.list(tokens, hidden), "float16")
    var got_pool = golden.empty(inputs["pool"].shape, "float16")
    ctx.enqueue_copy(got.ctypes.data.unsafe_get_as_pointer[.float16](), out)
    ctx.enqueue_copy(
        got_pool.ctypes.data.unsafe_get_as_pointer[.float16](), pool
    )
    ctx.synchronize()
    var report = golden.check(name, inputs, got, got_pool)
    print(report[1])
    var ok = report[0].__bool__()
    if _is_decode_rows(inputs) and not _identity():
        ok = (
            _rows_alone[limit, True, clamp, False](
                ctx, golden, inputs, ptrs, got, got, name
            )
            and ok
        )
    # The rows' launches read these through `ptrs`.
    _ = pool^
    _ = freqs^
    return ok


@fieldwise_init
struct _IndexWeights(Movable):
    var w_wk: DeviceBuffer[DType.float16]
    var kn_gamma: DeviceBuffer[DType.float16]
    var kn_beta: DeviceBuffer[DType.float16]
    var w_wp: DeviceBuffer[DType.float16]
    var w_wqb: DeviceBuffer[DType.float16]


def _index_weights(ctx: DeviceContext, w: PythonObject) raises -> _IndexWeights:
    return _IndexWeights(
        _to_device[.float16](ctx, w["w_wk"]),
        _to_device[.float16](ctx, w["kn_gamma"]),
        _to_device[.float16](ctx, w["kn_beta"]),
        _to_device[.float16](ctx, w["w_wp"]),
        _to_device[.float16](ctx, w["w_wqb"]),
    )


def _to_host[
    dtype: DType
](ctx: DeviceContext, buffer: DeviceBuffer[dtype], array: PythonObject) raises:
    ctx.enqueue_copy(array.ctypes.data.unsafe_get_as_pointer[dtype](), buffer)
    ctx.synchronize()


def _run_full_case[
    limit: Float32, moe: Bool, clamp: Bool = True
](
    ctx: DeviceContext,
    golden: PythonObject,
    w: _Weights,
    iw: _IndexWeights,
    name: String,
    pair: Bool = False,
) raises -> Bool:
    """A full layer at slot `_LAYER_IDX`; with `pair`, then a shared layer
    at the other slot over its output and selection (`shared_case`)."""
    var inputs = golden.make_case(name)
    var tokens = Int(py=inputs["tokens"])
    var batch = Int(py=inputs["batch"])
    var hidden = Int(py=inputs["hidden"])
    var max_pages = Int(py=inputs["max_pages"])
    var max_prompt = Int(py=inputs["max_prompt"])
    var max_cache = Int(py=inputs["max_cache"])
    var x = _to_device[.float16](ctx, inputs["x"])
    var out = ctx.enqueue_create_buffer[.float16](tokens * hidden)
    var pool = _to_device[.float16](ctx, inputs["pool"])
    var cache_lengths = _to_device[.uint32](ctx, inputs["cache_lengths"])
    var row_offsets = _to_device[.uint32](ctx, inputs["row_offsets"])
    var lut = _to_device[.uint32](ctx, inputs["lut"])
    var latent_lut = _to_device[.uint32](ctx, inputs["latent_lut"])
    var latent_blocks = Int(py=inputs["latent_blocks"])
    var selection = _to_device[.int32](ctx, inputs["selection"])
    var freqs = _to_device[.float16](ctx, inputs["freqs"])
    var codes = _to_device[.int8](ctx, inputs["index_codes"])
    var scales = _to_device[.float16](ctx, inputs["index_scales"])
    ctx.synchronize()

    var unused = _vp(x)
    var ptrs = StaticTuple[VPtr, _NPTR](fill=unused)
    ptrs[0] = _vp(x)
    ptrs[1] = _vp(out)
    ptrs[6] = _vp(w.a_gamma)
    ptrs[7] = _vp(w.w_qa)
    ptrs[8] = _vp(w.w_kva)
    ptrs[9] = _vp(w.qa_gamma)
    ptrs[10] = _vp(w.kva_gamma)
    ptrs[11] = _vp(iw.w_wk)
    ptrs[13] = _vp(iw.w_wp)
    ptrs[14] = _vp(iw.kn_gamma)
    ptrs[15] = _vp(iw.kn_beta)
    ptrs[17] = _vp(iw.w_wqb)
    ptrs[18] = _vp(w.w_qb)
    ptrs[19] = _vp(w.kv_b)
    ptrs[20] = _vp(w.w_o)
    ptrs[21] = _vp(pool)
    ptrs[22] = _vp(cache_lengths)
    ptrs[23] = _vp(latent_lut)
    ptrs[24] = _vp(row_offsets)
    ptrs[27] = _vp(codes)
    ptrs[28] = _vp(scales)
    ptrs[29] = _vp(lut)
    ptrs[36] = _vp(w.f_gamma)
    ptrs[37] = _vp(w.gate_weight)
    ptrs[38] = _vp(w.bias)
    ptrs[39] = _vp(w.shared_gate)
    ptrs[40] = _vp(w.shared_up)
    ptrs[41] = _vp(w.shared_down)
    ptrs[42] = _vp(w.experts_gate)
    ptrs[43] = _vp(w.experts_up)
    ptrs[44] = _vp(w.experts_down)
    ptrs[45] = _vp(selection)
    ptrs[46] = _vp(freqs)

    @__allow_legacy_any_origin_fields
    def launch() raises {imm}:
        _dsa_layer_launch[
            _HEADS,
            _QK,
            _V,
            _TOP_K,
            limit,
            Float32(2.5),
            Float32(0.0625),
            20,
            Float32(1e-6),
            Float32(1e-5),
            Float32(1e-6),
            Float32(0.17677669529663687),
            Float32(0.08838834764831845),
            mhc=False,
            rope_dim=_ROPE,
            selection_width=_WIDTH,
            token_indexer=True,
            moe=moe,
            swiglu_clamp=clamp,
            num_ptrs=_NPTR,
        ](
            ctx,
            ptrs,
            hidden,
            _Q_LORA,
            Int(py=inputs["experts"]),
            Int(py=inputs["inter"]),
            Int(py=inputs["moe_dim"]),
            max_pages,
            _LAYERS,
            max_pages,
            _LAYERS,
            _LAYER_IDX,
            0,
            1,
            tokens,
            batch,
            max_prompt,
            max_cache,
            Int(py=inputs["score_budget"]),
            latent_blocks,
            decode_rows=DSA_DECODE_ROWS_LIMIT,
        )

    launch()
    ctx.synchronize()
    if _bench_iters() > 0:
        _bench(ctx, name, launch)
        # The launches read these buffers through `ptrs`.
        _ = x^
        _ = out^
        _ = pool^
        _ = cache_lengths^
        _ = row_offsets^
        _ = lut^
        _ = latent_lut^
        _ = selection^
        _ = freqs^
        _ = codes^
        _ = scales^
        return True

    # The standalone indexer on the golden's indexer inputs and its own copy
    # of the index-K cache.
    var index = golden.index_inputs(inputs)
    var ref_q = index["q"]
    var q_d = _to_device[.float16](ctx, ref_q)
    var k_d = _to_device[.float16](ctx, index["k"])
    var qs_d = _to_device[.float32](ctx, index["qs"])
    var ref_codes_d = _to_device[.int8](ctx, inputs["index_codes"])
    var ref_scales_d = _to_device[.float16](ctx, inputs["index_scales"])
    var ref_sel_d = ctx.enqueue_create_buffer[.int32](tokens * _WIDTH)
    ctx.synchronize()
    glm53_index_rope_store(
        ctx,
        q_d.unsafe_ptr().as_unsafe_any_origin(),
        k_d.unsafe_ptr().as_unsafe_any_origin(),
        freqs.unsafe_ptr().as_unsafe_any_origin(),
        row_offsets.unsafe_ptr().as_unsafe_any_origin(),
        cache_lengths.unsafe_ptr().as_unsafe_any_origin(),
        ref_codes_d.unsafe_ptr().as_unsafe_any_origin(),
        ref_scales_d.unsafe_ptr().as_unsafe_any_origin(),
        lut.unsafe_ptr().as_unsafe_any_origin(),
        batch,
        tokens,
        max_pages,
        _LAYERS,
        _LAYER_IDX,
    )
    glm53_index_score_topk[GLM53_INDEX_TOKEN_SEL_MAXC, 1](
        ctx,
        ref_sel_d.unsafe_ptr().as_unsafe_any_origin(),
        q_d.unsafe_ptr().as_unsafe_any_origin(),
        qs_d.unsafe_ptr().as_unsafe_any_origin(),
        ref_codes_d.unsafe_ptr().as_unsafe_any_origin(),
        ref_scales_d.unsafe_ptr().as_unsafe_any_origin(),
        lut.unsafe_ptr().as_unsafe_any_origin(),
        row_offsets.unsafe_ptr().as_unsafe_any_origin(),
        cache_lengths.unsafe_ptr().as_unsafe_any_origin(),
        batch,
        tokens,
        max_prompt,
        max_cache,
        max_pages,
        _LAYERS,
        _LAYER_IDX,
        Optional[F32Ptr](None),
        mla_lut=latent_lut.unsafe_ptr().as_unsafe_any_origin(),
        mla_lut_stride=max_pages,
        mla_blocks=latent_blocks,
    )
    ctx.synchronize()

    var got = golden.empty(Python.list(tokens, hidden), "float16")
    var got_pool = golden.empty(inputs["pool"].shape, "float16")
    var got_sel = golden.empty(Python.list(tokens, _WIDTH), "int32")
    var got_codes = golden.empty(inputs["index_codes"].shape, "int8")
    var got_scales = golden.empty(inputs["index_scales"].shape, "float16")
    var ref_sel = golden.empty(Python.list(tokens, _WIDTH), "int32")
    var ref_codes = golden.empty(inputs["index_codes"].shape, "int8")
    var ref_scales = golden.empty(inputs["index_scales"].shape, "float16")
    _to_host(ctx, out, got)
    _to_host(ctx, pool, got_pool)
    _to_host(ctx, selection, got_sel)
    _to_host(ctx, codes, got_codes)
    _to_host(ctx, scales, got_scales)
    _to_host(ctx, ref_sel_d, ref_sel)
    _to_host(ctx, ref_codes_d, ref_codes)
    _to_host(ctx, ref_scales_d, ref_scales)
    _to_host(ctx, q_d, ref_q)
    var report = golden.check_full(
        name,
        inputs,
        got,
        got_pool,
        got_sel,
        got_codes,
        got_scales,
        ref_sel,
        ref_codes,
        ref_scales,
        ref_q,
    )
    print(report[1])
    var ok = report[0].__bool__()
    if _is_decode_rows(inputs):
        ok = (
            _rows_alone[limit, moe, clamp, True](
                ctx, golden, inputs, ptrs, got, got_sel, name
            )
            and ok
        )
    # The rows' launches read these through `ptrs`.
    _ = pool^
    _ = codes^
    _ = scales^
    _ = freqs^
    if pair:
        ok = (
            _run_given[limit, clamp](
                ctx,
                golden,
                w,
                String(name, " shared"),
                golden.shared_case(inputs, got, got_pool, got_sel, _identity()),
            )
            and ok
        )
    return ok


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var helpers = Python.import_module("glm53_golden")
    var golden = Python.import_module("glm53_dsa_layer_plain_golden")
    golden.empty = helpers.empty
    var case_list = getenv("DSA_PLAIN_CASES", _CASES)
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        # The cases in order, each config's weights drawn and copied when the
        # config changes.
        var current = String()
        var w = Optional[_Weights](None)
        var iw = Optional[_IndexWeights](None)
        for name in case_list.split(","):
            var case_name = String(name)
            var info = golden.case_info(case_name)
            var config = String(py=info["config"])
            var dense = Bool(py=info["dense"])
            var key = String(config, "/", dense)
            if key != current:
                if w:
                    _ = w.take()
                if iw:
                    _ = iw.take()
                golden.use(config, dense)
                w = _weights(ctx, golden.weights())
                iw = _index_weights(ctx, golden.index_weights())
                current = key
            var ok: Bool
            var l744 = config == "744b"
            if dense:
                ok = _run_full_case[_FLASH_LIMIT, False, False](
                    ctx, golden, w.value(), iw.value(), case_name
                )
            elif Bool(py=info["full"]) and l744:
                ok = _run_full_case[_FLASH_LIMIT, True, False](
                    ctx, golden, w.value(), iw.value(), case_name
                )
            elif Bool(py=info["full"]):
                ok = _run_full_case[_FLASH_LIMIT, True](
                    ctx,
                    golden,
                    w.value(),
                    iw.value(),
                    case_name,
                    Bool(py=info["pair"]),
                )
            elif l744:
                ok = _run_case[_FLASH_LIMIT, False](
                    ctx, golden, w.value(), case_name
                )
            else:
                ok = _run_case[_FLASH_LIMIT](ctx, golden, w.value(), case_name)
            if not ok:
                all_ok = False
    print("dsa layer plain:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
