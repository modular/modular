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
"""The Engram gate of DeepSeek V4.1 on Dragonfly (aic100 and aic200).

The `wkv` projection gives each token one key per residual copy and a shared
value: `kv[t]` holds keys 0 to 3, then the value, 5120 channels each. Copy
`c` of the residual stream gets

```text
x    = sum(h * q[c] * k[c] * key[c]) * rms(h) * rms(key[c]) / sqrt(5120)
gate = sigmoid(sign(x) * sqrt(max(|x|, 1e-6)))
out[t, c] = h + gate * value
```

with `h = hidden[t, c]` and `rms(v) = rsqrt(mean(v * v) + epsilon)`, in fp32
from fp16 or bf16 inputs. Tokens at or past the kv rows pass through, and so
do tokens the mask turns off. The math and its order of operations are the
GPU kernel's (`engram.engram_gate.gate_of`, vLLM's
`_fused_engram_post_wkv_kernel`).

Each core takes a contiguous run of tokens in tiles. The DMA thread moves a
tile's hidden rows and kv rows into one of two VTCM slots while the compute
threads work on the other slot. The compute threads split the channels of
every copy: each sums its channels, the threads meet, split the gates of the
tile, meet, then write their channels of the four output rows over the
hidden rows in VTCM, and the DMA thread moves the rows out. `q * k` is
computed once per launch: the product of two fp16 or bf16 values is exact in
fp32. The core count, the compute threads and the tile size all come from
the target.
"""

from std.math import ceildiv, exp, rsqrt, sqrt
from std.memory import bitcast
from std.sys.intrinsics import llvm_intrinsic
from std.utils import StaticTuple

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.sync import (
    _syncht,
    sync_threads,
)
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    dma_thread_id,
    is_aic200,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    num_hvx_threads,
)
from qaic_max.vtcm import VTCMAllocator

from ..utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES
from qaic_max.dma import DMAOps

comptime ENGRAM_HC_MULT: Int = 4
"""Residual stream copies (`hc_mult`)."""

comptime ENGRAM_HIDDEN: Int = 5120
"""Channels of one copy (`hidden_size`)."""

comptime ENGRAM_KV_COLS: Int = (ENGRAM_HC_MULT + 1) * ENGRAM_HIDDEN
"""Columns of a `wkv` output row: the four keys, then the value."""

comptime _CLAMP = Float32(1e-6)
"""The gate input's magnitude floor, vLLM's `clamp_value`."""

comptime _LANES: Int = HVX_VECTOR_SIZE // 2
"""16-bit channels per HVX vector."""

comptime _VECS: Int = ENGRAM_HIDDEN // _LANES

comptime _NUM_COMPUTE_THREADS: Int = (
    num_hvx_threads() - 1 if is_aic200() else num_hvx_threads()
)
"""Compute threads: every HVX thread on aic100; on aic200 one fewer, as at
most seven run beside the HMX thread."""

comptime _DMA_THREAD: Int = dma_thread_id()

comptime _THREAD_MASK: Int = ((1 << _NUM_COMPUTE_THREADS) - 1) | (
    1 << _DMA_THREAD
)
"""The launch's threads, which are also the barrier's."""

comptime _SUMS: Int = 3 * ENGRAM_HC_MULT
"""Per thread and token: `h * h`, `key * key`, `h * q * k * key` of each
copy, at `s * 4 + c`."""

comptime _ROW_BYTES: Int = ENGRAM_HIDDEN * 2
comptime _H_BYTES: Int = ENGRAM_HC_MULT * _ROW_BYTES
comptime _KV_BYTES: Int = ENGRAM_KV_COLS * 2
comptime _TOKEN_BYTES: Int = _H_BYTES + _KV_BYTES

comptime _FIXED_VTCM: Int = 256 * 1024
"""VTCM kept out of the slots: `q`, `k`, `q * k`, the sums and the gates."""

comptime _MAX_TILE: Int = 64

comptime ENGRAM_TILE: Int = min(
    _MAX_TILE, (DRAGONFLY_VTCM_BYTES - _FIXED_VTCM) // (2 * _TOKEN_BYTES)
)
"""Most tokens of one VTCM slot; two slots fill the target's VTCM."""

comptime _PIPE_TILES: Int = 4
"""Tiles a core's run is cut into, at least, so loads overlap compute."""

comptime _U8Ptr = Pointer[UInt8, MutUnsafeUntrackedOrigin]
comptime _F32x = SIMD[DType.float32, _LANES]
comptime _U16x = SIMD[DType.uint16, _LANES]


@always_inline
def _split(index: Int, total: Int, parts: Int) -> Tuple[Int, Int]:
    """`[begin, end)` of part `index` of `total` items in `parts` contiguous
    parts, the first `total % parts` one larger."""
    var base = total // parts
    var rem = total % parts
    var begin = index * base + min(index, rem)
    return (begin, begin + base + Int(index < rem))


@always_inline
def _widen[dtype: DType](x: _U16x) -> _F32x:
    """`x` in fp32, exactly. fp16 lanes come out dealt (even lanes, then odd
    ones); `_narrow` deals them back, and every other use is lane-wise or a
    full reduction."""
    comptime if dtype == DType.bfloat16:
        return bitcast[DType.float32](x.cast[DType.uint32]() << 16)
    else:
        # `cast` lowers to a qfloat multiply by one, which is not exact.
        return bitcast[DType.float32, _LANES](
            llvm_intrinsic[
                "llvm.hexagon.V6.vcvt.sf.hf.128B",
                SIMD[DType.int32, _LANES],
                has_side_effect=False,
            ](bitcast[DType.int32, _LANES // 2](x))
        )


@always_inline
def _narrow[dtype: DType](x: _F32x) -> _U16x:
    """Rounds finite `x` to `dtype` bits, to nearest even."""
    comptime if dtype == DType.bfloat16:
        var u = bitcast[DType.uint32](x)
        return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).cast[DType.uint16]()
    else:
        var w = bitcast[DType.int32, _LANES](x)
        return bitcast[DType.uint16, _LANES](
            llvm_intrinsic[
                "llvm.hexagon.V6.vcvt.hf.sf.128B",
                SIMD[DType.int32, _LANES // 2],
                has_side_effect=False,
            ](
                w.slice[_LANES // 2](),
                w.slice[_LANES // 2, offset=_LANES // 2](),
            )
        )


@always_inline
def _gate_of(
    hh: Float32, kk: Float32, dot: Float32, epsilon: Float32
) -> Float32:
    """The gate of a row's sums, in vLLM's order of operations."""
    var hidden_rms = rsqrt(hh / Float32(ENGRAM_HIDDEN) + epsilon)
    var key_rms = rsqrt(kk / Float32(ENGRAM_HIDDEN) + epsilon)
    var x = dot * (hidden_rms * key_rms * rsqrt(Float32(ENGRAM_HIDDEN)))
    var g = sqrt(max(abs(x), _CLAMP))
    if x < 0:
        g = -g
    return 1 / (1 + exp(-g))


# The HVX bodies stay out of line: inlined, the compiler may hoist their
# vector work above the thread test, onto the DMA thread.
@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _qk_products[
    dtype: DType
](w: MutPointer[UInt16, _], qk: MutPointer[Float32, _], first: Int, last: Int):
    """`q * k` of vectors `[first, last)` of every copy; `w` holds the `q`
    rows, then the `k` rows."""
    for c in range(ENGRAM_HC_MULT):
        for v in range(first, last):
            var i = c * ENGRAM_HIDDEN + v * _LANES
            qk.unsafe_store[alignment=HVX_VECTOR_SIZE](
                i,
                _widen[dtype](
                    w.unsafe_load[width=_LANES, alignment=HVX_VECTOR_SIZE](i)
                )
                * _widen[dtype](
                    w.unsafe_load[width=_LANES, alignment=HVX_VECTOR_SIZE](
                        ENGRAM_HC_MULT * ENGRAM_HIDDEN + i
                    )
                ),
            )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _gate_sums[
    dtype: DType
](
    hs: MutPointer[UInt16, _],
    ks: MutPointer[UInt16, _],
    qk: MutPointer[Float32, _],
    sums: MutPointer[Float32, _],
    first: Int,
    last: Int,
):
    """A token's sums over vectors `[first, last)` of each copy into
    `sums`."""
    for c in range(ENGRAM_HC_MULT):
        var hh = _F32x(0)
        var kk = _F32x(0)
        var dot = _F32x(0)
        for v in range(first, last):
            var i = c * ENGRAM_HIDDEN + v * _LANES
            var h = _widen[dtype](
                hs.unsafe_load[width=_LANES, alignment=HVX_VECTOR_SIZE](i)
            )
            var key = _widen[dtype](
                ks.unsafe_load[width=_LANES, alignment=HVX_VECTOR_SIZE](i)
            )
            hh += h * h
            kk += key * key
            dot += (
                h
                * qk.unsafe_load[width=_LANES, alignment=HVX_VECTOR_SIZE](i)
                * key
            )
        sums.unsafe_offset(c)[] = hh.reduce_add()
        sums.unsafe_offset(ENGRAM_HC_MULT + c)[] = kk.reduce_add()
        sums.unsafe_offset(2 * ENGRAM_HC_MULT + c)[] = dot.reduce_add()


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _gate_rows[
    dtype: DType
](
    hs: MutPointer[UInt16, _],
    vs: MutPointer[UInt16, _],
    gates: MutPointer[Float32, _],
    first: Int,
    last: Int,
):
    """`h + gate * value` over vectors `[first, last)` of a token's four
    hidden rows, in place."""
    var g = StaticTuple[_F32x, ENGRAM_HC_MULT]()
    comptime for c in range(ENGRAM_HC_MULT):
        g[c] = _F32x(gates.unsafe_offset(c)[])
    for v in range(first, last):
        var d = v * _LANES
        var value = _widen[dtype](
            vs.unsafe_load[width=_LANES, alignment=HVX_VECTOR_SIZE](d)
        )
        comptime for c in range(ENGRAM_HC_MULT):
            var i = c * ENGRAM_HIDDEN + d
            var h = _widen[dtype](
                hs.unsafe_load[width=_LANES, alignment=HVX_VECTOR_SIZE](i)
            )
            hs.unsafe_store[alignment=HVX_VECTOR_SIZE](
                i, _narrow[dtype](g[c] * value + h)
            )


@always_inline
def _load_tile(
    hidden: _U8Ptr,
    kv: _U8Ptr,
    slot: MutPointer[UInt8, _],
    t0: Int,
    n: Int,
    kv_tokens: Int,
    hidden_t: Int,
    hidden_c: Int,
    kv_t: Int,
) -> UInt32:
    """Tokens `[t0, t0 + n)` into `slot`: their hidden rows, then the kv rows
    of those below `kv_tokens`. The last descriptor is an ordering point, so
    its handle covers the tile, and it is the only one that takes a handle.
    Strides are in elements."""
    comptime tid = UInt32(_DMA_THREAD)
    var src = hidden.unsafe_offset(2 * t0 * hidden_t)
    var live = min(n, kv_tokens - t0)
    var handle: UInt32 = 0
    if hidden_t == ENGRAM_HC_MULT * hidden_c:
        handle = DMAOps.submit_2d_region(
            tid,
            src,
            slot,
            UInt32(n * ENGRAM_HC_MULT),
            UInt32(_ROW_BYTES),
            UInt32(_ROW_BYTES),
            UInt32(2 * hidden_c),
            live <= 0,
            False,
            0,
        )
    else:
        for j in range(n):
            handle = DMAOps.submit_2d_region(
                tid,
                src.unsafe_offset(2 * j * hidden_t),
                slot.unsafe_offset(j * _H_BYTES),
                UInt32(ENGRAM_HC_MULT),
                UInt32(_ROW_BYTES),
                UInt32(_ROW_BYTES),
                UInt32(2 * hidden_c),
                j == n - 1 and live <= 0,
                True,
                0,
            )
    if live > 0:
        handle = DMAOps.submit_2d(
            tid,
            kv.unsafe_offset(2 * t0 * kv_t),
            slot.unsafe_offset(_TILE_H_BYTES),
            UInt32(live),
            UInt32(_KV_BYTES),
            UInt32(_KV_BYTES),
            UInt32(2 * kv_t),
            1,
        )
    return handle


comptime _TILE_H_BYTES: Int = ENGRAM_TILE * _H_BYTES
"""Bytes of a slot's hidden rows; its kv rows follow."""


@always_inline
def _store_tile(
    output: _U8Ptr,
    slot: MutPointer[UInt8, _],
    t0: Int,
    n: Int,
    out_t: Int,
    out_c: Int,
) -> UInt32:
    """The tile's output rows, held in the slot's hidden rows, to `output`.
    The last descriptor is an ordering point, so its handle covers the
    tile."""
    comptime tid = UInt32(_DMA_THREAD)
    var dst = output.unsafe_offset(2 * t0 * out_t)
    if out_t == ENGRAM_HC_MULT * out_c:
        return DMAOps.submit_2d(
            tid,
            slot,
            dst,
            UInt32(n * ENGRAM_HC_MULT),
            UInt32(_ROW_BYTES),
            UInt32(2 * out_c),
            UInt32(_ROW_BYTES),
            0,
        )
    var handle: UInt32 = 0
    for j in range(n):
        handle = DMAOps.submit_2d_region(
            tid,
            slot.unsafe_offset(j * _H_BYTES),
            dst.unsafe_offset(2 * j * out_t),
            UInt32(ENGRAM_HC_MULT),
            UInt32(_ROW_BYTES),
            UInt32(2 * out_c),
            UInt32(_ROW_BYTES),
            j == n - 1,
            True,
            0,
        )
    return handle


@inline(.never)
def engram_gate_body[
    dtype: DType, masked: Bool, epsilon: Float32, num_cores: Int
](
    output: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    hidden: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    kv: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    q_weight: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    k_weight: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    token_mask: _U8Ptr,
    tokens: Int,
    kv_tokens: Int,
    hidden_t: Int,
    hidden_c: Int,
    kv_t: Int,
    w_c: Int,
    mask_t: Int,
    out_t: Int,
    out_c: Int,
):
    """One core's run of tokens; see the module docstring. Strides are in
    elements."""
    comptime assert dtype in (
        DType.float16,
        DType.bfloat16,
    ), "engram gate: fp16 or bf16 only"
    comptime assert ENGRAM_TILE >= 1, "engram gate: VTCM holds no tile"
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < _NUM_COMPUTE_THREADS
    # The launch takes at most one core per token.
    var run = _split(core, tokens, min(num_cores, Int(npu_num_cores())))
    var count = run[1] - run[0]
    if count <= 0:
        return
    var tile = min(ENGRAM_TILE, ceildiv(count, _PIPE_TILES))
    var tiles = ceildiv(count, tile)

    var vtcm = VTCMAllocator()
    var w_v = vtcm.alloc[UInt16](2 * ENGRAM_HC_MULT * ENGRAM_HIDDEN)
    var qk_v = vtcm.alloc[Float32](ENGRAM_HC_MULT * ENGRAM_HIDDEN)
    var sums_v = vtcm.alloc[Float32](ENGRAM_TILE * _NUM_COMPUTE_THREADS * _SUMS)
    var gates_v = vtcm.alloc[Float32](ENGRAM_TILE * ENGRAM_HC_MULT)
    var slots = vtcm.alloc[UInt8](2 * ENGRAM_TILE * _TOKEN_BYTES)

    var hidden8 = hidden.unsafe_bitcast[UInt8]()
    var kv8 = kv.unsafe_bitcast[UInt8]()
    var out8 = output.unsafe_bitcast[UInt8]()
    var mine = _split(Int(tid), _VECS, _NUM_COMPUTE_THREADS)

    var h_in: UInt32 = 0
    var h_out: UInt32 = 0
    # The weights stream on a compute thread's engine, beside the first tile
    # on the DMA thread's.
    if tid == 0:
        # No handle: an unwaited handle stays on the thread's DMA queue. The
        # ordered `k_weight` copy's handle covers this copy.
        _ = DMAOps.submit_2d_region(
            tid,
            q_weight.unsafe_bitcast[UInt8](),
            w_v.unsafe_bitcast[UInt8](),
            UInt32(ENGRAM_HC_MULT),
            UInt32(_ROW_BYTES),
            UInt32(_ROW_BYTES),
            UInt32(2 * w_c),
            False,
            True,
            0,
        )
        _ = DMAOps.wait(
            DMAOps.submit_2d(
                tid,
                k_weight.unsafe_bitcast[UInt8](),
                w_v.unsafe_bitcast[UInt8]().unsafe_offset(_H_BYTES),
                UInt32(ENGRAM_HC_MULT),
                UInt32(_ROW_BYTES),
                UInt32(_ROW_BYTES),
                UInt32(2 * w_c),
                1,
            )
        )
    elif tid == UInt32(_DMA_THREAD):
        h_in = _load_tile(
            hidden8,
            kv8,
            slots.unsafe_bitcast[UInt8](),
            run[0],
            min(tile, count),
            kv_tokens,
            hidden_t,
            hidden_c,
            kv_t,
        )
    sync_threads[mask=_THREAD_MASK, name="engram_gate_sync"](tid)
    # Each thread reads back only its own channels of `q * k`.
    if is_compute:
        _qk_products[dtype](
            w_v.unsafe_bitcast[UInt16](), qk_v, mine[0], mine[1]
        )

    for i in range(tiles):
        var t0 = run[0] + i * tile
        var n = min(tile, run[1] - t0)
        var slot = slots.unsafe_bitcast[UInt8]().unsafe_offset(
            (i % 2) * ENGRAM_TILE * _TOKEN_BYTES
        )
        var hs = slot.unsafe_bitcast[UInt16]()
        var ks = slot.unsafe_offset(_TILE_H_BYTES).unsafe_bitcast[UInt16]()
        if tid == UInt32(_DMA_THREAD):
            _ = DMAOps.wait(h_in)
        sync_threads[mask=_THREAD_MASK, name="engram_gate_sync"](tid)

        if tid == UInt32(_DMA_THREAD):
            # The next tile's slot is free once the tile before this one
            # has left it.
            if i >= 1:
                _ = DMAOps.wait(h_out)
            if i + 1 < tiles:
                var t1 = t0 + tile
                h_in = _load_tile(
                    hidden8,
                    kv8,
                    slots.unsafe_bitcast[UInt8]().unsafe_offset(
                        ((i + 1) % 2) * ENGRAM_TILE * _TOKEN_BYTES
                    ),
                    t1,
                    min(tile, run[1] - t1),
                    kv_tokens,
                    hidden_t,
                    hidden_c,
                    kv_t,
                )
        elif is_compute:
            for j in range(min(n, kv_tokens - t0)):
                _gate_sums[dtype](
                    hs.unsafe_offset(j * ENGRAM_HC_MULT * ENGRAM_HIDDEN),
                    ks.unsafe_offset(j * ENGRAM_KV_COLS),
                    qk_v,
                    sums_v.unsafe_offset(
                        (j * _NUM_COMPUTE_THREADS + Int(tid)) * _SUMS
                    ),
                    mine[0],
                    mine[1],
                )
        sync_threads[mask=_THREAD_MASK, name="engram_gate_sync"](tid)

        if is_compute:
            var pairs = _split(
                Int(tid), n * ENGRAM_HC_MULT, _NUM_COMPUTE_THREADS
            )
            for p in range(pairs[0], pairs[1]):
                var j = p // ENGRAM_HC_MULT
                var c = p % ENGRAM_HC_MULT
                var t = t0 + j
                var on = t < kv_tokens
                comptime if masked:
                    on = on and token_mask.unsafe_offset(t * mask_t)[] != 0
                var g = Float32(0)
                if on:
                    var hh = Float32(0)
                    var kk = Float32(0)
                    var dot = Float32(0)
                    # Thread order, so the sums do not depend on timing.
                    for l in range(_NUM_COMPUTE_THREADS):
                        var s = sums_v.unsafe_offset(
                            (j * _NUM_COMPUTE_THREADS + l) * _SUMS
                        )
                        hh += s.unsafe_offset(c)[]
                        kk += s.unsafe_offset(ENGRAM_HC_MULT + c)[]
                        dot += s.unsafe_offset(2 * ENGRAM_HC_MULT + c)[]
                    g = _gate_of(hh, kk, dot, epsilon)
                gates_v.unsafe_offset(p)[] = g
        sync_threads[mask=_THREAD_MASK, name="engram_gate_sync"](tid)

        if is_compute:
            for j in range(min(n, kv_tokens - t0)):
                _gate_rows[dtype](
                    hs.unsafe_offset(j * ENGRAM_HC_MULT * ENGRAM_HIDDEN),
                    ks.unsafe_offset(
                        j * ENGRAM_KV_COLS + ENGRAM_HC_MULT * ENGRAM_HIDDEN
                    ),
                    gates_v.unsafe_offset(j * ENGRAM_HC_MULT),
                    mine[0],
                    mine[1],
                )
            # The DMA reads VTCM: the stores land first.
            _syncht()
        sync_threads[mask=_THREAD_MASK, name="engram_gate_sync"](tid)

        if tid == UInt32(_DMA_THREAD):
            h_out = _store_tile(out8, slot, t0, n, out_t, out_c)
    if tid == UInt32(_DMA_THREAD):
        _ = DMAOps.wait(h_out)


def engram_gate_kernel[
    dtype: DType, masked: Bool, epsilon: Float32, num_cores: Int
](
    output: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    hidden: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    kv: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    q_weight: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    k_weight: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    token_mask: _U8Ptr,
    tokens: Int,
    kv_tokens: Int,
    hidden_t: Int,
    hidden_c: Int,
    kv_t: Int,
    w_c: Int,
    mask_t: Int,
    out_t: Int,
    out_c: Int,
):
    """Launches `engram_gate_body`."""
    engram_gate_body[dtype, masked, epsilon, num_cores](
        output,
        hidden,
        kv,
        q_weight,
        k_weight,
        token_mask,
        tokens,
        kv_tokens,
        hidden_t,
        hidden_c,
        kv_t,
        w_c,
        mask_t,
        out_t,
        out_c,
    )


def engram_gate[
    dtype: DType,
    //,
    masked: Bool,
    epsilon: Float32,
    num_cores: Int = DRAGONFLY_NUM_CORES,
](
    output: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    hidden: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    kv: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    q_weight: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    k_weight: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    token_mask: _U8Ptr,
    tokens: Int,
    kv_tokens: Int,
    hidden_t: Int,
    hidden_c: Int,
    kv_t: Int,
    w_c: Int,
    mask_t: Int,
    out_t: Int,
    out_c: Int,
    ctx: DeviceContext,
) raises:
    """Adds each token's gated Engram value into its four residual copies.

    Parameters:
        dtype: The activations' and weights' dtype, fp16 or bf16.
        masked: Whether `token_mask` turns tokens off.
        epsilon: The RMS epsilon (`rms_norm_eps`).
        num_cores: NSP cores the tokens are split over.

    Args:
        output: `[tokens, 4, 5120]`, strides `(out_t, out_c, 1)`; it must
            not overlap the inputs.
        hidden: The residual stream, `[tokens, 4, 5120]`, strides
            `(hidden_t, hidden_c, 1)`.
        kv: The `wkv` output, `[kv_tokens, 25600]`, row stride `kv_t`:
            four keys then the value. Tokens from `kv_tokens` on pass
            through.
        q_weight: The gate's query weight, `[4, 5120]`, row stride `w_c`.
        k_weight: The gate's key weight, `[4, 5120]`, row stride `w_c`.
        token_mask: `[kv_tokens]` bytes, stride `mask_t`, read when
            `masked`: a token whose byte is 0 passes through.
        tokens: Tokens of `hidden`.
        kv_tokens: Rows of `kv`, at most `tokens`.
        hidden_t: `hidden`'s token stride.
        hidden_c: `hidden`'s copy stride.
        kv_t: `kv`'s token stride.
        w_c: The weights' copy stride.
        mask_t: `token_mask`'s stride.
        out_t: `output`'s token stride.
        out_c: `output`'s copy stride.
        ctx: The device context.

    Raises:
        If `kv_tokens` exceeds `tokens`.
    """
    if kv_tokens > tokens or kv_tokens < 0:
        raise Error("engram gate: kv_tokens must be in [0, tokens]")
    if tokens <= 0:
        return
    comptime func = engram_gate_kernel[dtype, masked, epsilon, num_cores]
    var compiled = ctx.compile_function[func]()
    # A core per token at most: the idle cores would only add launch work.
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=min(tokens, num_cores),
            core_thread_mask=UInt32(_THREAD_MASK),
        ),
        compiled,
        output,
        hidden,
        kv,
        q_weight,
        k_weight,
        token_mask,
        tokens,
        kv_tokens,
        hidden_t,
        hidden_c,
        kv_t,
        w_c,
        mask_t,
        out_t,
        out_c,
    )
