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

# Isolated microbenchmark for the fused RoPE + split + paged-KV-store op
# (`qaic.rope_split_store.rope_split_store_paged_ragged_npu`).
#
# Drives the public kernel directly (no graph, no model) for fast iteration.
# Sweeps the two Gemma 4 attention regimes at prefill and decode shapes and,
# for each, prints:
#
#   ns/call    — wall-clock per call (one fused launch).
#   ess GB/s   — essential traffic / time. Essential = read qkv once + write
#                Q/K/V once + read freqs once per token; invariant to kernel
#                redundancy, so it stays comparable as the kernel changes.
#   act GB/s   — actual traffic the kernel moves / time. The kernel re-reads
#                `freqs` per head, so act > ess.
#
# The op is deeply memory-bound (arithmetic intensity ~0.67 FLOP/byte, far
# below the machine balance), so DDR bandwidth — not FLOPs — is the roofline.
#
# Values do not affect timing (the scatter addresses come from the control
# arrays, not the data), so the big qkv / q_out / kv_blocks buffers are left
# uninitialized on device; only the small control arrays are filled.
#
# Gemma 4 uses non-interleaved (HF rotate_half) RoPE, so the bench uses
# interleaved=False; the interleaved path is symmetric in cost.

from std.time import perf_counter_ns

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.rope_split_store import (
    rope_norm_split_store_paged_ragged_npu,
    rope_split_store_paged_ragged_npu,
)
from std.math import ceildiv


comptime DTYPE = DType.float16
comptime WARMUP = 3
# Each call issues one launch; keep OUTER under the ~50-deep
# command-buffer queue (qaic-jit-command-buffer-api.md §2).
comptime OUTER = 20


def run_rope_shape[
    norm_dma: Bool = False
](
    ctx: DeviceContext,
    label: String,
    num_q_heads: Int,
    num_kv_heads: Int,
    head_size: Int,
    page_size: Int,
    batch_size: Int,
    q_len: Int,
    cache_len: Int,
) raises:
    """Allocates one shape, times `OUTER` RoPE calls, prints bandwidth
    columns.

    With `norm_dma`, times the Q/K-norm store in DMA-KV mode instead, the
    form Gemma 4 runs on AI200 for a decode step past the fused attention's
    rows.
    """
    var total_seq_len = batch_size * q_len
    var q_dim = num_q_heads * head_size
    var kv_dim = num_kv_heads * head_size
    var combined_dim = q_dim + 2 * kv_dim
    var num_layers = 1
    var layer_idx = 0

    # Positions span [cache_len, cache_len + q_len) per sequence.
    var max_pos = cache_len + q_len
    var pages_per_seq = ceildiv(max_pos, page_size)
    var num_blocks = pages_per_seq * batch_size
    var lut_stride = pages_per_seq

    # --- control arrays (correctness of the scatter depends on these) ---
    var roff_h = List(length=batch_size + 1, fill=UInt32(0))
    var clen_h = List(length=batch_size, fill=UInt32(cache_len))
    var lut_h = List(
        length=batch_size * pages_per_seq,
        fill_with=lambda (i: Int) -> UInt32: UInt32(i),
    )
    for b in range(batch_size):
        roff_h[b + 1] = roff_h[b] + UInt32(q_len)

    # --- device buffers ---
    var qkv_d = ctx.enqueue_create_buffer[DTYPE](total_seq_len * combined_dim)
    var qout_d = ctx.enqueue_create_buffer[DTYPE](total_seq_len * q_dim)
    var freqs_d = ctx.enqueue_create_buffer[DTYPE](max_pos * head_size)
    var blocks_d = ctx.enqueue_create_buffer[DTYPE](
        num_blocks * 2 * num_layers * page_size * num_kv_heads * head_size
    )
    var roff_d = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clen_d = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_d = ctx.enqueue_create_buffer[.uint32](batch_size * pages_per_seq)
    var gamma_d = ctx.enqueue_create_buffer[DTYPE](head_size)
    gamma_d.enqueue_fill(Scalar[DTYPE](1))
    ctx.enqueue_copy(roff_d, roff_h)
    ctx.enqueue_copy(clen_d, clen_h)
    ctx.enqueue_copy(lut_d, lut_h)
    ctx.synchronize()

    var qkv_p = qkv_d.unsafe_ptr().as_unsafe_any_origin()
    var freqs_p = freqs_d.unsafe_ptr().as_unsafe_any_origin()
    var qout_p = qout_d.unsafe_ptr().as_unsafe_any_origin()
    var roff_p = roff_d.unsafe_ptr().as_unsafe_any_origin()
    var clen_p = clen_d.unsafe_ptr().as_unsafe_any_origin()
    var blocks_p = blocks_d.unsafe_ptr().as_unsafe_any_origin()
    var lut_p = lut_d.unsafe_ptr().as_unsafe_any_origin()
    var gamma_p = gamma_d.unsafe_ptr().as_unsafe_any_origin()

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def call() raises {imm}:
        comptime if norm_dma:
            rope_norm_split_store_paged_ragged_npu[
                interleaved=False, k_eq_v=False, dma_kv=True
            ](
                qkv_p,
                freqs_p,
                qout_p,
                roff_p,
                clen_p,
                blocks_p,
                lut_p,
                gamma_p,
                gamma_p,
                # The int8 scale operands: never read on the fp16 path.
                gamma_p,
                lut_p,
                gamma_p,
                total_seq_len,
                batch_size,
                q_dim,
                combined_dim,
                head_size,
                num_kv_heads,
                num_layers,
                page_size,
                lut_stride,
                layer_idx,
                Float32(1e-6),
                ctx,
            )
            return
        rope_split_store_paged_ragged_npu[interleaved=False](
            qkv_p,
            freqs_p,
            qout_p,
            roff_p,
            clen_p,
            blocks_p,
            lut_p,
            total_seq_len,
            batch_size,
            q_dim,
            combined_dim,
            head_size,
            num_kv_heads,
            num_layers,
            page_size,
            lut_stride,
            layer_idx,
            ctx,
        )

    for _ in range(WARMUP):
        call()
    ctx.synchronize()

    var t0 = perf_counter_ns()
    for _ in range(OUTER):
        call()
    ctx.synchronize()
    var ns = Int(perf_counter_ns() - t0) // OUTER

    var s = total_seq_len
    var hq = num_q_heads
    var hkv = num_kv_heads
    var d = head_size
    var ess_bytes = 2 * s * d * (2 * (hq + 2 * hkv) + 1)
    var act_bytes = 2 * s * d * (3 * hq + 5 * hkv)
    var ess_gbs = Float64(ess_bytes) / Float64(ns)
    var act_gbs = Float64(act_bytes) / Float64(ns)

    print(
        "  ",
        label,
        " S=",
        s,
        " B=",
        batch_size,
        " qlen=",
        q_len,
        " Hq=",
        hq,
        " Hkv=",
        hkv,
        " d=",
        d,
        " | ",
        ns,
        "ns/call  ess=",
        ess_gbs,
        "GB/s  act=",
        act_gbs,
        "GB/s",
    )

    # The kernel reaches the device buffers through pointers that don't keep
    # them alive, and the host lists' last use is an async copy; keep them all
    # alive past the sync.
    _ = qkv_d^
    _ = qout_d^
    _ = freqs_d^
    _ = blocks_d^
    _ = gamma_d^
    _ = roff_d^
    _ = clen_d^
    _ = lut_d^
    _ = roff_h^
    _ = clen_h^
    _ = lut_h^


def main() raises:
    print("== bench_rope_split_store: isolated RoPE+split+paged-store ==")
    print("   WARMUP=", WARMUP, " OUTER=", OUTER, " (1 launch/call)")
    with DeviceContext.qaic() as ctx:
        # E2E attribution: the gemma4 test prefills S=20. Real-model head
        # counts (sliding Hkv=16 d=256, global Hkv=4 d=512); per-call x layers
        # (50 sliding + 10 full of the 60-layer model) estimates RoPE's share.
        print("-- E2E gemma4 prefill S=20 (real head counts) --")
        run_rope_shape(ctx, "sliding16", 32, 16, 256, 128, 1, 20, 0)
        run_rope_shape(ctx, "global  4", 32, 4, 512, 128, 1, 20, 0)

        print("-- Gemma 4 sliding (Hq=32 Hkv=8 d=256)  prefill (B=1) --")
        run_rope_shape(ctx, "sliding", 32, 8, 256, 128, 1, 512, 0)
        run_rope_shape(ctx, "sliding", 32, 8, 256, 128, 1, 2048, 0)
        run_rope_shape(ctx, "sliding", 32, 8, 256, 128, 1, 8192, 0)

        print("-- Gemma 4 sliding (Hq=32 Hkv=8 d=256)  decode (qlen=1) --")
        run_rope_shape(ctx, "sliding", 32, 8, 256, 128, 1, 1, 2048)
        run_rope_shape(ctx, "sliding", 32, 8, 256, 128, 4, 1, 2048)
        run_rope_shape(ctx, "sliding", 32, 8, 256, 128, 16, 1, 2048)
        run_rope_shape(ctx, "sliding", 32, 8, 256, 128, 64, 1, 2048)

        print("-- Gemma 4 global (Hq=32 Hkv=4 d=512)  prefill (B=1) --")
        run_rope_shape(ctx, "global ", 32, 4, 512, 128, 1, 512, 0)
        run_rope_shape(ctx, "global ", 32, 4, 512, 128, 1, 2048, 0)
        run_rope_shape(ctx, "global ", 32, 4, 512, 128, 1, 4096, 0)

        print("-- Gemma 4 global (Hq=32 Hkv=4 d=512)  decode (qlen=1) --")
        run_rope_shape(ctx, "global ", 32, 4, 512, 128, 1, 1, 2048)
        run_rope_shape(ctx, "global ", 32, 4, 512, 128, 4, 1, 2048)
        run_rope_shape(ctx, "global ", 32, 4, 512, 128, 16, 1, 2048)
        run_rope_shape(ctx, "global ", 32, 4, 512, 128, 64, 1, 2048)

        # Gemma 4 26B-A4B on AI200 at TP4: one rank's sliding heads.
        print("-- Gemma 4 sliding, one TP4 rank, DMA-KV norm store, decode --")
        for b in [16, 32, 64, 128]:
            run_rope_shape[norm_dma=True](
                ctx, "sliding", 4, 2, 256, 128, b, 1, 2048
            )
