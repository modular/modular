# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

# DOC: gpu/tensor-cores.mdx

"""
Weight-only int4 matrix multiplication on tensor cores (W4A16).

Computes C = A x W, where A holds bfloat16 activations and W holds 4-bit
integer weights with one bfloat16 scale for each group of GROUP_SIZE rows in
each column. A weight decodes as (q - 8) * scale.

The kernel stages bfloat16 A tiles and packed int4 W tiles in shared memory.
`TensorCore.load_b()` dequantizes the packed words to bfloat16 fragments in
registers, and the tensor cores multiply them with bfloat16 inputs and float32
accumulation. The host packs W in the order the loader reads it.

Requires an NVIDIA GPU with bfloat16 tensor cores (Ampere, sm_80, or later).
"""

from std.sys import exit, has_accelerator

from max.gpu import WARP_SIZE, block_idx, lane_id
from max.gpu.host import DeviceContext, default_accelerator
from max.gpu.sync import barrier
from layout import (
    ImmTileTensor,
    MutTileTensor,
    TileTensor,
    coord,
    row_major,
    stack_allocation,
)
from layout.tensor_core import TensorCore
from layout.tile_io import copy_dram_to_sram

# Problem size.
comptime M = 64
comptime N = 128
comptime K = 256
comptime GROUP_SIZE = 64

# The int4 loader supports one instruction shape: bfloat16 inputs, float32
# accumulator, 16x8x16.
comptime MMA_M = 16
comptime MMA_N = 8
comptime MMA_K = 16

# One warp computes one BM x BN output tile. BN = 64 is the width of one
# packed panel, and BK = GROUP_SIZE so each K step uses one row of scales.
comptime BM = 32
comptime BN = 64
comptime BK = GROUP_SIZE

comptime NUM_M_MMAS = BM // MMA_M
comptime NUM_N_MMAS = BN // MMA_N

# Eight 4-bit weights fit in one 32-bit word, so one 16 x 64 MMA_K step of a
# panel is 128 words: four words for each lane.
comptime WORDS_PER_MMA_K = MMA_K * BN // 8
comptime WORDS_PER_BK = (BK // MMA_K) * WORDS_PER_MMA_K

comptime a_layout = row_major[M, K]()
comptime w_layout = row_major[K, N]()
comptime packed_layout = row_major[N // BN, (K // MMA_K) * WORDS_PER_MMA_K]()
comptime scales_layout = row_major[K // GROUP_SIZE, N]()
comptime c_layout = row_major[M, N]()


def int4_matmul_kernel(
    a: ImmTileTensor[.bfloat16, type_of(a_layout), ImmUnsafeUntrackedOrigin],
    w_packed: ImmTileTensor[
        .uint32, type_of(packed_layout), ImmUnsafeUntrackedOrigin
    ],
    scales: ImmTileTensor[
        .bfloat16, type_of(scales_layout), ImmUnsafeUntrackedOrigin
    ],
    c: MutTileTensor[.float32, type_of(c_layout), MutUnsafeUntrackedOrigin],
):
    comptime assert a.flat_rank == 2 and w_packed.flat_rank == 2
    comptime assert scales.flat_rank == 2 and c.flat_rank == 2

    comptime MmaOp = TensorCore[.float32, .bfloat16, coord[MMA_M, MMA_N, MMA_K]]
    comptime a_frag_size = MmaOp.a_reg_type.length
    comptime b_frag_size = MmaOp.b_reg_type.length
    comptime c_frag_size = MmaOp.c_reg_type.length
    var mma_op = MmaOp()

    var a_smem = stack_allocation[.bfloat16, address_space=.shared](
        row_major[BM, BK]()
    )
    var w_smem = stack_allocation[.uint32, address_space=.shared](
        row_major[1, WORDS_PER_BK]()
    )

    # Register fragments. Each row holds one MMA operand for this lane.
    var a_frags = stack_allocation[.bfloat16, address_space=.local](
        row_major[NUM_M_MMAS, a_frag_size]()
    )
    var b_frags = stack_allocation[.bfloat16, address_space=.local](
        row_major[NUM_N_MMAS, b_frag_size]()
    )
    var b_scales = stack_allocation[.bfloat16, address_space=.local](
        row_major[NUM_N_MMAS, 1]()
    )
    var c_frags = stack_allocation[.float32, address_space=.local](
        row_major[NUM_M_MMAS * NUM_N_MMAS, c_frag_size]()
    ).fill(0)

    var lane = lane_id()

    for k_i in range(K // BK):
        copy_dram_to_sram[thread_layout=row_major[4, 8]()](
            a_smem, a.tile[BM, BK](block_idx.y, k_i)
        )
        copy_dram_to_sram[thread_layout=row_major[1, WARP_SIZE]()](
            w_smem, w_packed.tile[1, WORDS_PER_BK](block_idx.x, k_i)
        )

        # Lane L holds column 8 * f + L // 4 of fragment f, so it needs the
        # scale of that column for this group.
        comptime for f in range(NUM_N_MMAS):
            b_scales[f, 0] = scales[
                k_i, block_idx.x * BN + f * MMA_N + lane // 4
            ]

        barrier()

        comptime for mma_k in range(BK // MMA_K):
            mma_op.load_a(a_smem, a_frags, mma_k)
            mma_op.load_b(w_smem, b_frags, b_scales, mma_k)
            mma_op.mma(
                a_frags.vectorize[1, a_frag_size](),
                b_frags.vectorize[1, b_frag_size](),
                c_frags.vectorize[1, c_frag_size](),
            )

        barrier()

    var c_tile = c.tile[BM, BN](block_idx.y, block_idx.x)
    comptime for m in range(NUM_M_MMAS):
        comptime for n in range(NUM_N_MMAS):
            # `mma()` stores the accumulator for tile (m, n) at row
            # n * NUM_M_MMAS + m.
            mma_op.store_d(
                c_tile.tile[MMA_M, MMA_N](m, n),
                c_frags.tile[1, c_frag_size](n * NUM_M_MMAS + m, 0),
            )


def pack_int4_weights(
    q: TileTensor[.uint8, type_of(w_layout), ...],
    packed: TileTensor[mut=True, .uint32, type_of(packed_layout), ...],
):
    """Packs 4-bit weights in the order `TensorCore.load_b()` reads them.

    Each 64-column panel is split into 16 x 64 tiles, one per MMA_K step, and
    each tile into 128 words. Element (k, n) of a tile goes to the lane,
    word and nibble that load it into MMA fragment n // 8.
    """
    comptime assert q.flat_rank == 2 and packed.flat_rank == 2
    _ = packed.fill(0)
    for k in range(K):
        for n in range(N):
            var kk = k % MMA_K
            var nn = n % BN
            var frag = nn // MMA_N
            # The B fragment layout of the 16x8x16 MMA: lane 4 * col + t holds
            # rows 2t, 2t + 1, 2t + 8 and 2t + 9 of column col.
            var lane = (nn % MMA_N) * 4 + (kk % 8) // 2
            var reg = kk % 2 + 2 * (kk // 8)
            # Each word feeds two fragments, and each register pair of a
            # fragment takes a low and a high nibble from the word.
            var word = frag // 2
            var nibble = (frag % 2) * 2 + reg // 2 + 4 * (reg % 2)
            var col = (k // MMA_K) * WORDS_PER_MMA_K + lane * 4 + word
            var bits = (
                rebind[Scalar[.uint8]](q[k, n]).cast[.uint32]() & 0xF
            ) << UInt32(4 * nibble)
            var word_value = rebind[UInt32](packed[n // BN, col]) | bits
            packed[n // BN, col] = rebind[packed.ElementType](word_value)


def main() raises:
    comptime if not (
        has_accelerator() and default_accelerator().is_nvidia_gpu()
    ):
        print("This example requires an NVIDIA GPU with bfloat16 tensor cores")
    else:
        var ctx = DeviceContext()

        var a_host_buf = ctx.enqueue_create_host_buffer[.bfloat16](
            comptime (a_layout.size())
        )
        var q_host_buf = ctx.enqueue_create_host_buffer[.uint8](
            comptime (w_layout.size())
        )
        var packed_host_buf = ctx.enqueue_create_host_buffer[.uint32](
            comptime (packed_layout.size())
        )
        var scales_host_buf = ctx.enqueue_create_host_buffer[.bfloat16](
            comptime (scales_layout.size())
        )
        var c_host_buf = ctx.enqueue_create_host_buffer[.float32](
            comptime (c_layout.size())
        )
        ctx.synchronize()

        var a_host = TileTensor(a_host_buf, a_layout)
        var q_host = TileTensor(q_host_buf, w_layout)
        var packed_host = TileTensor(packed_host_buf, packed_layout)
        var scales_host = TileTensor(scales_host_buf, scales_layout)
        var c_host = TileTensor(c_host_buf, c_layout)

        # Small dyadic values, so every product and sum is exact in float32
        # and the result can be checked exactly.
        for m in range(M):
            for k in range(K):
                a_host[m, k] = (
                    Float32((m * 7 + k * 3) % 9 - 4).cast[.bfloat16]() * 0.25
                )
        for k in range(K):
            for n in range(N):
                q_host[k, n] = UInt8((k * 5 + n * 3 + k * n) % 16)
        for g in range(K // GROUP_SIZE):
            for n in range(N):
                scales_host[g, n] = (0.5 / Float32(1 << ((g + n) % 3))).cast[
                    .bfloat16
                ]()

        pack_int4_weights(q_host, packed_host)

        var a_buf = ctx.enqueue_create_buffer[.bfloat16](
            comptime (a_layout.size())
        )
        var packed_buf = ctx.enqueue_create_buffer[.uint32](
            comptime (packed_layout.size())
        )
        var scales_buf = ctx.enqueue_create_buffer[.bfloat16](
            comptime (scales_layout.size())
        )
        var c_buf = ctx.enqueue_create_buffer[.float32](
            comptime (c_layout.size())
        )
        ctx.enqueue_copy(dst_buf=a_buf, src_buf=a_host_buf)
        ctx.enqueue_copy(dst_buf=packed_buf, src_buf=packed_host_buf)
        ctx.enqueue_copy(dst_buf=scales_buf, src_buf=scales_host_buf)

        ctx.enqueue_function[int4_matmul_kernel](
            TileTensor(a_buf, a_layout).as_imm(),
            TileTensor(packed_buf, packed_layout).as_imm(),
            TileTensor(scales_buf, scales_layout).as_imm(),
            TileTensor(c_buf, c_layout),
            grid_dim=(N // BN, M // BM),
            block_dim=WARP_SIZE,
        )

        ctx.enqueue_copy(dst_buf=c_host_buf, src_buf=c_buf)
        ctx.synchronize()

        var errors = 0
        for m in range(M):
            for n in range(N):
                var expected: Float32 = 0
                for k in range(K):
                    var w = (
                        Float32(Int(q_host[k, n]) - 8)
                        * scales_host[k // GROUP_SIZE, n].cast[.float32]()
                    )
                    expected += a_host[m, k].cast[.float32]() * w
                var actual = c_host[m, n]
                if actual != expected:
                    if errors < 10:
                        print(
                            t"Mismatch at [{m}, {n}]: expected {expected},"
                            t" got {actual}"
                        )
                    errors += 1

        if errors == 0:
            print("int4 matmul: all", M * N, "outputs match the reference")
        else:
            print("int4 matmul:", errors, "mismatches")
            exit(1)
