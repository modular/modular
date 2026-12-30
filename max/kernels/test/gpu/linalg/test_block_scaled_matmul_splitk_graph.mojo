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
"""MXFP8 block-scaled split-K recorded into a device graph with PDL, as in
serving with graph capture. Small integer operands and unit scales keep every
fp32 partial exact, so the split output must equal the unsplit one bit for
bit, across many back-to-back replays."""

from layout import Idx, TileTensor, row_major
from max.gpu.host import (
    DeviceBuffer,
    DeviceContext,
    DeviceGraph,
    DeviceGraphBuilder,
)
from max.gpu.primitives.grid_controls import PDLLevel
from max.gpu.compute.arch.mma_nvidia_sm100 import UMMAKind
from std.math import align_up, ceildiv

from linalg.fp4_utils import (
    MXFP8_SF_DTYPE,
    MXFP8_SF_VECTOR_SIZE,
    SF_ATOM_K,
    SF_ATOM_M,
    SF_MN_GROUP_SIZE,
    set_scale_factor,
)
from linalg.matmul.gpu.sm100.block_scaled_dispatch import (
    _block_scaled_matmul_with_epilogue,
)
from linalg.matmul.gpu.sm100.config import BlockScaledMatmulConfig
from linalg.utils import no_compute_fn, no_epilogue_fn

comptime M = 42
comptime N = 2048
comptime K = 6144
comptime scales_type = MXFP8_SF_DTYPE
comptime SF = MXFP8_SF_VECTOR_SIZE


def _config[
    num_split_k: Int
]() -> BlockScaledMatmulConfig[
    .float8_e4m3fn, .float8_e4m3fn, .bfloat16, scales_type, scales_type, True
]:
    return BlockScaledMatmulConfig[
        .float8_e4m3fn,
        .float8_e4m3fn,
        .bfloat16,
        scales_type,
        scales_type,
        True,
    ](
        scaling_kind=UMMAKind.KIND_MXF8F6F4,
        mma_shape=(256, 64, 32),
        cta_group=2,
        cluster_shape=(2, 1, 1),
        AB_swapped=True,
        num_accum_pipeline_stages=2,
        num_clc_pipeline_stages=0,
        num_split_k=num_split_k,
    )


def _run_split(
    ctx: DeviceContext,
    a_dev: DeviceBuffer[.float8_e4m3fn],
    b_dev: DeviceBuffer[.float8_e4m3fn],
    as_dev: DeviceBuffer[scales_type],
    bs_dev: DeviceBuffer[scales_type],
    c_dev: DeviceBuffer[.bfloat16],
) raises:
    var a_scales_shape = row_major(
        ceildiv(M, SF_MN_GROUP_SIZE),
        Idx[ceildiv(K, SF * SF_ATOM_K)],
        Idx[SF_ATOM_M[0]],
        Idx[SF_ATOM_M[1]],
        Idx[SF_ATOM_K],
    )
    var b_scales_shape = row_major(
        Idx[ceildiv(N, SF_MN_GROUP_SIZE)],
        Idx[ceildiv(K, SF * SF_ATOM_K)],
        Idx[SF_ATOM_M[0]],
        Idx[SF_ATOM_M[1]],
        Idx[SF_ATOM_K],
    )
    _block_scaled_matmul_with_epilogue[
        SF_VECTOR_SIZE=SF,
        transpose_b=True,
        config=_config[2](),
        pdl_level=PDLLevel.ON,
    ](
        TileTensor(
            c_dev.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            row_major(M, Idx[N]),
        ),
        TileTensor(a_dev, row_major(M, Idx[K])),
        TileTensor(b_dev, row_major(Idx[N], Idx[K])),
        TileTensor(as_dev, a_scales_shape),
        TileTensor(bs_dev, b_scales_shape),
        Float32(1.0),
        no_epilogue_fn,
        no_compute_fn,
        ctx,
    )


def main() raises:
    with DeviceContext() as ctx:
        var a_shape = row_major(M, Idx[K])
        var b_shape = row_major(Idx[N], Idx[K])
        var c_shape = row_major(M, Idx[N])
        var a_scales_shape = row_major(
            ceildiv(M, SF_MN_GROUP_SIZE),
            Idx[ceildiv(K, SF * SF_ATOM_K)],
            Idx[SF_ATOM_M[0]],
            Idx[SF_ATOM_M[1]],
            Idx[SF_ATOM_K],
        )
        var b_scales_shape = row_major(
            Idx[ceildiv(N, SF_MN_GROUP_SIZE)],
            Idx[ceildiv(K, SF * SF_ATOM_K)],
            Idx[SF_ATOM_M[0]],
            Idx[SF_ATOM_M[1]],
            Idx[SF_ATOM_K],
        )
        var a_host = ctx.enqueue_create_host_buffer[.float8_e4m3fn](M * K)
        var b_host = ctx.enqueue_create_host_buffer[.float8_e4m3fn](N * K)
        var as_host = ctx.enqueue_create_host_buffer[scales_type](
            a_scales_shape.product()
        )
        var bs_host = ctx.enqueue_create_host_buffer[scales_type](
            b_scales_shape.product()
        )
        for i in range(M * K):
            a_host[i] = Scalar[.float8_e4m3fn](Float32((i * 7 + 3) % 5 - 2))
        for i in range(N * K):
            b_host[i] = Scalar[.float8_e4m3fn](Float32((i * 11 + 1) % 5 - 2))
        var as_tt = TileTensor(as_host, a_scales_shape)
        var bs_tt = TileTensor(bs_host, b_scales_shape)
        for r in range(align_up(M, SF_MN_GROUP_SIZE)):
            for k in range(0, align_up(K, SF * SF_ATOM_K), SF):
                var v = Scalar[scales_type](0.0)
                if r < M and k < K:
                    v = Float32(1.0).cast[scales_type]()
                set_scale_factor[SF_VECTOR_SIZE=SF](as_tt, r, k, v)
        for r in range(align_up(N, SF_MN_GROUP_SIZE)):
            for k in range(0, align_up(K, SF * SF_ATOM_K), SF):
                var v = Scalar[scales_type](0.0)
                if r < N and k < K:
                    v = Float32(1.0).cast[scales_type]()
                set_scale_factor[SF_VECTOR_SIZE=SF](bs_tt, r, k, v)

        var a_dev = ctx.enqueue_create_buffer[.float8_e4m3fn](M * K)
        var b_dev = ctx.enqueue_create_buffer[.float8_e4m3fn](N * K)
        var as_dev = ctx.enqueue_create_buffer[scales_type](
            a_scales_shape.product()
        )
        var bs_dev = ctx.enqueue_create_buffer[scales_type](
            b_scales_shape.product()
        )
        var c_graph = ctx.enqueue_create_buffer[.bfloat16](M * N)
        var c_ref = ctx.enqueue_create_buffer[.bfloat16](M * N)
        ctx.enqueue_copy(a_dev, a_host)
        ctx.enqueue_copy(b_dev, b_host)
        ctx.enqueue_copy(as_dev, as_host)
        ctx.enqueue_copy(bs_dev, bs_host)
        var a = TileTensor(a_dev, a_shape)
        var b = TileTensor(b_dev, b_shape)
        var a_scales = TileTensor(as_dev, a_scales_shape)
        var b_scales = TileTensor(bs_dev, b_scales_shape)

        def build(mut builder: DeviceGraphBuilder) raises {imm}:
            with builder.recording_context() as rec:
                _run_split(rec, a_dev, b_dev, as_dev, bs_dev, c_graph)
                _run_split(rec, a_dev, b_dev, as_dev, bs_dev, c_graph)

        var graph = DeviceGraph.create(ctx, build)

        var c_r = TileTensor(c_ref, c_shape)
        _block_scaled_matmul_with_epilogue[
            SF_VECTOR_SIZE=SF,
            transpose_b=True,
            config=_config[1](),
        ](
            c_r,
            a,
            b,
            a_scales,
            b_scales,
            Float32(1.0),
            no_epilogue_fn,
            no_compute_fn,
            ctx,
        )
        var host_ref = ctx.enqueue_create_host_buffer[.bfloat16](M * N)
        var host_out = ctx.enqueue_create_host_buffer[.bfloat16](M * N)
        ctx.enqueue_copy(host_ref, c_ref)
        ctx.synchronize()

        for round in range(40):
            c_graph.enqueue_fill(Scalar[.bfloat16](-7))
            graph.replay()
            graph.replay()
            ctx.enqueue_copy(host_out, c_graph)
            ctx.synchronize()
            var bad = 0
            for i in range(M * N):
                if host_out[i] != host_ref[i]:
                    bad += 1
            if bad != 0:
                raise Error(t"round {round}: {bad} of {M * N} elements differ")
        print("graph replays OK")
