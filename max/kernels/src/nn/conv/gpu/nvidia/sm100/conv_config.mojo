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

"""Configuration types for SM100 structured convolution kernels.

This module provides:
- Conv2dProblemShape: Defines the convolution problem geometry
- Conv2dConfig: Kernel configuration (tile sizes, pipeline depths, etc.)

The convolution is mapped to GEMM as implicit im2col:
- M = N_batch * H_out * W_out (output spatial)
- N = K_filters (output channels)
- K = C_in * R * S (input channels * filter spatial)
"""

from std.math import ceildiv

from max.gpu.host.info import B200
from max.gpu.host.nvidia.tma import TensorMapSwizzle
from std.sys import size_of
from std.utils.coord import Coord
from std.utils.numerics import get_accum_type

from nn.conv.conv_utils import Conv2dProblemShape


# =============================================================================
# Conv2dConfig - Kernel configuration
# =============================================================================


@fieldwise_init
struct Conv2dConfig[
    act_type: DType,
    filter_type: DType,
    out_type: DType,
](Copyable, Movable):
    """Configuration for SM100 Conv2D kernel.

    This mirrors MatmulConfig but with conv-specific semantics.

    Parameters:
        act_type: Activation (input) data type.
        filter_type: Filter (weight) data type.
        out_type: Output data type.
    """

    # ========== Tile Shape ==========
    # block_tile_shape maps to GEMM tile: (M, N, K)
    # - M: batch * output_spatial (multiple output pixels)
    # - N: output_channels (multiple filters)
    # - K: input_channels * filter_area (reduction dimension)
    var block_tile_shape: Coord[Int, Int, Int]

    # MMA instruction shape
    var mma_shape: Coord[Int, Int, Int]

    # Output tile shape for epilogue
    var output_tile_shape: Coord[Int, Int]

    # ========== Pipeline Configuration ==========
    var num_pipeline_stages: Int
    var num_output_stages: Int
    var num_accum_pipeline_stages: Int
    var num_clc_pipeline_stages: Int
    var k_group_size: Int

    # ========== Cluster Configuration ==========
    var cluster_shape: Coord[Int, Int, Int]
    var cta_group: Int

    # ========== Memory Layout ==========
    var a_swizzle: TensorMapSwizzle
    var b_swizzle: TensorMapSwizzle
    var c_swizzle: TensorMapSwizzle

    # ========== Scheduling ==========
    var block_swizzle_size: Int

    # ========== Derived Types ==========

    @staticmethod
    @inline(.always)
    def accum_type() -> DType:
        """Accumulator type derived from output type."""
        return get_accum_type[Self.out_type]()

    @staticmethod
    @inline(.always)
    def default_bf16[
        swizzle: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_128B,
    ]() -> Self:
        """Default configuration for BF16 conv2d (VAE-optimized).

        Uses 2-SM cluster mode (cta_group=2) with 128×128 block tiles, matching
        the standard SM100 matmul configuration pattern.

        For cta_group=2 with MMA_M=256, MMA_N=256:
        - block_tile_shape = mma_shape // cta_group = (128, 128, BK)
        - output_tile_shape = (128, 32) - each output tile is 128 rows × 32 cols
        - cluster_shape[0] = 2 (2 CTAs in M dimension)

        BK is chosen to match the activation/filter swizzle so that the
        TMA descriptor's inner dim (channels_per_pixel = swizzle_bytes/sizeof)
        divides BK. This keeps K = C*R*S a whole multiple of BK whenever the
        dispatch guarantees C*sizeof(act_type) is a multiple of swizzle_bytes.

        Parameters:
            swizzle: Activation/filter swizzle mode. Defaults to SWIZZLE_128B
                (inner row = 128 bytes). Use SWIZZLE_64B for C_in where
                C*sizeof(dtype) is 64B-aligned but not 128B-aligned
                (e.g. bf16 C_in=96).

        Pipeline stages are dynamically computed to maximize SMEM utilization.
        """
        # BK must be a multiple of channels_per_pixel = swizzle_bytes/sizeof.
        # Picking BK = channels_per_pixel (one slab per async_copy) keeps the
        # K-iteration count aligned for any C that meets the swizzle
        # alignment gate in the dispatch.
        comptime channels_per_pixel = swizzle.bytes() // size_of[
            Self.act_type
        ]()
        comptime BK = channels_per_pixel * 2 if (
            swizzle == TensorMapSwizzle.SWIZZLE_128B
        ) else channels_per_pixel
        var config = Self(
            # 128×128 block tiles with cta_group=2 (mma_shape = 2 * block_tile)
            block_tile_shape=(128, 128, BK),
            mma_shape=(256, 256, 16),
            # Output tile: (128, 32) with SWIZZLE_64B - matches matmul pattern
            output_tile_shape=(128, 32),
            # Pipeline depths - num_pipeline_stages will be computed below
            num_pipeline_stages=4,  # Placeholder, will be maximized
            num_output_stages=2,
            num_accum_pipeline_stages=2,
            num_clc_pipeline_stages=2,
            k_group_size=1,
            # 2-SM cluster mode
            cluster_shape=(2, 1, 1),
            cta_group=2,
            # Swizzle modes for bank-conflict-free access
            a_swizzle=swizzle,
            b_swizzle=swizzle,
            # c_swizzle=SWIZZLE_64B matches output_tile_n=32 (32*2=64 bytes)
            c_swizzle=TensorMapSwizzle.SWIZZLE_64B,
            # Block swizzle for L2 locality
            block_swizzle_size=1,
        )

        # Dynamically compute optimal pipeline stages based on SMEM budget
        config._maximize_pipeline_stages_by_default()

        return config^

    @staticmethod
    @inline(.always)
    def default_bf16_1sm[
        swizzle: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_128B,
        num_pipeline_stages_override: Int = 0,
    ]() -> Self:
        """Default configuration for BF16 conv2d using 1-SM mode.

        Uses 1-SM mode (cta_group=1) with 128×128 block tiles, matching
        the CUTLASS example configuration.

        For cta_group=1 with MMA_M=128, MMA_N=128, MMA_K=16:
        - block_tile_shape = (128, 128, BK) for tile sizes
        - mma_shape = (128, 128, 16) for MMA instruction shape
        - output_tile_shape = (128, 32) with c_swizzle=SWIZZLE_64B
        - cluster_shape = (1, 1, 1) (single CTA per cluster)

        BK is chosen to match the activation/filter swizzle; see
        `default_bf16` for details.

        Parameters:
            swizzle: Activation/filter swizzle mode. Defaults to SWIZZLE_128B.
                Use SWIZZLE_64B for C_in where C*sizeof(dtype) is 64B-aligned
                but not 128B-aligned (e.g. bf16 C_in=96).
            num_pipeline_stages_override: If > 0, use this value for
                num_pipeline_stages instead of the auto-sizer. Used when the
                auto-sizer over-estimates the stage budget (e.g. at smaller BK
                it doesn't account for conv-specific SMEM like SourceTiles).

        Pipeline stages are dynamically computed to maximize SMEM utilization
        unless `num_pipeline_stages_override` is provided.
        """
        comptime channels_per_pixel = swizzle.bytes() // size_of[
            Self.act_type
        ]()
        comptime BK = channels_per_pixel * 2 if (
            swizzle == TensorMapSwizzle.SWIZZLE_128B
        ) else channels_per_pixel
        var config = Self(
            # 128×128 block tiles with cta_group=1
            block_tile_shape=(128, 128, BK),
            # MMA shape: M=128, N=128, K=16 (K is reduction per MMA instruction)
            mma_shape=(128, 128, 16),
            # Output tile: (128, 32) with SWIZZLE_64B
            output_tile_shape=(128, 32),
            # Pipeline depths - num_pipeline_stages will be computed below
            num_pipeline_stages=4,  # Placeholder, will be maximized
            num_output_stages=2,
            num_accum_pipeline_stages=2,
            num_clc_pipeline_stages=2,
            k_group_size=1,
            # 1-SM mode
            cluster_shape=(1, 1, 1),
            cta_group=1,
            # Swizzle modes for bank-conflict-free access
            a_swizzle=swizzle,
            b_swizzle=swizzle,
            # c_swizzle=SWIZZLE_64B matches output_tile_n=32 (32*2=64 bytes)
            c_swizzle=TensorMapSwizzle.SWIZZLE_64B,
            # Block swizzle for L2 locality
            block_swizzle_size=1,
        )

        comptime if num_pipeline_stages_override > 0:
            config.num_pipeline_stages = num_pipeline_stages_override
        else:
            # Dynamically compute optimal pipeline stages based on SMEM budget
            config._maximize_pipeline_stages_by_default()

        return config^

    @staticmethod
    @inline(.always)
    def default_fp16[
        swizzle: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_128B,
    ]() -> Self:
        """Default configuration for FP16 conv2d.

        Parameters:
            swizzle: Activation/filter swizzle mode. See `default_bf16`.
        """
        # Same as BF16 for now - inherits dynamic pipeline stages
        return Self.default_bf16[swizzle=swizzle]()

    def _maximize_pipeline_stages_by_default(mut self):
        """Dynamically compute optimal pipeline stages based on SMEM budget.

        This mirrors MatmulConfig._maximize_pipeline_stages_by_default() with
        one conv-specific addition: source SMEM for the residual TMA loads.
        Conv's epi_load warp pre-fetches `num_inner_stages = MMA_N / OutputN`
        source sub-tiles per work item (see `conv_smem.mojo` SourceTiles),
        so source SMEM has to be subtracted from the input-pipeline budget
        or the kernel will overshoot the per-SM limit.
        """
        # B200 has 228KB SMEM per SM; reserve 1KB for misc overhead
        comptime b200_smem = B200.gpu_info().shared_memory_per_multiprocessor - 1024

        # Fixed overhead: output tiles + tmem addr/mbar
        var c_smem_bytes = (
            self.output_tile_shape[0]
            * self.output_tile_shape[1]
            * self.num_output_stages
            * size_of[Self.out_type]()
        )
        # Add tmem addr (4 bytes) and tmem dealloc mbar (8 bytes)
        var output_smem_bytes = c_smem_bytes + 12

        # Source SMEM for the residual path. The epilogue-load pipeline
        # holds one (BM x OutputN) sub-tile per inner epilogue stage; sized
        # for the worst case (residual enabled) so a single config works for
        # both the residual and non-residual entry points.
        var num_inner_stages = self.mma_shape[1] // self.output_tile_shape[1]
        var source_smem_bytes = (
            self.output_tile_shape[0]
            * self.output_tile_shape[1]
            * num_inner_stages
            * size_of[Self.out_type]()
        )

        # CLC pipeline: response 128B + clc mbar 16B + clc-load mbar 16B = 160B per stage
        var clc_smem_bytes = 160 * self.num_clc_pipeline_stages

        # MMA output pipeline barriers
        var mma_output_smem_bytes = self.num_accum_pipeline_stages * 16

        # Per-stage cost: activation tiles + filter tiles + barriers
        var act_smem_bytes_per_stage = (
            self.block_tile_shape[0]
            * self.block_tile_shape[2]
            * size_of[Self.act_type]()
        )
        var filter_smem_bytes_per_stage = (
            self.block_tile_shape[1]
            * self.block_tile_shape[2]
            * size_of[Self.filter_type]()
        )
        # Include 16 bytes for consumer and producer mbar per stage
        var input_smem_per_stage = (
            act_smem_bytes_per_stage + filter_smem_bytes_per_stage + 16
        )

        # Compute maximum pipeline stages
        self.num_pipeline_stages = (
            b200_smem
            - output_smem_bytes
            - source_smem_bytes
            - clc_smem_bytes
            - mma_output_smem_bytes
        ) // input_smem_per_stage
