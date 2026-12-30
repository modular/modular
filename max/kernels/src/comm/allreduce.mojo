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
"""Multi-GPU allreduce implementation for efficient tensor reduction across GPUs.

This module provides an optimized implementation of allreduce operations across multiple GPUs,
supporting both peer-to-peer (P2P) and non-P2P communication patterns. The implementation
automatically selects between two approaches based on hardware capabilities:

1. P2P-based implementation (when P2P access is available):
   - Uses direct GPU-to-GPU memory access for better performance
   - Implements both single-stage and two-stage algorithms:
     - Single-stage for latency-bound transfers (small tensors)
     - Two-stage (reduce-scatter + all-gather) for bandwidth-bound transfers (large tensors)
   - Optimized for NVLink bandwidth utilization
   - Uses vectorized memory access and higher precision accumulation

2. Non-P2P fallback implementation:
   - Copies data through host memory when direct GPU access isn't possible
   - Simple but functional approach for systems without P2P support

The implementation is tuned for common GPU architectures (A100, H100) and includes
parameters that can be adjusted for different hardware configurations.

## Per-Device Architecture

The allreduce operation follows a per-device execution model:

1. **Single-Device Instances**: Each GPU runs its own instance of the allreduce
   operation.

2. **Parallel Execution**: The Python/Graph API layer is responsible for:
   - Creating one allreduce op instance per participating GPU.
   - Ensuring all instances execute in parallel.
   - Ensuring correctness by staging mo.fence.

3. **Device Affinity**: Each allreduce instance:
   - Executes on its assigned GPU (specified via device context).
   - Reads from all GPUs' input buffers (requires P2P access).
   - Writes only to its own output buffer.
   - Uses the same synchronization signals as other instances.

4. **Requirements**:
   - Peer-to-peer access must be enabled between all participating GPUs.
   - All instances must launch before any can complete (for synchronization).
   - The device context determines which GPU executes each instance.

Limitations:
- Maximum of 8 GPUs supported.
- Multimem mode still requires the element count to be a multiple of SIMD width.
- All input/output buffers must have identical shapes.

Non-multimem 1-stage P2P and naive epilogue accept arbitrary ``N``: the 1-stage
kernel runs a vectorized grid loop on the SIMD-aligned prefix and finishes the
last ``< simd_width`` elements with a grid-strided scalar reduce-store. Above
two ranks on NVIDIA, its vector loop loads the peers round-robin with
``_load_peers_rotated`` and sums them in global rank order; otherwise,
including on AMD, it uses ``_load_reduce``. The naive epilogue kernel uses the
same SIMD-prefix + scalar-tail pattern for ``accum → out``.

Every non-multimem algorithm here gives every rank the same bits: the sum of an
element depends on its ``ngpus`` input values alone, so a new variant must add
the peers in global rank order, whatever order it issues their loads in.

## Visual Overview

1) 1-Stage P2P (latency-bound)

   Each GPU r reads its portion from every peer buffer directly (via P2P),
   accumulates, then writes to its result using the epilogue:

       GPU r (result_r)
       src_tensors[0] ─┐
       src_tensors[1] ─┼──► Σ (high-precision accum) ──► output_lambda ──► result_r
       ...         ─┘

   Notes:
   - Non-multimem: SIMD-vector reduce on the aligned prefix; optional
     scalar tail when ``N`` is not a multiple of SIMD width. Multimem: unchanged
     full-vector loads (``N`` must be SIMD-aligned).
   - Good for small/latency-bound tensors.

2) 2-Stage P2P (bandwidth-bound)

   Stage 1 (reduce-scatter): Each GPU r reduces its assigned partition and writes
   into its own signal payload (the bytes after the Signal header).

       src_tensors[*]  ──►  reduce(partition r)  ──►  rank_sigs[r].payload  (per-GPU)

   Stage 2 (all-gather): Each GPU r gathers all partitions from peers' payloads
   and writes them to its result using the epilogue.

       [payload_0], [payload_1], ..., [payload_{ngpus-1}]  ──►  result_r (via output_lambda)

For the naive allreduce (no P2P) per-device flow and staging details, see the
`_allreduce_naive_single` docstring in this file.
"""

from std.atomic import fence
from std.collections import Array
from std.math.uutils import ualign_down
from std.math import ceildiv, clamp
from std.sys import (
    align_of,
    get_defined_int,
    is_amd_gpu,
    is_nvidia_gpu,
    simd_width_of,
    size_of,
)
from std.sys._assembly import inlined_assembly

from layout import (
    Coord,
    DefaultEngine,
    TensorEngine,
    TileTensor,
    row_major,
)
from layout.layout import TensorLayout
from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    block_dim,
    global_idx,
    grid_dim,
    thread_idx,
)
from max.gpu.sync import barrier
from max.gpu.primitives.grid_controls import (
    PDL,
    PDLLevel,
    pdl_launch_config,
)
from max.gpu.host import (
    DeviceBuffer,
    DeviceContext,
    GridBlockLaunchConfig,
    default_accelerator,
)

from std.utils import StaticTuple
from std.utils.numerics import get_accum_type

from std.collections.optional import Optional, OptionalReg

from .reducescatter import (
    CollectiveEpilogueFn,
    ReduceScatterConfig,
    _reduce_scatter_impl,
    _load_reduce,
    _target_address_space,
)
from .sync import (
    MAX_NUM_BLOCKS_UPPER_BOUND,
    Signal,
    _multi_gpu_barrier,
    circular_add,
    is_p2p_enabled,
)
from .lamport import (
    Lamport,
    LamportGeneration,
    has_neg_zero,
    lamport_arrive,
    remove_neg_zero,
    set_neg_zero,
)
from .device_query import (
    dispatch_select_comm_config,
    CommTuningConfig,
    KB,
    MB,
    GB,
)
from internal_utils import Table

# Launch geometry for the Lamport path at `ngpus=8` on `sm_100a`. The kernel
# runs one 128-bit pack per thread, so the block size alone sets the CTA count,
# `ceil(num_packs / BLOCK_SIZE)`, and therefore how much of the machine a
# decode-sized collective occupies. Two geometries cover the decode sizes, a
# narrow one over the middle message band and the wide one either side of it.
# `us` per call, median of three passes of
# `max/kernels/benchmarks/gpu/comm/bench_allreduce_lamport_geometry.yaml` on
# 8x B200, bf16, with `ALLREDUCE_PDL=True`. The graph op passes no PDL
# attribute, so at the `ngpus == 8` these bands cover, the default is off:
#
#   bytes    128 threads   256 threads
#   12288         10.10          8.92
#   49152          9.76         10.28
#   98304         10.06         10.49
#   196608        14.91         11.72
#
# Both choices hold with PDL off too (narrow vs wide: 9.78 vs 9.44 at 12 KiB,
# 10.11 vs 12.32 at 48 KiB, 10.46 vs 10.85 at 96 KiB, 11.90 vs 12.01 at
# 192 KiB), so the geometry does not depend on the launch attribute. The
# 192 KiB row is what fixes the upper edge, and it is the only row where the
# attribute flips the sign: without it the two geometries tie there.
#
# Below the band a 12 KiB message is 768 packs, three CTAs at the wide geometry
# and six at the narrow one, so splitting the threads further only adds
# per-CTA cost. Above the band a 128-thread launch is 96 CTAs, a second
# resident collective's worth of blocks competing with the grid it waits on.
comptime LAMPORT_NARROW_BLOCK_SIZE = 128
"""Block size for the Lamport path's middle message band on 8x sm_100a."""

comptime LAMPORT_WIDE_BLOCK_SIZE = 256
"""Block size for the Lamport path's small and large bands on 8x sm_100a."""

comptime LAMPORT_NARROW_BAND_MIN_BYTES = 16 * KB
"""Per-rank message size (exclusive) above which the narrow launch wins."""

comptime LAMPORT_NARROW_BAND_MAX_BYTES = 128 * KB
"""Per-rank message size (exclusive) below which the narrow launch wins."""

comptime LAMPORT_TWO_SHOT_BLOCK_SIZE = 256
"""Block size of the two-shot Lamport kernel; one thread owns a partition pack."""

comptime LAMPORT_TWO_SHOT_MIN_BYTES = 768 * KB
"""Per-rank message size (exclusive) above which 4x sm_100a takes the two-shot
Lamport kernel.

In device graphs over a producer kernel (bench_allreduce_graph.yaml, bf16), the
two-shot kernel loses to the one-shot kernel at 768 KiB (8.87 vs 8.40 us) and
beats it at 1 MiB (9.34 vs 9.78 us)."""


@inline(.always)
def _lamport_max_bytes[ngpus: Int]() -> Int:
    """Returns the largest per-rank message a Lamport kernel takes.

    The one-shot kernel fills a whole slot of every peer, so it takes
    `Lamport.MAX_SMALL_MESSAGE_BYTES`. The two-shot kernel's two phases each
    fill a `1 / ngpus` share of the slots, so it takes `ngpus / 2` times that.

    Parameters:
        ngpus: Number of ranks in the collective.

    Returns:
        The larger of the two kernels' limits, in bytes.
    """
    return max(
        Lamport.MAX_SMALL_MESSAGE_BYTES,
        ngpus * (Lamport.MAX_PACKS // 2) * Lamport.ATOMIC_BYTES,
    )


# Tuning table to get num_blocks for allreduce.


enum AllReduceAlgorithm(Equatable, TrivialRegisterPassable, Writable):
    """Selects which P2P allreduce kernel `_allreduce_p2p` launches.

    Replaces the former pair of `use_2stage` / `use_lamport` booleans with a
    single mutually-exclusive selector (the booleans could encode nonsensical
    combinations such as "2-stage and Lamport").
    """

    case ONE_STAGE
    """Latency-bound: every block reads all peers and reduces directly."""
    case TWO_STAGE
    """Bandwidth-bound: reduce-scatter into peer payloads, then all-gather."""
    case LAMPORT
    """Barrier-free negative-zero sentinel path (small messages only)."""

    def write_to(self, mut writer: Some[Writer]):
        """Writes the human-readable algorithm name.

        Args:
            writer: The writer to write to.
        """
        match self:
            case .ONE_STAGE:
                writer.write("1_stage")
            case .TWO_STAGE:
                writer.write("2_stage")
            case .LAMPORT:
                writer.write("lamport")


struct AllReduceTuningConfig(CommTuningConfig, TrivialRegisterPassable):
    """
    Parameters:
        ngpus: Number of GPUs for running allreduce.
        num_bytes: Total number of input bytes supported by the config.
        sm_version: SM version (as string).
        num_blocks: Number of thread blocks for running allreduce.
        allreduce_num_blocks: Thread blocks for the plain allreduce only, or
            None to use `num_blocks`. The fused collectives that read this
            table keep `num_blocks`.
    """

    var ngpus: Int
    var num_bytes: Int
    var sm_version: StaticString
    var num_blocks: Int
    var algorithm: AllReduceAlgorithm
    var allreduce_num_blocks: OptionalReg[Int]

    def __init__(
        out self,
        *,
        ngpus: Int,
        num_bytes: Int,
        sm_version: StaticString,
        num_blocks: Int,
        algorithm: AllReduceAlgorithm,
        allreduce_num_blocks: OptionalReg[Int] = None,
    ):
        self.ngpus = ngpus
        self.num_bytes = num_bytes
        self.sm_version = sm_version
        self.num_blocks = num_blocks
        self.algorithm = algorithm
        self.allreduce_num_blocks = allreduce_num_blocks

    def get_num_blocks(self) -> Int:
        return self.num_blocks

    def get_num_bytes(self) -> Int:
        return self.num_bytes

    def get_sm_version(self) -> StaticString:
        return self.sm_version

    def get_ngpus(self) -> Int:
        return self.ngpus

    def write_to(self, mut writer: Some[Writer]):
        """Writes the tuning config as a string.

        Args:
            writer: The writer to write to.
        """
        writer.write(
            self.ngpus,
            self.num_bytes,
            self.sm_version,
            self.num_blocks,
            self.algorithm,
        )


# Arch-specific defaults use ngpus=-1, num_bytes=-1 with the arch's sm_version.
# The global default (sm_version="default") is the ultimate fallback for
# unknown architectures -- dispatch_select_comm_config prefers arch-specific
# defaults when available.
comptime allreduce_tuning_table = Table(
    [
        # default for sm90 (encoded with ngpus=-1, num_bytes=-1)
        AllReduceTuningConfig(
            ngpus=-1,
            num_bytes=-1,
            sm_version="sm_90a",
            num_blocks=216,
            algorithm=AllReduceAlgorithm.ONE_STAGE,
        ),
        # 2xH100: 1-stage wins across all measured sizes (16KB to 128MB);
        # ratio 2/1 = 1.02 at 128MB, narrowing but no crossover.
        AllReduceTuningConfig(
            ngpus=2,
            num_bytes=(2 * GB),
            sm_version="sm_90a",
            num_blocks=216,
            algorithm=AllReduceAlgorithm.ONE_STAGE,
        ),
        # 4xH100 / 8xH100 thresholds: 1-stage wins below 1MB, 2-stage wins
        # cleanly from 1MB upward (ratio 0.83 at 1MB / ngpus=4, 0.74 at
        # 1MB / ngpus=8).
        AllReduceTuningConfig(
            ngpus=4,
            num_bytes=(512 * KB),  # 512KB: largest size where 1-stage wins.
            sm_version="sm_90a",
            num_blocks=216,
            algorithm=AllReduceAlgorithm.ONE_STAGE,
        ),
        AllReduceTuningConfig(
            ngpus=4,
            num_bytes=(128 * MB),
            sm_version="sm_90a",
            num_blocks=232,
            algorithm=AllReduceAlgorithm.TWO_STAGE,
        ),
        AllReduceTuningConfig(
            ngpus=4,
            num_bytes=(2 * GB),
            sm_version="sm_90a",
            num_blocks=216,
            algorithm=AllReduceAlgorithm.TWO_STAGE,
        ),
        AllReduceTuningConfig(
            ngpus=8,
            num_bytes=(512 * KB),
            sm_version="sm_90a",
            num_blocks=216,
            algorithm=AllReduceAlgorithm.ONE_STAGE,
        ),
        AllReduceTuningConfig(
            ngpus=8,
            num_bytes=(2 * GB),
            sm_version="sm_90a",
            num_blocks=216,
            algorithm=AllReduceAlgorithm.TWO_STAGE,
        ),
        # default for sm100 (encoded with ngpus=-1, num_bytes=-1).
        AllReduceTuningConfig(
            ngpus=-1,
            num_bytes=-1,
            sm_version="sm_100a",
            num_blocks=512,
            algorithm=AllReduceAlgorithm.ONE_STAGE,
        ),
        # B200 Lamport crossover (1 KiB - 8 MiB forced sweep): Lamport beats
        # 1-stage by ~1.1-1.68x across the small-message range, reaching
        # break-even at ~1 MiB (1-stage pulls ahead above it).
        AllReduceTuningConfig(
            ngpus=2,
            num_bytes=(1 * MB),
            sm_version="sm_100a",
            num_blocks=512,
            algorithm=AllReduceAlgorithm.LAMPORT,
        ),
        # 2xB200: 1-stage wins across all measured sizes (16KB to 256MB).
        # The 2-stage curve approaches but does not cross 1-stage in the
        # measured range (ratio 2/1 = 1.01 at 256MB).
        AllReduceTuningConfig(
            ngpus=2,
            num_bytes=(2 * GB),
            sm_version="sm_100a",
            num_blocks=512,
            algorithm=AllReduceAlgorithm.ONE_STAGE,
        ),
        # 4xB200: Lamport through 2 MiB, the two-shot kernel's limit. In
        # device graphs over a producer kernel (bench_allreduce_graph.yaml,
        # bf16), it beats 1-stage by 1.98 us at 1.125 MiB (9.50 vs 11.48 us),
        # 2.67 us at 1.5 MiB and 3.06 us at 2 MiB.
        AllReduceTuningConfig(
            ngpus=4,
            num_bytes=(2 * MB),
            sm_version="sm_100a",
            num_blocks=512,
            algorithm=AllReduceAlgorithm.LAMPORT,
        ),
        # 8xB200 / 4xB200 thresholds: 1-stage wins for latency-bound sizes,
        # 2-stage wins where bandwidth dominates. The crossover is at a
        # different size for each ngpus, so the boundary entries differ.
        AllReduceTuningConfig(
            ngpus=4,
            num_bytes=(4 * MB),  # 4MB: 1-stage wins by 9% at 4MB; 2-stage
            # wins by 25% at 8MB.
            sm_version="sm_100a",
            num_blocks=512,
            algorithm=AllReduceAlgorithm.ONE_STAGE,
        ),
        AllReduceTuningConfig(
            ngpus=4,
            num_bytes=(2 * GB),
            sm_version="sm_100a",
            num_blocks=512,
            algorithm=AllReduceAlgorithm.TWO_STAGE,
        ),
        AllReduceTuningConfig(
            ngpus=8,
            num_bytes=(1 * MB),
            sm_version="sm_100a",
            num_blocks=512,
            algorithm=AllReduceAlgorithm.LAMPORT,
        ),
        AllReduceTuningConfig(
            ngpus=8,
            num_bytes=(2 * MB),  # 2MB: 1-stage and 2-stage are within 3%
            # at 2MB; 2-stage wins by 37% at 4MB. 2MB stays in the 1-stage
            # bucket as a noise margin for sub-2MB workloads.
            sm_version="sm_100a",
            num_blocks=512,
            algorithm=AllReduceAlgorithm.ONE_STAGE,
        ),
        # The plain allreduce reads `plain_allreduce_tuning_table` for 8xB200;
        # multimem falls back here and keeps the 384-block override.
        AllReduceTuningConfig(
            ngpus=8,
            num_bytes=(2 * GB),
            sm_version="sm_100a",
            num_blocks=512,
            algorithm=AllReduceAlgorithm.TWO_STAGE,
            allreduce_num_blocks=384,
        ),
        # default for sm103 (B300, encoded with ngpus=-1, num_bytes=-1)
        AllReduceTuningConfig(
            ngpus=-1,
            num_bytes=-1,
            sm_version="sm_103a",
            num_blocks=512,
            algorithm=AllReduceAlgorithm.ONE_STAGE,
        ),
        # default for CDNA3 (MI300X, encoded with ngpus=-1, num_bytes=-1)
        AllReduceTuningConfig(
            ngpus=-1,
            num_bytes=-1,
            sm_version="CDNA3",
            num_blocks=32,
            algorithm=AllReduceAlgorithm.ONE_STAGE,
        ),
        # default for CDNA4 (MI355X, encoded with ngpus=-1, num_bytes=-1)
        AllReduceTuningConfig(
            ngpus=-1,
            num_bytes=-1,
            sm_version="CDNA4",
            num_blocks=64,
            algorithm=AllReduceAlgorithm.ONE_STAGE,
        ),
        # 2xMI355: 1-stage and 2-stage are within noise across all measured
        # sizes (busbw ~64 GB/s for both at 128MB -- XGMI bandwidth bound,
        # not algorithm bound). Keep 1-stage to match arch convention.
        AllReduceTuningConfig(
            ngpus=2,
            num_bytes=(2 * GB),
            sm_version="CDNA4",
            num_blocks=64,
            algorithm=AllReduceAlgorithm.ONE_STAGE,
        ),
        # 4xMI355 / 8xMI355 thresholds: 256KB boundary. At 256KB, 1-stage
        # ties or wins narrowly; at 512KB 2-stage starts winning (~8% on
        # ngpus=4, tie on ngpus=8); from 1MB upward 2-stage wins decisively.
        AllReduceTuningConfig(
            ngpus=4,
            num_bytes=(256 * KB),
            sm_version="CDNA4",
            num_blocks=64,
            algorithm=AllReduceAlgorithm.ONE_STAGE,
        ),
        # 4xMI355 2-stage: fewer blocks win between 4 MB and 64 MB (32 blocks
        # 2-4% faster than 64; 128 and 256 blocks 5-15% slower). Outside that
        # range 64 blocks stay. `allreduce` applies the override only to the
        # P2P 2-stage kernel.
        AllReduceTuningConfig(
            ngpus=4,
            # An entry covers sizes up to its `num_bytes`, so this ends just
            # below 4 MB, the first measured size.
            num_bytes=(4 * MB - 1),
            sm_version="CDNA4",
            num_blocks=64,
            algorithm=AllReduceAlgorithm.TWO_STAGE,
        ),
        AllReduceTuningConfig(
            ngpus=4,
            num_bytes=(64 * MB),
            sm_version="CDNA4",
            num_blocks=64,
            algorithm=AllReduceAlgorithm.TWO_STAGE,
            allreduce_num_blocks=32,
        ),
        AllReduceTuningConfig(
            ngpus=4,
            num_bytes=(2 * GB),
            sm_version="CDNA4",
            num_blocks=64,
            algorithm=AllReduceAlgorithm.TWO_STAGE,
        ),
        # No CDNA4 Lamport entry: at ngpus=8 below 64 KB (Kimi K3 TP8 decode)
        # Lamport ran but lost to 1-stage, 27.0 -> 34.5 us per call and +8.8%
        # single-stream ITL. Revisit with a CDNA4 size sweep, not by analogy to
        # the B200 entries.
        AllReduceTuningConfig(
            ngpus=8,
            num_bytes=(256 * KB),
            sm_version="CDNA4",
            num_blocks=64,
            algorithm=AllReduceAlgorithm.ONE_STAGE,
        ),
        # Recovered from pre-refactor tuning table: 44 blocks was tuned for
        # ngpus=8 / large sizes. Under the old hard-coded threshold ngpus=8 /
        # >256KB used 2-stage, so this tuning belongs to the 2-stage entry.
        AllReduceTuningConfig(
            ngpus=8,
            num_bytes=(2 * GB),
            sm_version="CDNA4",
            num_blocks=44,
            algorithm=AllReduceAlgorithm.TWO_STAGE,
        ),
        # global default for unknown architectures
        AllReduceTuningConfig(
            ngpus=-1,
            num_bytes=-1,
            sm_version="default",
            num_blocks=512,
            algorithm=AllReduceAlgorithm.ONE_STAGE,
        ),
    ],
    "allreduce_table",
)

# Plain allreduce only: the fused collectives keep reading
# `allreduce_tuning_table` (8xB200 Lamport up to 1 MiB). A (sm_version, ngpus)
# pair listed here replaces that table for the plain allreduce; every other
# pair keeps reading `allreduce_tuning_table`.
#
# 8xB200, bf16, device graph over a producer kernel
# (bench_allreduce_graph.yaml), us per call, 1-stage / 2-stage / Lamport:
#   16 KiB     7.0 / 11.7 /  8.9
#   0.25 MiB   9.3 / 15.1 / 12.4
#   0.75 MiB  14.8 / 16.0 / 23.0
#   0.875 MiB 16.5 / 16.4 / 24.6
#   1 MiB     17.9 / 17.1 / 26.0
#   1.5 MiB   23.4 / 18.0 / n/a
#   2 MiB     29.6 / 19.0 / n/a
# 1-stage is fastest up to the 0.875 MiB crossover and 2-stage above it.
# Lamport is within 0.3 us of 1-stage only at 1-2 KiB.
#
# At 384 blocks the 2-stage kernel beats 512 by 10-20% from 16MB to 1GB (426
# vs 511 us at 128MB) and ties it at 4-8MB. The fused allreduce + RMSNorm keeps
# 512: at 384 its bf16 output runs 2-11% slower from 64MB to 256MB.
comptime plain_allreduce_tuning_table = Table(
    [
        AllReduceTuningConfig(
            ngpus=-1,
            num_bytes=-1,
            sm_version="sm_100a",
            num_blocks=512,
            algorithm=AllReduceAlgorithm.ONE_STAGE,
        ),
        AllReduceTuningConfig(
            ngpus=8,
            num_bytes=(896 * KB),
            sm_version="sm_100a",
            num_blocks=512,
            algorithm=AllReduceAlgorithm.ONE_STAGE,
        ),
        AllReduceTuningConfig(
            ngpus=8,
            num_bytes=(2 * MB),
            sm_version="sm_100a",
            num_blocks=512,
            algorithm=AllReduceAlgorithm.TWO_STAGE,
        ),
        AllReduceTuningConfig(
            ngpus=8,
            num_bytes=(2 * GB),
            sm_version="sm_100a",
            num_blocks=384,
            algorithm=AllReduceAlgorithm.TWO_STAGE,
        ),
    ],
    "plain_allreduce_table",
)


@always_inline
def _plain_allreduce_config[
    ngpus: Int, sm_version: StaticString, use_multimem: Bool
](num_bytes: Int) -> AllReduceTuningConfig:
    """Selects the plain allreduce's tuning config.

    Parameters:
        ngpus: Number of ranks in the collective.
        sm_version: Target SM version string.
        use_multimem: Whether the input is multimem. Multimem keeps
            `allreduce_tuning_table`, which the plain table was not measured
            with.

    Args:
        num_bytes: Per-rank message size in bytes.

    Returns:
        The config for `num_bytes` from `plain_allreduce_tuning_table` if it
        lists this `(sm_version, ngpus)`, else from `allreduce_tuning_table`.
    """

    def _lists_pair(x: AllReduceTuningConfig) {} -> Bool:
        return x.get_sm_version() == sm_version and x.get_ngpus() == ngpus

    comptime plain_entries = plain_allreduce_tuning_table.query_index(
        rule=_lists_pair
    )
    comptime if use_multimem or len(plain_entries) == 0:
        return dispatch_select_comm_config[
            ngpus, sm_version, allreduce_tuning_table
        ](num_bytes)
    else:
        return dispatch_select_comm_config[
            ngpus, sm_version, plain_allreduce_tuning_table
        ](num_bytes)


@__name(t"naive_reduce_{dtype}")
def _naive_reduce_kernel[
    dtype: DType
](
    dst_buf: MutPointer[Scalar[dtype], MutAnyOrigin],
    src_buf: ImmPointer[Scalar[dtype], ImmAnyOrigin],
    num_elements: Int32,
):
    """
    A simple reduction kernel that adds source buffer values to destination buffer.

    Parameters:
        dtype: DType - The data type of the values being reduced.

    Args:
        dst_buf: Destination buffer to accumulate results.
        src_buf: Source buffer containing values to add.
        num_elements: Number of elements to process.

    Each thread handles multiple elements with striding for coalesced memory access.
    """
    var tid = global_idx.x
    var stride = grid_dim.x * block_dim.x
    var _num_elements = Int(num_elements)

    # Each thread handles multiple elements with striding
    for i in range(tid, _num_elements, stride):
        dst_buf.unsafe_offset(i)[] += src_buf.unsafe_offset(i)[]


@__name(t"naive_reduce_with_lambda_{dtype}")
def _naive_reduce_kernel_with_lambda[
    dtype: DType,
    out_layout: TensorLayout,
    *,
    OutputLambdaType: CollectiveEpilogueFn,
](
    output_layout: out_layout,
    src_buf: ImmPointer[Scalar[dtype], ImmAnyOrigin],
    num_elements: Int32,
    output_lambda: OutputLambdaType,
):
    """Apply ``output_lambda`` from ``src_buf`` into ``dst_buf`` (naive epilogue).

    Uses device SIMD width loads on the aligned prefix (same pattern as the
    pre-ragged vector epilogue), then grid-strided scalar loads for any tail when
    ``num_elements`` is not a multiple of SIMD width.
    """
    comptime simd_width = simd_width_of[dtype, target=default_accelerator()]()
    comptime simd_align = align_of[SIMD[dtype, simd_width]]()
    comptime scalar_align = align_of[SIMD[dtype, 1]]()
    var global_tid = global_idx.x
    var total_threads = grid_dim.x * block_dim.x
    var _num_elements = Int(num_elements)
    var num_simd_vectors = _num_elements // simd_width
    var simd_prefix_elems = num_simd_vectors * simd_width

    if num_simd_vectors > 0:
        for idx in range(global_tid, num_simd_vectors, total_threads):
            var elem_idx = idx * simd_width
            output_lambda[width=simd_width, alignment=simd_align](
                output_layout.idx2crd(elem_idx),
                src_buf.unsafe_load[width=simd_width, alignment=simd_align](
                    elem_idx
                ),
            )

    if simd_prefix_elems < _num_elements:
        for elem_idx in range(
            simd_prefix_elems + global_tid, _num_elements, total_threads
        ):
            output_lambda[width=1, alignment=scalar_align](
                output_layout.idx2crd(elem_idx),
                src_buf.unsafe_load[width=1, alignment=scalar_align](elem_idx),
            )


@inline(.always)
def _allreduce_naive_single[
    in_engine: TensorEngine,
    OutputLambdaType: CollectiveEpilogueFn,
    //,
    dtype: DType,
    ngpus: Int,
    in_layout: TensorLayout,
    in_origin: Origin,
    out_layout: TensorLayout,
    num_tensors: Int = ngpus,
](
    list_of_in_tensors: Array[
        TileTensor[dtype, in_layout, in_origin, Engine=in_engine], num_tensors
    ],
    output_layout: out_layout,
    output_lambda: OutputLambdaType,
    max_num_blocks: Int,
    ctx: DeviceContext,
) raises:
    """Naive per-device allreduce for inputs whose data pointer is host-visible.

    The staging copies below DMA each peer's input through `DeviceBuffer`,
    which needs the data pointer on the host. Engines that resolve their
    storage on the device (a stable address slot, for instance) cannot be
    staged this way, so they are rejected here rather than in the copy.

    Raises:
        If the input engine does not expose a host-visible data pointer.
    """
    comptime if in_engine == DefaultEngine[element_width=1]:
        return _allreduce_naive_single_ptr[
            ngpus=ngpus,
            num_tensors=num_tensors,
        ](
            rebind[Array[TileTensor[dtype, in_layout, in_origin], num_tensors]](
                list_of_in_tensors
            ),
            output_layout,
            output_lambda,
            max_num_blocks,
            ctx,
        )
    else:
        raise Error(
            "allreduce without P2P access requires pointer-backed input tensors"
        )


@inline(.always)
def _allreduce_naive_single_ptr[
    OutputLambdaType: CollectiveEpilogueFn,
    //,
    dtype: DType,
    ngpus: Int,
    in_layout: TensorLayout,
    in_origin: Origin,
    out_layout: TensorLayout,
    num_tensors: Int = ngpus,
](
    list_of_in_tensors: Array[
        TileTensor[dtype, in_layout, in_origin], num_tensors
    ],
    output_layout: out_layout,
    output_lambda: OutputLambdaType,
    max_num_blocks: Int,
    ctx: DeviceContext,
) raises:
    """Naive per-device allreduce using a local temporary staging buffer.

    Overview
    - One op instance runs per GPU ("device r").
    - Each instance builds its local result by summing all inputs into a local
      accumulation buffer in global rank order `0 .. ngpus - 1`, so every
      device rounds the sum identically, then writes to its own output.
    - To stage remote inputs for accumulation (no P2P), it allocates a temporary
      buffer on the current device.

    Memory layout per device (r):

        tmp_r  (device-local buffer, length = N elements)

    Parameters:
        dtype: The data type of tensor elements.
        ngpus: Number of GPUs participating in allreduce.
        in_layout: Layout of the input TileTensors.
        in_origin: Origin of the input TileTensors.
        out_layout: Layout of the output TileTensor.
        num_tensors: Number of buffers to process (defaults to ngpus).

    Per-device flow (device r):

        for each i in 0 .. ngpus - 1:
          i == r:  in_r  ───────►  accumulate into A_r
          i != r:  in_i  ──copy──►  S_r  ──accumulate──►  A_r
        A_r  ──output_lambda──► out_r

    ASCII for a 3-GPU example (naive path, no P2P):

        GPU0:  in0  →  A0 += in0
               in1  →  tmp0 → A0 += tmp0
               in2  →  tmp0 → A0 += tmp0
               A0   →  out0 (via output_lambda)

        GPU1:  in0  →  tmp1 → A1 += tmp1
               in1  →  A1 += in1
               in2  →  tmp1 → A1 += tmp1
               A1   →  out1 (via output_lambda)

        GPU2:  in0  →  tmp2 → A2 += tmp2
               in1  →  tmp2 → A2 += tmp2
               in2  →  A2 += in2
               A2   →  out2 (via output_lambda)

    Requirements
    - Inputs across GPUs must be identical shape and dtype.
    - Each op instance only writes to its own temporary buffer and its own
      output buffer (`out_r`).
    """
    comptime BLOCK_SIZE = 256
    var num_elements = list_of_in_tensors[0].num_elements()

    # Wrap ALL input buffers as DeviceBuffer with their respective device contexts.
    # rebind to MutAnyOrigin is safe: DeviceBuffer only reads via DMA copy.
    var dev_inputs = List[DeviceBuffer[dtype]](capacity=ngpus)
    for i in range(ngpus):
        var rctx = DeviceContext(device_id=i)
        dev_inputs.append(
            DeviceBuffer[dtype](
                rctx,
                rebind[MutPointer[Scalar[dtype], MutAnyOrigin]](
                    list_of_in_tensors[i]._storage
                ),
                num_elements,
                owning=False,
            )
        )

    # Accumulation buffer on this device.
    var accum = ctx.enqueue_create_buffer[dtype](num_elements)
    ctx.enqueue_memset(accum, 0)

    # Resolve this device's rank and allocate a temp staging buffer.
    var my_rank: Int = Int(ctx.device().id)
    var scratch = ctx.enqueue_create_buffer[dtype](num_elements)

    # Grid configuration for naive kernels.
    var grid_size = clamp(ceildiv(num_elements, BLOCK_SIZE), 1, max_num_blocks)
    comptime simd_width_epi = simd_width_of[dtype, target=ctx.target]()
    var num_simd_vecs_epi = num_elements // simd_width_epi
    var tail_elems_epi = num_elements - num_simd_vecs_epi * simd_width_epi
    var grid_simd_epi = ceildiv(num_simd_vecs_epi, BLOCK_SIZE)
    var grid_tail_epi = ceildiv(tail_elems_epi, BLOCK_SIZE)
    var grid_epilogue = clamp(
        max(grid_simd_epi, grid_tail_epi), 1, max_num_blocks
    )

    # Accumulate in global rank order, 0 .. ngpus - 1, on every device so
    # every rank rounds the sum identically. Peers are staged through scratch.
    for i in range(ngpus):
        if i == my_rank:
            ctx.enqueue_function[_naive_reduce_kernel[dtype]](
                accum,
                dev_inputs[my_rank],
                Int32(num_elements),
                execution_config=GridBlockLaunchConfig(
                    grid_dim=grid_size,
                    block_dim=BLOCK_SIZE,
                ),
            )
        else:
            ctx.enqueue_copy(scratch, dev_inputs[i])
            ctx.enqueue_function[_naive_reduce_kernel[dtype]](
                accum,
                scratch,
                Int32(num_elements),
                execution_config=GridBlockLaunchConfig(
                    grid_dim=grid_size,
                    block_dim=BLOCK_SIZE,
                ),
            )

    # Apply elementwise epilogue to write into the output buffer.
    comptime naive_reduce_with_lambda_kernel = _naive_reduce_kernel_with_lambda[
        dtype,
        out_layout,
        OutputLambdaType=OutputLambdaType,
    ]
    ctx.enqueue_function[naive_reduce_with_lambda_kernel](
        output_layout,
        accum,
        Int32(num_elements),
        execution_config=GridBlockLaunchConfig(
            grid_dim=grid_epilogue,
            block_dim=BLOCK_SIZE,
        ),
        host_args=(output_lambda,),
    )


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(BLOCK_SIZE))
)
@__name(t"allreduce_2stage_{dtype}_{use_multimem}")
@__allow_legacy_any_origin_fields
def _allreduce_2stage_kernel[
    dtype: DType,
    ngpus: Int,
    in_layout: TensorLayout,
    in_engine: TensorEngine,
    out_layout: TensorLayout,
    *,
    BLOCK_SIZE: Int,
    OutputLambdaType: CollectiveEpilogueFn,
    use_multimem: Bool = False,
    domain_id: Int = 0,
](
    output_layout: out_layout,
    src_tensors: Array[
        TileTensor[dtype, in_layout, ImmAnyOrigin, Engine=in_engine],
        1 if use_multimem else ngpus,
    ],
    rank_sigs: Array[MutPointer[Signal, MutAnyOrigin], ngpus],
    num_elements: Int32,
    my_rank: Int32,
    output_lambda: OutputLambdaType,
):
    """2-stage allreduce algorithm for bandwidth-bound transfers.

    This kernel implements a reduce-scatter + all-gather algorithm that is
    bandwidth optimal.

    Parameters:
        dtype: Data dtype of tensor elements.
        ngpus: Number of GPUs participating.
        in_layout: Layout of the input TileTensors.
        in_engine: Storage engine of the input TileTensors.
        out_layout: Layout of the output TileTensor.
        BLOCK_SIZE: Maximum number of threads per block.
        OutputLambdaType: The type of `output_lambda`.
        use_multimem: If True, use multi-memory space buffers for input.
        domain_id: Barrier counter bank to use (0 for full-world; a distinct
            nonzero value for grouped collectives). See `_multi_gpu_barrier`.

    Args:
        output_layout: Layout of the output, which `output_lambda` writes.
        src_tensors: Input buffers from all GPUs.
        rank_sigs: Signal pointers for synchronization.
            IMPORTANT: the Signal pointers have trailing buffers for
            communication, which must be at least `ngpus * size_of(payload)`.
            | -- size_of(Signal) -- | ------ a few MB ----- |
        num_elements: Number of elements to reduce.
        my_rank: Current GPU rank.
        output_lambda: Elementwise output epilogue, passed by host layout.
    """
    var _my_rank = Int(my_rank)
    var _num_elements = Int(num_elements)
    var my_sig = rank_sigs[_my_rank]

    # --- Thread Indexing ---
    var global_tid = global_idx.x
    # Stride equals total threads in grid dimension for grid-strided loops.
    # The dispatch may launch fewer than `BLOCK_SIZE` threads per block.
    var stride = grid_dim.x * block_dim.x

    var rs_config = ReduceScatterConfig[dtype, ngpus](_num_elements, stride)

    comptime num_tensors = 1 if use_multimem else ngpus

    # Safety invariant: this wait is all that orders the device read below it
    # behind the peer's store, so nothing may be hoisted above it whenever the
    # launch grants `PDLLevel.ON`, which the graph op leaves to `allreduce`'s
    # own default: on at up to two GPUs, off wider.
    with PDL():
        # --- Define tmp buffers by offsetting for Signal struct ---
        # Round-robin access pattern to balance NVLink traffic across GPUs.
        # Skip Signal header.
        comptime PtrType = MutPointer[Scalar[dtype], MutAnyOrigin]
        var tmps = Array[PtrType, ngpus](
            fill_with_unrolled=lambda [i](): (
                rank_sigs[circular_add[ngpus](_my_rank, i)].unsafe_offset(1)
            ).unsafe_bitcast[Scalar[dtype]]()
        )

        # Current rank's output buffer.
        var tmp_out = tmps[0]

        # --- Stage 1: Reduce-Scatter Phase ---
        # Uses two-phase synchronization protocol with release-acquire semantics:
        # 1. Initial barrier establishes happens-before relationship.
        # 2. Memory fence ensures visibility of partial reductions.
        _multi_gpu_barrier[ngpus, is_start=True, domain_id=domain_id](
            rank_sigs, my_sig, _my_rank
        )

        # TODO(KERN-2273): Remove this once temporary buffers removed
        # Output lambda for reduce-scatter: write to scratch buffer
        var tmp_buff = TileTensor[mut=True, dtype](
            tmp_out, row_major(rs_config.rank_part(_my_rank))
        )

        @inline(.always)
        def rs_output_lambda[
            _dtype: DType,
            _width: SIMDLength,
            *,
            alignment: Int,
        ](coords: Coord, val: SIMD[_dtype, _width]) {var tmp_buff} -> None:
            tmp_buff.address_space_cast[_target_address_space]().store[
                alignment=alignment
            ](coords, val.cast[dtype]())

        # Slice input tiles to this rank's partition for reduce-scatter. The
        # slice goes through the engine, so a slot-backed input keeps
        # resolving through its slot.
        var elem_start = rs_config.rank_start(_my_rank)
        var n_elements = rs_config.rank_num_elements(_my_rank)
        comptime SlicedTile = type_of(
            src_tensors[0][elem_start : (elem_start + n_elements)]
        )
        # Round-robin access pattern to balance NVLink traffic across GPUs.
        var sliced_tiles = Array[SlicedTile, num_tensors](
            fill_with_unrolled=lambda [i](): src_tensors[
                0 if num_tensors
                == 1 else circular_add[num_tensors](_my_rank, i)
            ][elem_start : (elem_start + n_elements)]
        )

        _reduce_scatter_impl[ngpus, use_multimem=use_multimem](
            sliced_tiles,
            tmp_buff.layout,
            rs_output_lambda,
            n_elements,
            rs_config.stride,
        )

        # Second barrier with memory ordering guarantees.
        _multi_gpu_barrier[
            ngpus, is_start=False, need_fence=True, domain_id=domain_id
        ](rank_sigs, my_sig, _my_rank)

        # --- Stage 2: All-Gather Phase ---
        # Maintains thread index consistency to satisfy memory model:
        # The same tid guarantees visibility of prior writes.
        # So if thread `idx` computes the sum of `start + idx` in the first stage,
        # then thread `idx` also gathers `start + idx` from all ranks.
        comptime simd_width = rs_config.simd_width
        comptime alignment = rs_config.alignment

        # Ragged handling:
        # GPU-0 is guaranteed to have largest partition
        # GPU-ngpus-1 has smallest partition (only 1 simd vector smaller)

        # Main loop - only process unragged elements (no bounds check)
        for idx in range(
            rs_config.thr_local_start(global_tid),
            rs_config.rank_part(ngpus - 1),
            rs_config.stride,
        ):
            # Issue every peer load before the first store: the output may
            # alias the peers' buffers as far as the compiler knows, so an
            # interleaved store would wait out each remote load in turn.
            var vals = Array[SIMD[dtype, simd_width], ngpus](uninitialized=True)
            comptime for gpu_idx in range(ngpus):
                vals[gpu_idx] = (
                    tmps[gpu_idx]
                    .unsafe_address_space_cast[_target_address_space]()
                    .unsafe_load[width=simd_width, alignment=alignment](idx)
                )
            comptime for gpu_idx in range(ngpus):
                var peer_rank = circular_add[ngpus](_my_rank, gpu_idx)
                var dst_idx = rs_config.rank_start(peer_rank) + idx
                output_lambda[width=simd_width, alignment=alignment](
                    output_layout.idx2crd(dst_idx), vals[gpu_idx]
                )

        # Ragged tail - max 1 simd vector per gpu, spread work between threads
        if global_tid < ngpus:
            var peer_rank = circular_add[ngpus](_my_rank, global_tid)
            if peer_rank < rs_config.axis_remainder:
                var idx = (
                    rs_config.rank_part(0) - simd_width
                )  # last ragged simd_vector
                var dst_idx = rs_config.rank_start(peer_rank) + idx
                output_lambda[width=simd_width, alignment=alignment](
                    output_layout.idx2crd(dst_idx),
                    tmps[global_tid]
                    .unsafe_address_space_cast[_target_address_space]()
                    .unsafe_load[width=simd_width, alignment=alignment](idx),
                )


@inline(.always)
def _pin_load_order():
    """Keeps AMD peer loads in source order across this point.

    The empty asm clobbers memory and emits no instruction, so neither LLVM nor
    the machine scheduler moves a non-invariant load across it. An invariant
    load can still move across it.
    """
    inlined_assembly[
        "", NoneType, constraints="~{memory}", has_side_effect=True
    ]()


@inline(.always)
def _load_peers_rotated[
    dtype: DType,
    peer_origin: ImmOrigin,
    //,
    ngpus: Int,
    start: Int,
    simd_width: Int,
    alignment: Int,
](
    peer_ptrs: Array[ImmPointer[Scalar[dtype], peer_origin], ngpus],
    offset: Int,
) -> Array[SIMD[dtype, simd_width], ngpus]:
    """Loads the vector at `offset` from every peer, starting at rank `start`.

    Each rank starting its loads at a different peer spreads the reads across
    the fabric instead of every rank reading rank 0 first, which measurably
    slows the kernels at 8 GPUs. The result is indexed by global rank, so a
    caller that sums it `0 .. ngpus - 1` rounds identically on every rank.
    LLVM otherwise moves the loads into the order that sum consumes them,
    which undoes the rotation, so their issue order is pinned: by volatile
    loads on NVIDIA, and by `_pin_load_order` on AMD.
    """
    var vals = Array[SIMD[dtype, simd_width], ngpus](uninitialized=True)
    comptime for i in range(ngpus):
        comptime g = (start + i) % ngpus
        comptime if is_amd_gpu():
            vals[g] = (
                peer_ptrs[g]
                .unsafe_address_space_cast[_target_address_space]()
                .unsafe_load[
                    width=simd_width, alignment=alignment, invariant=False
                ](offset)
            )
            # Unpinned, LLVM reorders these loads into the add order; volatile
            # loads would pin it, but AMDGPU then waits for each in turn.
            comptime if i < ngpus - 1:
                _pin_load_order()
        else:
            vals[g] = peer_ptrs[g].unsafe_load[
                width=simd_width,
                alignment=alignment,
                volatile=True,
                invariant=False,
            ](offset)
    return vals^


@inline(.always)
def _allreduce_1stage_reduce_store_one[
    in_engine: TensorEngine,
    OutputLambdaType: CollectiveEpilogueFn,
    //,
    dtype: DType,
    in_layout: TensorLayout,
    out_layout: TensorLayout,
    num_tensors: Int,
    *,
    accum_type: DType,
](
    elem_idx: Int,
    ptrs: Array[
        TileTensor[dtype, in_layout, ImmAnyOrigin, Engine=in_engine],
        num_tensors,
    ],
    output_layout: out_layout,
    output_lambda: OutputLambdaType,
) -> None:
    """Load one element from every peer, reduce in ``accum_type``, epilogue store.
    """
    comptime scalar_align = align_of[SIMD[dtype, 1]]()
    var accum = (
        ptrs[0]
        .address_space_cast[_target_address_space]()
        .load[width=1, alignment=scalar_align]((elem_idx,))
        .cast[accum_type]()
    )
    comptime for gpu_idx in range(1, num_tensors):
        accum += (
            ptrs[gpu_idx]
            .address_space_cast[_target_address_space]()
            .load[width=1, alignment=scalar_align]((elem_idx,))
            .cast[accum_type]()
        )
    var reduced = accum.cast[dtype]()
    output_lambda[width=1, alignment=scalar_align](
        output_layout.idx2crd(elem_idx),
        reduced,
    )


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(BLOCK_SIZE))
)
@__name(t"allreduce_1stage_{dtype}_{use_multimem}")
@__allow_legacy_any_origin_fields
def _allreduce_1stage_kernel[
    dtype: DType,
    ngpus: Int,
    in_layout: TensorLayout,
    in_engine: TensorEngine,
    out_layout: TensorLayout,
    *,
    BLOCK_SIZE: Int,
    OutputLambdaType: CollectiveEpilogueFn,
    use_multimem: Bool = False,
    domain_id: Int = 0,
](
    output_layout: out_layout,
    src_tensors: Array[
        TileTensor[dtype, in_layout, ImmAnyOrigin, Engine=in_engine],
        1 if use_multimem else ngpus,
    ],
    rank_sigs: Array[MutPointer[Signal, MutAnyOrigin], ngpus],
    num_elements: Int32,
    my_rank: Int32,
    output_lambda: OutputLambdaType,
):
    """
    Kernel implementing allreduce using peer-to-peer access between GPUs.

    Parameters:
        dtype: Data dtype of tensor elements.
        ngpus: Number of GPUs participating.
        in_layout: Layout of the input TileTensors.
        in_engine: Storage engine of the input TileTensors.
        out_layout: Layout of the output TileTensor.
        BLOCK_SIZE: Number of threads per block.
        OutputLambdaType: The type of `output_lambda`.
        use_multimem: If True, use multi-memory space buffers for input.
        domain_id: Barrier counter bank to use (0 for full-world; a distinct
            nonzero value for grouped collectives). See `_multi_gpu_barrier`.

    Args:
        output_layout: Layout of the output, which `output_lambda` writes.
        src_tensors: Input tensors from all GPUs
        rank_sigs: Signal pointers for synchronization
        num_elements: Number of elements to reduce
        my_rank: Current GPU rank
        output_lambda: Elementwise output epilogue, passed by host layout.

    Uses P2P access to directly read from other GPU buffers and perform reduction.
    Synchronizes using _multi_gpu_barrier before and after reduction.

    **Non-multimem path:** grid-strided loop over full SIMD vectors using
    ``_load_peers_rotated`` above two ranks on NVIDIA, which loads the peers
    round-robin before the loop sums them in global rank order, and
    ``_load_reduce`` otherwise, including on AMD. If
    ``num_elements`` is not divisible by ``simd_width``, the aligned prefix is
    still processed as SIMD vectors; the remaining ``< simd_width`` scalars use
    ``_allreduce_1stage_reduce_store_one``.

    **Multimem path:** unchanged vectorized SIMD loads over full
    ``simd_width`` vectors (input size must remain SIMD-aligned).
    """
    comptime accum_type = get_accum_type[dtype]()
    comptime simd_width = simd_width_of[dtype, target=default_accelerator()]()
    comptime alignment = align_of[SIMD[dtype, simd_width]]()

    var global_tid = global_idx.x
    var total_threads = grid_dim.x * BLOCK_SIZE
    var _my_rank = Int(my_rank)
    var _num_elements = Int(num_elements)
    var my_sig = rank_sigs[_my_rank]

    comptime TileType = TileTensor[
        dtype, in_layout, ImmAnyOrigin, Engine=in_engine
    ]
    # Input pointers in GLOBAL rank order (0, 1, ..., ngpus - 1) on every
    # rank, so every rank rounds the float sum identically and replicas agree
    # bit for bit. The local copy keeps the pointer loads out of the reduce
    # loop.
    var ptrs = src_tensors.copy()
    comptime if ngpus == 2 and not use_multimem:
        # Two terms sum to the same bits in either order, so keep the
        # round-robin order, which also balances the reads.
        ptrs = rebind[type_of(ptrs)](
            Array[TileType, ngpus](
                fill_with_unrolled=lambda [i](): src_tensors[
                    circular_add[ngpus](_my_rank, i)
                ]
            )
        ).copy()

    # Safety invariant: this wait is all that orders the device read below it
    # behind the peer's store, so nothing may be hoisted above it whenever the
    # launch grants `PDLLevel.ON`, which the graph op leaves to `allreduce`'s
    # own default: on at up to two GPUs, off wider.
    with PDL():
        _multi_gpu_barrier[ngpus, is_start=True, domain_id=domain_id](
            rank_sigs, my_sig, _my_rank
        )

        comptime if use_multimem:
            var num_simd_chunks = _num_elements // simd_width
            for idx in range(global_tid, num_simd_chunks, total_threads):
                var elem_idx = idx * simd_width
                var reduced_result = _load_reduce[
                    ngpus,
                    simd_width=simd_width,
                    alignment=alignment,
                    accum_type=accum_type,
                    use_multimem=use_multimem,
                ](elem_idx, ptrs)
                output_lambda[width=simd_width, alignment=alignment](
                    output_layout.idx2crd(elem_idx), reduced_result
                )
        else:
            var ptrs_ngpus = rebind[Array[TileType, ngpus]](ptrs).copy()
            var num_simd_vectors = _num_elements // simd_width
            var simd_prefix_elems = num_simd_vectors * simd_width
            if num_simd_vectors > 0:
                # AMD stays on `_load_reduce`: no benchmark yet shows whether
                # the rotation helps its 1-stage kernel.
                comptime if is_nvidia_gpu() and ngpus > 2:
                    # Slots can't change within a launch, so a stable-address
                    # input's slot is read here once, not between the pinned
                    # loads of every iteration.
                    comptime PeerPtr = type_of(ptrs_ngpus[0].unsafe_ptr())
                    var peer_ptrs = Array[PeerPtr, ngpus](
                        fill_with_unrolled=lambda [i](): (
                            ptrs_ngpus[i].unsafe_ptr()
                        )
                    )
                    # Branch once on the rank so each copy of the loop knows its
                    # rotation at compile time; see `_load_peers_rotated`.
                    comptime for r in range(ngpus):
                        if _my_rank == r:
                            for idx in range(
                                global_tid, num_simd_vectors, total_threads
                            ):
                                var elem_idx = idx * simd_width
                                var vals = _load_peers_rotated[
                                    ngpus,
                                    r,
                                    simd_width=simd_width,
                                    alignment=alignment,
                                ](
                                    peer_ptrs,
                                    Int(ptrs_ngpus[0].layout(Coord(elem_idx))),
                                )
                                var accum = vals[0].cast[accum_type]()
                                comptime for g in range(1, ngpus):
                                    accum += vals[g].cast[accum_type]()
                                var reduced_result = accum.cast[dtype]()
                                output_lambda[
                                    width=simd_width, alignment=alignment
                                ](
                                    output_layout.idx2crd(elem_idx),
                                    reduced_result,
                                )
                else:
                    for idx in range(
                        global_tid, num_simd_vectors, total_threads
                    ):
                        var elem_idx = idx * simd_width
                        var reduced_result = _load_reduce[
                            ngpus,
                            simd_width=simd_width,
                            alignment=alignment,
                            accum_type=accum_type,
                            use_multimem=False,
                        ](elem_idx, ptrs_ngpus)
                        output_lambda[width=simd_width, alignment=alignment](
                            output_layout.idx2crd(elem_idx), reduced_result
                        )
            if simd_prefix_elems < _num_elements:
                for elem_idx in range(
                    simd_prefix_elems + global_tid,
                    _num_elements,
                    total_threads,
                ):
                    _allreduce_1stage_reduce_store_one[
                        dtype,
                        in_layout,
                        out_layout,
                        ngpus,
                        accum_type=accum_type,
                    ](elem_idx, ptrs_ngpus, output_layout, output_lambda)

        _multi_gpu_barrier[
            ngpus,
            is_start=False,
            sync_after_wait=True,
            domain_id=domain_id,
        ](rank_sigs, my_sig, _my_rank)


@inline(.always)
def _lamport_supported() -> Bool:
    """Whether the current GPU target is cleared for the Lamport protocol.

    The barrier-free Lamport allreduce relies on a naturally-aligned 128-bit
    volatile load/store being a single, peer-visible transaction.
    """
    return is_nvidia_gpu() or is_amd_gpu()


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(BLOCK_SIZE))
)
@__name(t"allreduce_lamport_{dtype}_{use_fence}")
@__allow_legacy_any_origin_fields
def _allreduce_lamport_kernel[
    dtype: DType,
    ngpus: Int,
    in_layout: TensorLayout,
    in_engine: TensorEngine,
    out_layout: TensorLayout,
    *,
    BLOCK_SIZE: Int,
    OutputLambdaType: CollectiveEpilogueFn,
    use_fence: Bool = False,
](
    output_layout: out_layout,
    src_tensors: Array[
        TileTensor[dtype, in_layout, ImmAnyOrigin, Engine=in_engine], ngpus
    ],
    rank_sigs: Array[MutPointer[Signal, MutAnyOrigin], ngpus],
    num_elements: Int32,
    my_rank: Int32,
    output_lambda: OutputLambdaType,
):
    """Barrier-free one-shot Lamport allreduce for small, latency-bound transfers.

    Replaces the two cross-GPU counter barriers of `_allreduce_1stage_kernel`
    with a push-then-poll protocol keyed on the negative-zero sentinel.

    Per thread, over a grid-strided range of 128-bit packs:

    1. load this rank's local input pack and `remove_neg_zero` (producer
       sanitize -- the correctness linchpin); the local term is kept in-register,
       so this rank only touches the `ngpus - 1` REMOTE slots;
    2. push the sanitized pack into each peer's generation buffer at this rank's
       slot (skipping self), round-robin over peers (`circular_add`) for balance;
    3. `comptime if use_fence`: emit a system-scope release `atomic.fence` after
       the push (default off; slice 2 proved fenceless is correct on both
       targets for the single-location sentinel scheme);
    4. poll all `ngpus - 1` remote slots in this rank's own buffer, re-reading
       until none still hold the sentinel (observes parallel arrival rather than
       spinning on one peer at a time);
    5. reduce the local term and the arrived peers in global rank order
       `0 .. ngpus - 1` in `get_accum_type[dtype]`, so every rank rounds the sum
       identically, apply `output_lambda`, and write the result;
    6. fused into the same loop, clear this pack's remote slots in the generation
       reused two calls from now (`(flag+2)%3`) over the extent the previous
       writer wrote (`prev_num_packs`, 16-byte packs), priming it for reuse (a
       short tail loop covers any leftover when the previous call was larger);
    7. advance this rank's generation counter exactly once (grid-barrier
       epilogue, counted by `lamport_arrive`), recording this call's pack count
       for the next call's clear.

    The 4-GPU Moka component of this kernel is
    `Kernels/moka/test/allreduce/lamport_allreduce_plan.mojo`.

    The generation counter (`flag`) and clear extent (`prev_num_packs`) are
    read from and advanced in this rank's device-resident `Signal.lamport_state`

    Parameters:
        dtype: Data dtype of tensor elements (bf16/fp16/fp32 transport).
        ngpus: Number of GPUs participating.
        in_layout: Layout of the input TileTensors.
        in_engine: Storage engine of the input TileTensors.
        out_layout: Layout of the output TileTensor.
        BLOCK_SIZE: Number of threads per block.
        OutputLambdaType: The type of `output_lambda`.
        use_fence: If True, emit a system-scope release fence after each push and
            an acquire fence after each peer read. Default False (fenceless).

    Args:
        output_layout: Layout of the output, which `output_lambda` writes.
        src_tensors: Input buffers from all GPUs.
        rank_sigs: Signal pointers; the Lamport comm region and `lamport_state`
            follow the header.
        num_elements: Number of elements to reduce. Must be a multiple of the
            128-bit pack width (the dispatch falls back to the 1-stage kernel
            otherwise).
        my_rank: Current GPU rank.
        output_lambda: Elementwise output epilogue, passed by host layout.
    """
    comptime assert (
        _lamport_supported()
    ), "Lamport allreduce support not established on this hardware."
    comptime accum_type = get_accum_type[dtype]()
    # Pin the pack to the 128-bit single-copy-atomic transaction width the
    # sentinel protocol depends on, NOT the dtype's natural SIMD width (4xfp32 /
    # 8xbf16). The atomicity guarantee that couples "data present" with
    # "sentinel gone" holds only at exactly 16 bytes.
    comptime atomic_width = Lamport.ATOMIC_BYTES // size_of[dtype]()
    comptime assert (
        atomic_width * size_of[dtype]() == 16
    ), "Lamport pack must be exactly 16 bytes (the 128-bit atomic width)."
    comptime alignment = align_of[SIMD[dtype, atomic_width]]()

    var global_tid = global_idx.x
    var total_threads = grid_dim.x * BLOCK_SIZE
    var _my_rank = Int(my_rank)
    var _num_elements = Int(num_elements)

    # Whole 128-bit packs only; a scalar tail cannot carry the sentinel, so the
    # dispatch routes non-pack-aligned sizes to the 1-stage path.
    var num_packs = _num_elements // atomic_width

    # This rank's own comm region (where it polls for peer data).
    var my_region = rank_sigs[_my_rank][].lamport_region_ptr[dtype]()

    # Peer comm-region bases in round-robin order (balances NVLink/XGMI traffic
    # the same way the existing kernels do).
    comptime PtrType = MutPointer[Scalar[dtype], MutAnyOrigin]
    var peer_regions = Array[PtrType, ngpus](
        fill_with_unrolled=lambda [i](): rank_sigs[
            circular_add[ngpus](_my_rank, i)
        ][].lamport_region_ptr[dtype]()
    )

    var sentinel = set_neg_zero[dtype, atomic_width]()

    # Safety invariant: this wait is all that orders the device read below it
    # behind the peer's store, so nothing may be hoisted above it whenever the
    # launch grants `PDLLevel.ON`, which the graph op leaves to `allreduce`'s
    # own default: on at up to two GPUs, off wider.
    with PDL():
        var state = rank_sigs[_my_rank][].lamport_state_ptr()
        var flag = Int(
            state.unsafe_load[width=1, volatile=True](Lamport.STATE_FLAG)
        )
        # Packs to reset in the generation cleared this call: the previous
        # call's written extent in 16-byte packs, independent of either call's
        # dtype.
        var clear_packs = Int(
            state.unsafe_load[width=1, volatile=True](Lamport.STATE_PREV_PACKS)
        )

        # Generation geometry. The per-generation stride is FIXED at the reserved
        # capacity (`Lamport.MAX_PACKS` packs per rank slot), NOT this call's
        # `num_packs`, so generation `g` always occupies the same buffer region
        # regardless of message size and calls of different sizes never alias. Slot
        # s of generation g starts at pack index
        # `g * (ngpus * Lamport.MAX_PACKS) + s * Lamport.MAX_PACKS`.
        comptime gen_stride_packs = ngpus * Lamport.MAX_PACKS
        var data_gen = LamportGeneration.data_index(flag)
        var clear_gen = LamportGeneration.clear_index(flag)
        var data_gen_off = data_gen * gen_stride_packs
        var clear_gen_off = clear_gen * gen_stride_packs

        for pack in range(global_tid, num_packs, total_threads):
            var elem_idx = pack * atomic_width

            # (a) Load this rank's local input pack and producer-sanitize. The
            # local contribution stays in-register; it is never staged through
            # the comm region, so this rank only pushes, polls, and clears the
            # `ngpus - 1` REMOTE slots.
            var local = remove_neg_zero[dtype, atomic_width](
                src_tensors[_my_rank]
                .address_space_cast[_target_address_space]()
                .load[width=atomic_width, alignment=alignment]((elem_idx,))
            )

            # (b) Push into each PEER's generation buffer at this rank's slot
            # (skip self -- i in 1..ngpus-1; peer_regions is round-robin order so
            # iterating i balances fabric traffic).
            var push_off = data_gen_off + _my_rank * Lamport.MAX_PACKS + pack
            comptime for i in range(1, ngpus):
                peer_regions[i].unsafe_store[
                    width=atomic_width, alignment=alignment, volatile=True
                ](push_off * atomic_width, local)

            # (c) Optional release fence (default off; see slice-2 result).
            comptime if use_fence:
                fence[ordering=.release, scope=StaticString("")]()

            # (d) Poll the `ngpus - 1` remote slots in this rank's own buffer,
            # re-reading every slot until none still hold the sentinel. This
            # observes parallel arrival, unlike spinning on one peer at a time
            # (which serializes the wait behind the slowest-ordered peer).
            # (e) Then reduce in global rank order, 0 .. ngpus - 1: a per-rank
            # order rounds the float sum differently on each rank. Branching
            # once on the rank makes every slot index a compile-time constant,
            # so the polls keep the round-robin order and `packs` stays in
            # registers.
            var packs = Array[SIMD[dtype, atomic_width], ngpus](
                uninitialized=True
            )
            var accum = SIMD[accum_type, atomic_width](0)
            comptime if ngpus == 2:
                # Two terms sum to the same bits in either order, so the
                # local-first sum is already rank-consistent.
                var done = False
                while not done:
                    var slot_off = (
                        data_gen_off + (1 - _my_rank) * Lamport.MAX_PACKS + pack
                    )
                    packs[1] = my_region.unsafe_load[
                        width=atomic_width, alignment=alignment, volatile=True
                    ](slot_off * atomic_width)
                    done = not has_neg_zero[dtype, atomic_width](packs[1])
                comptime if use_fence:
                    fence[ordering=.acquire, scope=StaticString("")]()
                accum = local.cast[accum_type]() + packs[1].cast[accum_type]()
            else:
                comptime for r in range(ngpus):
                    if _my_rank == r:
                        packs[r] = local
                        var done = False
                        while not done:
                            done = True
                            comptime for i in range(1, ngpus):
                                comptime g = (r + i) % ngpus
                                var slot_off = (
                                    data_gen_off + g * Lamport.MAX_PACKS + pack
                                )
                                packs[g] = my_region.unsafe_load[
                                    width=atomic_width,
                                    alignment=alignment,
                                    volatile=True,
                                ](slot_off * atomic_width)
                                if has_neg_zero[dtype, atomic_width](packs[g]):
                                    done = False
                        comptime if use_fence:
                            fence[
                                ordering=.acquire,
                                scope=StaticString(""),
                            ]()
                        accum = packs[0].cast[accum_type]()
                        comptime for g in range(1, ngpus):
                            accum += packs[g].cast[accum_type]()
            output_lambda[width=atomic_width, alignment=alignment](
                output_layout.idx2crd(elem_idx), accum.cast[dtype]()
            )

            # (f) Fused clear: reset this pack's slots in the generation reused
            # two calls from now (the `ngpus - 1` remote slots we poll) back to
            # the sentinel, while still within the previous writer's extent.
            # Fusing into the main loop avoids a separate full pass over the
            # region (the dominant per-call overhead vs the 1-stage path).
            if pack < clear_packs:
                comptime for i in range(1, ngpus):
                    var peer = circular_add[ngpus](_my_rank, i)
                    var clr_off = (
                        clear_gen_off + peer * Lamport.MAX_PACKS + pack
                    )
                    my_region.unsafe_store[
                        width=atomic_width, alignment=alignment, volatile=True
                    ](clr_off * atomic_width, sentinel)

        # (f-tail) If the previous call was LARGER than this one, the fused clear
        # only covered packs [0, num_packs); clear the leftover
        # [num_packs, clear_packs) of the reused generation here. Empty (no
        # second pass) in the common same-size case where clear_packs ==
        # num_packs.
        for cp in range(num_packs + global_tid, clear_packs, total_threads):
            comptime for i in range(1, ngpus):
                var peer = circular_add[ngpus](_my_rank, i)
                var clr_off = clear_gen_off + peer * Lamport.MAX_PACKS + cp
                my_region.unsafe_store[
                    width=atomic_width, alignment=alignment, volatile=True
                ](clr_off * atomic_width, sentinel)

        # (g) Advance this rank's generation flag exactly once per call via an
        # intra-GPU block-arrival counter.
        barrier()
        if thread_idx.x == 0:
            var arrived = lamport_arrive[ngpus](
                state.unsafe_offset(Lamport.STATE_ARRIVAL)
            )
            if Int(arrived) == grid_dim.x - 1:
                state.unsafe_store[volatile=True](
                    Lamport.STATE_FLAG,
                    UInt32(LamportGeneration.advance(flag)),
                )
                state.unsafe_store[volatile=True](
                    Lamport.STATE_PREV_PACKS, UInt32(num_packs)
                )
                state.unsafe_store[volatile=True](
                    Lamport.STATE_ARRIVAL, UInt32(0)
                )


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(BLOCK_SIZE))
)
@__name(t"allreduce_lamport_2shot_{dtype}")
@__allow_legacy_any_origin_fields
def _allreduce_lamport_2shot_kernel[
    dtype: DType,
    ngpus: Int,
    in_layout: TensorLayout,
    in_engine: TensorEngine,
    out_layout: TensorLayout,
    *,
    BLOCK_SIZE: Int,
    OutputLambdaType: CollectiveEpilogueFn,
](
    output_layout: out_layout,
    src_tensors: Array[
        TileTensor[dtype, in_layout, ImmAnyOrigin, Engine=in_engine], ngpus
    ],
    rank_sigs: Array[MutPointer[Signal, MutAnyOrigin], ngpus],
    num_elements: Int32,
    my_rank: Int32,
    output_lambda: OutputLambdaType,
):
    """Two-shot Lamport allreduce: a reduce-scatter, then an all-gather, each a
    push-then-poll exchange on the negative-zero sentinel.

    Rank `r` owns the `part_packs = ceil(num_packs / ngpus)` packs from
    `r * part_packs`. In phase 1 each thread pushes pack `i` of every peer's
    partition to that peer, polls the peers' pushes of pack `i` of its own
    partition, and sums them with its own in global rank order. In phase 2 it
    writes that sum, pushes it to every peer, then polls and writes the peers'
    sums. A rank pushes `(ngpus - 1) * part_packs` packs a phase, which at four
    ranks is half of what the one-shot kernel pushes, for one more
    push-then-poll round trip.

    It shares the one-shot kernel's region, generations and clear protocol:
    slot `s` of a generation holds rank `s`'s phase-1 packs at
    `[0, part_packs)` and its phase-2 packs at `[part_packs, 2 * part_packs)`,
    so the call records `2 * part_packs` as its written extent, and the next
    call of either kernel clears that much of every peer slot.

    A sum that rounds to `-0.0` is pushed as `+0.0`, so every rank writes
    `+0.0` for it, where the other kernels may write `-0.0`.

    Parameters:
        dtype: Data dtype of tensor elements (bf16/fp16/fp32 transport).
        ngpus: Number of GPUs participating.
        in_layout: Layout of the input TileTensors.
        in_engine: Storage engine of the input TileTensors.
        out_layout: Layout of the output TileTensor.
        BLOCK_SIZE: Number of threads per block.
        OutputLambdaType: The type of `output_lambda`.

    Args:
        output_layout: Layout of the output, which `output_lambda` writes.
        src_tensors: Input buffers from all GPUs.
        rank_sigs: Signal pointers; the Lamport comm region and
            `lamport_state` follow the header.
        num_elements: Number of elements to reduce, a whole number of 128-bit
            packs.
        my_rank: Current GPU rank.
        output_lambda: Elementwise output epilogue, passed by host layout.
    """
    comptime assert (
        _lamport_supported()
    ), "Lamport allreduce support not established on this hardware."
    comptime accum_type = get_accum_type[dtype]()
    comptime atomic_width = Lamport.ATOMIC_BYTES // size_of[dtype]()
    comptime assert (
        atomic_width * size_of[dtype]() == 16
    ), "Lamport pack must be exactly 16 bytes (the 128-bit atomic width)."
    comptime alignment = align_of[SIMD[dtype, atomic_width]]()
    comptime slot_packs = Lamport.MAX_PACKS
    comptime gen_stride_packs = ngpus * slot_packs

    # The setup sits inside the PDL scope: values live across its wait call
    # are spilled around it.
    with PDL():
        var global_tid = global_idx.x
        var total_threads = grid_dim.x * BLOCK_SIZE
        var _my_rank = Int(my_rank)
        var num_packs = Int(num_elements) // atomic_width
        var part_packs = ceildiv(num_packs, ngpus)

        var my_region = rank_sigs[_my_rank][].lamport_region_ptr[dtype]()
        comptime PtrType = MutPointer[Scalar[dtype], MutAnyOrigin]
        var peer_regions = Array[PtrType, ngpus](
            fill_with_unrolled=lambda [i](): rank_sigs[
                circular_add[ngpus](_my_rank, i)
            ][].lamport_region_ptr[dtype]()
        )
        var sentinel = set_neg_zero[dtype, atomic_width]()
        var src = src_tensors[_my_rank].address_space_cast[
            _target_address_space
        ]()

        var state = rank_sigs[_my_rank][].lamport_state_ptr()
        var flag = Int(
            state.unsafe_load[width=1, volatile=True](Lamport.STATE_FLAG)
        )
        var clear_packs = Int(
            state.unsafe_load[width=1, volatile=True](Lamport.STATE_PREV_PACKS)
        )
        var data_gen_off = LamportGeneration.data_index(flag) * gen_stride_packs
        var clear_gen_off = (
            LamportGeneration.clear_index(flag) * gen_stride_packs
        )
        var push_off = data_gen_off + _my_rank * slot_packs

        for i in range(global_tid, part_packs, total_threads):
            # Phase 1: send pack `i` of each peer's partition to that peer.
            comptime for k in range(1, ngpus):
                var pack = circular_add[ngpus](_my_rank, k) * part_packs + i
                if pack < num_packs:
                    var v = remove_neg_zero[dtype, atomic_width](
                        src.load[width=atomic_width, alignment=alignment](
                            (pack * atomic_width,)
                        )
                    )
                    peer_regions[k].unsafe_store[
                        width=atomic_width, alignment=alignment, volatile=True
                    ]((push_off + i) * atomic_width, v)

            var own = _my_rank * part_packs + i
            if own < num_packs:
                var packs = Array[SIMD[dtype, atomic_width], ngpus](
                    uninitialized=True
                )
                var accum = SIMD[accum_type, atomic_width](0)
                comptime for r in range(ngpus):
                    if _my_rank == r:
                        packs[r] = remove_neg_zero[dtype, atomic_width](
                            src.load[width=atomic_width, alignment=alignment](
                                (own * atomic_width,)
                            )
                        )
                        var done = False
                        while not done:
                            done = True
                            comptime for k in range(1, ngpus):
                                comptime g = (r + k) % ngpus
                                packs[g] = my_region.unsafe_load[
                                    width=atomic_width,
                                    alignment=alignment,
                                    volatile=True,
                                ](
                                    (data_gen_off + g * slot_packs + i)
                                    * atomic_width
                                )
                                if has_neg_zero[dtype, atomic_width](packs[g]):
                                    done = False
                        accum = packs[0].cast[accum_type]()
                        comptime for g in range(1, ngpus):
                            accum += packs[g].cast[accum_type]()
                var reduced = remove_neg_zero[dtype, atomic_width](
                    accum.cast[dtype]()
                )

                # Phase 2: write the sum and send it to every peer.
                output_lambda[width=atomic_width, alignment=alignment](
                    output_layout.idx2crd(own * atomic_width), reduced
                )
                comptime for k in range(1, ngpus):
                    peer_regions[k].unsafe_store[
                        width=atomic_width, alignment=alignment, volatile=True
                    ]((push_off + part_packs + i) * atomic_width, reduced)

            # Phase 2: poll and write the peers' sums of their pack `i`.
            comptime for k in range(1, ngpus):
                var g = circular_add[ngpus](_my_rank, k)
                var pack = g * part_packs + i
                if pack < num_packs:
                    var slot_off = (
                        data_gen_off + g * slot_packs + part_packs + i
                    ) * atomic_width
                    var v = my_region.unsafe_load[
                        width=atomic_width, alignment=alignment, volatile=True
                    ](slot_off)
                    while has_neg_zero[dtype, atomic_width](v):
                        v = my_region.unsafe_load[
                            width=atomic_width,
                            alignment=alignment,
                            volatile=True,
                        ](slot_off)
                    output_lambda[width=atomic_width, alignment=alignment](
                        output_layout.idx2crd(pack * atomic_width), v
                    )

            # Clear this thread's two indices of every peer slot in the
            # generation reused two calls from now, within the previous
            # writer's extent.
            comptime for k in range(1, ngpus):
                var peer = circular_add[ngpus](_my_rank, k)
                var base = clear_gen_off + peer * slot_packs
                if i < clear_packs:
                    my_region.unsafe_store[
                        width=atomic_width, alignment=alignment, volatile=True
                    ]((base + i) * atomic_width, sentinel)
                if part_packs + i < clear_packs:
                    my_region.unsafe_store[
                        width=atomic_width, alignment=alignment, volatile=True
                    ]((base + part_packs + i) * atomic_width, sentinel)

        # The previous call may have written past this call's `2 * part_packs`.
        for cp in range(
            2 * part_packs + global_tid, clear_packs, total_threads
        ):
            comptime for k in range(1, ngpus):
                var peer = circular_add[ngpus](_my_rank, k)
                my_region.unsafe_store[
                    width=atomic_width, alignment=alignment, volatile=True
                ](
                    (clear_gen_off + peer * slot_packs + cp) * atomic_width,
                    sentinel,
                )

        barrier()
        if thread_idx.x == 0:
            var arrived = lamport_arrive[ngpus](
                state.unsafe_offset(Lamport.STATE_ARRIVAL)
            )
            if Int(arrived) == grid_dim.x - 1:
                state.unsafe_store[volatile=True](
                    Lamport.STATE_FLAG,
                    UInt32(LamportGeneration.advance(flag)),
                )
                state.unsafe_store[volatile=True](
                    Lamport.STATE_PREV_PACKS, UInt32(2 * part_packs)
                )
                state.unsafe_store[volatile=True](
                    Lamport.STATE_ARRIVAL, UInt32(0)
                )


@inline(.always)
def _allreduce_lamport_p2p[
    in_engine: TensorEngine,
    OutputLambdaType: CollectiveEpilogueFn,
    //,
    dtype: DType,
    ngpus: Int,
    in_layout: TensorLayout,
    in_origin: Origin,
    out_layout: TensorLayout,
    pdl_level: PDLLevel,
    use_fence: Bool = False,
    shots: Int = get_defined_int["ALLREDUCE_LAMPORT_SHOTS", 0](),
](
    list_of_in_tensors: Array[
        TileTensor[dtype, in_layout, in_origin, Engine=in_engine], ngpus
    ],
    output_layout: out_layout,
    output_lambda: OutputLambdaType,
    rank_sigs: Array[MutPointer[Signal, MutAnyOrigin], ngpus],
    dispatch_config: AllReduceTuningConfig,
    ctx: DeviceContext,
    my_rank: Int,
) raises:
    """Launches the barrier-free Lamport allreduce on this GPU.

    Requires whole 128-bit packs (`num_elements % atomic_width == 0`) and a
    per-rank message no larger than `_lamport_max_bytes[ngpus]()`; callers
    that cannot meet these must route to `_allreduce_p2p` (the 1-stage fallback)
    instead. `shots` picks the kernel: 1 for the one-shot kernel, 2 for the
    two-shot kernel, and 0 for the size rule (`LAMPORT_TWO_SHOT_MIN_BYTES` at
    4 GPUs on sm_100a, the one-shot kernel elsewhere). A message too large for
    the one-shot kernel takes the two-shot kernel whatever `shots` says. The
    `ALLREDUCE_LAMPORT_SHOTS` define sets its default for benchmarking. The generation counter and clear extent are device-resident in each
    rank's `Signal.lamport_state` (advanced in-kernel); the signal buffers must
    have been sentinel-initialized once (e.g. via `Signals.buffers()` /
    `init_signal_buffer`) before the first call.
    """
    # Pin to the 128-bit atomic width the kernel uses (not the natural SIMD
    # width); see the kernel docstring.
    comptime atomic_width = Lamport.ATOMIC_BYTES // size_of[dtype]()
    var num_elements = list_of_in_tensors[0].num_elements()
    if num_elements == 0:
        return

    var num_bytes = num_elements * size_of[dtype]()
    if num_elements % atomic_width != 0:
        raise Error(
            "Lamport allreduce requires the element count to be a multiple of"
            " the 128-bit pack width (whole 128-bit packs)"
        )
    comptime max_bytes = _lamport_max_bytes[ngpus]()
    if num_bytes > max_bytes:
        raise Error(
            String(
                t"Lamport allreduce message exceeds reserved workspace ("
                t"{num_bytes} > {max_bytes} bytes); route to the 1-stage path"
            )
        )

    # Flatten through the engine so the view keeps whatever indirection the
    # input storage carries (a stable address slot, for instance).
    comptime FlatIn = type_of(
        list_of_in_tensors[0]
        .reshape(row_major(num_elements))
        .as_imm()
        .as_unsafe_any_origin()
    )
    comptime FlatLayout = FlatIn.LayoutType
    var flat_inputs = Array[FlatIn, ngpus](
        fill_with=lambda i: list_of_in_tensors[i]
        .reshape(row_major(num_elements))
        .as_imm()
        .as_unsafe_any_origin()
    )

    comptime sm_version = ctx.default_device_info.version
    # The kernel runs one 128-bit pack per thread, so the block size is the
    # only knob that sets how many CTAs the collective spreads over: the grid
    # is `ceil(num_packs / BLOCK_SIZE)`, clamped to the tuning config's
    # `num_blocks`, which is 512 on the 8x sm_100a Lamport bucket. Every
    # Lamport-eligible message is at most `Lamport.MAX_SMALL_MESSAGE_BYTES`
    # (1 MiB), i.e. 65536 packs, so no shipped geometry reaches that clamp:
    # `512 * 128` packs is exactly the ceiling. A `-D` override below 128 can
    # reach it, which only makes each thread walk more than one pack; the
    # grid-strided loop covers the same packs however the clamp lands.
    #
    # `ALLREDUCE_LAMPORT_BLOCK_SIZE` is a benchmark knob: the geometry sweep
    # drives one block size across every message size with it. It folds into
    # both band values rather than bypassing them, so a build that sets it keeps
    # the band decision -- and the two geometries it instantiates -- unchanged.
    # It is capped at 512, the largest geometry this kernel is built at
    # anywhere.
    comptime override_block_size = get_defined_int[
        "ALLREDUCE_LAMPORT_BLOCK_SIZE", 0
    ]()
    comptime assert override_block_size == 0 or (
        override_block_size >= 32
        and override_block_size <= 512
        and override_block_size % 32 == 0
    ), "Lamport block size must be a multiple of 32 in [32, 512]"

    # Bands only exist for the configuration they were measured on; every
    # other target keeps its single historical block size, so both band
    # values collapse onto the same kernel there.
    comptime banded = ngpus == 8 and sm_version == "sm_100a"
    comptime default_block_size = 512 if sm_version == "CDNA4" else 256
    comptime narrow_block_size = (
        override_block_size if override_block_size
        != 0 else LAMPORT_NARROW_BLOCK_SIZE if banded else default_block_size
    )
    comptime wide_block_size = (
        override_block_size if override_block_size
        != 0 else LAMPORT_WIDE_BLOCK_SIZE if banded else default_block_size
    )
    var in_narrow_band = (
        num_bytes > LAMPORT_NARROW_BAND_MIN_BYTES
        and num_bytes < LAMPORT_NARROW_BAND_MAX_BYTES
    )

    # The two-shot kernel pushes `(ngpus - 1) / ngpus` of the message a phase
    # where the one-shot kernel pushes `ngpus - 1` messages, for one more
    # round trip, so it takes the larger messages.
    # `ALLREDUCE_LAMPORT_TWO_SHOT_MIN_BYTES` moves the size rule for
    # benchmarking.
    comptime two_shot_min_bytes = get_defined_int[
        "ALLREDUCE_LAMPORT_TWO_SHOT_MIN_BYTES",
        LAMPORT_TWO_SHOT_MIN_BYTES if ngpus == 4
        and sm_version == "sm_100a" else Int.max,
    ]()
    var part_packs = ceildiv(num_elements // atomic_width, ngpus)
    var use_two_shot = 2 * part_packs <= Lamport.MAX_PACKS and (
        num_bytes > Lamport.MAX_SMALL_MESSAGE_BYTES
        or shots == 2
        or (shots == 0 and num_bytes > two_shot_min_bytes)
    )
    if use_two_shot:
        comptime two_shot_kernel = _allreduce_lamport_2shot_kernel[
            dtype,
            ngpus,
            FlatLayout,
            in_engine,
            out_layout,
            BLOCK_SIZE=LAMPORT_TWO_SHOT_BLOCK_SIZE,
            OutputLambdaType=OutputLambdaType,
        ]
        ctx.enqueue_function[two_shot_kernel](
            output_layout,
            flat_inputs,
            rank_sigs,
            Int32(num_elements),
            Int32(my_rank),
            host_args=(output_lambda,),
            execution_config=pdl_launch_config(
                grid_dim=clamp(
                    ceildiv(part_packs, LAMPORT_TWO_SHOT_BLOCK_SIZE),
                    1,
                    dispatch_config.num_blocks,
                ),
                block_dim=LAMPORT_TWO_SHOT_BLOCK_SIZE,
                pdl_level=pdl_level,
            ),
        )
        return

    comptime if narrow_block_size == wide_block_size:
        # One geometry covers every message size, so there is no band to pick.
        _enqueue_lamport[
            dtype,
            ngpus,
            FlatLayout,
            in_engine,
            out_layout,
            OutputLambdaType,
            use_fence=use_fence,
            pdl_level=pdl_level,
            BLOCK_SIZE=narrow_block_size,
        ](
            output_layout,
            flat_inputs,
            rank_sigs,
            num_elements,
            my_rank,
            dispatch_config.num_blocks,
            ctx,
            output_lambda,
        )
    else:
        if in_narrow_band:
            _enqueue_lamport[
                dtype,
                ngpus,
                FlatLayout,
                in_engine,
                out_layout,
                OutputLambdaType,
                use_fence=use_fence,
                pdl_level=pdl_level,
                BLOCK_SIZE=narrow_block_size,
            ](
                output_layout,
                flat_inputs,
                rank_sigs,
                num_elements,
                my_rank,
                dispatch_config.num_blocks,
                ctx,
                output_lambda,
            )
        else:
            _enqueue_lamport[
                dtype,
                ngpus,
                FlatLayout,
                in_engine,
                out_layout,
                OutputLambdaType,
                use_fence=use_fence,
                pdl_level=pdl_level,
                BLOCK_SIZE=wide_block_size,
            ](
                output_layout,
                flat_inputs,
                rank_sigs,
                num_elements,
                my_rank,
                dispatch_config.num_blocks,
                ctx,
                output_lambda,
            )


@inline(.always)
def _enqueue_lamport[
    dtype: DType,
    ngpus: Int,
    flat_layout: TensorLayout,
    in_engine: TensorEngine,
    out_layout: TensorLayout,
    OutputLambdaType: CollectiveEpilogueFn,
    *,
    use_fence: Bool,
    pdl_level: PDLLevel,
    BLOCK_SIZE: Int,
](
    output_layout: out_layout,
    flat_inputs: Array[
        TileTensor[dtype, flat_layout, ImmAnyOrigin, Engine=in_engine], ngpus
    ],
    rank_sigs: Array[MutPointer[Signal, MutAnyOrigin], ngpus],
    num_elements: Int,
    my_rank: Int,
    num_blocks: Int,
    ctx: DeviceContext,
    output_lambda: OutputLambdaType,
) raises:
    """Launches the Lamport kernel over one fixed launch geometry.

    Split out of `_allreduce_lamport_p2p` so the block size can be a comptime
    parameter chosen per message-size band without repeating the launch.

    Parameters:
        dtype: Data dtype of tensor elements.
        ngpus: Number of GPUs participating.
        flat_layout: Layout of the flattened input TileTensors.
        in_engine: Storage engine of the input TileTensors.
        out_layout: Layout of the output TileTensor.
        OutputLambdaType: The type of `output_lambda`.
        use_fence: Whether the kernel fences around each push and poll.
        pdl_level: Controls PDL behavior for this launch.
        BLOCK_SIZE: Threads per block, and so the CTA count (`ceil(packs /
            BLOCK_SIZE)`).

    Args:
        output_layout: Layout of the output.
        flat_inputs: The flattened inputs from all `ngpus` devices.
        rank_sigs: Signal pointers, indexed by global device rank.
        num_elements: Number of elements to reduce.
        my_rank: This device's global rank.
        num_blocks: Upper bound on the grid size from the tuning config.
        ctx: Device context for this device.
        output_lambda: Elementwise output epilogue.
    """
    comptime atomic_width = Lamport.ATOMIC_BYTES // size_of[dtype]()
    var num_packs = num_elements // atomic_width
    var grid_size = clamp(ceildiv(num_packs, BLOCK_SIZE), 1, num_blocks)

    comptime lamport_kernel = _allreduce_lamport_kernel[
        dtype,
        ngpus,
        flat_layout,
        in_engine,
        out_layout,
        BLOCK_SIZE=BLOCK_SIZE,
        OutputLambdaType=OutputLambdaType,
        use_fence=use_fence,
    ]
    ctx.enqueue_function[lamport_kernel](
        output_layout,
        flat_inputs,
        rank_sigs,
        Int32(num_elements),
        Int32(my_rank),
        execution_config=pdl_launch_config(
            grid_dim=grid_size,
            block_dim=BLOCK_SIZE,
            pdl_level=pdl_level,
        ),
        host_args=(output_lambda,),
    )


@inline(.always)
@__allow_legacy_any_origin_fields
def _allreduce_p2p[
    in_engine: TensorEngine,
    OutputLambdaType: CollectiveEpilogueFn,
    //,
    dtype: DType,
    ngpus: Int,
    in_layout: TensorLayout,
    in_origin: Origin,
    out_layout: TensorLayout,
    pdl_level: PDLLevel,
    use_multimem: Bool = False,
    group_size: Int = ngpus,
](
    list_of_in_tensors: Array[
        TileTensor[dtype, in_layout, in_origin, Engine=in_engine],
        1 if use_multimem else ngpus,
    ],
    output_layout: out_layout,
    output_lambda: OutputLambdaType,
    rank_sigs: Array[MutPointer[Signal, MutAnyOrigin], ngpus],
    dispatch_config: AllReduceTuningConfig,
    ctx: DeviceContext,
    my_rank: Int,
) raises:
    """
    Performs allreduce using peer-to-peer access for a single GPU.

    World view vs. group: `ngpus` is the total number of devices in the
    world; `list_of_in_tensors` and `rank_sigs` carry every device's data,
    indexed by GLOBAL device rank (unless `use_multimem`, which is
    full-world only). `group_size` (defaults to `ngpus`) is the number of
    devices that actually cooperate on this allreduce; it must evenly
    divide `ngpus`. `my_rank` is this device's GLOBAL rank in `[0, ngpus)`
    -- the group-local rank and this device's own group's slice of the
    world arrays are derived here, so the whole world stays addressable
    from this function (a future relay hop can read another group's slice
    before this point without new peer-pointer parameters).

    Parameters:
        dtype: Data dtype of tensor elements.
        ngpus: Total number of devices in the world.
        in_layout: Layout of the input TileTensors.
        in_origin: Origin of the input TileTensors.
        out_layout: Layout of the output TileTensor.
        pdl_level: Control PDL behavior for the kernel.
        use_multimem: If True, use multi-memory space buffers for input.
            Only valid for a full-world collective (`group_size == ngpus`).
        group_size: Number of devices per independent allreduce group. Must
            evenly divide `ngpus`. Defaults to `ngpus`.

    Args:
        list_of_in_tensors: Input buffers from ALL `ngpus` devices (peer
            access required), indexed by GLOBAL device rank.
        output_layout: Layout of THIS GPU's output. Every write goes through
            `output_lambda`.
        output_lambda: Elementwise output epilogue. It runs on the device,
            so it must copy what it captures.
        rank_sigs: All `ngpus` devices' Signal pointers, indexed by GLOBAL
            device rank.
        dispatch_config: Dispatch configuration defining block count, algorithm selection
        ctx: Device context for THIS GPU.
        my_rank: GLOBAL rank of THIS GPU in `[0, ngpus)`.

    Launches P2P reduction kernel on the current GPU to perform direct reduction.
    """
    comptime assert (
        ngpus % group_size == 0
    ), "group_size must evenly divide ngpus"
    comptime domain_id = 0 if group_size == ngpus else group_size
    comptime if use_multimem:
        comptime assert (
            group_size == ngpus
        ), "grouped allreduce (group_size != ngpus) does not support multimem"

    # This device's group. `group_start` is 0 for a full-world collective, so
    # every group_start-relative read below is byte-identical to the
    # pre-grouping code path in that case.
    var group_start = ualign_down(my_rank, group_size)
    var loc_rank = my_rank - group_start

    comptime simd_width = simd_width_of[dtype, target=ctx.target]()
    var num_elements = list_of_in_tensors[group_start].num_elements()

    # Do nothing if there are no elements to reduce.
    if num_elements == 0:
        return

    if use_multimem and num_elements % simd_width != 0:
        raise Error(
            "multimem allreduce requires the element count to be a multiple of"
            " SIMD width"
        )

    # Flatten this device's GROUP's inputs to 1D -- allreduce does not need
    # dimension info.
    comptime num_tensors = 1 if use_multimem else group_size
    # Flatten through the engine so the view keeps whatever indirection the
    # input storage carries (a stable address slot, for instance).
    comptime FlatIn = type_of(
        list_of_in_tensors[0]
        .reshape(row_major(num_elements))
        .as_imm()
        .as_unsafe_any_origin()
    )
    comptime FlatLayout = FlatIn.LayoutType
    var flat_inputs = Array[FlatIn, num_tensors](
        fill_with=lambda i: list_of_in_tensors[
            0 if use_multimem else group_start + i
        ]
        .reshape(row_major(num_elements))
        .as_imm()
        .as_unsafe_any_origin()
    )

    # This device's GROUP's signal pointers, re-indexed to [0, group_size).
    # Byte-identical to `rank_sigs` for a full-world collective.
    var group_sigs = Array[Pointer[Signal, MutAnyOrigin], group_size](
        fill_with_unrolled=lambda [i](): rank_sigs[group_start + i]
    )

    var max_num_blocks = dispatch_config.num_blocks

    # Benchmark knob: `ALLREDUCE_FORCE_ALGORITHM` pins one kernel at every
    # message size (1 = 1-stage, 2 = 2-stage, 3 = Lamport; 0 keeps the table)
    # so a sweep can time the kernels against each other on either side of a
    # table boundary. A size the pinned kernel cannot take still falls back as
    # the dispatch does.
    comptime force_algorithm = get_defined_int["ALLREDUCE_FORCE_ALGORITHM", 0]()
    var algorithm = dispatch_config.algorithm
    comptime if force_algorithm == 1:
        algorithm = AllReduceAlgorithm.ONE_STAGE
    elif force_algorithm == 2:
        algorithm = AllReduceAlgorithm.TWO_STAGE
    elif force_algorithm == 3:
        algorithm = AllReduceAlgorithm.LAMPORT

    # Barrier-free Lamport path. The tuning table selects Lamport by byte
    # bucket, but the kernel additionally requires whole 128-bit packs and a
    # per-rank message within the reserved small-message workspace, and it is
    # incompatible with multimem. Grouped collectives (nonzero domain) are
    # excluded: the per-device Lamport generation state is shared with
    # full-world collectives, and mixing group sizes would skew generations
    # across devices. Grouped allreduces take the barrier-based kernels,
    # whose domain banks isolate them. `domain_id == 0` implies
    # `group_size == ngpus`, so `list_of_in_tensors`/`my_rank` are already
    # this device's own -- no group slice needed on this path.
    comptime lamport_atomic_width = Lamport.ATOMIC_BYTES // size_of[dtype]()
    comptime if not use_multimem and domain_id == 0:
        if (
            algorithm == AllReduceAlgorithm.LAMPORT
            and num_elements % lamport_atomic_width == 0
            and num_elements * size_of[dtype]() <= _lamport_max_bytes[ngpus]()
        ):
            comptime InTensor = TileTensor[
                dtype, in_layout, in_origin, Engine=in_engine
            ]
            return _allreduce_lamport_p2p[
                dtype,
                ngpus,
                in_layout,
                in_origin,
                out_layout,
                pdl_level=pdl_level,
            ](
                rebind[Array[InTensor, ngpus]](list_of_in_tensors),
                output_layout,
                output_lambda,
                rank_sigs,
                dispatch_config,
                ctx,
                my_rank,
            )

    # 1-stage unless the config explicitly selects 2-stage (a non-2-stage
    # algorithm that reached here -- including a multimem Lamport fall-through --
    # runs 1-stage).
    var use_1stage = algorithm != AllReduceAlgorithm.TWO_STAGE
    # TODO(KERN-2632): Incorporate this into dispatch table
    comptime sm_version = ctx.default_device_info.version
    comptime BLOCK_SIZE = 512 if sm_version == "CDNA4" else 256

    # The 2-stage path partitions by full SIMD vectors only; use 1-stage when a
    # scalar tail is present (unless multimem, which is rejected above).
    use_1stage = use_1stage or (num_elements % simd_width != 0)

    if use_1stage:
        var grid_size: Int
        comptime if use_multimem:
            var simd_chunks = num_elements // simd_width
            var tail_elems_mm = num_elements - simd_chunks * simd_width
            grid_size = clamp(
                ceildiv(max(simd_chunks, tail_elems_mm), BLOCK_SIZE),
                1,
                max_num_blocks,
            )
        else:
            var num_simd_vecs = num_elements // simd_width
            var tail_elems = num_elements - num_simd_vecs * simd_width
            var grid_simd = ceildiv(num_simd_vecs, BLOCK_SIZE)
            var grid_tail = ceildiv(tail_elems, BLOCK_SIZE)
            grid_size = clamp(max(grid_simd, grid_tail), 1, max_num_blocks)

        # Use the 1-stage allreduce when transfer is latency bound.
        comptime allreduce_1stage_kernel = _allreduce_1stage_kernel[
            dtype,
            group_size,
            FlatLayout,
            in_engine,
            out_layout,
            BLOCK_SIZE=BLOCK_SIZE,
            OutputLambdaType=OutputLambdaType,
            use_multimem=use_multimem,
            domain_id=domain_id,
        ]
        ctx.enqueue_function[allreduce_1stage_kernel](
            output_layout,
            flat_inputs,
            group_sigs,
            Int32(num_elements),
            Int32(loc_rank),
            execution_config=pdl_launch_config(
                grid_dim=grid_size,
                block_dim=BLOCK_SIZE,
                pdl_level=pdl_level,
            ),
            host_args=(output_lambda,),
        )
    else:
        # Each 2-stage thread handles SIMD vectors of this rank's 1/group_size
        # share. On CDNA4, narrow the blocks while the grid still covers every
        # vector in one pass: a small share then spreads over more CUs, which
        # keeps more peer reads in flight.
        var rank_vecs = num_elements // (simd_width * group_size)
        var block_size = BLOCK_SIZE
        comptime if sm_version == "CDNA4":
            comptime min_block_size = 64
            while (
                block_size > min_block_size
                and ceildiv(rank_vecs, block_size // 2) <= max_num_blocks
            ):
                block_size //= 2
        var grid_size = clamp(ceildiv(rank_vecs, block_size), 1, max_num_blocks)

        # Otherwise, use 2-stage allreduce for the bandwidth bound regime.
        comptime kernel = _allreduce_2stage_kernel[
            dtype,
            group_size,
            FlatLayout,
            in_engine,
            out_layout,
            BLOCK_SIZE=BLOCK_SIZE,
            OutputLambdaType=OutputLambdaType,
            use_multimem=use_multimem,
            domain_id=domain_id,
        ]
        ctx.enqueue_function[kernel](
            output_layout,
            flat_inputs,
            group_sigs,
            Int32(num_elements),
            Int32(loc_rank),
            execution_config=pdl_launch_config(
                grid_dim=grid_size,
                block_dim=block_size,
                pdl_level=pdl_level,
            ),
            host_args=(output_lambda,),
        )


def allreduce[
    in_engine: TensorEngine,
    //,
    dtype: DType,
    ngpus: Int,
    in_layout: TensorLayout,
    in_origin: Origin,
    out_layout: TensorLayout,
    # PDL is verified on 2 GPUs only; wider worlds stay OFF until measured.
    pdl_level: PDLLevel = PDLLevel.ON if ngpus <= 2 else PDLLevel.OFF,
    *,
    use_multimem: Bool = False,
    group_size: Int = ngpus,
](
    input_tensors: Array[
        TileTensor[dtype, in_layout, in_origin, Engine=in_engine],
        1 if use_multimem else ngpus,
    ],
    output_tensor: TileTensor[mut=True, dtype, out_layout, ...],
    rank_sigs: Array[MutPointer[Signal, MutAnyOrigin], ngpus],
    ctx: DeviceContext,
    _max_num_blocks: Optional[Int] = None,
    my_rank: Optional[Int] = None,
) raises:
    """Per-device allreduce: one instance per GPU builds its own output.

    High-level model
    - Each GPU runs one instance of this function in parallel with the others.
    - Every instance reads all inputs but writes only its own output buffer.
    - A Python-level fence is inserted across the outputs to prevent reordering.

    World view vs. group
    - `ngpus` is the TOTAL number of devices in the world; `input_tensors` and
      `rank_sigs` carry every device's data, indexed by GLOBAL device rank.
    - `group_size` (defaults to `ngpus`, i.e. a single full-world group) is the
      number of devices that actually cooperate on one allreduce. It must
      evenly divide `ngpus`. Devices `[g*group_size, (g+1)*group_size)` form
      group `g`; this call's group is derived from `my_rank`.
    - `my_rank` is this device's GLOBAL rank in `[0, ngpus)`, not its rank
      within the group -- the group-local rank is derived internally.

    Two execution paths
    1) P2P fast path (when peer access is available)
       - 1-stage kernel (latency-bound): each thread vector-loads from all GPUs,
         accumulates in higher precision, and writes directly to the result.
       - 2-stage kernel (bandwidth-bound): reduce-scatter then all-gather.
         Uses each GPU's `rank_sigs[*]` payload as a staging area for partitions.

         Diagram (per GPU r, 2-stage):
           - Stage 1: write reduced partition r into payload of `rank_sigs[r]`.
           - Stage 2: gather partitions from all peers' payloads into `out_r`.

    2) Naive fallback (no P2P, full-world collectives only -- see Raises)
       - For GPU r: create local accumulator A_r, allocate a temporary buffer S_r,
         copy each peer input into S_r and accumulate into A_r, then apply the epilogue
         into `out_r`.

         Diagram (per GPU r, naive):
           in_r -> A_r += in_r; for i!=r: in_i -> tmp_r -> A_r += tmp_r; A_r -> out_r

    Parameters:
        dtype: Data type of the tensor elements.
        ngpus: Total number of devices in the world.
        in_layout: Layout of the input TileTensors.
        in_origin: Origin of the input TileTensors.
        out_layout: Layout of the output TileTensor.
        pdl_level: Controls PDL behavior for P2P kernels.
        use_multimem: Whether to use multimem mode for improved performance.
            Only valid for a full-world collective (`group_size == ngpus`).
        group_size: Number of devices per independent allreduce group. Must
            evenly divide `ngpus`. Defaults to `ngpus` (one full-world group,
            byte-identical to the pre-grouping behavior).

    Args:
        input_tensors: Inputs from ALL `ngpus` devices as TileTensors, indexed
            by GLOBAL device rank.
        output_tensor: Output for THIS GPU as a TileTensor. NOT widened to a
            world-view array like `reducescatter`/`allgather`: every device's
            allreduce result is the identical full reduction (not a shard),
            and the actual write always goes through `output_lambda` -- this
            argument is layout metadata only. See `_allreduce_p2p`.
        rank_sigs: All `ngpus` devices' Signal pointers, indexed by GLOBAL
            device rank.
        ctx: Device context for THIS GPU.
        _max_num_blocks: Optional grid limit.
        my_rank: Optional GLOBAL rank of THIS GPU in `[0, ngpus)`. Defaults to
            the physical device id, which is only correct when devices
            `0..ngpus-1` map 1:1 onto physical device ids.

    Raises:
        Error: `group_size != ngpus` (a grouped collective) and P2P access is
            not available -- the non-P2P fallback assumes a full-world,
            contiguous `0..ngpus-1` device layout and cannot be grouped.

    Notes:
      - Inputs must have identical shape/dtype across GPUs.
      - Signal buffers must be sized at least `size_of(Signal) + payload_bytes`
        for the P2P 2-stage path, where `payload_bytes` equals the input
        tensor bytecount.
      - The naive path is automatically selected if P2P cannot be enabled,
        and only for a full-world collective.
      - The `use_multimem` parameter requires P2P access between GPUs.
    """

    @inline(.always)
    def default_output_lambda[
        _dtype: DType,
        _width: SIMDLength,
        *,
        alignment: Int,
    ](coords: Coord, val: SIMD[_dtype, _width]) {var output_tensor} -> None:
        output_tensor.store[alignment=alignment](coords, val.cast[dtype]())

    allreduce[
        ngpus=ngpus,
        pdl_level=pdl_level,
        use_multimem=use_multimem,
        group_size=group_size,
    ](
        input_tensors,
        output_tensor.layout,
        default_output_lambda,
        rank_sigs,
        ctx,
        _max_num_blocks,
        my_rank,
    )


def allreduce[
    in_engine: TensorEngine,
    OutputLambdaType: CollectiveEpilogueFn,
    //,
    dtype: DType,
    ngpus: Int,
    in_layout: TensorLayout,
    in_origin: Origin,
    out_layout: TensorLayout,
    # PDL is verified on 2 GPUs only; wider worlds stay OFF until measured.
    pdl_level: PDLLevel = PDLLevel.ON if ngpus <= 2 else PDLLevel.OFF,
    *,
    use_multimem: Bool = False,
    group_size: Int = ngpus,
](
    input_tensors: Array[
        TileTensor[dtype, in_layout, in_origin, Engine=in_engine],
        1 if use_multimem else ngpus,
    ],
    output_layout: out_layout,
    output_lambda: OutputLambdaType,
    rank_sigs: Array[MutPointer[Signal, MutAnyOrigin], ngpus],
    ctx: DeviceContext,
    _max_num_blocks: Optional[Int] = None,
    my_rank: Optional[Int] = None,
) raises:
    """Per-device allreduce that hands every reduced value to an epilogue.

    The same collective as the overload that takes `output_tensor`, for a
    caller whose epilogue owns every write -- such as a graph op whose output
    is fused. The output is given as a layout, so the collective never sees a
    pointer it could write through.

    Parameters:
        in_engine: Storage engine of the input TileTensors.
        OutputLambdaType: The type of `output_lambda` (inferred).
        dtype: Data type of the tensor elements.
        ngpus: Total number of devices in the world.
        in_layout: Layout of the input TileTensors.
        in_origin: Origin of the input TileTensors.
        out_layout: Layout type of THIS GPU's output.
        pdl_level: Controls PDL behavior for P2P kernels.
        use_multimem: Whether to use multimem mode for improved performance.
            Only valid for a full-world collective (`group_size == ngpus`).
        group_size: Number of devices per independent allreduce group. Must
            evenly divide `ngpus`. Defaults to `ngpus`.

    Args:
        input_tensors: Inputs from ALL `ngpus` devices as TileTensors, indexed
            by GLOBAL device rank.
        output_layout: Layout of THIS GPU's output.
        output_lambda: Epilogue that receives each reduced value and its
            output coordinates. It runs on the device, so it must copy what
            it captures.
        rank_sigs: All `ngpus` devices' Signal pointers, indexed by GLOBAL
            device rank.
        ctx: Device context for THIS GPU.
        _max_num_blocks: Optional grid limit.
        my_rank: Optional GLOBAL rank of THIS GPU in `[0, ngpus)`. Defaults to
            the physical device id.

    Raises:
        Error: `group_size != ngpus` and P2P access is not available.
    """
    comptime assert (
        group_size >= 2
    ), "allreduce requires at least 2 GPUs per group"
    comptime assert (
        ngpus % group_size == 0
    ), "group_size must evenly divide ngpus"
    comptime if use_multimem:
        comptime assert (
            in_engine == DefaultEngine[element_width=1]
        ), "multimem allreduce requires pointer-backed input tensors"
    comptime num_tensors = 1 if use_multimem else ngpus

    # This device's group. `group_start` is 0 for a full-world collective
    # (group_size == ngpus), so every group_start-relative read below is
    # byte-identical to the pre-grouping `input_tensors[0]` in that case.
    var global_rank = my_rank.or_else(Int(ctx.device().id))
    var group_start = ualign_down(global_rank, group_size)

    # Return early, if the input buffer is empty. Read from THIS DEVICE'S
    # GROUP, not world index 0 -- sibling groups may carry different
    # (symbolic) shapes.
    var num_elements = input_tensors[group_start].num_elements()
    if num_elements == 0:
        return

    # TODO: check all devices have the same GPU sm_version
    comptime sm_version = ctx.default_device_info.version
    var num_bytes = num_elements * size_of[dtype]()
    var dispatch_config = _plain_allreduce_config[
        group_size, sm_version, use_multimem
    ](num_bytes)
    comptime if sm_version != "CDNA4":
        if case .some(
            allreduce_num_blocks
        ) = dispatch_config.allreduce_num_blocks:
            dispatch_config.num_blocks = allreduce_num_blocks

    var block_cap_given = False
    if case .some(max_num_blocks) = _max_num_blocks:
        dispatch_config.num_blocks = max_num_blocks
        block_cap_given = True

    if dispatch_config.num_blocks > MAX_NUM_BLOCKS_UPPER_BOUND:
        raise Error(
            String(
                t"expected allreduce num_blocks less than upper bound: "
                t"{MAX_NUM_BLOCKS_UPPER_BOUND} but got: "
                t"{dispatch_config.num_blocks}"
            )
        )

    # Check P2P availability. The non-P2P fallback assumes a full-world,
    # contiguous 0..ngpus-1 device layout, so it cannot be grouped.
    if not is_p2p_enabled():
        comptime if use_multimem:
            raise Error(
                "Allreduce with multimem requires P2P access between GPUs"
            )
        comptime if group_size != ngpus:
            raise Error(
                "grouped allreduce (group_size != ngpus) requires P2P access"
                " between GPUs"
            )
        return _allreduce_naive_single[ngpus=ngpus, num_tensors=num_tensors](
            input_tensors,
            output_layout,
            output_lambda,
            dispatch_config.num_blocks,
            ctx,
        )

    # CDNA4's block count was measured on the P2P 2-stage kernel alone: a
    # naive fallback, the 1-stage fallback for a scalar tail, and a benchmark
    # pin to 1-stage or Lamport (`ALLREDUCE_FORCE_ALGORITHM`) keep the table's
    # `num_blocks`. A pin to 2-stage takes the override.
    comptime if sm_version == "CDNA4":
        comptime force_algorithm = get_defined_int[
            "ALLREDUCE_FORCE_ALGORITHM", 0
        ]()
        comptime simd_width = simd_width_of[dtype, target=ctx.target]()
        if (
            not block_cap_given
            and force_algorithm in (0, 2)
            and dispatch_config.algorithm == AllReduceAlgorithm.TWO_STAGE
            and num_elements % simd_width == 0
        ):
            if case .some(
                allreduce_num_blocks
            ) = dispatch_config.allreduce_num_blocks:
                dispatch_config.num_blocks = allreduce_num_blocks

    # P2P path: hand the collective the whole world plus the group width, and
    # let it derive the group-local slice, rank, and barrier domain itself.
    return _allreduce_p2p[
        ngpus=ngpus,
        group_size=group_size,
        pdl_level=pdl_level,
        use_multimem=use_multimem,
    ](
        input_tensors,
        output_layout,
        output_lambda,
        rank_sigs,
        dispatch_config,
        ctx,
        global_rank,
    )
