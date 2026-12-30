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

# Paged HVX decode kv-depth sweep, on the monorepo's benchmark-sweep library.
#
# This is the kv-depth sweep of `bench_fa_decode_ab_sweep.mojo` (its
# `sweep_shape`) moved onto `bench_sweep`: one process plans its fixtures
# once at the deepest `--kv_len` and hands every depth a view of them, the
# depths run as one runtime axis in the order given, and `SweepHarness`
# measures each for `--target_time` seconds instead of a fixed iteration
# count. The original sized its buffers at MAX_KV and changed only
# `cache_lengths` between depths, by hand; the fixtures and the phase
# accounting now do that, and the depths of both the original's shallow and
# deep tables run in the one process. The paired A/B sweeps of the original
# stay where they are: this one answers "what does a depth cost", they answer
# "does a change pay".
#
# The shapes are the production shard shapes the original swept: GLOBAL
# `H=8 Hkv=1 D=512`, and SLIDING `H=8 Hkv=4 D=256` with a 1024 window, at
# `page_size=128` and batch 1 and 8.
#
# Inputs fill on the host and copy, the dragonfly backend's answer to the library's
# fill query; the values are the library's deterministic streams, so a depth
# is comparable across runs. The sweep runs `--l2=warm` by default, matching
# the original's back-to-back launches over the same buffers; `--l2` still
# overrides. Timing is the runtime's device timer, which the backend reports
# as a host clock.
#
# Target family: dragonfly (Hexagon v68 HVX, 128B mode).

from std.benchmark import BenchId
from std.math import ceildiv, sqrt as std_sqrt
from std.sys import size_of

from bench_sweep import (
    Config,
    Fields,
    Footprint,
    PageLayout,
    PageTable,
    PagedBlocks,
    Sweep,
    TargetSweepHarness,
    fill_affine,
    fill_uniform,
    plan_groups,
)
from max.gpu.host import Dim

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator

from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged import (
    fa_decode_hvx_ragged_paged,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from dragonfly_sweep import dragonfly_sweep_backend
from qaic_max.target import NPU_ALL_THREADS

comptime PAGE_SIZE = 128
comptime NUM_LAYERS = 1
# The deepest depth the default `--kv_len` list runs, which sizes the
# fixtures: the original's deep table topped out here too.
comptime MAX_KV = 32800


def fa_decode_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int = 0,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    fa_decode_hvx_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
    ](
        q,
        kv_blocks,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
    )


def shape_name[
    n_heads: Int, n_kv_heads: Int, head_dim: Int, local_window: Int
]() -> String:
    comptime if local_window == 0:
        return String("global_h", n_heads, "_hkv", n_kv_heads, "_d", head_dim)
    return String(
        "sliding_h",
        n_heads,
        "_hkv",
        n_kv_heads,
        "_d",
        head_dim,
        "_sw",
        local_window,
    )


def run_shape[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    batch_size: Int,
    local_window: Int = 0,
](
    ctx: DeviceContext[default_qaic_accelerator()],
    mut h: TargetSweepHarness[default_qaic_accelerator()],
    sweep: Sweep,
    seed: Int,
) raises:
    """Plans the shape's fixtures at the deepest depth and benches every
    `kv_len` config against a view of them.

    One `kv_blocks` pool sized at `MAX_KV` serves every depth: a shallower
    depth is the leading rows of the same page table, so nothing is refilled
    between configs but `cache_lengths`.
    """
    var shape = shape_name[n_heads, n_kv_heads, head_dim, local_window]()

    def require(cfg: Config, mut fp: Footprint) raises:
        PageTable[page_size].require(fp, batch_size, MAX_KV)
        fp.need("kv_row_elems", 2 * NUM_LAYERS * n_kv_heads * head_dim)
        fp.need("q_elems", batch_size * n_heads * head_dim)

    def bytes(fp: Footprint) raises -> Int:
        return (
            PageTable[page_size].bytes_for(fp)
            + PagedBlocks[DType.float16].bytes_for[page_size](
                fp, fp["kv_row_elems"]
            )
            + 2 * fp["q_elems"] * size_of[DType.float16]()
            + 4 * (batch_size + 1)
        )

    # The device's free-memory report is device-wide DRAM on a shared box --
    # other tenants move it, and it can read 0 while this process's
    # allocations succeed -- so it is no per-process budget. Each shape's
    # fixtures are planned at the deepest depth by construction; a device
    # that cannot fit them fails at allocation, loudly, rather than being
    # partitioned by a meaningless budget.
    var groups = plan_groups(sweep.configs(), require, bytes)
    var max_pages_per_seq = ceildiv(MAX_KV, page_size)

    for ref group in groups:
        ref fp = group.footprint
        var table = PageTable[page_size].from_footprint(
            ctx, fp, PageLayout.IDENTITY, seed
        )
        var kv = PagedBlocks[DType.float16](
            ctx, table, fp["kv_row_elems"], seed + 1, -0.5, 0.5
        )
        var q = ctx.enqueue_create_buffer[DType.float16](fp["q_elems"])
        var out = ctx.enqueue_create_buffer[DType.float16](fp["q_elems"])
        var q_offsets = ctx.enqueue_create_buffer[DType.uint32](batch_size + 1)
        fill_uniform(ctx, q, seed + 2, -0.5, 0.5)
        fill_affine(ctx, q_offsets, 1, 0)
        ctx.synchronize()
        h.timer.lap("fixture_fill")

        comptime fa_fn = fa_decode_kernel[
            num_cores=num_cores,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            page_size=page_size,
            local_window=local_window,
        ]
        var compiled = ctx.compile_function[fa_fn]()
        h.timer.lap("compile")

        for ref cfg in group.configs:
            var kv_len = cfg["kv_len"]
            h.timer.reset()
            # q_len is 1, so cache_length is kv - 1.
            table.set_cache_len(ctx, kv_len - 1)
            ctx.synchronize()
            h.timer.lap("config_setup")

            @inline(.always)
            @__allow_legacy_any_origin_fields
            def launch(
                launch_ctx: DeviceContext[default_qaic_accelerator()],
            ) raises {imm}:
                launch_ctx.enqueue_function(
                    compiled,
                    q,
                    kv.buf,
                    out,
                    q_offsets,
                    table.cache_lengths,
                    table.lut,
                    max_pages_per_seq,
                    NUM_LAYERS,
                    UInt32(0),
                    batch_size,
                    grid_dim=Dim(num_cores),
                    block_dim=Dim(NPU_ALL_THREADS),
                )

            h.first_launch(ctx, launch)
            var fields = Fields()
            fields.add("kv_len", kv_len)
            fields.add("kernel", String("fa_decode_hvx_ragged_paged"))
            fields.add("shape", shape)
            fields.add("heads", n_heads)
            fields.add("kv_heads", n_kv_heads)
            fields.add("head_dim", head_dim)
            fields.add("window", local_window)
            fields.add("batch_size", batch_size)
            fields.add("page_size", page_size)
            h.bench(
                ctx,
                launch,
                BenchId(
                    String(
                        "fa_decode_hvx_ragged_paged/",
                        shape,
                        "/b",
                        batch_size,
                        "/kv",
                        kv_len,
                    )
                ),
                fields^,
            )


def main() raises:
    print("== bench_fa_decode_sweep: paged HVX decode, kv-depth sweep ==")

    var h = TargetSweepHarness[default_qaic_accelerator()](
        "fa_decode_sweep",
        backend=dragonfly_sweep_backend(),
        default_l2="warm",
    )
    var sweep = Sweep()
    # The original's shallow table (aligned depths, then depths off the
    # BN=128 tile that force the ragged last-tile path, then shallow decode
    # depths), its deep table (16k/32k plus a point off the tile at each),
    # in one axis: the fixtures are planned once at the deepest.
    sweep.axis(
        "kv_len",
        (
            "512,2048,4096,8192,520,1000,2040,4100,128,136,256,264,"
            "16384,16400,32768,32800"
        ),
    )
    h.timer.lap("main_prologue")

    with DeviceContext.qaic() as ctx:
        h.timer.lap("device_init")
        h.start(ctx)
        # Per-device TP=4 SHARD shapes, the ones serving launches.
        run_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=PAGE_SIZE,
            batch_size=1,
        ](ctx, h, sweep, 0xAB000001)
        run_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=PAGE_SIZE,
            batch_size=8,
        ](ctx, h, sweep, 0xAB000002)
        run_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=PAGE_SIZE,
            batch_size=1,
            local_window=1024,
        ](ctx, h, sweep, 0xAB000003)
        run_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=PAGE_SIZE,
            batch_size=8,
            local_window=1024,
        ](ctx, h, sweep, 0xAB000004)
        h.stop(ctx)
    h.timer.lap("device_teardown")
    h.finish()
