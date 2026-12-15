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

# Wall-clock per-call time of MLA absorbed decode (shared K/V latent row, one
# latent head) on both QAIC decode kernel versions, the HVX GEMV decode kernel
# and the split-barrier HMX heads-as-rows kernel version, at the per-device
# geometries the MLA models run: H in {16, 32, 64, 128} on both the 576 -> 512
# rope-tail row and the 512-wide NoPE row (GLM-5.3-Flash), batch 1 to the
# kernel's cap of 32, depth to the 128k-context LUT cap where the KV buffer
# stays inside the per-NSP DDR window.
# `perf_counter_ns` over OUTER back-to-back launches after WARMUP, median of
# REPS such windows; never cycles. Reports the KV bytes the call must stream
# from DDR (one 576-wide fp16 row per token per layer, read ONCE because K and
# V are the same bytes) as GB/s and as a fraction of the pure-DMA streaming
# ceiling measured for this access pattern.

from max.gpu.host import DeviceBuffer, Dim
from std.math import ceildiv, sqrt as std_sqrt
from std.time import perf_counter_ns

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged import (
    FA_DECODE_LOAD_THREAD_ID,
    FA_DECODE_NUM_HVX,
    FA_DECODE_THREAD_MASK,
    fa_decode_hvx_ragged_paged,
)
from builtin_kernels.qaic.attention.mha_ragged_paged import (
    fa_ragged_paged_thread_mask,
    MLA_DECODE_HVX,
    MLA_DECODE_HMX_1D,
    flash_attention_ragged_paged,
    mla_decode_select_kernel,
)
from builtin_kernels.qaic.rope_split_store import mxint8_block
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime OUTER = 10
comptime WARMUP = 3
comptime REPS = 5
comptime MLA_QK_HEAD_DIM: Int = 192
comptime PAGE: Int = 128
# Marginal DDR streaming ceiling (GB/s) measured for the decode K/V access
# pattern on this part (16 cores streaming disjoint paged slices).
comptime CEILING_GBPS: Float64 = 94.2

comptime VERSION_HVX: Int = 0
# Split-barrier HMX kernel, core partition chosen by the kernel (2-D key x head
# groups above one M-tile).
comptime VERSION_HMX: Int = 1
# Same kernel version forced to one head group: every core streams its key slice
# once and runs all head blocks against it. Distinct from VERSION_HMX only above
# one M-tile (H > 32).
comptime VERSION_HMX_HG1: Int = 2
# The two split-barrier kernel versions over an MXINT8 int8 latent row (block
# `mxint8_block[row]()`): the cache is `row` int8 + `row / block` fp16 scales
# per token, so the KV bytes column counts both.
comptime VERSION_HMX_I8: Int = 3
comptime VERSION_HMX_HG1_I8: Int = 4
# int8 lever A/B kernel versions (one knob off each, both partitions), run on
# the deep cells of the roped row only: scale-DMA prefetch off, fused-builder
# scale hoist off, declared int8 row alignment off.
comptime VERSION_HMX_I8_NOPF: Int = 5
comptime VERSION_HMX_HG1_I8_NOPF: Int = 6
comptime VERSION_HMX_I8_NOHOIST: Int = 7
comptime VERSION_HMX_HG1_I8_NOHOIST: Int = 8
comptime VERSION_HMX_I8_NOALIGN: Int = 9
comptime VERSION_HMX_HG1_I8_NOALIGN: Int = 10
# Shared-row convert kernel versions: (a) two-step widen + generic pack, (c)
# two-step widen + own twins pack, (d) the one-read shared builder (the kernel's
# default under
# `kv_shared`); the plain int8 kernel versions above are (b), the two fused
# builders.
comptime VERSION_HMX_I8_2STEP: Int = 11
comptime VERSION_HMX_HG1_I8_2STEP: Int = 12
comptime VERSION_HMX_I8_2STEP_OWN: Int = 13
comptime VERSION_HMX_HG1_I8_2STEP_OWN: Int = 14
comptime VERSION_HMX_I8_SHARED: Int = 15
comptime VERSION_HMX_HG1_I8_SHARED: Int = 16
# The op-level selector over the kernel versions above (fp16 picks hvx / 2-D /
# 1-D, int8 picks 2-D / 1-D), timed at every cell so its pick can be checked
# against the fastest measured kernel version cell by cell.
comptime VERSION_DISPATCH: Int = 17
comptime VERSION_DISPATCH_I8: Int = 18


@inline(.always)
def _version_is_int8[version: Int]() -> Bool:
    return version >= VERSION_HMX_I8 and version != VERSION_DISPATCH


@inline(.always)
def _version_is_dispatch[version: Int]() -> Bool:
    return version == VERSION_DISPATCH or version == VERSION_DISPATCH_I8


@inline(.always)
def _version_head_groups[version: Int]() -> Int:
    # The int8 lever/design kernel versions come in (2-D, 1-D) pairs: odd = 2-D,
    # even = 1-D. The dispatch kernel versions are not partition kernel
    # versions.
    comptime if version == VERSION_HMX_HG1:
        return 1
    elif version >= VERSION_HMX_I8 and version <= VERSION_HMX_HG1_I8_SHARED:
        return 1 if version % 2 == 0 else 0
    else:
        return 0


@inline(.always)
def _version_sc_prefetch[version: Int]() -> Bool:
    return not (
        version == VERSION_HMX_I8_NOPF or version == VERSION_HMX_HG1_I8_NOPF
    )


@inline(.always)
def _version_sc_hoist[version: Int]() -> Bool:
    return not (
        version == VERSION_HMX_I8_NOHOIST
        or version == VERSION_HMX_HG1_I8_NOHOIST
    )


@inline(.always)
def _version_aligned[version: Int]() -> Bool:
    return not (
        version == VERSION_HMX_I8_NOALIGN
        or version == VERSION_HMX_HG1_I8_NOALIGN
    )


@inline(.always)
def _version_fused[version: Int]() -> Bool:
    return not (
        version >= VERSION_HMX_I8_2STEP
        and version <= VERSION_HMX_HG1_I8_2STEP_OWN
    )


@inline(.always)
def _version_own_pack[version: Int]() -> Bool:
    return (
        version == VERSION_HMX_I8_2STEP_OWN
        or version == VERSION_HMX_HG1_I8_2STEP_OWN
    )


@inline(.always)
def _version_shared[version: Int]() -> Bool:
    return (
        version == VERSION_HMX_I8_SHARED
        or version == VERSION_HMX_HG1_I8_SHARED
        or version == VERSION_DISPATCH_I8
    )


def _version_name[version: Int]() -> StaticString:
    comptime if version == VERSION_HVX:
        return "hvx"
    elif version == VERSION_HMX:
        return "hmx"
    elif version == VERSION_HMX_HG1:
        return "hmxhg1"
    elif version == VERSION_HMX_I8:
        return "hmxi8"
    elif version == VERSION_HMX_HG1_I8:
        return "hmxhg1i8"
    elif version == VERSION_HMX_I8_NOPF:
        return "hmxi8-nopf"
    elif version == VERSION_HMX_HG1_I8_NOPF:
        return "hmxhg1i8-nopf"
    elif version == VERSION_HMX_I8_NOHOIST:
        return "hmxi8-nohoist"
    elif version == VERSION_HMX_HG1_I8_NOHOIST:
        return "hmxhg1i8-nohoist"
    elif version == VERSION_HMX_I8_NOALIGN:
        return "hmxi8-noalign"
    elif version == VERSION_HMX_HG1_I8_NOALIGN:
        return "hmxhg1i8-noalign"
    elif version == VERSION_HMX_I8_2STEP:
        return "hmxi8-2step"
    elif version == VERSION_HMX_HG1_I8_2STEP:
        return "hmxhg1i8-2step"
    elif version == VERSION_HMX_I8_2STEP_OWN:
        return "hmxi8-2step-own"
    elif version == VERSION_HMX_HG1_I8_2STEP_OWN:
        return "hmxhg1i8-2step-own"
    elif version == VERSION_HMX_I8_SHARED:
        return "hmxi8-shared"
    elif version == VERSION_HMX_HG1_I8_SHARED:
        return "hmxhg1i8-shared"
    elif version == VERSION_DISPATCH:
        return "dispatch"
    else:
        return "dispatch-i8"


@fieldwise_init
struct MlaGeom(TrivialRegisterPassable):
    var model: StaticString
    var heads: Int
    var row: Int
    var out: Int


# Same table as `test_fa_mla_decode.mojo` (see there for the sources).
comptime MLA_GEOMS: List[MlaGeom] = [
    MlaGeom("dsv3-tp8/kimi-tp4", 16, 576, 512),
    MlaGeom("dsv3-tp4/kimi-tp2", 32, 576, 512),
    MlaGeom("dsv3-tp2/kimi-tp1", 64, 576, 512),
    MlaGeom("dsv3-tp1", 128, 576, 512),
    MlaGeom("glm53flash-nope-16h", 16, 512, 512),
    MlaGeom("glm53flash-nope-32h", 32, 512, 512),
    MlaGeom("glm53flash-nope-64h", 64, 512, 512),
    MlaGeom("glm53flash-nope-128h", 128, 512, 512),
]


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_unit(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0)


def mla_decode_hvx_kernel[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    out_dim: Int,
    page_size: Int,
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
    scale: Float16,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
):
    _ = kv_scales
    fa_decode_hvx_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=1,
        page_size=page_size,
        num_hvx_threads=FA_DECODE_NUM_HVX,
        load_thread_id=FA_DECODE_LOAD_THREAD_ID,
        kv_pair_dim=1,
        out_dim=out_dim,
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


def mla_decode_hmx_kernel[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    out_dim: Int,
    page_size: Int,
    hmx_dec_head_groups: Int = 0,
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
    scale: Float16,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
):
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=1,
        page_size=page_size,
        fa_decode_hmx_kv_split=True,
        kv_pair_dim=1,
        out_dim=out_dim,
        hmx_dec_head_groups=hmx_dec_head_groups,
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
        kv_scales,
    )


def mla_decode_hmx_int8_kernel[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    out_dim: Int,
    page_size: Int,
    hmx_dec_head_groups: Int = 0,
    sc_prefetch: Bool = True,
    sc_hoist: Bool = True,
    aligned_loads: Bool = True,
    fused: Bool = True,
    own_pack: Bool = False,
    shared_builder: Bool = True,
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
    scale: Float16,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
):
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=1,
        page_size=page_size,
        kv_is_int8=True,
        mx_block=mxint8_block[head_dim](),
        fa_decode_hmx_kv_split=True,
        kv_pair_dim=1,
        out_dim=out_dim,
        hmx_dec_head_groups=hmx_dec_head_groups,
        kv_scale_prefetch=sc_prefetch,
        int8_sc_hoist=sc_hoist,
        int8_aligned_loads=aligned_loads,
        int8_fused=fused,
        int8_own_pack=own_pack,
        int8_shared_builder=shared_builder,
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
        kv_scales,
    )


def _median5(v: List[Int]) -> Int:
    var s = List[Int]()
    for i in range(len(v)):
        s.append(v[i])
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            if s[j] < s[i]:
                var t = s[i]
                s[i] = s[j]
                s[j] = t
    return s[len(s) // 2]


def run_case[
    num_cores: Int, version: Int, H: Int, D: Int, OUT: Int
](ctx: DeviceContext, kv_len: Int, batch_size: Int, seed: UInt32) raises:
    var num_layers = 1
    var pages = ceildiv(kv_len, PAGE)
    var total_blocks = pages * batch_size
    var q_elems = batch_size * H * D
    var kv_elems = total_blocks * PAGE * D
    var o_elems = batch_size * H * OUT
    comptime int8 = _version_is_int8[version]()
    comptime SB = D // mxint8_block[D]()
    var sc_elems = total_blocks * PAGE * SB

    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_host = List(length=kv_elems, fill=Float16(0))
    var o_host = List(length=o_elems, fill=Float16(0))
    var qoff_host = List(
        length=batch_size + 1, fill_with=lambda (i: Int) -> UInt32: UInt32(i)
    )
    var clen_host = List(length=batch_size, fill=UInt32(kv_len - 1))
    var lut_host = List(
        length=batch_size * pages,
        fill_with=lambda (i: Int) -> UInt32: UInt32(i),
    )
    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_host[i] = Float16(rng.next_unit() - 0.5)
    for i in range(kv_elems):
        kv_host[i] = Float16(rng.next_unit() - 0.5)
    var kv_i8_host = List(length=kv_elems if int8 else 1, fill=UInt8(0))
    var sc_host = List(length=sc_elems if int8 else 1, fill=Float16(0))
    comptime if int8:
        for i in range(kv_elems):
            kv_i8_host[i] = UInt8(rng.next_u32() & 0xFF)
        for i in range(sc_elems):
            sc_host[i] = Float16(rng.next_unit() / Float32(127))

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_dev = ctx.enqueue_create_buffer[.float16](kv_elems)
    var kv_i8_dev = ctx.enqueue_create_buffer[.float16](
        kv_elems // 2 if int8 else 1
    )
    var sc_dev = ctx.enqueue_create_buffer[.float16](sc_elems if int8 else 1)
    var o_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var qoff_dev = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clen_dev = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](batch_size * pages)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_host)
    comptime if int8:
        ctx.enqueue_copy(
            kv_i8_dev, kv_i8_host.unsafe_ptr().unsafe_bitcast[Float16]()
        )
        ctx.enqueue_copy(sc_dev, sc_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.enqueue_copy(qoff_dev, qoff_host)
    ctx.enqueue_copy(clen_dev, clen_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.synchronize()

    comptime disp = _version_is_dispatch[version]()
    comptime k_hvx = mla_decode_hvx_kernel[
        num_cores=num_cores, n_heads=H, head_dim=D, out_dim=OUT, page_size=PAGE
    ]
    comptime k_hmx = mla_decode_hmx_kernel[
        num_cores=num_cores,
        n_heads=H,
        head_dim=D,
        out_dim=OUT,
        page_size=PAGE,
        hmx_dec_head_groups=_version_head_groups[version](),
    ]
    comptime k_hmx_1d = mla_decode_hmx_kernel[
        num_cores=num_cores,
        n_heads=H,
        head_dim=D,
        out_dim=OUT,
        page_size=PAGE,
        hmx_dec_head_groups=1,
    ]
    comptime k_i8 = mla_decode_hmx_int8_kernel[
        num_cores=num_cores,
        n_heads=H,
        head_dim=D,
        out_dim=OUT,
        page_size=PAGE,
        hmx_dec_head_groups=_version_head_groups[version](),
        sc_prefetch=_version_sc_prefetch[version](),
        sc_hoist=_version_sc_hoist[version](),
        aligned_loads=_version_aligned[version](),
        fused=_version_fused[version](),
        own_pack=_version_own_pack[version](),
        shared_builder=_version_shared[version](),
    ]
    comptime k_i8_1d = mla_decode_hmx_int8_kernel[
        num_cores=num_cores,
        n_heads=H,
        head_dim=D,
        out_dim=OUT,
        page_size=PAGE,
        hmx_dec_head_groups=1,
    ]
    # The kernel version's own kernel; a dispatch kernel version's is the 2-D
    # HMX one and its other candidates (`c_hvx`, `c_1d`) are compiled alongside.
    # Non-dispatch kernel versions alias those to `kernel`, so nothing extra is
    # compiled.
    comptime kernel = (
        k_hvx if version == VERSION_HVX else k_i8 if int8 else k_hmx
    )
    comptime kernel_hvx = k_hvx if (disp and not int8) else kernel
    comptime kernel_1d = (k_i8_1d if int8 else k_hmx_1d) if (
        disp and H > 32
    ) else kernel
    comptime mask = Int(
        FA_DECODE_THREAD_MASK
    ) if version == VERSION_HVX else Int(
        fa_ragged_paged_thread_mask[n_kv_heads=1]()
    )
    comptime hmx_dec_mask = Int(fa_ragged_paged_thread_mask[n_kv_heads=1]())
    var c_hvx = ctx.compile_function[kernel_hvx]()
    var c_1d = ctx.compile_function[kernel_1d]()
    var compiled = ctx.compile_function[kernel]()
    var scale_h = Float16(Float32(1) / std_sqrt(Float32(MLA_QK_HEAD_DIM)))

    var kv_arg = kv_i8_dev if int8 else kv_dev

    def launch() raises {imm}:
        comptime if _version_is_dispatch[version]():
            var sel = mla_decode_select_kernel[H, int8](
                batch_size, pages * PAGE
            )
            if sel == MLA_DECODE_HVX:
                ctx.enqueue_function(
                    c_hvx,
                    q_dev,
                    kv_arg,
                    o_dev,
                    qoff_dev,
                    clen_dev,
                    lut_dev,
                    pages,
                    num_layers,
                    UInt32(0),
                    batch_size,
                    scale_h,
                    sc_dev,
                    grid_dim=Dim(num_cores),
                    block_dim=Dim(Int(FA_DECODE_THREAD_MASK)),
                )
            elif sel == MLA_DECODE_HMX_1D:
                ctx.enqueue_function(
                    c_1d,
                    q_dev,
                    kv_arg,
                    o_dev,
                    qoff_dev,
                    clen_dev,
                    lut_dev,
                    pages,
                    num_layers,
                    UInt32(0),
                    batch_size,
                    scale_h,
                    sc_dev,
                    grid_dim=Dim(num_cores),
                    block_dim=Dim(hmx_dec_mask),
                )
            else:
                ctx.enqueue_function(
                    compiled,
                    q_dev,
                    kv_arg,
                    o_dev,
                    qoff_dev,
                    clen_dev,
                    lut_dev,
                    pages,
                    num_layers,
                    UInt32(0),
                    batch_size,
                    scale_h,
                    sc_dev,
                    grid_dim=Dim(num_cores),
                    block_dim=Dim(hmx_dec_mask),
                )
        else:
            ctx.enqueue_function(
                compiled,
                q_dev,
                kv_arg,
                o_dev,
                qoff_dev,
                clen_dev,
                lut_dev,
                pages,
                num_layers,
                UInt32(0),
                batch_size,
                scale_h,
                sc_dev,
                grid_dim=Dim(num_cores),
                block_dim=Dim(mask),
            )

    var walls = List[Int]()
    var wall_min = 1 << 62
    var wall_max = 0
    for _ in range(REPS):
        for _ in range(WARMUP):
            launch()
        ctx.synchronize()
        var t0 = perf_counter_ns()
        for _ in range(OUTER):
            launch()
        ctx.synchronize()
        var w = Int(perf_counter_ns() - t0) // OUTER
        walls.append(w)
        if w < wall_min:
            wall_min = w
        if w > wall_max:
            wall_max = w
    var wall_ns = _median5(walls)
    # fp16: one `D`-wide row per token. int8: the row as bytes plus its
    # `D / block` fp16 scales.
    var kv_bytes = (
        batch_size
        * kv_len
        * (D + 2 * SB) if int8 else (batch_size * kv_len * D * 2)
    )
    var gbps = Float64(kv_bytes) / Float64(wall_ns)
    print(
        "  H=",
        H,
        " D=",
        D,
        " out=",
        OUT,
        " version=",
        _version_name[version](),
        " kv=",
        kv_len,
        " B=",
        batch_size,
        " | wall/call us median=",
        Float64(wall_ns) / 1000.0,
        " min=",
        Float64(wall_min) / 1000.0,
        " max=",
        Float64(wall_max) / 1000.0,
        " | kv bytes=",
        kv_bytes,
        " -> ",
        gbps,
        " GB/s = ",
        gbps / CEILING_GBPS,
        " of the DMA ceiling",
    )
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_host^
    _ = kv_i8_host^
    _ = sc_host^
    _ = o_host^
    _ = qoff_host^
    _ = clen_host^
    _ = lut_host^


def run_geometry[
    num_cores: Int, H: Int, D: Int, OUT: Int
](ctx: DeviceContext, tag: String) raises:
    print("")
    print("== ", tag, " H=", H, " D=", D, " out=", OUT, " ==")
    var bs = List[Int]()
    bs.append(1)
    bs.append(2)
    bs.append(4)
    bs.append(8)
    bs.append(16)
    bs.append(32)
    for bi in range(len(bs)):
        var b = bs[bi]
        var kvs = List[Int]()
        kvs.append(128)
        if b == 8:
            kvs.append(256)
            kvs.append(512)
        kvs.append(1024)
        if b == 1:
            kvs.append(2048)
        kvs.append(4096)
        if b == 1:
            kvs.append(8192)
        # Crossover probe for `_MLA_DECODE_1D_MIN_KV`: 16384 is the midpoint
        # of the window that boundary was parked on. Only head counts with
        # two distinct HMX instantiations can flip here.
        comptime if H > 32:
            if b == 8 or b == 32:
                kvs.append(8192)
            if b == 1 or b == 8 or b == 32:
                kvs.append(16384)
        kvs.append(32768)
        # One fp16 latent row per token: B * kv * 1152 B. 65536 x 8 and
        # 131072 x 1 are 2.4 GB and 151 MB; 131072 x 8 (4.8 GB) would leave
        # the per-NSP DDR window.
        if b == 1 or b == 8:
            kvs.append(65536)
        if b == 1:
            kvs.append(131072)
        for ki in range(len(kvs)):
            run_case[num_cores, VERSION_HVX, H, D, OUT](
                ctx, kvs[ki], b, UInt32(0x31AB0000 + ki)
            )
            run_case[num_cores, VERSION_HMX, H, D, OUT](
                ctx, kvs[ki], b, UInt32(0x31AB0000 + ki)
            )
            comptime if H > 32:
                run_case[num_cores, VERSION_HMX_HG1, H, D, OUT](
                    ctx, kvs[ki], b, UInt32(0x31AB0000 + ki)
                )
            run_case[num_cores, VERSION_HMX_I8, H, D, OUT](
                ctx, kvs[ki], b, UInt32(0x31AB0000 + ki)
            )
            comptime if H > 32:
                run_case[num_cores, VERSION_HMX_HG1_I8, H, D, OUT](
                    ctx, kvs[ki], b, UInt32(0x31AB0000 + ki)
                )
            run_case[num_cores, VERSION_HMX_I8_SHARED, H, D, OUT](
                ctx, kvs[ki], b, UInt32(0x31AB0000 + ki)
            )
            comptime if H > 32:
                run_case[num_cores, VERSION_HMX_HG1_I8_SHARED, H, D, OUT](
                    ctx, kvs[ki], b, UInt32(0x31AB0000 + ki)
                )
            run_case[num_cores, VERSION_DISPATCH, H, D, OUT](
                ctx, kvs[ki], b, UInt32(0x31AB0000 + ki)
            )
            run_case[num_cores, VERSION_DISPATCH_I8, H, D, OUT](
                ctx, kvs[ki], b, UInt32(0x31AB0000 + ki)
            )
            # Lever and convert-design kernel versions: roped row, kv >= 4096, B
            # in {1, 8}.
            comptime if D == 576:
                if kvs[ki] >= 4096 and (b == 1 or b == 8):
                    run_case[num_cores, VERSION_HMX_I8_NOPF, H, D, OUT](
                        ctx, kvs[ki], b, UInt32(0x31AB0000 + ki)
                    )
                    run_case[num_cores, VERSION_HMX_I8_NOHOIST, H, D, OUT](
                        ctx, kvs[ki], b, UInt32(0x31AB0000 + ki)
                    )
                    run_case[num_cores, VERSION_HMX_I8_NOALIGN, H, D, OUT](
                        ctx, kvs[ki], b, UInt32(0x31AB0000 + ki)
                    )
                    run_case[num_cores, VERSION_HMX_I8_2STEP, H, D, OUT](
                        ctx, kvs[ki], b, UInt32(0x31AB0000 + ki)
                    )
                    run_case[num_cores, VERSION_HMX_I8_2STEP_OWN, H, D, OUT](
                        ctx, kvs[ki], b, UInt32(0x31AB0000 + ki)
                    )
                    comptime if H > 32:
                        run_case[num_cores, VERSION_HMX_HG1_I8_NOPF, H, D, OUT](
                            ctx, kvs[ki], b, UInt32(0x31AB0000 + ki)
                        )
                        run_case[
                            num_cores, VERSION_HMX_HG1_I8_NOHOIST, H, D, OUT
                        ](ctx, kvs[ki], b, UInt32(0x31AB0000 + ki))
                        run_case[
                            num_cores, VERSION_HMX_HG1_I8_NOALIGN, H, D, OUT
                        ](ctx, kvs[ki], b, UInt32(0x31AB0000 + ki))
                        run_case[
                            num_cores, VERSION_HMX_HG1_I8_2STEP, H, D, OUT
                        ](ctx, kvs[ki], b, UInt32(0x31AB0000 + ki))
                        run_case[
                            num_cores, VERSION_HMX_HG1_I8_2STEP_OWN, H, D, OUT
                        ](ctx, kvs[ki], b, UInt32(0x31AB0000 + ki))


def main() raises:
    print(
        (
            "== bench_fa_mla_decode: MLA absorbed decode per-device geometries,"
            " one layer, WARMUP="
        ),
        WARMUP,
        " OUTER=",
        OUTER,
        " REPS=",
        REPS,
        " ceiling=",
        CEILING_GBPS,
        " GB/s ==",
    )
    with DeviceContext.qaic() as ctx:
        comptime for gi in range(len(MLA_GEOMS)):
            comptime g = MLA_GEOMS[gi]
            run_geometry[DRAGONFLY_NUM_CORES, g.heads, g.row, g.out](
                ctx, String(g.model)
            )
