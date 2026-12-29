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
"""Checks in SASS that loads stay below the PDL wait (NVIDIA SM90+).

`wait_on_dependent_grids` issues `griddepcontrol.wait` from a function that is
not inlined, because `ptxas` moves `ld.global.nc` loads (`LDG.E.CONSTANT`)
above an inlined wait (`ACQBULK`) but not above a call. That is observed
`ptxas` behaviour, not a documented guarantee, so this test dumps the SASS of
PDL consumers and requires, in each kernel with a wait:

1. the wait is a `CALL` whose callee reaches `ACQBULK` before it returns, so
   calls `ptxas` inserts itself (the `tcgen05` guardrail traps) do not count;
2. no `LDG*.CONSTANT` of any width comes before that call.

Strict mode is for kernels that read data a predecessor grid writes. A plain
`LD.E` above the wait is not hoisted there by `ptxas`: the source puts it
there, and rule 2 does not see it. Strict mode keeps rule 1 and replaces
rule 2 with:

a. no instruction that can read global memory comes before the call (loads
   from the constant bank, shared memory and local memory are allowed);
b. the call is in the entry block, so that listing order is execution order:
   no branch, jump, barrier, exit, return or other call comes above it;
c. the call is not predicated, because every thread must reach the wait.

Only reads are checked: stores and reductions above the wait are out of scope.

The attention cases run strict mode on the SM100 dense attention kernel
`SM100MHA2Q`; the other strict cases use the small kernels defined below. The
classifiers and the strict check also have self-tests on hand-built listings
that need no GPU compile.

Which loads `ptxas` hoists depends on its version, so the SASS comes from the
runtime's own PTX compiler (the bundled `libNVPTX.so`, at the options the
runtime passes it) and the `nvdisasm` release that matches it, both from the
test's runfiles, rather than from `/usr/local/cuda` as `_to_sass` and the
`asm` dump form do. A missing tool or an empty dump fails the test. Nothing is
launched.
"""

from std.ffi import OwnedDLHandle
from std.os import abort, getenv
from std.path import Path
from std.subprocess import run
from std.tempfile import TemporaryDirectory
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from kv_cache.types import KVCacheStaticParams, PagedKVCacheCollection
from layout import Coord, Idx, coord, row_major
from layout.tma_async import _default_desc_shape
from linalg.grouped_matmul_sm100 import (
    blackwell_tma_umma_warp_specialized_kernel,
)
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import default_accelerator, get_gpu_target
from max.gpu.host.compile import _compile_code
from max.gpu.host.nvidia.tma import TensorMapSwizzle
from max.gpu.primitives.grid_controls import PDLLevel, wait_on_dependent_grids
from nn.attention.gpu.nvidia.common import (
    NonNullPointer,
    NullPointer,
    OptionalPointer,
    QTMATileFused,
    QTMATilePrefill,
)
from nn.attention.gpu.nvidia.mha_tile_scheduler import TransientScheduler
from nn.attention.gpu.nvidia.sm100.attention import FA4Config, MHA_PDL_LEVEL
from nn.attention.gpu.nvidia.sm100.kernel import SM100MHA2Q
from nn.attention.mha_mask import CausalMask
from nn.attention.mha_operand import KVCacheMHAOperand
from nn.attention.mha_utils import (
    DynamicInt,
    MHAPartitionScheme,
    NoPartition,
    SplitKPartition,
)

comptime ROW = 256


def consumer(
    table: ImmPointer[Int32, _],
    payload: ImmPointer[Float32, _],
    output: MutPointer[Float32, _],
):
    """Reads a table and the row it names through immutable pointers."""
    wait_on_dependent_grids()
    var slot = Int(table.unsafe_offset(Int(block_idx.x)).unsafe_load())
    var x = payload.unsafe_offset(slot * ROW + Int(thread_idx.x)).unsafe_load()
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    output.unsafe_offset(gid).unsafe_store(x)


def canary(
    table: ImmPointer[Int32, _],
    output: MutPointer[Int32, _],
):
    """Reads the table through an immutable pointer before the wait."""
    # The store keeps the load above the call: LLVM may sink an unused
    # immutable load below it.
    var slot = table.unsafe_offset(Int(block_idx.x)).unsafe_load()
    output.unsafe_offset(Int(block_idx.x)).unsafe_store(slot)
    wait_on_dependent_grids()
    output.unsafe_offset(Int(block_idx.x) + 1).unsafe_store(0)


def canary_plain(
    src: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    output: MutPointer[Int32, MutUnsafeUntrackedOrigin],
):
    """Reads global memory through a plain pointer before the wait."""
    var v = src.unsafe_offset(block_idx.x).unsafe_load()
    output.unsafe_offset(block_idx.x).unsafe_store(v)
    wait_on_dependent_grids()
    output.unsafe_offset(block_idx.x + 1).unsafe_store(0)


def canary_branch(
    count: Int32,
    output: MutPointer[Int32, MutUnsafeUntrackedOrigin],
):
    """Runs a loop with a data-dependent trip count before the wait."""
    # The loop has stores and no loads, so only the branch is above the wait.
    for i in range(Int(count)):
        output.unsafe_offset(i).unsafe_store(Int32(i))
    wait_on_dependent_grids()
    output.unsafe_offset(0).unsafe_store(0)


# The instantiation `grouped_matmul` launches for four BF16 experts of N=2880
# and K=512, as in `test_grouped_matmul`, but with PDL on: the parameters
# `_grouped_matmul_sm100_persistent` derives for that shape (one CTA per MMA,
# operands swapped, stage counts sized to the B200 shared memory). With PDL off
# it has the same kernel name and hash as that test's kernel.
comptime GG_TYPE = DType.bfloat16
comptime GG_EXPERTS = 4
comptime GG_N = 2880
comptime GG_K = 512
comptime GG_SWIZZLE = TensorMapSwizzle.SWIZZLE_128B
comptime GG_C_SWIZZLE = TensorMapSwizzle.SWIZZLE_32B
comptime GG_A_TILE = coord[128, 64]
comptime GG_B_TILE = coord[32, 64]
comptime GG_C_TILE = coord[32, 16]

comptime grouped_matmul_kernel = blackwell_tma_umma_warp_specialized_kernel[
    GG_TYPE,
    GG_TYPE,
    GG_TYPE,
    GG_N,
    GG_A_TILE,
    _default_desc_shape[GG_TYPE, GG_A_TILE, GG_SWIZZLE](),
    GG_B_TILE,
    _default_desc_shape[GG_TYPE, GG_B_TILE, GG_SWIZZLE](),
    GG_C_TILE,
    _default_desc_shape[GG_TYPE, GG_C_TILE, GG_C_SWIZZLE](),
    (128, 32, 64),
    (128, 32, 16),
    cluster_shape=(1, 1, 1),
    num_pipeline_stages=10,
    num_accum_pipeline_stages=16,
    output_tile_shape=coord[32, 128],
    a_swizzle=GG_SWIZZLE,
    b_swizzle=GG_SWIZZLE,
    c_swizzle=GG_C_SWIZZLE,
    cta_group=1,
    transpose_c=True,
    K_actual=GG_K,
    a_gmem_layout=type_of(row_major[GG_EXPERTS * GG_N, GG_K]()),
    b_gmem_layout=type_of(row_major(0, Idx[GG_K])),
    pdl_level=PDLLevel.ON,
]

# SM100 dense attention, as `mha_sm100_dispatch` (in
# nn/attention/gpu/nvidia/sm100/dispatch.mojo) instantiates it for a ragged
# paged cache: a causal mask, a dynamic maximum prompt length, and the same
# tile scheduler and Q tile types. The sink and the KV row offsets are absent
# unless a case says otherwise.
#
# TODO(KERN-3980): building this kernel from a host without an SM100 GPU is
# untested, so the attention cases print "skipped" there and check nothing.
# Run them on H100 hosts once that build is known to work.
#
# Not covered: the Layout-E (BM=64) tile, fused GQA groups that do not divide
# the tile, the f32-partials workspace, head depths other than 128, masks other
# than causal, pair-CTA, the depth-512 kernel and the MLA kernels.
comptime MHA_DEPTH = 128
comptime MHA_PAGE_SIZE = 128
comptime HOST_HAS_SM100 = default_accelerator()._is_sm_100x_or_newer()


def mha_config[
    kv_dtype: DType, num_q_heads: Int, group: Int
]() -> FA4Config[kv_dtype]:
    """The 2Q config the dispatcher starts from, before it picks a route."""
    return FA4Config[kv_dtype](
        num_q_heads=num_q_heads,
        group=group,
        qk_depth=MHA_DEPTH,
        ov_depth=MHA_DEPTH,
        swizzle_mode=TensorMapSwizzle.SWIZZLE_128B,
        page_size=MHA_PAGE_SIZE,
        is_mla=False,
    )


def _mha_kernel_ptx[
    q_tile_shape: Coord,
    q_desc_shape: Coord,
    kv_dtype: DType,
    out_dtype: DType,
    cfg: FA4Config[kv_dtype],
    PartitionType: MHAPartitionScheme,
    SinkType: OptionalPointer,
    KVRowOffsetsType: OptionalPointer,
]() raises -> String:
    """Compiles `SM100MHA2Q.kernel` for `cfg` and a Q tile to PTX."""
    comptime Cache = KVCacheMHAOperand[
        PagedKVCacheCollection[
            kv_dtype,
            KVCacheStaticParams(
                num_heads=cfg.num_kv_heads, head_size=cfg.qk_depth
            ),
            cfg.page_size,
            MutUnsafeUntrackedOrigin,
            ImmUnsafeUntrackedOrigin,
            ImmUnsafeUntrackedOrigin,
            MutUnsafeUntrackedOrigin,
        ].CacheType
    ]
    comptime Scheduler = TransientScheduler[
        UInt32(cfg.PairBM_eff()),
        UInt32(cfg.num_kv_heads if cfg.fuse_gqa else cfg.num_q_heads),
        flip_prompt_idx=True,
        pair_cta=cfg.pair_cta,
        splitk_partitions=UInt32(cfg.splitk_partitions),
    ]
    comptime Attention = SM100MHA2Q[
        q_tile_shape,
        q_desc_shape,
        Cache,
        out_dtype,
        CausalMask,
        Scheduler,
        cfg,
        NonNullPointer[.uint32],
        SinkType,
        KVRowOffsetsType,
        False,
        DynamicInt,
        PartitionType,
    ]
    comptime kernel = Attention.kernel
    return ptx[kernel, "sm_100a"]()


def mha_ptx[
    kv_dtype: DType,
    out_dtype: DType,
    cfg: FA4Config[kv_dtype],
    PartitionType: MHAPartitionScheme,
    SinkType: OptionalPointer = NullPointer[kv_dtype],
    KVRowOffsetsType: OptionalPointer = NullPointer[.uint32],
]() raises -> String:
    """Compiles `SM100MHA2Q.kernel` for `cfg` with the dispatcher's Q tile."""
    comptime assert cfg.supported(), cfg.description()
    comptime BM_per_mma = cfg.MMA_M // cfg.cta_group()
    comptime if cfg.fuse_gqa:
        comptime QTile = QTMATileFused[
            kv_dtype,
            cfg.swizzle_mode,
            BM=BM_per_mma,
            depth=cfg.qk_depth,
            group=cfg.group,
            decoding=False,
            fuse_gqa=True,
            num_qk_stages=cfg.num_qk_stages,
        ]
        return _mha_kernel_ptx[
            QTile.tile_shape,
            QTile.desc_shape,
            kv_dtype,
            out_dtype,
            cfg,
            PartitionType,
            SinkType,
            KVRowOffsetsType,
        ]()
    else:
        comptime QTile = QTMATilePrefill[
            kv_dtype,
            cfg.swizzle_mode,
            BM=BM_per_mma,
            depth=cfg.qk_depth,
            num_qk_stages=cfg.num_qk_stages,
        ]
        return _mha_kernel_ptx[
            QTile.tile_shape,
            QTile.desc_shape,
            kv_dtype,
            out_dtype,
            cfg,
            PartitionType,
            SinkType,
            KVRowOffsetsType,
        ]()


def ptx[
    func_type: TrivialRegisterPassable,
    //,
    func: func_type,
    arch: StaticString,
]() raises -> String:
    var asm = String(_compile_code[func, target=get_gpu_target[arch]()]().asm)
    assert_true("griddepcontrol.wait" in asm, "the PTX has no PDL wait")
    return asm^


def _runfile(env_var: StaticString, basename: StaticString) raises -> Path:
    """Returns the file named `basename` under the paths in `env_var`."""
    var paths = getenv(env_var)
    assert_true(paths.byte_length() > 0, String("$", env_var, " is not set"))
    var found = run(
        String("find -L ", paths, " -name ", basename, " -type f 2>/dev/null")
    )
    for line in found.split_lines():
        var path = Path(String(line))
        if path.is_file():
            return path^
    raise Error("no ", basename, " under $", env_var, ": ", paths)


def _sass(ptx: String) raises -> String:
    """Compiles PTX as the runtime does and disassembles it."""
    guard case .some(after_target) = ptx.split(".target").nth(1) else:
        raise Error("the PTX has no .target directive")
    guard case .some(target) = after_target.split().nth(0) else:
        raise Error("the PTX has an empty .target directive")
    var arch = String(target)
    var lib = OwnedDLHandle(_runfile("NVPTX_LIBRARY", "libNVPTX.so"))
    var handle = 0
    assert_equal(
        lib.call["nvPTXCompilerCreate", Int32](
            Pointer(to=handle), ptx.byte_length(), ptx.unsafe_ptr()
        ),
        0,
    )
    var gpu_name = String("--gpu-name=", arch)
    var opt_level = String("--opt-level=4")
    var opts: List[Int] = [
        Int(gpu_name.as_c_string_span().ptr()),
        Int(opt_level.as_c_string_span().ptr()),
    ]
    var status = lib.call["nvPTXCompilerCompile", Int32](
        handle, Int32(2), opts.unsafe_ptr()
    )
    _ = gpu_name^
    _ = opt_level^
    var size = 0
    if status != 0:
        _ = lib.call["nvPTXCompilerGetErrorLogSize", Int32](
            handle, Pointer(to=size)
        )
        var log = List[Byte](length=size + 1, fill=0)
        _ = lib.call["nvPTXCompilerGetErrorLog", Int32](
            handle, log.unsafe_ptr()
        )
        raise Error(
            "nvPTXCompiler failed (",
            status,
            "): ",
            StringSpan(unsafe_from_utf8=Span(log)[:size]),
        )
    _ = lib.call["nvPTXCompilerGetCompiledProgramSize", Int32](
        handle, Pointer(to=size)
    )
    var cubin = List[Byte](length=size, fill=0)
    _ = lib.call["nvPTXCompilerGetCompiledProgram", Int32](
        handle, cubin.unsafe_ptr()
    )
    _ = lib.call["nvPTXCompilerDestroy", Int32](Pointer(to=handle))
    _ = ptx

    var nvdisasm = _runfile("NVDISASM", "nvdisasm")
    var sass = String()
    with TemporaryDirectory() as tmp:
        var elf = Path(tmp) / "kernel.cubin"
        elf.write_bytes(cubin)
        sass = run(String(nvdisasm, " -ndf -c ", elf))
    assert_true(".text." in sass, String("empty SASS dump: ", sass))
    return sass^


@fieldwise_init
struct Kernel(Copyable, Movable):
    """One entry point's SASS, with the local labels of its callees."""

    var name: String
    var ops: List[String]
    # The instruction predicate, such as "@P0", or "" without one.
    var predicates: List[String]
    var offsets: List[String]
    var call_targets: List[String]
    var labels: Dict[String, Int]


def _kernels(sass: String) -> List[Kernel]:
    var kernels = List[Kernel]()
    for raw in sass.split_lines():
        var line = String(raw)
        if ".section" in line and ".text." in line:
            guard case .some(section) = line.split(".text.").nth(1) else:
                abort(t"no section name in: {line}")
            var name = String(section.split(",").nth(0).or_else(section))
            kernels.append(Kernel(name, [], [], [], [], {}))
            continue
        if len(kernels) == 0:
            continue
        ref kernel = kernels[len(kernels) - 1]
        if not line.startswith(" ") and line.endswith(":"):
            kernel.labels[String(line.removesuffix(":"))] = len(kernel.ops)
        elif "/*" in line and "*/" in line:
            var comment_end = line.find("*/").value()
            var comment = line[byte=:comment_end]
            var instruction = line[byte = comment_end + 2 :]
            var tokens = List(instruction.split())
            if len(tokens) == 0:
                continue
            var predicated = tokens[0].startswith("@")
            var op = String(tokens[1] if predicated else tokens[0])
            var target = String()
            if case .some(operands) = instruction.split("`(").nth(1):
                target = String(operands.split(")").nth(0).or_else(operands))
            kernel.ops.append(String(op.removesuffix(";").strip()))
            kernel.predicates.append(String(tokens[0]) if predicated else "")
            guard case .some(offset) = comment.split("/*").nth(1) else:
                abort(t"no instruction offset in: {line}")
            kernel.offsets.append(String(offset))
            kernel.call_targets.append(target)
    return kernels^


def _reaches_acqbulk(kernel: Kernel, label: String) -> Bool:
    if case .some(start) = kernel.labels.get(label):
        for i in range(start, len(kernel.ops)):
            if kernel.ops[i] == "ACQBULK":
                return True
            if kernel.ops[i].startswith("RET") or kernel.ops[i].startswith(
                "EXIT"
            ):
                return False
    return False


def _callee_reads(kernel: Kernel, label: String) -> String:
    """Returns the global reads in the callee at `label` above its ACQBULK."""
    var reads = String()
    if case .some(start) = kernel.labels.get(label):
        for i in range(start, len(kernel.ops)):
            if kernel.ops[i] == "ACQBULK":
                break
            if _is_global_read(kernel.ops[i]):
                reads += String(" 0x", kernel.offsets[i], " ", kernel.ops[i])
    return reads


def _root(op: String) -> String:
    """Returns the mnemonic without its modifiers: `LD.E` gives `LD`."""
    return String(op.split(".").nth(0).or_else(op))


def _is_global_read(op: String) -> Bool:
    """Whether `op` can read global memory.

    Any `LD*` or `ULD*` mnemonic counts except the constant-bank, shared,
    local and tensor-memory loads, so a load form that is not listed fails
    the check instead of passing it. `ATOM`, `ATOMG`, `UTMALDG` and `UBLKCP`
    also read global memory.
    """
    var root = _root(op)
    if (
        root == "LDC"
        or root == "LDCU"
        or root == "ULDC"
        or root == "LDS"
        or root == "LDSM"
        or root == "LDL"
        or root == "LDTM"
        or root == "LDGDEPBAR"
    ):
        return False
    return (
        root.startswith("LD")
        or root.startswith("ULD")
        or root == "ATOM"
        or root == "ATOMG"
        or root == "UTMALDG"
        or root == "UBLKCP"
    )


def _is_control_flow(op: String) -> Bool:
    """Whether `op` branches, synchronises, exits, returns or calls."""
    var root = _root(op)
    return (
        root == "BRA"
        or root == "BRX"
        or root == "BRXU"
        or root == "JMP"
        or root == "JMX"
        or root == "BSSY"
        or root == "BSYNC"
        or root == "BREAK"
        or root == "BAR"
        or root == "WARPSYNC"
        or root == "EXIT"
        or root == "RET"
        or root == "CALL"
    )


def _is_predicated(kernel: Kernel, i: Int) -> Bool:
    return kernel.predicates[i] != "" and kernel.predicates[i] != "@PT"


def _is_wait_call(kernel: Kernel, i: Int) -> Bool:
    return kernel.ops[i].startswith("CALL") and _reaches_acqbulk(
        kernel, kernel.call_targets[i]
    )


def check(kernel: Kernel, strict: Bool = False) -> Optional[String]:
    """Returns None without a wait, "" if the wait holds, else the failure.

    `strict` forbids every global read and every control-flow op above the
    wait call, instead of only `LDG*.CONSTANT` loads, and every global read
    in the wait call's callee above its ACQBULK. It also rejects a predicated
    wait call. A call that is not the wait call counts as control flow.
    """
    if "ACQBULK" not in kernel.ops:
        return None
    var loads = String()
    var control = String()
    for i in range(len(kernel.ops)):
        ref op = kernel.ops[i]
        if op == "ACQBULK":
            return String(
                "the wait is inline (ACQBULK at 0x",
                kernel.offsets[i],
                "), not a call; ",
                "global reads" if strict else "read-only loads",
                " above it:",
                loads if loads else " none",
            )
        if _is_wait_call(kernel, i):
            if loads:
                return String(
                    "global read" if strict else "read-only load",
                    " before the wait call at 0x",
                    kernel.offsets[i],
                    ":",
                    loads,
                )
            if control:
                return String(
                    "the wait call at 0x",
                    kernel.offsets[i],
                    " is not in the entry block; control flow above it:",
                    control,
                )
            if strict:
                var inner = _callee_reads(kernel, kernel.call_targets[i])
                if inner:
                    return String(
                        "global read inside the wait call at 0x",
                        kernel.offsets[i],
                        ", above ACQBULK:",
                        inner,
                    )
            if strict and _is_predicated(kernel, i):
                return String(
                    "the wait call at 0x",
                    kernel.offsets[i],
                    " is predicated (",
                    kernel.predicates[i],
                    ")",
                )
            return String()
        if strict:
            if _is_global_read(op):
                loads += String(" 0x", kernel.offsets[i], " ", op)
            elif _is_control_flow(op):
                control += String(" 0x", kernel.offsets[i], " ", op)
        elif op.startswith("LDG") and ".CONSTANT" in op:
            loads += String(" 0x", kernel.offsets[i], " ", op)
    return String("ACQBULK is reachable from no call")


def _describe(kernel: Kernel) -> String:
    """Summarizes the ops above the first wait call and counts wait calls."""
    var counts = Dict[String, Int]()
    var sites = 0
    var above = True
    for i in range(len(kernel.ops)):
        if _is_wait_call(kernel, i):
            sites += 1
            above = False
        elif above:
            var root = _root(kernel.ops[i])
            counts[root] = counts.get(root, 0) + 1
    var ops = String()
    for entry in counts.items():
        ops += String(" ", entry.key, "x", entry.value)
    return String("wait call sites: ", sites, "; ops above the first:", ops)


def gate(ptx: String, strict: Bool = False) raises -> String:
    """Returns the one kernel with a wait in `ptx`'s `check` result."""
    var results = List[String]()
    for kernel in _kernels(_sass(ptx)):
        if case .some(result) = check(kernel, strict):
            print(kernel.name, ":", result or "ok")
            if strict and result == "":
                print(kernel.name, ":", _describe(kernel))
            results.append(result)
    assert_equal(len(results), 1, "expected one kernel with a wait")
    return results[0]


def inline_wait(ptx: String) raises -> String:
    """Replaces every call to the wait function with the wait itself."""
    var functions = ptx.split(".func ")
    # The first piece is the text before any function.
    _ = next(functions)
    for piece in functions:
        if "griddepcontrol.wait;" in piece.split("}").nth(0).or_else(piece):
            var call = String(
                "call.uni ", piece.split("(").nth(0).or_else(piece), ", ();"
            )
            assert_true(call in ptx, "the wait function is never called")
            return ptx.replace(call, "griddepcontrol.wait;")
    raise Error("no function in the PTX issues griddepcontrol.wait")


def test_consumer_sm90() raises:
    assert_equal(gate(ptx[consumer, "sm_90a"]()), "")


def test_consumer_sm100() raises:
    assert_equal(gate(ptx[consumer, "sm_100a"]()), "")


def test_grouped_matmul_sm100() raises:
    assert_equal(gate(ptx[grouped_matmul_kernel, "sm_100a"]()), "")


def test_gate_rejects_an_inlined_wait() raises:
    var c = gate(inline_wait(ptx[consumer, "sm_100a"]()))
    assert_true(c.startswith("the wait is inline"), c)
    var g = gate(inline_wait(ptx[grouped_matmul_kernel, "sm_100a"]()))
    assert_true(g.startswith("the wait is inline"), g)


def test_gate_reports_a_readonly_load_above_the_call() raises:
    comptime for arch in ["sm_90a", "sm_100a"]:
        var r = gate(ptx[canary, arch]())
        assert_true(r.startswith("read-only load before the wait call"), r)


def test_strict_reports_a_plain_load_above_the_call() raises:
    var text = ptx[canary_plain, "sm_100a"]()
    # The `LDG*.CONSTANT` rule does not see a plain load.
    assert_equal(gate(text), "")
    var r = gate(text, strict=True)
    assert_true(r.startswith("global read before the wait call"), r)


def test_strict_reports_a_wait_below_a_branch() raises:
    var text = ptx[canary_branch, "sm_100a"]()
    assert_equal(gate(text), "")
    var r = gate(text, strict=True)
    assert_true(r.startswith("the wait call at"), r)
    assert_true("is not in the entry block" in r, r)


def test_strict_accepts_a_wait_first_kernel() raises:
    assert_equal(gate(ptx[consumer, "sm_100a"](), strict=True), "")


def test_strict_reports_an_inlined_wait() raises:
    var r = gate(inline_wait(ptx[consumer, "sm_100a"]()), strict=True)
    assert_true(r.startswith("the wait is inline"), r)


def _fake_sass(lines: List[String]) -> String:
    """Builds an `nvdisasm` listing of one kernel from instruction lines.

    A line that starts with "." is a label; any other line is an instruction.
    """
    var text = String('.section .text.fake,"ax",@progbits\n')
    var offset = 0
    for line in lines:
        if line.startswith("."):
            text += String(line, ":\n")
        else:
            text += String("        /*", offset, "*/  ", line, " ;\n")
            offset += 16
    return text^


def _strict(lines: List[String]) raises -> String:
    """Returns the strict `check` result for a hand-built listing."""
    var kernels = _kernels(_fake_sass(lines))
    assert_equal(len(kernels), 1)
    if case .some(result) = check(kernels[0], strict=True):
        return result
    raise Error("the listing has no wait")


def test_global_read_classifier() raises:
    var flagged: List[String] = [
        "LD.E",
        "LDG.E",
        "LDG.E.CONSTANT",
        "ATOM.E.ADD",
        "ATOMG",
        "LDGSTS.E",
        "UTMALDG.4D",
        "UBLKCP",
        "LDXYZ",
        "ULDXYZ",
    ]
    for op in flagged:
        assert_true(_is_global_read(op), String("not flagged: ", op))
    var allowed: List[String] = [
        "LDC",
        "LDC.64",
        "LDCU.64",
        "ULDC",
        "LDS",
        "LDSM.16.M88.4",
        "LDL",
        "LDTM",
        "LDGDEPBAR",
        "ATOMS",
        "REDUX",
    ]
    for op in allowed:
        assert_false(_is_global_read(op), String("flagged: ", op))


def test_control_flow_classifier() raises:
    var flagged: List[String] = [
        "BRA",
        "BRA.U",
        "BRX",
        "BRXU",
        "JMP",
        "JMX",
        "BSSY",
        "BSYNC",
        "BREAK",
        "BAR.SYNC.DEFER_BLOCKING",
        "WARPSYNC",
        "EXIT",
        "RET.REL.NODEC",
        "CALL.REL.NOINC",
    ]
    for op in flagged:
        assert_true(_is_control_flow(op), String("not flagged: ", op))
    var allowed: List[String] = [
        "MOV",
        "LDC",
        "IADD3",
        "VIADD",
        "ACQBULK",
        "PREEXIT",
        "MEMBAR.SC.GPU",
        "ERRBAR",
        "NOP",
    ]
    for op in allowed:
        assert_false(_is_control_flow(op), String("flagged: ", op))


def test_strict_accepts_constant_loads_above_a_wait_call() raises:
    assert_equal(
        _strict(
            [
                "LDC R1, c[0x0][0x28]",
                "MOV R2, 0x1",
                "CALL.REL.NOINC `(.L_wait)",
                "LD.E R3, desc[UR4][R2.64]",
                "EXIT",
                ".L_wait",
                "ACQBULK",
                "RET.REL.NODEC R4 `(.L_after)",
            ]
        ),
        "",
    )


def test_strict_reports_a_generic_load_above_the_wait_call() raises:
    var r = _strict(
        [
            "LDC R1, c[0x0][0x28]",
            "LD.E R3, desc[UR4][R2.64]",
            "CALL.REL.NOINC `(.L_wait)",
            "EXIT",
            ".L_wait",
            "ACQBULK",
            "RET.REL.NODEC R4 `(.L_after)",
        ]
    )
    assert_true(r.startswith("global read before the wait call"), r)
    assert_true("LD.E" in r, r)


def test_strict_reports_a_load_inside_the_wait_call() raises:
    var lines: List[String] = [
        "MOV R1, 0x1",
        "CALL.REL.NOINC `(.L_wait)",
        "EXIT",
        ".L_wait",
        "LD.E R3, desc[UR4][R2.64]",
        "ACQBULK",
        "RET.REL.NODEC R4 `(.L_after)",
    ]
    var r = _strict(lines)
    assert_true(r.startswith("global read inside the wait call"), r)
    assert_true("LD.E" in r, r)
    # A load below ACQBULK in the callee comes after the wait.
    lines[4] = "ACQBULK"
    lines[5] = "LD.E R3, desc[UR4][R2.64]"
    assert_equal(_strict(lines), "")


def test_strict_reports_a_call_above_the_wait_call() raises:
    # The helper reads global memory but is not the wait, and its body is
    # listed after the wait call, so only the call itself shows it.
    var r = _strict(
        [
            "MOV R1, 0x1",
            "CALL.REL.NOINC `(.L_helper)",
            "CALL.REL.NOINC `(.L_wait)",
            "EXIT",
            ".L_helper",
            "LD.E R3, desc[UR4][R2.64]",
            "RET.REL.NODEC R4 `(.L_after)",
            ".L_wait",
            "ACQBULK",
            "RET.REL.NODEC R4 `(.L_after)",
        ]
    )
    assert_true(r.startswith("the wait call at"), r)
    assert_true("is not in the entry block" in r, r)
    assert_true("CALL.REL.NOINC" in r, r)


def test_strict_reports_a_predicated_wait_call() raises:
    var lines: List[String] = [
        "MOV R1, 0x1",
        "@P0 CALL.REL.NOINC `(.L_wait)",
        "EXIT",
        ".L_wait",
        "ACQBULK",
        "RET.REL.NODEC R4 `(.L_after)",
    ]
    assert_equal(_kernels(_fake_sass(lines))[0].predicates[1], "@P0")
    var r = _strict(lines)
    assert_true(r.startswith("the wait call at"), r)
    assert_true("is predicated" in r, r)
    # `@PT` is the always-true predicate.
    lines[1] = "@PT CALL.REL.NOINC `(.L_wait)"
    assert_equal(_strict(lines), "")


def gate_mha[
    kv_dtype: DType,
    //,
    cfg: FA4Config[kv_dtype],
    PartitionType: MHAPartitionScheme,
    SinkType: OptionalPointer = NullPointer[kv_dtype],
    KVRowOffsetsType: OptionalPointer = NullPointer[.uint32],
]() raises:
    """Requires the wait of `SM100MHA2Q` for `cfg` to pass strict mode."""
    comptime if MHA_PDL_LEVEL == PDLLevel.OFF:
        print("skipped: MHA_PDL is off, the attention kernel has no wait")
    elif HOST_HAS_SM100:
        var text = mha_ptx[
            kv_dtype, .bfloat16, cfg, PartitionType, SinkType, KVRowOffsetsType
        ]()
        assert_equal(gate(text, strict=True), "")
    else:
        print("skipped: the host has no SM100 GPU")


# Each case asserts the config property that sets it apart, so a change to the
# config logic cannot silently turn it into a copy of another case. The
# `*_workspace`, `sink` and `kv_offsets` cases differ from their base case by a
# type argument instead. `2q_with_1q_switch` is the 2Q kernel with its
# in-kernel 1Q switch, `1q` a single-partition 1Q kernel, `*_cluster` a split-K
# kernel in a cluster of two, `*_workspace` a split-K kernel that writes
# partials to a workspace, `ws_*` the BM=32 packed-TMEM decode tile, and
# `no_gqa` a config with one query head per KV head, which takes the unfused Q
# tile.
#
# The `sink` and `kv_offsets` cases pass a non-null sink pointer and non-null
# KV row offsets, which the dispatcher builds as separate instantiations.
#
# fp8 has 16 query heads over one KV head. bf16 has 32 over 8.
comptime FP8_BASE = mha_config[.float8_e4m3fn, 16, 16]()
comptime BF16_BASE = mha_config[.bfloat16, 32, 4]()


def test_mha_fp8_2q_with_1q_switch() raises:
    comptime cfg = FP8_BASE
    comptime assert cfg.num_q == 2 and cfg.can_switch_to_1q()
    gate_mha[cfg, NoPartition[.float32]]()


def test_mha_fp8_1q() raises:
    comptime cfg = FP8_BASE.with_num_q(1)
    comptime assert cfg.num_q == 1 and cfg.cluster_size() == 1
    gate_mha[cfg, NoPartition[.float32]]()


def test_mha_fp8_1q_cluster() raises:
    comptime cfg = FP8_BASE.with_num_q(1).with_splitk(2)
    comptime assert cfg.num_q == 1 and cfg.cluster_size() == 2
    gate_mha[cfg, NoPartition[.float32]]()


def test_mha_fp8_1q_workspace() raises:
    comptime cfg = FP8_BASE.with_num_q(1)
    comptime assert cfg.num_q == 1 and cfg.cluster_size() == 1
    gate_mha[cfg, SplitKPartition[.float32]]()


def test_mha_fp8_ws_cluster() raises:
    comptime cfg = FP8_BASE.with_bm(32).with_splitk(2)
    comptime assert cfg.use_ws and cfg.cluster_size() == 2
    gate_mha[cfg, NoPartition[.float32]]()


def test_mha_fp8_ws_workspace() raises:
    comptime cfg = FP8_BASE.with_bm(32)
    comptime assert cfg.use_ws and cfg.cluster_size() == 1
    gate_mha[cfg, SplitKPartition[.float32]]()


def test_mha_bf16_2q_with_1q_switch() raises:
    comptime cfg = BF16_BASE
    comptime assert cfg.num_q == 2 and cfg.can_switch_to_1q()
    gate_mha[cfg, NoPartition[.float32]]()


def test_mha_bf16_1q() raises:
    comptime cfg = BF16_BASE.with_num_q(1)
    comptime assert cfg.num_q == 1 and cfg.cluster_size() == 1
    gate_mha[cfg, NoPartition[.float32]]()


def test_mha_bf16_1q_cluster() raises:
    comptime cfg = BF16_BASE.with_num_q(1).with_splitk(2)
    comptime assert cfg.num_q == 1 and cfg.cluster_size() == 2
    gate_mha[cfg, NoPartition[.float32]]()


def test_mha_bf16_1q_workspace() raises:
    comptime cfg = BF16_BASE.with_num_q(1)
    comptime assert cfg.num_q == 1 and cfg.cluster_size() == 1
    gate_mha[cfg, SplitKPartition[.float32]]()


def test_mha_bf16_ws_cluster() raises:
    comptime cfg = BF16_BASE.with_bm(32).with_splitk(2)
    comptime assert cfg.use_ws and cfg.cluster_size() == 2
    gate_mha[cfg, NoPartition[.float32]]()


def test_mha_bf16_ws_workspace() raises:
    comptime cfg = BF16_BASE.with_bm(32)
    comptime assert cfg.use_ws and cfg.cluster_size() == 1
    gate_mha[cfg, SplitKPartition[.float32]]()


def test_mha_bf16_no_gqa() raises:
    comptime cfg = mha_config[.bfloat16, 8, 1]()
    comptime assert not cfg.fuse_gqa
    gate_mha[cfg, NoPartition[.float32]]()


def test_mha_fp8_sink() raises:
    comptime cfg = FP8_BASE
    comptime assert cfg.num_q == 2 and cfg.can_switch_to_1q()
    gate_mha[
        cfg,
        NoPartition[.float32],
        SinkType=NonNullPointer[.float8_e4m3fn],
    ]()


def test_mha_fp8_kv_offsets() raises:
    comptime cfg = FP8_BASE.with_num_q(1)
    comptime assert cfg.num_q == 1 and cfg.cluster_size() == 1
    gate_mha[
        cfg,
        NoPartition[.float32],
        KVRowOffsetsType=NonNullPointer[.uint32],
    ]()


def test_mha_bf16_sink_and_kv_offsets() raises:
    comptime cfg = BF16_BASE
    comptime assert cfg.num_q == 2 and cfg.can_switch_to_1q()
    gate_mha[
        cfg,
        NoPartition[.float32],
        SinkType=NonNullPointer[.bfloat16],
        KVRowOffsetsType=NonNullPointer[.uint32],
    ]()


def main() raises:
    # TODO(MOCO-2556): Use automatic discovery when it can handle the kernels
    # defined in this module.
    var suite = TestSuite()
    suite.test[test_consumer_sm90]()
    suite.test[test_consumer_sm100]()
    suite.test[test_grouped_matmul_sm100]()
    suite.test[test_gate_rejects_an_inlined_wait]()
    suite.test[test_gate_reports_a_readonly_load_above_the_call]()
    suite.test[test_strict_reports_a_plain_load_above_the_call]()
    suite.test[test_strict_reports_a_wait_below_a_branch]()
    suite.test[test_strict_accepts_a_wait_first_kernel]()
    suite.test[test_strict_reports_an_inlined_wait]()
    suite.test[test_global_read_classifier]()
    suite.test[test_control_flow_classifier]()
    suite.test[test_strict_accepts_constant_loads_above_a_wait_call]()
    suite.test[test_strict_reports_a_generic_load_above_the_wait_call]()
    suite.test[test_strict_reports_a_load_inside_the_wait_call]()
    suite.test[test_strict_reports_a_call_above_the_wait_call]()
    suite.test[test_strict_reports_a_predicated_wait_call]()
    suite.test[test_mha_fp8_2q_with_1q_switch]()
    suite.test[test_mha_fp8_1q]()
    suite.test[test_mha_fp8_1q_cluster]()
    suite.test[test_mha_fp8_1q_workspace]()
    suite.test[test_mha_fp8_ws_cluster]()
    suite.test[test_mha_fp8_ws_workspace]()
    suite.test[test_mha_bf16_2q_with_1q_switch]()
    suite.test[test_mha_bf16_1q]()
    suite.test[test_mha_bf16_1q_cluster]()
    suite.test[test_mha_bf16_1q_workspace]()
    suite.test[test_mha_bf16_ws_cluster]()
    suite.test[test_mha_bf16_ws_workspace]()
    suite.test[test_mha_bf16_no_gqa]()
    suite.test[test_mha_fp8_sink]()
    suite.test[test_mha_fp8_kv_offsets]()
    suite.test[test_mha_bf16_sink_and_kv_offsets]()
    suite^.run()
