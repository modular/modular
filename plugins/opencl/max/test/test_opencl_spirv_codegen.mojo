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
"""Compiles Mojo kernels to SPIR-V for the build's OpenCL target, with no
device.

Each kernel is checked at three stages: the optimized LLVM IR after the
compiler plugin's address-space pass (plugins/opencl/docs/
spirv-address-spaces.md), the SPIR-V assembly, and the SPIR-V binary. Each
binary is written to `$TEST_UNDECLARED_OUTPUTS_DIR/<kernel>.spv` for
`spirv-val`.
"""

from std.builtin.globals import global_constant
from std.compile import compile_info
from std.memory import unsafe_stack_allocation
from std.os import getenv
from std.sys.info import _accelerator_arch
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from std._gpu.host.info import TargetAccelerator
from max._plugin._overlay import TARGETS
from max.gpu import block_dim, block_idx, global_idx, thread_idx
from max.gpu.sync import barrier

# The target `--config=opencl-<dev>` selects, resolved the way `DeviceContext`
# resolves its default device.
comptime _TARGET = TargetAccelerator.FromArch[
    _accelerator_arch(), TARGETS
].target

comptime _F32Ptr = Pointer[Float32, MutUnsafeUntrackedOrigin]
comptime _I32Ptr = Pointer[Int32, MutUnsafeUntrackedOrigin]

comptime _TABLE: Array[Int32, 8] = [3, 1, 4, 1, 5, 9, 2, 6]


# ===-----------------------------------------------------------------------===#
# Emission
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _Emissions(Movable):
    var name: String
    var llvm: String
    var opt: String
    var asm: String


def _emit[
    func_type: TrivialRegisterPassable,
    //,
    func: func_type,
    kernel: StaticString,
]() raises -> _Emissions:
    var llvm = compile_info[func, emission_kind=.llvm, target=_TARGET]()
    var opt = compile_info[func, emission_kind=.llvm_opt, target=_TARGET]()
    var asm = compile_info[func, emission_kind=.asm, target=_TARGET]()
    var obj = compile_info[func, emission_kind=.object, target=_TARGET]()

    var bytes = obj.asm.as_bytes()
    assert_true(len(bytes) > 4, "empty SPIR-V object")
    # The SPIR-V magic number 0x07230203, little-endian.
    assert_equal(Int(bytes[0]), 0x03)
    assert_equal(Int(bytes[1]), 0x02)
    assert_equal(Int(bytes[2]), 0x23)
    assert_equal(Int(bytes[3]), 0x07)

    var outputs = getenv("TEST_UNDECLARED_OUTPUTS_DIR")
    if outputs:
        with open(String(outputs, "/", kernel, ".spv"), "w") as f:
            f.write_bytes(bytes)

    return _Emissions(
        name=String(opt.function_name),
        llvm=String(llvm.asm),
        opt=String(opt.asm),
        asm=String(asm.asm),
    )


# ===-----------------------------------------------------------------------===#
# Text helpers
# ===-----------------------------------------------------------------------===#


def _lines(text: String) -> List[String]:
    var out = List[String]()
    for line in text.split_lines():
        out.append(String(line))
    return out^


def _words(line: String) -> List[String]:
    var out = List[String]()
    for word in line.split():
        out.append(String(word))
    return out^


def _kernel_define(ir: String) raises -> String:
    for line in _lines(ir):
        if line.startswith("define ") and " spir_kernel " in line:
            return line
    raise Error("no `define spir_kernel` in:\n" + ir)


def _attribute_group_has(ir: String, line: String, attr: String) -> Bool:
    """Whether `line`'s trailing `#N` names an attribute group with `attr`."""
    guard case .some(hash) = line.rfind("#") else:
        return False
    var group = String(line[byte=hash:]).strip()
    for other in _lines(ir):
        if other.startswith(String("attributes ", group, " = {")):
            return attr in other
    return False


def _check_optimized_ir(e: _Emissions) raises:
    var opt = e.opt
    var define = _kernel_define(opt)
    assert_true(e.name in define, define)
    for space in ["addrspace(5)", "addrspace(7)", "addrspace(8)"]:
        assert_false(space in opt, String(space, " in:\n", opt))
    # Every pointer parameter of the kernel is CrossWorkgroup.
    assert_equal(define.count("ptr "), define.count("ptr addrspace(1)"))
    # The device arch is not an LLVM processor name, so the backend drops it.
    assert_false('"target-cpu"' in opt, "target-cpu attribute in llvm-opt")
    assert_false(
        '"target-features"' in opt, "target-features attribute in llvm-opt"
    )
    # Allocas stay in Function storage.
    for line in _lines(opt):
        if " = alloca " in line:
            assert_false("addrspace(" in line, line)


def _is_identifier(name: String) -> Bool:
    """Whether `name` is a C identifier: letters, digits and `_`, not starting
    with a digit."""
    var bytes = name.as_bytes()
    if len(bytes) == 0:
        return False
    var first = Int(bytes[0])
    if first >= ord("0") and first <= ord("9"):
        return False
    for b in bytes:
        var c = Int(b)
        if not (
            (c >= ord("a") and c <= ord("z"))
            or (c >= ord("A") and c <= ord("Z"))
            or (c >= ord("0") and c <= ord("9"))
            or c == ord("_")
        ):
            return False
    return True


def _entry_id(e: _Emissions) raises -> String:
    """Returns the result id of `OpEntryPoint Kernel %id "<linkage name>"`.

    The linkage name is what the host asks the driver for. The core compiler
    sanitizes it because this plugin's traits say the target is a GPU, and
    the Intel CPU runtime rejects a kernel name that is not an identifier
    (docs/spirv.md, "Kernel name generation").
    """
    assert_true(_is_identifier(e.name), String("linkage name: ", e.name))
    for line in _lines(e.asm):
        if "OpEntryPoint Kernel" in line and String('"', e.name, '"') in line:
            return _words(line)[2]
    raise Error(String("no OpEntryPoint Kernel for ", e.name, " in:\n", e.asm))


def _check_asm(e: _Emissions) raises:
    var lines = _lines(e.asm)
    var entry_id = _entry_id(e)

    # Map pointer type ids to their storage classes.
    var pointer_class = Dict[String, String]()
    for line in lines:
        var w = _words(line)
        if len(w) >= 4 and w[1] == "=" and w[2] == "OpTypePointer":
            pointer_class[w[0]] = w[3]

    var in_entry = False
    var checked = 0
    for line in lines:
        var w = _words(line)
        if len(w) >= 3 and w[0] == entry_id and w[2] == "OpFunction":
            in_entry = True
        elif in_entry and len(w) >= 4 and w[2] == "OpFunctionParameter":
            if w[3] in pointer_class:
                assert_equal(pointer_class[w[3]], "CrossWorkgroup", line)
                checked += 1
        elif in_entry and "OpLabel" in line:
            break
    assert_true(checked > 0, "no pointer OpFunctionParameter checked")


def _check_all(e: _Emissions) raises:
    print("kernel:", e.name)
    _check_optimized_ir(e)
    _check_asm(e)


# ===-----------------------------------------------------------------------===#
# Kernels
# ===-----------------------------------------------------------------------===#


def test_vadd() raises:
    def vadd(a: _F32Ptr, b: _F32Ptr, c: _F32Ptr, n: Int):
        var i = global_idx.x
        if i < n:
            c.unsafe_offset(i)[] = a.unsafe_offset(i)[] + b.unsafe_offset(i)[]

    var e = _emit[vadd, "vadd"]()
    _check_all(e)
    assert_equal(_kernel_define(e.opt).count("ptr addrspace(1)"), 3)
    for builtin in [
        "_Z12get_local_idj",
        "_Z12get_group_idj",
        "_Z14get_local_sizej",
    ]:
        assert_true(builtin in e.llvm, builtin)


def _check_barriers_convergent(ir: String) raises:
    var calls = 0
    var declared = False
    for line in _lines(ir):
        if "declare" in line and "@_Z7barrierj(" in line:
            declared = True
            assert_true(_attribute_group_has(ir, line, "convergent"), line)
        elif "call void @_Z7barrierj(" in line:
            calls += 1
            assert_true(_attribute_group_has(ir, line, "convergent"), line)
    assert_true(declared, "no _Z7barrierj declaration")
    assert_true(calls >= 2, String("expected 2 barrier calls, saw ", calls))


def _check_barrier_placement(e: _Emissions) raises:
    """Checks that the entry function has a barrier in a block reached only
    through a conditional branch outside any loop, and one inside a loop.

    Blocks are taken in layout order; a branch to an earlier block is a back
    edge, and the blocks between its target and its source form the loop.
    """
    var lines = _lines(e.asm)
    var labels = List[String]()
    var barrier_blocks = List[Int]()
    var conditional_targets = List[String]()
    var edges = List[Tuple[Int, String]]()
    var entry_id = _entry_id(e)
    var in_entry = False
    for line in lines:
        var w = _words(line)
        if len(w) >= 3 and w[2] == "OpFunction":
            in_entry = w[0] == entry_id
            continue
        if not in_entry:
            continue
        if "OpFunctionEnd" in line:
            break
        if len(w) >= 3 and w[2] == "OpLabel":
            labels.append(w[0])
        elif len(w) >= 1 and w[0] == "OpControlBarrier":
            barrier_blocks.append(len(labels) - 1)
        elif len(w) >= 2 and w[0] == "OpBranch":
            edges.append((len(labels) - 1, w[1]))
        elif len(w) >= 4 and w[0] == "OpBranchConditional":
            for t in [w[2], w[3]]:
                edges.append((len(labels) - 1, t))
                conditional_targets.append(t)

    var loops = List[Tuple[Int, Int]]()
    for edge in edges:
        for j in range(len(labels)):
            if labels[j] == edge[1] and j <= edge[0]:
                loops.append((j, edge[0]))

    var in_if = False
    var in_loop = False
    for block in barrier_blocks:
        var looped = False
        for loop in loops:
            if loop[0] <= block and block <= loop[1]:
                looped = True
        if looped:
            in_loop = True
        elif block > 0 and labels[block] in conditional_targets:
            in_if = True
    assert_true(len(barrier_blocks) >= 2, "expected two OpControlBarrier")
    assert_true(in_if, "no OpControlBarrier under a conditional branch")
    assert_true(in_loop, "no OpControlBarrier inside a loop")


def _check_barrier_operands(e: _Emissions) raises:
    """Checks that each `OpControlBarrier` is `barrier(3)`: execution and memory
    scope Workgroup (2), semantics SequentiallyConsistent | WorkgroupMemory |
    CrossWorkgroupMemory (0x10 | 0x100 | 0x200 = 784)."""
    var lines = _lines(e.asm)
    var constants = Dict[String, String]()
    for line in lines:
        var w = _words(line)
        if len(w) >= 5 and w[2] == "OpConstant":
            constants[w[0]] = w[4]
    var barriers = 0
    for line in lines:
        var w = _words(line)
        if len(w) >= 4 and w[0] == "OpControlBarrier":
            assert_equal(constants.get(w[1], ""), "2", line)
            assert_equal(constants.get(w[2], ""), "2", line)
            assert_equal(constants.get(w[3], ""), "784", line)
            barriers += 1
    assert_true(barriers >= 2, "expected two OpControlBarrier")


def test_block_sum() raises:
    def block_sum(inp: _F32Ptr, sums: _F32Ptr, n: Int):
        var smem = unsafe_stack_allocation[
            256, Float32, address_space=.shared
        ]()
        var t = thread_idx.x
        smem.unsafe_offset(t)[] = inp.unsafe_offset(global_idx.x)[]
        # `n` is a kernel argument, so the branch is uniform.
        if n > 0:
            barrier()
        var stride = block_dim.x // 2
        while stride > 0:
            if t < stride:
                smem.unsafe_offset(t)[] += smem.unsafe_offset(t + stride)[]
            barrier()
            stride //= 2
        if t == 0:
            sums.unsafe_offset(block_idx.x)[] = smem.unsafe_offset(0)[]

    var e = _emit[block_sum, "block_sum"]()
    _check_all(e)
    var shared = False
    for line in _lines(e.opt):
        if line.startswith("@") and "addrspace(3) global" in line:
            shared = True
    assert_true(shared, "no addrspace(3) global for the shared array")
    _check_barriers_convergent(e.llvm)
    _check_barriers_convergent(e.opt)
    _check_barrier_placement(e)
    _check_barrier_operands(e)


def test_table_read() raises:
    def table_read(dst: _I32Ptr, k: Int):
        # Checked indexing: under bazel's `-D ASSERT=all` its failure path
        # formats a message with `String`s, whose heap calls the address-space
        # pass turns into a trap (rule 8).
        dst.unsafe_offset(thread_idx.x)[] = global_constant[_TABLE]()[k & 7]

    var e = _emit[table_read, "table_read"]()
    _check_all(e)
    # The checked path reached the heap before the pass (rule 8) and traps
    # after it.
    assert_true("@free(" in e.llvm, "no heap call in the llvm emission")
    assert_false("@free(" in e.opt or "@malloc(" in e.opt, e.opt)
    var table = False
    for line in _lines(e.opt):
        if (
            line.startswith("@")
            and "addrspace(1) constant" in line
            and "i32 3, i32 1, i32 4, i32 1, i32 5, i32 9, i32 2, i32 6" in line
        ):
            table = True
    assert_true(table, "no addrspace(1) constant global for the table")


@inline(.never)
def _fill(p: _F32Ptr, n: Int):
    for i in range(n):
        p.unsafe_offset(i)[] = Float32(i)


def test_escaping_local() raises:
    def escaping_local(dst: _F32Ptr):
        var arr = unsafe_stack_allocation[8, Float32]()
        _fill(arr, 8)
        var s: Float32 = 0
        for i in range(8):
            s += arr.unsafe_offset(i)[]
        dst.unsafe_offset(thread_idx.x)[] = s

    var e = _emit[escaping_local, "escaping_local"]()
    _check_all(e)
    var allocas = 0
    for line in _lines(e.opt):
        if " = alloca " in line:
            allocas += 1
    assert_true(allocas > 0, "the escaping local lost its alloca")
    var helper = False
    for line in _lines(e.opt):
        if (
            line.startswith("define ")
            and " spir_kernel " not in line
            and "_fill" in line
        ):
            helper = True
            assert_true("ptr addrspace(4)" in line, line)
    assert_true(helper, "no out-of-line helper taking the local")


def _check_abort_lowering(e: _Emissions) raises:
    """Checks rule 9: the abort is a volatile store to the Generic null pointer
    followed by `unreachable`, in the optimized IR and in the SPIR-V."""
    assert_true(
        "store volatile i8 0, ptr addrspace(4) null" in e.opt,
        "no volatile null store in llvm-opt",
    )
    assert_false("@llvm.trap" in e.opt, "llvm.trap left in llvm-opt")

    var lines = _lines(e.asm)
    var generic_pointers = List[String]()
    for line in lines:
        var w = _words(line)
        if len(w) >= 4 and w[2] == "OpTypePointer" and w[3] == "Generic":
            generic_pointers.append(w[0])
    var nulls = List[String]()
    for line in lines:
        var w = _words(line)
        if (
            len(w) >= 4
            and w[2] == "OpConstantNull"
            and w[3] in generic_pointers
        ):
            nulls.append(w[0])
    var found = False
    for i in range(len(lines) - 1):
        var w = _words(lines[i])
        if len(w) >= 2 and w[0] == "OpStore" and w[1] in nulls:
            assert_true("OpUnreachable" in lines[i + 1], lines[i + 1])
            found = True
    assert_true(found, "no OpStore to a Generic OpConstantNull")


def test_assert_path() raises:
    def assert_path(p: _I32Ptr, n: Int):
        # Fails at run time when `n >= 0` and `p[0] == 7`; enabled by bazel's
        # `-D ASSERT=all`.
        debug_assert(n < 0 or p.unsafe_offset(0)[] != 7, "boom")
        p.unsafe_offset(1)[] = 1

    var e = _emit[assert_path, "assert_path"]()
    _check_all(e)
    _check_abort_lowering(e)


@fieldwise_init
struct _Pair(TrivialRegisterPassable):
    var s0: Float32
    var s1: Float32


@fieldwise_init
struct _Holder(TrivialRegisterPassable):
    var value: Int32
    var target: _I32Ptr


def _entry_param_types(e: _Emissions) raises -> List[String]:
    var lines = _lines(e.asm)
    var entry_id = _entry_id(e)
    var out = List[String]()
    var in_entry = False
    for line in lines:
        var w = _words(line)
        if len(w) >= 3 and w[0] == entry_id and w[2] == "OpFunction":
            in_entry = True
        elif in_entry and len(w) >= 4 and w[2] == "OpFunctionParameter":
            out.append(w[3])
        elif in_entry and "OpLabel" in line:
            break
    return out^


def test_struct_args() raises:
    def struct_args(pair: _Pair, holder: _Holder, dst: _F32Ptr):
        if global_idx.x != 0:
            return
        dst.unsafe_offset(0)[] = pair.s0
        dst.unsafe_offset(1)[] = pair.s1
        holder.target.unsafe_offset(0)[] = holder.value

    var e = _emit[struct_args, "struct_args"]()
    _check_all(e)
    # The struct holding a pointer keeps it CrossWorkgroup in the signature.
    var define = _kernel_define(e.opt)
    assert_true("{ float, float }" in define, define)
    assert_true("{ i32, ptr addrspace(1) }" in define, define)

    # Both structs are `OpTypeStruct` parameters passed by value.
    var types = Dict[String, List[String]]()
    for line in _lines(e.asm):
        var w = _words(line)
        if len(w) >= 3 and w[1] == "=" and w[2].startswith("OpType"):
            types[w[0]] = w.copy()
    var params = _entry_param_types(e)
    assert_equal(len(params), 3)
    var pair = types[params[0]].copy()
    assert_equal(pair[2], "OpTypeStruct")
    assert_equal(len(pair), 5)
    for i in range(3, 5):
        assert_equal(types[pair[i]][2], "OpTypeFloat")
        assert_equal(types[pair[i]][3], "32")
    var holder = types[params[1]].copy()
    assert_equal(holder[2], "OpTypeStruct")
    assert_equal(len(holder), 5)
    assert_equal(types[holder[3]][2], "OpTypeInt")
    assert_equal(types[holder[3]][3], "32")
    assert_equal(types[holder[4]][2], "OpTypePointer")
    assert_equal(types[holder[4]][3], "CrossWorkgroup")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
