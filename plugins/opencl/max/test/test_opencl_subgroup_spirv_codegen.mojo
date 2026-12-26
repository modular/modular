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
"""Compiles the sub-group vector add to SPIR-V for the B580, with no device,
and checks the module carries the sub-group instructions and the comptime
sub-group size.

The kernel is the one in `opencl_subgroup_vector_add.mojo`. Only core SPIR-V
is expected: `OpGroupBroadcast` (capability `Groups`), the sub-group built-in
variables, and `OpExecutionMode SubgroupSize W` (capability
`SubgroupDispatch`), with no vendor `OpExtension`. Each binary is written to
`$TEST_UNDECLARED_OUTPUTS_DIR/<kernel>.spv` for `spirv-val`. See
plugins/opencl/docs/subgroups.md.
"""

from std.compile import compile_info
from std.ffi import external_call
from std.os import getenv
from std.sys.info import _accelerator_arch
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from std._gpu.host.info import TargetAccelerator
from max._plugin._overlay import TARGETS
from max.gpu import block_dim, block_idx, global_idx

comptime _TARGET = TargetAccelerator.FromArch[
    _accelerator_arch(), TARGETS
].target

comptime _F32Ptr = Pointer[Float32, MutUnsafeUntrackedOrigin]
comptime _I32Ptr = Pointer[Int32, MutUnsafeUntrackedOrigin]

comptime _BROADCAST = "_Z19sub_group_broadcastjj"

# SPIR-V Scope enumerant for a sub-group.
comptime _SCOPE_SUBGROUP = "3"


# ===-----------------------------------------------------------------------===#
# Kernels
# ===-----------------------------------------------------------------------===#


@always_inline
def _sub_group_local_id() -> UInt32:
    return external_call["_Z22get_sub_group_local_idv", UInt32]()


@always_inline
def _sub_group_id() -> UInt32:
    return external_call["_Z16get_sub_group_idv", UInt32]()


@always_inline
def _sub_group_size() -> UInt32:
    return external_call["_Z18get_sub_group_sizev", UInt32]()


@always_inline
def _sub_group_broadcast(value: UInt32, lane: UInt32) -> UInt32:
    return external_call[_BROADCAST, UInt32](value, lane)


# Same kernel as `opencl_subgroup_vector_add.mojo`.
@__llvm_metadata(`llvm.intel_reqd_sub_group_size`=SIMDLength(W))
def subgroup_vadd[
    W: Int
](a: _F32Ptr, b: _F32Ptr, c: _F32Ptr, n_vecs: Int32, sizes: _I32Ptr):
    comptime Vec = SIMD[DType.float32, W]
    var lane = Int(_sub_group_local_id())
    var v = _sub_group_broadcast(
        UInt32(block_idx.x * (block_dim.x // W)) + _sub_group_id(), 0
    )
    if Int(v) < Int(n_vecs):
        var x = (
            a.unsafe_bitcast[Vec]().unsafe_offset(v).unsafe_bitcast[Float32]()
        )
        var y = (
            b.unsafe_bitcast[Vec]().unsafe_offset(v).unsafe_bitcast[Float32]()
        )
        var z = (
            c.unsafe_bitcast[Vec]().unsafe_offset(v).unsafe_bitcast[Float32]()
        )
        z.unsafe_offset(lane)[] = (
            x.unsafe_offset(lane)[] + y.unsafe_offset(lane)[]
        )
        if lane == 0:
            sizes.unsafe_offset(v)[] = Int32(_sub_group_size())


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


def _attribute_group_has(ir: String, line: String, attr: String) -> Bool:
    """Whether `line`'s trailing `#N` names an attribute group with `attr`."""
    guard case .some(hash) = line.rfind("#") else:
        return False
    var group = String(line[byte=hash:]).strip()
    for other in _lines(ir):
        if other.startswith(String("attributes ", group, " = {")):
            return attr in other
    return False


def _entry_id(e: _Emissions) raises -> String:
    """Returns the result id of `OpEntryPoint Kernel %id "<linkage name>"`."""
    for line in _lines(e.asm):
        if "OpEntryPoint Kernel" in line and String('"', e.name, '"') in line:
            return _words(line)[2]
    raise Error(String("no OpEntryPoint Kernel for ", e.name, " in:\n", e.asm))


def _constants(asm: String) -> Dict[String, String]:
    """Maps each `OpConstant` result id to its literal value, and each
    `OpConstantNull` of a scalar to "0", which is how the backend writes a
    zero."""
    var out = Dict[String, String]()
    for line in _lines(asm):
        var w = _words(line)
        if len(w) >= 5 and w[2] == "OpConstant":
            out[w[0]] = w[4]
        elif len(w) >= 4 and w[2] == "OpConstantNull":
            out[w[0]] = "0"
    return out^


def _defining_lines(asm: String, ids: List[String]) -> String:
    """Returns the lines that define any of `ids`, for failure messages."""
    var out = String()
    for line in _lines(asm):
        var w = _words(line)
        if len(w) >= 2 and w[1] == "=" and w[0] in ids:
            out += line + "\n"
    return out^


def _has_line(asm: String, first: String, second: String) -> Bool:
    """Whether some line's first two words are `first` and `second`."""
    for line in _lines(asm):
        var w = _words(line)
        if len(w) >= 2 and w[0] == first and w[1] == second:
            return True
    return False


# ===-----------------------------------------------------------------------===#
# Checks
# ===-----------------------------------------------------------------------===#


def _check_capabilities(e: _Emissions) raises:
    for capability in ["Groups", "SubgroupDispatch"]:
        assert_true(
            _has_line(e.asm, "OpCapability", capability),
            String("no OpCapability ", capability, " in:\n", e.asm),
        )


def _check_subgroup_size[W: Int](e: _Emissions) raises:
    """Checks the entry point's `SubgroupSize` execution mode equals `W`."""
    var entry_id = _entry_id(e)
    var found = 0
    for line in _lines(e.asm):
        var w = _words(line)
        if len(w) >= 4 and w[0] == "OpExecutionMode" and w[2] == "SubgroupSize":
            assert_equal(w[1], entry_id, line)
            assert_equal(w[3], String(W), line)
            found += 1
    assert_equal(found, 1, String("OpExecutionMode SubgroupSize in:\n", e.asm))


def _check_broadcast(e: _Emissions) raises:
    """Checks `OpGroupBroadcast` has Subgroup scope and reads lane 0.

    The operands are `%result = OpGroupBroadcast %type %scope %value %lane`.
    """
    var constants = _constants(e.asm)
    var broadcasts = 0
    for line in _lines(e.asm):
        var w = _words(line)
        if len(w) >= 7 and w[2] == "OpGroupBroadcast":
            var context = String(line, "\n", _defining_lines(e.asm, w))
            assert_equal(constants.get(w[4], ""), _SCOPE_SUBGROUP, context)
            assert_equal(constants.get(w[6], ""), "0", context)
            broadcasts += 1
    assert_equal(broadcasts, 1, String("OpGroupBroadcast in:\n", e.asm))


def _check_builtins(e: _Emissions) raises:
    for builtin in ["SubgroupLocalInvocationId", "SubgroupId", "SubgroupSize"]:
        var found = False
        for line in _lines(e.asm):
            var w = _words(line)
            if (
                len(w) >= 4
                and w[0] == "OpDecorate"
                and w[2] == "BuiltIn"
                and w[3] == builtin
            ):
                found = True
        assert_true(found, String("no BuiltIn ", builtin, " in:\n", e.asm))


def _check_no_vendor_extension(e: _Emissions) raises:
    for line in _lines(e.asm):
        if "OpExtension" in line:
            assert_false("ubgroup" in line, line)
            assert_false("INTEL" in line, line)


def _check_reqd_sub_group_size[W: Int](ir: String) raises:
    """Checks the kernel's `!intel_reqd_sub_group_size !N` is `!N = !{i32 W}`.
    """
    var key = String("!intel_reqd_sub_group_size ")
    var node = String()
    for line in _lines(ir):
        if line.startswith("define ") and " spir_kernel " in line:
            guard case .some(at) = line.find(key) else:
                raise Error(String("no ", key, "on ", line))
            node = String(
                _words(String(line[byte = at + key.byte_length() :]))[0]
            )
    assert_true(node.byte_length() > 0, "no spir_kernel define")
    var expected = String(node, " = !{i32 ", W, "}")
    assert_true(expected in ir, String("no `", expected, "` in:\n", ir))


def _check_broadcast_convergent(ir: String) raises:
    var calls = 0
    var declared = False
    for line in _lines(ir):
        if "declare" in line and String("@", _BROADCAST, "(") in line:
            declared = True
            assert_true(_attribute_group_has(ir, line, "convergent"), line)
        elif "call " in line and String("@", _BROADCAST, "(") in line:
            calls += 1
            assert_true(_attribute_group_has(ir, line, "convergent"), line)
    assert_true(declared, String("no ", _BROADCAST, " declaration"))
    assert_equal(calls, 1, String(_BROADCAST, " calls"))


def _check_subgroup_kernel[W: Int, kernel: StaticString]() raises:
    var e = _emit[subgroup_vadd[W], kernel]()
    print("kernel:", e.name, "W =", W)
    _check_capabilities(e)
    _check_subgroup_size[W](e)
    _check_broadcast(e)
    _check_builtins(e)
    _check_no_vendor_extension(e)
    _check_reqd_sub_group_size[W](e.opt)
    _check_broadcast_convergent(e.llvm)
    _check_broadcast_convergent(e.opt)


# ===-----------------------------------------------------------------------===#
# Tests
# ===-----------------------------------------------------------------------===#


def test_subgroup_vadd_w32() raises:
    _check_subgroup_kernel[32, "subgroup_vadd_w32"]()


def test_subgroup_vadd_w16() raises:
    _check_subgroup_kernel[16, "subgroup_vadd_w16"]()


def test_plain_vadd_has_no_subgroup_ops() raises:
    """Negative control: a kernel with no sub-group code gets none of it."""

    def vadd(a: _F32Ptr, b: _F32Ptr, c: _F32Ptr, n: Int32):
        var i = global_idx.x
        if i < Int(n):
            c.unsafe_offset(i)[] = a.unsafe_offset(i)[] + b.unsafe_offset(i)[]

    var e = _emit[vadd, "vadd"]()
    assert_false(_has_line(e.asm, "OpCapability", "SubgroupDispatch"), e.asm)
    for line in _lines(e.asm):
        var w = _words(line)
        assert_false(
            len(w) >= 3
            and w[0] == "OpExecutionMode"
            and w[2] == "SubgroupSize",
            line,
        )
        assert_false(len(w) >= 3 and w[2] == "OpGroupBroadcast", line)
    assert_false("intel_reqd_sub_group_size" in e.opt, e.opt)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
