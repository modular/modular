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

from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)
from std.testing._ffi import CField, CStruct
from test_utils.cabi_check import (
    AbiConstant,
    AbiTypedef,
    AbiTypedefLike,
    _c_field_decl,
    _c_type_decl,
    assert_cabi_constant,
    assert_cabi_layout,
    _c_scalar_name,
    constant_checks,
    emit_cabi_checks_for,
    preamble,
    struct_checks,
    typedef_checks,
)


struct Probe:
    var alpha: Int32
    var beta: UInt8


struct ProbeArray:
    var octets: Array[UInt8, 4]


struct ProbeNested:
    var inner: Probe


struct ProbeWide:
    var seconds: Int64
    var flags: UInt64


@__annotation("unrelated")
@__annotation(CStruct(rename="probe_c"))
struct RenamedProbe:
    var alpha: Int32


struct ProbeNestedRenamed:
    var inner: RenamedProbe


@__annotation(CStruct(skip_fields=True))
struct OpaqueProbe:
    var alpha: Int32


struct FieldProbe:
    @__annotation(CField(rename="alpha", c_type="uintptr_t"))
    var words: Array[UInt32, 2]

    @__annotation("unrelated")
    @__annotation(CField(rename="beta"))
    var renamed: Int32

    @__annotation(CField(c_type="void *"))
    var gamma: UInt64

    @__annotation(CField(c_type=.array("__u64", 2)))
    var pad: Array[UInt64, 2]


def test_preamble() raises:
    var out = preamble(["<errno.h>", "<netinet/in.h>"])
    assert_true(out.startswith("// Generated ABI reference; do not edit."))
    assert_true("#include <errno.h>\n" in out)
    assert_true("#include <netinet/in.h>\n" in out)
    assert_true("#include <stddef.h>\n" in out)
    assert_true("#include <stdint.h>\n" in out)
    assert_true("#define MOJO_CHECK_CABI_LAYOUT(name, type)" in out)
    assert_true("#define MOJO_CHECK_CABI_FIELD(name, type, field)" in out)
    assert_true("#define MOJO_CHECK_CABI_FIELD_INT64(name, type, field)" in out)
    assert_true(
        "#define MOJO_CHECK_CABI_FIELD_UINT64(name, type, field)" in out
    )
    assert_true("#define MOJO_CHECK_CABI_FITS(value, type)" in out)
    assert_true("#define MOJO_CHECK_CABI_CONST(name, type)" in out)
    assert_true("#define MOJO_CHECK_CABI_SIGNEDNESS(type, is_signed)" in out)


def test_struct_checks() raises:
    assert_equal(
        struct_checks[Probe](),
        (
            "MOJO_CHECK_CABI_LAYOUT(Probe, struct Probe)\n"
            "MOJO_CHECK_CABI_FIELD(Probe, struct Probe, alpha)\n"
            "MOJO_CHECK_CABI_FIELD_TYPE(Probe, struct Probe, alpha, int32_t"
            " *ptr)\n"
            "MOJO_CHECK_CABI_FIELD(Probe, struct Probe, beta)"
        ),
    )


def test_struct_checks_array_field() raises:
    assert_equal(
        struct_checks[ProbeArray](),
        (
            "MOJO_CHECK_CABI_LAYOUT(ProbeArray, struct ProbeArray)\n"
            "MOJO_CHECK_CABI_FIELD(ProbeArray, struct ProbeArray, octets)"
        ),
    )


def test_struct_checks_nested_struct_field() raises:
    assert_equal(
        struct_checks[ProbeNested](),
        (
            "MOJO_CHECK_CABI_LAYOUT(ProbeNested, struct ProbeNested)\n"
            "MOJO_CHECK_CABI_FIELD(ProbeNested, struct ProbeNested, inner)\n"
            "MOJO_CHECK_CABI_FIELD_TYPE(ProbeNested, struct ProbeNested,"
            " inner, struct Probe *ptr)"
        ),
    )


def test_struct_checks_64_bit_fields() raises:
    assert_equal(
        struct_checks[ProbeWide](),
        (
            "MOJO_CHECK_CABI_LAYOUT(ProbeWide, struct ProbeWide)\n"
            "MOJO_CHECK_CABI_FIELD(ProbeWide, struct ProbeWide, seconds)\n"
            "MOJO_CHECK_CABI_FIELD_INT64(ProbeWide, struct ProbeWide,"
            " seconds)\n"
            "MOJO_CHECK_CABI_FIELD(ProbeWide, struct ProbeWide, flags)\n"
            "MOJO_CHECK_CABI_FIELD_UINT64(ProbeWide, struct ProbeWide, flags)"
        ),
    )


def test_struct_checks_rename() raises:
    assert_equal(
        struct_checks[RenamedProbe](),
        (
            "MOJO_CHECK_CABI_LAYOUT(probe_c, struct probe_c)\n"
            "MOJO_CHECK_CABI_FIELD(probe_c, struct probe_c, alpha)\n"
            "MOJO_CHECK_CABI_FIELD_TYPE(probe_c, struct probe_c, alpha,"
            " int32_t *ptr)"
        ),
    )


def test_struct_checks_nested_renamed_struct_field() raises:
    assert_equal(
        struct_checks[ProbeNestedRenamed](),
        (
            "MOJO_CHECK_CABI_LAYOUT(ProbeNestedRenamed, struct"
            " ProbeNestedRenamed)\n"
            "MOJO_CHECK_CABI_FIELD(ProbeNestedRenamed, struct"
            " ProbeNestedRenamed, inner)\n"
            "MOJO_CHECK_CABI_FIELD_TYPE(ProbeNestedRenamed, struct"
            " ProbeNestedRenamed, inner, struct probe_c *ptr)"
        ),
    )


def test_struct_checks_skip_fields() raises:
    assert_equal(
        struct_checks[OpaqueProbe](),
        "MOJO_CHECK_CABI_LAYOUT(OpaqueProbe, struct OpaqueProbe)",
    )


def test_struct_checks_cfield() raises:
    assert_equal(
        struct_checks[FieldProbe](),
        (
            "MOJO_CHECK_CABI_LAYOUT(FieldProbe, struct FieldProbe)\n"
            "MOJO_CHECK_CABI_FIELD(FieldProbe, struct FieldProbe, alpha)\n"
            "MOJO_CHECK_CABI_FIELD_TYPE(FieldProbe, struct FieldProbe, alpha,"
            " uintptr_t *ptr)\n"
            "MOJO_CHECK_CABI_FIELD(FieldProbe, struct FieldProbe, beta)\n"
            "MOJO_CHECK_CABI_FIELD_TYPE(FieldProbe, struct FieldProbe, beta,"
            " int32_t *ptr)\n"
            "MOJO_CHECK_CABI_FIELD(FieldProbe, struct FieldProbe, gamma)\n"
            "MOJO_CHECK_CABI_FIELD_TYPE(FieldProbe, struct FieldProbe, gamma,"
            " void * *ptr)\n"
            "MOJO_CHECK_CABI_FIELD(FieldProbe, struct FieldProbe, pad)\n"
            "MOJO_CHECK_CABI_FIELD_TYPE(FieldProbe, struct FieldProbe, pad,"
            " __u64 (*ptr)[2])"
        ),
    )


def test_c_type_decl() raises:
    # A string converts implicitly to the `.type` case.
    assert_equal(_c_type_decl("uint16_t"), "uint16_t *ptr")
    assert_equal(_c_type_decl("void *"), "void * *ptr")
    assert_equal(_c_type_decl(.array("__u64", 2)), "__u64 (*ptr)[2]")
    with assert_raises(contains="spells no C type"):
        _ = _c_type_decl(.default())


def test_c_scalar_name() raises:
    assert_equal(_c_scalar_name[Int8](), Optional[StaticString]("int8_t"))
    assert_equal(_c_scalar_name[UInt8](), Optional[StaticString]("uint8_t"))
    assert_equal(_c_scalar_name[Int16](), Optional[StaticString]("int16_t"))
    assert_equal(_c_scalar_name[UInt16](), Optional[StaticString]("uint16_t"))
    assert_equal(_c_scalar_name[Int32](), Optional[StaticString]("int32_t"))
    assert_equal(_c_scalar_name[UInt32](), Optional[StaticString]("uint32_t"))
    assert_equal(_c_scalar_name[Int64](), Optional[StaticString]("int64_t"))
    assert_equal(_c_scalar_name[UInt64](), Optional[StaticString]("uint64_t"))


def test_c_scalar_name_not_a_fixed_width_scalar() raises:
    assert_false(_c_scalar_name[String]())
    assert_false(_c_scalar_name[Array[UInt8, 4]]())
    assert_false(_c_scalar_name[SIMD[DType.uint8, 4]]())


def test_c_field_decl_scalar() raises:
    assert_equal(_c_field_decl[Int32](), Optional[String]("int32_t *ptr"))
    assert_equal(_c_field_decl[UInt16](), Optional[String]("uint16_t *ptr"))


def test_c_field_decl_array() raises:
    assert_equal(
        _c_field_decl[Array[UInt16, 16]](),
        Optional[String]("uint16_t (*ptr)[16]"),
    )


def test_c_field_decl_wide_array() raises:
    # A 64-bit array's implied check is the exact `<stdint.h>` element type,
    # unlike a 64-bit scalar's; a field spelled differently in C names its
    # type with `CField(c_type=)`.
    assert_equal(
        _c_field_decl[Array[UInt64, 2]](),
        Optional[String]("uint64_t (*ptr)[2]"),
    )


def test_c_field_decl_struct() raises:
    assert_equal(_c_field_decl[Probe](), Optional[String]("struct Probe *ptr"))


def test_c_field_decl_skips_bytes() raises:
    assert_false(_c_field_decl[Int8]())
    assert_false(_c_field_decl[UInt8]())
    assert_false(_c_field_decl[Array[Int8, 14]]())
    assert_false(_c_field_decl[Array[UInt8, 4]]())


def test_c_field_decl_array_of_non_scalar() raises:
    with assert_raises(contains="unsupported array type"):
        _ = _c_field_decl[Array[Probe, 2]]()


def test_c_field_decl_simd_vector() raises:
    with assert_raises(contains="unexpected SIMD type"):
        _ = _c_field_decl[SIMD[DType.uint8, 4]]()


def test_typedef_checks() raises:
    assert_equal(
        typedef_checks[AbiTypedef["probe_t", UInt16]](),
        "MOJO_CHECK_CABI_LAYOUT(probe_t, probe_t)\n"
        + "MOJO_CHECK_CABI_SIGNEDNESS(probe_t, 0)",
    )
    assert_equal(
        typedef_checks[AbiTypedef["probe_t", Int]](),
        "MOJO_CHECK_CABI_LAYOUT(probe_t, probe_t)\n"
        + "MOJO_CHECK_CABI_SIGNEDNESS(probe_t, 1)",
    )


def test_typedef_checks_multi_word_name() raises:
    assert_equal(
        typedef_checks[AbiTypedef["unsigned long long", UInt64]](),
        "MOJO_CHECK_CABI_LAYOUT(unsigned_long_long, unsigned long long)\n"
        + "MOJO_CHECK_CABI_SIGNEDNESS(unsigned long long, 0)",
    )


def test_typedef_checks_not_an_integer() raises:
    assert_equal(
        typedef_checks[AbiTypedef["double", Float64]](),
        "MOJO_CHECK_CABI_LAYOUT(double, double)",
    )
    assert_equal(
        typedef_checks[AbiTypedef["probe_t", Probe]](),
        "MOJO_CHECK_CABI_LAYOUT(probe_t, probe_t)",
    )


# The reporters come from the `abi_probe` suite's C reference.
def test_assert_cabi_layout_multi_word_name() raises:
    assert_cabi_layout[AbiTypedef["unsigned long long", UInt64]]()
    with assert_raises(contains="mojo_check_cabi_sizeof_unsigned_long_long"):
        assert_cabi_layout[AbiTypedef["unsigned long long", UInt32]]()


def test_constant_checks() raises:
    assert_equal(
        constant_checks(AbiConstant("EV_ADD", UInt16(1))),
        "MOJO_CHECK_CABI_CONST(EV_ADD, uint16_t)",
    )
    assert_equal(
        constant_checks(AbiConstant("EVFILT_READ", Int16(-1))),
        "MOJO_CHECK_CABI_CONST(EVFILT_READ, int16_t)",
    )


# The reporters come from the `abi_probe` suite's C reference.
def test_assert_cabi_constant() raises:
    assert_cabi_constant[AbiConstant("INT8_MIN", Int8.min)]()
    with assert_raises(contains="mojo_check_cabi_const_INT8_MIN"):
        assert_cabi_constant[AbiConstant("INT8_MIN", Int8(-127))]()


def test_emit_cabi_checks_for() raises:
    comptime Typedef = AbiTypedef["probe_t", UInt16]
    assert_equal(
        emit_cabi_checks_for(
            includes=["<errno.h>"],
            structs=TypeList.Of[Trait=AnyType, Probe](),
            typedefs=TypeList.Of[Trait=AbiTypedefLike, Typedef](),
            constants=[AbiConstant("EPERM", Int32(1))],
        ),
        preamble(["<errno.h>"])
        + "\n\n"
        + struct_checks[Probe]()
        + "\n\n"
        + typedef_checks[Typedef]()
        + "\n\n"
        + constant_checks(AbiConstant("EPERM", Int32(1))),
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
