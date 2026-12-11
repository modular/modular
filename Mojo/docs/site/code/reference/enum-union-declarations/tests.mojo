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
# tests.mojo
# Tests for enum-union-declarations.mdx claims and examples.
#
# Page claims, and where each is verified:
#   1. A value holds one case (enum) or one case and its payload (union);
#      both print as `Type.case` when Writable.
#      -> test_intro
#   2. An enum is 1 byte up to 256 cases and 2 bytes from 257; a union is
#      at least its largest payload plus a tag.
#      -> test_storage_size
#   3. The stdlib IOErrorKind is an open enum; IpAddr is a union.
#      -> test_stdlib_types
#   4. Two union cases can share a payload type and still differ.
#      -> test_variant_contrast
#   5. Case docstrings, type docstrings, @staticmethod, comptime values,
#      type aliases, and parametric members work in both bodies.
#      -> test_body_members
#   6. Enum and union initializers assign a case to `self`, including
#      @implicit ones.
#      -> test_initializers
#   7. A hand-written method replaces a synthesized default (enum __eq__
#      and write_to, union __eq__).
#      -> test_replace_default
#   8. A union can declare a copy constructor (with Copyable), a move
#      constructor, and __deinit__.
#      -> test_union_lifecycle
#   9. Qualified and contextual case names; union constructors; a case
#      constructor is a function value.
#      -> test_case_values, test_constructor_as_function_value
#  10. Enum cases and union values work as compile-time parameters.
#      -> test_parameter_dispatch
#  11. match, |, case _, if case, guard case, comptime match.
#      -> test_match_forms, test_if_and_guard_case, test_comptime_match
#  12. Union subpatterns: plain, ref, var, _, literals, guards.
#      -> test_binding_conventions, test_subpatterns_and_guards
#  13. Assigning a case replaces the value, including through `mut self`.
#      -> test_replace_case
#  14. Every enum conforms to Copyable, ImplicitlyCopyable, Equatable,
#      Hashable, RegisterPassable, and TrivialRegisterPassable; Writable
#      isn't automatic; a hand-written __lt__ orders cases.
#      -> test_enum_conformances
#  15. A union without a conformance list is Movable and Deinitable only;
#      declared traits get default implementations.
#      -> test_union_conformances
#  16. A generic union can conform conditionally with `where`.
#      -> test_conditional_conformance
#  17. Union copy, move, and destroy are bitwise when they are for every
#      payload.
#      -> test_bitwise_lifecycle
#  18. A union conforms to a trait, so trait-bound code accepts mixed
#      cases.
#      -> test_unions_and_traits
#
# Skip: rejected forms in the Restrictions section and the exhaustiveness
#       warning (each is constructed to fail or warn): enum payload, union
#       case without parentheses, duplicate case, labeled payload, `var`
#       field, trait as payload, @fieldwise_init on an enum, enum
#       copy/move constructor and __deinit__ (members table), pattern
#       without parentheses, wrong element count, undeclared
#       __eq__/copy/__lt__, enum or union inside a struct or function,
#       type declared inside an enum or union, and a `match` that misses
#       a case.
from std.hash import hash
from std.io import IOErrorKind
from std.iter import map
from std.net import IpAddr, Ipv4Addr, Ipv6Addr
from std.sys import size_of
from std.testing import assert_equal, assert_false, assert_true
from std.traits import (
    is_trivially_copyable,
    is_trivially_deinitable,
    is_trivially_movable,
)


# --- Intro ---


__enum Transport(Writable):
    case tcp
    case udp


__union Frame_1(Writable):
    case data(List[Byte])
    case ack(Int)
    case close(String)


def test_intro() raises:
    var transport: Transport = .tcp
    var frame: Frame_1 = .ack(42)
    assert_equal(String(transport), "Transport.tcp")
    assert_equal(String(frame), "Frame_1.ack(42)")


# --- When to use ---


def kind_label(kind: IOErrorKind) -> String:
    match kind:
        case .not_found:
            return "missing"
        case .permission_denied:
            return "denied"
        case _:
            return "other"


def is_v4(address: IpAddr) -> Bool:
    match address:
        case .v4(_):
            return True
        case .v6(_):
            return False


def test_stdlib_types() raises:
    assert_equal(kind_label(.not_found), "missing")
    assert_equal(kind_label(.timed_out), "other")
    var loopback: IpAddr = .v4(Ipv4Addr(127, 0, 0, 1))
    assert_true(is_v4(loopback))
    assert_equal(String(loopback), "127.0.0.1")
    assert_false(loopback == IpAddr.v6(Ipv6Addr(bits=1)))


__union Symbol(Equatable):
    case identifier(String)
    case keyword(String)


def test_variant_contrast() raises:
    var name: Symbol = .identifier("def")
    var word: Symbol = .keyword("def")
    assert_false(name == word)


# --- Declare cases and body members ---


__enum Whence:
    case start
    case current
    case end


__enum Precision:
    """Floating-point precision."""

    case single
    """32-bit floating point."""
    case double
    """64-bit floating point."""

    def __init__(out self, bits: Int):
        if bits <= 32:
            self = .single
        else:
            self = .double


__enum HttpMethod(Writable):
    case get
    case post
    case put
    case delete

    comptime default = HttpMethod.get

    def is_idempotent(self) -> Bool:
        return self != .post

    def has_body(self) -> Bool:
        match self:
            case .post | .put:
                return True
            case _:
                return False


__enum Mode(Writable):
    case read
    case write

    comptime Code = UInt8
    comptime doubled[n: Int] = n * 2

    @staticmethod
    def parse(text: String) -> Self:
        if text == "w":
            return .write
        return .read

    @implicit
    def __init__(out self, writable: Bool):
        if writable:
            self = .write
        else:
            self = .read

    def write_to(self, mut writer: Some[Writer]):
        match self:
            case .read:
                writer.write("r")
            case .write:
                writer.write("w")


__enum Color:
    case red
    case crimson
    case blue

    def __eq__(self, other: Self) -> Bool:
        match (self, other):
            case (.red | .crimson, .red | .crimson):
                return True
            case (.blue, .blue):
                return True
            case _:
                return False


__union Packet(Copyable, Writable):
    """A network packet."""

    case ping()
    """A liveness check."""
    case data(Int)
    """A data packet with its length."""

    comptime Length = Int
    comptime tripled[n: Int] = n * 3

    @staticmethod
    def empty() -> Self:
        return .ping()

    def __init__(out self, *, copy: Self):
        match copy:
            case .ping():
                self = .ping()
            case .data(n):
                self = .data(n + 1000)

    def __init__(out self, *, deinit move: Self):
        match move:
            case .ping():
                self = .ping()
            case .data(n):
                self = .data(n + 1)


def take_mode(mode: Mode) -> String:
    return String(mode)


def test_body_members() raises:
    assert_true(HttpMethod.default == .get)
    assert_true(HttpMethod.delete.is_idempotent())
    assert_false(HttpMethod.post.is_idempotent())
    assert_true(HttpMethod.put.has_body())
    assert_false(HttpMethod.get.has_body())
    var code: Mode.Code = 3
    assert_equal(code, 3)
    assert_equal(Mode.doubled[4], 8)
    assert_true(Mode.parse("w") == .write)
    assert_true(Mode.parse("x") == .read)
    var length: Packet.Length = 1
    assert_equal(length, 1)
    assert_equal(Packet.tripled[2], 6)
    assert_equal(String(Packet.empty()), "Packet.ping()")


__union Extent(ImplicitlyCopyable):
    case empty()
    case square(Int)
    case rect(Int, Int)

    @implicit
    def __init__(out self, side: Int):
        self = .square(side)

    def area(self) -> Int:
        match self:
            case .empty():
                return 0
            case .square(side):
                return side * side
            case .rect(width, height):
                return width * height


def test_initializers() raises:
    var extents: List[Extent] = [Extent.empty(), Extent.rect(2, 3), 4]
    assert_equal(extents[0].area(), 0)
    assert_equal(extents[1].area(), 6)
    assert_equal(extents[2].area(), 16)
    assert_true(Precision(64) == .double)
    assert_true(Precision(16) == .single)
    var mode: Mode = True
    assert_true(mode == .write)
    assert_equal(take_mode(False), "r")


__union CaseInsensitive(Equatable, ImplicitlyCopyable):
    case name(String)

    def __eq__(self, other: Self) -> Bool:
        match (self, other):
            case (.name(left), .name(right)):
                return left.lower() == right.lower()


def test_replace_default() raises:
    assert_true(CaseInsensitive.name("Ada") == .name("ADA"))
    assert_false(CaseInsensitive.name("Ada") == .name("Bea"))
    assert_true(Color.red == Color.crimson)
    assert_false(Color.red == Color.blue)
    assert_equal(String(Mode.write), "w")


def test_union_lifecycle() raises:
    var original: Packet = .data(5)
    var copied = original.copy()
    var moved = copied^
    assert_equal(String(original), "Packet.data(5)")
    assert_equal(String(moved), "Packet.data(1006)")


# --- Refer to cases and construct values ---


__union Token(Copyable, Equatable, Writable):
    case eof()
    case identifier(String)
    case keyword(String)
    case integer(Int)
    case span(Int, Int)


def describe_token(token: Token) -> String:
    match token:
        case .eof():
            return "end of input"
        case .identifier(name) | .keyword(name):
            return String("word ", name)
        case .integer(value):
            return String("integer ", value)
        case .span(start, end):
            return String("bytes ", start, " to ", end)


__union Command(ImplicitlyCopyable, Writable):
    case move(Int, Int)
    case resize(Int, Int)
    case quit()


def test_case_values() raises:
    var qualified = HttpMethod.post
    var contextual: HttpMethod = .post
    assert_true(qualified == contextual)
    comptime method = HttpMethod.delete
    assert_true(method == .delete)
    var command = Command.move(3, 4)
    var finished: Command = .quit()
    assert_equal(String(command), "Command.move(3, 4)")
    assert_equal(String(finished), "Command.quit()")
    assert_true(Token.identifier("main") == .identifier("main"))


def test_constructor_as_function_value() raises:
    var tokens = List[Token]()
    for token in map([1, 2, 3], Token.integer):
        tokens.append(token.copy())
    assert_equal(len(tokens), 3)
    assert_equal(describe_token(tokens[2]), "integer 3")


def bit_width[precision: Precision]() -> Int:
    comptime match precision:
        case .single:
            return 32
        case .double:
            return 64


struct Accumulator[precision: Precision]:
    @staticmethod
    def name() -> String:
        comptime if Self.precision == .single:
            return "float32"
        else:
            return "float64"


def steps[command: Command]() -> Int:
    comptime match command:
        case .move(dx, dy):
            return dx + dy
        case _:
            return 0


def test_parameter_dispatch() raises:
    assert_equal(bit_width[.single](), 32)
    assert_equal(bit_width[Precision.double](), 64)
    assert_equal(Accumulator[.single].name(), "float32")
    assert_equal(Accumulator[.double].name(), "float64")
    assert_equal(steps[.move(2, 3)](), 5)
    assert_equal(steps[.quit()](), 0)


# --- Match on cases ---


def describe(method: HttpMethod) -> String:
    match method:
        case .get:
            return "read"
        case .post:
            return "create"
        case .put:
            return "replace"
        case .delete:
            return "remove"


def classify(command: Command) -> String:
    match command:
        case .move(0, 0):
            return "no-op"
        case .move(dx, 0) | .move(0, dx):
            return String("axis move ", dx)
        case .move(dx, dy) if dx == dy:
            return String("diagonal move ", dx)
        case .move(_, _):
            return "free move"
        case .resize(width, height):
            return String("resize ", width, " by ", height)
        case .quit():
            return "quit"


__union Lookup:
    case found(Int)
    case missing()


def first_index(values: List[Int], target: Int) -> Lookup:
    for i in range(len(values)):
        if values[i] == target:
            return .found(i)
    return .missing()


def index_or_minus_one(lookup: Lookup) -> Int:
    guard case .found(index) = lookup else:
        return -1
    return index


def test_match_forms() raises:
    assert_equal(describe(.get), "read")
    assert_equal(describe(.delete), "remove")
    var method: HttpMethod = .put
    var matched = False
    if case .put = method:
        matched = True
    assert_true(matched)
    assert_equal(describe_token(.eof()), "end of input")
    assert_equal(describe_token(.keyword("def")), "word def")
    assert_equal(describe_token(.span(3, 7)), "bytes 3 to 7")


def test_if_and_guard_case() raises:
    var values: List[Int] = [7, 3, 9]
    var lookup = first_index(values, 9)
    var found = -1
    if case .found(index) = lookup:
        found = index
    assert_equal(found, 2)
    assert_equal(index_or_minus_one(first_index(values, 3)), 1)
    assert_equal(index_or_minus_one(first_index(values, 4)), -1)


def test_comptime_match() raises:
    comptime command: Command = .resize(80, 24)
    var area = 0
    comptime match command:
        case .resize(width, height):
            area = width * height
        case _:
            pass
    assert_equal(area, 1920)


def test_binding_conventions() raises:
    var token: Token = .identifier("count")
    match token:
        case .identifier(ref name):
            name += "er"
        case _:
            pass
    assert_equal(String(token), "Token.identifier(counter)")

    var number: Token = .integer(1)
    var local = 0
    match number:
        case .integer(var value):
            value += 1
            local = value
        case _:
            pass
    assert_equal(local, 2)
    assert_equal(String(number), "Token.integer(1)")


def test_subpatterns_and_guards() raises:
    assert_equal(classify(.move(0, 0)), "no-op")
    assert_equal(classify(.move(4, 0)), "axis move 4")
    assert_equal(classify(.move(0, 5)), "axis move 5")
    assert_equal(classify(.move(2, 2)), "diagonal move 2")
    assert_equal(classify(.move(2, 3)), "free move")
    assert_equal(classify(.resize(80, 24)), "resize 80 by 24")
    assert_equal(classify(.quit()), "quit")


# --- Replace the active case ---


__union Connection(Writable):
    case idle()
    case open(Int)
    case closed(String)

    def close(mut self, reason: String):
        self = .closed(reason)


def test_replace_case() raises:
    var connection: Connection = .open(3)
    connection.close("peer reset")
    assert_equal(String(connection), "Connection.closed(peer reset)")
    connection = .idle()
    assert_equal(String(connection), "Connection.idle()")


# --- Trait conformance ---


__enum Priority:
    case low
    case high

    def rank(self) -> Int:
        match self:
            case .low:
                return 0
            case .high:
                return 1

    def __lt__(self, other: Self) -> Bool:
        return self.rank() < other.rank()


def test_enum_conformances() raises:
    assert_true(conforms_to(Whence, Copyable))
    assert_true(conforms_to(Whence, ImplicitlyCopyable))
    assert_true(conforms_to(Whence, Equatable))
    assert_true(conforms_to(Whence, Hashable))
    assert_true(conforms_to(Whence, RegisterPassable))
    assert_true(conforms_to(Whence, TrivialRegisterPassable))
    assert_false(conforms_to(Whence, Writable))
    assert_false(conforms_to(Whence, Comparable))
    assert_equal(String(HttpMethod.put), "HttpMethod.put")
    assert_equal(repr(HttpMethod.put), "HttpMethod.put")
    assert_equal(hash(HttpMethod.get), hash(HttpMethod.get))
    assert_true(Priority.low < Priority.high)
    assert_false(Priority.high < Priority.low)


def test_union_conformances() raises:
    assert_true(conforms_to(Lookup, Movable))
    assert_true(conforms_to(Lookup, Deinitable))
    assert_false(conforms_to(Lookup, Copyable))
    assert_false(conforms_to(Lookup, Equatable))
    assert_false(conforms_to(Lookup, Writable))
    assert_true(Token.span(1, 4) == Token.span(1, 4))
    assert_false(Token.span(1, 4) == Token.span(1, 5))
    assert_equal(String(Command.quit()), "Command.quit()")
    var seen = Dict[IpAddr, Int]()
    seen[.v4(Ipv4Addr(10, 0, 0, 1))] = 1
    seen[.v4(Ipv4Addr(10, 0, 0, 1))] += 1
    assert_equal(len(seen), 1)


__union Parsed[T: Copyable & Deinitable](
    Copyable,
    ImplicitlyCopyable where conforms_to(T, ImplicitlyCopyable),
):
    case value(Self.T)
    case error(String)

    def value_or(self, default: Self.T) -> Self.T:
        match self:
            case .value(v):
                return v.copy()
            case .error(_):
                return default.copy()


def implicit_copy[T: ImplicitlyCopyable](value: T) -> T:
    return value


def test_conditional_conformance() raises:
    var number: Parsed[Int] = .value(8)
    var copied = implicit_copy(number)
    assert_equal(copied.value_or(0), 8)
    assert_true(conforms_to(Parsed[Int], ImplicitlyCopyable))
    assert_false(conforms_to(Parsed[List[Int]], ImplicitlyCopyable))
    assert_true(conforms_to(Parsed[List[Int]], Copyable))
    var failed: Parsed[Int] = .error("bad digit")
    assert_equal(failed.value_or(-1), -1)


# --- Storage and representation ---


__union OneWord(ImplicitlyCopyable):
    case value(Int64)


__union TextOrNothing(ImplicitlyCopyable):
    case text(String)
    case nothing()


__enum Opcode257:
    # Generated: 257 cases, one more than a UInt8 tag can hold.
    case op0
    case op1
    case op2
    case op3
    case op4
    case op5
    case op6
    case op7
    case op8
    case op9
    case op10
    case op11
    case op12
    case op13
    case op14
    case op15
    case op16
    case op17
    case op18
    case op19
    case op20
    case op21
    case op22
    case op23
    case op24
    case op25
    case op26
    case op27
    case op28
    case op29
    case op30
    case op31
    case op32
    case op33
    case op34
    case op35
    case op36
    case op37
    case op38
    case op39
    case op40
    case op41
    case op42
    case op43
    case op44
    case op45
    case op46
    case op47
    case op48
    case op49
    case op50
    case op51
    case op52
    case op53
    case op54
    case op55
    case op56
    case op57
    case op58
    case op59
    case op60
    case op61
    case op62
    case op63
    case op64
    case op65
    case op66
    case op67
    case op68
    case op69
    case op70
    case op71
    case op72
    case op73
    case op74
    case op75
    case op76
    case op77
    case op78
    case op79
    case op80
    case op81
    case op82
    case op83
    case op84
    case op85
    case op86
    case op87
    case op88
    case op89
    case op90
    case op91
    case op92
    case op93
    case op94
    case op95
    case op96
    case op97
    case op98
    case op99
    case op100
    case op101
    case op102
    case op103
    case op104
    case op105
    case op106
    case op107
    case op108
    case op109
    case op110
    case op111
    case op112
    case op113
    case op114
    case op115
    case op116
    case op117
    case op118
    case op119
    case op120
    case op121
    case op122
    case op123
    case op124
    case op125
    case op126
    case op127
    case op128
    case op129
    case op130
    case op131
    case op132
    case op133
    case op134
    case op135
    case op136
    case op137
    case op138
    case op139
    case op140
    case op141
    case op142
    case op143
    case op144
    case op145
    case op146
    case op147
    case op148
    case op149
    case op150
    case op151
    case op152
    case op153
    case op154
    case op155
    case op156
    case op157
    case op158
    case op159
    case op160
    case op161
    case op162
    case op163
    case op164
    case op165
    case op166
    case op167
    case op168
    case op169
    case op170
    case op171
    case op172
    case op173
    case op174
    case op175
    case op176
    case op177
    case op178
    case op179
    case op180
    case op181
    case op182
    case op183
    case op184
    case op185
    case op186
    case op187
    case op188
    case op189
    case op190
    case op191
    case op192
    case op193
    case op194
    case op195
    case op196
    case op197
    case op198
    case op199
    case op200
    case op201
    case op202
    case op203
    case op204
    case op205
    case op206
    case op207
    case op208
    case op209
    case op210
    case op211
    case op212
    case op213
    case op214
    case op215
    case op216
    case op217
    case op218
    case op219
    case op220
    case op221
    case op222
    case op223
    case op224
    case op225
    case op226
    case op227
    case op228
    case op229
    case op230
    case op231
    case op232
    case op233
    case op234
    case op235
    case op236
    case op237
    case op238
    case op239
    case op240
    case op241
    case op242
    case op243
    case op244
    case op245
    case op246
    case op247
    case op248
    case op249
    case op250
    case op251
    case op252
    case op253
    case op254
    case op255
    case op256


def test_storage_size() raises:
    assert_equal(size_of[Transport](), 1)
    assert_equal(size_of[HttpMethod](), 1)
    assert_equal(size_of[Opcode257](), 2)
    assert_true(size_of[OneWord]() > size_of[Int64]())
    assert_true(size_of[TextOrNothing]() > size_of[String]())


def test_bitwise_lifecycle() raises:
    assert_true(is_trivially_copyable[Extent])
    assert_true(is_trivially_movable[Extent])
    assert_true(is_trivially_deinitable[Extent])
    assert_false(is_trivially_copyable[TextOrNothing])
    assert_false(is_trivially_deinitable[TextOrNothing])


# --- Unions and traits ---


trait Encodable:
    def encoded_size(self) -> Int:
        ...


__enum Transport_1:
    case tcp
    case udp


@fieldwise_init
struct Endpoint(Copyable, Encodable):
    var host: String
    var port: UInt16
    var transport: Transport_1

    def encoded_size(self) -> Int:
        return self.host.byte_length() + 3


__union Frame(Copyable, Encodable):
    case data(List[Byte])
    case ack(Int)
    case close(Endpoint)

    def encoded_size(self) -> Int:
        match self:
            case .data(bytes):
                return 1 + len(bytes)
            case .ack(_):
                return 9
            case .close(peer):
                return 1 + peer.encoded_size()


def total_size[T: Encodable & Copyable](items: List[T]) -> Int:
    var total = 0
    for item in items:
        total += item.encoded_size()
    return total


def test_unions_and_traits() raises:
    var frames: List[Frame] = [
        .data([0x01, 0x02, 0x03]),
        .ack(42),
        .close(Endpoint("db.internal", 5432, .tcp)),
    ]
    assert_equal(total_size(frames), 28)
    match frames[2]:
        case .close(endpoint):
            assert_true(endpoint.transport == .tcp)
        case _:
            raise Error("expected close")


def main() raises:
    test_intro()
    test_stdlib_types()
    test_variant_contrast()
    test_body_members()
    test_initializers()
    test_replace_default()
    test_union_lifecycle()
    test_case_values()
    test_constructor_as_function_value()
    test_parameter_dispatch()
    test_match_forms()
    test_if_and_guard_case()
    test_comptime_match()
    test_binding_conventions()
    test_subpatterns_and_guards()
    test_replace_case()
    test_enum_conformances()
    test_union_conformances()
    test_conditional_conformance()
    test_storage_size()
    test_bitwise_lifecycle()
    test_unions_and_traits()
