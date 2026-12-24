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
# Tests for the function-declarations.mdx claims.
#
# Compiler verified: 2026-12-15, Mojo 1.3.0.dev2026121017 (07012fe3)
# Last updated: 2026-12-15 (DOCS-3159: Passing functions)
#
# Page claims, and where each is verified
#
#   1. A `where` clause goes last, after the return type. -> test_clamp
#   2. Backticks let a keyword serve as a function name.
#      -> test_backtick_name
#   3. Parameters take defaults and bind by position or by name.
#      -> test_parameter_defaults_and_keywords
#   4. The compiler infers a parameter the call doesn't bind.
#      -> test_parameter_inference
#   5. `Some[Trait]` and `_` holes become implicit parameters.
#      -> test_implicit_parameters
#   6. Infer-only parameters bind by keyword. -> test_infer_only_by_keyword
#   7. Positional-only arguments pass by position. -> test_positional_only
#   8. Keyword-only arguments pass by name. -> test_keyword_only
#   9. Keyword-only arguments mix required and optional; positional defaults
#      fill in. -> test_default_values
#  10. The three variadic forms accept their values. -> test_variadic_forms
#  11. A call can unpack a pack with `*`, mixed with other arguments.
#      -> test_pack_unpacking
#  12. `mut` writes reach the caller. -> test_mut_convention
#  13. `var` gets a copy unless the caller transfers. -> test_var_convention
#  14. An `out` argument becomes the call's result. -> test_out_convention
#  15. A `ref` result shares the caller's mutability. -> test_ref_result
#  16. `raises ErrorType` raises a value of that type. -> test_typed_raises
#  17. `abi(.c)` functions convert to a `thin abi(.c)` pointer, and `abi("C")`
#      is the same as `abi(.c)`. -> test_abi_c
#  18. Functions without `abi()` use the Mojo calling convention.
#      -> test_abi_mojo_default
#  19. `where ... else "message"` and the tuple form both constrain a call.
#      -> test_where_clause
#  20. `thin` types are concrete; non-`thin` function types bound `Some[...]`
#      arguments and type parameters, and accept closures.
#      -> test_function_types
#  21. Four forms pass a function: `Some[...]`, a bound type parameter, a
#      `thin` argument, and a `thin` compile-time parameter. A function
#      stored in a `thin` variable passes to a `thin` argument.
#      -> test_passing_functions
#  22. A compile-time parameter declared with a non-`thin` function type is a
#      type parameter and accepts a type. -> test_bound_parameter_takes_type
#  23. A function with no `where` clause satisfies a constrained thin type.
#      -> test_constrained_function_type
#  24. A `where` clause binds to the innermost function type unless the result
#      is parenthesized. -> test_where_binds_innermost
#  25. A struct with `__call__` supports call syntax, with any `self`
#      convention. -> test_callable_structs
#  26. `Copyable` synthesizes a copy initializer; `Type(copy=value)` and
#      `.copy()` copy, and `Type(value)` converts. -> test_copy_forms
#  27. Lifecycle methods with the required signatures compile and run.
#      -> test_lifecycle_signatures
#  28. A `@staticmethod` is called through the type. -> test_static_method
#  29. A nested `def` without captures uses `comptime` values.
#      -> test_nested_function_comptime
#
# Not tested (each is a compile error, so there's no runtime behavior to
# assert; each was confirmed against the compiler on the build above):
#   - `->` before an effect
#   - binding an infer-only parameter by position
#   - passing a positional-only argument or parameter by name, or a
#     keyword-only one by position
#   - marker placement: `/` first, `*` last, `/` after `*`, `//` in an argument
#     list, two `*` markers
#   - a required positional argument or parameter after a default
#   - defaults on `mut`, `out`, and variadic arguments
#   - `**kwargs` not last, or without `var`
#   - `len()` on a pack driving a `comptime for`
#   - unpacking a `List` into a homogeneous variadic
#   - two `out` arguments, or `out` with `-> ReturnType`
#   - two error types after `raises`, or raising another type
#   - `abi(.c)` with `raises`, in a declaration or a function type
#   - `thin` in a declaration
#   - returning a value from a function with no `->`
#   - a violated `where` clause; `where` in a parameter or argument list
#   - `where` on a non-`thin` function type, or a function that demands more
#     than the type
#   - a non-`thin` function type on a variable, field, or result; `Some[...]`
#     as a return type
#   - a capturing closure passed as a `thin` type
#   - calling a compile-time parameter declared with a non-`thin` function
#     type; passing a function to one
#   - a capturing closure passed as a compile-time parameter
#   - a `thin` variable passed to a `Some[...]` argument or a bound type
#     parameter
#   - a convention mismatch in a function-type conversion
#   - a callable struct passed as a function type
#   - `__init__` without `out self`; `raises` on a copy initializer, move
#     initializer, or deinitializer; `mut copy`; a move initializer on a
#     `RegisterPassable` type
#
# Headings with no banner: Return type (its only claim, a value returned
# without `->`, is a compile error listed above) and Errors.
from std.testing import assert_equal

# --- Syntax ---


def clamp[
    T: Comparable & ImplicitlyCopyable
](value: T, lower: T, upper: T) -> T:
    if value < lower:
        return lower
    if value > upper:
        return upper
    return value


def test_clamp() raises:
    assert_equal(clamp(12, 0, 10), 10)
    assert_equal(clamp(-3, 0, 10), 0)
    assert_equal(clamp(1.57, 0.0, 3.14), 1.57)


# --- Names ---


def `import`(path: String) -> String:
    return "loading " + path


def test_backtick_name() raises:
    assert_equal(`import`("config.toml"), "loading config.toml")


# --- Parameters ---


def repeat[count: Int = 2](text: String) -> String:
    var result = ""
    for _ in range(count):
        result += text
    return result


def pad_code[width: Int, fill: Int = 0]() -> Int:
    return width * 10 + fill


def test_parameter_defaults_and_keywords() raises:
    assert_equal(repeat("ab"), "abab")
    assert_equal(repeat[3]("ab"), "ababab")
    assert_equal(pad_code[fill=7, width=4](), 47)
    assert_equal(pad_code[width=4](), 40)


def sum_as_int[T: Intable](lhs: T, rhs: T) -> Int:
    return Int(lhs) + Int(rhs)


def test_parameter_inference() raises:
    assert_equal(sum_as_int(1, 2), 3)
    assert_equal(sum_as_int[Float64](4.5, 1.2), 5)


def describe(value: Some[Writable]) -> String:
    return String(value)


def count_items(items: List[_]) -> Int:
    return len(items)


def test_implicit_parameters() raises:
    assert_equal(describe(5500), "5500")
    assert_equal(describe("shoulder"), "shoulder")
    assert_equal(count_items(["shoulder", "elbow"]), 2)


# --- Markers ---

# --- Infer-only parameters (`//`) ---


def log_value[T: Writable, //](value: T) -> String:
    return "value: " + String(value)


def test_infer_only_by_keyword() raises:
    assert_equal(log_value(5500), "value: 5500")
    assert_equal(log_value[T=Int](5500), "value: 5500")


# --- Positional-only (`/`) ---


def ratio(numerator: Int, denominator: Int, /) -> Int:
    return numerator // denominator


def test_positional_only() raises:
    assert_equal(ratio(10, 3), 3)


# --- Keyword-only (`*`) ---


def connect(host: String, *, retries: Int, verbose: Bool) -> String:
    return host + " " + String(retries) + " " + String(verbose)


def test_keyword_only() raises:
    assert_equal(
        connect("db.internal", retries=3, verbose=False), "db.internal 3 False"
    )


# --- Default values ---


def open_port(
    host: String, port: Int = 80, *, timeout: Int = 30, tls: Bool
) -> String:
    return host + ":" + String(port) + " " + String(timeout) + " " + String(tls)


def test_default_values() raises:
    assert_equal(open_port("modular.com", tls=True), "modular.com:80 30 True")
    assert_equal(
        open_port("modular.com", 8080, timeout=5, tls=False),
        "modular.com:8080 5 False",
    )


# --- Variadic arguments ---


def total(*amounts: Int) -> Int:
    var sum = 0
    for amount in amounts:
        sum += amount
    return sum


def join_fields[*Ts: Writable](*fields: *Ts) -> String:
    var result = String()
    comptime for index in range(fields.__len__()):
        result.write(fields[index], " ")
    return result


def count_options(var **options: Int) -> Int:
    return len(options)


def test_variadic_forms() raises:
    assert_equal(total(120, 45, 300), 465)
    assert_equal(total(), 0)
    assert_equal(join_fields("shoulder", 1.57, 5500), "shoulder 1.57 5500 ")
    assert_equal(count_options(retries=3, timeout=30), 2)
    assert_equal(count_options(), 0)


def bracket[*Ts: Writable](*fields: *Ts) -> String:
    return join_fields("[", *fields, "]")


def test_pack_unpacking() raises:
    assert_equal(bracket("shoulder", 1.57), "[ shoulder 1.57 ] ")


# --- Argument conventions ---


def double_in_place(mut reading: Int):
    reading *= 2


def test_mut_convention() raises:
    var reading = 21
    double_in_place(reading)
    assert_equal(reading, 42)


def shout(var message: String) -> String:
    message += "!"
    return message


def test_var_convention() raises:
    var greeting = "ready"
    assert_equal(shout(greeting), "ready!")
    assert_equal(greeting, "ready")  # the callee got a copy
    assert_equal(shout(greeting^), "ready!")  # ownership transfers


def make_default_port(out port: Int):
    port = 8080


def test_out_convention() raises:
    assert_equal(make_default_port(), 8080)


def first[T: Copyable](ref items: List[T]) -> ref[items[0]] T:
    return items[0]


def test_ref_result() raises:
    var joints: List[String] = ["shoulder", "elbow"]
    ref joint = first(joints)
    joint = "wrist"
    assert_equal(joints[0], "wrist")
    assert_equal(joints[1], "elbow")


# --- Effects ---


@fieldwise_init
struct ParseError(Copyable, Writable):
    var position: Int


def parse_port(text: String) raises ParseError -> Int:
    raise ParseError(position=0)


def test_typed_raises() raises:
    var position = -1
    try:
        _ = parse_port("eighty")
    except e:
        position = e.position
    assert_equal(position, 0)


def add_c(lhs: Int32, rhs: Int32) abi(.c) -> Int32:
    return lhs + rhs


def add_c_string(lhs: Int32, rhs: Int32) abi("C") -> Int32:
    return lhs + rhs


def test_abi_c() raises:
    assert_equal(add_c(40, 2), 42)
    var callback: def(Int32, Int32) thin abi(.c) -> Int32 = add_c
    assert_equal(callback(40, 2), 42)
    callback = add_c_string
    assert_equal(callback(1, 2), 3)


def square(value: Int) -> Int:
    return value * value


def test_abi_mojo_default() raises:
    var op: def(Int) thin abi(.mojo) -> Int = square
    assert_equal(op(7), 49)


# --- `where` clauses ---


def batch_size[size: Int]() -> Int where size > 0 else "size must be positive":
    return size


def batch_size_tuple[
    size: Int
]() -> Int where (size > 0, "size must be positive"):
    return size


def test_where_clause() raises:
    assert_equal(batch_size[32](), 32)
    assert_equal(batch_size_tuple[32](), 32)


# --- Function types ---


def apply_twice(step: Some[def(Int) -> Int], start: Int) -> Int:
    return step(step(start))


def scale_all[F: def(Int) -> Int, //](scale: F, value: Int) -> Int:
    return scale(value)


def test_function_types() raises:
    var factor = 3

    def triple(value: Int) {var factor} -> Int:
        return value * factor

    var op: def(Int) thin -> Int = square
    assert_equal(op(7), 49)
    assert_equal(apply_twice(triple, 2), 18)
    assert_equal(scale_all(triple, 5), 15)
    assert_equal(apply_twice(square, 2), 16)


# --- Passing functions ---


def apply_any(step: Some[def(Int) -> Int], cents: Int) -> Int:
    return step(cents)


def apply_generic[F: def(Int) -> Int, //](step: F, cents: Int) -> Int:
    return step(cents)


def apply_pointer(step: def(Int) thin -> Int, cents: Int) -> Int:
    return step(cents)


def apply_fixed[step: def(Int) thin -> Int](cents: Int) -> Int:
    return step(cents)


def add_shipping(cents: Int) -> Int:
    return cents + 499


def test_passing_functions() raises:
    var coupon = 1000

    def apply_coupon(cents: Int) {var coupon} -> Int:
        return cents - coupon

    def add_handling(cents: Int) -> Int:
        return cents + 150

    assert_equal(apply_any(apply_coupon, 5000), 4000)
    assert_equal(apply_any(add_shipping, 5000), 5499)
    assert_equal(apply_any(lambda cents: cents * 2, 5000), 10000)
    assert_equal(apply_generic(apply_coupon, 5000), 4000)
    assert_equal(apply_generic(add_shipping, 5000), 5499)
    assert_equal(apply_pointer(add_shipping, 5000), 5499)
    assert_equal(apply_pointer(add_handling, 5000), 5150)
    var shipping: def(Int) thin -> Int = add_shipping
    assert_equal(apply_pointer(shipping, 5000), 5499)
    assert_equal(apply_fixed[add_shipping](5000), 5499)
    assert_equal(apply_fixed[add_handling](5000), 5150)
    assert_equal(apply_fixed[lambda cents: cents + 250](5000), 5250)


def bound_parameter[step: def(Int) -> Int]() -> Bool:
    return True


def test_bound_parameter_takes_type() raises:
    assert_equal(bound_parameter[type_of(add_shipping)](), True)


# --- Constrained function types ---

comptime Kernel = def[width: Int](Int) thin -> Int where width > 0


def run_kernel[width: Int](row: Int) -> Int:
    return width * 100 + row


def launch[K: Kernel](row: Int) -> Int:
    return K[4](row)


def make_inner[n: Int]() -> def() thin -> Int where n > 0:
    return lambda: n


def make_outer[n: Int]() -> (def() thin -> Int) where n > 0:
    return lambda: n


def test_constrained_function_type() raises:
    assert_equal(launch[run_kernel](1), 401)


def test_where_binds_innermost() raises:
    assert_equal(make_inner[3]()(), 3)
    assert_equal(make_outer[5]()(), 5)


# --- Callable structs ---


@fieldwise_init
struct Scale:
    var factor: Int

    def __call__(self, value: Int) -> Int:
        return value * self.factor


@fieldwise_init
struct Counter:
    var count: Int

    def __call__(mut self) -> Int:
        self.count += 1
        return self.count


def test_callable_structs() raises:
    var triple = Scale(3)
    assert_equal(triple(14), 42)

    var next_ticket = Counter(0)
    _ = next_ticket()
    assert_equal(next_ticket(), 2)
    assert_equal(next_ticket.count, 2)


# --- Special methods ---


@fieldwise_init
struct Reading(Copyable):
    var samples: List[Int]


def test_copy_forms() raises:
    var reading = Reading([5500, 5480])
    var backup = reading.copy()
    var spare = Reading(copy=reading)
    backup.samples.append(5530)
    assert_equal(len(reading.samples), 2)  # copies are independent
    assert_equal(len(backup.samples), 3)
    assert_equal(len(spare.samples), 2)

    var gain = 2.75
    assert_equal(Int(gain), 2)  # conversion, not a copy


struct Buffer(Copyable, Movable):
    var data: List[Int]
    var copies: Int

    def __init__(out self, var data: List[Int]):
        self.data = data^
        self.copies = 0

    def __init__(out self, *, copy: Self):
        self.data = copy.data.copy()
        self.copies = copy.copies + 1

    def __init__(out self, *, deinit move: Self):
        self.data = move.data^
        self.copies = move.copies

    def __deinit__(deinit self):
        pass


def test_lifecycle_signatures() raises:
    var original = Buffer([5500])
    var duplicate = original.copy()
    assert_equal(duplicate.copies, 1)
    var moved = duplicate^
    assert_equal(moved.copies, 1)
    assert_equal(moved.data[0], 5500)
    assert_equal(original.copies, 0)


struct Geometry:
    @staticmethod
    def area(width: Int, height: Int) -> Int:
        return width * height


def test_static_method() raises:
    assert_equal(Geometry.area(4, 5), 20)


# --- Nested functions ---

comptime SCALE = 3


def scaled(reading: Int) -> Int:
    def apply(value: Int) -> Int:
        return value * SCALE

    return apply(reading)


def test_nested_function_comptime() raises:
    assert_equal(scaled(14), 42)


def main() raises:
    test_clamp()
    test_backtick_name()
    test_parameter_defaults_and_keywords()
    test_parameter_inference()
    test_implicit_parameters()
    test_infer_only_by_keyword()
    test_positional_only()
    test_keyword_only()
    test_default_values()
    test_variadic_forms()
    test_pack_unpacking()
    test_mut_convention()
    test_var_convention()
    test_out_convention()
    test_ref_result()
    test_typed_raises()
    test_abi_c()
    test_abi_mojo_default()
    test_where_clause()
    test_function_types()
    test_passing_functions()
    test_bound_parameter_takes_type()
    test_constrained_function_type()
    test_where_binds_innermost()
    test_callable_structs()
    test_copy_forms()
    test_lifecycle_signatures()
    test_static_method()
    test_nested_function_comptime()
