---
title: Mojo nightly
---

This version is still a work in progress.

## Highlights

## Documentation

- Added a [Tour of Mojo](/docs/manual/tour/), a hands-on, step-by-step
  introduction to the language, replacing the old Language basics section.

- Expanded the [compound statements](/docs/reference/compound-statements/)
  reference with cases and patterns, and the `guard` statement.

- Rewrote [Calling Mojo from Python](/docs/manual/python/mojo-from-python/) with
  expanded coverage of what Mojo functions and methods you can expose to Python.

- Rewrote the [debugging](/docs/tools/debugging/) guide and added a new
  [debugging reference](/docs/tools/debugging-reference/) page.

- Added new pages on interoperability with C and other languages: an
  [interoperability](/docs/manual/interop/interoperability/) overview, plus
  pages on libraries and safety.

- Added a section on value destruction to the
  [lifecycle](/docs/manual/lifecycle/death/) documentation.

- Expanded and reorganized the
  [constraints](/docs/manual/metaprogramming/constraints/) page in the Mojo
  Manual, including new coverage of custom error messages with the `where
  <condition> else "<message>"` syntax and of when the compiler can and can't
  prove a constraint.

## Language enhancements

- The `abi()` function effect now takes a `CallingConvention`, so you can
  write `abi(.c)` or `abi(.mojo)`. The operand can be any compile-time
  expression that folds to a concrete value, such as a `comptime` alias. It
  can't depend on a parameter, because the calling convention is part of the
  function type. `CallingConvention` converts implicitly from the string
  literals `"C"`, `"c"`, `"Mojo"` and `"mojo"`, so `abi("C")` and
  `abi("Mojo")` still work.

- The syntax of `enum` declarations, and of the `case` patterns that match an
  enum's values, is now stable; `enum` replaces the experimental `__enum`
  spelling. An `enum` declares a type whose value is one of a fixed set of
  named cases:

  ```mojo
  enum Level(Writable):
      case low
      case high

  def describe(level: Level) -> String:
      match level:
          case .low:
              return "low"
          case .high:
              return "high"

  def main():
      print(describe(Level.low))
      print(describe(.high))  # `.case` where the type is known
  ```

  The old spelling remains accepted with a deprecation warning and a fix-it.
  `enum` is now a keyword: a variable, parameter, field, case, keyword
  argument, free function or module named `enum` must be renamed or written
  `` `enum` ``, while a method can still be named `enum`. What an `enum`
  desugars to remains unstable and may change: the traits the compiler gives
  it, such as `__Enum` and `EnumLike`, the members it generates, and its
  layout.

- The syntax of `union` declarations, and of the `case` patterns that
  destructure a union's values, is now stable; `union` replaces the
  experimental `__union` spelling. A `union` declares a type whose value is one
  of a fixed set of cases, each of which can carry its own data:

  ```mojo
  union Shape(Copyable):
      case empty()
      case rect(Int, Int)

  def area(shape: Shape) -> Int:
      match shape:
          case .rect(w, h):
              return w * h
          case .empty():
              return 0

  def main():
      print(area(Shape.rect(2, 3)))
      print(area(.empty()))  # `.case(...)` where the type is known
  ```

  The old spelling remains accepted with a deprecation warning and a fix-it.
  `union` is now a keyword: a variable, parameter, field, case, keyword
  argument, free function or module named `union` must be renamed or written
  `` `union` ``, while a method can still be named `union`, as `Set.union` is.
  What a `union` desugars to remains unstable and may change: the traits the
  compiler gives it, such as `__Union` and `EnumLike`, the members it
  generates, and its layout.

- The `guard` statement is now stable, replacing its experimental `__guard`
  spelling. Use it for early exits from Boolean conditions and `case` patterns.
  The old spelling remains accepted with a deprecation warning and a fix-it.
  Its `else` body must not fall through, so bindings from a successful pattern
  remain in scope on the normal path. This is analogous to features in Rust and
  Swift, and also supports `comptime guard`.

- `try` blocks now unify heterogeneous raised error types rather than selecting
  the first raised type. Mojo selects a common type when one exists, otherwise
  uses `Error`. It emits a compile-time error when the raised types cannot be
  unified.

- `try` blocks now support multiple typed `except` clauses. This allows `try`
  blocks to handle errors where recovery differs:

  ```mojo
  try:
      read_input()
      parse_input()
  except IOError as error:
      recover_io(error)
  except ParseError as error:
      report_parse_error(error)
  except as error:
      report_other_error(error)
  ```

  Mojo selects the first handler whose type accepts the raised error. A final
  untyped handler catches remaining errors. When an untyped handler catches
  different error types, Mojo selects a common type when one exists; otherwise,
  it uses `Error`. Mojo reports a compile-time error for unhandled error types
  and warns about unreachable `except` clauses.

- `with` statements now no longer copy when passed a reference to a context
  manager like in `with foo: pass`.

- The `ref` argument convention with a parametrically-mutable origin now
  promises read-only access to the referenced value. Previously, Mojo assumed
  that such a `ref` could mutate whenever it was instantiated with a mutable
  origin. In practice though, function bodies were disallowed from mutating such
  a reference, even when a compile-time condition proved that the instantiated
  origin was mutable. Call analysis now reflects that existing restriction, so
  these calls no longer unnecessarily invalidate references derived from the
  borrowed value. Mutable origins embedded in the value remain mutable and can
  still invalidate references into the storage they describe.

- `__exit__(self, error: E)` now additionally supports `var self` and
  `deinit self`, similar to the non-error `__exit__`.

- You can bind a non-`Movable` payload from an rvalue enum or tuple subject
  with a `var` case binding, enabling `case .some(var value):` and
  `case (var x, var y):` without copies. This allows `match` and `if case`
  statements to work with non-movable and linear types, and reduces copies in
  general.

- You can destructure a tuple of transferred non-copyable values into a `var`
  pattern without copies, such as `var (x, y) = (a^, b^)`. This includes
  movable types that are not `Copyable`.

- Added element-specific origins for tuple and variadic pack indexing, allowing
  distinct elements to be passed simultaneously as mutable arguments.

- Comparisons now try the reflected method on the right operand when the left
  operand does not support the comparison. For example, `0 < value` can call
  `value.__gt__(0)`.

- `match` now warns when literal cases do not include a catch-all pattern,
  helping identify unmatched values.

- A closure that captures a value with an `UnsafeAnyOrigin` in its type, such
  as a `Pointer[Int, MutUnsafeAnyOrigin]`, now produces a warning. A closure
  does not keep the value behind such a capture alive, so Mojo can destroy that
  value before the closure runs. Capture a value with a tracked origin instead.

- Auto-parameterization now reaches `_` holes nested inside other parameterized
  types, so an unbound parameter at any depth of an argument's type becomes an
  an implicit parameter of the function:

  ```mojo
  def process(p: Optional[Pointer[Int, _]]): ...
  ```

- Mojo now allows unbound a parameter that has a default dependencies, the
  default value will later be refined when the unbound parameter is provided:

  ```mojo
  def depends_on_a[a: Int]() -> Int:
      return a

  struct NestedDeps[a: Int, b: Int = depends_on_a[a]()]:
      ...

  # No longer a compilation error
  comptime Partial = NestedDeps[_]

  # Bound = NestedDeps[3, depend_on_a[3]()]
  comptime Bound = Partial[3]
  ```

- A call to a function that takes a variadic pack (`*args: *Ts`) can now mix
  arguments and unpacked packs. The callee receives one pack with all the
  elements in order:

  ```mojo
  def show[*Ts: Writable](*args: *Ts): ...

  def wrap[*Ts: Writable](*args: *Ts):
      show("[", *args, "]")
      show(*args, *args)
  ```

  Unpacking the same pack twice into a `mut` pack argument, such as
  `update(*args, *args)`, is an aliasing error.

- A conditional type `A if c else B` now refines to the selected arm inside a
  `comptime if c:` branch, its `else` branch, and after a `comptime assert c`.
  You can call the arm's methods and read its fields without a `rebind`:

  ```mojo
  def describe[present: Bool](value: Int if present else NoneType):
      comptime if present:
          print("value:", value + 1)  # `value` is an `Int` here
      else:
          print("empty")
  ```

  A value of the selected arm also converts to the conditional type, so you can
  return or pass it without a `rebind`:

  ```mojo
  def make[present: Bool]() -> Int if present else NoneType:
      comptime if present:
          return 42  # an `Int` converts to the return type
      else:
          return None
  ```

- The error for converting a function to an invalid function type now explains
  why the conversion cannot be made, such as a mismatch in argument counts,
  argument conventions, effects, etc:

  ```mojo
  def takes_read(f: def(Int) thin -> None):
      pass

  def mut_arg(mut x: Int):
      pass

  # error: ... cannot be converted from 'def mut_arg(mut x: Int) thin -> None'
  # to 'def(Int) thin -> None', argument 'x': expected 'imm' convention,
  # found 'mut'
  takes_read(mut_arg)
  ```

- A `lambda` can now leave out the types in its signature. Mojo is able to
  infer the missing parameter types, argument types, and result type from a
  contextual type. An untyped argument list can also drop its parentheses:

  ```mojo
  def apply(f: Some[def(Int, Int) -> Int]) -> Int:
      return f(1, 2)

  var a = apply(lambda (x: Int, y): x + y)  # partially typed
  var b = apply(lambda x, y: x + y)         # untyped, no parentheses
  var double = lambda (x: Int): x * 2       # result type inferred as `Int`
  ```

- A `comptime` member of a struct, trait, or extension can now name a sibling
  member in `@deprecated(use=...)` and `@unavailable(use=...)`, as methods
  already could. Uses of the deprecated member get a fix-it that renames it.

- A Boolean `comptime guard` now refines conditional types the same way
  `comptime if` does: the `else` body sees the condition as false and the code
  after the guard sees it as true, so a value of type `A if c else B` resolves
  to the selected arm without a `comptime assert` or `rebind`.

- The error for abandoning a value of a type that does not conform to
  `Deinitable` now adds a note at each of the type's `deinit self` methods, such
  as "call 'close()' to explicitly destroy 'Linear'", when the struct gives no
  message of its own.

- The "cannot return origin" error now suggests a `ref` argument with a
  `MutOrigin` for a `mut` argument, or an `ImmOrigin` for a read-only one.

- The "is not concrete, use '[]' to bind missing parameters" error now includes
  a note naming each unbound parameter.

- Comptime code can now call functions in a prebuilt shared library through
  `external_call`, so expensive compile-time computation can run as compiled
  code instead of in the comptime interpreter. Load a library with the new
  experimental `--interpreter-libs` option (repeat it to load several). Library
  functions can take at most six pointer or 64-bit integer arguments and return
  a 64-bit integer or nothing. Compile results are cached by each library's file
  name and contents, so put a version in the library name and bump it when its
  dependencies change.

## Language changes

- `@explicit_destroy("<message>")` on a struct is deprecated and now emits a
  warning. Give the message on the struct's `Deinitable` conformance instead:

  ```mojo
  # Before
  @explicit_destroy("call `close()` instead")
  struct File(not Deinitable):
      ...

  @explicit_destroy("use `deinit_with()` for non-Deinitable elements")
  struct Box[T: Movable](Deinitable where conforms_to(T, Deinitable)):
      ...

  # After
  struct File(not Deinitable else "call `close()` instead"):
      ...

  struct Box[T: Movable](
      Deinitable where conforms_to(T, Deinitable) else (
          "use `deinit_with()` for non-Deinitable elements"
      ),
  ):
      ...
  ```

  The message on a conditional `Deinitable where <condition> else "<message>"`
  conformance is now reported when a value is abandoned for parameters that
  don't satisfy the condition. Previously, only an always-false conformance's
  message was reported.

- `@explicit_destroy("<message>")` on a trait is deprecated and now emits a
  warning. Only structs support a custom linear type error message.

- Precompiled packages now no longer leak names and provide the same surface as
  the same packages compiled from source. This may break your code (especially
  from `std`):

  ```mojo
  from std.os import rmdir

  def main():
    std.os.rmdir(...) # This no longer works - use rmdir, or import std.os.
  ```

- It is now possible to `import` a precompiled (`.mojoc`) package from a
  namespace, assuming it has been precompiled to be built at that namespace.
  See the help for `mojo precompile --namespace` for more information.

- The compiler-generated flags that tell whether a type's destructor, move
  constructor, and copy constructor are trivial are renamed to match their
  traits, with an `unsafe` prefix because overriding them is unsafe:

  - `__del__is_trivial` is now `__unsafe_is_trivially_deinitable`
    ([`Deinitable`](/docs/std/traits/deinitable/Deinitable/)).
  - `__move_ctor_is_trivial` is now `__unsafe_is_trivially_movable`
    ([`Movable`](/docs/std/traits/movable/Movable/)).
  - `__copy_ctor_is_trivial` is now `__unsafe_is_trivially_copyable`
    ([`Copyable`](/docs/std/traits/copyable/Copyable/)).

  The compiler ignores a struct member that still uses an old name, so rename
  any override. To read a flag, use `is_trivially_deinitable`,
  `is_trivially_movable`, or `is_trivially_copyable`.

- A `match` on an open (non-exhaustive) `EnumLike` type now warns when it has no
  catch-all pattern such as `case _`, because the type can gain cases that the
  `match` doesn't cover.

- Using a positional initializer-list pattern, such as `case .range({0, 5}):`,
  against a struct subject now produces a clear error explaining that
  initializer-list patterns require field names, and suggests the struct's field
  names.

- Subscript assignment on a type that defines `__setitem__()` but no
  `__getitem__()` now reports the missing `__getitem__()`, even when the type
  defines `__getitem_param__()`. Before, it reported a confusing error about
  using a dynamic value in a parameter list.

- Mojo no longer searches the plain subdirectories (directories that aren't
  packages) under an import search path for modules. A module in such a
  directory can no longer be imported by its bare name; import it through a
  package instead.

- The error for materializing a comptime value that isn't `ImplicitlyCopyable`
  now also suggests `global_constant` for types with trivial copy and destroy,
  which reads the value from static memory instead of copying it onto the stack.

- A closure's `__call__` method is no longer marked `capturing`, so
  `type_of(closure).__call__` can now be passed where a `thin` function type is
  expected.

- A closure that captures by value (`{var^}`) is now `Copyable` when all of its
  captures are `Copyable`, so a closure that captures a `List` can be copied. It
  is `ImplicitlyCopyable` only when all of its captures are
  `ImplicitlyCopyable`.

- The lifetime checker now catches more uses of invalidated interior references,
  including references formed before a loop or in nested `if` blocks. A struct
  field type can no longer name an interior origin that the struct's own type
  doesn't also name.

- The compiler now rejects materializing a compile-time value into a runtime
  value when the value's type carries an origin of compile-time memory, such as
  a `Span` that points into a `comptime` value.

## Library stabilizations

<!-- rumdl-disable MD013 -->
- `ImmSpan` alias
- `MutSpan` alias
- `List.insert`
- `List.clear`
- `Span.__getitem__(self, slice: ContiguousSlice) -> Self:`
- `Span.__init__[list_origin: Origin[mut=Self.mut], //](ref[list_origin] list: List[Self.T], out self: Span[Self.T, List[Self.T]._InteriorOrigin[list_origin]]):`
- `Span.__init__(out self, ref[Self.origin, Self.address_space] array: Array[Self.T, _]):`
- `Span.__len__(self) -> Int:`
- `Hashable`
  - `Hashable.__hash__`
- `Hasher`
  - `Hasher.update`
  - `Hasher.finish`
- `Pointer.__init__(to=)`
- `Pointer.__init__(unsafe_from_address=)`
- `Pointer.__getitem__(self)`
- `Pointer.__eq__`
- `Pointer.__ne__`
- `Pointer.__lt__`
- `Pointer.__le__`
- `Pointer.__gt__`
- `Pointer.__ge__`
- `Pointer.__int__`
- `Pointer.unsafe_offset(self, offset: Int, /)`
- `Pointer.unsafe_bitcast`
<!-- rumdl-enable MD013 -->

## Library performance improvements

- Reduced the size of `Optional[T]` to the size of `T` when `T` is one of the
  following types, so code that stores them in an `Optional` uses less memory:

  - `Allocation`
  - `ArcPointer`
  - `Layout`
  - `List`
  - `ManagedAllocation`
  - `OwnedPointer`
  - `Span`
  - `String`
  - `StringSpan`
  - `ThinAllocation`

  Don't depend on this size. It relies on bit patterns that each type's current
  representation never uses, and that representation could change in the
  future.

- Signed integer floor division (`//`) is faster. Division by a constant divisor
  that isn't a power of two now compiles to a multiply-high sequence (1.26x to
  2.46x geomean speedup across CPUs and GPUs), and on CPU, division of 8- to
  32-bit integers by a runtime divisor is also up to 1.6x faster.

- `unsafe_memmove()` evaluated at compile time is now much faster for
  overlapping copies. Shifting a large buffer by a few bytes no longer adds
  seconds to a build.

- Improved the performance of short byte and string operations on the CPU:
  `String` and `StringSpan` equality is 2.4x to 5.9x faster for strings of 7 to
  31 bytes, `unsafe_memset()` fills of up to about 1 KB are 1.1x to 2.5x faster,
  appending a `Codepoint` to a short `String` is about 6x faster, and runtime
  `String.format()` and `atol()` are 1.1x to 1.5x faster.

- `BlockingSpinLock` is now much faster, especially when uncontended: acquiring
  the lock no longer allocates memory, and it uses weaker atomic memory
  orderings.

## Library changes

- On a CPU, `Pointer(unsafe_from_address=...)` now aborts when the address is
  `0`, in every build mode, and the message names the line that builds the
  pointer. `Pointer` is non-nullable, so a null address was already undefined
  behavior. Use `Optional[Pointer]` to represent a pointer that can be null.

- `Dict` has a new `keep_if()` method, which removes in place every entry for
  which a predicate returns `False`. The predicate gets each key and a
  mutable reference to its value, so it can also update the entries it
  keeps:

  ```mojo
  var d = {"a": 1, "b": 2, "c": 3, "d": 4}

  def keep_even(key: String, mut value: Int) -> Bool:
      return value % 2 == 0

  d.keep_if(keep_even)  # {"b": 2, "d": 4}
  ```

- `assert_raises()` can now check the type and the value of the raised
  error. `assert_raises[T]()` passes when the block raises an error of type
  `T`. `assert_raises(error=...)` passes when the block raises an `Equatable`
  error equal to the expected one. `assert_raises(check=...)` passes when the
  block raises an error of the type `check` takes, and `check` returns `True`
  for it, so the error type doesn't need to be `Equatable`. An error that
  doesn't match propagates out of the `with` block:

  ```mojo
  @fieldwise_init
  struct ParseError(Copyable, Equatable, Writable):
      var position: Int

  # Passes: the error type matches.
  with assert_raises[ParseError]():
      raise ParseError(position=2)

  # Passes: the error type and value match.
  with assert_raises(error=ParseError(position=2)):
      raise ParseError(position=2)

  # Passes: the error type matches and `check` returns `True`.
  with assert_raises(check=lambda (e: ParseError) -> Bool: e.position == 2):
      raise ParseError(position=2)

  # Fails: the error value differs, so the `ParseError` propagates.
  with assert_raises(error=ParseError(position=2)):
      raise ParseError(position=5)
  ```

  (by @obadafidii)

- Standard library names now follow the naming conventions in the [stdlib
  style guide][naming-conventions]. Most old names remain as deprecated
  aliases, so the compiler warns and names the replacement. The renames you're
  most likely to hit are:

  - `Optional` cases: `.Some` and `.None` are now `.some` and `.none`. This is
    a breaking change with no deprecated alias. Constructing an `Optional`
    doesn't change. The error for an old name carries a fix-it.
  - Numeric limits: `Int.MAX`, `UInt8.MIN`, and `Float32.MAX_FINITE` are now
    `Int.max`, `UInt8.min`, and `Float32.max_finite`, on `SIMD` and every
    scalar alias.
  - `TypeList` and `ParameterList` generators: `TypeList.of[...]` is now
    `TypeList.Of[...]`, and the other generators on both types change the
    same way, such as `Tabulate` and `Splat`. Reflection does too:
    `reflect[T].field["x"]` is now `reflect[T].Field["x"]`.
  - `AddressSpace` cases, such as `AddressSpace.shared` (was `SHARED`), and
    `Ordering` members, such as `Ordering.sequential` (was `SEQUENTIAL`).
  - `std.traits` predicates: `IsTriviallyCopyable[T]` is now
    `is_trivially_copyable[T]`, and likewise for `is_trivially_movable` and
    `is_trivially_deinitable`.

  A `match` pattern must use the new case name, as in `case .shared:`, because
  patterns don't accept the deprecated aliases. A parameter passed by keyword
  must also use its new name, as in `rebind[DestType=Int](x)`, because renamed
  parameters have no deprecated alias.

  [naming-conventions]: https://github.com/modular/modular/blob/main/Mojo/docs/contributing/stdlib/code-style.md#identifier-naming-conventions

- `Dict` and `Set` now take a `HasherBuilder` parameter instead of a `Hasher`.
  `HasherBuilder` is a new trait used to build `Hashers` from some
  initialization state. The default for `Dict` and `Set` is
  `DefaultHashBuilder[DefaultHasher]`, which is zero sized and zero initializes
  the hasher. This change will allow randomly seeding the hasher state in the
  future to avoid DoS attacks.

- An optional mutable pointer now implicitly converts to an optional
  immutable pointer, as `Pointer` does.

- Added `normpath()` to `std.os.path`, matching Python's `os.path.normpath()`.
  (by @BlueDestination)

- Added `Path.devnull()`, which returns the path to the platform's null device
  (`/dev/null` on Linux and macOS), so code doesn't need to hardcode it.
  (by @Tharun-Kumar-McW)

- Added a builtin `filter()`, which takes an iterable and a predicate closure
  and yields the elements the predicate accepts:
  `filter(items, lambda (x: Int) -> Bool: x > 0)`.

- `take_while()` and `drop_while()` in `std.itertools` now take the predicate
  as an argument instead of a compile-time parameter, so it can be a closure
  that captures values. Write `take_while(items, pred)` instead of
  `take_while[pred](items)`.

- `Iterator` has a new `count()` method that consumes the iterator and returns
  how many elements it yielded, e.g. `iter(my_list).count()`. It is O(n); an
  iterator that knows its remaining length can override it. (by
  @neuregex)

- `Iterator` has new `fold()` and `reduce()` methods that consume the iterator
  and combine its elements into one value. `fold()` starts from an initial
  value, for example `iter(nums).fold(0, Int.__add__)`. `reduce()` starts
  from the first element and returns `None` for an empty iterator. If the
  combining function raises, the method propagates the error with its original
  type; if it doesn't raise, neither does the method.

- `List(length=, fill_with=)` and `Array(fill_with=)` now accept a function
  that raises. If it raises, the initializer destroys the elements it already
  wrote and propagates the error.

- `Span.binary_search_by()` no longer takes the comparator as a compile-time
  parameter. Pass it as an argument, `span.binary_search_by(cmp)`, which also
  lets it capture the value being searched for.

- `QuickBench.run()` in `std.benchmark` now takes a single closure with no
  arguments in place of its eleven overloads for functions of 0 to 10
  arguments. Capture the inputs instead of passing them separately:
  `qb.run(lambda () {x} -> Float32: exp(x), bench_id=BenchId("exp"))`.

- `ord()` and `Codepoint.ord()` on a runtime string (`StringSpan`, `String`)
  now raise an `Error` instead of aborting when the string is empty. They also
  raise when the string holds more than one codepoint; previously they
  silently returned the first codepoint unless assertions were enabled.
  Callers must now handle the error with `try` or a `raises` function. On a
  string literal, both never raise, and a literal that isn't exactly one
  codepoint is a compile-time error. (by @Tharun-Kumar-McW)

  ```mojo
  var text = String("🔥")
  var codepoint = ord(text)  # 128293; raises if `text` isn't one codepoint
  comptime letter = ord("a")  # 97; never raises
  ```

- `pow()` now takes a modulus as a third argument, like Python's `pow()`:
  `pow(base, exp, mod)` computes `base ** exp % mod` for integers of up to 64
  bits without overflowing. The result has the sign of `mod`, and a negative
  `exp` uses the modular inverse of `base`, so `pow(3, -1, 7)` is `5`.

- `Tuple` element types no longer need to be `Movable`. A `Tuple` is now
  `Movable` only when all of its elements are.
  `Tuple` has a new `init_with` initializer, which constructs each element in
  place from a closure parameterized on the element index:

  ```mojo
  comptime T = Tuple[Pinned, Pinned]  # `Pinned` is not `Movable`.
  var t = T(init_with=lambda [i: Int]() -> T.Ts[i]: Pinned(i * 10))
  ```

- `Layout` now names its element count `length`, matching `Span` and `List`.
  Construct one with `Layout[T](length=n)` and read the count back with
  `len(layout)`: `Layout` and `ManagedAllocation` now conform to `Sized`. The
  `Layout(count=)` initializer and the `Layout.count()` method are deprecated.

  ```mojo
  var allocation = alloc(Layout[Int32](length=4))
  for i in range(len(allocation)):
      allocation.unsafe_ptr().unsafe_offset(i).unsafe_write(Int32(i))
  dealloc(allocation^)
  ```

- Raising an integral `SIMD` value (including `Int`) or a `SIMDLength` to a
  negative power now aborts at run time instead of silently returning `0`. Use
  a floating point base instead.

- Raising an `IntLiteral` to a negative `IntLiteral` power now computes the
  exact result as a float literal, the reciprocal of the positive power,
  instead of evaluating to `0`. The result is a float literal even when the
  base is `1` or `-1`, so `var x = (-1)**-3` is now a `Float64` holding
  `-1.0`. Zero to a negative power evaluates to `nan`.

  ```mojo
  var a = 2**-1             # 0.5, same as 1 / 2
  var b = Float64(2) ** -1  # 0.5
  var n = 2
  var c = n**-1             # aborts at run time
  ```

- Added `FileDescriptor` to `std.io`, an owning wrapper around
  `RawFileDescriptor`. It is a linear type: close it explicitly with
  `fd^.close()`, which raises if the close fails. It is movable but not
  copyable, and `Optional[FileDescriptor]` is the size of a single
  descriptor. `RawFileDescriptor` gains a raising `close()` method.
  `FileDescriptor(copy_borrowed=)` duplicates a descriptor with
  close-on-exec set, so child processes don't inherit the copy.

- `RawFileDescriptor.read_bytes()`, `RawFileDescriptor.fchdir()`,
  `RawFileDescriptor.close()`, `FileDescriptor.close()`, and
  `FileDescriptor(copy_borrowed=)` now raise `IOError`, so callers can
  match on the error's `kind()`. Code in a plain `raises` function still
  compiles unchanged.

- File and directory functions in `std.os`, such as `mkdir()`, `remove()`,
  and `listdir()`, now raise `IOError`, so you can check what went wrong
  with `e.kind()`:

  ```mojo
  try:
      os.remove(path)
  except e:
      if e.kind() != .not_found:
          raise e
  ```

- `open()`, `FileHandle`, and the `Path` methods that read, write, or list
  files now raise `IOError` too. Invalid UTF-8 from `FileHandle.read()` or
  `Path.read_text()` raises an `IOError` of kind `invalid_data`.

- `String(from_utf8=)` and `StringSpan(from_utf8=)` now raise `UTF8Error`,
  whose `valid_up_to()` returns the byte index where the invalid UTF-8
  starts.

- Added `BorrowedFileDescriptor` to `std.io`, a copyable, non-owning view
  of a `FileDescriptor` that carries the owner's origin, so it can be
  passed around without closing the descriptor or outliving its owner.

- `ArcPointer` element types no longer need to be `Deinitable`. Destroy an
  `ArcPointer` of a non-`Deinitable` type with the new `deinit_with()` method.

- Added an `OwnedPointer(init_with=)` initializer that constructs the value in
  place, so the element type doesn't need to be `Movable`, and an
  `OwnedPointer.deinit_with()` method that destroys an `OwnedPointer` whose
  element type isn't `Deinitable`. The initializers that copied a value into the
  allocation are now deprecated.

- Added an `ArcPointer(init_with=)` initializer that constructs the value in
  place, so `ArcPointer` and `WeakPointer` element types no longer need to be
  `Movable`.

- `FileHandle` now owns its descriptor through a `FileDescriptor` and always
  refers to an open file. It is no longer `Defaultable`, and `close()`
  consumes the handle (`f^.close()`) instead of leaving it in an invalid
  state. It still raises if the close fails. Use `Optional[FileHandle]`,
  which is the same size as `FileHandle`, for a file that may not be open.
  `NamedTemporaryFile` follows the same rules: it always holds an open file,
  `close()` consumes it, and `Optional[NamedTemporaryFile]` is the same size
  as `NamedTemporaryFile`.

- The `OptionalPointer`, `OptionalMutPointer`, and `OptionalImmPointer`
  aliases are deprecated. Write `Optional[Pointer[T, origin]]`,
  `Optional[MutPointer[T, origin]]`, or `Optional[ImmPointer[T, origin]]`
  instead. An `_` origin nested inside the `Optional` makes the function
  generic over it, as it did with the aliases:

  ```mojo
  # Before
  def fill(buf: OptionalMutPointer[Byte, _]): ...

  # After
  def fill(buf: Optional[MutPointer[Byte, _]]): ...
  ```

- The `StringSlice`, `ImmStringSpan`, and `ImmStringSlice` aliases are
  deprecated. Use `StringSpan` instead. `StringSpan` is always immutable, so
  the `Imm` variants are redundant.

- `ImmutAnyOrigin` is deprecated. Use `ImmAnyOrigin` instead, which matches
  the `Imm` prefix of the other immutable origin aliases.

- Using `OpaquePointer`, `MutOpaquePointer`, or `ImmOpaquePointer` without
  importing them is deprecated, because they are leaving the prelude. Import
  them from `std.memory`:

  ```mojo
  from std.memory import MutOpaquePointer
  ```

- Using `alloc()` without importing it is deprecated, because it is leaving
  the prelude. Import it from `std.memory`, along with `Layout` and `dealloc`:

  ```mojo
  from std.memory import Layout, alloc, dealloc
  ```

  A heap buffer that one function owns is usually better as a `List`, which
  needs no import and frees itself.

- `UnsafeUntrackedOrigin`, `ImmUnsafeUntrackedOrigin`, and
  `MutUnsafeUntrackedOrigin` are new names for `UntrackedOrigin`,
  `ImmUntrackedOrigin`, and `MutUntrackedOrigin`. An untracked origin is the
  empty origin, so a reference with one keeps no value alive, and you must
  make sure that the memory it points to outlives every use. The `Unsafe`
  prefix makes that visible wherever the origin appears. The old names still
  work.

- `Span` now conforms to `Equatable` when its element type does.

- `stdin`, `stdout`, and `stderr` are now `BorrowedFileDescriptor` values,
  and the `file` argument of `print()` takes a `BorrowedFileDescriptor`
  instead of a `RawFileDescriptor`. You can pass a `FileHandle` or
  `FileDescriptor` directly, since both convert implicitly:

  ```mojo
  with open("log.txt", "w") as f:
      print("hello", file=f)
  ```

- `SIMD.try_cast()` converts between integer types, raising
  `TryCastSIMDError` if any element is out of range. `SIMD.cast()` wraps
  instead, so `Int(-1).cast[.uint8]()` is 255.

  ```mojo
  var byte = Int(255).try_cast[.uint8]()  # 255
  var checked = Int(-1).try_cast[.uint8]()  # raises TryCastSIMDError
  var lanes = SIMD[.int32, 4](1, 2, 3, 300).try_cast[.uint8]()  # raises
  ```

- `find()` and `rfind()` on `String`, `StringSpan`, and `StringLiteral` now
  return `Optional[Int]`, holding `None` when the substring isn't found,
  instead of `-1`. Use `x in s` to test for a substring, or bind the offset
  with a pattern:

  ```mojo
  var line = String("key=value")
  if case .some(eq) = line.find("="):
      print(line[byte=:eq])  # key
  print("!" in line)  # False
  ```

  Ordered checks such as `s.find(x) >= 0` and arithmetic on the result no
  longer compile. Two old patterns still compile but now give the wrong
  answer, with no error or warning, so search your code for them:

  - `s.find(x) == -1` is always `False` and `s.find(x) != -1` is always
    `True`, because `-1` converts implicitly to `Optional[Int]`. This also
    applies when you store the result in a variable and compare it later.
  - `if s.find(x):` is now `True` only when `x` is found. Before, it was
    `True` when `x` was missing and `False` when `x` was at offset 0.

  (by @Tharun-Kumar-McW)

- `MaybeUninit` now conforms to `Copyable` instead of `ImplicitlyCopyable`
  when its element type is trivially copyable and movable. Copy it explicitly
  with `copy()`:

  ```mojo
  var uninit = MaybeUninit[Int]()
  var copy = uninit.copy()
  ```

- Added the `std.net` package for networking. It provides IP address types
  (`IpAddr`, `Ipv4Addr`, `Ipv6Addr`), socket address types (`SocketAddr`,
  `SocketAddrV4`, `SocketAddrV6`), and blocking TCP types in `std.net.blocking`:
  `TCPSocket` for configuring a socket with options such as `ReuseAddress` and
  `NoDelay`, `TCPListener` for accepting connections, and `TCPStream` for
  reading and writing a connection.

- `assert_equal()` can now compare an `Optional` with a plain value, as in
  `assert_equal(opt, 5)`, and fails when the `Optional` is empty.

- Added `IOError` and `IOErrorKind` to `std.io`. An `IOError` reports the
  operation that failed and, where relevant, the path or socket address
  involved, and `kind()` returns an `IOErrorKind`, such as `.not_found` or
  `.connection_reset`, so you can match on what went wrong.

- `PropTest.test()` in `std.testing.prop` now takes the property under test as
  an argument instead of a compile-time parameter, so it can capture local
  state. Write `PropTest().test(strategy, properties)` instead of
  `PropTest().test[properties](strategy)`.

- `map()` in `std.iter` now takes its function as an argument instead of a
  compile-time parameter, so the function can capture local values. Write
  `map(items, func)` instead of `map[func](items)`.

- A `Tuple` whose element types are all trivially copyable, movable, or
  destructible, such as `Tuple[Int, Float64]`, is now trivially copyable,
  movable, or destructible too, so containers copy and move it bitwise.

- `ParameterList.size` is now `ParameterList.length`.

- The default `Equatable.__eq__()` and `Hashable.__hash__()` implementations now
  work for `EnumLike` types, comparing and hashing the active case and its
  payload, provided every payload type conforms.

- The derived `==` and `hash()` for enums now generate less code, which speeds
  up compilation of programs that compare or hash many enums. Comparing or
  hashing a value of an open (non-exhaustive) enum whose discriminant matches no
  case now uses the discriminant instead of aborting.

- Added a new `std.sync` module with a `Mutex` type. `Mutex` is a movable,
  pthread-based mutex that owns the data it protects. Calling `lock()` returns a
  `LockGuard` that gives access to the data and releases the lock when it is
  destroyed.

- `Codepoint.ord()` is deprecated. Use the `Codepoint(string)` constructor
  instead. (by @martinvuyk)

- Added `Span[Scalar].map_reduce()`, which maps each element with a vectorized
  function, reduces each SIMD chunk, and accumulates the results into one
  scalar. (by @martinvuyk)

- `List.shrink()` now aborts when the new length is negative, as it already did
  for a length greater than the current one. (by @chiliec)

- Indexing a `Tuple` with a negative or out-of-bounds index is now a
  compile-time error with a clear message. (by @martinvuyk)

- `FastMathFlag` now conforms to `Writable`, so you can print a flag or pass it
  to `String()` and `repr()`. (by @msaelices)

### Interior origins

More standard library APIs now return references, pointers, spans, and
iterators that carry an *interior origin* of the value they point into,
instead of the value's own origin. Reassigning the value, or calling a
`mut self` method on it, invalidates them. Code that uses one afterward is now
a compile-time error; before, it compiled and read freed or destroyed memory.
These APIs now return interior origins:

- `List.unsafe_ptr()`, and `Span(list)`, which also converts a `List` to a
  `Span` implicitly.
- `String.unsafe_ptr()`, `String.unsafe_ptr_mut()`, `as_c_string_span()`,
  `split_at_grapheme()`, and the `String` iterators, such as `codepoints()`
  and `bytes()`.
- `StringSpan(string)`, which also converts a `String` to a `StringSpan`
  implicitly.
- `Optional.value()`, `Optional.unsafe_value()`, and `Optional.__getitem__()`.
- `OwnedPointer.ptr()` and `Variant.unsafe_get()`.
- The pointers and spans that `Allocation`, `ManagedAllocation`, and
  `ThinAllocation` return.

Most code that no longer compiles matches one of these patterns:

- A pointer or span held across a mutation, such as `append()`, that can
  reallocate.

  ```mojo
  var p = list.unsafe_ptr()
  var span: Span[Int, _] = list
  list.append(4)
  print(p[])  # error: use of invalidated interior reference 'list["element"]'
  print(span[0])  # error: use of invalidated interior reference 'list["element"]'
  ```

- A reference used after its owner is reassigned.

  ```mojo
  ref i = opt.value()
  opt = None
  print(i)  # error: use of invalidated interior reference 'opt["value"]'
  ```

- A string mutated while one of its iterators is in use.

  ```mojo
  # error: use of invalidated interior reference 's["bytes"]'
  for c in s.codepoints():
      s += String(c)
  ```

- A span of a `List` or `String` whose type names the owner's own origin,
  such as `Span[Byte, origin_of(list)]`, `StringSpan[origin_of(s)]`, or a
  `Span[T, o]` return type where `o` is the origin of a `ref[o]` list
  argument. Leave the origin unbound (`Span[Byte, _]`), take a `Span` argument
  instead of the list, or declare the type as `type_of(Span(list))`.

  ```mojo
  # error: invalid call to '__init__': lacking evidence to prove correctness
  var span: Span[Byte, origin_of(list)] = list

  def to_span[o: Origin](ref[o] list: List[Byte]) -> Span[Byte, o]:
      return Span(list)  # error: lacking evidence to prove correctness
  ```

- An assignment to a string from an expression that reads a span of the same
  string, such as `s = "0" + s`. Assign the result to a new variable first.

  ```mojo
  # error: aliasing values passed immutably to 'other' argument and
  # constructed as a result in '__add__' call
  s = "0" + s

  var padded = "0" + s
  s = padded^  # OK
  ```

## GPU programming

- Added the `apple-m6` and `apple-m6-metal4` accelerator targets, and
  `CompilationTarget.is_apple_m6()` to `std.sys`. Apple M6 GPUs are now
  detected automatically, so you no longer need to pass
  `--target-accelerator=apple-m5` on M6 hardware.

- `compile_options` now reports an error for LLVM codegen flags such as
  `frame-pointer=all`, which it accepted before without effect. The only
  codegen flag that had an effect, `denormal-fp-math-f32=<mode>`, still sets
  the f32 denormal mode of NVIDIA GPU kernels, and other targets now reject it.

- `Bool`, `Scalar` (including `Int`), `String`, `StringSpan`, and
  `StringLiteral` now conform to `ConvertibleToPython`, so they can be passed
  to generic code bounded on that trait. The dedicated `PythonObject`
  constructors for these types are removed; implicit conversion still works
  through the single `ConvertibleToPython` constructor.
  `ConvertibleToPython` gains an associated `ConversionToPythonErrorType`
  (default `Never`), so conversions that cannot fail, such as `Bool` and
  `Scalar`, stay non-raising, while `String` conversions keep raising
  `Error`. This is a breaking change. If a conversion is non-raising, the
  `raises` effect can be removed from the `ConvertibleToPython` constructor.
  If a conversion is raising, an error type must be assigned to
  `ConversionToPythonErrorType`. (by @christoph-schlumpf)

## Tooling changes

- `mojo build` and `mojo run` can now report what elaboration produced, to
  show which compile-time code makes a compile slow. `--elaboration-stats`
  lists each `comptime for` loop with its iteration count and the operations
  its unrolled iterations produced. It also lists the calls that compile-time
  evaluation made to the interpreter, summed by function and by call site,
  with their cache hits and the CPU time spent interpreting. The
  report has one part for each pipeline that elaborated: the host and each
  accelerator target. This option is hidden; use `--help-hidden` to list it.

  Like the timing reports, the report prints as text to stderr by default.
  `--timing-json` prints it as JSON instead, under an `elaboration` key, and
  `--timing-file` writes it to a file instead of stderr. If the compilation
  hits the cache, elaboration is skipped and nothing is reported. Clear
  compilation cache or point `MODULAR_CACHE_DIR` at an empty directory
  to get a full report.

- `mojo build` and `mojo run` have a new hidden `--parser-stats` option that
  reports the time the parser spends to resolve each declaration, to show
  which declarations make parsing slow. Each declaration's time excludes the
  resolutions it caused, so the times add up to the total parse time. The
  report uses the same output options as `--elaboration-stats`.

- Between October 1 and December 9, 2026, the Mojo compile for six MAX
  models became 1.75x to 7.34x faster on a 128-vCPU machine. Kimi K2.5's
  Mojo compile time fell from 461.2 seconds to 62.8 seconds. The compiler now
  runs more of its work in parallel and caches results it needs more than
  once. Part of the gain comes from MAX handing the compiler less code for
  each model.

- `mojo precompile` may now take a `--namespace` option to allow it to bake the
  provided namespace into the package. A package `pkg` built with `--namespace
  foo.bar` must be placed at `foo/bar/pkg.mojoc` and imported as `foo.bar.pkg`.
  While precompiling, the package may refer to itself both by `pkg` and by
  `foo.bar.pkg`. Both paths resolve to the source being compiled.

- On macOS, a Mojo program that crashes, whether built with `mojo build` or
  run with `mojo run`, no longer leaves a system crash report in
  `~/Library/Logs/DiagnosticReports`. Under `mojo run` the report named
  `mojo` and held none of the program's frames. To get reports back, set the
  `max-debug.macos-crash-report` config key, for example with
  `MODULAR_DEBUG=macos-crash-report` or
  `MODULAR_MAX_DEBUG_MACOS_CRASH_REPORT=true`.

- Compiling and precompiling Mojo code is faster: the compiler now skips
  parameter rewrites that can't change a value, which made `mojo precompile` of
  the standard library and kernel packages about 1.21x faster with identical
  output.

- Fixed several `mojo` CLI options that were accepted but ignored: `mojo debug`
  now forwards target options such as `--target-cpu` and `--target-accelerator`
  to the program it runs, `mojo run` now handles `--print-effective-target`,
  `--print-supported-targets`, `--print-supported-cpus` and
  `--print-supported-accelerators`, and `mojo precompile` now honors
  `--warn-on-unstable-apis`.

- When a program run with `mojo run` crashes, `mojo` now terminates with the
  program's signal instead of exiting with status 1, so the caller sees which
  signal ended the program.

- Deeply nested expressions, such as thousands of nested parentheses or a
  generated sum with thousands of terms, no longer crash the compiler or the
  language server with a stack overflow. The compiler now reports an error past
  1,000 levels of nesting; the new `--max-expr-nesting-depth` option changes the
  limit.

- Error messages and generated API docs now keep type aliases instead of
  expanding them, so signatures that use large aliases stay readable.

- Mojo can now build Apple GPU (Metal) kernels on hosts without the Metal
  toolchain installed: it packages the metallib itself when `xcrun metal` is
  unavailable. Set `MODULAR_METAL_INTREE_METALLIB=1` to use this path even when
  the toolchain is present.

- `mojo doc` now accepts a `--namespace` option, matching `mojo precompile
  --namespace`, so you can document a package that imports itself through a
  namespace (for example, `foo.bar.pkg`). Generated doc paths include the
  namespace.

- Code completion and signature help in the Mojo language server are now much
  faster in large files. For example, dot completion in a 60-function file
  dropped from about 316 ms to 20 ms.

## Removed

- `EnumLike`, an unstable trait, moved from `std.builtin.enum_like` (with
  `KGENString`) to the private module `std.builtin._enum`, and the prelude no
  longer exports it.
  A type that conforms to it by hand imports it from there:

  ```mojo
  from std.builtin._enum import EnumLike  # was in the prelude

  struct Kind(EnumLike, TrivialRegisterPassable):
      ...
  ```

- Legacy closures are removed. The `capturing` function effect and the
  `@__parameter` (and `@parameter`), `@__copy_capture`, and
  `@__move_capture` decorators are now errors. Declare a nested function's
  captures in a capture list instead, and pass the closure as a value:

  ```mojo
  def apply[F: def(Int) -> Int](f: F, x: Int) -> Int:
      return f(x)

  def main():
      var offset = 10
      def add(x: Int) {var offset} -> Int:  # was @__copy_capture(offset)
          return x + offset
      print(apply(add, 1))
  ```

  A function passed as a compile-time parameter must now be `thin`, for
  example `[f: def(Int) thin -> Int]`.

- `SIMD.shuffle()` no longer takes its mask as an `IndexList`. Pass the lane
  indices as parameters, as in `v.shuffle[3, 2, 1, 0]()`, or pass a mask
  computed at compile time as an `Array[SIMDLength, N]`:

  ```mojo
  def reverse_mask[n: Int]() -> Array[SIMDLength, n]:
      var mask = Array[SIMDLength, n](fill=0)
      for i in range(n):
          mask[i] = n - 1 - i
      return mask^

  def main():
      var v = SIMD[DType.int32, 4](1, 2, 3, 4)
      print(v.shuffle[reverse_mask[4]()]())  # [4, 3, 2, 1]
  ```

- `CompiledFunctionInfo` no longer has `num_captures`, `capture_sizes`, or
  `populate` members. Kernels can no longer capture implicitly, so these
  were always empty.

- The AMD-only intrinsics `readfirstlane()`, `sendmsg()`, and
  `implicitarg_ptr()` moved from `std.sys.intrinsics` to `max.gpu.intrinsics`,
  next to the other vendor-specific GPU intrinsics. Import them from there
  instead. `std.sys.intrinsics.ballot()` is removed; use
  `max.gpu.primitives.warp.vote()`, which works on every GPU vendor.

- The `Powable` and `CeilDivableRaising` traits are removed. A type that
  defines `__pow__()` still supports the `**` operator without conforming to a
  trait, and `pow()` now takes `SIMD` values only. Nothing conformed to
  `CeilDivableRaising`, so the raising `ceildiv()` overload is removed too.

- Removed APIs that were deprecated in Mojo 1.1 or earlier. Use the
  replacement in each case:

  - The `UnsafePointer` alias and the `std.memory.unsafe_pointer` module that
    defined it. Use `Pointer`.

  - The `Pointer` methods `load()`, `store()`, `strided_load()`,
    `strided_store()`, `gather()`, `scatter()`, `free()`, `bitcast()`,
    `address_space_cast()`, and `take_pointee()`. Use their `unsafe_`-prefixed
    spellings, such as `unsafe_load()`.

  - `Pointer.mut_cast()`. Spell the mutability in the pointer type
    (`ImmPointer` or `MutPointer`), or use `unsafe_mut_cast()`.

  - Subtracting an integer from a `Pointer` and the `+=` and `-=` operators.
    Use `unsafe_offset()`. Adding an integer and positional indexing such as
    `ptr[i]` remain deprecated.

  - `memmove()`. Use `unsafe_memmove()`.

  - The `alloc[T](count)` overload. Use `alloc(Layout[T](length=count))`,
    which returns an `Allocation`, or `unsafe_alloc[T](count)` for a raw
    pointer.

  - `is_trivially_movable()`, `is_trivially_copyable()`, and
    `is_trivially_deletable()`. Use the `std.traits` predicates
    `is_trivially_movable[T]`, `is_trivially_copyable[T]`, and
    `is_trivially_deinitable[T]`, without call parentheses.

  - The `CStringSlice` alias and `as_c_string_slice()` on `String`,
    `StringSlice`, and `StringLiteral`. Use `CStringSpan` and
    `as_c_string_span()`.

  - `unsafe_ptr()` on `ArcPointer`, `OwnedPointer`, `CStringSpan`, and
    `StringLiteral`. Use `ptr()`.

  - `String.capacity()` and `String.reserve()`. Use `capacity_bytes()` and
    `reserve_bytes()`.

  - `Tuple.element_types` and `VariadicPack.element_types`. Use `Ts`.

  - The `AnyType` and `Deinitable` aliases in `std.builtin.anytype`, and the
    `Movable`, `Copyable`, and `ImplicitlyCopyable` aliases in
    `std.builtin.value`. These traits live in `std.traits` and are still
    exported from the prelude.

- Removed APIs that were deprecated in Mojo 1.2. Use the replacement in each
  case:

  - The `std.sys.info` functions `is_triple()`, `is_little_endian()`, and
    `is_big_endian()`. Use `CompilationTarget.is_triple()`, and compare
    `Endian.native()` with `.little` or `.big`.

  - The pointer-and-length `hash()` overload. Use `hash_bytes()`, which takes
    an `ImmSpan[Byte]`.

  - `String.isspace()` and `StringSpan.isspace()`. Use
    `is_ascii_whitespace()`.

- Removed `default_accelerator()` from `std.sys`, along with
  `CompilationTarget.default_accelerator()`, `CompilationTarget.from()`, and
  `CompilationTarget.from_gpu_arch()`. Resolving the `--target-accelerator`
  target is now handled by the `max.gpu.host` package.

## Fixed

- Fixed a hang in `gcd()` when an input is `Int.MIN`. Contributed by
  [@MSedgeMC](https://github.com/MSedgeMC) in
  [#7980](https://github.com/modular/modular/pull/7980).

- The compiler now rejects a call that passes a container immutably along with
  one of its elements mutably, such as `f(items, items[0])` where the second
  argument is `mut`. This was unsound and could be used to read dangling data.

- A `@deprecated` method that satisfies a trait requirement no longer emits a
  deprecation warning at the struct's conformance list. The warning now fires
  only where the method is called directly.

- `VariadicPack` now conforms to `Writable` when all of its element types do,
  so a pack can be passed to `print()`, `String()` and `repr()`.

- `find()` and `rfind()` on `String`, `StringSpan` and `StringLiteral` now
  honor `start` when the substring is empty. `"abc".find("", 2)` returns `2`
  instead of `0`, and both methods return `None` when `start` is past the end
  of the string. (by @dhruvilmehta, @Antony-mcw)

- A bare `raise` in an `except` block no longer crashes the compiler when
  building with debug info.

- `std.ffi.c_pid_t` is now `c_int` instead of `Int`, matching the 32-bit C
  `pid_t` on Linux and macOS. As an `Int`, a `-1` returned by a function such
  as `waitpid()` read back as a large positive number, so checks for `-1` or a
  negative result never fired.

- On Apple GPUs, building a `SIMD` from device-buffer elements in a kernel, as
  in `SIMD[DType.float32, 2](src[i], src[i])`, no longer reads zeros.

- References to enum or union payloads bound by `match` or `if case`, including
  `Optional`'s, are now invalidated when the subject is reassigned. The
  compiler now rejects a use of such a reference afterward; before, it compiled
  and read a destroyed or replaced payload.

- [#7715](https://github.com/modular/modular/issues/7715) - Optimized builds
  no longer read an undefined value from a `TrivialRegisterPassable`
  variable after a store to one of its fields.

- `SIMD.slice()` no longer passes `llvm.vector.extract` an offset that is not
  a multiple of the output width, which LLVM rejects. A wide slice at such an
  offset, like `slice[16, offset=8]()` on a 32-element vector, now takes the
  element-wise path, and aligned slices narrower than the target's native
  vector width, such as the halves `split()` returns for small vectors, now
  use the intrinsic.

- The halves that `SIMD.split()` returns now have a concrete width, so they
  compare with a plain `SIMD` type such as `SIMD[DType.int32, 2]`. To support
  this, `SIMDLength` now has a `//` operator that returns a `SIMDLength`.
  (by @Mani-offl)

- `**` with an integer exponent no longer truncates the exponent to 32 bits, so
  `Float64(2.0) ** Int64(4294967296)` is now `inf` instead of `1.0`, and
  `Float64(2.0) ** Int32.MIN` is now `0.0` instead of `1.0`. (by
  @jayhemnani9910)

- Floating-point `divmod(x, 0.0)` now returns `(inf, nan)`, `(-inf, nan)` or
  `(nan, nan)`, matching `x // 0.0` and `x % 0.0`, instead of `(0.0, 0.0)`.
  Integer `divmod` with a zero divisor still returns `(0, 0)`. (by
  @Antony-mcw)

- Fixed rejection of negative integer and floating-point literals in `match`
  patterns. (by @a-tarasyuk)

- A `comptime if conforms_to(T, Deinitable)` guard now correctly refines `T`
  and deinits it after its last use.

- Building a `SIMD` value from a list literal with the wrong number of elements
  is now a compile-time error. Previously, `var x: Int = [1, 2, 3, 4]` compiled
  and kept only the first element.

- Printing a `Float32` or `Float64` now produces the shortest decimal that
  rounds back to the same value, with ties rounded to even. Previously about
  one `Float32` in 200 printed a decimal that parsed back to a neighboring
  value (for example, `33560532.0` printed as `33560530.0`), and values
  exactly halfway between two shortest decimals, such as `3.37890625`, rounded
  up instead of to even.

- `atol()` now rejects a number that ends in an underscore when whitespace
  follows it, as it already did without the whitespace. Previously
  `atol("9_ ")` returned `90`.

- `Process.run()` now passes the child process the arguments it was given.
  Arguments built at run time, such as `String("a") + String(i)`, reached the
  child as repeated copies of the last argument or as freed memory.

- Fixed a bug where a function that modified the elements of a `mut` variadic
  pack (`mut *args: *Ts`), or of a `VariadicPack` with mutable elements, could
  leave the values passed to it unchanged.

- `input()` no longer raises `EOF` after the first line when stdin is a pipe
  or redirected file. (by @Alex-Wengg)

- [#7935](https://github.com/modular/modular/issues/7935) - `input()` no longer
  drops the last character of the input when it doesn't end with a newline.
  (by @helehex, @soraros)

- `std.sys.exit()` is now declared `-> Never`, so a function with a return type
  can end in a call to `exit()` without a trailing `return`. (by
  @Alex-Wengg)

- [#7339](https://github.com/modular/modular/issues/7339) - Mojo now keeps
  compilation caches that another installed Mojo or MAX still uses.
  MAX, the `mojo` CLI and projects on different Mojo versions can now share one
  cache directory. A process can still lose its cache if its Mojo install is
  replaced while it runs.

- `Dict`, `StringDict`, `Deque`, `LinkedList` and `List.insert()` now accept
  elements whose type names a mutable origin, such as
  `Pointer[Int, origin_of(x)]`, as `List.append()` already did. Inserting one
  was rejected as aliasing the collection.

- `FileHandle` can now read and write more than 2 GiB at once on macOS, instead
  of raising `Invalid argument` or aborting. (by @Alex-Wengg)

- [#7669](https://github.com/modular/modular/issues/7669) - At compile time,
  `unsafe_memmove()` is fixed. `List.insert()` evaluated at compile time no
  longer repeats the element at the insertion point, and `List.insert()` and
  `List.pop(i)` now work on lists such as `List[String]`.

- A NUL byte (`\0`) in the literal text of a t-string is now kept as text.
  Previously it ended the literal segment early, so `t"a\0b{x}"` with
  `x = "ls"` produced `alsb` instead of `a\0bls`. (by @question667)

- Fixed the lifetime checker to now invalidate uses of an interior reference
  after its owner was mutated through a type holding the origin as a parameter.
  This includes closures which capture `mut` data.

- [#7759](https://github.com/modular/modular/issues/7759) - A variable whose
  last use in a loop is an assignment to one of its fields (`v.field = x`) is
  now destroyed once, after the loop. Previously it was destroyed at the end of
  every iteration and again after the loop, so later iterations wrote into a
  destroyed value, and a struct that owns memory, such as one with a `List`
  field, was freed more than once.

- Fixed `sinh()` and `cosh()` returning NaN or infinity for large finite
  inputs, and improved their accuracy for `float16`, `bfloat16`, `float32`,
  and `float64` inputs.

- Fixed `exp()` for `float64` inputs of large magnitude, which was accurate to
  only about 10 significant digits.

- [#7918](https://github.com/modular/modular/issues/7918) - The compiler now
  rejects initializing or assigning a value from a call whose result has a
  wider origin than the destination.

- A program that crashes under `mojo run` no longer makes `mojo` send a crash
  report of itself to Modular.

- [#7761](https://github.com/modular/modular/issues/7761) - A float literal
  between half the smallest subnormal and the smallest subnormal of its target
  type, such as `Float32(1e-45)` or `Float64(4.9e-324)`, now rounds to the
  smallest subnormal instead of to zero. (by @Robertboy18)

- Fixed a compiler crash on Apple GPUs when a kernel floor-divided a 64-bit
  `Int` by a constant, which also caused every Metal kernel that printed an
  `Int` to fail at pipeline creation.

- [#7819](https://github.com/modular/modular/issues/7819) - An error raised in a
  `try` body, `except` handler, or `finally` block now keeps its original type
  as it propagates through `finally`, so enclosing typed `except` clauses catch
  it and a function declared `raises E` can raise `E` from a `finally` block.

- [#7767](https://github.com/modular/modular/issues/7767) - A pattern that mixes
  `ref` and `var` bindings on a temporary tuple no longer leaves the `ref`
  bindings pointing at uninitialized storage. Owned elements are copied when the
  type supports it; otherwise, Mojo reports an error.

- [#7614](https://github.com/modular/modular/issues/7614) - `var` patterns in
  `while case` conditions can now move non-copyable payloads out of a temporary
  subject, instead of requiring a copy.

- [#7830](https://github.com/modular/modular/issues/7830) - A value refined by a
  compile-time condition or assertion is now destroyed correctly when only one
  of its fields is accessed. Previously, Mojo could skip the destructor when
  that field's type was trivial.

- Compile time no longer grows quadratically with the size of a list literal.

- [#7962](https://github.com/modular/modular/issues/7962) - `MaybeUninit` no
  longer lets the optimizer assume its storage is initialized, which could
  miscompile code that holds uninitialized memory in a `MaybeUninit`.

- `upper()` and `lower()` now apply all unconditional Unicode special-casing
  mappings, so `"ᾳ".upper()` is `"ΑΙ"` and `"İ".lower()` keeps its combining dot
  above. `isupper()` and `islower()` now return `False` for titlecase letters.

- Converting a non-empty `OptionalReg[T]` to `Optional[T]` no longer produces an
  empty `Optional` for element types such as `Int`.

- Errors from reading a file with `Path.read_bytes()` now include the file's
  path, as errors from opening it already did.

- Fixed a compiler crash in `__functions_in_module()`, used by
  `TestSuite.discover_tests()`, that could appear or disappear after unrelated
  edits to a test file.

- `sqrt()`, `rsqrt()`, `recip()`, `exp2()`, `exp()`, `tanh()`, `sin()`, and
  `cos()` can now be evaluated at compile time inside NVIDIA and AMD GPU
  kernels, as in `comptime scale = rsqrt(Float32(128))`. Compile-time evaluation
  of `sqrt()`, `sin()`, `cos()`, and other math functions now also works for
  `Float16` and `BFloat16` values.

- Optimized builds no longer lose the over-alignment that `@align` gives a
  struct when the struct is stored in a local variable.

- Fixed several mismatches with the C calling convention in `external_call()`
  and `abi("C")` functions that could make C code read garbage values. Variadic
  arguments now get C's default argument promotions (a `Float32` is passed as a
  `double`), integers narrower than `int` are sign- or zero-extended, empty
  structs no longer take an argument slot, and structs that don't fit in the
  remaining registers, unions, and structs with trailing padding are now passed
  the way C passes them on x86-64 and arm64 (including variadic float aggregates
  on macOS).

- Importing a precompiled package that was built under a different output name
  or with `--namespace` no longer crashes the compiler when the package uses
  trait compositions.

- A function whose variadic pack is followed by keyword-only arguments, such as
  `def f(*args: *Ts, tag: Int)`, can now be converted to a matching function
  type.

- Forwarding a local `VariadicPack` with `f(*p)` no longer crashes the compiler
  when `p` was reassigned or initialized through an `out` argument.

- [#7363](https://github.com/modular/modular/issues/7363) - Compile time no
  longer grows quadratically with program size when lowering direct calls.

- [#7296](https://github.com/modular/modular/issues/7296) - A struct whose field
  type refers back to the struct no longer fails to compile depending on the
  order in which the structs are defined.

- List patterns in `match` and `if case` now accept nested subpatterns, such as
  `case [{f0 = 1, f1 = x}]`. Previously, anything other than a literal or
  capture inside a list pattern crashed the compiler.

- A `raise` in unreachable code inside a `try` body, such as `if False: _ =
  g()`, no longer crashes the compiler.

- A default function parameter that refers to an associated comptime value no
  longer crashes the compiler.

- A closure that returns a value whose type isn't `Movable` now compiles.

- Fixed a miscompilation of closures that return a reference.

- A trait that refines another trait and supplies a default for one of its
  associated comptime values no longer crashes the compiler.

- `conforms_to()` now returns the correct result for closure types.

- Passing a function where a closure type expects arguments that name an
  associated comptime value through a parameter, such as `def(T.E) -> Int`, no
  longer fails to compile.

- Integer division or remainder by zero during compile-time evaluation now
  reports an error instead of crashing the compiler.

- Calling a static method through a parametric `comptime` alias, such as
  `A.foo(Tag[2]())` where `comptime A[a: Int] = S[a, a + 1]`, now infers the
  alias parameters correctly.

- Fixed an intermittent "concretized parameter expression in attribute is null"
  error when compiling with `--debug-level full`.

- Fixed a compiler crash that hid a failed `comptime assert`. The compiler now
  reports the failed constraint.

- Fixed a miscompile where a call that passed a struct by memory through the C
  ABI could free the argument's copy before the callee read it.

- Fixed a compiler crash when the same value is passed to more than one argument
  of a call.

- Calling `copy()` on a closure in generic code no longer fails with "failed to
  locate witness entry 'copy($0)'".

- Fixed a compiler crash when a function in a call cycle failed to compile. The
  compiler now reports the error.

- Fixed a compiler crash on an `if` or `match` branch that runs a loop and then
  exits with `break`, `continue`, or `return`.

- Fixed exponential compile time for an `@inline(.always)` function whose
  signature uses a chain of `comptime` aliases.

- Executables built with `mojo build --sanitize thread` no longer abort before
  `main()`, and ThreadSanitizer no longer reports false races in the Mojo
  runtime.

- A closure can now mutate a trivially copyable value it captures by copy, such
  as `n` in `def closure() {var n} -> Int: n += 1`. Previously the compiler
  rejected the mutation.

- Fixed a compiler crash when awaiting a coroutine that raises.

- Fixed a false compile error when a closure captures a value whose type carries
  an interior origin, such as a `Span` returned by `String.as_bytes()`.

- Fixed a miscompile where a call that passes a locally built variadic argument
  could read freed stack memory.

- Fixed incorrect code generation when an `elif` branch that can never run ends
  in an abort.

- Fixed a compiler crash when a struct stores a field whose type is a function
  type parameter, such as `struct Holder[F: def(var Int) -> Int]` with `var f:
  Self.F`.

- Fixed a compiler crash when a trait method takes a compile-time parameter
  whose type is a struct with parameters that other parameter types depend on.

- A type that names an origin through a named `Origin` parameter now converts to
  the same type spelled with an equivalent `origin_of()` expression, and vice
  versa. Previously this failed, for example when returning an iterator from an
  associated type.

- Fixed `mojo doc` on precompiled (`.mojoc`) packages, which could crash when
  the package's doc strings had warnings, or report a spurious "invalid
  redefinition" error.

- Fixed false "uninitialized value" errors on struct fields whose type is an
  associated type, and on a nested origin through such a field after a sibling
  subfield is moved.

- Code after an early `return` inside a `comptime if` is no longer instantiated
  when it is nested in another scope. Previously it could fail constraints or
  recurse on unreachable code.

- [#7435](https://github.com/modular/modular/issues/7435) - A parametric
  `comptime` alias whose body is an unbound type is now consistently reported as
  an error.

- Parameters created by auto-parameterizing a parametric struct type now inherit
  the constraints that the struct defines on those parameters, like other
  auto-parameterized parameters.

- Fixed a compiler error when calling a trait method through a trait bound when
  the method takes a `Tuple` whose length or element types depend on both `Self`
  and one of the method's own parameters; the call now finds the conforming
  type's implementation.

- A struct field whose type contains the enclosing type, such as
  `ArcPointer[Self]`, is no longer rejected as not `Deinitable`. Mutually
  recursive types that hold an `ArcPointer` to each other also compile, and the
  empty `__deinit__()` workaround is no longer needed.

- The compiler no longer hangs on a struct that contains itself by value through
  a generic wrapper. It now reports that the struct must not contain itself by
  value and suggests storing the recursive field behind a pointer.

- [#7644](https://github.com/modular/modular/issues/7644) - On Apple silicon,
  `mojo run` no longer crashes with a "Duplicate external symbol" error when two
  functions call the same runtime library routine, such as `memset`.

- A `match` on an `EnumLike` type whose `_enum_case_names` cannot be evaluated
  now reports the evaluation error instead of crashing the compiler.

- An integer stored over a function value at compile time, for example in a
  `List[Variant[Callback, Int]]`, now reads back correctly in a later `comptime`
  evaluation instead of reading as `0`.

- `tanh()` now returns correctly rounded results for every `bfloat16` and
  `float16` input on CPU and AMD GPUs. Previously, up to 70% of 16-bit results
  were off on some hardware.

- Fixed a compiler crash when an error message printed an origin that came from
  a trait's `comptime` origin member, such as `Self.o` in a generic function.

- Fixed a compiler crash that could occur when reporting a diagnostic whose
  source range pointed outside the source file. The compiler now prints the
  original error message.

- [#7880](https://github.com/modular/modular/issues/7880) - `hypot()`,
  `gamma()`, `j1()`, `scalb()`, and `remainder()` can now be evaluated at
  compile time in Apple GPU kernels.

- A witness lookup guarded by `conforms_to()`, such as `conforms_to(T, Movable)
  and downcast[T, Movable].x`, no longer fails to compile for a type that
  doesn't conform. Branches that fold away are no longer diagnosed for missing
  conformances.

- `get_function_name()` now returns the name of the original function when that
  function is passed through a parameter of variadic function type such as
  `def(*args: *Ts) thin`. Previously it returned a generated thunk name that
  spelled out the variadic signature.

- Fixed slow compilation of code that uses deeply nested parametric types, when
  overload resolution rejects candidates. Diagnostics for rejected overloads no
  longer add compile time unless they are reported.

- Fixed a crash (`SIGABRT` on macOS) when a program run with `mojo run` forks
  and the child process returns from `main()`. The child now exits with the
  program's result without running the compiler's teardown.

- Fixed `BitSet[0]` reporting a length of 64 after `set_all()`, `toggle_all()`,
  or a truncating resize to size 0. It now stays empty.

- `modf()` and floating-point `**` now work at compile time for large values (at
  least `2**53` for `Float64` or `2**24` for `Float32`), instead of failing to
  compile. (by @Antony-mcw)

- `IntervalTree.search()` no longer misses intervals that overlap the query.
  (by @Mani-offl)

- A `Deque` built from a list literal or variadic arguments with a power-of-two
  number of elements, 64 or more, now works. Previously `len()` returned `0` and
  the elements were lost. (by @Mani-offl)

- `lcm()` on a list or variadic arguments now returns a non-negative result when
  the only value is negative, as in `lcm(-4)`. (by
  @LokeshReddyOVS-MCW)

- `TemporaryDirectory` now removes symbolic links inside the directory when it
  cleans up, instead of failing to delete the directory. (by
  @obadafidii)

- `min()` and `max()` of `Int` or `UInt` values now work at compile time when
  one value fits in 32 bits and the other doesn't, as in `comptime a = min(11, 1
  << 40)`, instead of failing to compile. (by @Muhammed-Shiyas-MCW)

- On macOS arm64, passing a C struct of 1 to 4 bytes on the stack to an external
  C function no longer shifts the arguments that follow it. (by
  @SultanovAR)

- Fixed a miscompilation in optimized builds where a loop that updated state,
  such as appending to a `List`, before a conditional `break` could write to
  freed memory. (by @winding-lines)

- Building a `SIMD[DType.int, N]` or `SIMD[DType.uint, N]` from values at
  compile time, as in `comptime v = SIMD[DType.int, 2](3, 4)`, no longer fails
  to compile. (by @Muhammed-Shiyas-MCW)

- An awaited coroutine that suspends more than once no longer resumes at its
  first suspension point again and loops forever. (by @Mr-Leshiy)

- `--march` and `--mcpu` now set the CPU and features used to generate code.
  Previously, code generation still used the host CPU and features.
  (by @Robertorosmaninho)

- The compiler now reports an error instead of crashing when an empty parameter
  list is applied to a parametric `comptime` declaration whose inferred variadic
  parameter depends on an unbound parameter. (by @YidaWeng)

- Fixed a "does not dominate this use" compile error in optimized builds for
  some loops whose exit code destroys a value, such as a `PythonObject`, inside
  an `if` statement. (by @Muhammed-Shiyas-MCW)

- The Mojo language server no longer crashes on code completion when a function
  with arguments from a precompiled package's `__init__.mojo` is in scope.
  (by @obadafidii)

- Tuple patterns over a parametric `Tuple[*Ts]` in generic code, such as
  `comptime (a, b) = t` or `comptime for (a, b) in ...`, now report an error
  instead of crashing the compiler. (by @Shiyas-N)

- `BitSet.set()`, `clear()`, `toggle()`, and `test()` now abort on a negative
  index, as documented, instead of accessing memory before the set's storage.
  (by @0xamlab)

- On x86-64, passing a C struct of up to 16 bytes to or from an external C
  function now uses the same registers as C for struct members such as float
  arrays, empty structs, and integer `SIMD` fields. (by @SultanovAR)

- `Span.reverse()` now reverses spans of every length correctly. Previously,
  lengths such as 2, 5, and 6 gave wrong results. (by
  @jayhemnani9910)

- `Deque.extend()`, `Deque.extendleft()`, and `Deque(elements=)` no longer crash
  when given an empty `List`. (by @jayhemnani9910)

- `Pointer.unsafe_gather()`, `unsafe_scatter()`, `unsafe_strided_load()`, and
  `unsafe_strided_store()` no longer fail with `CUDA_ERROR_ILLEGAL_ADDRESS` on
  pointers to GPU shared memory. (by @khushidahi, @hardikkgupta)

- On Apple GPUs, kernels built with `-O0` and debug info no longer fail to
  launch. (by @a-tarasyuk)

- Compiling code that uses large unions, such as deeply nested `Optional` types,
  is much faster, especially on arm64 macOS. (by @bodiam)

- Appending to a copy of a `String` no longer doubles its capacity each time the
  buffer is shared, which could make repeated appends to copies request huge
  allocations and abort. (by @amarbarosys)

- `splitlines()` no longer treats a tab character as a line break, matching
  Python's `str.splitlines()`. (by @jayhemnani9910)

- An `if` statement whose branches are all empty no longer skips evaluating its
  `elif` conditions, so side effects in those conditions now run. (by
  @a-tarasyuk)

- In optimized builds, the `else` clause of a `for` loop over a `range()` no
  longer gets skipped when the loop body has code before a `break`.
  (by @a-tarasyuk)

- The compiler now reports an error instead of crashing when a user-defined
  trait is used as a variadic type. (by @a-tarasyuk)

- The compiler no longer warns that a self-recursive call causes an infinite
  loop when the function ends the recursion with a `for` or `while` loop.
  (by @ethqnol)

- Shifting by a constant amount outside the operand's bit width now produces an
  error that names the shift amount, the valid range, and the type, instead of
  an internal elaborator error. (by @0xamlab)

- A nested `match` statement no longer crashes at run time after one of its
  cases matches. (by @a-tarasyuk)

- Floating-point `!=` and `SIMD.ne()` now return `True` when either operand is
  NaN, so `ne()` always matches `~eq()`, and `Bool()` of a NaN scalar is now
  `True`. (by @ethqnol)

- Storing an over-aligned struct no longer emits stores that assume too high an
  alignment, which could crash or miscompile on some targets. (by
  @bgreni)

- `mojo format` no longer inserts spaces after `*` in function-type expressions,
  so `*args: *Ts` stays unchanged. (by @a-tarasyuk)
