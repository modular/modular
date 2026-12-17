---
title: Mojo nightly
---

This version is still a work in progress.

## Highlights

## Documentation

## Language enhancements

- The `abi()` function effect now takes a `CallingConvention`, so you can
  write `abi(.c)` or `abi(.mojo)`. The operand can be any compile-time
  expression that folds to a concrete value, such as a `comptime` alias. It
  can't depend on a parameter, because the calling convention is part of the
  function type. `CallingConvention` converts implicitly from the string
  literals `"C"`, `"c"`, `"Mojo"` and `"mojo"`, so `abi("C")` and
  `abi("Mojo")` still work.

- `if`, `comptime if`, and `guard` now support semicolon-separated
  condition clauses that mix Boolean conditions and `case` patterns. Clauses
  evaluate left to right, and successful pattern bindings are available to
  later clauses and the successful path.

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
  - `Layout`
  - `List`
  - `ManagedAllocation`
  - `Span`
  - `String`
  - `StringSpan`
  - `ThinAllocation`

  Don't depend on this size. It relies on bit patterns that each type's current
  representation never uses, and that representation could change in the
  future.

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

  [naming-conventions]: https://github.com/modular/modular/blob/mojo/v1.3.0/Mojo/docs/contributing/stdlib/code-style.md#identifier-naming-conventions

- `Dict` and `Set` now take a `HasherBuilder` parameter instead of a `Hasher`.
  `HasherBuilder` is a new trait used to build `Hashers` from some
  initialization state. The default for `Dict` and `Set` is
  `DefaultHashBuilder[DefaultHasher]`, which is zero sized and zero initializes
  the hasher. This change will allow randomly seeding the hasher state in the
  future to avoid DoS attacks.

- An optional mutable pointer now implicitly converts to an optional
  immutable pointer, as `Pointer` does.

- Added `normpath()` to `std.os.path`, matching Python's `os.path.normpath()`.
  Contributed by [@BlueDestination](https://github.com/BlueDestination) in
  [#7342](https://github.com/modular/modular/pull/7342).

- Added `Path.devnull()`, which returns the path to the platform's null device
  (`/dev/null` on Linux and macOS), so code doesn't need to hardcode it.

- Added a builtin `filter()`, which takes an iterable and a predicate closure
  and yields the elements the predicate accepts:
  `filter(items, lambda (x: Int) -> Bool: x > 0)`.

- `take_while()` and `drop_while()` in `std.itertools` now take the predicate
  as an argument instead of a compile-time parameter, so it can be a closure
  that captures values. Write `take_while(items, pred)` instead of
  `take_while[pred](items)`.

- `Iterator` has a new `count()` method that consumes the iterator and returns
  how many elements it yielded, e.g. `iter(my_list).count()`. It is O(n); an
  iterator that knows its remaining length can override it.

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
  codepoint is a compile-time error. Contributed by
  [@Tharun-Kumar-McW](https://github.com/Tharun-Kumar-McW) in
  [#7444](https://github.com/modular/modular/pull/7444).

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

- `MaybeUninit` now conforms to `Copyable` instead of `ImplicitlyCopyable`
  when its element type is trivially copyable and movable. Copy it explicitly
  with `copy()`:

  ```mojo
  var uninit = MaybeUninit[Int]()
  var copy = uninit.copy()
  ```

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
  `ConversionToPythonErrorType`. Contributed by
  [@christoph-schlumpf](https://github.com/christoph-schlumpf) in
  [#6547](https://github.com/modular/modular/pull/6547).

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

## Fixed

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
  of the string. Contributed by [@dhruvilmehta](https://github.com/dhruvilmehta)
  in [#7451](https://github.com/modular/modular/pull/7451) and
  [@Antony-mcw](https://github.com/Antony-mcw) in
  [#7668](https://github.com/modular/modular/pull/7668).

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
  Contributed by [@Mani-offl](https://github.com/Mani-offl) in
  [#7805](https://github.com/modular/modular/pull/7805).

- `**` with an integer exponent no longer truncates the exponent to 32 bits,
  so `Float64(2.0) ** Int64(4294967296)` is now `inf` instead of `1.0`, and
  `Float64(2.0) ** Int32.MIN` is now `0.0` instead of `1.0`.

- Floating-point `divmod(x, 0.0)` now returns `(inf, nan)`, `(-inf, nan)` or
  `(nan, nan)`, matching `x // 0.0` and `x % 0.0`, instead of `(0.0, 0.0)`.
  Integer `divmod` with a zero divisor still returns `(0, 0)`.

- Fixed rejection of negative integer and floating-point literals in `match`
  patterns. Contributed by [@a-tarasyuk](https://github.com/a-tarasyuk) in
  [#7316](https://github.com/modular/modular/pull/7316).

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
  or redirected file.

- [#7935](https://github.com/modular/modular/issues/7935) - `input()` no longer
  drops the last character of the input when it doesn't end with a newline.
  Contributed by [@helehex](https://github.com/helehex) in
  [#4525](https://github.com/modular/modular/pull/4525) and
  [@soraros](https://github.com/soraros) in
  [#4548](https://github.com/modular/modular/pull/4548).

- `std.sys.exit()` is now declared `-> Never`, so a function with a return
  type can end in a call to `exit()` without a trailing `return`.

- [#7339](https://github.com/modular/modular/issues/7339) - Mojo now keeps
  compilation caches that another installed Mojo or MAX still uses.
  MAX, the `mojo` CLI and projects on different Mojo versions can now share one
  cache directory. A process can still lose its cache if its Mojo install is
  replaced while it runs.

- `Dict`, `StringDict`, `Deque`, `LinkedList` and `List.insert()` now accept
  elements whose type names a mutable origin, such as
  `Pointer[Int, origin_of(x)]`, as `List.append()` already did. Inserting one
  was rejected as aliasing the collection.

- `FileHandle` can now read and write more than 2 GiB at once on macOS,
  instead of raising `Invalid argument` or aborting.

- [#7669](https://github.com/modular/modular/issues/7669) - At compile time,
  `unsafe_memmove()` is fixed. `List.insert()` evaluated at compile time no
  longer repeats the element at the insertion point, and `List.insert()` and
  `List.pop(i)` now work on lists such as `List[String]`.

- A NUL byte (`\0`) in the literal text of a t-string is now kept as text.
  Previously it ended the literal segment early, so `t"a\0b{x}"` with
  `x = "ls"` produced `alsb` instead of `a\0bls`.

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
  smallest subnormal instead of to zero. Contributed by
  [@Robertboy18](https://github.com/Robertboy18) in
  [#7906](https://github.com/modular/modular/pull/7906).
