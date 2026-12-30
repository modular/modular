---
title: Mojo nightly
---

This version is still a work in progress.

## Highlights

## Documentation

## Language enhancements

- Struct fields may now have a default value:

  ```mojo
  @fieldwise_init
  struct Options:
      var retries = 3
      var verbose = False
      var name: String

      def __init__(out self):
          self.name = "local"
          self.verbose = True
  ```

  `Options()` calls the handwritten initializer. Both defaults are set
  before its body runs, so it only needs to set `name` and can override
  `verbose`.

  `Options(retries=5, name="batch")` calls the generated fieldwise initializer.
  Since `name` follows a defaulted field, all three arguments are keyword-only.
  `name` is still required, and `verbose` stays `False`.

  A declaration like `var retries = 3` infers the field type (`Int`).
  Default expressions can use the struct's compile-time parameters, but cannot
  refer to other field values.

- Extended ownership transfer in pattern matching. In an unguarded case,
  `var` bindings can now move values out of owned nested tuple, struct field,
  and union payload values. List and dictionary patterns do not yet
  support moving elements out of the matched value.

- A lambda with no contextual type now gets its error type from its body when
  it leaves out both `->` and `raises`. For example,
  `var parse = lambda (text: String): Int(text)` raises the error that
  `Int(text)` raises. Before, such a lambda couldn't call a function that
  raises.

## Language changes

- Delete `RaisingCoroutine`. We are rebuilding the library components for Mojo
  async and will start deleting the old pieces as a prerequisite.

- An assignment target such as `box.get()` that returns a mutable reference is
  now evaluated before the right-hand side. The reference's element type also
  provides context for inferred members, as in `box.get() = .gray(level)`.

- Added `__unsafe_assume_referent_lifetime()` for low-level code that
  initializes storage or takes ownership of an existing value through a
  mutable reference. Its `initialize_on_success` mode supports in-place
  construction by a raising call, even for non-`Movable` types. The older
  `__get_address_as_uninit_lvalue()` and `__get_address_as_owned_value()`
  builtins still work but now warn; use `initialize` and `take_ownership`,
  respectively, for their existing lifetime contracts.

## Library stabilizations

<!-- rumdl-disable MD013 -->
- `Span.__init__(out self, *, unsafe_ptr: Pointer[Self.T, Self.origin, address_space=Self.address_space], length: Int)`
- `Span.__bool__(self) -> Bool`
- `Span.__eq__(self, rhs_exact: Self, /) -> Bool`
- `Span.__eq__(self, rhs: ImmSpan[Self.T, _], /) -> Bool`
- `Span.__ne__(self, rhs_exact: Self, /) -> Bool`
- `Span.__ne__(self, rhs: ImmSpan[Self.T, _], /) -> Bool`
- `Span.unsafe_ptr(self) -> Pointer[Self.T, Self.origin, address_space=Self.address_space]`
- `Span.copy_from(self, other: ImmSpan[Self.T, _], /)`
- `Span.fill(self, value: Self.T, /)`
<!-- rumdl-enable MD013 -->

## Library performance improvements

- `value in span` is now vectorized for scalar types whose native SIMD vector
  holds fewer than 8 lanes: 64-bit types on AVX2, and 32- and 64-bit types on
  128-bit targets such as NEON. On AVX2, `Int64` and `Float64` lookups are up
  to 5x faster. Contributed by [@msaelices](https://github.com/msaelices) in
  [#8004](https://github.com/modular/modular/pull/8004).

- [#8136](https://github.com/modular/modular/issues/8136) -
  `Set.symmetric_difference_update()` and `^=` now change the set in place
  instead of building a new set, so their cost depends on the size of the
  other set only. They also no longer need a `Copyable` hasher builder.
  Contributed by [@calinrus-dev](https://github.com/calinrus-dev) in
  [#8142](https://github.com/modular/modular/pull/8142).

## Library changes

- `split()` on `String`, `StringSpan`, and `StringLiteral` now returns an
  iterator that yields each piece as a `StringSpan`, instead of allocating a
  `List`. Loops such as `for field in line.split(",")` work as before. To
  index, count, or join the pieces, collect them first:

  ```mojo
  var fields = List(line.split(","))
  print(len(fields), fields[0])
  ```

  The `maxsplit` argument is removed. To split only at the first separator,
  use `find()` and slice the string:

  ```mojo
  if case .some(i) = line.find("="):
      print(line[byte=:i], line[byte=i + 1:])
  ```

- `String` and `StringSpan` have a new `split_lines()` method, which returns an
  iterator over the lines instead of allocating a `List`. `splitlines()` is
  deprecated. Replace it with `split_lines()` in a loop, or with
  `List(text.split_lines())` where you need a list. Replace `keepends=True`
  with `text.split_lines[keep_line_ending=True]()`.

- `reflect[T].field_default[idx]` returns the declared field default as a
  compile-time `Optional`. The `Defaultable` initializer now uses declared
  defaults before falling back to each field type's default constructor.

- The `Iterator` trait has a new `last()` method, which consumes the iterator
  and returns its last element, or `None` if it's empty:

  ```mojo
  var nums = [10, 20, 30]
  if case .some(value) = iter(nums).last():
      print(value)  # 30
  ```

  The default implementation walks the whole iterator. An iterator that can
  reach its last element directly can override it.

- `PrefetchRW`, `PrefetchLocality` and `PrefetchCache` in `std.sys` are now
  `enum`s.

- The new `std.enums` package converts `enum` values to and from the names
  of their cases. `enum_to_string()` returns the name of a value's case, such
  as `"green"`, without the type name that the default `write_to()` writes.
  `string_to_enum[T](name)` returns an `Optional` holding the `enum` value
  whose case is named `name`, or `None` for an unknown name;
  `string_to_enum[T, name]()` takes the name as a compile-time parameter and
  rejects an unknown name at compile time, as does `string_to_enum[T](name)`
  when `name` is a string literal.

- `Span.as_ref()` is deprecated. Use `Span.unsafe_ptr()`, which returns the
  same pointer.

- The `ptr[unsafe_offset=i]` subscript on `Pointer` is deprecated. Use
  `ptr.unsafe_offset(i)[]`, which makes it clear that the offset produces a
  new pointer that is then dereferenced.

- `compile_info()` now takes its `emission_kind` parameter as the new
  `EmissionKind` enum from `std.compile`, with cases `asm`, `llvm`,
  `llvm_bitcode`, `llvm_opt`, `llvm_opt_bitcode`, and `object`, so you can
  write `compile_info[my_func, emission_kind=.llvm_opt]()`. A string literal
  such as `"llvm-opt"` still converts to the matching case, and an unknown
  string is a compile-time error. A spelling that is a compile-time
  `StaticString` but not a literal, such as one read from a `-D` define,
  converts with `EmissionKind.from_string[spelling]()`.
  `CompiledFunctionInfo.emission_kind` is now an `EmissionKind` too.

- `FileHandle`'s initializer now takes its path as a `String` instead of a
  `StringSpan`, which avoids copying a path that is a string literal. Wrap a
  `StringSpan` path in `String()`.

- `Array` has a new `ptr()` method, which returns a `Pointer` to the first
  element like `unsafe_ptr()` does, but only compiles when the array is known
  to be non-empty. A function that is generic over the length needs a
  `where n > 0` clause before it can call `ptr()`.

- `CStringSpan`'s initializers from a `StringSpan` or a `Span[Byte]` now
  raise `NulTerminationError` instead of `Error`. Its `interior_nul` case
  holds an `InteriorNulError`, whose `at` field is the byte index of the
  first nul byte when that byte is not the last one. Its `missing_nul` case
  means the span has no nul byte.

- `forget_deinit()` is renamed to `unsafe_forget_deinit()`, because skipping
  a value's deinitializer is unsafe. It leaks whatever a `Deinitable` value
  owns, and for a `not Deinitable` type it skips the named deinitializer that
  the type relies on to keep its invariants. `forget_deinit()` remains as a
  deprecated alias.

- `Optional.or_else()` has a new overload that takes a closure and calls it
  only when the `Optional` is empty, so an expensive fallback is computed only
  when needed: `opt.or_else(lambda: compute_default())`. Unlike the overload
  that takes a value, it also accepts element types that aren't `Deinitable`.

- `UntrackedOrigin`, `ImmUntrackedOrigin`, and `MutUntrackedOrigin` are renamed
  to `UnsafeUntrackedOrigin`, `ImmUnsafeUntrackedOrigin`, and
  `MutUnsafeUntrackedOrigin`. The `Unsafe` prefix marks this origin usage as
  explicitly unsafe, since the compiler cannot properly track lifetimes of
  values or enforce exclusivity checking through this origin.

- `std.pathlib` is renamed to [`std.path`](/docs/std/path/). Importing `Path`,
  `cwd`, or `dir_separator` from `std.pathlib` still works, but using them warns
  that they are deprecated. The `std.pathlib.path` module is removed, so import
  from `std.path` instead.

- `Never` now conforms to `Comparable`, `Equatable`, `Hashable`, and
  `Writable`, so it can fill a type parameter that requires one of them. For
  example, a function that doesn't raise can now be passed to generic code
  that requires a `Writable` error type.

- Indexing an `Array` with a compile-time `Int` or an integer literal now
  returns a reference to that element alone, as `Tuple` already does. A call
  can now mutate two different elements at once, as in `swap(a[0], a[2])`.
  Before, the compiler rejected such calls as aliasing.

- [#7877](https://github.com/modular/modular/issues/7877) - The iterators over
  `List`, `Array`, `Span`, `Deque`, `LinkedList`, `Dict`, `Set`, strings, and
  Python objects, and those that `count()` and `empty()` return, are no longer
  `ImplicitlyCopyable`. Before, calling a consuming method such as `nth()` on an
  iterator variable advanced a hidden copy and left the variable where it was.
  Now it's a compile error. Transfer the iterator with `^`, or copy it with
  `.copy()` to keep the old behavior:

  ```mojo
  var it = iter(values)
  var third = it.copy().nth(2)  # `it` still starts at the first element
  var total = it^.count()
  ```

  Looping over an iterator variable with `for x in it` still loops over a copy,
  and ranges are still `ImplicitlyCopyable`.

- `Pointer.is_aligned_to[alignment]()` returns whether a pointer's address is a
  multiple of an `Alignment`, such as `.of[SIMD[DType.float32, 8]]()` or
  `.of_bytes[64]()`. It replaces hand-written checks like
  `Int(ptr) % align_of[T]() == 0`.

- `SIMD.remainder()` returns the remainder of an integer division with the
  quotient rounded toward zero.

- `SIMD.is_multiple_of()` returns whether each element of an integer vector is a
  multiple of the matching element of another, as in
  `Int(12).is_multiple_of(4)`.

## GPU programming

## Tooling changes

- Mojo now defaults to using the in-tree metallib writer for building Apple GPU
  (Metal) kernels. To enable the previous behavior (using `xcrun metal`), set
  `MODULAR_METAL_INTREE_METALLIB=0`.

- Mojo now compiles for NVIDIA GPUs with a compiler plugin,
  `libmojo-compiler-nvptx-plugin`, instead of code built into the compiler.
  The plugin ships in the `mojo-compiler` package, which every `mojo` install
  includes. The compiler loads it from the install's
  `lib/mojo-compiler-plugins/` directory.

- The Mojo debugger now supports LLDB's Python scripting. In `mojo debug`,
  the `script` command, the `lldb` Python module, and commands written in
  Python and loaded with `command script import` now work. The debugger uses
  the Python of the environment Mojo is installed in. To use a different
  Python, set `LLDB_PYTHON_LIBRARY` to the path of its `libpython` shared
  library.

## Removed

- Indexing a `Pointer` like `ptr[i]`, deprecated since Mojo 1.0, is no
  longer supported. Use `ptr.unsafe_offset(i)[]` instead.

- The experimental `__guard` spelling is no longer supported. Use `guard`
  instead.

- The unstable `__async def` functions, the `__await` expression and their
  unprefixed `async`/`await` spellings are removed, along with the private
  `Coroutine` type they produced.

- The `cpu_only` parameter of `debug_assert()` is removed. To check an
  assertion only on the CPU, guard it with `is_gpu()`:

  ```mojo
  comptime if not is_gpu():
      debug_assert(x < n, "index out of range")
  ```

## Fixed

- [#7742](https://github.com/modular/modular/issues/7742) - `acos()` on
  `Float32`, `Float16` and `BFloat16` now returns NaN for inputs outside
  [-1, 1] and for NaN. Before, it returned 0 or pi.

- Fixed `os.stat()`, `os.lstat()` and `os.listdir()` on Intel Macs. They
  misread file metadata and directory entries, so `os.path.isdir()` and
  `isfile()` returned `False`, `getsize()` returned 0, and `listdir()`
  returned truncated names.

- [#7325](https://github.com/modular/modular/issues/7325) - Fixed pattern
  matching to reject case guards that mutate or consume the match subject.
  The selected case body can still modify the subject.

- Fixed `List` iteration to diagnose use of an iterator or its element
  references after the list is mutated or reassigned, preventing access to
  invalidated storage.

- Fixed a hang in `gcd()` when an input is `Int.MIN`. Contributed by
  [@MSedgeMC](https://github.com/MSedgeMC) in
  [#7980](https://github.com/modular/modular/pull/7980).

- [#7755](https://github.com/modular/modular/issues/7755) - `sqrt()` of an
  integer now computes in the integer's own type instead of converting it to
  `Int`, so it is correct for values that don't fit in `Int`. For example,
  `sqrt(UInt64(10**19))` now returns `3162277660` instead of `0`, and
  `UInt128`, `Int256` and `UInt256` inputs give the right result. Contributed
  by [@hachimitu-6221](https://github.com/hachimitu-6221) in
  [#8095](https://github.com/modular/modular/pull/8095).

- [#7787](https://github.com/modular/modular/issues/7787) - A field can now be
  moved out of a value before a nested loop when an assignment restores the
  field after the loop. Previously the compiler rejected this.

- [#7864](https://github.com/modular/modular/issues/7864) - A `Float8_e8m0fnu`
  float literal now converts to the right power of two. `Float8_e8m0fnu(1.0)`
  is `2**0`, where before it was an arbitrary power of two that changed
  between builds. A negative literal now gives the magnitude, as a cast to
  this type does, and a literal below `2**-127` rounds to `2**-127`, because
  the type has no zero.

- [#8083](https://github.com/modular/modular/issues/8083) - `isfinite()` now
  works on `Float8_e4m3fn`, `Float8_e4m3fnuz`, `Float8_e5m2`,
  `Float8_e5m2fnuz` and `Float8_e8m0fnu` values. It used to fail to compile
  for these types. Contributed by
  [@haruno-haru](https://github.com/haruno-haru) in
  [#8084](https://github.com/modular/modular/pull/8084).

- A float literal too large for its type now gives an infinity, or the largest
  finite value in a type that has no infinity. Before, `Float32(5.1e38)` and
  `Float16(100000.0)` gave a NaN, and `Float8_e4m3fn(1000.0)` gave `256`
  instead of `448`.

- [#8028](https://github.com/modular/modular/issues/8028) - An error raised
  inside a `with TemporaryDirectory()` block now reaches the caller after the
  directory is removed, even if removing it fails. Previously
  `TemporaryDirectory` discarded the error whenever cleanup succeeded, so a
  failed assertion inside the block could not fail a test.

- [#7831](https://github.com/modular/modular/issues/7831) - A negative
  `Float8_e4m3fnuz` or `Float8_e5m2fnuz` literal that rounds away to zero, such
  as `Float8_e4m3fnuz(-1e-10)`, is now `0.0` instead of NaN. These formats have
  no negative zero, and the sign bit alone is their NaN.

- [#8080](https://github.com/modular/modular/issues/8080) - `isnan()` now
  returns `True` for the NaN of `Float8_e4m3fnuz` and `Float8_e5m2fnuz`, the
  bit pattern `0x80`. It used to return `False` for every value of these types.
  Contributed by [@haruno-haru](https://github.com/haruno-haru) in
  [#8081](https://github.com/modular/modular/pull/8081).

- [#8010](https://github.com/modular/modular/issues/8010) - A `List` of
  `SIMD[DType.bool, N]` vectors now returns the correct elements from index 1
  on. A bool vector packs one bit per element in memory, so
  `size_of[SIMD[DType.bool, 8]]()` and its `align_of` are 1 byte rather than 8
  bytes. A scalar `Bool` still takes 1 byte.

- [#7869](https://github.com/modular/modular/issues/7869) - `perm(n, -1)` now
  aborts like any other negative `k`. It used to return `n!`, the result of
  `perm(n)`. `perm` is now two overloads, `perm(n)` and `perm(n, k)`, so
  `var f = perm` no longer compiles; wrap the overload you need in a function
  instead. Calls such as `perm(n, k=2)` work as before.

- `reduce_max` and `reduce_min` now correctly work for `SIMD[DType.bool, N]`
  vectors on non-x86 targets.

- Fixed a double-free when the owning iterator of an `Array` is moved, for
  example by `enumerate(arr^)` or `zip(arr^, ...)`. Each move destroyed the
  array's elements, which were then used and destroyed again.
