# Stdlib Insider Docs

Owen Hilyard, Created November 17, 2024

**Status**: Accepted

## Motivation

For most languages, people who work on the standard library have the ability
to look inside of the compiler to clarify questions they have about the
semantics of particular operations or compiler builtins. For Mojo, that is
not the case for many people working on the standard library. As a result,
the exact semantics of some important compiler builtins, such as
`lit.ownership.mark_initialized`, are not fully known to a large number of
people working on the standard library. These language-internal dialects are,
like Mojo itself, subject to enhancements, breaking changes, and even complete
removal. This presents a problem since the stdlib is correctness-critical code,
and when people who don't understand the API contract of a construct use it
in correctness-critical code, issues are bound to happen.

## Proposal

In order to help address this, I propose the creation of a "stdlib insider"
document, which contains information on MLIR operations/types, WIP features and
other parts of the language which are either intended to only be used in the
standard library/MAX drivers or language features which are still subject to
change and evolution. This can be substantially less polished than the Mojo
manual, including "X is like Y in C++ but ...", links to academic
papers, links to LLVM docs, pseudocode, and other ways one might explain a
concept to a colleague. This document, likely maintained as a markdown file in
/docs, is intended to be internally facing to core Mojo developers. This means
that a large "everything in here is subject to being totally rewritten in a
bugfix release or security update, do not use outside of the standard library
or MAX" warning, which will hopefully dissuade people from using what is
documented there in ways that will get them stuck on old Mojo versions.

For MLIR operations, I'd like the following information documented
for each operation used in the standard library; Operation name,
arguments (potentially as Mojo function syntax), a description of the
operation, pre-conditions, post-conditions, and clear hazards. Clear hazards
would ways in which the operation can cause UB (ex: is what happens with a
null pointer well defined?), conditions under which the operation will force
the program to abort or other cases which may be surprising behavior.

For MLIR types, information about what a type is intended to do, what
parameters the type has (and their types), the size of the instantiated type
(for alignment), and any non-trivialities in the type (is it ok to copy/move
it?). MLIR attributes should have similar information.

For features, a short description of what the feature is intended for, and
then syntax examples that show the capabilities of the feature. Ideally, some
differentiation between the design and the current implementation should be
present, slowly moving parts of the documentation over as they are available
on nightly. Documenting known sharp edges or limitations is also helpful, for
instance if trait objects could only represent a single trait (ex: no Movable
\+ Copyable + Formattable trait) or if some part of the implementation has a
high time or space complexity (ex: O(N^2) compile time overhead in the number
of traits in a trait object).

## Current State

At present, the majority of MLIR operations are things which I think are
reasonable to explain with a link to LLVM or C++ docs. For example, `pop.max` is
mostly self-explanatory, so unless there are extra semantics I don't think it
really needs more of an explanation than "see C++ std::max".

What I consider the important things to document:

### `pop.external_call`

Lots of people want to call into OpenSSL to get basic HTTPS working, and that
needs to be done correctly. There's also a lot of ABI issues around this,
for instance whether Mojo structs are C layout (for now) or whether we need
a mechanism to force that behavior.

### `co.*`

This area is WIP, but some community discussion around the direction would be
helpful. Information about the API of each of the types would also be nice
since it looks like we would need to use MLIR to implement future combinators
like Rust's `FuturesUnordered`. Documentation around synchronization
requirements is also important for correctness as people move towards async io.

### `#kgen.param.expr<target_get_field`/`#kgen.param.expr<target_has_feature`

Filling out the full target introspection capabilities that are present inside
of the compiler will be fairly labor intensive, but also very useful. If we can
get better documentation on this, the community can help fill out the soup of
x86 CPU among other things. If there is a way to query the data layout
information, that would save us a lot of effort in parts of std that interact
with libc.

### `lit.ownership.mark_initialized`

This operation acts like a "virtual store" of valid data to the memory location
of its argument. This is conventionally used in places where unsafe code is
doing construction of a value a field at a time, but needs to "bless" the whole
object as being constructed.

### `lit.ref.from_pointer`

The internal builtins `__get_address_as_owned_value()` and
`__get_address_as_uninit_lvalue()` take a raw `!kgen.pointer<T>` and use
`lit.ref.from_pointer` to introduce a tracked value at that address. They do
not allocate or free storage.

- Use `__get_address_as_owned_value()` only on a fully initialized `T` whose
  ownership you can take. The result is an owned value. Moving it out or
  destroying it leaves the original slot uninitialized. Do not read or
  destroy the pointee again unless you first initialize the slot.
- Use `__get_address_as_uninit_lvalue()` only on uninitialized storage for a
  `T`. Assign through the result to initialize the slot. This does not
  destroy a previous value, so using it to overwrite a live `T` can skip
  that value's destructor. The caller must arrange for the new value to be
  moved or destroyed later.

The pointer must be non-null, correctly aligned, and backed by valid storage
for `T` for as long as the compiler can access the pointee, including during
destruction. If a Mojo value owns the storage, keep that owner live through
the last access; lexical scope alone does not keep it alive. Ensure there are
no outstanding borrows that conflict with initializing, moving, or destroying
the pointee.

> [!WARNING]
> A fresh origin identifies a new tracked lifetime, not a distinct address.
> The compiler does not relate it to other references or pointers to the
> same storage. For example, taking ownership twice through the same raw
> pointer can compile and destroy the same value twice. Likewise, taking
> ownership can invalidate a borrow that the compiler still considers live.

For a borrowed projection, use `lit.ref.from_kgen_ptr` with the existing
origin instead. It does not introduce a new tracked owner.

Prefer the corresponding `Pointer` methods, such as `unsafe_take_pointee()`,
`unsafe_deinit_pointee()`, or `unsafe_write()`, when implementing code that
does not need to operate on raw pointers. The same initialization and
aliasing preconditions apply to those methods.

### `__unsafe_assume_referent_lifetime()` builtin

This builtin provides a reference-based alternative to both raw-pointer
builtins above and adds an initialization mode for throwing calls. It takes
a mutable `!lit.ref`, such as `p._mlir_value` for a `MutPointer`, and returns
an expression for the same address, pointee type, and address space under a
fresh tracked origin. It does not allocate storage, copy a value, or change
the address space.

The builtin takes one compile-time `#lit.referent_lifetime_mode` attribute,
written with `__mlir_attr`. The mode describes the slot's state when the
builtin executes and on each exit from the enclosing function:

- `initialize`: Empty now, initialized on normal return or escaping error.
- `initialize_on_success`: Empty now, initialized on normal return and
  empty on escaping error.
- `take_ownership`: Initialized now, empty on either exit.

#### Naming rationale

The *referent* is the storage that the `!lit.ref` refers to. The builtin
describes the lifetime of a value in that storage, not the validity of the
reference itself. The name uses `referent` because the operand is a reference,
not a raw pointer.

`assume` describes the contract: you guarantee the mode's initial state, and the
compiler tracks the corresponding obligations under a fresh origin. The builtin
does not start a new lifetime: in `take_ownership` mode, the value is already
live. The `unsafe` prefix marks that the compiler cannot verify the initial
state or rule out conflicting access through the original origin.

#### Initialize on every exit

Use this mode when you have empty storage and promise to leave it initialized
whether the function returns or raises. For example, use it to implement
non-raising `Pointer.unsafe_write(init_with=)` with an in-place constructor.
This replaces `__get_address_as_uninit_lvalue()`. Do not use it to overwrite
a live value: it assumes there is no previous value to destroy.

```mojo
__unsafe_assume_referent_lifetime[
    __mlir_attr.`#lit.referent_lifetime_mode<initialize>`
](p._mlir_value) = make_value()
```

#### Initialize only on success

Use this mode to implement a raising `Pointer.unsafe_write(init_with=)`. If
the factory succeeds, it constructs the result in the slot and the helper
hands it back on normal return. If the factory raises, the slot remains
uninitialized. The factory can write directly into the slot even when the
result type is not `Movable`.

```mojo
__unsafe_assume_referent_lifetime[
    __mlir_attr.`#lit.referent_lifetime_mode<initialize_on_success>`
](p._mlir_value) = init_with()
```

Keep the assignment in a small helper that returns immediately afterward.
If the helper initializes the slot and then raises for another reason, it
still owns the value and is responsible for destroying it during unwinding.
Catching an error inside the helper does not waive the obligation to
initialize the slot before a normal return. A raising `List` or `Array`
`fill_with` initializer can call this helper once per element and advance
its initialized count only after success. On failure it cleans up the
initialized prefix, which does not include the failed slot.

#### Take ownership of an initialized value

Use this mode when the slot already contains a complete value and you want to
take ownership of it. This replaces `__get_address_as_owned_value()`. For
example, use it to implement `Pointer.unsafe_deinit_pointee()` by discarding
the owned result so CheckLifetimes destroys the pointee. If you move it out
instead, the source slot is also left uninitialized. Do not read or destroy
that slot again until you reinitialize it.

```mojo
_ = __unsafe_assume_referent_lifetime[
    __mlir_attr.`#lit.referent_lifetime_mode<take_ownership>`
](p._mlir_value)
```

#### Compiler model and safety

The `lit.ref.assume_referent_lifetime` operation uses the same mode attribute.
`OriginTrackable` maps the modes to `EndsInit`, `InitOnNormal`, and
`EndsUninit`, respectively. A throwing call marks its result slot
consumed on the error edge so CheckLifetimes knows that the call produced no
value there. Lowering forwards the same address.

The storage and aliasing requirements above still apply. In particular,
creating a fresh origin does not update the lifetime of the old one or make
the addresses disjoint. Ensure the storage stays valid and no access through
the old origin conflicts with the new lifetime. Use a borrowed projection
with the existing origin when you only need to access a value.

### `pop.call_llvm_intrinsic`/`sys.intrinsics.llvm_intrinsic`

There's a lot of places where this is used, but how to use it is not really
documented. In particular specifying legal Mojo type <-> LLVM type conversions,
Documenting limitations is also helpful, for instance, can is `@call` ok to
use? Can I directly write phi nodes? I had a lot of difficulty interacting
with anything that returns a `!llvm.struct` or `!llvm.vec`.

### `pop.inline_asm`

A lot of CPU functionality doesn't have LLVM intrinsics and we'll need to use
assembly (CPU time stamp counters, poking MSRs for runtime capability
discovery, etc). I personally ran into difficulties doing multiple return
(ex: x86 `cpuid` returns results in 4 registers). Information on the asm
dialect, how to create clobbers and scratch registers, and rules for control
flow (ex: can I implement computed gotos, jump into the middle of a function or
return from the current function?).

### `!lit.origin.set`

This is used in Coroutines (presumably to store capture origins), but it looks
like it may be useful for storing collections of references.

### Nested-origin access decorators

`@__unsafe_nested_origins_read_only` promises that a function does not mutate
origins nested inside its arguments or captured values.
`@__unsafe_nested_origins_read_none` promises that the function does not even
read through those origins. For example, a `Pointer[Int, origin]` passed by
value contains `origin`; the pointer value is the argument, while its pointee
is reached through a nested origin.

The promise is part of the function type. At a call, the compiler treats these
nested origins as read-only for exclusivity checking and does not invalidate
interior references merely because the call receives a value that contains
their origin. The function can still read through such an origin:

```mojo
@__unsafe_nested_origins_read_only
def load[origin: Origin](ptr: Pointer[Int, origin]) -> Int:
    return ptr[]
```

The compiler does not verify the function body. The decorator exists for
compiler builtins and implementation patterns that cannot yet express their
effects with precise `__accesses` clauses.

The no-access form is useful when a function only manipulates a pointer or
other reference-carrying value:

```mojo
@__unsafe_nested_origins_read_none
def address[origin: Origin](ptr: Pointer[Int, origin]) -> Int:
    return Int(ptr)
```

> [!WARNING]
> The unsafe decorators are contracts, not an escape from origin checking.
> Breaking the promise can let the caller retain aliases or interior
> references across a mutation that should have invalidated them.

For example, the following function can compile, but its annotation is
incorrect and can make callers unsound:

```mojo
@__unsafe_nested_origins_read_only
def invalid_promise[origin: MutOrigin](ptr: Pointer[Int, origin]):
    ptr[] = 0  # The compiler trusts the false read-only promise.
```

The decorators do not mean that a function is pure, that it performs no writes,
or that every value reachable by unsafe or untracked means becomes immutable.
They refine only the modeled accesses to nested origins and parametric `ref`
arguments. They do not narrow direct `mut` access, direct mutable captures,
result slots, owned arguments, or local storage.

### The backing allocator(s) for `pop.aligned_alloc` and `pop.global_alloc`

Time spent in GDB has led me to believe this is tcmalloc, but knowing for
sure means we have information like the minimum alignment the allocator will
provide (storing information in the lower bits), what kind of caching it does,
information about how it handles memory overcommit being off (db servers), and
what kind of instrumentation we might have access to.
