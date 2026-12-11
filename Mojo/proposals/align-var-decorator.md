# Over-aligned variables with `@align(N)`

Author: Fraser Cormack

Status: Proposal.

Date: November 27, 2026.

This proposal extends the `@align(N)` decorator so that it can be applied to
local `var` declarations as well as to structs. On a variable, it sets a
minimum alignment for the variable's storage without changing the variable's
type. In this sense it behaves the same as `alignas` on an object declaration
in C:

```mojo
@align(16)
var buf = Array[Float32, 16](fill=0)
```

This is a useful feature in a variety of applications. The main use-cases for
us today are GPU kernels that allocate buffers with `stack_allocation`, because
they need a larger alignment than the element type has. With this decorator,
that code can move over to using ordinary variables.

While the feature is in development, it will be spelled `@__align`.

## Introduction

Most hardware platforms place alignment restrictions on its memory accesses to
a certain extent; particularly with regards to vectorized accesses. If the
compiler cannot prove sufficient memory alignment it will fall back to less
performant code generation. Thus if a user wants the best performance it is
often beneficial to ensure that prospective vectorized memory access are
aligned to the size of that vector type.

In a typical pattern, Mojo code today gets these alignments from
`stack_allocation`:

```mojo
var q_tail_smem = unsafe_stack_allocation[
    64 * 32, dtype, alignment=128, address_space=.shared
]()
```

This returns a pointer to storage that has no name, type or origin, so the
compiler can't check how the code uses it. Of the roughly 350
`stack_allocation` calls in the standard library and the kernels, about 130
pass `alignment=`.

## Struct `@align` and wrapper types

Mojo already has `@align(N)` on structs, which follows Rust's
`#[repr(align(N))]`: the alignment is part of the type and every value of the
type has it. Code can get an over-aligned variable from it with a wrapper:

```mojo
@align(N)
struct Aligned[T: AnyType, N: Int]:
    var value: T

var tile: Aligned[Array[BFloat16, 2048], 128]
```

The wrapper changes the variable's type, so every use has to go through
`tile.value`, and generic code that takes an `Array` won't accept the wrapper.
It also doesn't necessarily keep the alignment for very long. Here,
`tile.value` is an ordinary `Array`, so the first method call on it sees only
the natural alignment, which is the same point where a declaration-level
alignment stops being visible.

Struct `@align` is a good fit when every value of a given type needs the
alignment but not for every occasion.

## Proposed design

### Syntax

`@align(N)` can be applied to a statement-level `var` that declares a single
name:

```mojo
@align(16)
var buf = Array[Float32, 16](fill=0)

@align(TILE_ALIGN)
var tile = Array[Scalar[dtype], TILE_SIZE](uninitialized=True)
```

`N` is a compile-time `Int` and may depend on parameters. The decorator can't
be repeated on one declaration.

`N` follows the same rules as for structs: it must be a positive power of 2 no
larger than 2^29. The parser checks literal values, and the elaborator checks
parametric values once they are known, reporting an error if necessary.

### Effective alignment

The variable's storage is aligned to `max(N, align_of[T]())`. If `N` is
smaller than the type's alignment, it has no effect.

The pre-existing struct `@align` behaves this way. C and C++ instead reject an
`alignas` that is weaker than the type's alignment. We propose that we follow
Mojo's struct `@align` so that the decorator has one meaning. The alternative
rule interacts badly with generic code. For example, `@align(16) var x: T`
would compile for most `T` and then fail after elaboration for a `T` with a
larger alignment.

The alignment applies the same way in every address space.

### Where `@align` is disallowed

The compiler rejects `@align(N)` on:

- Function arguments, whose storage belongs to the caller or the ABI.
- Bindings introduced by `for`, `with`, `match` and `:=`, which are not
  statement-level `var` declarations (note, initially; see
  [below](#expanding-it-to-more-types-of-var)).
- `ref` bindings.
- Struct fields. Field alignment changes the layout of the struct type. This is
  a separate feature (see [below](#field-alignment)).

### When the alignment is known

The alignment belongs to the variable's storage and not to its type. The type
of `x` remains `T` as if there were no `@align` decorator. This means that
`Pointer(to=x)`, `ref` arguments and overload resolution are unaffected. The
trade-off is that the compiler loses track of the alignment once the storage is
reached through a pointer or a reference. This again matches what happens in
the C equivalent.

Most of the time, the address itself doesn't change: a callee that receives `x`
by `ref` gets the address of `x` which remains aligned. This is true despite
the fact that the callee's code can assume only `align_of[T]()`. Hardware
requirements would still be met in that case, but code generation would suffer.
To ensure this in the callee, users would need a wrapper type, or a future
extension such as [`assume_aligned`](#assume_aligned) and/or by allowing it to
apply to function arguments as in LLVM's `align` argument attribute.

A copy or a move is different, since the value ends up in new storage with the
natural alignment. That is fine where the program asks for a copy or a move,
but the compiler shouldn't introduce one behind a call that reads as passing by
reference.

| Operation                                      | Alignment of the result                                                 |
|------------------------------------------------|-------------------------------------------------------------------------|
| `@align(N) var x = f()`                        | `f` writes its `out` result directly into the aligned storage.          |
| `var y = x`, `var y = x^`                      | Natural alignment: `y` is a new variable.                               |
| `UnsafePointer(to=x)`, `Pointer(to=x)`         | Address is aligned, but the pointer type doesn't record it.             |
| `x` passed to a `ref`, `mut` or read argument  | The callee gets the address of `x` and can assume only `align_of[T]()`. |
| `x^` passed to a `var` argument                | The callee gets the storage of `x` and can assume only `align_of[T]()`. |
| `x` passed to a `var` argument (implicit copy) | The temporary keeps the alignment, see below.                           |

When a callee is inlined, the compiler may see the alignment of the original
variable allocation or global again. GPU kernels inline nearly everything, so
this covers most accesses in practice. Where it doesn't, the access can state
the alignment, as kernel code does today:

```mojo
comptime BUF_ALIGN = 16

@align(BUF_ALIGN)
var buf = Array[Float32, 16](fill=0)
...
var v = buf.unsafe_ptr().load[width=4, alignment=BUF_ALIGN](i)
```

This matches what `unsafe_stack_allocation` provides today, since the pointer
it returns doesn't carry an alignment either.

### Argument temporaries

The compiler sometimes creates a temporary for a call argument, and for a
memory-only type, the callee receives the temporary's address. In C, such a
temporary has only the type's alignment. We propose that when the temporary's
value comes from a variable declared with `@align(N)`, or is moved into one
after the call, the temporary gets the same alignment where possible.

This covers three cases:

- `x` passed to a `var` argument when `x` is used again later, which makes an
  implicit copy.
- A trivially copyable value in another address space passed to a `var`
  argument, which is copied to the stack.
- `x = f(x)`, where the callee writes its result into a temporary that is then
  moved into `x`.

It doesn't apply to copies written in the source, such as `x.copy()` or
`var y = x`. It also doesn't apply to fields: `x.field` is aligned only to
`gcd(N, offset)`, and the field offset isn't known in the parser.

The callee's signature doesn't carry the alignment, so the callee can't assume
it. What the rule guarantees is that the address the callee sees meets the
alignment the caller declared, and that LLVM knows the temporary's alignment
after inlining. It costs nothing beyond what the variable already costs: if
the frame needs realigning for the temporary, it already needs it for `x`.

## Implementation in the compiler

This should be a relatively simple implementation as no type system changes
will be needed.

The parser accepts `@align` on a statement-level `var` and records the value on
the `var` pattern, and `lit.var.decl` gets an optional alignment attribute.
`LowerLIT` uses that attribute, when present, as the alignment of the
`pop.stack_allocation` or `pop.var_alloc` it creates. The LLVM lowerings of
`pop.stack_allocation` and `pop.global_alloc` already take the larger of the
type's alignment and the requested one, so the `max` rule needs no extra work.

Argument temporaries are already synthesized `lit.var.decl` operations, so
keeping the alignment on them means copying the attribute from the source
variable when the temporary is created.

A few open questions:

1. The allocation operations' verifiers must reject a parametric alignment that
   turns out not to be a power of 2. This will result in an elaboration-time
   error which is never ideal, but should be a rare case.
2. A variable that is live across a suspension point in an `async` function
   lives in the coroutine frame, and the frame has to keep the alignment; if it
   doesn't, the compiler should reject `@align` in `async` functions until it
   does.

## Future directions

### Expanding it to more types of `var`

In the future we aim to expand coverage for this decorator to all types of
function-scope `var` statement, e.g.:

```mojo
(@align(64) var x, @align(32) var y) = foo()

for @align(64) var a in container:
  print(a)
```

### Alignment attributes on reference arguments

Mojo doesn't currently emit an `align` attribute on `ref`, `mut` or read
arguments in LLVM, even for the natural alignment. This is in comparison with
Rust which emits one on every reference argument. Emitting
`align(align_of[T]())` would help code that isn't inlined. It wouldn't carry
over-alignment, so it's independent of this proposal.

### `assume_aligned`

A standard library function like `assume_aligned[N](ptr)`, lowering to the
`align` operand bundle of `llvm.assume`, would let a callee restate an
alignment it knows from context. C++ has `std::assume_aligned` for this.

### Field alignment

In C, `alignas` on a struct member raises the alignment of the struct and pads
the member, so the alignment is part of the type and survives copies. This
would be useful for keeping two atomics on separate cache lines. It needs a
per-field alignment in the struct layout.
