# Conditional chaining with `?.` and `?[]`

Author: Jake Fecher

Status: Draft.

Date: December 7, 2026.

Mojo should add the `?.` and `?[]` operators, which read a field or a
subscript of a value that may be absent, and skip the rest of the access chain
when it is. The syntax and the short-circuiting rules follow Python's
[PEP 823](https://peps.python.org/pep-0823/). Unlike Python, the operators are
not tied to `None`. `a?.b` desugars to `a.__chain__(lambda x: x.b)`, so each
type decides how it may support chaining.

```mojo
def customer_name(order: Order) -> Optional[String]:
    return order.customer?.user?.name.upper()
```

## Motivation

Data with optional parts is common but reading through
several optional layers takes one level of nesting per layer today:

```mojo
@fieldwise_init
struct User(ImplicitlyCopyable):
    var name: String

@fieldwise_init
struct Customer(ImplicitlyCopyable):
    var user: Optional[User]

@fieldwise_init
struct Order(ImplicitlyCopyable):
    var customer: Optional[Customer]

def customer_name(order: Order) -> Optional[String]:
    if case .some(customer) = order.customer:
        if case .some(user) = customer.user:
            return user.name.upper()
    return None
```

The nesting hides the one line that matters, and the empty case has to be
written out even though it only forwards `None`.

`Optional` already has `map()` and `and_then()`, which remove the nesting but
not the noise:

```mojo
def customer_name(order: Order) -> Optional[String]:
    return order.customer.and_then(lambda c -> Optional[User]: c.user).map(
        lambda u -> String: u.name.upper()
    )
```

Each step needs a lambda and a name for its argument, and the author has to
choose `and_then()` or `map()` at each step depending on whether that step's
result is itself optional.

Two new `?.` and `?[]` operators for conditional chaining solve this issue,
and mirror the optional chaining operators in PEP 823, Swift, Kotlin, C#,
JavaScript, and TypeScript:

```mojo
def customer_name(order: Order) -> Optional[String]:
    return order.customer?.user?.name.upper()
```

## Proposal

### Syntax

A conditional access is a `?` followed by an attribute access or a subscript,
and then any number of suffixes:

```text
conditional-access ::= primary '?' '.' identifier suffix*
                     | primary '?' '[' subscript-arguments ']' suffix*
```

A suffix is any postfix attribute access, subscript, call, `^`, or another
conditional access. The suffixes are part of the conditional access, so each
of these is one expression:

```mojo
a?.b
a?[i]
a.b?.c
f()?.g
a?.b(c)
a^?.b.c(d)[e]
a?.b^?[i]?.c
```

As in the PEP, `?` and the `.` or `[` after it are two tokens, so a long chain
can have line breaks after the `?`:

```mojo
var name =
    order.customer?
    .user?
    .name.upper()
```

When an operator is expected, Mojo continues the line automatically today.
This should extend to the two-token design of `?.` so that
if `?` ends a line, mojo continues the line expecting a `.` or `[` afterward
so that the above example works without parentheses.

`?` always expects either a `.` or `[` after, so a `?` without either
is an error.

### Desugaring

A conditional access splits an expression into a **base** and a **tail**. The
base is the primary expression to the left of the `?`. The tail is the access
after the `?` plus every suffix that follows it.

The compiler rewrites the expression into a call:

```text
a?.b            =>  a.__chain__(lambda x: x.b)
a?[i]           =>  a.__chain__(lambda x: x[i])
a^?.b           =>  a^.__chain__(lambda x: x.b)
a.b?.c          =>  a.b.__chain__(lambda x: x.c)
a?.b.c(d)[e]    =>  a.__chain__(lambda x: x.b.c(d)[e])
a?.b?.c.d       =>  a.__chain__(lambda x: x.b.__chain__(lambda y: y.c.d))
```

`x` and `y` stand for fresh names that the tail cannot refer to.

After the rewrite, the call is type checked, and the
type of `a?.b` is whatever `a.__chain__` returns for that lambda.

A second `?.` nests inside the lambda of the first, as the last line shows.

### Short-circuiting

The tail runs only if `__chain__` calls the lambda. For `Optional`, that means
the whole tail is skipped when the base is empty:

```mojo
var city = user?.address.city.upper()
```

If `user` is empty, `address`, `city` and `upper()` are not evaluated and
`city` is an empty `Optional[String]`.

- The base is evaluated one time, before `__chain__` is called.
- Call arguments and subscripts in the tail are part of the lambda body. In
  `a?.b[c](d)`, `c` and `d` are not evaluated when `a` is empty.
- The tail ends at the first operator that is not a postfix operator. In
  `a?.b.c + 1`, the tail is `.b.c`, and `+` applies to the result of
  `__chain__`.
- A conditional access inside a call argument or a subscript is a separate
  chain. In `f(a?.b).c[d?.e]`, `f` is always called.

```text
a?.b.c + 1       =>  a.__chain__(lambda x: x.b.c) + 1
f(a?.b).c[d?.e]  =>  f(a.__chain__(lambda x: x.b)).c[d.__chain__(lambda y: y.e)]
```

### Parenthesized expressions

To match the PEP, parentheses end the tail early:

```text
(a?.b).c         =>  a.__chain__(lambda x: x.b).c
```

`a?.b.c` and `(a?.b).c` are different expressions. The first reads `c` from
the value inside `a`. The second reads `c` from the result of `__chain__`, so
for an `Optional` base it is an error. Note that this rule keeps substitution
valid: `(a?.b).c` means the same as `var t = a?.b` followed by `t.c`.

### The `__chain__` protocol

`?.` and `?[]` work on any base whose type has a method named `__chain__` that
can be called with one closure argument. Like the other operator methods,
`__chain__` is found by ordinary member lookup. There is no trait to conform to,
and a type can overload it. Note that although the compiler does not require
a trait, the desugaring should still be compatible with one, in case one
is desired later to work on generic types.

The language does not constrain the signature beyond that:

- The type and argument convention of `self` come from `__chain__`'s
  declaration. The lambda itself inherits this type
  (see [partially untyped lambdas](partially-untyped-lambda.md)).
- The **result type** of `__chain__` is the type of the whole conditional
  access. It does not have to be `Optional` nor the type of the base.
- The **convention of `self`** decides what happens to the base. See
  [Ownership](#ownership).

### `Optional.__chain__`

`Optional` should implement `__chain__` such that it flattens the result
based on whether the closure's return result is an `Optional` or not.
This can be done either via overloading `__chain__` or with a `comptime if`
inside the body and on a return type alias, such as:

```mojo
comptime _Chained[To: Movable & Deinitable]: Movable = (
    To if conforms_to(To, _IsOpt) else Opt[To]
)
```

With this rule, the motivating example has the type the reader expects at
each step:

```mojo
order.customer?.user?.name.upper()
# order.customer                     Optional[Customer]
# x.user?.name.upper()               Optional[String]   (inner chain)
# order.customer?.user?.name.upper() Optional[String]   (flattened)
```

### `Result.__chain__`

Mojo has no `Result` type at time of writing, but if/when one is added, a
`Result.__chain__` should be added to map a `Result[T, E]` to a `Result[U, E]`.
This should preserve the same known error type but otherwise roughly match
`Optional.__chain__` in semantics.

### `PythonObject.__chain__`

`PythonObject` should implement `__chain__` so that `?.` and `?[]` on a Python
value behave as PEP 823 specifies. The base is checked against Python's
`None`, and the result is `None` when the check holds:

```mojo
def __chain__[
    Mapper: def(var PythonObject) raises -> PythonObject
](self, mapper: Mapper) raises -> PythonObject:
    if self is PythonObject(None):
        return PythonObject(None)
    return mapper(self)
```

The motivating example then reads the same for imported Python objects, with
`PythonObject` in place of `Optional`:

```mojo
def customer_name(order: PythonObject) raises -> PythonObject:
    return order.customer?.user?.name.upper()
```

For `PythonObject.__chain__`:

- **Only `None` is checked.** A base that is not `None` but has no such
  attribute or key raises from the tail, as it does in Python.
- **The result is always a `PythonObject`.** No flattening rule is needed.
  The tail must also produce a `PythonObject`, or a value that
  converts to one implicitly. For example, `xs?.__len__()` returns an `Int`,
  which converts, and `xs?.__iter__()` returns a Mojo iterator, which
  is an error.
- **`?.` is never unneeded.** Any `PythonObject` can be `None` at run time, so
  the compiler accepts `?.` on all of them.

### Error forwarding

`__chain__` should generally be expected to forward any thrown errors.
See: [parametric raises](../docs/site/manual/errors.mdx#parametric-raises).
Here's an example signature for `Optional.__chain__`:

```mojo
def __chain__[
    E: AnyType,
    To: Movable & Deinitable,
    //,
    Mapper: def(var Self.T) raises E -> To,
](deinit self, mapper: Mapper) raises E -> _Chained[To]
```

### Ownership

Although it is the common case, `a?.b` does not consume `a` by default.
Instead, an explicit `a^?.b` is required, like in method calls elsewhere.
This enables the user to control where borrowing or consumes occur, and
allows `__chain__` to be implemented taking a `ref self`, `var self`, or
other convention, or be overloaded based on the convention.

The convention of `__chain__`'s `self` argument can be overloaded for
different behaviors:

- `__chain__(deinit self, ..)` requires the base to be moved with `^`:

   ```mojo
   def first_item(var cart: Optional[Cart]) -> Optional[Int]:
       return cart^?.items[0]  # Moves `cart`.
   ```

   If the base is `ImplicitlyCopyable`, it is copied and can still be used
   afterward.

- `__chain__(self, ..)` immutably borrows:

   ```mojo
   def first_item(cart: Optional[Cart]) -> Optional[Int]:
       return cart?.items[0]  # ok with `__chain__(self, ..)`
   ```

- `__chain__(mut self, ..)` can mutate if the value is present:

   ```mojo
   cart?.items.append(1)  # ok with `__chain__(mut self, ..)`
   ```

## Wrapping NoneType

When `NoneType` is returned from an optional chain, as in `a?.close()` returning
a `Optional[NoneType]`, we should avoid warning on an unused result in this case
just as we do for returning `NoneType` directly.

## Differences from PEP 823

| Topic                | PEP 823                         | This proposal                                 |
|----------------------|---------------------------------|-----------------------------------------------|
| What is checked      | `is not None`                   | Whatever the base's `__chain__` checks        |
| Allowed bases        | Any object                      | Types with `__chain__`                        |
| Result when absent   | `None`                          | Whatever `__chain__` returns                  |
| Unneeded `?.`        | Accepted                        | Error                                         |

## Dependencies

The rewrite of `a?.b` into `a.__chain__(lambda x: x.b)` relies on lambda type
inference on a `__chain__` method that is generic over the result type and error
type. At the time of writing, this kind of lambda type inference is not yet
implemented, blocking the proposed desugaring until it is.

See [partially untyped lambdas](partially-untyped-lambda.md).

### Proposed Temporary Implementation

If we want to implement this before the lambda type inference work lands,
we may choose to implement conditional chaining without the `__chain__`
desugaring for now, specializing it to just the `Optional` type instead. We'd
have a dedicated AST node in the compiler for conditional chains, which encodes
the rules for chaining `Optional` directly, with the same semantics given
elsewhere in this document apart from not using `__chain__`.

Then in the future if/when lambda type inference works on generic result
types, we could switch this to the `__chain__` desugaring, enabling it to
be used on any type.

## Future directions

### Conditional calls

`a?(args)` could call `a` only when it has a value with the same `__chain__`
desugaring.

### Coalescing

`a ?? b` could yield the value in `a`, or `b` when `a` is empty.
We'd need a new magic method like `__or_else__` for this operator.
This operator has been accepted in Python's
[PEP 824](https://peps.python.org/pep-0824/) along with `??=`.

### Assignment through a chain

`__chain__(mut self, ..)` enables `cart?.items.append(1)` but further work
would be needed to allow a Swift-style `a?.b = v`. For example, perhaps
the `=` should be within the `__chain__` lambda.

### OptionalRef

A first-class reference type could enable users to write `a?.field`
while borrowing the field and returning an `Optional` without copying.

## Alternatives considered

### Renaming `__chain__` to `__map__`

`Optional.__chain__` has analogues to `Optional.map` but it is not quite
a 1:1 relation due to chaining's flattening behavior making it something
in between `Optional.map` and `Optional.and_then`. The name `__chain__`
also more clearly links the method to the "conditional chaining" feature.

### No flattening

With strict functor rules, `a?.b?.c` is an `Optional[Optional[C]]`. No
language with `?.` behaves this way, and it would break the goal of reading
like Python for the most common use of the operator.

### Chain the `__chain__` calls instead of nesting them

`a?.b?.c` could become `a.__chain__(lambda x: x.b).__chain__(lambda y: y.c)`.
For `Optional` the result is the same, but the second `__chain__` would run even
when the first found nothing, which breaks short-circuiting. It would also
accept `a?.b?.c` when `b` is not optional, because the second `?.` would apply
to the result of the first and not to `b`.

### Consuming by default

Consuming `a` in `a?.b` is the common case when using the operator with
`Optional` or `Result` and would let users omit the `^` when using it.
However, this would come at the loss of language consistency and flexibility.
The language would be less consistent since `a?.b` would implicitly consume
while each other part of the language requires an explicit `a^.b` to consume.
It also leads to a loss in flexibility since `__chain__` methods taking `mut`
references would not work on a temporary, and those taking `imm` or `ref self`
may have borrowing errors returning their temporary without the user being
able to control where moves occur.
