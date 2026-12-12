# (Partially) untyped lambda expressions

Date: November 23, 2026
Status: Implemented

Mojo should let a lambda expression leave out the types in its signature and
have the compiler fill them in, from the contextual type when there is one,
and from the lambda body otherwise.

## Problem

Today a lambda must spell out every argument type and its result type, even
when a contextual type is available to refine the lambda:

```mojo
struct Array[T: AnyType, N: Int]:
    def __init__(out self, fill_with: Some[def (Int) -> Self.T]):
        for i in range(Self.N):
            self[i] = fill_with(i)

def create_array():
    var arr = Array[Int, 4](fill_with=lambda (i: Int) -> Int: i)
```

`(i: Int) -> Int` repeats the type of `fill_with`. The goal is to let users
leave out the types in a lambda's signature and have the compiler fill them
in:

1. From the contextual type, when one is provided (see
   [With a contextual type](#with-a-contextual-type)).
2. Otherwise, only the result type is inferred from the body expression (see
   [Without a contextual type](#without-a-contextual-type)).

So the following example should work:

```mojo
def create_array():
    var arr = Array[Int, 4](fill_with=lambda (i): i)
```

## Syntax

The lambda syntax does not change, but types in the signature can be left
out: parameter types, argument types, argument conventions, and the result
type.

```mojo
lambda (x): x                            # fully untyped
lambda [T, //, T2](x): x                 # untyped inferred-only and regular parameters
lambda (x, y: Int): x + y                # partially typed
lambda [A, B: Int](x, y: Int): x + y + A + B
lambda x, y: x + y                       # allow omitting `()` for fully untyped argument list
```

An argument list without parentheses cannot carry types, because the first
`:` starts the body. It ends at `:`, `->` or `{`, so a result type or a
capture list can follow it, with or without a trailing comma:

```mojo
lambda x -> Int: x
lambda x, y, -> Int: x + y
lambda x {imm y}: x + y
```

**Syntax restriction:** a name used in the signature cannot refer to an
untyped parameter or argument:

```mojo
struct ParamType[a: Int]: ...

def main():
    var f = lambda [A, B: ParamType[A]](): return
```

```text
error: cannot use 'A' in the type of 'B' because the type of 'A' is not specified
note: add a type to 'A', for example '[A: Int]'
```

### Callouts

In a lambda expression:

- An omitted result type is unresolved (not `None`).
- An omitted argument convention of an untyped argument is unresolved (not
  `imm`).
- Captures are also inferred. An omitted capture can mean `{imm}` or `{}`
  depending on the contextual type.
- Effects can be inferred: Unspecified effect can be infer to any effect.

## Where to infer types from

1. **From a contextual type**, for example when the lambda is used where a
   function type is expected. We recognize two kinds of contextual types:

   - A function pointer type, such as `def (Int) thin -> Int`. Only a lambda
     without a capture list matches it.
   - A closure trait bound, such as `Some[def (Int) -> Int]`. Any lambda
     matches it.

2. **From the lambda itself**, when there is no contextual type. Only the
   the result type are inferred to `type_of(lambda_body)`.

### With a contextual type

A lambda matches a contextual type when all of these rules hold:

1. **Same count.** The lambda declares as many parameters (and arguments) as
   the *user-declared* entries in the contextual type.

   An entry is user-declared if its name appears in the source. Parameters
   the compiler adds for auto-parameterization (`Param[_]`) do **not** count.
   This is more intuitive to users; otherwise they would have to know exactly
   how many implicit parameters the compiler adds.

2. **Same types.** Every type the lambda spells out is identical to the type
   at the same position in the contextual type.

   Conversions are not applied, which is consistent with the function type
   conversion rules in Mojo.

3. **Same keywords.** For keyword-only parameters and arguments (for example
   `[*, kw: AnyType]`), the keyword names must match. This reuses the
   existing function type matching logic, so it inherits the rules there.

Because matching is part of checking a call, a partially typed lambda
naturally takes part in overload resolution and parameter inference, like a
fully typed one.

#### What compiles

A function pointer type, with a lambda that has no capture list:

```mojo
def apply(f: def (x: Int) thin -> Int): ...

def main():
    apply(lambda (x): x)
```

A closure trait bound, with a lambda that does or does not have a capture
list:

```mojo
def take_closure(l: Some[def (Int) -> Int]): ...

def main():
    var y = 1
    take_closure(lambda (x) {imm y}: x + y)
    take_closure(lambda (x): x)
```

A match that ignores auto-parameterized parameters:

```mojo
struct Param[a: Int]: ...

def take_param(l: Some[def (p: Param[_]) -> None]): ...

def main():
    # The lambda declares no auto-parameterized parameters.
    take_param(lambda (p): return)
```

Overload resolution:

```mojo
def take(l: Some[def (Int, Int)]): ...
def take(l: Some[def (String, Int)]): ...

def main():
    take(lambda (x: Int, y): return)            # picks Some[def (Int, Int)]
```

Parameter inference:

```mojo
def take_pair[T: AnyType](l: Some[def (T, T)]): ...

def main():
    take_pair(lambda (x: Int, y): return)       # T = Int
```

#### What does not compile

The parameter or argument count does not match:

```mojo
def take_generic(l: Some[def [T: AnyType](x: T) -> T]): ...

def main():
    take_generic(lambda (x): x)
```

```text
error: invalid call to 'take_generic': cannot convert lambda to 'def [T: AnyType](x: T) -> T'
note: the lambda declares 0 parameters, but the expected type declares 1 ('T')
```

A mismatch with auto-parameterization:

```mojo
struct Param[a: Int]: ...

def take_param(l: Some[def (p: Param[_]) -> None]): ...

def main():
    take_param(lambda [a](p): return)
```

```text
error: invalid call to 'take_param': cannot convert lambda to 'def (p: Param[_]) -> None'
note: the lambda declares 1 parameter ('a'), but the expected type declares 0
```

A written type differs from the expected type:

```mojo
def apply(f: def (x: Int) thin -> Int): ...

def main():
    apply(lambda (x: String): 0)
```

```text
error: invalid call to 'apply': cannot convert lambda to 'def (x: Int) thin -> Int'
note: argument 'x' has type 'String', but the expected type has 'Int'
```

A lambda with a capture list is passed as a function pointer:

```mojo
def apply(f: def (x: Int) thin -> Int): ...

def main():
    var y = 1
    apply(lambda (x) {imm y}: x)
```

```text
error: invalid call to 'apply': cannot convert lambda to 'def (x: Int) thin -> Int'
note: a lambda with a capture list cannot convert to a function pointer type
```

Ambiguous overload resolution:

```mojo
def take(l: Some[def (Int, Int)]): ...
def take(l: Some[def (String, Int)]): ...

def main():
    take(lambda (x, y): return)
    take(lambda (x, y: Int): return)
```

```text
error: ambiguous call to 'take'
note: the lambda matches both 'Some[def (Int, Int)]' and 'Some[def (String, Int)]'
note: add a type to 'x' to pick one
```

### Without a contextual type

Without a contextual type, every parameter and argument type must be written.
Only the argument convention and the result type can be omitted:

- An omitted argument convention resolves to `imm`.
- An omitted result type resolves to `type_of(lambda_body_expr)`, the
  **rvalue type** of the body expression.

#### What compiles

An inferred result type:

```mojo
def main():
    var f = lambda (x: List[Int]): x

    # This is the same as
    # var f = lambda (x: List[Int]) -> type_of(x): x
    # var f = lambda (x: List[Int]) -> List[Int]: x
    #
    # but not
    # var f = lambda (x: List[Int]) -> ref [x] List[Int]: x
```

#### What does not compile

An argument or parameter is untyped:

```mojo
def main():
    var f = lambda (x): return x
```

```text
error: cannot infer the type of argument 'x' without a contextual type
note: add a type to 'x', or pass the lambda where a function type is expected
```

The inferred result type is an rvalue type, so returning a value that is not
implicitly copyable fails:

```mojo
def main():
    var f = lambda (x: List[Int]): return x
```

```text
error: value of type 'List[Int]' cannot be implicitly copied, it does not conform to 'ImplicitlyCopyable'
note: result type 'List[Int]' was inferred from the lambda body; write '-> ref [x] List[Int]' to return a reference
```
