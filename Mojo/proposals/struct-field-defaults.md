# Struct field default values

**Status**: Implemented.

## Introduction

Structs often have fields that start with the same values in every instance.
Today, setting those values requires an initializer that repeats the field
names:

```mojo
struct Options:
    var retries: Int
    var name: String
    var tags: List[String]

    def __init__(out self):
        self.retries = 3
        self.name = "default"
        self.tags = []
```

Default values on fields would remove this boilerplate. With a fieldwise
initializer, callers can still override any value:

```mojo
@fieldwise_init
struct Options:
    var retries = 3
    var name = "default"
    var tags: List[String] = []

var defaults = Options()
var custom = Options(retries=5)
```

## Proposal

Allow a stored struct field declaration to have a default value. The value
must be a parameter expression: it can refer to the struct's compile-time
parameters, but not to instance fields or initializer arguments. The value
must be usable to initialize the declared field type. Each instance receives a
field value according to the type's existing materialization and value
semantics. Fields without an explicit type default to the materialization type
of the initialization expression.

For each manually written ordinary `__init__`, the compiler initializes the
defaulted fields before the initializer body runs. Fields without defaults
are still the initializer's responsibility. Copy and move initializers do
not apply field defaults: they must initialize the entire result themselves,
normally from the source instance. The existing initialization and lifetime
rules continue to apply to the body.

An initializer synthesized by `@fieldwise_init` takes arguments in field
declaration order. If no required field follows a defaulted field, all
arguments are positional-or-keyword. Otherwise, the first defaulted field
and every field after it are keyword-only. This preserves declaration order
without putting a required positional argument after one with a default.
Callers must still supply required keyword-only arguments.

For example, if `retries` defaults to `3` and the next field, `name`, has no
default, call `Options(name="batch")` or `Options(retries=5, name="batch")`.
If `name` is declared first, `Options("batch", 5)` also works.

### Parameterized defaults

Defaults can depend on the struct's parameters. For example:

```mojo
@fieldwise_init
struct Example[n: Int, str: String]:
    var b = Self.n + 1
    var c: List[String] = {length=Self.n, fill=Self.str}

    def __init__(out self, one_str: String):
        self.c = [one_str]
```

The manually written initializer starts with the defaults for both `b` and
`c`. Its body then assigns a new value to `c`. The fieldwise initializer
instead accepts `b` and `c` as positional-or-keyword arguments, each with the
corresponding default value.

The defaults cannot refer to other fields. For example, `var c: Int = self.b`
is not a parameter expression, even if `b` itself has a default.

### Reflection and `Defaultable`

Add `reflect[T].field_default[idx]`, a compile-time value of type
`Optional[FieldType]`, where `FieldType` is `reflect[T].field_types()[idx]`.
The accessor takes a valid compile-time field index in the same declaration
order as `field_ref()`.
It returns `.some(value)` for a declared default and `.none` for no default.
For a parameterized struct, the value uses the parameter values of `T`.
An optional field with an explicit `None` default returns `.some(.none)`,
which is distinct from having no declared default.

The accessor uses `#kgen.struct_field_has_default` to check for a declared
default and queries `#kgen.struct_field_default` only when one exists. The
presence query does not evaluate the default expression.

The default implementation of `Defaultable.__init__()` materializes a declared
default into the field when present and calls the field type's default
constructor otherwise. A conforming struct with `var field = 42` gets `42`,
not `0` from `Int()`. Only fields without a declared default must conform to
`Defaultable`.

The loop in `Defaultable.__init__()` matches the optional at compile time,
keeping the default as a parameter until it can be materialized directly
into the field:

```mojo
comptime for i in range(r.field_count()):
    comptime T = types[i]
    comptime if case .some(default) = r.field_default[i]:
        var ptr = Pointer(to=r.field_ref[i](self))
        ptr.unsafe_write(init_with=materialize[default])
    else:
        comptime assert conforms_to(
            T, Defaultable
        ), _field_conforms_to_error[
            Parent=Self,
            field_index=i,
            parent_conforms_to="Defaultable",
        ]()
        _default_init_field(Pointer(to=r.field_ref[i](self)))
```

The initializer marks the aggregate initialized before the loop so it can take
references to the fields. `ptr.unsafe_write(init_with=materialize[default])`
constructs the default in place without destroying an old value or calling a
move constructor.

### Overwritten defaults

In the example above, the default for `c` is inserted at the entry of the
manual initializer, but the body overwrites it before using it. Materializing
the default and then discarding it would be unnecessary work, as if the user
wrote:

```mojo
@fieldwise_init
struct Example[n: Int, str: String]:
    var b = Self.n + 1
    var c: List[String] = {length=Self.n, fill=Self.str}

    def __init__(out self, one_str: String):
        self.b = comptime (Self.n+1)
        # This materialized value is redundant.
        self.c = comptime (List[String]{length=Self.n, fill=Self.str})
        self.c = [one_str]
```

This potential source of inefficiency is the common problem that makes features
like this inefficient in some languages. However, Mojo utilizes ASAP destruction
for values, so it sees that the store is invalid, and already removes it
(since it is generated as a `lit.materialize_into`).

This is a guarantee, not dependent on the optimization level, that should even
apply if the field is a linear type. The redundancy is eliminated if the
initialization is unconditional, but will remain if it is only overwritten in
some paths, e.g.:

```python
def __init__(out self):
   if some_cond():
       self.defaulted_field = 1234
```

compiles into:

```python
def __init__(out self):
   self.defaulted_field = 5678
   if some_cond():
       self.defaulted_field = 1234
```
