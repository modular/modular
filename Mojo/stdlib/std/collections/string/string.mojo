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
"""Implements the core `String` type and related utilities."""

from std.builtin.globals import global_constant
from std.collections import KeyElement, Span, check_slice_bounds
from std.collections.string import CodepointsIter
from std.collections.string._parsing_numbers.parsing_floats import _atof
from std.collections.string._utf8 import (
    UTF8Chunks,
    _is_valid_utf8,
    _validate_utf8,
)
from std.collections.string.error import UTF8Error
from std.collections.string.format import _FormatUtils
from std.collections.string.string_span import (
    BytesIter,
    CodepointSliceIter,
    GraphemeIndicesIter,
    GraphemeSliceIter,
)
from std.builtin.builtin_slice import ContiguousSlice
from std.hash.hasher import Hasher
from std.reflection import call_location
from std.format.tstring import TString
from std.format._utils import (
    flushing_write_buffer_bytes,
    _TotalWritableBytes,
    _FlushingWriteBuffer,
)
from std.os import PathLike, abort
from std._plugin import CurrentPlugin
from std.atomic import Atomic, Ordering, fence
from std.sys import size_of, bit_width_of
from std.ffi import c_char, CStringSpan
from std.sys.info import is_32bit

from std.bit import count_leading_zeros
from std.memory import (
    alloc,
    Layout,
    MaybeUninit,
    ThinAllocation,
    dealloc,
    unsafe_memcmp,
    unsafe_memcpy,
    unsafe_memset,
)
from std.python import ConvertibleFromPython, ConvertibleToPython, PythonObject
from std.utils._nicheable import NicheIndex, UnsafeNicheable

# ===----------------------------------------------------------------------=== #
# String
# ===----------------------------------------------------------------------=== #


@stable(since="1.0")
struct String(
    Boolable,
    Comparable,
    ConvertibleFromPython,
    ConvertibleToPython,
    Defaultable,
    FloatableRaising,
    ImplicitlyCopyable,
    IntableRaising,
    KeyElement,
    PathLike,
    UnsafeNicheable,
    Writable,
    Writer,
):
    """Represents a mutable string.

    This is Mojo's primary text representation, designed to efficiently handle
    UTF-8 encoded text while providing a safe and ergonomic interface for
    string manipulation.

    You can create a `String` by assigning a string literal to a variable or
    with the `String` constructor:

    ```mojo
    # From string literals (String type is inferred)
    var hello = "Hello"

    # From String constructor
    var world = String("World")
    print(hello, world)    # "Hello World"
    ```

    You can convert many Mojo types to a `String` because it's common to
    implement the [`Writable`](/docs/std/format/Writable/) trait:

    ```mojo
    var int : Int = 42
    print(String(int))    # "42"
    ```

    If you have a custom type you want to convert to a string, you can implement
    the [`Writable`](/docs/std/format/Writable/) trait like this:

    ```mojo
    @fieldwise_init
    struct Person(Writable):
        var name: String
        var age: Int

        def write_to(self, mut writer: Some[Writer]):
            t"{self.name} ({self.age})".write_to(writer)

    var person = Person("Alice", 30)
    print(String(person))      # => Alice (30)
    ```

    However, `print()` doesn't actually specify `String` as its argument type.
    Instead, it accepts any type that conforms to the
    [`Writable`](/docs/std/format/Writable/) trait (`String` conforms to
    this trait, which is why you can pass it to `print()`). That means it's
    actually more efficient to pass any type that implements `Writable`
    directly to `print()` (instead of first converting it to `String`).
    For example, float types are also writable:

    ```mojo
    var float : Float32 = 3.14
    print(float)
    ```

    Be aware of the following characteristics when working with `String`:

    - **UTF-8 encoding**: Strings store UTF-8 encoded text, so byte length may
      differ from character count. Use `text.count_codepoints()` to get
      the codepoint count:

      ```mojo
      var text = "café"                # 4 Unicode characters
      print(text.byte_length())        # Prints 5 (é is 2 bytes in UTF-8)
      print(text.count_codepoints())   # Prints 4 (correct Unicode count)
      ```

    - **Always mutable**: You can modify strings in-place:

      ```mojo
      var message = "Hello"
      message += " World"        # In-place concatenation
      print(message)             # "Hello World"
      ```

      If you want a compile-time immutable string, use `comptime`:

      ```mojo
      comptime GREETING = "Immutable string"  # Fixed at compile time
      GREETING = "Not gonna happen"        # error: expression must be mutable in assignment
      ```

    - **Value semantics**: String assignment creates a copy, but it's optimized
    with copy-on-write so that the actual copying happens only if/when one of
    the strings is modified.

      ```mojo
      var str1 = "Hello"
      var str2 = str1            # Currently references the same data
      str2 += " World"           # Now str2 becomes a copy of str1
      print(str1)                # "Hello"
      print(str2)                # "Hello World"
      ```

    More examples:

    ```mojo
    var text = "Hello"

    # String properties and indexing
    print(text.byte_length())                 # 5
    print(text[byte=1])                       # e (byte slice)
    print(text[byte=text.byte_length() - 1])  # o (last character)

    # In-place concatenation
    text += " World"
    print(text)

    # Searching and checking
    if "World" in text:
        print("Found 'World' in text")

    if case .some(pos) = text.find("World"):
        print("'World' found at position:", pos)

    # String replacement
    var replaced = text.replace("Hello", "Hi")   # "Hi World"
    print(replaced)

    # String formatting
    var name = "Alice"
    var age = 30
    var formatted = "{} is {} years old".format(name, age)
    print(formatted)    # "Alice is 30 years old"
    ```

    Related functions:

    - String-to-number conversions:
      [`atof()`](/docs/std/collections/string/string/atof/),
      [`atol()`](/docs/std/collections/string/string/atol/)).
    - Character code conversions:
      [`chr()`](/docs/std/collections/string/string/chr/),
      [`ord()`](/docs/std/collections/string/string/ord/)).
    - String formatting:
      [`format()`](/docs/std/collections/string/string/String/#format).

    Related types:

    - [`StringSpan`](/docs/std/collections/string/string_span/StringSpan/): A non-owning
      view of string data, which can be either mutable or immutable.
    - [`StaticString`](/docs/std/collections/string/string_span/#StaticString): An
      alias for an immutable constant `StringSpan`.
    - [`StringLiteral`](/docs/std/builtin/string_literal/StringLiteral/): A
      string literal. String literals are compile-time values.
    """

    comptime _InteriorOrigin[origin: Origin] = origin._get_owned_interior[
        "bytes"
    ]

    # Fields: String has two forms - the declared form here, and the "inline"
    # form when '_capacity_or_data.is_inline()' is true. The inline form
    # clobbers these fields (except the top byte of the capacity field) with
    # the string data.
    var _ptr_or_data: Pointer[UInt8, MutUntrackedOrigin]
    """The underlying storage for the string data."""
    var _len_or_data: Int
    """The number of bytes in the string data."""
    var _capacity_or_data: Int
    """The capacity and bit flags for this String."""

    # Useful string aliases.
    comptime ascii_lowercase = "abcdefghijklmnopqrstuvwxyz"
    """All lowercase ASCII letters."""

    comptime ascii_uppercase = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    """All uppercase ASCII letters."""

    comptime ascii_letters = Self.ascii_lowercase + Self.ascii_uppercase
    """All ASCII letters (lowercase and uppercase)."""

    comptime digits = "0123456789"
    """All decimal digit characters."""

    comptime hex_digits = Self.digits + "abcdef" + "ABCDEF"
    """All hexadecimal digit characters."""

    comptime oct_digits = "01234567"
    """All octal digit characters."""

    comptime punctuation = """!"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"""
    """All ASCII punctuation characters."""

    comptime printable = Self.digits + Self.ascii_letters + Self.punctuation + " \t\n\r\v\f"
    """All printable ASCII characters."""

    @doc_hidden
    @deprecated(use=ascii_lowercase)
    comptime ASCII_LOWERCASE = Self.ascii_lowercase
    """Alias for `ascii_lowercase`."""

    @doc_hidden
    @deprecated(use=ascii_uppercase)
    comptime ASCII_UPPERCASE = Self.ascii_uppercase
    """Alias for `ascii_uppercase`."""

    @doc_hidden
    @deprecated(use=ascii_letters)
    comptime ASCII_LETTERS = Self.ascii_letters
    """Alias for `ascii_letters`."""

    @doc_hidden
    @deprecated(use=digits)
    comptime DIGITS = Self.digits
    """Alias for `digits`."""

    @doc_hidden
    @deprecated(use=hex_digits)
    comptime HEX_DIGITS = Self.hex_digits
    """Alias for `hex_digits`."""

    @doc_hidden
    @deprecated(use=oct_digits)
    comptime OCT_DIGITS = Self.oct_digits
    """Alias for `oct_digits`."""

    @doc_hidden
    @deprecated(use=punctuation)
    comptime PUNCTUATION = Self.punctuation
    """Alias for `punctuation`."""

    @doc_hidden
    @deprecated(use=printable)
    comptime PRINTABLE = Self.printable
    """Alias for `printable`."""

    # ===------------------------------------------------------------------=== #
    # String Implementation Details
    # ===------------------------------------------------------------------=== #
    # This is the number of bytes that can be stored inline in the string value.
    # 'String' is 3 words in size and we use the top byte of the capacity field
    # to store flags.
    comptime _inline_capacity = bit_width_of[DType.int]() // 8 * 3 - 1
    """Maximum bytes for inline (SSO) string storage."""

    # When _flag_has_nul_terminator is set, the byte past the end of the string
    # is known to be an accessible 'nul' terminator.
    comptime _flag_has_nul_terminator = 1 << (bit_width_of[DType.int]() - 3)
    """Flag indicating string has accessible nul terminator."""

    # When _flag_is_ref_counted is set, the string is pointing to a mutable
    # buffer that may have other references to it.
    comptime _flag_is_ref_counted = 1 << (bit_width_of[DType.int]() - 2)
    """Flag indicating string uses reference-counted storage."""

    # When _flag_is_inline is set, the string is inline or "Short String
    # Optimized" (SSO). The first 23 bytes of the fields are treated as UTF-8
    # data
    comptime _flag_is_inline = 1 << (bit_width_of[DType.int]() - 1)
    """Flag indicating string uses inline (SSO) storage."""

    # gives us 5 bits for the length.
    comptime _inline_length_start = bit_width_of[DType.int]() - 8
    """Bit position where inline length field starts."""

    comptime _inline_length_mask = 0b1_1111 << Self._inline_length_start
    """Bit mask for extracting inline string length."""

    # This is the size to offset the pointer by, to get access to the
    # atomic reference count prepended to the UTF-8 data.
    comptime _ref_count_size = size_of[Atomic[Int]]()
    """Size of the reference count prefix for heap strings."""

    @doc_hidden
    @deprecated(
        "`String.INLINE_CAPACITY` is an implementation detail and will be"
        " removed."
    )
    comptime INLINE_CAPACITY = Self._inline_capacity
    """Maximum bytes for inline (SSO) string storage."""

    @doc_hidden
    @deprecated(
        "`String.FLAG_HAS_NUL_TERMINATOR` is an implementation detail and"
        " will be removed."
    )
    comptime FLAG_HAS_NUL_TERMINATOR = Self._flag_has_nul_terminator
    """Flag indicating string has accessible nul terminator."""

    @doc_hidden
    @deprecated(
        "`String.FLAG_IS_REF_COUNTED` is an implementation detail and will be"
        " removed."
    )
    comptime FLAG_IS_REF_COUNTED = Self._flag_is_ref_counted
    """Flag indicating string uses reference-counted storage."""

    @doc_hidden
    @deprecated(
        "`String.FLAG_IS_INLINE` is an implementation detail and will be"
        " removed."
    )
    comptime FLAG_IS_INLINE = Self._flag_is_inline
    """Flag indicating string uses inline (SSO) storage."""

    @doc_hidden
    @deprecated(
        "`String.INLINE_LENGTH_START` is an implementation detail and will be"
        " removed."
    )
    comptime INLINE_LENGTH_START = Self._inline_length_start
    """Bit position where inline length field starts."""

    @doc_hidden
    @deprecated(
        "`String.INLINE_LENGTH_MASK` is an implementation detail and will be"
        " removed."
    )
    comptime INLINE_LENGTH_MASK = Self._inline_length_mask
    """Bit mask for extracting inline string length."""

    @doc_hidden
    @deprecated(
        "`String.REF_COUNT_SIZE` is an implementation detail and will be"
        " removed."
    )
    comptime REF_COUNT_SIZE = Self._ref_count_size
    """Size of the reference count prefix for heap strings."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    @stable(since="1.0")
    @inline(.nodebug)
    def __deinit__(deinit self):
        """Destroy the string data."""
        self._drop_ref()

    @stable(since="1.1")
    @inline(.nodebug)
    def __init__(out self):
        """Construct an empty string."""
        # An empty inline string stores all-zero bytes in this field, which
        # `unsafe_from_address` would reject as a null address.
        var zero = 0
        self._ptr_or_data = Pointer(to=zero).unsafe_bitcast[
            Pointer[UInt8, MutUntrackedOrigin]
        ]()[]
        self._len_or_data = 0
        self._capacity_or_data = Self._flag_is_inline

    @stable(since="1.1")
    @inline(.nodebug)
    def __init__(out self, *, capacity_bytes: Int):
        """Construct an empty string with at least a given capacity.

        Args:
            capacity_bytes: The minimum capacity (in bytes) to allocate.
        """
        if capacity_bytes <= Self._inline_capacity:
            self = Self()
        else:
            self._capacity_or_data = (capacity_bytes + 7) >> 3
            self._ptr_or_data = Self._alloc(self._capacity_or_data << 3)
            self._len_or_data = 0
            self._set_ref_counted()

    @inline(.nodebug)
    @stable(since="1.0")
    @implicit  # does not allocate.
    def __init__(out self, data: StaticString, /):
        """Construct a `String` from a `StaticString` without allocating.

        Args:
            data: The static constant string to refer to.
        """
        self._len_or_data = data._slice._len
        # TODO: Validate the safety of this.
        # Safety: This should be safe since we set `capacity_or_data` to 0.
        # Meaning any mutation will cause us to either reallocate or inline
        # the string.
        self._ptr_or_data = data._slice._data.unsafe_mut_cast[
            True
        ]().unsafe_origin_cast[MutUntrackedOrigin]()
        # Always use static constant representation initially, defer inlining
        # decision until mutation to avoid unnecessary unsafe_memcpy.
        self._capacity_or_data = 0

    @inline(.nodebug)
    @stable(since="1.0")
    @implicit  # does not allocate.
    def __init__(out self, data: StringLiteral, /):
        """Construct a `String` from a `StringLiteral` without allocating.

        Args:
            data: The static constant string to refer to.
        """
        self._len_or_data = data.byte_length()
        self._ptr_or_data = (
            data.ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        # Always use static constant representation initially, defer inlining
        # decision until mutation to avoid unnecessary unsafe_memcpy.
        self._capacity_or_data = Self._flag_has_nul_terminator

    def __init__(out self, tstring: TString):
        """Construct a string from a TString (template string).

        This constructor enables explicit conversion from TString to String.

        Args:
            tstring: The TString to convert to a String.
        """
        self = Self()
        tstring.write_to(self)

    def __init__(out self, *, unsafe_from_utf8: Span[Byte, _]):
        """Construct a string by copying the data. This constructor is explicit
        because it can involve memory allocation.

        Consider using the `String(from_utf8=...)` or
        `String(from_utf8_lossy=...)` constructors instead, as they are safer
        alternatives to the `unsafe_from_utf8` constructor.

        Args:
            unsafe_from_utf8: The utf8 bytes to copy.

        Safety:
            `unsafe_from_utf8` MUST be valid UTF-8 encoded data.
        """
        assert _is_valid_utf8(
            unsafe_from_utf8
        ), "String: span is not valid UTF-8"
        var length = len(unsafe_from_utf8)
        self = Self(unsafe_uninit_length=length)
        unsafe_memcpy(
            dest=self.unsafe_ptr_mut(),
            src=unsafe_from_utf8.unsafe_ptr(),
            count=length,
        )

    @stable(since="1.0")
    def __init__(out self, *, from_utf8_lossy: Span[Byte, _]):
        """Construct a string from a span of bytes, including invalid UTF-8.

        Since `String` is guaranteed to be valid UTF-8, invalid UTF-8 sequences
        are replaced with the `U+FFFD` replacement character: `�`.

        Args:
            from_utf8_lossy: The bytes to convert to a string.

        Examples:

        ```mojo
        from std.testing import assert_equal

        # Valid UTF-8 sequence
        var fire_emoji_bytes = [Byte(0xF0), 0x9F, 0x94, 0xA5]
        var fire_emoji = String(from_utf8_lossy=fire_emoji_bytes)
        assert_equal(fire_emoji, "🔥")

        # Invalid UTF-8 sequence
        # "mojo<invalid sequence>"
        var mojo_bytes = [Byte(0x6D), 0x6F, 0x6A, 0x6F, 0xF0, 0x90, 0x80]
        var mojo = String(from_utf8_lossy=mojo_bytes)
        assert_equal(mojo, "mojo�")
        ```
        """

        comptime REPLACEMENT = StaticString("�")

        self = String(capacity_bytes=len(from_utf8_lossy))
        for chunk in UTF8Chunks(from_utf8_lossy):
            self += chunk.valid
            if len(chunk.invalid) > 0:
                self += REPLACEMENT

    def __init__(out self, *, from_utf8: Span[Byte, _]) raises UTF8Error:
        """Construct a string from a span of bytes, raising an error if the data
        is not valid UTF-8.

        Args:
            from_utf8: The bytes to convert to a string.

        Raises:
            `UTF8Error` if the bytes are not valid UTF-8.
        """
        _validate_utf8(from_utf8)
        self = String(unsafe_from_utf8=from_utf8)

    # ===------------------------------------------------------------------=== #
    # Writables
    # ===------------------------------------------------------------------=== #
    # There is duplication here to avoid passing around variadic packs in such
    # a common callsite, as that isn't free for both compilation speed and
    # register pressure.

    def __init__[
        *Ts: Writable,
    ](out self, *args: *Ts, sep: StaticString = "", end: StaticString = ""):
        """
        Construct a string by concatenating a sequence of Writable arguments.

        Args:
            args: A sequence of Writable arguments.
            sep: The separator used between elements.
            end: The String to write after printing the elements.

        Parameters:
            Ts: Types of the provided argument sequence.

        Examples:

        Construct a String from several `Writable` arguments:

        ```mojo
        var string = String(1, 2.0, "three", sep=", ")
        print(string) # "1, 2.0, three"
        ```

        Forwarding from another variadic function:

        ```mojo
        def variadic_pack_to_string[*Ts: Writable](*args: *Ts) -> String:
            return String(*args)

        _ = variadic_pack_to_string(1, ", ", 2.0, ", ", "three")
        ```
        """
        comptime assert Ts.all_conforms_to[Writable]()  # satisfy where clause.

        var total_bytes = _TotalWritableBytes()
        args._write_to(total_bytes, end=end, sep=sep)

        if total_bytes.size <= Self._inline_capacity:
            self = String()
            args._write_to(self, end=end, sep=sep)
        else:
            self = String(capacity_bytes=total_bytes.size)
            var buffer = _FlushingWriteBuffer[flushing_write_buffer_bytes](self)
            args._write_to(buffer, end=end, sep=sep)
            buffer.flush()

    def write[*Ts: Writable](mut self, *args: *Ts):
        """Write a sequence of Writable arguments to the provided Writer.

        Parameters:
            Ts: Types of the provided argument sequence.

        Args:
            args: Sequence of arguments to write to this Writer.
        """
        comptime assert Ts.all_conforms_to[Writable]()  # satisfy where clause.

        var total_bytes = _TotalWritableBytes()
        total_bytes.size += self.byte_length()
        args._write_to(total_bytes, sep="")

        if total_bytes.size <= Self._inline_capacity:
            args._write_to(self, sep="")
        else:
            self.reserve_bytes(total_bytes.size)
            var buffer = _FlushingWriteBuffer[flushing_write_buffer_bytes](self)
            args._write_to(buffer, sep="")
            buffer.flush()

    def write[T: Writable](mut self, value: T):
        """Write a single Writable argument to the provided Writer.

        Parameters:
            T: The type of the value to write, which must implement `Writable`.

        Args:
            value: The `Writable` argument to write.
        """
        value.write_to(self)

    @inline(.nodebug)
    def __init__(out self, *, unsafe_uninit_length: Int):
        """Construct a String with the specified length, with uninitialized
        memory. This is unsafe, as it relies on the caller initializing the
        elements with unsafe operations, not assigning over the uninitialized
        data.

        Args:
            unsafe_uninit_length: The number of bytes to allocate.
        """
        self = Self(capacity_bytes=unsafe_uninit_length)
        self._set_byte_length(unsafe_uninit_length)

    def __init__(
        out self,
        *,
        unsafe_from_utf8_ptr: ImmPointer[c_char, _],
    ):
        """Creates a string from a UTF-8 encoded nul-terminated pointer.

        Args:
            unsafe_from_utf8_ptr: A `Pointer[Byte]` of null-terminated bytes encoded in UTF-8.

        Safety:
            - `unsafe_from_utf8_ptr` MUST be valid UTF-8 encoded data.
            - `unsafe_from_utf8_ptr` MUST be null terminated.
        """
        # Copy the data.
        self = String(
            StringSpan(
                unsafe_from_utf8=CStringSpan(
                    unsafe_from_ptr=unsafe_from_utf8_ptr
                )
            )
        )

    def __init__(out self, *, unsafe_from_utf8_ptr: ImmPointer[UInt8, _]):
        """Creates a string from a UTF-8 encoded nul-terminated pointer.

        Args:
            unsafe_from_utf8_ptr: A `Pointer[Byte]` of null-terminated bytes encoded in UTF-8.

        Safety:
            - `unsafe_from_utf8_ptr` MUST be valid UTF-8 encoded data.
            - `unsafe_from_utf8_ptr` MUST be null terminated.
        """
        # Copy the data.
        self = String(
            StringSpan(
                unsafe_from_utf8=CStringSpan(
                    unsafe_from_ptr=unsafe_from_utf8_ptr.unsafe_bitcast[
                        c_char
                    ]()
                )
            )
        )

    @stable(since="1.0")
    @inline(.nodebug)
    def __init__(out self, *, copy: Self):
        """Copy initialize the string from another string.

        Args:
            copy: The string to copy.
        """
        # Keep inline strings inline, and static strings static.
        self._ptr_or_data = copy._ptr_or_data
        self._len_or_data = copy._len_or_data
        self._capacity_or_data = copy._capacity_or_data

        # Increment the refcount if it has a mutable buffer.
        self._add_ref()

    # ===------------------------------------------------------------------=== #
    # Capacity Field Helpers
    # ===------------------------------------------------------------------=== #

    # This includes getting and setting flags from the capacity field such as
    # null terminator, inline, and indirect. If indirect the length is also
    # stored in the capacity field.

    @inline(.nodebug)
    def capacity_bytes(self) -> Int:
        """Get the current capacity of the `String`'s internal buffer.

        Returns:
            The number of bytes that can be stored before reallocation is needed.
        """
        # Max inline capacity before reallocation.
        if self._is_inline():
            return Self._inline_capacity
        if not self._is_ref_counted():
            return self._len_or_data
        return self._capacity_or_data << 3

    @inline(.nodebug)
    def _set_nul_terminated(mut self):
        self._capacity_or_data |= Self._flag_has_nul_terminator

    @inline(.nodebug)
    def _has_nul_terminator(self) -> Bool:
        return Bool(
            UInt64(self._capacity_or_data)
            & UInt64(Self._flag_has_nul_terminator)
        )

    @inline(.nodebug)
    def _clear_nul_terminator(mut self):
        self._capacity_or_data &= ~Self._flag_has_nul_terminator

    @inline(.nodebug)
    def _is_inline(self) -> Bool:
        return Bool(
            UInt64(self._capacity_or_data) & UInt64(Self._flag_is_inline)
        )

    # Only out-of-line strings are ref counted: `String`'s niches rely on an
    # inline string never having this flag.
    @inline(.nodebug)
    def _set_ref_counted(mut self):
        self._capacity_or_data |= Self._flag_is_ref_counted

    @inline(.nodebug)
    def _is_ref_counted(self) -> Bool:
        return Bool(
            UInt64(self._capacity_or_data) & UInt64(Self._flag_is_ref_counted)
        )

    # No live `String` is both inline and ref counted, so a niche sets both
    # flags and stores its index in the bits below them. Only the flag bits
    # are meaningful in every representation; the inline form clobbers the
    # pointer, the length, and the rest of this field with string data.
    comptime _niche_flags = Self._flag_is_inline | Self._flag_is_ref_counted

    @staticmethod
    @inline(.always)
    def _capacity_field[
        origin: Origin, //
    ](memory: Pointer[MaybeUninit[Self], origin]) -> Pointer[Int, origin]:
        comptime offset = reflect[Self].field_offset[name="_capacity_or_data"]()
        return (
            memory.unsafe_bitcast[Byte]()
            .unsafe_offset(offset)
            .unsafe_bitcast[Int]()
        )

    @staticmethod
    @inline(.always)
    @doc_hidden
    def niche_count() -> Int:
        return Self._flag_is_ref_counted

    @staticmethod
    @inline(.always)
    @doc_hidden
    def write_niche[index: Int](memory: MutPointer[MaybeUninit[Self], _]):
        Self._capacity_field(memory).unsafe_write(Self._niche_flags | index)

    @staticmethod
    @inline(.always)
    @doc_hidden
    def classify_niche(memory: ImmPointer[MaybeUninit[Self], _]) -> NicheIndex:
        var capacity = Self._capacity_field(memory)[]
        if capacity & Self._niche_flags != Self._niche_flags:
            return .not_a_niche
        return NicheIndex(capacity & ~Self._niche_flags)

    # ===------------------------------------------------------------------=== #
    # Pointer Field Helpers
    # ===------------------------------------------------------------------=== #

    # This includes helpers for the allocated atomic ref count used for
    # out-of-line strings, which is stored before the UTF-8 data.

    @inline(.nodebug)
    def _refcount(self) -> ref[self._ptr_or_data.origin] Atomic[Int]:
        # The header is stored before the string data.
        return self._ptr_or_data.unsafe_offset(
            -Self._ref_count_size
        ).unsafe_bitcast[Atomic[Int]]()[]

    @inline(.nodebug)
    def _is_unique(mut self) -> Bool:
        """Return true if the refcount is 1."""
        if UInt64(self._capacity_or_data) & UInt64(Self._flag_is_ref_counted):
            return self._refcount().load[ordering=.relaxed]() == 1
        else:
            return False

    @inline(.nodebug)
    def _add_ref(mut self):
        """Atomically increment the refcount."""
        comptime if not CurrentPlugin.supports_atomic_rmw[DType.int]:
            # No-op where the refcount's atomics don't lower (64-bit on
            # Metal). See MSTDL-2907.
            return
        if self._capacity_or_data & Self._flag_is_ref_counted:
            # See `ArcPointer`'s refcount implementation for more details on the
            # use of memory orderings.
            _ = self._refcount().fetch_add[ordering=.relaxed](1)

    @inline(.nodebug)
    def _drop_ref(mut self):
        """Atomically decrement the refcount and deallocate self if the result
        hits zero."""
        comptime if not CurrentPlugin.supports_atomic_rmw[DType.int]:
            # No-op where the refcount's atomics don't lower (64-bit on
            # Metal). See MSTDL-2907.
            return
        # If indirect or inline we don't need to do anything.
        if self._capacity_or_data & Self._flag_is_ref_counted:
            var ptr = self._ptr_or_data.unsafe_offset(-Self._ref_count_size)
            var refcount = ptr.unsafe_bitcast[Atomic[Int]]()
            if refcount[].fetch_sub[ordering=.release](1) == 1:
                fence[ordering=.acquire]()
                dealloc(
                    ThinAllocation(unsafe_owned_ptr=ptr).unsafe_with_layout(
                        Layout[Byte](
                            _unsafe_unchecked_length=self.capacity_bytes()
                            + Self._ref_count_size
                        )
                    )
                )

    @staticmethod
    def _alloc(capacity: Int) -> Pointer[Byte, MutUntrackedOrigin]:
        """Allocate space for a new out-of-line string buffer."""
        var ptr = alloc(
            Layout[Byte](length=capacity + Self._ref_count_size)
        ).unsafe_leak()

        # Initialize the Atomic refcount into the header.
        ptr.unsafe_bitcast[Atomic[Int]]().unsafe_write(
            init_with=lambda (): Atomic[Int](1)
        )

        # Return a pointer to right after the header, which is where the string
        # data will be stored.
        return ptr.unsafe_offset(Self._ref_count_size)

    # ===------------------------------------------------------------------=== #
    # Factory dunders
    # ===------------------------------------------------------------------=== #

    def write_string(mut self, string: StringSpan):
        """
        Write a `StringSpan` to this `String`.

        Args:
            string: The `StringSpan` to write to this String.
        """
        self._iadd(string.as_bytes())

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    @doc_hidden
    @unavailable(
        "String does not support direct positional indexing like `s[i]`"
        " because Mojo strings are UTF-8 encoded, and the same position can"
        " mean three different things. Use one of: `s[byte=i]` for a raw"
        " UTF-8 byte, `s[codepoint=i]` for a Unicode code point, or"
        " `s[grapheme=i]` for a user-visible character (grapheme cluster)."
    )
    def __getitem__(
        self, _index: Some[Indexer], /
    ) -> StringSpan[origin_of(self)]:
        ...

    @doc_hidden
    @unavailable(
        "String does not support direct positional slicing like `s[a:b]`"
        " because Mojo strings are UTF-8 encoded, and the same range can"
        " mean different things. Use `s[byte=a:b]` to slice by raw UTF-8"
        " byte positions, or `s[codepoint=a:b]` to slice by Unicode code"
        " points."
    )
    def __getitem__(
        self, _slice: ContiguousSlice, /
    ) -> StringSpan[origin_of(self)]:
        ...

    @doc_hidden
    @unavailable(
        "String does not support `__len__` because Mojo strings are UTF-8"
        " encoded, so a single length is ambiguous: it could mean the number"
        " of UTF-8 bytes, the number of Unicode code points, or the number of"
        " user-visible characters (grapheme clusters). Use `s.byte_length()`"
        " or `len(s.bytes())` for the number of UTF-8 bytes,"
        " `len(s.codepoints())` for Unicode code points, or"
        " `len(s.graphemes())` for grapheme clusters."
    )
    def __len__(self) -> Int:
        ...

    @inline(.always)
    def __getitem__(
        self, *, byte: Int
    ) -> StringSpan[Self._InteriorOrigin[origin_of(self)]]:
        """Gets a single byte at the specified byte index.

        This performs byte-level indexing, not character (codepoint) indexing.
        For strings containing multi-byte UTF-8 characters `byte` must fall on
        a codepoint boundary and an entire codepoint will be returned.
        Aborts if `byte` does not fall on a codepoint boundary.

        Args:
            byte: The byte index (0-based).

        Returns:
            A StringSpan containing a single byte at the specified position.
        """
        var string_slice = self._interior_slice()
        var idx = index(byte)
        string_slice._check_valid_index(idx)
        return string_slice._unchecked_get_byte(idx)

    @inline(.always)
    def __getitem__[
        I: Indexer, //
    ](self, *, byte: I) -> StringSpan[Self._InteriorOrigin[origin_of(self)]]:
        """Gets a single byte at the specified byte index.

        This performs byte-level indexing, not character (codepoint) indexing.
        For strings containing multi-byte UTF-8 characters `byte` must fall on
        a codepoint boundary and an entire codepoint will be returned.
        Aborts if `byte` does not fall on a codepoint boundary.

        Parameters:
            I: A type that can be used as an index.

        Args:
            byte: The byte index (0-based).

        Returns:
            A StringSpan containing a single byte at the specified position.
        """
        var string_slice = self._interior_slice()
        var idx = index(byte)
        string_slice._check_valid_index(idx)
        return string_slice._unchecked_get_byte(idx)

    @inline(.always)
    def __getitem__(
        self, *, byte: IntLiteral
    ) -> StringSpan[Self._InteriorOrigin[origin_of(self)]]:
        """Gets a single byte at the specified byte index.

        This performs byte-level indexing, not character (codepoint) indexing.
        For strings containing multi-byte UTF-8 characters `byte` must fall on
        a codepoint boundary and an entire codepoint will be returned.
        Aborts if `byte` does not fall on a codepoint boundary.

        Args:
            byte: The byte index (0-based).

        Returns:
            A StringSpan containing a single byte at the specified position.
        """
        comptime assert IntLiteral[byte.value]() >= 0, (
            "negative indexing is not supported, use e.g."
            " `string[byte=string.byte_length() - 1]`"
        )
        var string_slice = self._interior_slice()
        string_slice._check_valid_index(byte)
        return string_slice._unchecked_get_byte(byte)

    @inline(.always)
    def __getitem__(
        self, *, byte: ContiguousSlice
    ) -> StringSpan[Self._InteriorOrigin[origin_of(self)]]:
        """Gets a substring at the specified byte positions.

        This performs byte-level slicing, not character (codepoint) slicing.
        The start and end positions are byte indices. For strings containing
        multi-byte UTF-8 characters, slicing at byte positions that do not fall
        on codepoint boundaries will abort.

        Aborts if `byte`'s start or end index is out of bounds (valid range
        is `0` to `self.byte_length()`, inclusive), or if start is greater
        than end. Negative indices are not supported and always abort.

        Args:
            byte: A slice that specifies byte positions of the new substring.

        Returns:
            A StringSpan containing the bytes in the specified range.
        """
        _ = check_slice_bounds(byte, self.byte_length(), call_location())
        return self._interior_slice()[byte=byte]

    def __getitem__[
        I: Indexer, //
    ](self, *, codepoint: I) -> StringSpan[
        Self._InteriorOrigin[origin_of(self)]
    ]:
        """Gets the character at the specified position.

        Parameters:
            I: A type that can be used as an index.

        Args:
            codepoint: The codepoint index.

        Returns:
            A `StringSpan` view containing the unicode codepoint at the
            specified position.
        """
        return self._interior_slice()[codepoint=codepoint]

    @inline(.always)
    def __getitem__(
        self, *, codepoint: ContiguousSlice
    ) -> StringSpan[Self._InteriorOrigin[origin_of(self)]]:
        """Gets a substring at the specified codepoint positions.

        Args:
            codepoint: A slice that specifies codepoint positions of the new
                substring.

        Returns:
            A StringSpan containing the codepoints in the specified range.
        """
        return self._interior_slice()[codepoint=codepoint]

    @inline(.always)
    def __getitem__(
        self, *, grapheme: Some[Indexer]
    ) -> StringSpan[Self._InteriorOrigin[origin_of(self)]]:
        """Gets the character at the specified position.

        Args:
            grapheme: The grapheme index.

        Returns:
            A `StringSpan` view containing the unicode grapheme at the
            specified position.
        """
        return self._interior_slice()[grapheme=grapheme]

    @stable(since="1.0")
    def __eq__(self, rhs: String) -> Bool:
        """Compares two Strings if they have the same values.

        Args:
            rhs: The rhs of the operation.

        Returns:
            True if the Strings are equal and False otherwise.
        """
        # Early exit if lengths differ
        var self_len = self.byte_length()
        var other_len = rhs.byte_length()
        if self_len != other_len:
            return False
        var self_ptr = self.unsafe_ptr()
        var rhs_ptr = rhs.unsafe_ptr()
        # same pointer and length, so equal
        if self_len == 0 or self_ptr == rhs_ptr:
            return True
        # Compare memory directly
        return unsafe_memcmp(self_ptr, rhs_ptr, self_len) == 0

    @inline(.nodebug)
    @stable(since="1.0")
    def __eq__(self, other: StringSpan) -> Bool:
        """Compares two Strings if they have the same values.

        Args:
            other: The rhs of the operation.

        Returns:
            True if the Strings are equal and False otherwise.
        """
        return StringSpan(self) == other

    @inline(.nodebug)
    @stable(since="1.0")
    def __ne__(self, other: StringSpan) -> Bool:
        """Compares two Strings if they have the same values.

        Args:
            other: The rhs of the operation.

        Returns:
            True if the Strings are equal and False otherwise.
        """
        return StringSpan(self) != other

    @inline(.nodebug)
    def __lt__(self, rhs: String) -> Bool:
        """Compare this String to the RHS using LT comparison.

        Args:
            rhs: The other String to compare against.

        Returns:
            True if this String is strictly less than the RHS String and False
            otherwise.
        """
        return StringSpan(self) < StringSpan(rhs)

    @staticmethod
    def _add(lhs: Span[Byte, _], rhs: Span[Byte, _]) -> String:
        var lhs_len = len(lhs)
        var rhs_len = len(rhs)

        var result = String(unsafe_uninit_length=lhs_len + rhs_len)
        var result_ptr = result.unsafe_ptr_mut()
        unsafe_memcpy(dest=result_ptr, src=lhs.unsafe_ptr(), count=lhs_len)
        unsafe_memcpy(
            dest=result_ptr.unsafe_offset(lhs_len),
            src=rhs.unsafe_ptr(),
            count=rhs_len,
        )
        return result^

    def __add__(self, other: StringSpan) -> String:
        """Creates a string by appending a string slice at the end.

        Args:
            other: The string slice to append.

        Returns:
            The new constructed string.
        """
        return Self._add(self.as_bytes(), other.as_bytes())

    def _unsafe_append_byte(mut self, byte: Byte):
        """Appends a byte to the string assuming the capacity is sufficient.

        This helper is inherently unsafe as it does not check if the capacity is
        sufficient and does not check UTF-8 validity.
        """
        assert (
            self.capacity_bytes() > self.byte_length()
        ), "String: capacity is not sufficient"
        var length = self.byte_length()
        self.unsafe_ptr_mut().unsafe_offset(length).write(byte)
        self._set_byte_length(length + 1)

    def append(mut self, codepoint: Codepoint):
        """Append a codepoint to the string.

        Args:
            codepoint: The codepoint to append.
        """
        self._clear_nul_terminator()
        var length = self.byte_length()
        var new_length = length + codepoint.utf8_byte_length()
        _ = codepoint.unsafe_write_utf8(
            self.unsafe_ptr_mut(new_length).unsafe_offset(length)
        )
        self._set_byte_length(new_length)

    def __radd__(self, other: StringSpan[_]) -> String:
        """Creates a string by prepending another string slice to the start.

        Args:
            other: The string to prepend.

        Returns:
            The new constructed string.
        """
        return Self._add(other.as_bytes(), self.as_bytes())

    def _iadd(mut self, other: ImmSpan[Byte, _]):
        var other_len = len(other)
        if other_len == 0:
            return
        var old_len = self.byte_length()
        var new_len = old_len + other_len
        unsafe_memcpy(
            dest=self.unsafe_ptr_mut(new_len).unsafe_offset(old_len),
            src=other.unsafe_ptr(),
            count=other_len,
        )
        self._set_byte_length(new_len)
        self._clear_nul_terminator()

    def __iadd__(mut self, other: StringSpan[_]):
        """Appends another string slice to this string.

        Args:
            other: The string to append.
        """
        self._iadd(other.as_bytes())

    def __iter__(
        self,
    ) -> GraphemeSliceIter[Self._InteriorOrigin[origin_of(self)]]:
        """Iterate over the grapheme clusters in the string.

        A grapheme cluster is what a user would typically think of as a
        single "character" on screen. See `graphemes()` for the precise
        definition.

        To iterate by Unicode codepoint or by byte instead, use
        `codepoints()`/`codepoint_slices()` or `bytes()`.

        Returns:
            An iterator yielding each grapheme cluster as a `StringSpan`.
        """
        return self.graphemes()

    def __reversed__(
        self,
    ) -> GraphemeSliceIter[Self._InteriorOrigin[origin_of(self)], False]:
        """Iterate backwards over the grapheme clusters in the string.

        A grapheme cluster is what a user would typically think of as a
        single "character" on screen. See `graphemes()` for the precise
        definition.

        Returns:
            A reverse iterator yielding each grapheme cluster as a
            `StringSpan`.
        """
        return self.graphemes_reversed()

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    @inline(.nodebug)
    def __bool__(self) -> Bool:
        """Checks if the string is not empty.

        Returns:
            True if the string length is greater than zero, and False otherwise.
        """
        return self.byte_length() > 0

    @inline(.nodebug)
    def __fspath__(self) -> String:
        """Return the file system path representation (just the string itself).

        Returns:
          The file system path representation as a string.
        """
        return self

    def __init__(out self, *, py: PythonObject) raises:
        """Construct a `String` from a PythonObject.

        Args:
            py: The PythonObject to convert from.

        Raises:
            An error if the conversion failed.
        """
        var str_obj = py.__str__()
        self = String(StringSpan(unsafe_borrowed_obj=str_obj))
        # keep python object alive so the copy can occur
        _ = str_obj

    comptime ConversionToPythonErrorType = Error
    """The error type raised if conversion to a PythonObject fails."""

    def to_python_object(var self) raises -> PythonObject:
        """Convert this value to a Python `str` object.

        Returns:
            A PythonObject representing this value.

        Raises:
            If the Python runtime is not initialized or conversion fails.
        """
        return StringSpan(self).to_python_object()

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """
        Formats this string to the provided Writer.

        Args:
            writer: The object to write to.
        """
        writer.write_string(self)

    def write_repr_to(self, mut writer: Some[Writer]):
        """Formats this string slice to the provided `Writer`.

        Args:
            writer: The object to write to.

        Notes:
            Mojo's repr always prints single quotes (`'`) at the start and end
            of the repr. Any single quote inside a string should be escaped
            (`\\'`).
        """
        StringSpan(self).write_repr_to(writer)

    def join[T: Copyable & Writable](self, elems: Span[T, _]) -> String:
        """Joins string elements using the current string as a delimiter.

        Parameters:
            T: The type of the elements. Must implement the `Copyable`,
                and `Writable` traits.

        Args:
            elems: The input values.

        Returns:
            The joined string.

        Notes:
            - Defaults to writing directly to the string if the bytes
            fit in an inline `String`, otherwise will process it by chunks.
        """
        return StringSpan(self).join(elems)

    def bytes(self) -> BytesIter[Self._InteriorOrigin[origin_of(self)]]:
        """Returns an iterator over the raw UTF-8 bytes of this string.

        Unlike `codepoints()` and `graphemes()`, this iterator operates at the
        byte level and yields individual `Byte` values without interpreting
        multi-byte UTF-8 sequences.

        Returns:
            An iterator type that returns successive `Byte` values stored in
            this string.

        Examples:

        Iterate over the bytes of an ASCII string:

        ```mojo
        from std.testing import assert_equal, assert_raises

        var s = String("abc")
        var iter = s.bytes()
        assert_equal(next(iter), Byte(ord("a")))
        assert_equal(next(iter), Byte(ord("b")))
        assert_equal(next(iter), Byte(ord("c")))
        with assert_raises[StopIteration]():
            _ = next(iter)
        ```

        Multi-byte UTF-8 sequences are yielded as individual bytes:

        ```mojo
        from std.testing import assert_equal

        # "é" is encoded in UTF-8 as two bytes: 0xC3 0xA9.
        var s = String("é")
        var iter = s.bytes()
        assert_equal(next(iter), Byte(0xC3))
        assert_equal(next(iter), Byte(0xA9))
        ```
        """
        return self._interior_slice().bytes()

    def codepoints(
        self,
    ) -> CodepointsIter[Self._InteriorOrigin[origin_of(self)]]:
        """Returns an iterator over the `Codepoint`s encoded in this string slice.

        Returns:
            An iterator type that returns successive `Codepoint` values stored in
            this string slice.

        Examples:

        Print the characters in a string:

        ```mojo
        from std.testing import assert_equal, assert_raises

        var s = "abc"
        var iter = s.codepoints()
        assert_equal(iter.__next__(), Codepoint("a"))
        assert_equal(iter.__next__(), Codepoint("b"))
        assert_equal(iter.__next__(), Codepoint("c"))
        with assert_raises[StopIteration]():
            _ = iter.__next__()
        ```

        `codepoints()` iterates over Unicode codepoints, and supports multibyte
        codepoints:

        ```mojo
        from std.testing import assert_equal, assert_raises

        # A visual character composed of a combining sequence of 2 codepoints.
        var s = "á"
        assert_equal(s.byte_length(), 3)

        var iter = s.codepoints()
        assert_equal(iter.__next__(), Codepoint("a"))
         # U+0301 Combining Acute Accent
        assert_equal(iter.__next__().to_u32(), 0x0301)
        with assert_raises[StopIteration]():
            _ = iter.__next__()
        ```
        """
        return self._interior_slice().codepoints()

    def codepoint_slices(
        self,
    ) -> CodepointSliceIter[Self._InteriorOrigin[origin_of(self)]]:
        """Returns an iterator over single-character slices of this string.

        Each returned slice points to a single Unicode codepoint encoded in the
        underlying UTF-8 representation of this string.

        Returns:
            An iterator of references to the string elements.

        Examples:

        Iterate over the character slices in a string:

        ```mojo
        from std.testing import assert_equal, assert_raises, assert_true

        var s = "abc"
        var iter = s.codepoint_slices()
        assert_true(iter.__next__() == "a")
        assert_true(iter.__next__() == "b")
        assert_true(iter.__next__() == "c")
        with assert_raises[StopIteration]():
            _ = iter.__next__()
        ```
        """
        return self._interior_slice().codepoint_slices()

    def codepoint_slices_reversed(
        self,
    ) -> CodepointSliceIter[Self._InteriorOrigin[origin_of(self)], False]:
        """Iterates backwards over the string, returning single-character slices.

        Each returned slice points to a single Unicode codepoint encoded in the
        underlying UTF-8 representation of this string, starting from the end
        and moving towards the beginning.

        Returns:
            A reversed iterator of references to the string elements.
        """
        return self._interior_slice().codepoint_slices_reversed()

    def graphemes(
        self,
    ) -> GraphemeSliceIter[Self._InteriorOrigin[origin_of(self)]]:
        """Return an iterator over the grapheme clusters in this string.

        A grapheme cluster is what a user would typically think of as a
        single "character" on screen.

        Returns:
            An iterator yielding each grapheme cluster as a `StringSpan`.
        """
        return self._interior_slice().graphemes()

    def graphemes_reversed(
        self,
    ) -> GraphemeSliceIter[Self._InteriorOrigin[origin_of(self)], False]:
        """Return an iterator over the grapheme clusters in this string,
        yielding them in reverse order.

        See `graphemes()` for the definition of a grapheme cluster.

        Returns:
            A reverse iterator yielding each grapheme cluster as a
            `StringSpan`.
        """
        return self._interior_slice().graphemes_reversed()

    def grapheme_indices(
        self,
    ) -> GraphemeIndicesIter[Self._InteriorOrigin[origin_of(self)]]:
        """Return an iterator over grapheme clusters paired with their byte
        offsets.

        Each yielded element is a `Tuple[Int, StringSpan]` where the first
        element is the byte offset at which the grapheme begins.

        Returns:
            An iterator yielding `(byte_offset, grapheme)` pairs.
        """
        return self._interior_slice().grapheme_indices()

    def split_at_grapheme(
        self, n: Int
    ) -> Tuple[
        StringSpan[ImmOrigin(Self._InteriorOrigin[origin_of(self)])],
        StringSpan[ImmOrigin(Self._InteriorOrigin[origin_of(self)])],
    ]:
        """Split this string at the `n`-th grapheme-cluster boundary.

        Args:
            n: The grapheme-cluster boundary at which to split. Must be
                non-negative.

        Returns:
            A tuple `(prefix, suffix)` of `StringSpan`s. The prefix covers
            grapheme clusters `[0, n)` and the suffix covers the rest.
        """
        return self._interior_slice().split_at_grapheme(n)

    def count_graphemes(self) -> Int:
        """Count the number of grapheme clusters in this string.

        This is an O(n) operation.

        Returns:
            The number of grapheme clusters.
        """
        return StringSpan(self).count_graphemes()

    @inline(.nodebug)
    def _unsafe_ptr(self) -> Pointer[Byte, origin_of(self)]:
        # Carries the whole-string origin, for the public accessors that derive
        # an interior origin from it and for code that reallocates the buffer.
        if self._is_inline():
            # The string itself holds the data.
            return Pointer(to=self).unsafe_bitcast[Byte]().as_imm()
        else:
            return self._ptr_or_data.as_imm().unsafe_origin_cast[
                origin_of(self)
            ]()

    @inline(.nodebug)
    def unsafe_ptr(
        self,
    ) -> Pointer[Byte, Self._InteriorOrigin[origin_of(self)]]:
        """Retrieves a pointer to the underlying memory.

        Returns:
            The pointer to the underlying memory.
        """
        return Pointer(
            to=self._unsafe_ptr()._get_ref_with_unsafe_interior_origin[
                "bytes", origin_of(self)
            ]()
        )

    def unsafe_ptr_mut(
        mut self, var capacity: Int = 0
    ) -> Pointer[Byte, Self._InteriorOrigin[origin_of(self)]]:
        """Retrieves a mutable pointer to the unique underlying memory. Passing
        a larger capacity will reallocate the string to the new capacity if
        larger than the existing capacity, allowing you to write more data.

        Args:
            capacity: The new capacity of the string.

        Returns:
            The pointer to the underlying memory.
        """
        var new_cap = max(self.capacity_bytes(), capacity)
        # Decide on strategy for making the string mutable
        if new_cap <= Self._inline_capacity:
            if not self._is_inline():
                self._inline_string()
        elif not self._is_unique() or new_cap > self.capacity_bytes():
            self._realloc_mutable(new_cap)

        return Pointer(
            to=self._unsafe_ptr()
            .unsafe_mut_cast[True]()
            ._get_ref_with_unsafe_interior_origin["bytes", origin_of(self)]()
        )

    @inline(.always)
    def as_c_string_span(
        mut self,
    ) -> CStringSpan[ImmOrigin(Self._InteriorOrigin[origin_of(self)])]:
        """Return a `CStringSpan` to the underlying memory of the string.

        Returns:
            The `CStringSpan` of the string.
        """
        # Add a nul terminator, making the string mutable if not already
        if not self._has_nul_terminator():
            var ptr = self.unsafe_ptr_mut(capacity=self.byte_length() + 1)
            var len = self.byte_length()
            ptr.unsafe_offset(len)[] = 0
            self._capacity_or_data |= Self._flag_has_nul_terminator

        # Safety: we ensure the string is null-terminated above.
        return CStringSpan(
            unsafe_from_ptr=self.as_bytes()
            .unsafe_ptr()
            .unsafe_bitcast[c_char]()
            .as_imm()
        )

    def as_bytes(
        ref self,
    ) -> Span[Byte, Self._InteriorOrigin[origin_of(self)]]:
        """Returns a contiguous slice of the bytes owned by this string.

        Returns:
            A contiguous slice pointing to the bytes owned by this string.

        Notes:
            The returned span carries an interior origin derived from this
            string, so mutating the string (which may reallocate its buffer)
            invalidates the span at compile time.
        """

        # `unsafe_ptr()` reads `self`, so its pointer is always immutable. Build
        # the pointer here to keep the mutability of `ref self`.
        return Span(
            unsafe_ptr=Pointer(
                to=self._unsafe_ptr()._get_ref_with_unsafe_interior_origin[
                    "bytes", origin_of(self)
                ]()
            ),
            length=self.byte_length(),
        )

    def _interior_slice(
        ref self,
    ) -> StringSpan[Self._InteriorOrigin[origin_of(self)]]:
        # Canonical interior-origin string-slice view of the whole string. All
        # view-returning accessors derive from this so element/substring views
        # are invalidated when the string is mutated.
        return StringSpan(unsafe_from_utf8=self.as_bytes())

    def unsafe_as_bytes_mut(
        mut self,
    ) -> Span[Byte, Self._InteriorOrigin[origin_of(self)]]:
        """Returns a mutable contiguous slice of the bytes owned by this string.
        This name has a _mut suffix so the as_bytes() method doesn't have to
        guarantee mutability.

        Returns:
            A contiguous slice pointing to the bytes owned by this string.

        Safety:
            - Any mutation of the byte slice must uphold UTF-8 validity of the
              overall string.
        """
        return Span(unsafe_ptr=self.unsafe_ptr_mut(), length=self.byte_length())

    def byte_length(self) -> Int:
        """Get the string length in bytes.

        Returns:
            The length of this string in bytes.
        """
        if self._is_inline():
            return Int(
                UInt64(self._capacity_or_data & Self._inline_length_mask)
                >> UInt64(Self._inline_length_start)
            )
        else:
            return self._len_or_data

    @inline(.always)
    def count_codepoints(self) -> Int:
        """Calculates the length in Unicode codepoints encoded in the
        UTF-8 representation of this string.

        This is an O(n) operation, where n is the length of the string, as it
        requires scanning the full string contents.

        Returns:
            The length in Unicode codepoints.

        Examples:

            Query the length of a string, in bytes and Unicode codepoints:

            ```mojo
            from std.testing import assert_equal

            var s = StringSpan("ನಮಸ್ಕಾರ")
            assert_equal(s.count_codepoints(), 7)
            assert_equal(s.byte_length(), 21)
            ```

            Strings containing only ASCII characters have the same byte and
            Unicode codepoint length:

            ```mojo
            from std.testing import assert_equal

            var s = StringSpan("abc")
            assert_equal(s.count_codepoints(), 3)
            assert_equal(s.byte_length(), 3)
            ```

            The character length of a string with visual combining characters is
            the length in Unicode codepoints, not grapheme clusters:

            ```mojo
            from std.testing import assert_equal

            var s = StringSpan("á")
            assert_equal(s.count_codepoints(), 2)
            assert_equal(s.byte_length(), 3)
            ```

        Notes:
            This method needs to traverse the whole string to count, so it has
            a performance hit compared to using the byte length.
        """
        return StringSpan(self).count_codepoints()

    def _set_byte_length(mut self, new_len: Int):
        """Set the byte length of the `String`.

        This only updates the length field. The caller is responsible for
        ensuring the buffer holds at least `new_len` initialized bytes.

        Args:
            new_len: The new byte length to set.
        """
        if self._is_inline():
            self._capacity_or_data = (
                self._capacity_or_data & ~Self._inline_length_mask
            ) | (new_len << Self._inline_length_start)
        else:
            self._len_or_data = new_len

    def count(self, substr: StringSpan) -> Int:
        """Return the number of non-overlapping occurrences of substring
        `substr` in the string.

        If sub is empty, returns the number of empty strings between characters
        which is the length of the string plus one.

        Args:
          substr: The substring to count.

        Returns:
          The number of occurrences of `substr`.
        """
        return StringSpan(self).count(substr)

    def __contains__(self, substr: StringSpan) -> Bool:
        """Returns True if the substring is contained within the current string.

        Args:
          substr: The substring to check.

        Returns:
          True if the string contains the substring.
        """
        return substr in StringSpan(self)

    def find(self, substr: StringSpan, start: Int = 0) -> Optional[Int]:
        """Finds the offset in bytes of the first occurrence of `substr`
        starting at `start`.

        Args:
          substr: The substring to find.
          start: The offset in bytes from which to find. A negative value
            counts back from the end of the string.

        Returns:
          An `Optional` holding the offset in bytes of `substr` relative to the
          beginning of the string, or `None` if `substr` isn't found.

        Examples:

        ```mojo
        var text = String("héllo, wörld")
        print(text.find("l"))  # 3 (offsets are in bytes; "é" is 2 bytes)
        print(text.find("l", start=4))  # 4
        print(text.find("xyz"))  # None

        if case .some(index) = text.find(","):
            print(text[byte=:index])  # héllo
        ```
        """

        return StringSpan(self).find(substr, start)

    def rfind(self, substr: StringSpan, start: Int = 0) -> Optional[Int]:
        """Finds the offset in bytes of the last occurrence of `substr` starting
        at `start`.

        Args:
          substr: The substring to find.
          start: The offset in bytes from which to find. A negative value
            counts back from the end of the string.

        Returns:
          An `Optional` holding the offset in bytes of `substr` relative to the
          beginning of the string, or `None` if `substr` isn't found.

        Examples:

        ```mojo
        var path = String("/home/user/notes.txt")
        print(path.rfind("/"))  # 10
        print(path.rfind("."))  # 16
        print(path.rfind(":"))  # None

        if case .some(index) = path.rfind("/"):
            print(path[byte=index + 1 :])  # notes.txt
        ```
        """

        return StringSpan(self).rfind(substr, start=start)

    def is_ascii_whitespace(self) -> Bool:
        """Determines whether every character in the given String is a
        python whitespace String. This corresponds to Python's
        [universal separators](
            https://docs.python.org/3/library/stdtypes.html#str.splitlines)
        `" \\t\\n\\v\\f\\r\\x1c\\x1d\\x1e\\x85\\u2028\\u2029"`.

        Returns:
            True if the whole String is made up of whitespace characters
                listed above, otherwise False.
        """
        return StringSpan(self).is_ascii_whitespace()

    @inline(.always)
    def split(
        self, sep: StringSpan
    ) -> List[StringSpan[Self._InteriorOrigin[origin_of(self)]]]:
        """Split the string by a separator.

        Args:
            sep: The string to split on.

        Returns:
            A List of Strings containing the input split by the separator.

        Examples:

        ```mojo
        # Splitting a space
        _ = StringSpan("hello world").split(" ") # ["hello", "world"]
        # Splitting adjacent separators
        _ = StringSpan("hello,,world").split(",") # ["hello", "", "world"]
        # Splitting with starting or ending separators
        _ = StringSpan(",1,2,3,").split(",") # ['', '1', '2', '3', '']
        # Splitting with an empty separator
        _ = StringSpan("123").split("") # ['', '1', '2', '3', '']
        ```
        """
        return self._interior_slice().split(sep)

    @inline(.always)
    def split(
        self, sep: StringSpan, maxsplit: Int
    ) -> List[StringSpan[Self._InteriorOrigin[origin_of(self)]]]:
        """Split the string by a separator.

        Args:
            sep: The string to split on.
            maxsplit: The maximum amount of items to split from String.

        Returns:
            A List of Strings containing the input split by the separator.

        Examples:

        ```mojo
        # Splitting with maxsplit
        _ = StringSpan("1,2,3").split(",", maxsplit=1) # ['1', '2,3']
        # Splitting with starting or ending separators
        _ = StringSpan(",1,2,3,").split(",", maxsplit=1) # ['', '1,2,3,']
        # Splitting with an empty separator
        _ = StringSpan("123").split("", maxsplit=1) # ['', '123']
        ```
        """
        return self._interior_slice().split(sep, maxsplit=maxsplit)

    @inline(.always)
    def split(
        self, sep: NoneType = None
    ) -> List[StringSpan[Self._InteriorOrigin[origin_of(self)]]]:
        """Split the string by every Whitespace separator.

        Args:
            sep: None.

        Returns:
            A List of Strings containing the input split by the separator.

        Examples:

        ```mojo
        # Splitting an empty string or filled with whitespaces
        _ = StringSpan("      ").split() # []
        _ = StringSpan("").split() # []

        # Splitting a string with leading, trailing, and middle whitespaces
        _ = StringSpan("      hello    world     ").split() # ["hello", "world"]
        # Splitting adjacent universal newlines:
        _ = StringSpan(
            "hello \\t\\n\\v\\f\\r\\x1c\\x1d\\x1e\\x85world"
        ).split()  # ["hello", "world"]
        ```
        """
        return self._interior_slice().split(sep)

    @inline(.always)
    def split(
        self, sep: NoneType = None, *, maxsplit: Int
    ) -> List[StringSpan[Self._InteriorOrigin[origin_of(self)]]]:
        """Split the string by every Whitespace separator.

        Args:
            sep: None.
            maxsplit: The maximum amount of items to split from String.

        Returns:
            A List of Strings containing the input split by the separator.

        Examples:
        ```mojo
        # Splitting with maxsplit
        _ = StringSpan("1     2  3").split(maxsplit=1) # ['1', '2  3']
        ```
        """
        return self._interior_slice().split(sep, maxsplit=maxsplit)

    def splitlines(
        self, keepends: Bool = False
    ) -> List[StringSpan[Self._InteriorOrigin[origin_of(self)]]]:
        """Split the string at line boundaries. This corresponds to Python's
        [universal newlines:](
        https://docs.python.org/3/library/stdtypes.html#str.splitlines)
        `"\\r\\n"` and `"\\n\\v\\f\\r\\x1c\\x1d\\x1e\\x85\\u2028\\u2029"`.

        Args:
            keepends: If True, line breaks are kept in the resulting strings.

        Returns:
            A List of Strings containing the input split by line boundaries.
        """
        return self._interior_slice().splitlines(keepends)

    def replace(self, old: StringSpan, new: StringSpan) -> String:
        """Return a copy of the string with all occurrences of substring `old`
        if replaced by `new`.

        Args:
            old: The substring to replace.
            new: The substring to replace with.

        Returns:
            The string where all occurrences of `old` are replaced with `new`.
        """
        return StringSpan(self).replace(old, new)

    def strip(
        self, chars: StringSpan
    ) -> StringSpan[Self._InteriorOrigin[origin_of(self)]]:
        """Returns a view of the string with leading and trailing characters
        removed.

        Args:
            chars: A set of characters to be removed. Defaults to whitespace.

        Returns:
            A `StringSpan` into this string with no leading or trailing
            characters.
        """

        return self.lstrip(chars).rstrip(chars)

    def strip(
        self,
    ) -> StringSpan[Self._InteriorOrigin[origin_of(self)]]:
        """Returns a view of the string with leading and trailing whitespaces
        removed. This only takes ASCII whitespace into account:
        `" \\t\\n\\v\\f\\r\\x1c\\x1d\\x1e"`.

        Returns:
            A `StringSpan` into this string with no leading or trailing
            whitespaces.
        """
        return self.lstrip().rstrip()

    def rstrip(
        self, chars: StringSpan
    ) -> StringSpan[Self._InteriorOrigin[origin_of(self)]]:
        """Returns a view of the string with trailing characters removed.

        Args:
            chars: A set of characters to be removed. Defaults to whitespace.

        Returns:
            A `StringSpan` into this string with no trailing characters.
        """

        return self._interior_slice().rstrip(chars)

    def rstrip(
        self,
    ) -> StringSpan[Self._InteriorOrigin[origin_of(self)]]:
        """Returns a view of the string with trailing whitespaces removed. This
        only takes ASCII whitespace into account:
        `" \\t\\n\\v\\f\\r\\x1c\\x1d\\x1e"`.

        Returns:
            A `StringSpan` into this string with no trailing whitespaces.
        """
        return self._interior_slice().rstrip()

    def lstrip(
        self, chars: StringSpan
    ) -> StringSpan[Self._InteriorOrigin[origin_of(self)]]:
        """Returns a view of the string with leading characters removed.

        Args:
            chars: A set of characters to be removed. Defaults to whitespace.

        Returns:
            A `StringSpan` into this string with no leading characters.
        """

        return self._interior_slice().lstrip(chars)

    def lstrip(
        self,
    ) -> StringSpan[Self._InteriorOrigin[origin_of(self)]]:
        """Returns a view of the string with leading whitespaces removed. This
        only takes ASCII whitespace into account:
        `" \\t\\n\\v\\f\\r\\x1c\\x1d\\x1e"`.

        Returns:
            A `StringSpan` into this string with no leading whitespaces.
        """
        return self._interior_slice().lstrip()

    @stable(since="1.3")
    def __hash__[H: Hasher](self, mut hasher: H):
        """Updates hasher with the underlying bytes.

        Parameters:
            H: The hasher type.

        Args:
            hasher: The hasher instance.
        """
        StringSpan(self).__hash__(hasher)

    def lower(self) -> String:
        """Returns a copy of the string with all cased characters
        converted to lowercase.

        Returns:
            A new string where cased letters have been converted to lowercase.
        """

        return StringSpan(self).lower()

    def upper(self) -> String:
        """Returns a copy of the string with all cased characters
        converted to uppercase.

        Returns:
            A new string where cased letters have been converted to uppercase.
        """

        return StringSpan(self).upper()

    def capitalize(self) -> String:
        """Returns a copy of the string with the first character uppercased and the rest lowercased.

        Processes ASCII characters only. Non-ASCII characters are passed through unchanged.

        Returns:
            A new `String` with the first character uppercased and the remaining characters lowercased.
        """

        return StringSlice(self).capitalize()

    def title(self) -> String:
        """Returns a title-cased version of the string.

        Each word begins with an uppercase character, and the remaining characters are lowercase.
        A word is defined as a sequence of consecutive alphabetic characters. Non-alphabetic
        characters (spaces, digits, punctuation) act as word boundaries, consistent with Python's
        `str.title()` behavior.

        Processes ASCII characters only. Non-ASCII characters are passed through unchanged.

        Returns:
            A new `String` where each word's first character is uppercased and the rest are lowercased.
        """

        return StringSlice(self).title()

    def startswith(
        self, prefix: StringSpan, start: Int = 0, end: Int = -1
    ) -> Bool:
        """Checks if the string starts with the specified prefix between start
        and end positions. Returns True if found and False otherwise.

        The `start` and `end` positions must be offsets given in bytes, and
        must be codepoint boundaries.

        Args:
            prefix: The prefix to check.
            start: The start offset in bytes from which to check.
            end: The end offset in bytes up to which to check.

        Returns:
            True if the `self[byte=start:end]` is prefixed by the input prefix.
        """
        return StringSpan(self).startswith(prefix, start, end)

    def endswith(
        self, suffix: StringSpan, start: Int = 0, end: Int = -1
    ) -> Bool:
        """Checks if the string end with the specified suffix between start
        and end positions. Returns True if found and False otherwise.

        The `start` and `end` positions must be offsets given in bytes, and
        must be codepoint boundaries.

        Args:
            suffix: The suffix to check.
            start: The start offset in bytes from which to check.
            end: The end offset in bytes up to which to check.

        Returns:
            True if the `self[byte=start:end]` is suffixed by the input suffix.
        """
        return StringSpan(self).endswith(suffix, start, end)

    def removeprefix(
        self, prefix: StringSpan, /
    ) -> StringSpan[Self._InteriorOrigin[origin_of(self)]]:
        """Returns a view of the string with the prefix removed if it was
        present.

        Args:
            prefix: The prefix to remove from the string.

        Returns:
            A `StringSpan` into this string:
            `string[byte=prefix.byte_length():]` if the string starts with
            the prefix string, or the whole string otherwise.

        Examples:

        ```mojo
        print(String('TestHook').removeprefix('Test')) # 'Hook'
        print(String('BaseTestCase').removeprefix('Test')) # 'BaseTestCase'
        ```
        """
        return self._interior_slice().removeprefix(prefix)

    def removesuffix(
        self, suffix: StringSpan, /
    ) -> StringSpan[Self._InteriorOrigin[origin_of(self)]]:
        """Returns a view of the string with the suffix removed if it was
        present.

        Args:
            suffix: The suffix to remove from the string.

        Returns:
            A `StringSpan` into this string:
            `string[byte=:(self.byte_length()-suffix.byte_length())]` if the string ends with the suffix string,
            or the whole string otherwise.

        Examples:

        ```mojo
        print(String('TestHook').removesuffix('Hook')) # 'Test'
        print(String('BaseTestCase').removesuffix('Test')) # 'BaseTestCase'
        ```
        """
        return self._interior_slice().removesuffix(suffix)

    def __int__(self) raises -> Int:
        """Parses the given string as a base-10 integer and returns that value.
        If the string cannot be parsed as an int, an error is raised.

        Returns:
            An integer value that represents the string, or otherwise raises.

        Raises:
            If the operation fails.
        """
        return atol(self)

    def __float__(self) raises -> Float64:
        """Parses the string as a float point number and returns that value. If
        the string cannot be parsed as a float, an error is raised.

        Returns:
            A float value that represents the string, or otherwise raises.

        Raises:
            If the operation fails.
        """
        return atof(self)

    def __mul__(self, n: Int) -> String:
        """Concatenates the string `n` times.

        Args:
            n : The number of times to concatenate the string.

        Returns:
            The string concatenated `n` times.
        """
        return StringSpan(self) * n

    def format[*Ts: Writable](self, *args: *Ts) raises -> String:
        """Produce a formatted string using the current string as a template.

        The template, or "format string" can contain literal text and/or
        replacement fields delimited with curly braces (`{}`). Returns a copy of
        the format string with the replacement fields replaced with string
        representations of the `args` arguments.

        For more information, see the discussion in the
        [`format` module](/docs/std/collections/string/format/).

        Args:
            args: The substitution values.

        Parameters:
            Ts: The types of substitution values that implement `Writable`.

        Returns:
            The template with the given values substituted.

        Example:

        ```mojo
        # Manual indexing:
        print("{0} {1} {0}".format("Mojo", 1.125)) # Mojo 1.125 Mojo
        # Automatic indexing:
        print("{} {}".format(True, "hello world")) # True hello world
        ```

        Raises:
            If the operation fails.
        """
        return _FormatUtils.format(self, *args)

    def is_ascii_digit(self) -> Bool:
        """A string is a digit string if all characters in the string are ASCII digits
        and there is at least one character in the string.

        Note that this currently only works with ASCII strings.

        Returns:
            True if all characters are digits and it's not empty else False.
        """
        return StringSpan(self).is_ascii_digit()

    def isupper(self) -> Bool:
        """Returns True if all cased characters in the string are uppercase and
        there is at least one cased character.

        Returns:
            True if all cased characters in the string are uppercase and there
            is at least one cased character, False otherwise.
        """
        return StringSpan(self).isupper()

    def islower(self) -> Bool:
        """Returns True if all cased characters in the string are lowercase and
        there is at least one cased character.

        Returns:
            True if all cased characters in the string are lowercase and there
            is at least one cased character, False otherwise.
        """
        return StringSpan(self).islower()

    def is_ascii_printable(self) -> Bool:
        """Returns True if all characters in the string are ASCII printable.

        Note that this currently only works with ASCII strings.

        Returns:
            True if all characters are printable else False.
        """
        return StringSpan(self).is_ascii_printable()

    def ascii_rjust(self, width: Int, fillchar: StaticString = " ") -> String:
        """Returns the string right justified in a string of specified width.

        Pads the string on the left with the specified fill character so that
        the total (byte) length of the resulting string equals `width`. If the original
        string is already longer than or equal to `width`, returns the original
        string unchanged.

        Args:
            width: The total width (in bytes) of the resulting string. This is
                not the amount of padding, but the final length of the returned
                string.
            fillchar: The padding character to use (defaults to space). Must be
                a single-byte character.

        Returns:
            A right-justified string of (byte) length `width`, or the original string
            if its length is already greater than or equal to `width`.

        Examples:

        ```mojo
        var s = String("hello")
        print(s.ascii_rjust(10))        # "     hello"
        print(s.ascii_rjust(10, "*"))   # "*****hello"
        print(s.ascii_rjust(3))         # "hello" (no padding)
        ```
        """
        return StringSpan(self).ascii_rjust(width, fillchar)

    def ascii_ljust(self, width: Int, fillchar: StaticString = " ") -> String:
        """Returns the string left justified in a string of specified width.

        Pads the string on the right with the specified fill character so that
        the total (byte) length of the resulting string equals `width`. If the original
        string is already longer than or equal to `width`, returns the original
        string unchanged.

        Args:
            width: The total width (in bytes) of the resulting string. This is
                not the amount of padding, but the final length of the returned
                string.
            fillchar: The padding character to use (defaults to space). Must be
                a single-byte character.

        Returns:
            A left-justified string of (byte) length `width`, or the original string
            if its length is already greater than or equal to `width`.

        Examples:

        ```mojo
        var s = String("hello")
        print(s.ascii_ljust(10))        # "hello     "
        print(s.ascii_ljust(10, "*"))   # "hello*****"
        print(s.ascii_ljust(3))         # "hello" (no padding)
        ```
        """
        return StringSpan(self).ascii_ljust(width, fillchar)

    def ascii_center(self, width: Int, fillchar: StaticString = " ") -> String:
        """Returns the string center justified in a string of specified width.

        Pads the string on both sides with the specified fill character so that
        the total length of the resulting string equals `width`. If the padding
        needed is odd, the extra character goes on the right side. If the
        original string is already longer than or equal to `width`, returns the
        original string unchanged.

        Args:
            width: The total width (in bytes) of the resulting string. This is
                not the amount of padding, but the final length of the returned
                string.
            fillchar: The padding character to use (defaults to space). Must be
                a single-byte character.

        Returns:
            A center-justified string of length `width`, or the original string
            if its length is already greater than or equal to `width`.

        Examples:

        ```mojo
        var s = String("hello")
        print(s.ascii_center(10))        # "  hello   "
        print(s.ascii_center(11, "*"))   # "***hello***"
        print(s.ascii_center(3))         # "hello" (no padding)
        ```
        """
        return StringSpan(self).ascii_center(width, fillchar)

    def resize(mut self, length: Int, fill_byte: UInt8 = 0):
        """Resize the string to a new length. Panics if new_len does not
        lie on a codepoint boundary or if fill_byte is non-ascii (>=128).

        Args:
            length: The new length of the string.
            fill_byte: The byte to fill any new space with. Must be a valid single-byte
                       utf-8 character.

        Notes:
            If the new length is greater than the current length, the string is
            extended by the difference, and the new bytes are initialized to
            `fill_byte`.
        """
        debug_assert[assert_mode="safe"](
            fill_byte < 128, "Fill byte is the start of a multi-byte character."
        )
        self._clear_nul_terminator()
        var old_len = self.byte_length()
        if length > old_len:
            unsafe_memset(
                self.unsafe_ptr_mut(length).unsafe_offset(old_len),
                fill_byte,
                length - old_len,
            )
        else:
            debug_assert[assert_mode="safe"](
                StringSpan(self).is_codepoint_boundary(length),
                "String shrunk to length ",
                length,
                " which does not lie on a codepoint boundary.",
            )
        self._set_byte_length(length)

    def resize(mut self, *, unsafe_uninit_length: Int):
        """Resizes the string to the given new size leaving any new data
        uninitialized. Panics if the new length does not lie on a codepoint
        boundary.

        If the new size is smaller than the current one, elements at the end
        are discarded. If the new size is larger than the current one, the
        string is extended and the new data is left uninitialized.

        Args:
            unsafe_uninit_length: The new size.
        """
        self._clear_nul_terminator()
        debug_assert(
            unsafe_uninit_length >= self.byte_length()
            or StringSpan(self).is_codepoint_boundary(unsafe_uninit_length),
            "String shrunk to length ",
            unsafe_uninit_length,
            " which does not lie on a codepoint boundary.",
        )
        if unsafe_uninit_length > self.capacity_bytes():
            self.reserve_bytes(unsafe_uninit_length)
        self._set_byte_length(unsafe_uninit_length)

    @stable(since="1.1")
    def reserve_bytes(mut self, new_capacity_bytes: Int, /):
        """Reserves at least the requested capacity.

        Args:
            new_capacity_bytes: The minimum new capacity in bytes.

        Notes:
            If the current capacity is greater or equal, this is a no-op.
            Otherwise, the storage is reallocated and the data is moved.
        """
        if new_capacity_bytes <= self.capacity_bytes():
            return
        self._realloc_mutable(new_capacity_bytes)

    # Make a string mutable on the stack.
    def _inline_string(mut self):
        var length = self.byte_length()
        var new_string = Self()
        new_string._set_byte_length(length)
        var dst = Pointer(to=new_string).unsafe_bitcast[Byte]()
        var src = self.unsafe_ptr()
        for i in range(length):
            dst.unsafe_offset(i)[] = src.unsafe_offset(i)[]
        self = new_string^

    # Moves the bytes into a new buffer that only this string owns. Growth at
    # least doubles the capacity to avoid O(n^2) appends. A call that only
    # un-shares the buffer keeps the capacity: doubling there would double it
    # again on every copy-then-append.
    def _realloc_mutable(mut self, capacity: Int):
        # Get these fields before we change _capacity_or_data
        var byte_len = self.byte_length()
        var old_ptr = self._unsafe_ptr()
        var old_capacity = self.capacity_bytes()
        var target = old_capacity
        if capacity > old_capacity:
            target = max(capacity, old_capacity * 2)
        var new_capacity = (target + 7) >> 3
        var new_ptr = self._alloc(new_capacity << 3)
        unsafe_memcpy(dest=new_ptr, src=old_ptr, count=byte_len)
        # If mutable buffer drop the ref count
        self._drop_ref()
        self._len_or_data = byte_len
        self._ptr_or_data = new_ptr
        # Assign directly to clear existing flags
        self._capacity_or_data = new_capacity
        self._set_ref_counted()


# ===----------------------------------------------------------------------=== #
# ord
# ===----------------------------------------------------------------------=== #


def ord(s: StringSpan) raises -> Int:
    """Returns an integer that represents the codepoint of a single-character
    string.

    Given a string containing a single character `Codepoint`, return an integer
    representing the codepoint of that character. For example, `ord("a")`
    returns the integer `97`. This is the inverse of the `chr()` function.

    This overload validates its input at run time. Passing a string literal
    directly selects the non-raising overload, which validates at compile time.

    This function is in the prelude, so you don't need to import it.

    Args:
        s: The input string, which must contain exactly one codepoint.

    Returns:
        An integer representing the code point of the given character.

    Raises:
        Error: If `s` is empty or contains more than one codepoint.

    Examples:

    ```mojo
    var text = String("🔥")
    print(ord(text))  # 128293

    try:
        _ = ord(String("ab"))
    except e:
        print(e)  # ord() expected a single codepoint, but got a string of 2 codepoints: 'ab'
    ```
    """
    return Int(Codepoint(s))


def ord(s: StringLiteral[_]) -> Int:
    """Returns an integer that represents the codepoint of a single-character
    string.

    Given a string containing a single character `Codepoint`, return an integer
    representing the codepoint of that character. For example, `ord("a")`
    returns the integer `97`. This is the inverse of the `chr()` function.

    Args:
        s: The input string, which must contain exactly one codepoint.

    Returns:
        An integer representing the code point of the given character.

    Constraints:
        The literal must contain exactly one codepoint. `ord("")` and
        `ord("ab")` fail to compile.

    Examples:

    ```mojo
    print(ord("a"))  # 97
    comptime fire = ord("🔥")  # 128293, usable at compile time
    ```
    """
    return comptime (Int(Codepoint(type_of(s)())))


# ===----------------------------------------------------------------------=== #
# chr
# ===----------------------------------------------------------------------=== #

comptime _largest_unicode_ascii_byte = 127


def chr(c: Int) -> String:
    """Returns a String based on the given Unicode code point. This is the
    inverse of the `ord()` function.

    This function is in the prelude, so you don't need to import it.

    Args:
        c: An integer that represents a code point.

    Returns:
        A string containing a single character based on the given code point.

    Example:
    ```mojo
    print(chr(97), chr(8364)) # "a €"
    ```
    """
    if c <= _largest_unicode_ascii_byte:
        return _unsafe_chr_ascii(UInt8(c))

    guard case .some(char) = Codepoint.from_u32(UInt32(c)) else:
        # TODO: Raise ValueError instead.
        abort(t"chr({c}) is not a valid Unicode codepoint")
    return String(char)


# ===----------------------------------------------------------------------=== #
# ascii
# ===----------------------------------------------------------------------=== #


def _unsafe_chr_ascii(c: UInt8) -> String:
    """Returns a string based on the given ASCII code point.

    Args:
        c: An integer that represents a code point.

    Returns:
        A string containing a single character based on the given code point.

    Safety:
        The byte must be a valid single byte ASCII character (0-127).
    """
    assert (
        c <= _largest_unicode_ascii_byte
    ), "Character is not single byte unicode"

    return String(unsafe_from_utf8=Span(unsafe_ptr=Pointer(to=c), length=1))


def _repr_ascii(c: UInt8) -> String:
    """Returns a printable representation of the given ASCII code point.

    Args:
        c: An integer that represents a code point.

    Returns:
        A string containing a representation of the given code point.
    """
    comptime ord_tab = UInt8(ord("\t"))
    comptime ord_new_line = UInt8(ord("\n"))
    comptime ord_carriage_return = UInt8(ord("\r"))
    comptime ord_back_slash = UInt8(ord("\\"))

    if c == ord_back_slash:
        return r"\\"
    elif Codepoint(c).is_ascii_printable():
        return _unsafe_chr_ascii(c)
    elif c == ord_tab:
        return r"\t"
    elif c == ord_new_line:
        return r"\n"
    elif c == ord_carriage_return:
        return r"\r"
    else:
        var uc = c.cast[.uint8]()
        if uc < 16:
            return hex(uc, prefix=r"\x0")
        else:
            return hex(uc, prefix=r"\x")


def ascii(value: StringSpan) -> String:
    """Get the ASCII representation of the object.

    Args:
        value: The object to get the ASCII representation of.

    Returns:
        A string containing the ASCII representation of the object.
    """
    comptime ord_squote = UInt8(ord("'"))
    var result = String()
    var use_dquote = False
    var data = value.as_bytes()

    for idx in range(len(data)):
        var char = data[idx]
        result += _repr_ascii(char)
        use_dquote = use_dquote or (char == ord_squote)

    if use_dquote:
        return String(t'"{result}"')
    else:
        return String(t"'{result}'")


# ===----------------------------------------------------------------------=== #
# atol
# ===----------------------------------------------------------------------=== #


def atol(str_slice: StringSpan, base: Int = 10) raises -> Int:
    """Parses and returns the given string as an integer in the given base.

    If base is set to 0, the string is parsed as an integer literal, with the
    following considerations:
    - '0b' or '0B' prefix indicates binary (base 2)
    - '0o' or '0O' prefix indicates octal (base 8)
    - '0x' or '0X' prefix indicates hexadecimal (base 16)
    - Without a prefix, it's treated as decimal (base 10)

    This follows [Python's integer literals format](
    https://docs.python.org/3/reference/lexical_analysis.html#integers).

    This function is in the prelude, so you don't need to import it.

    Notes:
        This function only accepts ASCII digits (0-9 and a-z/A-Z for bases
        greater than 10). Unicode digit characters are not supported. Leading
        and trailing whitespace is trimmed, but only ASCII/POSIX whitespace
        characters are recognized (space, tab, newline, etc.). Unicode
        whitespace characters will cause a parsing error.

    Args:
        str_slice: A string to be parsed as an integer in the given base.
        base: Base used for conversion, value must be between 2 and 36, or 0.

    Returns:
        An integer value that represents the string.

    Raises:
        If the given string cannot be parsed as an integer value or if an
        incorrect base is provided.

    Examples:

    ```text
    >>> atol("32")
    32
    >>> atol("FF", 16)
    255
    >>> atol("0xFF", 0)
    255
    >>> atol("0b1010", 0)
    10
    ```
    """

    if (base != 0) and (base < 2 or base > 36):
        raise Error("Base must be >= 2 and <= 36, or 0.")
    if not str_slice:
        raise Error(_str_to_base_error(base, str_slice))

    var real_base: Int
    var ord_num_max: Int

    var ord_letter_max = (-1, -1)
    var result = UInt(0)
    var is_negative: Bool
    var has_prefix: Bool
    var start: Int
    var str_len = str_slice.byte_length()

    start, is_negative = _trim_and_handle_sign(str_slice, str_len)
    if start >= str_len:
        raise Error(_str_to_base_error(base, str_slice))

    comptime ord_0 = ord("0")
    comptime ord_letter_min = (ord("a"), ord("A"))
    comptime ord_underscore = ord("_")

    if base == 0:
        var real_base_new_start = _identify_base(str_slice, start)
        real_base = real_base_new_start[0]
        start = real_base_new_start[1]
        has_prefix = real_base != 10
        if real_base == -1:
            raise Error(_str_to_base_error(base, str_slice))
    else:
        start, has_prefix = _handle_base_prefix(start, str_slice, str_len, base)
        real_base = base

    if real_base <= 10:
        ord_num_max = ord("0") + (real_base - 1)
    else:
        ord_num_max = ord("9")
        ord_letter_max = (
            ord("a") + (real_base - 11),
            ord("A") + (real_base - 11),
        )

    var buff = str_slice.unsafe_ptr()
    var found_valid_chars_after_start = False
    var has_space_after_number = False

    # The largest magnitude that fits in `Int`: one more for negative results,
    # since |Int.min| == Int.max + 1.
    var limit = UInt(Int.max) + UInt(1 if is_negative else 0)
    var mul_cutoff = limit // UInt(real_base)
    comptime too_large = (
        " String expresses an integer too large to store in Int."
    )

    # Prefixed integer literals with real_base 2, 8, 16 may begin with leading
    # underscores under the conditions they have a prefix
    var was_last_digit_underscore = not (real_base in (2, 8, 16) and has_prefix)
    for pos in range(start, str_len):
        var ord_current = Int(buff.unsafe_offset(pos)[])
        if ord_current == ord_underscore:
            if was_last_digit_underscore:
                raise Error(_str_to_base_error(base, str_slice))
            else:
                was_last_digit_underscore = True
                continue

        var digit: UInt
        if ord_0 <= ord_current <= ord_num_max:
            digit = UInt(ord_current - ord_0)
        elif ord_letter_min[0] <= ord_current <= ord_letter_max[0]:
            digit = UInt(ord_current - ord_letter_min[0] + 10)
        elif ord_letter_min[1] <= ord_current <= ord_letter_max[1]:
            digit = UInt(ord_current - ord_letter_min[1] + 10)
        elif Codepoint(UInt8(ord_current)).is_posix_space():
            has_space_after_number = True
            start = pos + 1
            break
        else:
            raise Error(_str_to_base_error(base, str_slice))
        found_valid_chars_after_start = True
        # Reset only after a digit, so whitespace that ends the number
        # leaves a trailing underscore for the check after the loop.
        was_last_digit_underscore = False

        if result > limit - digit:
            raise Error(_str_to_base_error(base, str_slice), too_large)
        result += digit

        if (
            pos + 1 < str_len
            and not Codepoint(buff.unsafe_offset(pos + 1)[]).is_posix_space()
        ):
            if result > mul_cutoff:
                raise Error(_str_to_base_error(base, str_slice), too_large)
            result *= UInt(real_base)

    if was_last_digit_underscore or (not found_valid_chars_after_start):
        raise Error(_str_to_base_error(base, str_slice))

    if has_space_after_number:
        for pos in range(start, str_len):
            if not Codepoint(buff.unsafe_offset(pos)[]).is_posix_space():
                raise Error(_str_to_base_error(base, str_slice))
    if is_negative:
        if result == UInt(Int.max) + 1:
            return Int.min
        return -Int(result)
    return Int(result)


def _trim_and_handle_sign(
    str_slice: StringSpan, str_len: Int
) -> Tuple[Int, Bool]:
    """Trims leading whitespace, handles the sign of the number in the string.

    Args:
        str_slice: A StringSpan containing the number to parse.
        str_len: The length of the string.

    Returns:
        A tuple containing:
        - The starting index of the number after whitespace and sign.
        - A boolean indicating whether the number is negative.
    """
    var buff = str_slice.unsafe_ptr()
    var start: Int = 0
    while (
        start < str_len
        and Codepoint(buff.unsafe_offset(start)[]).is_posix_space()
    ):
        start += 1
    if start == str_len:
        return start, False
    var p: Bool = buff.unsafe_offset(start)[] == UInt8(ord("+"))
    var n: Bool = buff.unsafe_offset(start)[] == UInt8(ord("-"))
    return start + (Int(p) or Int(n)), n


def _handle_base_prefix(
    pos: Int, str_slice: StringSpan, str_len: Int, base: Int
) -> Tuple[Int, Bool]:
    """Adjusts the starting position if a valid base prefix is present.

    Handles "0b"/"0B" for base 2, "0o"/"0O" for base 8, and "0x"/"0X" for base
    16. Only adjusts if the base matches the prefix.

    Args:
        pos: Current position in the string.
        str_slice: The input StringSpan.
        str_len: Length of the input string.
        base: The specified base.

    Returns:
        A tuple containing:
            - Updated position after the prefix, if applicable.
            - A boolean indicating if the prefix was valid for the given base.
    """
    var start = pos
    var buff = str_slice.unsafe_ptr()
    if start + 1 < str_len:
        # `| 0x20` lower-cases ASCII letters, and no other byte lands on
        # `b`, `o` or `x`.
        var prefix = buff.unsafe_offset(start + 1)[] | 0x20
        if buff.unsafe_offset(start)[] == Byte(ord("0")) and (
            (base == 2 and prefix == Byte(ord("b")))
            or (base == 8 and prefix == Byte(ord("o")))
            or (base == 16 and prefix == Byte(ord("x")))
        ):
            start += 2
    return start, start != pos


def _str_to_base_error(base: Int, str_slice: StringSpan) -> String:
    return String(
        "String is not convertible to integer with base ",
        base,
        ": '",
        str_slice,
        "'",
    )


def _identify_base(str_slice: StringSpan, start: Int) -> Tuple[Int, Int]:
    var length = str_slice.byte_length()
    # just 1 digit, assume base 10
    if start == (length - 1):
        return 10, start

    # Work off raw bytes: `str_slice[byte=i]` builds a one-byte `StringSpan`
    # and compares it with a `memcmp` call.
    var buff = str_slice.unsafe_ptr()
    var first = buff.unsafe_offset(start)[]
    if first == Byte(ord("0")):
        # `| 0x20` lower-cases ASCII letters, and no other byte lands on
        # `b`, `o` or `x`.
        var second = buff.unsafe_offset(start + 1)[] | 0x20
        if second == Byte(ord("b")):
            return 2, start + 2
        if second == Byte(ord("o")):
            return 8, start + 2
        if second == Byte(ord("x")):
            return 16, start + 2
        # checking for special case of all "0", "_" are also allowed
        var was_last_character_underscore = False
        for i in range(start + 1, length):
            var byte = buff.unsafe_offset(i)[]
            if byte == Byte(ord("_")):
                if was_last_character_underscore:
                    return -1, -1
                was_last_character_underscore = True
                continue
            was_last_character_underscore = False
            if byte != Byte(ord("0")):
                return -1, -1
    elif Byte(ord("1")) <= first <= Byte(ord("9")):
        return 10, start
    else:
        return -1, -1

    return 10, start


def atof(str_slice: StringSpan) raises -> Float64:
    """Parses the given string as a floating point and returns that value.

    For example, `atof("2.25")` returns `2.25`.

    This function is in the prelude, so you don't need to import it.

    Args:
        str_slice: A string to be parsed as a floating point.

    Returns:
        A floating-point value that represents the string.

    Raises:
        If the given string cannot be parsed as an floating-point value, for
        example in `atof("hi")`.
    """
    return _atof(str_slice)


# ===----------------------------------------------------------------------=== #
# Other utilities
# ===----------------------------------------------------------------------=== #


def _calc_initial_buffer_size_int32(n0: Int) -> Int:
    # See https://commaok.xyz/post/lookup_tables/ and
    # https://lemire.me/blog/2021/06/03/computing-the-number-of-digits-of-an-integer-even-faster/
    # for a description.
    comptime lookup_table: Array[Int, 32] = [
        4294967296,
        8589934582,
        8589934582,
        8589934582,
        12884901788,
        12884901788,
        12884901788,
        17179868184,
        17179868184,
        17179868184,
        21474826480,
        21474826480,
        21474826480,
        21474826480,
        25769703776,
        25769703776,
        25769703776,
        30063771072,
        30063771072,
        30063771072,
        34349738368,
        34349738368,
        34349738368,
        34349738368,
        38554705664,
        38554705664,
        38554705664,
        41949672960,
        41949672960,
        41949672960,
        42949672960,
        42949672960,
    ]

    ref lookup_table_ref = global_constant[lookup_table]()

    var n = UInt32(n0)
    var log2 = Int(
        UInt32(bit_width_of[DType.uint32]() - 1) ^ count_leading_zeros(n | 1)
    )
    return (n0 + lookup_table_ref[log2]) >> 32


def _calc_initial_buffer_size_int64(n0: UInt64) -> Int:
    var result: Int = 1
    var n = n0
    while True:
        if n < 10:
            return result
        if n < 100:
            return result + 1
        if n < 1_000:
            return result + 2
        if n < 10_000:
            return result + 3
        n //= 10_000
        result += 4


def _calc_initial_buffer_size(n: Float64) -> Int:
    return 128 + 1  # Add 1 for the terminator


def _calc_initial_buffer_size[dtype: DType](n0: Scalar[dtype]) -> Int:
    comptime if dtype.is_integral():
        var n = abs(n0)
        var sign = 0 if n0 >= 0 else 1

        comptime if is_32bit() or bit_width_of[dtype]() <= 32:
            return sign + _calc_initial_buffer_size_int32(Int(n)) + 1
        else:
            return sign + _calc_initial_buffer_size_int64(n.cast[.uint64]()) + 1

    return 128 + 1  # Add 1 for the terminator
