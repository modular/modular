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
"""Provides utilities for working with input/output.

These are Mojo built-ins, so you don't need to import them.
"""

from std._plugin import CurrentPlugin
from std.collections.string.string_span import get_static_string
from std.format._utils import _FixedWriteBuffer, _FlushingWriteBuffer
from std.sys import _libc as libc
from std.ffi import (
    c_char,
    c_int,
    c_size_t,
    c_ssize_t,
    external_call,
    CStringSpan,
)
from std.memory.pointer import unsafe_cast
from std.sys import (
    is_gpu,
    stdin,
    stdout,
)
from std.sys._libc import (
    BufferMode,
    close as libc_close,
    dup,
    fclose,
    fdopen,
    fflush,
    FilePtr,
    setvbuf,
)
from std.sys.info import CompilationTarget

from .file_descriptor import BorrowedFileDescriptor, RawFileDescriptor


# FIXME(MOCO-3871): Alias is to workaround function type comparison bug.
comptime _PrintEmitPluginHookFnType = def[origin: Origin](
    cstr: CStringSpan[origin],
    file_value: RawFileDescriptor,
) thin -> None
"""Plugin-hook signature for `PluginHooks.print_emit_fn`; keep in sync with the `print` emit path."""


# TODO(OSSMDLR-2752): Drop `fmt: off` once mblack stops splitting
# `*args: *Ts` into `* args: * Ts`.
# fmt: off
comptime _PrintfEmitPluginHookFnType[*Ts: AnyType] = def(
    *args: *Ts, file: RawFileDescriptor
) thin -> None
"""Plugin-hook signature for `PluginHooks.printf_emit_fn`; keep in sync with `_printf`."""
# fmt: on


# ===----------------------------------------------------------------------=== #
#  _file_handle
# ===----------------------------------------------------------------------=== #


struct _FDOpen[mode: StaticString = "a"](Movable):
    """Owning C stream over a duplicate of a borrowed descriptor.

    The descriptor is duplicated so that closing the stream never closes the
    descriptor passed in. `fdopen` takes ownership of the duplicate and
    `fclose`, run from `__deinit__`, releases both, so the value is movable
    but not copyable and nothing leaks when it is dropped without a `with`
    block.
    """

    var handle: FilePtr
    """The C stream, or null if the stream could not be opened."""

    def __init__(out self, stream: BorrowedFileDescriptor[_]):
        """Creates a C stream over a duplicate of `stream`.

        Args:
            stream: The descriptor to duplicate.
        """
        # `debug_assert` reports through `_printf` and so through this
        # constructor, so it must not raise or format: the raising
        # `FileDescriptor` APIs would instantiate `print` recursively.
        var fd = dup(stream._raw())
        if fd < 0:
            self.handle = {}
            return
        self.handle = fdopen(fd, Self.mode.as_c_string_span())
        if not self.handle:
            # `fdopen` takes ownership of the descriptor only on success.
            _ = libc_close(fd)

    def __deinit__(deinit self):
        """Closes the C stream and the duplicated descriptor."""
        if self.handle:
            _ = fclose(self.handle)

    def __enter__(var self) -> Self:
        """Transfers the stream into a `with` block.

        Returns:
            The stream.
        """
        return self^

    def readline(self) raises -> String:
        """Reads an entire line from stdin or until EOF. Lines are delimited by a newline character.

        Returns:
            The line read from the stdin.

        Examples:

        ```mojo
        from std.io.io import _FDOpen
        from std.sys import stdin

        var line = _FDOpen["r"](stdin).readline()
        print(line)
        ```

        Assuming the above program is named `my_program.mojo`, feeding it `Hello, World` via stdin would output:

        ```bash
        echo "Hello, World" | mojo run my_program.mojo

        # Output from print:
        Hello, World
        ```
        """
        return self.read_until_delimiter(Byte(ord("\n")))

    def read_until_delimiter(self, delimiter: Byte) raises -> String:
        """Reads an entire line from a stream, up to the `delimiter`.
        Does not include the delimiter in the result. The last line of the
        stream may end at EOF without a delimiter.

        Args:
            delimiter: The byte to read until. Must be ASCII.

        Returns:
            The text read from the stdin.

        Raises:
            Error: If `delimiter` isn't ASCII, or if reading fails or reaches
                EOF before any input.

        Examples:

        ```mojo
        from std.io.io import _FDOpen
        from std.sys import stdin

        var line = _FDOpen["r"](stdin).read_until_delimiter(Byte(ord(",")))
        print(line)
        ```

        Assuming the above program is named `my_program.mojo`, feeding it `Hello, World` via stdin would output:

        ```bash
        echo "Hello, World" | mojo run my_program.mojo

        # Output from print:
        Hello
        ```
        """
        # Any other byte can split a multi-byte UTF-8 character.
        if delimiter >= 128:
            raise Error(t"delimiter must be an ASCII byte, got {delimiter}")
        if not self.handle:
            raise Error("stream is not open")
        # getdelim will allocate the buffer using malloc().
        var buffer = Optional[Pointer[UInt8, MutUnsafeUntrackedOrigin]]()
        var n = c_size_t(0)
        # ssize_t getdelim(char **restrict lineptr, size_t *restrict n,
        #                  int delimiter, FILE *restrict stream);
        var bytes_read = external_call["getdelim", c_ssize_t](
            Pointer(to=buffer),
            Pointer(to=n),
            c_int(delimiter),
            self.handle,
        )
        # Per man getdelim(3), getdelim will return -1 if an error occurs
        # (or the user sends EOF without providing any input). We must
        # raise an error in this case because otherwise, String() will crash mojo
        # if the user sends EOF with no input.
        if bytes_read == -1:
            libc.free(unsafe_cast[Type=NoneType](buffer))
            # TODO: check errno to ensure we haven't encountered EINVAL or ENOMEM instead
            raise Error("EOF")
        var line = Span(unsafe_ptr=buffer.unsafe_value(), length=bytes_read)
        # At EOF `getdelim` returns the last line without a delimiter.
        if line[len(line) - 1] == delimiter:
            line = line[: len(line) - 1]
        var s = String(unsafe_from_utf8=line)
        # Explicitly free the buffer using free() instead of the Mojo allocator.
        libc.free(unsafe_cast[Type=NoneType](buffer))
        return s^


# ===----------------------------------------------------------------------=== #
#  _flush
# ===----------------------------------------------------------------------=== #


@inline(.never)
def _flush(file: BorrowedFileDescriptor[_] = stdout):
    with _FDOpen(file) as fd:
        _ = fflush(fd.handle)


# ===----------------------------------------------------------------------=== #
#  _printf
# ===----------------------------------------------------------------------=== #


def _printf_cpu[
    fmt: StaticString, *Ts: AnyType
](*args: *Ts, file: BorrowedFileDescriptor[_] = stdout):
    with _FDOpen(file) as fd:
        # int fprintf(FILE *restrict stream, const char *restrict fmt, ...);
        _ = external_call["KGEN_CompilerRT_fprintf", Int32, num_fixed_args=2](
            fd,
            get_static_string[fmt]().as_c_string_span(),
            *args,
        )


@inline(.never)
def _printf[
    fmt: StaticString, *Ts: AnyType
](*args: *Ts, file: BorrowedFileDescriptor[_] = stdout):
    if __is_run_in_comptime_interpreter:
        _printf_cpu[fmt](*args, file=file)
        return

    comptime if case .some(_printf_emit) = CurrentPlugin.printf_emit_fn[
        fmt, *Ts
    ]:
        _printf_emit(*args, file=file._value)
    elif case .some(_emit) = CurrentPlugin.print_emit_fn:
        # Checked before the host path so an accelerator that is not a GPU
        # still prints through its plugin rather than through a libc it may not
        # have. The hook takes a formatted byte buffer and there is no printf
        # formatter on device, so the arguments are dropped and only `fmt` is
        # written.
        var buffer = _FixedWriteBuffer()
        buffer.write_string(fmt)
        var cstr = buffer.nul_terminate()

        _emit[ImmOrigin(origin_of(buffer))](cstr, file._value)
    elif not is_gpu():
        _printf_cpu[fmt](*args, file=file)
    else:
        CompilationTarget.unsupported_target_error[
            operation=__get_current_function_name()
        ]()


# ===----------------------------------------------------------------------=== #
#  _snprintf
# ===----------------------------------------------------------------------=== #


@inline(.never)
def _snprintf[
    fmt: StaticString, *Ts: AnyType
](str: MutPointer[UInt8, _], size: Int, *args: *Ts) -> Int:
    """Writes a format string into an output pointer.

    Parameters:
        fmt: A format string.
        Ts: The types of arguments interpolated into the format string.

    Args:
        str: A pointer into which the format string is written.
        size: At most, `size - 1` bytes are written into the output string.
        args: Arguments interpolated into the format string.

    Returns:
        The number of bytes written into the output string.
    """

    # int snprintf(char *restrict s, size_t n, const char *restrict fmt, ...);
    return Int(
        external_call["snprintf", Int32, num_fixed_args=3](
            str,
            size,
            get_static_string[fmt]().as_c_string_span(),
            *args,
        )
    )


# ===----------------------------------------------------------------------=== #
#  print
# ===----------------------------------------------------------------------=== #


@inline(.never)
def print[
    *Ts: Writable
](
    *values: *Ts,
    sep: StringSpan = " ",
    end: StringSpan = "\n",
    flush: Bool = False,
    var file: BorrowedFileDescriptor[_] = stdout,
):
    """Prints elements to the text stream. Each element is separated by `sep`
    and followed by `end`.

    This function accepts any number of values, but their types must implement
    the [`Writable`](/docs/std/format/Writable/) trait. Most built-in types
    (like `Int`, `Float64`, `Bool`, `String`) implement the
    [`Writable`](/docs/std/format/Writable/) trait.

    For string formatting, you can use the
    [`format()`](/docs/std/collections/string/string/String/#format) method
    or, preferably, a template string
    ([`TString`](/docs/std/format/tstring/TString/), written `t"..."`)
    which interpolates expressions directly without allocating an
    intermediate `String`.

    Examples:

    ```mojo
    print("Hello, World!")                   # Hello, World!

    print("The answer is", 42)               # The answer is 42

    print("{} is {}".format("Mojo", "🔥"))   # Mojo is 🔥

    var name = "Mojo"
    print(t"{name} is 🔥")                   # Mojo is 🔥
    ```

    Parameters:
        Ts: The elements types.

    Args:
        values: The elements to print.
        sep: The separator used between elements.
        end: The String to write after printing the elements.
        flush: If set to true, then the stream is forcibly flushed.
        file: The output stream. May be `stdout` (default) for normal
            output or `stderr` for diagnostics.
    """

    comptime assert Ts.all_conforms_to[
        Writable
    ]()  # satisfy _write_to where clause.

    if __is_run_in_comptime_interpreter:
        var buffer = _FlushingWriteBuffer(file._value)
        values._write_to(buffer, sep=sep, end=end)

        buffer.flush()
        if flush:
            _flush(file=file)

        return

    comptime if case .some(_emit) = CurrentPlugin.print_emit_fn:
        var buffer = _FixedWriteBuffer()
        values._write_to(buffer, sep=sep, end=end)

        var cstr = buffer.nul_terminate()

        _emit[ImmOrigin(origin_of(buffer))](cstr, file._value)
    elif is_gpu():
        CompilationTarget.unsupported_target_error[
            operation=__get_current_function_name()
        ]()
    else:
        var buffer = _FlushingWriteBuffer(file._value)
        values._write_to(buffer, sep=sep, end=end)

        buffer.flush()

        if flush:
            _flush(file=file)


# ===----------------------------------------------------------------------=== #
#  input
# ===----------------------------------------------------------------------=== #


def input(prompt: String = "") raises -> String:
    """Reads a line of input from the user.

    Reads a line from standard input, converts it to a string, and returns that string.
    If the prompt argument is present, it is written to standard output without a trailing newline.

    Args:
        prompt: An optional string to be printed before reading input.

    Returns:
        A string containing the line read from the user input.

    Examples:
    ```mojo
    name = input("Enter your name: ")
    print("Hello", name)
    ```

    If the user enters "Mojo" it prints "Hello Mojo".

    Raises:
        If the operation fails.
    """
    if prompt != "":
        print(prompt, end="")
    with _FDOpen["r"](stdin) as fd:
        # Each call opens a fresh stream on stdin, so it must be unbuffered:
        # a buffered stream reads past the newline and those bytes are lost
        # when it closes, starving the next `input()` call.
        if fd.handle:
            _ = setvbuf(
                fd.handle,
                Optional[Pointer[c_char, MutUnsafeUntrackedOrigin]](),
                BufferMode.unbuffered,
                0,
            )
        return fd.readline()
