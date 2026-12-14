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
"""Higher level abstraction for file stream.

These are Mojo built-ins, so you don't need to import them.

For example, here's how to print to a file

```mojo
var f = open("my_file.txt", "w")
print("hello", file=BorrowedFileDescriptor(f))
f^.close()
```

"""
from std.sys import CompilationTarget, is_gpu
from std.ffi import (
    c_ssize_t,
    c_int,
    external_call,
)

from std.collections import Span
from std.format._utils import _FixedWriteBuffer
from std.memory import MaybeUninit
from std.os import abort
from std.sys._libc import (
    FcntlCommands,
    close as libc_close,
    _exit as libc_exit_immediately,
    fcntl,
)
from std.utils._nicheable import UnsafeSingleNicheable, _FieldNicheable

from ._syscall import cap_io_length, check, retry_io_interrupted
from .error import IOError


struct RawFileDescriptor(
    TrivialRegisterPassable, UnsafeSingleNicheable, Writer
):
    """File descriptor of a file.

    A file descriptor is always a non-negative integer, so `-1` is never a
    valid descriptor. `RawFileDescriptor` exposes `-1` as its niche, which
    makes `Optional[RawFileDescriptor]` the same size as
    `RawFileDescriptor`; use `Optional[RawFileDescriptor]` (not a `-1`
    value) to represent an absent descriptor.
    """

    var _value: c_int
    """The underlying value of the file descriptor."""

    def __init__(out self, value: c_int = 1):
        """Constructs the file descriptor from an integer.

        Args:
            value: The file identifier (Default 1 = stdout).

        Constraints:
            `value` must be non-negative. File descriptors are never
            negative, and `-1` is the type's niche value, so a negative
            `value` aborts at runtime. Use `Optional[RawFileDescriptor]` to
            represent an absent descriptor.
        """
        if value < 0:
            abort(
                "invalid file descriptor: file descriptors are non-negative;"
                " use Optional[RawFileDescriptor] to represent an absent"
                " descriptor"
            )
        self._value = value

    @doc_hidden
    def __init__(out self, *, unsafe_unchecked_value: c_int):
        """Constructs the file descriptor without validating the value.

        The standard streams are built with this at compile time. The checked
        constructor reports through `print`, which reaches `stdout`, so
        building `stdout` through the checked constructor would recurse.

        Args:
            unsafe_unchecked_value: The file identifier, assumed non-negative.
        """
        self._value = unsafe_unchecked_value

    def __init__(out self, f: FileHandle):
        """Constructs the file descriptor from a file handle.

        Args:
            f: The file handle.
        """
        self = f._get_raw_fd()

    @inline(.always)
    def _raw(self) -> c_int:
        return self._value

    # ===------------------------------------------------------------------===#
    # UnsafeSingleNicheable
    # ===------------------------------------------------------------------===#

    comptime _invalid_fd: c_int = -1

    @staticmethod
    @inline(.always)
    @doc_hidden
    def write_niche(memory: MutPointer[MaybeUninit[Self], _]):
        memory.unsafe_bitcast[c_int]().write(Self._invalid_fd)

    @staticmethod
    @inline(.always)
    @doc_hidden
    def isa_niche(memory: ImmPointer[MaybeUninit[Self], _]) -> Bool:
        return memory.unsafe_bitcast[c_int]()[] == Self._invalid_fd

    @inline(.always)
    def write_bytes(mut self, bytes: Span[Byte, _]) raises IOError -> Int:
        """Writes bytes to the file with a single `write` call. On Linux and
        macOS, a call interrupted by a signal (`EINTR`) is retried.

        Args:
            bytes: The bytes to write.

        Returns:
            How many bytes were written, which can be fewer than `len(bytes)`.

        Raises:
            If the write operation fails.
        """
        # `errno` only exists on Linux and macOS.
        comptime if CompilationTarget.is_linux() or CompilationTarget.is_macos():

            def attempt() raises IOError {imm} -> Int:
                return Int(
                    check(
                        external_call["write", c_ssize_t](
                            self._value,
                            bytes.unsafe_ptr(),
                            cap_io_length(len(bytes)),
                        ),
                        "write",
                    )
                )

            return retry_io_interrupted(attempt)
        else:
            var written = Int(
                external_call["write", c_ssize_t](
                    self._value,
                    bytes.unsafe_ptr(),
                    cap_io_length(len(bytes)),
                )
            )
            if written < 0:
                raise IOError(.uncategorized, "write failed", operation="write")
            return written

    def write_all_bytes(mut self, bytes: Span[Byte, _]) raises IOError:
        """Writes all of `bytes` by calling `write_bytes()` in a loop.

        Args:
            bytes: The bytes to write.

        Raises:
            If a write fails or writes 0 bytes.

        Notes:
            Some of `bytes` may have been written before an error is raised.
        """
        var written = 0
        while written < len(bytes):
            var chunk = self.write_bytes(bytes[written:])
            if chunk == 0:
                raise IOError(
                    .write_zero,
                    "failed to write whole buffer",
                    operation="write",
                )
            written += chunk

    def write_string(mut self, string: StringSpan):
        """
        Write a `StringSpan` to this `RawFileDescriptor`.

        This method is required by the `Writer` trait, which can't raise, so a
        failed write is reported on stderr and exits with status 1.

        Args:
            string: The `StringSpan` to write to this `RawFileDescriptor`.
        """
        try:
            self.write_all_bytes(string.as_bytes())
        except err:
            var err_buff = _FixedWriteBuffer()
            err_buff.write_string("write: ")
            match err._cause:
                case .os(errno):
                    errno.write_to(err_buff)
                case .custom({message = reason}):
                    reason.write_to(err_buff)
                case .utf8(utf8_error):
                    utf8_error.write_to(err_buff)
            err_buff.write_string("\n")
            var err_buff_bytes = err_buff.nul_terminate().as_bytes()
            _ = external_call["write", c_ssize_t](
                c_int(2), err_buff_bytes.unsafe_ptr(), len(err_buff_bytes)
            )
            libc_exit_immediately(1)

    @inline(.always)
    def read_bytes(mut self, buffer: MutSpan[Byte, _]) raises IOError -> Int:
        """Read a number of bytes from the file into a buffer.

        Args:
            buffer: A `Span[Byte]` to read bytes into. Read up to `len(buffer)` number of bytes.

        Returns:
            Actual number of bytes read.

        Notes:
            [Reference](https://pubs.opengroup.org/onlinepubs/9799919799/functions/read.html).

        Raises:
            If the operation fails.
        """

        comptime assert (
            not is_gpu()
        ), "`read_bytes()` is not yet implemented for GPUs."

        comptime assert (
            CompilationTarget.is_macos() or CompilationTarget.is_linux()
        ), "`read_bytes()` is not yet implemented for unknown platform."
        return check(
            external_call["read", c_ssize_t](
                self._value, buffer.unsafe_ptr(), cap_io_length(len(buffer))
            ),
            "read",
        )

    def isatty(self) -> Bool:
        """Checks whether a file descriptor refers to a terminal.

        Returns `True` if the file descriptor is open and connected to a
        tty(-like) device, otherwise `False`. On GPUs, the function always
        returns `False`.

        Returns:
            `True` if the file descriptor is connected to a terminal, `False` otherwise.

        Examples:
            ```mojo
            # Check if stdout is a terminal
            if RawFileDescriptor(1).isatty():
                print("Running in a terminal")
            else:
                print("Output is redirected")
            ```
        """

        comptime if is_gpu():
            return False
        return external_call["isatty", c_int](self._value) != 0

    def close(self) raises IOError:
        """Closes the file descriptor.

        Raises:
            If the descriptor is not open, or if the close fails. A failed
            close can mean buffered writes never reached the file.
        """
        _ = check(libc_close(self._value), "close")

    def fchdir(self) raises IOError:
        """Changes the current working directory to the one
           represented by this fd.

        Raises:
            If the operations fails. In particular if the fd is
            not a directory.
        """
        _ = check(external_call["fchdir", c_int](self._value), "fchdir")


struct FileDescriptor(
    not Deinitable else "close it with `fd^.close()`, since closing can fail",
    Movable,
    _FieldNicheable,
):
    """Owning file descriptor that is closed explicitly with `close()`.

    Movable but not copyable, so exactly one value owns the descriptor. `-1`
    is the niche, so `Optional[FileDescriptor]` is the size of a descriptor.

    Examples:
        ```mojo
        from std.io import FileDescriptor

        def release(var fd: FileDescriptor) raises:
            fd^.close()
        ```
    """

    var _value: RawFileDescriptor

    def __init__(out self, *, unsafe_raw_fd: RawFileDescriptor):
        """Takes ownership of a raw file descriptor.

        Args:
            unsafe_raw_fd: The descriptor to own. Nothing else may close it,
                so never pass `stdin`, `stdout`, `stderr` or the descriptor
                behind a `FileHandle`.
        """
        self._value = unsafe_raw_fd

    def __init__(
        out self, *, copy_borrowed: BorrowedFileDescriptor[_]
    ) raises IOError:
        """Constructs a new owner by duplicating a borrowed descriptor.

        The new `FileDescriptor` owns a fresh descriptor that refers to the
        same open file description as `copy_borrowed`, so the two share the
        file offset and status flags but are closed independently. The copy
        is close-on-exec, so child processes don't inherit it.

        Args:
            copy_borrowed: The descriptor to duplicate.

        Raises:
            If the duplication fails.
        """
        # From 3 up, so the copy can't take the place of a closed standard
        # stream.
        var fd = check(
            fcntl(
                copy_borrowed._value._value,
                FcntlCommands.F_DUPFD_CLOEXEC,
                c_int(3),
            ),
            "fcntl",
        )
        self._value = RawFileDescriptor(unsafe_unchecked_value=fd)

    def close(deinit self) raises IOError:
        """Closes the owned file descriptor.

        Raises:
            If the close fails. A failed close can mean buffered writes never
            reached the file.
        """
        self._value.close()

    @inline(.always)
    def _raw(self) -> c_int:
        return self._value._raw()

    def unsafe_into_raw(deinit self) -> RawFileDescriptor:
        """Releases ownership of the descriptor without closing it.

        Use this to hand the descriptor to an API that takes ownership of it,
        such as `fdopen`, which closes it on `fclose`.

        Returns:
            The raw descriptor.

        Safety:
            The caller becomes responsible for closing the descriptor exactly
            once.
        """
        return self._value

    comptime _kgen_niched_field_name = "_value".value


struct BorrowedFileDescriptor[origin: ImmOrigin](
    TrivialRegisterPassable, Writer, _FieldNicheable
):
    """Copyable, non-owning view of a `FileDescriptor`.

    The view carries the owner's origin, so it cannot outlive the owner, and
    it never closes the descriptor. `-1` is the niche, so
    `Optional[BorrowedFileDescriptor]` is the size of a descriptor.

    Parameters:
        origin: The origin of the `FileDescriptor` this view refers to.

    Examples:
        ```mojo
        from std.io import BorrowedFileDescriptor, FileDescriptor

        def share(var fd: FileDescriptor) raises:
            var first = BorrowedFileDescriptor(fd)
            var second = first
            fd^.close()
        ```
    """

    var _value: RawFileDescriptor
    """The viewed descriptor; the owning `FileDescriptor` closes it."""

    @implicit
    def __init__(out self, ref[Self.origin] fd: FileDescriptor):
        """Constructs a view of a `FileDescriptor`.

        Args:
            fd: The owning descriptor to view.
        """
        self._value = fd._value

    @implicit
    def __init__(out self, ref[Self.origin] f: FileHandle):
        """Constructs a view of the descriptor behind a `FileHandle`.

        Args:
            f: The file handle whose descriptor to view.
        """
        self._value = f._get_raw_fd()

    @doc_hidden
    def __init__(out self, *, unsafe_from_raw: RawFileDescriptor):
        """Constructs a view of a descriptor that no owner tracks.

        The standard streams are built with this: they stay open for the
        whole program, so a view with a static origin is sound.

        Args:
            unsafe_from_raw: The descriptor to view.

        Safety:
            The descriptor must stay open for as long as `origin` lives.
        """
        self._value = unsafe_from_raw

    @inline(.always)
    def _raw(self) -> c_int:
        return self._value._raw()

    def isatty(self) -> Bool:
        """Checks whether the descriptor refers to a terminal.

        Returns:
            `True` if the descriptor is open and connected to a terminal,
            otherwise `False`. Always `False` on GPUs.

        Examples:
            ```mojo
            if stdout.isatty():
                print("Running in a terminal")
            ```
        """
        return self._value.isatty()

    @inline(.always)
    def write_bytes(mut self, bytes: ImmSpan[Byte, _]) raises IOError -> Int:
        """Writes bytes to the descriptor with a single `write` call.

        Writing through a view is sound because `write` needs no exclusive
        access to the descriptor.

        Args:
            bytes: The bytes to write.

        Returns:
            How many bytes were written, which can be fewer than `len(bytes)`.

        Raises:
            If the operation fails.
        """
        return self._value.write_bytes(bytes)

    def write_string(mut self, string: StringSpan):
        """Writes a `StringSpan` to the descriptor.

        Args:
            string: The string to write.

        Examples:
            ```mojo
            var out = stdout
            out.write("Hello, ", 42)
            ```
        """
        self._value.write_string(string)

    comptime _kgen_niched_field_name = "_value".value
