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

from std.collections import Optional
from std.ffi import ErrNo, c_int, get_errno
from std.io import (
    BorrowedFileDescriptor,
    FileDescriptor,
    IOError,
    RawFileDescriptor,
)
from std.pathlib import Path
from std.sys import size_of
from std.sys._io import stdin, stdout, stderr
from std.sys._libc import FcntlCommands, FcntlFDFlags, fcntl, pipe

from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_not_equal,
    assert_raises,
    assert_true,
)
from test_utils.mmap import ZeroedMmap


def test_value_is_c_int() raises:
    assert_true(type_of(stdout._raw()) == c_int)
    assert_equal(stdout._raw(), 1)
    assert_equal(stderr._raw(), 2)
    assert_equal(RawFileDescriptor()._value, 1)


def test_isatty_with_standard_descriptors() raises:
    assert_true(type_of(stdin.isatty()) == Bool)
    assert_true(type_of(stdout.isatty()) == Bool)
    assert_true(type_of(stderr.isatty()) == Bool)


def test_optional_uses_fd_niche() raises:
    comptime assert (
        size_of[Optional[RawFileDescriptor]]() == size_of[RawFileDescriptor]()
    )
    comptime assert size_of[RawFileDescriptor]() == size_of[c_int]()

    var fd: Optional[RawFileDescriptor] = RawFileDescriptor(7)
    assert_true(fd)
    assert_equal(fd[]._value, 7)

    fd = None
    assert_false(fd)

    fd = RawFileDescriptor(3)
    assert_true(fd)
    assert_equal(fd[]._value, 3)


def test_isatty_with_invalid_fd() raises:
    # A descriptor that is not open is not a tty.
    assert_false(RawFileDescriptor(9999).isatty())


def _make_pipe() raises -> Tuple[c_int, c_int]:
    var fds = [c_int(-1), c_int(-1)]
    if pipe(fds.unsafe_ptr()) != 0:
        raise Error("pipe failed err: ", String(get_errno()))
    return (fds[0], fds[1])


def _is_open(fd: c_int) -> Bool:
    return fcntl(fd, FcntlCommands.F_GETFD) != -1


def test_read_bytes_over_int_max() raises:
    var read_fd, write_fd = _make_pipe()
    var writer = RawFileDescriptor(write_fd)
    writer.write_string("ab")
    writer.close()
    var reader = RawFileDescriptor(read_fd)
    # More bytes than macOS will read in a single call.
    var mapping = ZeroedMmap[mut=True](Int(c_int.max) + 1)
    var buffer = mapping.as_bytes()
    var n: Int
    try:
        n = reader.read_bytes(buffer)
    finally:
        reader.close()
    assert_equal(n, 2)
    assert_equal(String(from_utf8_lossy=buffer[:n]), "ab")


def test_write_bytes_over_int_max() raises:
    var mapping = ZeroedMmap[mut=True](Int(c_int.max) + 1)
    var bytes = mapping.as_bytes()
    var dev_null = open(Path.devnull(), "w")
    var writer = RawFileDescriptor(dev_null)
    # More bytes than macOS will write in a single call.
    writer.write_all_bytes(bytes)
    dev_null^.close()


def test_write_bytes_returns_bytes_written() raises:
    var read_fd, write_fd = _make_pipe()
    var writer = RawFileDescriptor(write_fd)
    var written: Int
    try:
        written = writer.write_bytes("ab".as_bytes())
    finally:
        writer.close()
        RawFileDescriptor(read_fd).close()
    assert_equal(written, 2)


def test_write_bytes_raises_on_failure() raises:
    var read_fd, write_fd = _make_pipe()
    # The read end of a pipe can't be written to, so `write` fails with EBADF.
    var reader = RawFileDescriptor(read_fd)
    try:
        with assert_raises[IOError]():
            _ = reader.write_bytes("ab".as_bytes())
        with assert_raises[IOError]():
            reader.write_all_bytes("ab".as_bytes())
    finally:
        reader.close()
        RawFileDescriptor(write_fd).close()


def test_close_closes_fd() raises:
    var read_fd, write_fd = _make_pipe()
    var owned = FileDescriptor(unsafe_raw_fd=RawFileDescriptor(write_fd))
    var was_open = _is_open(write_fd)
    owned^.close()
    assert_true(was_open)
    assert_false(_is_open(write_fd))
    # A second close fails with EBADF, so `close()` closed it exactly once.
    with assert_raises[IOError]():
        RawFileDescriptor(write_fd).close()
    RawFileDescriptor(read_fd).close()


def test_move_only() raises:
    assert_true(conforms_to(FileDescriptor, Movable))
    assert_false(conforms_to(FileDescriptor, Copyable))


def test_optional_owned_fd_uses_niche() raises:
    comptime assert (
        size_of[Optional[FileDescriptor]]() == size_of[FileDescriptor]()
    )


def test_borrowed_does_not_close_owner() raises:
    var read_fd, write_fd = _make_pipe()
    var owner = FileDescriptor(unsafe_raw_fd=RawFileDescriptor(write_fd))
    var view = BorrowedFileDescriptor(owner)
    var copy = view
    # Destroying the views leaves the descriptor open; only the owner closes.
    _ = view
    _ = copy
    var was_open = _is_open(write_fd)
    owner^.close()
    RawFileDescriptor(read_fd).close()
    assert_true(was_open)
    assert_false(_is_open(write_fd))


def test_optional_borrowed_fd_uses_niche() raises:
    comptime assert (
        size_of[Optional[BorrowedFileDescriptor[ImmStaticOrigin]]]()
        == size_of[BorrowedFileDescriptor[ImmStaticOrigin]]()
    )

    var read_fd, write_fd = _make_pipe()
    var owner = FileDescriptor(unsafe_raw_fd=RawFileDescriptor(write_fd))
    var view: Optional[
        BorrowedFileDescriptor[origin_of(owner)]
    ] = BorrowedFileDescriptor(owner)
    var was_some = Bool(view)
    view = None
    var was_none = not view
    var still_open = _is_open(write_fd)
    owner^.close()
    RawFileDescriptor(read_fd).close()
    assert_true(was_some)
    assert_true(was_none)
    assert_true(still_open)


def test_from_borrowed_duplicates_fd() raises:
    var read_fd, write_fd = _make_pipe()
    var owner = FileDescriptor(unsafe_raw_fd=RawFileDescriptor(write_fd))
    var duplicate: FileDescriptor
    try:
        duplicate = FileDescriptor(copy_borrowed=BorrowedFileDescriptor(owner))
    except e:
        owner^.close()
        raise e
    var distinct = duplicate._value._value != write_fd

    # Both descriptors write to the same pipe, and each closes independently.
    var raw_writer = RawFileDescriptor(write_fd)
    raw_writer.write_string("a")
    var owner_closed: Bool
    try:
        owner^.close()
        owner_closed = not _is_open(write_fd)
        duplicate._value.write_string("b")
    finally:
        duplicate^.close()

    var reader = RawFileDescriptor(read_fd)
    var buffer = List[Byte](length=2, fill=0)
    var n = 0
    try:
        while n < 2:
            var got = reader.read_bytes(Span(buffer)[n:])
            if got == 0:
                break
            n += got
    finally:
        reader.close()
    var text = String(StringSpan(unsafe_from_utf8=Span(buffer)[:n]))
    assert_true(distinct)
    assert_true(owner_closed)
    assert_equal(text, "ab")


def test_from_borrowed_sets_close_on_exec() raises:
    var read_fd, write_fd = _make_pipe()
    var owner = FileDescriptor(unsafe_raw_fd=RawFileDescriptor(write_fd))
    var duplicate: FileDescriptor
    try:
        duplicate = FileDescriptor(copy_borrowed=BorrowedFileDescriptor(owner))
    except e:
        owner^.close()
        raise e
    # Ask the copy for its number: the runtime's worker threads can open and
    # close descriptors meanwhile, so the next free number can't be predicted.
    var flags = fcntl(duplicate._raw(), FcntlCommands.F_GETFD)
    try:
        duplicate^.close()
    finally:
        owner^.close()
    RawFileDescriptor(read_fd).close()
    assert_not_equal(flags, -1)
    assert_true(flags & FcntlFDFlags.FD_CLOEXEC != 0)


def test_from_borrowed_raises_on_invalid_fd() raises:
    var owner = FileDescriptor(unsafe_raw_fd=RawFileDescriptor(9999))
    var dup_error = String()
    try:
        var duplicate = FileDescriptor(
            copy_borrowed=BorrowedFileDescriptor(owner)
        )
        duplicate^.close()
    except e:
        dup_error = String(e)
    # Nothing owns descriptor 9999, so closing it fails too.
    with assert_raises[IOError]():
        owner^.close()
    assert_equal(
        dup_error, String(IOError(errno=ErrNo.EBADF, operation="fcntl"))
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
