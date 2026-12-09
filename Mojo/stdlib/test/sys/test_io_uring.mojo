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

from std.ffi import ErrNo, _null, c_int, c_size_t, get_errno
from std.io import IOError, RawFileDescriptor
from std.io._syscall import check
from std.sys import size_of
from std.sys._io_uring import (
    IORING_ENTER_EXT_ARG,
    IORING_ENTER_GETEVENTS,
    IORING_FEAT_SINGLE_MMAP,
    IORING_OP_NOP,
    IORING_REGISTER_ENABLE_RINGS,
    IORING_REGISTER_PERSONALITY,
    IORING_REGISTER_PROBE,
    IORING_REGISTER_RESTRICTIONS,
    IORING_RESTRICTION_REGISTER_OP,
    IORING_SETUP_R_DISABLED,
    IO_URING_OP_SUPPORTED,
    __kernel_timespec,
    io_uring_enter,
    io_uring_getevents_arg,
    io_uring_params,
    io_uring_probe,
    io_uring_probe_op,
    io_uring_register,
    io_uring_restriction,
    io_uring_setup,
)
from std.testing import TestSuite, assert_equal, assert_true
from std.utils import StaticTuple

comptime entries: UInt32 = 4
comptime probe_ops = 4
comptime stdout: c_int = 1


# TODO: The Linux CI executors allow io_uring, but some sandboxes block it, so
# these tests skip when it's blocked. Fail instead on CI once its executors
# say that they allow io_uring, for example with an environment variable.
def io_uring_available() raises -> Bool:
    """Reports whether the kernel lets this process create a ring.

    Sandboxes, such as some containers' seccomp filters, block the io_uring
    syscalls.
    """
    var params = io_uring_params()
    var fd = io_uring_setup(1, Pointer(to=params))
    if fd >= 0:
        RawFileDescriptor(fd).close()
        return True
    var err = get_errno()
    if err == ErrNo.ENOSYS or err == ErrNo.EPERM:
        return False
    raise IOError.last_os_error("io_uring_setup")


def new_ring(flags: UInt32 = 0) raises -> c_int:
    var params = io_uring_params(flags=flags)
    return check(io_uring_setup(entries, Pointer(to=params)), "io_uring_setup")


struct Probe(TrivialRegisterPassable):
    """An `io_uring_probe` with room for `probe_ops` operations."""

    var header: io_uring_probe
    var ops: StaticTuple[io_uring_probe_op, probe_ops]

    def __init__(out self):
        self.header = io_uring_probe()
        self.ops = {fill = io_uring_probe_op()}


def assert_fails_with(result: c_int, expected: ErrNo) raises:
    var errno = get_errno()
    assert_equal(result, -1)
    assert_equal(errno, expected)


def test_setup_fills_params() raises:
    var params = io_uring_params()
    var fd = check(
        io_uring_setup(entries, Pointer(to=params)), "io_uring_setup"
    )
    assert_equal(params.sq_entries, entries)
    assert_equal(params.cq_entries, 2 * entries)
    assert_true(params.features & IORING_FEAT_SINGLE_MMAP != 0)
    assert_true(params.sq_off.array != 0)
    assert_true(params.cq_off.cqes != 0)
    RawFileDescriptor(fd).close()


def test_setup_rejects_zero_entries() raises:
    var params = io_uring_params()
    assert_fails_with(io_uring_setup(0, Pointer(to=params)), ErrNo.EINVAL)


def test_setup_rejects_unknown_flags() raises:
    var params = io_uring_params(flags=UInt32.max)
    assert_fails_with(io_uring_setup(entries, Pointer(to=params)), ErrNo.EINVAL)


def test_enter_with_nothing_to_do() raises:
    var fd = new_ring()
    assert_equal(io_uring_enter(fd, 0, 0, 0, _null[NoneType], 0), 0)
    RawFileDescriptor(fd).close()


def test_enter_rejects_unknown_flags() raises:
    var fd = new_ring()
    assert_fails_with(
        io_uring_enter(fd, 0, 0, UInt32.max, _null[NoneType], 0), ErrNo.EINVAL
    )
    RawFileDescriptor(fd).close()


def test_enter_rejects_non_ring_fd() raises:
    assert_fails_with(
        io_uring_enter(stdout, 0, 0, 0, _null[NoneType], 0), ErrNo.EOPNOTSUPP
    )


def test_enter_times_out() raises:
    var fd = new_ring()
    var ts = __kernel_timespec(tv_sec=0, tv_nsec=1_000_000)
    var arg = io_uring_getevents_arg(ts=UInt64(Int(Pointer(to=ts))))
    # Nothing was submitted, so the wait for a completion can only time out.
    var result = io_uring_enter(
        fd,
        0,
        1,
        IORING_ENTER_GETEVENTS | IORING_ENTER_EXT_ARG,
        Pointer(to=arg).unsafe_bitcast[NoneType]().as_imm(),
        c_size_t(size_of[io_uring_getevents_arg]()),
    )
    # `arg.ts` holds the address as an integer, which origins don't track, so
    # keep `ts` alive until the call returns.
    _ = ts
    assert_fails_with(result, ErrNo.ETIME)
    RawFileDescriptor(fd).close()


def test_register_probe() raises:
    var fd = new_ring()
    var probe = Probe()
    var result = io_uring_register(
        fd,
        IORING_REGISTER_PROBE,
        Pointer(to=probe).unsafe_bitcast[NoneType](),
        UInt32(probe_ops),
    )
    RawFileDescriptor(fd).close()
    assert_equal(result, 0)
    assert_equal(Int(probe.header.ops_len), probe_ops)
    assert_true(probe.ops[IORING_OP_NOP].flags & IO_URING_OP_SUPPORTED != 0)


def test_register_restrictions() raises:
    var fd = new_ring(IORING_SETUP_R_DISABLED)
    var allow_personality = io_uring_restriction(
        opcode=IORING_RESTRICTION_REGISTER_OP,
        operand=UInt8(IORING_REGISTER_PERSONALITY),
    )
    assert_equal(
        io_uring_register(
            fd,
            IORING_REGISTER_RESTRICTIONS,
            Pointer(to=allow_personality).unsafe_bitcast[NoneType](),
            1,
        ),
        0,
    )
    # The kernel rejects a non-null `arg` for this operation, so this also
    # checks that `_null` reaches it as NULL.
    assert_equal(
        io_uring_register(fd, IORING_REGISTER_ENABLE_RINGS, _null[NoneType], 0),
        0,
    )
    # The restrictions take effect once the ring is enabled: the allowed
    # operation returns a personality ID, and any other one is refused.
    assert_true(
        io_uring_register(fd, IORING_REGISTER_PERSONALITY, _null[NoneType], 0)
        > 0
    )
    assert_fails_with(
        io_uring_register(fd, IORING_REGISTER_PROBE, _null[NoneType], 0),
        ErrNo.EACCES,
    )
    RawFileDescriptor(fd).close()


def main() raises:
    var available = io_uring_available()
    TestSuite.discover_tests[__functions_in_module()]().run(
        skip_all=not available
    )
