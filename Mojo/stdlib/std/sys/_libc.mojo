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
"""Implements low-level bindings to functions from the C standard library.

The functions in this module are intended to be thin wrappers around their
C standard library counterparts. These are used to implement higher level
functionality in the rest of the Mojo standard library.
"""

from std.ffi import (
    c_char,
    c_int,
    c_long,
    c_size_t,
    c_pid_t,
    c_uint,
    c_ulong,
    external_call,
    CStringSpan,
)
from std.memory import ImmOpaquePointer, MaybeUninit, MutOpaquePointer
from std.sys import CompilationTarget
from std.sys.info import platform_map
from std.testing._ffi import CField
from std.utils import StaticTuple

# ===-----------------------------------------------------------------------===#
# stdlib.h — core C standard library operations
# ===-----------------------------------------------------------------------===#


@inline(.always)
def free(ptr: MutPointer[NoneType, ...]):
    # manually construct the call to free and attach the
    # correct attributes
    __mlir_op.`pop.external_call`[
        func=__mlir_attr[`"free" : !kgen.string`],
        _type=None,
        argAttrs=__mlir_attr.`[{llvm.allocptr}]`,
        funcAttrs=__mlir_attr.`[["allockind", "4"], ["alloc-family", "malloc"]]`,
    ](ptr)


@inline(.always)
def free(ptr: Optional[MutPointer[NoneType, _]]):
    """Frees memory previously allocated by `malloc`, `calloc`, or `realloc`.

    This overload accepts an `Optional[Pointer]` because it is valid in
    C to call `free` on a null pointer (it is a no-op).

    Args:
        ptr: A pointer to the memory to free.
    """
    free(
        Pointer(to=ptr).unsafe_bitcast[
            Pointer[NoneType, UnsafeUntrackedOrigin[mut=True]]
        ]()[]
    )


@inline(.always)
def exit(status: c_int) -> Never:
    external_call["exit", Never](status)


# ===-----------------------------------------------------------------------===#
# stdio.h — input/output operations
# ===-----------------------------------------------------------------------===#

comptime FilePtr = Optional[Pointer[NoneType, UnsafeUntrackedOrigin[mut=True]]]


@inline(.always)
def fdopen(fd: c_int, mode: CStringSpan[_]) -> FilePtr:
    return external_call["fdopen", FilePtr](fd, mode)


@inline(.always)
def fclose(stream: FilePtr) -> c_int:
    return external_call["fclose", c_int](stream)


@inline(.always)
def fflush(stream: FilePtr) -> c_int:
    return external_call["fflush", c_int](stream)


@inline(.always)
def popen(
    command: CStringSpan[_],
    type: CStringSpan[_],
) -> FilePtr:
    return external_call["popen", FilePtr](command, type)


@inline(.always)
def pclose(stream: FilePtr) -> c_int:
    return external_call["pclose", c_int](stream)


@inline(.always)
def setvbuf(
    stream: FilePtr,
    buffer: Optional[Pointer[c_char, MutUnsafeUntrackedOrigin]],
    mode: c_int,
    size: c_size_t,
) -> c_int:
    return external_call["setvbuf", c_int](stream, buffer, mode, size)


struct BufferMode:
    """
    Modes for use in `setvbuf` to control buffer output.
    """

    comptime buffered = 0
    """Equivalent to `_IOFBF`."""
    comptime line_buffered = 1
    """Equivalent to `_IOLBF`."""
    comptime unbuffered = 2
    """Equivalent to `_IONBF`."""


# ===-----------------------------------------------------------------------===#
# spawn.h - Spawn process
# ===-----------------------------------------------------------------------===#


@inline(.always)
def posix_spawnp[
    argv_origin: ImmOrigin,
    //,
](
    pid: MutPointer[c_pid_t, _],
    file: CStringSpan[_],
    argv: Pointer[Optional[CStringSpan[argv_origin]], _],
    envp: Optional[Pointer[Optional[CStringSpan[ImmAnyOrigin]], ImmAnyOrigin]],
) -> c_int:
    """[`posix_spawn`](https://pubs.opengroup.org/onlinepubs/007904975/functions/posix_spawn.html)
    — function creates a new process (child process) from the specified process image.

    Args:
        pid: `Pointer` destination for the process id if spawned successfully.
        file: NUL-terminated C string (`CStringSpan`) with the path to the executable.
        argv: The argument array; must be terminated with a NULL (`None`) entry.
        envp: The environment array; must be terminated with a NULL (`None`) entry.
    """
    # TODO: Implement `const posix_spawn_file_actions_t`, `*file_actions, const posix_spawnattr_t *restrict attrp,`
    # to allow full control of how process is spawned
    return external_call["posix_spawnp", c_int](
        pid,
        file,
        Optional[Pointer[NoneType, ImmUnsafeUntrackedOrigin]](),
        Optional[Pointer[NoneType, ImmUnsafeUntrackedOrigin]](),
        argv,
        envp,
    )


@inline(.always)
def _get_environ() -> (
    Optional[Pointer[Optional[CStringSpan[ImmAnyOrigin]], ImmAnyOrigin]]
):
    """Returns the process environment pointer (POSIX `environ`).

    Returns:
        A pointer to the null-terminated array of environment strings,
        suitable for passing as the `envp` argument to `posix_spawnp`.
    """
    comptime _EnvpType = Optional[
        Pointer[Optional[CStringSpan[ImmAnyOrigin]], ImmAnyOrigin]
    ]
    comptime if CompilationTarget.is_macos():
        # _NSGetEnviron() from <crt_externs.h> returns char ***,
        # a pointer to the `environ` variable.
        return external_call[
            "_NSGetEnviron",
            Optional[Pointer[_EnvpType, ImmUnsafeUntrackedOrigin]],
        ]().value()[]
    elif CompilationTarget.is_linux():
        # On Linux, look up `environ` via dlsym(RTLD_DEFAULT, "environ").
        # RTLD_DEFAULT is ((void *)0) on Linux.
        return dlsym[_EnvpType](
            Optional[Pointer[NoneType, MutUnsafeUntrackedOrigin]](),
            "environ".as_c_string_span().ptr(),
        ).value()[]
    else:
        CompilationTarget.unsupported_target_error[operation="_get_environ"]()


# ===-----------------------------------------------------------------------===#
# unistd.h
# ===-----------------------------------------------------------------------===#


@inline(.always)
def dup(oldfd: c_int) -> c_int:
    return external_call["dup", c_int](oldfd)


@inline(.always)
def dup2(oldfd: c_int, newfd: c_int) -> c_int:
    return external_call["dup2", c_int](oldfd, newfd)


@inline(.always)
def execvp[
    origin: ImmOrigin,
    //,
](
    file: ImmPointer[c_char, _],
    argv: ImmPointer[Optional[ImmPointer[c_char, origin]], _],
) -> c_int:
    """[`execvp`](https://pubs.opengroup.org/onlinepubs/9799919799/functions/exec.html)
    — execute a file.

    Args:
        file: NUL-terminated C string (`Pointer` to `c_char`) with the path to the executable.
        argv: The argument array; must be terminated with a NULL pointer.
    """
    return external_call["execvp", c_int](file, argv)


@inline(.always)
def vfork() -> c_int:
    """[`vfork()`](https://pubs.opengroup.org/onlinepubs/009696799/functions/vfork.html).
    """
    return external_call["vfork", c_int]()


@inline(.always)
def fork() -> c_pid_t:
    """[`fork()`](https://pubs.opengroup.org/onlinepubs/9799919799/functions/fork.html)
    — create a new process.
    """
    return external_call["fork", c_pid_t]()


@inline(.always)
def _exit(status: c_int) -> Never:
    """[`_exit()`](https://pubs.opengroup.org/onlinepubs/9799919799/functions/_exit.html)
    — terminate the process without running atexit handlers or flushing stdio.
    """
    external_call["_exit", Never](status)


struct SignalCodes:
    comptime hup = 1  # (hang up)
    comptime int = 2  # (interrupt)
    comptime quit = 3  # (quit)
    comptime abrt = 6  # (abort)
    comptime kill = 9  # (non-catchable, non-ignorable kill)
    comptime alrm = 14  # (alarm clock)
    comptime term = 15  # (software termination signal)


@inline(.always)
def kill(pid: c_int, sig: c_int) -> c_int:
    """[`kill()`](https://pubs.opengroup.org/onlinepubs/9799919799/functions/kill.html)
    — send a signal to a process or group of processes."""
    return external_call["kill", c_int](pid, sig)


@inline(.always)
def pipe(fildes: MutPointer[c_int, _]) -> c_int:
    """[`pipe()`](https://pubs.opengroup.org/onlinepubs/9799919799/functions/pipe.html) — create an interprocess channel.
    """
    return external_call["pipe", c_int](fildes)


@inline(.always)
def close(fd: c_int) -> c_int:
    """[`close()`](https://pubs.opengroup.org/onlinepubs/9799919799/functions/close.html)
    — close a file descriptor.
    """
    return external_call["close", c_int](fd)


@inline(.always)
def write(fd: c_int, buf: ImmOpaquePointer[_], nbyte: c_size_t) -> c_int:
    """[`write()`](https://pubs.opengroup.org/onlinepubs/9799919799/functions/write.html)
    — write to a file descriptor.
    """
    return external_call["write", c_int](fd, buf, nbyte)


# ===-----------------------------------------------------------------------===#
# sys/wait.h - Control over file descriptors
# ===-----------------------------------------------------------------------===#


struct WaitFlags:
    """Flags for `waitpid`."""

    comptime WNOHANG: c_int = 1


# pid_t waitpid(pid_t pid, int *wstatus, int options);
@inline(.always)
def waitpid(
    pid: c_pid_t,
    status: MutPointer[c_int, _],
    options: c_int,
) -> c_pid_t:
    """[`waitpid()`](https://pubs.opengroup.org/onlinepubs/9799919799/functions/waitpid.html)
    — Wait on child process to finish executing.
    """
    return external_call["waitpid", c_pid_t](pid, status, options)


# ===-----------------------------------------------------------------------===#
# sys/resource.h — resource limits
# ===-----------------------------------------------------------------------===#

comptime RLIMIT_CORE: c_int = 4
"""The largest core dump the process may write, in bytes."""

comptime rlim_t = UInt64
"""C `rlim_t`: a resource limit; 64 bits on both Linux and macOS."""


@fieldwise_init
struct rlimit(TrivialRegisterPassable):
    """C `struct rlimit`: the soft and hard limits of a resource."""

    var rlim_cur: rlim_t
    var rlim_max: rlim_t


@inline(.always)
def setrlimit(resource: c_int, rlim: ImmPointer[rlimit, _]) -> c_int:
    """[`setrlimit()`](https://pubs.opengroup.org/onlinepubs/9799919799/functions/getrlimit.html)
    — control maximum resource consumption.
    """
    return external_call["setrlimit", c_int](resource, rlim)


# ===-----------------------------------------------------------------------===#
# sys/prctl.h — process control
# ===-----------------------------------------------------------------------===#

comptime PR_SET_DUMPABLE: c_int = platform_map[
    T=c_int, "PR_SET_DUMPABLE", linux=c_int(4)
]()
"""Set whether the process can write a core dump or be attached to with
`ptrace`. Linux only."""


@inline(.always)
def prctl(option: c_int, arg2: c_ulong) -> c_int:
    """[`prctl()`](https://man7.org/linux/man-pages/man2/prctl.2.html)
    — operations on a process or thread. Linux only.
    """
    comptime assert CompilationTarget.is_linux(), "prctl is Linux-only"
    return external_call["prctl", c_int, num_fixed_args=1](option, arg2)


# ===-----------------------------------------------------------------------===#
# fcntl.h - Control over file descriptors
# ===-----------------------------------------------------------------------===#


struct FcntlCommands:
    comptime F_GETFD: c_int = 1
    comptime F_SETFD: c_int = 2
    comptime F_DUPFD_CLOEXEC: c_int = platform_map[
        T=c_int, "F_DUPFD_CLOEXEC", linux=c_int(1030), macos=c_int(67)
    ]()


struct FcntlFDFlags:
    comptime FD_CLOEXEC: c_int = 1


@inline(.always)
def fcntl[*Ts: Intable](fd: c_int, cmd: c_int, *args: *Ts) -> c_int:
    """[`fcntl()`](https://pubs.opengroup.org/onlinepubs/9799919799/functions/fcntl.html)
    — file control.
    """
    return external_call["fcntl", c_int, num_fixed_args=2](fd, cmd, *args)


comptime AT_FDCWD: c_int = platform_map[
    T=c_int, "AT_FDCWD", linux=c_int(-100), macos=c_int(-2)
]()
"""The directory descriptor that makes an `*at` call resolve a relative path
from the current directory."""
comptime AT_SYMLINK_NOFOLLOW: c_int = platform_map[
    T=c_int, "AT_SYMLINK_NOFOLLOW", linux=c_int(0x100), macos=c_int(0x20)
]()
"""Act on a symbolic link itself, not on its target."""
comptime AT_REMOVEDIR: c_int = platform_map[
    T=c_int, "AT_REMOVEDIR", linux=c_int(0x200), macos=c_int(0x80)
]()
"""Make `unlinkat` remove a directory."""
comptime AT_SYMLINK_FOLLOW: c_int = platform_map[
    T=c_int, "AT_SYMLINK_FOLLOW", linux=c_int(0x400), macos=c_int(0x40)
]()
"""Make `linkat` follow a symbolic link."""
comptime AT_EMPTY_PATH: c_int = platform_map[
    T=c_int, "AT_EMPTY_PATH", linux=c_int(0x1000)
]()
"""Act on the directory descriptor itself when the path is empty. Linux only.
"""


# ===-----------------------------------------------------------------------===#
# dlfcn.h — dynamic library operations
# ===-----------------------------------------------------------------------===#


@inline(.always)
def dlerror(out result: Optional[Pointer[c_char, MutUnsafeUntrackedOrigin]]):
    result = external_call["dlerror", type_of(result)]()


@inline(.always)
def dlopen(
    filename: Optional[ImmPointer[c_char, ImmUnsafeUntrackedOrigin]],
    flags: c_int,
) -> Optional[Pointer[NoneType, MutUnsafeUntrackedOrigin]]:
    return external_call[
        "dlopen", Optional[Pointer[NoneType, MutUnsafeUntrackedOrigin]]
    ](filename, flags)


@inline(.always)
def dlclose(handle: Optional[MutPointer[NoneType, _]]) -> c_int:
    return external_call["dlclose", c_int](handle)


@inline(.always)
def dlsym[
    # Default `dlsym` result is an OpaquePointer.
    T: AnyType = NoneType
](
    handle: Optional[Pointer[NoneType, _]],
    name: ImmPointer[c_char, _],
    out result: Optional[Pointer[T, MutUnsafeUntrackedOrigin]],
):
    result = external_call["dlsym", type_of(result)](handle, name)


def realpath(
    path: CStringSpan[_],
    resolved_path: MutPointer[c_char, _],
    out result: Optional[Pointer[c_char, MutUnsafeUntrackedOrigin]],
):
    """Expands all symbolic links and resolves references to /./, /../ and extra
    '/' characters in the null-terminated string named by path to produce a
    canonicalized absolute pathname.  The resulting pathname is stored as a
    null-terminated string, up to a maximum of PATH_MAX bytes, in the buffer
    pointed to by resolved_path.  The resulting path will have no symbolic link,
    /./ or /../ components.

    libc also accepts a NULL `resolved_path`, in which case it allocates the
    result buffer itself. This binding does not expose that mode, so the caller
    always owns the destination buffer.

    Args:
        path: The path to resolve.
        resolved_path: The buffer to store the resolved path. It must be at
            least `PATH_MAX` bytes long.

    Returns:
        A pointer to the resolved path.
    """
    return external_call["realpath", type_of(result)](path, resolved_path)


# ===-----------------------------------------------------------------------===#
# stdint.h — pointer-sized integers
# ===-----------------------------------------------------------------------===#

comptime uintptr_t = UInt
"""C `uintptr_t`: an unsigned integer as wide as a pointer."""

comptime intptr_t = Int
"""C `intptr_t`: a signed integer as wide as a pointer."""


# ===-----------------------------------------------------------------------===#
# time.h — times
# ===-----------------------------------------------------------------------===#

comptime time_t = c_long
"""C `time_t`: a time in whole seconds."""


@fieldwise_init
struct timespec(TrivialRegisterPassable, Writable):
    """C `struct timespec`: a time in seconds and nanoseconds."""

    var tv_sec: time_t
    var tv_nsec: c_long


comptime clockid_t = c_int
"""C `clockid_t`: the ID of a clock."""

comptime CLOCK_REALTIME: clockid_t = platform_map[
    T=clockid_t, "CLOCK_REALTIME", linux=clockid_t(0)
]()
"""The wall-clock time, which jumps when the system time is set. Linux only."""
comptime CLOCK_MONOTONIC: clockid_t = platform_map[
    T=clockid_t, "CLOCK_MONOTONIC", linux=clockid_t(1)
]()
"""A clock that never jumps and stops while the system is suspended. Linux
only."""
comptime CLOCK_BOOTTIME: clockid_t = platform_map[
    T=clockid_t, "CLOCK_BOOTTIME", linux=clockid_t(7)
]()
"""Like `CLOCK_MONOTONIC`, but it runs while the system is suspended. Linux
only."""


@fieldwise_init
struct itimerspec(TrivialRegisterPassable, Writable):
    """C `struct itimerspec`: a timer's interval and its next expiration.
    Linux only."""

    var it_interval: timespec
    var it_value: timespec


# ===-----------------------------------------------------------------------===#
# sys/types.h — system data types
# ===-----------------------------------------------------------------------===#

comptime off_t = c_long
"""C `off_t`: a file size or offset, in bytes."""


# ===-----------------------------------------------------------------------===#
# sys/stat.h — file status
# ===-----------------------------------------------------------------------===#


struct statx_timestamp(TrivialRegisterPassable, Writable):
    """C `struct statx_timestamp`: a file time. Linux only."""

    var tv_sec: Int64
    var tv_nsec: UInt32

    @__annotation(CField(rename="__reserved"))
    var _reserved: Int32

    def __init__(out self):
        # SAFETY: Every field is an integer, so all-zero bytes are a valid
        # value.
        self = MaybeUninit[Self].zeroed().unsafe_assume_init()


# TODO: Newer kernel headers name parts of `__spare2` and `__spare3`, starting
# with `stx_dio_mem_align` and `stx_dio_offset_align` in place of `__spare2`.
# Once the ABI suite checks against them, add those fields.
struct statx(TrivialRegisterPassable, Writable):
    """C `struct statx`: the file status that `statx` returns. Linux only."""

    var stx_mask: UInt32
    var stx_blksize: UInt32
    var stx_attributes: UInt64
    var stx_nlink: UInt32
    var stx_uid: UInt32
    var stx_gid: UInt32
    var stx_mode: UInt16

    @__annotation(CField(rename="__spare0", c_type=.array("__u16", 1)))
    var _spare0: StaticTuple[UInt16, 1]

    var stx_ino: UInt64
    var stx_size: UInt64
    var stx_blocks: UInt64
    var stx_attributes_mask: UInt64
    var stx_atime: statx_timestamp
    var stx_btime: statx_timestamp
    var stx_ctime: statx_timestamp
    var stx_mtime: statx_timestamp
    var stx_rdev_major: UInt32
    var stx_rdev_minor: UInt32
    var stx_dev_major: UInt32
    var stx_dev_minor: UInt32
    var stx_mnt_id: UInt64

    @__annotation(CField(rename="__spare2"))
    var _spare2: UInt64

    @__annotation(CField(rename="__spare3", c_type=.array("__u64", 12)))
    var _spare3: StaticTuple[UInt64, 12]

    def __init__(out self):
        # SAFETY: Every field is an integer or a struct of integers, so
        # all-zero bytes are a valid value.
        self = MaybeUninit[Self].zeroed().unsafe_assume_init()


comptime STATX_TYPE: UInt32 = platform_map[
    T=UInt32, "STATX_TYPE", linux=UInt32(0x1)
]()
"""Request the file type in `stx_mode`. Linux only."""
comptime STATX_MODE: UInt32 = platform_map[
    T=UInt32, "STATX_MODE", linux=UInt32(0x2)
]()
"""Request the permission bits in `stx_mode`. Linux only."""
comptime STATX_NLINK: UInt32 = platform_map[
    T=UInt32, "STATX_NLINK", linux=UInt32(0x4)
]()
"""Request `stx_nlink`. Linux only."""
comptime STATX_UID: UInt32 = platform_map[
    T=UInt32, "STATX_UID", linux=UInt32(0x8)
]()
"""Request `stx_uid`. Linux only."""
comptime STATX_GID: UInt32 = platform_map[
    T=UInt32, "STATX_GID", linux=UInt32(0x10)
]()
"""Request `stx_gid`. Linux only."""
comptime STATX_ATIME: UInt32 = platform_map[
    T=UInt32, "STATX_ATIME", linux=UInt32(0x20)
]()
"""Request `stx_atime`. Linux only."""
comptime STATX_MTIME: UInt32 = platform_map[
    T=UInt32, "STATX_MTIME", linux=UInt32(0x40)
]()
"""Request `stx_mtime`. Linux only."""
comptime STATX_CTIME: UInt32 = platform_map[
    T=UInt32, "STATX_CTIME", linux=UInt32(0x80)
]()
"""Request `stx_ctime`. Linux only."""
comptime STATX_INO: UInt32 = platform_map[
    T=UInt32, "STATX_INO", linux=UInt32(0x100)
]()
"""Request `stx_ino`. Linux only."""
comptime STATX_SIZE: UInt32 = platform_map[
    T=UInt32, "STATX_SIZE", linux=UInt32(0x200)
]()
"""Request `stx_size`. Linux only."""
comptime STATX_BLOCKS: UInt32 = platform_map[
    T=UInt32, "STATX_BLOCKS", linux=UInt32(0x400)
]()
"""Request `stx_blocks`. Linux only."""
comptime STATX_BASIC_STATS: UInt32 = platform_map[
    T=UInt32, "STATX_BASIC_STATS", linux=UInt32(0x7FF)
]()
"""Request everything `stat` returns: `STATX_TYPE` through `STATX_BLOCKS`.
Linux only."""
comptime STATX_BTIME: UInt32 = platform_map[
    T=UInt32, "STATX_BTIME", linux=UInt32(0x800)
]()
"""Request `stx_btime`, the creation time. Linux only."""
comptime STATX_MNT_ID: UInt32 = platform_map[
    T=UInt32, "STATX_MNT_ID", linux=UInt32(0x1000)
]()
"""Request `stx_mnt_id`, which the kernel returns even when not requested.
Linux only."""


# ===-----------------------------------------------------------------------===#
# sys/uio.h — vectored I/O
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct iovec(TrivialRegisterPassable, Writable):
    """C `struct iovec`: one buffer of a vectored read or write. `iov_base` is
    the buffer's address as an integer."""

    @__annotation(CField(c_type="void *"))
    var iov_base: uintptr_t

    @__annotation(CField(c_type="size_t"))
    var iov_len: c_size_t


# ===-----------------------------------------------------------------------===#
# sys/mman.h — memory mapping
# ===-----------------------------------------------------------------------===#

comptime PROT_NONE: c_int = 0x0
"""The pages can't be accessed."""
comptime PROT_READ: c_int = 0x1
"""The pages can be read."""
comptime PROT_WRITE: c_int = 0x2
"""The pages can be written."""
comptime PROT_EXEC: c_int = 0x4
"""The pages can be executed."""

comptime MAP_SHARED: c_int = 0x01
"""Writes to the mapping are visible to other mappings of the object."""
comptime MAP_PRIVATE: c_int = 0x02
"""Writes to the mapping are private, copied on write."""
comptime MAP_FIXED: c_int = 0x10
"""Place the mapping exactly at `addr`."""
comptime MAP_ANONYMOUS: c_int = platform_map[
    T=c_int, "MAP_ANONYMOUS", linux=c_int(0x20), macos=c_int(0x1000)
]()
"""The mapping is zero-filled memory rather than a file."""
comptime MAP_POPULATE: c_int = platform_map[
    T=c_int, "MAP_POPULATE", linux=c_int(0x08000)
]()
"""Prefault the mapping's pages. Linux only."""

comptime MS_ASYNC: c_int = 0x1
"""Schedule the writes and return without waiting for them."""
comptime MS_INVALIDATE: c_int = 0x2
"""Invalidate other mappings of the same file."""
comptime MS_SYNC: c_int = platform_map[
    T=c_int, "MS_SYNC", linux=c_int(0x4), macos=c_int(0x10)
]()
"""Write the pages and wait for the writes to finish."""


@inline(.always)
def mmap(
    addr: Optional[MutPointer[NoneType, _]],
    length: c_size_t,
    prot: c_int,
    flags: c_int,
    fd: c_int,
    offset: off_t,
) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
    """[`mmap()`](https://pubs.opengroup.org/onlinepubs/9799919799/functions/mmap.html)
    — map pages of memory.
    """
    return external_call["mmap", MutOpaquePointer[MutUnsafeUntrackedOrigin]](
        addr, length, prot, flags, fd, offset
    )


@inline(.always)
def msync(
    addr: MutPointer[NoneType, _], length: c_size_t, flags: c_int
) -> c_int:
    """[`msync()`](https://pubs.opengroup.org/onlinepubs/9799919799/functions/msync.html)
    — synchronize memory with physical storage.
    """
    return external_call["msync", c_int](addr, length, flags)


@inline(.always)
def munmap(addr: MutPointer[NoneType, _], length: c_size_t) -> c_int:
    """[`munmap()`](https://pubs.opengroup.org/onlinepubs/9799919799/functions/munmap.html)
    — unmap pages of memory.
    """
    return external_call["munmap", c_int](addr, length)


# ===-----------------------------------------------------------------------===#
# sys/eventfd.h — event notification
# ===-----------------------------------------------------------------------===#

comptime EFD_SEMAPHORE: c_int = platform_map[
    T=c_int, "EFD_SEMAPHORE", linux=c_int(0o1)
]()
"""Each read takes 1 from the counter, rather than all of it. Linux only."""
comptime EFD_CLOEXEC: c_int = platform_map[
    T=c_int, "EFD_CLOEXEC", linux=c_int(0o2000000)
]()
"""Set close-on-exec on the new descriptor. Linux only."""
comptime EFD_NONBLOCK: c_int = platform_map[
    T=c_int, "EFD_NONBLOCK", linux=c_int(0o4000)
]()
"""Make the new descriptor non-blocking. Linux only."""


@inline(.always)
def eventfd(initval: c_uint, flags: c_int) -> c_int:
    """[`eventfd()`](https://man7.org/linux/man-pages/man2/eventfd.2.html)
    — create a descriptor that holds a 64-bit counter. A write adds to the
    counter, and a read returns it and resets it to 0. Linux only.
    """
    comptime assert CompilationTarget.is_linux(), "eventfd is Linux-only"
    return external_call["eventfd", c_int](initval, flags)


# ===-----------------------------------------------------------------------===#
# sys/timerfd.h — timer notification
# ===-----------------------------------------------------------------------===#

comptime TFD_CLOEXEC: c_int = platform_map[
    T=c_int, "TFD_CLOEXEC", linux=c_int(0o2000000)
]()
"""Set close-on-exec on the new descriptor. Linux only."""
comptime TFD_NONBLOCK: c_int = platform_map[
    T=c_int, "TFD_NONBLOCK", linux=c_int(0o4000)
]()
"""Make the new descriptor non-blocking. Linux only."""

comptime TFD_TIMER_ABSTIME: c_int = platform_map[
    T=c_int, "TFD_TIMER_ABSTIME", linux=c_int(1 << 0)
]()
"""`it_value` is a time on the timer's clock, not a delay. Linux only."""
comptime TFD_TIMER_CANCEL_ON_SET: c_int = platform_map[
    T=c_int, "TFD_TIMER_CANCEL_ON_SET", linux=c_int(1 << 1)
]()
"""Fail reads of an absolute `CLOCK_REALTIME` timer with `ECANCELED` when the
clock is set. Linux only."""


@inline(.always)
def timerfd_create(clockid: clockid_t, flags: c_int) -> c_int:
    """[`timerfd_create()`](https://man7.org/linux/man-pages/man2/timerfd_create.2.html)
    — create a timer that reports its expirations through a descriptor. A
    read returns the number of expirations since the last read, as a
    `UInt64`. Linux only.
    """
    comptime assert CompilationTarget.is_linux(), "timerfd is Linux-only"
    return external_call["timerfd_create", c_int](clockid, flags)


@inline(.always)
def timerfd_settime(
    fd: c_int,
    flags: c_int,
    new_value: ImmPointer[itimerspec, _],
    old_value: Optional[MutPointer[itimerspec, _]],
) -> c_int:
    """[`timerfd_settime()`](https://man7.org/linux/man-pages/man2/timerfd_settime.2.html)
    — arm a timer, or disarm it with an `it_value` of 0. Linux only.
    """
    comptime assert CompilationTarget.is_linux(), "timerfd is Linux-only"
    return external_call["timerfd_settime", c_int](
        fd, flags, new_value, old_value
    )


@inline(.always)
def timerfd_gettime(fd: c_int, curr_value: MutPointer[itimerspec, _]) -> c_int:
    """[`timerfd_gettime()`](https://man7.org/linux/man-pages/man2/timerfd_gettime.2.html)
    — get the time left until a timer expires, and its interval. Linux only.
    """
    comptime assert CompilationTarget.is_linux(), "timerfd is Linux-only"
    return external_call["timerfd_gettime", c_int](fd, curr_value)
