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
"""Defines the `Poller` trait and the types every poller shares."""

from std.atomic import Atomic
from std.ffi import _Global, c_int
from std.io import BorrowedFileDescriptor, IOError
from std.os import abort

# ===----------------------------------------------------------------------=== #
# Interest
# ===----------------------------------------------------------------------=== #


enum Interest(Equatable, ImplicitlyCopyable, Writable):
    """The directions a registration waits for, or that an event reports.

    There's no empty interest: to wait for nothing, unregister the
    descriptor.

    Examples:

    ```mojo
    from std.io._poll import Interest

    var interest = Interest.readable | Interest.writable
    print(interest == Interest.read_write)  # True
    print(Interest.readable in interest)  # True
    ```
    """

    case readable
    """Data can be read, or the peer closed its end."""
    case writable
    """Data can be written, or the peer closed its end."""
    case read_write
    """Both `readable` and `writable`."""

    def __eq__(self, other: Self) -> Bool:
        """Returns whether two interests name the same directions.

        Args:
            other: The interest to compare against.

        Returns:
            True if both name the same directions.
        """
        return self._get_enum_discriminant() == other._get_enum_discriminant()

    def __contains__(self, other: Self) -> Bool:
        """Returns whether this interest includes every direction of another.

        Args:
            other: The directions to look for.

        Returns:
            True if every direction in `other` is in `self`.
        """
        return self == other or self == .read_write

    def __or__(self, other: Self) -> Self:
        """Returns the directions in either interest.

        Args:
            other: The interest to combine with.

        Returns:
            The union of both interests' directions.
        """
        return self if self == other else .read_write


# ===----------------------------------------------------------------------=== #
# PollMode
# ===----------------------------------------------------------------------=== #


enum PollMode(Equatable, ImplicitlyCopyable, Writable):
    """Selects when a registration reports, and whether it stays armed.

    In every mode, use non-blocking I/O on the descriptor: an event means
    only that it was ready, and another reader can take the data first.
    """

    case oneshot
    """Reports once, then stays disarmed until `modify` rearms it. On
    kqueue, each direction disarms separately, so a registration for both
    can still report the direction that hasn't fired. Rearm with the full
    interest."""
    case edge
    """Reports when the descriptor becomes ready, and stays armed. Several
    changes between `wait_blocking` calls report as one event, and a
    descriptor that stays ready isn't reported again. Read or write until
    the I/O would block before waiting again."""
    case level
    """Reports on every `wait_blocking` call while the descriptor is ready."""

    def __eq__(self, other: Self) -> Bool:
        """Returns whether two modes are the same.

        Args:
            other: The mode to compare against.

        Returns:
            True if both are the same mode.
        """
        return self._get_enum_discriminant() == other._get_enum_discriminant()


# ===----------------------------------------------------------------------=== #
# Event
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct Event(Equatable, ImplicitlyCopyable, Writable):
    """A registration that became ready, as `wait_blocking` reports it.

    One `wait_blocking` call can report the same token twice, because kqueue
    reports each direction as its own event.
    """

    var token: UInt64
    """The token the descriptor was registered with."""
    var readiness: Interest
    """The directions that became ready. A hang-up or an error can report a
    direction the registration didn't ask for; the next read or write
    reports what happened."""


comptime max_capacity = 1 << 20
"""Limits the `capacity` of a poller's `Events`, so a bad value raises
instead of failing to allocate."""


# TODO: Name the rejected value or descriptor in these errors, once
# `IOError`'s subject can carry one (see `_Subject` in `std/io/error.mojo`).
def _check_capacity(capacity: Int, operation: StaticString) raises IOError:
    """Raises `invalid_input` unless `capacity` is 1 through `max_capacity`."""
    if capacity < 1 or capacity > max_capacity:
        raise IOError(
            .invalid_input,
            "capacity must be 1 through max_capacity",
            operation=operation,
        )


def _unsupported(operation: StaticString) -> IOError:
    """Returns the error for a descriptor that a poller can't wait for."""
    return IOError(
        .unsupported,
        "the poller can't wait for this kind of descriptor",
        operation=operation,
    )


def _first_poller_id() -> UInt64:
    return 0


def _poller_counter_error() -> Error:
    return Error("can't create the poller counter")


comptime _PollerIds = _Global[
    "std.io._poll.poller_ids",
    _first_poller_id,
    on_error_msg=_poller_counter_error,
]


def _next_poller_id(operation: StaticString) raises IOError -> UInt64:
    """Returns an ID that no other poller in this process has had.

    Registrations record it, so a poller can reject another poller's
    registrations. The poller's descriptor number can't serve: a new poller
    can reuse a destroyed poller's number.
    """
    var counter: MutPointer[UInt64, MutUnsafeUntrackedOrigin]
    try:
        counter = _PollerIds.get_or_create_ptr()
    except:
        raise IOError(
            .uncategorized,
            "can't create the poller counter",
            operation=operation,
        )
    return Atomic[UInt64].fetch_add[ordering=.relaxed](counter, 1)


struct _DescriptorSet(Movable):
    """A bitset of the descriptor numbers that have a live registration.

    It makes `register` raise `already_exists` the same way on both
    backends:

    - kqueue's `EV_ADD` replaces a registration silently, and no kqueue call
      checks for one without changing it.
    - epoll's `EEXIST` is keyed by the open file as well as the number. After
      a registered descriptor closes, epoll accepts its reused number while
      the first registration still lives.

    The kernel hands out the lowest free number, so the set grows only to
    the highest number registered.
    """

    var _words: List[UInt64]

    def __init__(out self):
        self._words = List[UInt64]()

    @staticmethod
    def _word_index(fd: c_int) -> Int:
        return Int(fd) >> 6

    @staticmethod
    def _bit_mask(fd: c_int) -> UInt64:
        return UInt64(1) << UInt64(fd & 63)

    def __contains__(self, fd: c_int) -> Bool:
        var word = Self._word_index(fd)
        return (
            word < len(self._words)
            and self._words[word] & Self._bit_mask(fd) != 0
        )

    def add(mut self, fd: c_int):
        var word = Self._word_index(fd)
        if word >= len(self._words):
            self._words.resize(word + 1, 0)
        self._words[word] |= Self._bit_mask(fd)

    def remove(mut self, fd: c_int):
        var word = Self._word_index(fd)
        if word < len(self._words):
            self._words[word] &= ~Self._bit_mask(fd)


def _already_registered(operation: StaticString) -> IOError:
    """Returns the error for registering a descriptor that's already
    registered."""
    return IOError(
        .already_exists,
        "the descriptor is already registered with this poller",
        operation=operation,
    )


# ===----------------------------------------------------------------------=== #
# Registration
# ===----------------------------------------------------------------------=== #


struct Registration[origin: ImmOrigin](
    not Deinitable else "give it back to the poller's `unregister`",
    Movable,
):
    """A descriptor's registration with a poller, which borrows the
    descriptor.

    `register` returns one, `modify` changes it, and `unregister` ends it.
    The compiler rejects a program that drops a registration, or that closes
    or moves its descriptor while it lives, so a registration always refers
    to the file it was made for.

    A struct can't hold the registration of its own descriptor field,
    because the registration would borrow the struct. Store a
    `DetachedRegistration` from `detach` instead.

    Parameters:
        origin: The origin of the registered descriptor.

    Examples:

    ```mojo
    from std.io import BorrowedFileDescriptor
    from std.io._poll import Poller

    def read_twice(
        mut poller: Some[Poller], socket: BorrowedFileDescriptor[_]
    ) raises:
        var events = poller.events()
        var registration = poller.register(
            socket, token=0, interest=.readable, mode=.oneshot
        )
        try:
            poller.wait_blocking(events)
            # A oneshot registration disarms after it reports.
            poller.modify(
                registration, token=0, interest=.readable, mode=.oneshot
            )
            poller.wait_blocking(events)
        finally:
            poller.unregister(registration^)
    ```
    """

    var _fd: BorrowedFileDescriptor[Self.origin]
    var _poller: UInt64

    @doc_hidden
    def __init__(
        out self, *, _fd: BorrowedFileDescriptor[Self.origin], _poller: UInt64
    ):
        self._fd = _fd
        self._poller = _poller

    def detach(deinit self) -> DetachedRegistration:
        """Ends the borrow of the descriptor, which stays registered.

        Returns:
            A registration that `DetachedRegistration.attach` pairs with the
            descriptor again.
        """
        return DetachedRegistration(_fd=self._fd._raw(), _poller=self._poller)

    def _check(self, poller: UInt64, operation: StaticString) raises IOError:
        """Raises `invalid_input` unless this registration belongs to the
        poller with ID `poller`."""
        if self._poller != poller:
            raise IOError(
                .invalid_input,
                "the registration belongs to another poller",
                operation=operation,
            )

    def _release(
        deinit self, poller: UInt64
    ) -> BorrowedFileDescriptor[Self.origin]:
        """Ends the registration and returns its descriptor. Aborts unless
        the registration belongs to the poller with ID `poller`."""
        if self._poller != poller:
            abort(
                "Poller.unregister: the registration belongs to another poller"
            )
        return self._fd


struct DetachedRegistration(
    not Deinitable else (
        "`attach` it to its descriptor, and give that to the poller's"
        " `unregister`"
    ),
    Movable,
):
    """A registration that doesn't borrow its descriptor, for a struct that
    owns the descriptor.

    `Registration.detach` returns one, and `attach` turns it back into a
    `Registration`. The compiler rejects a program that drops one, but not
    one that closes the descriptor while the registration is detached.
    Attach and unregister it before closing the descriptor.

    Examples:

    ```mojo
    from std.io import FileDescriptor
    from std.io._poll import DetachedRegistration, Poller

    struct Watched(not Deinitable, Movable):
        var fd: FileDescriptor
        var registration: DetachedRegistration

        def close(deinit self, mut poller: Some[Poller]) raises:
            poller.unregister(self.registration^.attach(self.fd))
            self.fd^.close()
    ```
    """

    var _fd: c_int
    var _poller: UInt64

    @doc_hidden
    def __init__(out self, *, _fd: c_int, _poller: UInt64):
        self._fd = _fd
        self._poller = _poller

    def attach[
        origin: ImmOrigin, //
    ](deinit self, fd: BorrowedFileDescriptor[origin]) -> Registration[origin]:
        """Pairs the registration with its descriptor again.

        Parameters:
            origin: The origin of the descriptor, inferred from `fd`.

        Args:
            fd: The descriptor the registration was made for.

        Returns:
            A `Registration` that borrows `fd`.

        Preconditions:
            `fd` must have the number the registration was made for.
        """
        if self._fd != fd._raw():
            abort(
                t"DetachedRegistration.attach: the registration is for"
                t" descriptor {self._fd}, not {fd._raw()}"
            )
        return Registration(_fd=fd, _poller=self._poller)


# ===----------------------------------------------------------------------=== #
# PollEvents
# ===----------------------------------------------------------------------=== #


# TODO: Refine `Iterable`, so events work with `enumerate` and `List`, once a
# refining trait can set `IteratorType`. Without that, generic code would see
# an unknown element type instead of `Event`.
trait PollEvents(Deinitable, Movable, Sized):
    """A buffer for the events that one `wait_blocking` call reports.

    Each poller has its own buffer type, which its `events` method creates.
    The kernel writes into the buffer directly, and each event is decoded
    when it's read.

    Examples:

    ```mojo
    from std.io._poll import Poller

    def print_ready(mut poller: Some[Poller]) raises:
        var events = poller.events(capacity=64)
        poller.wait_blocking(events, timeout_ns=0)
        for event in events:
            print(event.token, event.readiness)
    ```
    """

    def __init__(out self, *, capacity: Int = 256) raises IOError:
        """Creates a buffer for the events of one `wait_blocking` call.

        Args:
            capacity: The most events one `wait_blocking` call reports, 1
                through `max_capacity` (defaults to 256). The next call
                reports the rest.

        Raises:
            `invalid_input` if `capacity` is out of range.
        """
        ...

    def __len__(self) -> Int:
        """Returns the number of events the last `wait_blocking` call reported.

        Returns:
            The number of events, 0 before the first `wait_blocking` call.
        """
        ...

    def __getitem__(self, index: Int) -> Event:
        """Returns an event the last `wait_blocking` call reported.

        Args:
            index: The event's position, from 0 through `len(self) - 1`.

        Returns:
            The event at `index`.
        """
        ...

    def __iter__(ref self) -> _EventIter[Self, ImmOrigin(origin_of(self))]:
        """Returns an iterator over the events of the last `wait_blocking`
        call.

        Returns:
            An iterator that yields each event in order.
        """
        return _EventIter(ImmPointer[Self](to=self))


struct _EventIter[Source: PollEvents, origin: ImmOrigin](
    IterableOwned, Iterator
):
    comptime Element = Event
    comptime IteratorOwnedType: Iterator = Self

    var _events: ImmPointer[Self.Source, Self.origin]
    var _index: Int

    def __init__(out self, events: ImmPointer[Self.Source, Self.origin]):
        self._events = events
        self._index = 0

    def __iter__(var self) -> Self.IteratorOwnedType:
        return self^

    def __next__(mut self) raises StopIteration -> Event:
        if self._index >= len(self._events[]):
            raise StopIteration()
        var event = self._events[][self._index]
        self._index += 1
        return event

    def bounds(self) -> Tuple[Int, Optional[Int]]:
        var remaining = len(self._events[]) - self._index
        return (remaining, Optional(remaining))


# ===----------------------------------------------------------------------=== #
# Poller
# ===----------------------------------------------------------------------=== #


trait Poller(Deinitable, Movable):
    """Waits for descriptors to become readable or writable.

    A poller holds a set of registrations. Each has a descriptor, the
    directions to wait for, a mode, and a token that the poller reports in
    each `Event`. The poller stores only the descriptor's number and the
    token, never a pointer into the program's memory, so every operation is
    safe.

    `register` returns a `Registration` that borrows the descriptor,
    `modify` changes it, and `unregister` ends it. A descriptor has at most
    one registration per poller.

    Unregister a descriptor before closing it. The compiler checks this for
    a `Registration`, but not for a `DetachedRegistration`. On epoll, a copy
    of the descriptor from `dup` or `fork` keeps the file open, so its
    events keep arriving under the old token after the close.

    In a child process of `fork`, only destroy a poller made before the
    fork, and keep its registrations until `exec` or `exit`. On Linux the
    child shares the parent's epoll instance, so `unregister` would end the
    parent's registration. On macOS the child has no kqueue at all.

    Examples:

    ```mojo
    from std.io import BorrowedFileDescriptor
    from std.io._poll import Poller

    def wait_readable(
        mut poller: Some[Poller], socket: BorrowedFileDescriptor[_]
    ) raises:
        var events = poller.events()
        var registration = poller.register(
            socket, token=0, interest=.readable, mode=.oneshot
        )
        try:
            poller.wait_blocking(events)
        finally:
            poller.unregister(registration^)
    ```
    """

    comptime Events: PollEvents
    """The buffer that this poller's `wait_blocking` fills."""

    def __init__(out self) raises IOError:
        """Creates a poller.

        Raises:
            If the kernel can't create the poller, such as when the process
            has no free descriptors.
        """
        ...

    def events(self, *, capacity: Int = 256) raises IOError -> Self.Events:
        """Returns an empty buffer for this poller's `wait_blocking`.

        Args:
            capacity: The most events one `wait_blocking` call reports, 1
                through `max_capacity` (defaults to 256). The next call
                reports the rest.

        Returns:
            The buffer.

        Raises:
            `invalid_input` if `capacity` is out of range.
        """
        return Self.Events(capacity=capacity)

    def register[
        origin: ImmOrigin, //
    ](
        mut self,
        fd: BorrowedFileDescriptor[origin],
        *,
        token: UInt64,
        interest: Interest,
        mode: PollMode,
    ) raises IOError -> Registration[origin]:
        """Starts waiting for a descriptor.

        If it raises, the poller's registrations don't change.

        Parameters:
            origin: The origin of the descriptor, inferred from `fd`.

        Args:
            fd: The descriptor to wait for.
            token: The value each of its events carries.
            interest: The directions to wait for.
            mode: When to report, and whether to stay armed.

        Returns:
            The registration, for `modify` and `unregister`.

        Raises:
            `already_exists` if this poller already has a registration for
            `fd`; `unsupported` if the poller can't wait for this kind of
            descriptor; or another error from the kernel. Both pollers
            reject some devices, such as `/dev/null`, and epoll also rejects
            regular files and directories.
        """
        ...

    def modify(
        mut self,
        registration: Registration[_],
        *,
        token: UInt64,
        interest: Interest,
        mode: PollMode,
    ) raises IOError:
        """Replaces a registration's token, interest, and mode.

        Call it to rearm a `oneshot` registration. If the descriptor is
        already ready, the next `wait_blocking` call reports it.

        Args:
            registration: The descriptor's registration with this poller.
            token: The value each of its events carries.
            interest: The directions to wait for.
            mode: When to report, and whether to stay armed.

        Raises:
            `invalid_input` if `registration` belongs to another poller, and
            nothing changes. `not_found` if the registered file was closed
            while the registration was detached, and the registration was
            then attached to a new file with the same number; no wait starts
            on the new file. After any other error from the kernel, the
            registration's state is unspecified, so `unregister` it.
        """
        ...

    def unregister(mut self, var registration: Registration[_]):
        """Stops waiting for a descriptor and ends its registration.

        It doesn't raise, so a `finally` block or a destructor can call it.
        It aborts on a kernel error, which can't happen while the descriptor
        is open.

        Args:
            registration: The descriptor's registration with this poller.

        Preconditions:
            `registration` must belong to this poller.
        """
        ...

    def wait_blocking(mut self, mut events: Self.Events) raises IOError:
        """Blocks the calling thread until a registration is ready.

        Replaces the contents of `events` with up to its capacity of new
        events. It can return with no events when a signal interrupts the
        wait.

        Args:
            events: The buffer that receives the events.

        Raises:
            If the kernel reports an error.
        """
        ...

    def wait_blocking(
        mut self, mut events: Self.Events, *, timeout_ns: Int
    ) raises IOError:
        """Blocks the calling thread until a registration is ready or the
        timeout passes.

        Replaces the contents of `events` with up to its capacity of new
        events. A timeout of 0 or less polls without blocking, so a deadline
        that has already passed still polls once. It can return early with
        no events.

        Args:
            events: The buffer that receives the events.
            timeout_ns: The longest time to wait, in nanoseconds. epoll
                rounds it up to whole milliseconds.

        Raises:
            If the kernel reports an error.
        """
        ...
