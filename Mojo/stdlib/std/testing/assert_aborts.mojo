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
"""Asserts that code aborts the process, without losing the rest of the test suite.

A hard abort (e.g. a failed `debug_assert`) kills the whole process, so it
can't be caught with `try`/`except`. This runs the code under test in a child
process and checks that the child crashed with the expected message. The child
is either `fork()`ed (fast, the default) or re-exec'd (slower, but safe when
the process holds state that doesn't survive a fork), mirroring GoogleTest's
"fast" and "threadsafe" death test styles.
"""

from std.ffi import _Global, c_int, c_pid_t, get_errno
from std.os import abort, remove
from std.os.env import getenv, setenv, unsetenv
from std.os.process import Process
from std.reflection import call_location, SourceLocation
from std.sys import argv, CompilationTarget
from std.sys._io import stderr, stdout
from std.sys._libc import (
    _exit,
    dup2,
    fork,
    prctl,
    rlimit,
    setrlimit,
    PR_SET_DUMPABLE,
    RLIMIT_CORE,
)
from std.sys.compile import sanitize_address
from std.tempfile import NamedTemporaryFile
from std.time import perf_counter, sleep

# Which visit (file:line:col#n) of a call site the re-exec'd child should run.
comptime _location_env = "__MOJO_TEST_EXPECT_ABORT_LOCATION_TARGET"
# Path the child's stdout/stderr get redirected to before running.
comptime _output_env = "__MOJO_TEST_EXPECT_ABORT_OUTPUT"
# How long to wait for the child to abort before killing it.
comptime _default_timeout = 60.0
# How often to check on the child while waiting for it. A fork()ed child
# often dies within a millisecond or two, so poll finely.
comptime _poll_interval = 0.001

# How many times this process has reached each call site.
comptime _Visits = _Global["assert_aborts_visits", _init_visits]


def _init_visits() -> Dict[String, Int]:
    return Dict[String, Int]()


def _next_visit(location: SourceLocation) raises -> String:
    """Returns the key for this process's next visit to `location`."""
    var visits = _Visits.get_or_create_ptr()
    var loc = String(location)
    var n = visits[].get(loc, 0)
    visits[][loc] = n + 1
    return String(t"{loc}#{n}")


@inline(.always)
def _assert_aborts[
    fast: Bool = True
](
    f: Some[def() raises],
    *,
    contains: Optional[String] = None,
    timeout: Float64 = _default_timeout,
) raises:
    """Asserts that calling `f` aborts the process.

    Runs `f` in a child process so the abort doesn't take down the rest of
    the suite. Passes if `f` aborts; if `contains` is given, also requires
    that substring to appear in the child's captured stdout/stderr.

    Example:

    ```mojo
    from std.os import abort
    from std.testing import assert_aborts, TestSuite

    def test_abort() raises:
        def trigger() raises {} -> None:
            abort("oh no!")

        assert_aborts(trigger, contains="oh no!")

    def main() raises:
        TestSuite.discover_tests[__functions_in_module()]().run()
    ```

    Parameters:
        fast: If true (the default), the child is `fork()`ed and runs `f`
            directly, which is cheap. If false, the child re-execs the whole
            test binary and runs up to this call, which is much slower but
            doesn't rely on process state surviving a fork. Use `fast=False`
            when the process may have started threads or a GPU driver before
            this call, even if `f` creates its own `DeviceContext`: a forked
            child can't use a driver that its parent initialized. These
            mirror GoogleTest's "fast" and "threadsafe" death test styles.

    Args:
        f: The closure to run. It is expected to abort the process.
        contains: A substring expected to appear in the aborting process's
            combined stdout and stderr. If omitted, only the abort itself
            is checked.
        timeout: How many seconds to wait for the child to abort before
            killing it and failing.

    Raises:
        If the child exits instead of aborting (for example, because `f`
        returns or raises), the child doesn't abort within `timeout`
        seconds, or (when `contains` is given) the captured output doesn't
        contain it.
    """
    # TODO: Get this to run under ASAN
    # Every fast=False _assert_aborts() call re-execs the whole test binary,
    # and under ASAN that re-exec is slow enough that a handful of calls can
    # push a test past its CI timeout. ASAN's deadly-signal handling also
    # changes how the child's abort is reported.
    comptime if sanitize_address:
        return

    comptime if fast:
        # We're a re-exec'd child scoped to some fast=False assertion
        # elsewhere in the suite: the top-level process already checked this
        # call, so don't re-check it on every re-run.
        if getenv(_location_env):
            return
        _fork_and_check(f, contains=contains, timeout=timeout)
    else:
        _assert_aborts_impl(
            f, contains=contains, timeout=timeout, location=call_location()
        )


@inline(.never)
def _assert_aborts_impl(
    f: Some[def() raises],
    *,
    contains: Optional[String],
    timeout: Float64,
    location: SourceLocation,
) raises:
    var target = getenv(_location_env)

    # A loop body is a single call site executed many times, so the location on
    # its own can't tell those executions apart and every child would re-run the
    # first one. Number the visits instead: the parent and the child run the
    # same code in the same order, so this process's Nth visit to a location is
    # the same assertion as the other process's Nth visit to it.
    var key = _next_visit(location)

    # We're the re-exec'd child for this exact visit, run it.
    if target == key:
        with open(getenv(_output_env), "w") as out_file:
            _run_child(f, out_file._get_raw_fd()._raw())

    # No target set: this is the original, top-level call.
    if not target:
        _spawn_and_check(key, contains, timeout)
        return

    # A different (sibling) visit, so we should skip.
    # The child spawned for that visit will check it.
    return


def _run_child(f: Some[def() raises], out_fd: c_int) -> Never:
    """Runs `f` in the child with its output sent to `out_fd`, and reports to
    the parent if `f` returns or raises instead of aborting.

    The child never returns into the test suite. It ends with `_exit`, not
    `exit`, so the atexit handlers and static destructors it shares with the
    parent don't run: they can crash (e.g. GPU driver teardown) and make a
    closure that didn't abort look like it did.
    """
    _ = dup2(out_fd, stdout._raw())
    _ = dup2(out_fd, stderr._raw())
    _disable_core_dumps()
    try:
        f()
        print("assert_aborts: the closure returned instead of aborting")
    except e:
        print(t"assert_aborts: the closure raised instead of aborting: {e}")
    _exit(0)


def _disable_core_dumps():
    """Keeps this process's expected death from writing a core dump.

    Dumping the core of a test binary built with full debug info can take
    seconds per child on CI filesystems, and the crash is intentional.
    """
    var limits = rlimit(rlim_cur=0, rlim_max=0)
    _ = setrlimit(RLIMIT_CORE, Pointer(to=limits))
    # Linux ignores RLIMIT_CORE when core_pattern pipes the dump to a
    # handler such as systemd-coredump or apport.
    comptime if CompilationTarget.is_linux():
        _ = prctl(PR_SET_DUMPABLE, 0)


def _make_output_file() raises -> String:
    """Creates an empty temp file to capture a child's output; returns its path.
    """
    with NamedTemporaryFile(mode="w", delete=False) as tmp:
        return tmp.name


def _fork_and_check(
    f: Some[def() raises],
    *,
    contains: Optional[String],
    timeout: Float64,
) raises:
    """Runs `f` in a `fork()`ed child, then checks how the child died."""
    var out_path = _make_output_file()

    var pid: c_pid_t
    # Open the capture file before forking, so that a failure raises here in
    # the parent and not in the child.
    with open(out_path, "w") as out_file:
        pid = fork()
        if pid == 0:
            _run_child(f, out_file._get_raw_fd()._raw())

    if pid < 0:
        var err = get_errno()
        remove(out_path)
        raise Error(t"assert_aborts: fork() failed with errno {err}")

    var child = Process(pid)
    _wait_and_check(child, out_path, contains=contains, timeout=timeout)


def _spawn_and_check(
    key: String, contains: Optional[String], timeout: Float64
) raises:
    """Re-execs this binary scoped to `key`, then checks how it died."""
    var self_argv = argv()
    if self_argv[0].endswith(".mojo"):
        raise Error(
            t"assert_aborts needs to re-run this test as a separate"
            t" process, but there's no compiled binary to re-run. It"
            t" looks like this was started with `mojo {self_argv[0]}`"
            t" directly. Build it first (`mojo build {self_argv[0]}`)"
            t" and run the result, or run it as its normal `mojo_test`"
            t" bazel target."
        )

    var out_path = _make_output_file()

    var rest = List[String]()
    for arg in self_argv[1:]:
        rest.append(String(arg))

    # `setenv` mutates our own environment, which `Process.run` snapshots
    # into the child at spawn time, so it can be restored right after.
    _ = setenv(_location_env, key)
    _ = setenv(_output_env, out_path)

    var child: Process
    try:
        child = Process.run(String(self_argv[0]), rest)
    finally:
        _ = unsetenv(_location_env)
        _ = unsetenv(_output_env)

    _wait_and_check(child, out_path, contains=contains, timeout=timeout)


def _wait_and_check(
    mut child: Process,
    out_path: String,
    *,
    contains: Optional[String],
    timeout: Float64,
) raises:
    """Waits for the child to die (killing it at `timeout`), then checks that
    it aborted and that its captured output matches `contains`."""
    var deadline = perf_counter() + timeout
    var status = child.poll()
    var timed_out = False
    while not status.has_exited():
        if perf_counter() >= deadline:
            _ = child.kill()
            status = child.wait()
            timed_out = True
            break
        sleep(_poll_interval)
        status = child.poll()

    var captured: String
    try:
        captured = open(out_path, "r").read()
        remove(out_path)
    except e:
        abort(
            t"The test framework failed to open/remove temp file '{out_path}'"
            t" used for assert_aborts.\nError: {e}"
        )

    if timed_out:
        raise Error(
            t"assert_aborts: expected the process to abort, but it was still"
            t" running after {timeout}s and was killed. The code under test"
            t" may be hanging rather than aborting.\nCaptured output:"
            t"\n{captured}"
        )
    if not status.term_signal:
        var note = contains.map(
            lambda (s: String) -> String: String(
                t' (expected substring: "{s}")'
            )
        ).or_else("")
        raise Error(
            t"assert_aborts: expected the process to abort, but it exited"
            t" normally{note}.\nCaptured output:\n{captured}"
        )
    if case .some(message) = contains:
        if message not in captured:
            raise Error(
                t"assert_aborts: the process aborted, but the captured output"
                t" did not contain the expected message.\nExpected substring:"
                t" '{message}'\nActual output:\n{captured}"
            )
