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

"""Classifies how a ``max serve`` run ended.

:func:`classify` maps the error that ended a run, and any stop signal the API
server got, to an :class:`Outcome` and, for a failure, a
:class:`FailureReason`. Both are fixed enums, so they carry no exception
text, paths or names.
"""

from __future__ import annotations

import asyncio
import enum
import errno
import signal
import sys
from collections.abc import Callable, Iterator

from huggingface_hub.errors import (
    HFValidationError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from max.serve._exceptions import OOMError
from max.serve.process_control import MODEL_WORKER_NAME, SubprocessExit

if sys.version_info < (3, 11):
    from exceptiongroup import BaseExceptionGroup


class Outcome(str, enum.Enum):
    """How a run ended."""

    SUCCESS = "success"
    """The server shut down on its own."""

    STOPPED = "stopped"
    """The user or the platform stopped the server with a signal."""

    FAILED = "failed"
    """An error ended the run."""


class FailureReason(str, enum.Enum):
    """Why a run failed, as far as the API server process can tell.

    The reasons are declared from most to least specific.
    """

    INVALID_ARGUMENTS = "invalid_arguments"
    PORT_IN_USE = "port_in_use"
    OUT_OF_MEMORY = "out_of_memory"
    MISSING_DEPENDENCY = "missing_dependency"
    MODEL_NOT_FOUND = "model_not_found"
    MODEL_DOWNLOAD_FAILED = "model_download_failed"
    MODEL_WORKER_CRASHED = "model_worker_crashed"
    MODEL_WORKER_KILLED = "model_worker_killed"
    MODEL_WORKER_FAILED = "model_worker_failed"
    OTHER_WORKER_FAILED = "other_worker_failed"
    OTHER = "other"


_REASON_ORDER = list(FailureReason)


def _causes(
    error: BaseException,
    expand: Callable[[BaseException], bool] = lambda _: True,
) -> Iterator[BaseException]:
    """Yields ``error`` and what lies beneath each error ``expand`` accepts.

    Beneath an error are its cause, its context and, for an exception group,
    its members.
    """
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        if not expand(current):
            continue
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        for linked in (current.__cause__, current.__context__):
            if linked is not None:
                pending.append(linked)


def _defined_in(error: BaseException, package: str) -> bool:
    """Returns whether ``error``'s class comes from ``package``."""
    return any(
        cls.__module__.split(".")[0] == package for cls in type(error).__mro__
    )


# GatedRepoError subclasses RepositoryNotFoundError, so it matches too.
_HUB_NOT_FOUND_ERRORS = (
    RepositoryNotFoundError,
    RevisionNotFoundError,
    HFValidationError,
)

_CRASH_SIGNALS = frozenset(
    {
        signal.SIGSEGV.value,
        signal.SIGABRT.value,
        signal.SIGBUS.value,
        signal.SIGFPE.value,
        signal.SIGILL.value,
    }
)


def _reason_of(error: BaseException) -> FailureReason | None:
    """Returns the failure reason that ``error`` alone points to, if any."""
    if isinstance(error, SubprocessExit):
        if error.process_name != MODEL_WORKER_NAME:
            return FailureReason.OTHER_WORKER_FAILED
        if error.exitcode is not None and -error.exitcode in _CRASH_SIGNALS:
            return FailureReason.MODEL_WORKER_CRASHED
        if error.exitcode is not None and error.exitcode < 0:
            return FailureReason.MODEL_WORKER_KILLED
        return FailureReason.MODEL_WORKER_FAILED
    if isinstance(error, (OOMError, MemoryError)):
        return FailureReason.OUT_OF_MEMORY
    if isinstance(error, ImportError):
        return FailureReason.MISSING_DEPENDENCY
    if isinstance(error, OSError) and error.errno == errno.EADDRINUSE:
        return FailureReason.PORT_IN_USE
    if isinstance(error, _HUB_NOT_FOUND_ERRORS):
        return FailureReason.MODEL_NOT_FOUND
    if _defined_in(error, "huggingface_hub"):
        return FailureReason.MODEL_DOWNLOAD_FAILED
    if _defined_in(error, "click"):
        return FailureReason.INVALID_ARGUMENTS
    return None


def _reason_for(
    error: BaseException, expected_exits: frozenset[int] = frozenset()
) -> FailureReason:
    """Returns one failure reason, choosing the most specific in the chain.

    Worker exits with a code in ``expected_exits`` are skipped: a stop signal
    explains them, so they are not why the run failed.
    """
    reasons = {
        reason
        for cause in _causes(error)
        if not (
            isinstance(cause, SubprocessExit)
            and cause.exitcode in expected_exits
        )
        and (reason := _reason_of(cause)) is not None
    }
    return min(reasons, key=_REASON_ORDER.index, default=FailureReason.OTHER)


_STOP_EXIT_CODES = frozenset(
    {128 + signal.SIGINT.value, 128 + signal.SIGTERM.value}
)


def _stop_signal_of(error: BaseException) -> int | None:
    """Returns the stop signal that ``error`` stands for, if any."""
    match error:
        case KeyboardInterrupt():
            return signal.SIGINT.value
        # The serve SIGTERM handler exits with 128 + the signal number.
        case SystemExit(code=int(code)) if code in _STOP_EXIT_CODES:
            return code - 128
    return None


def _is_wrapper(error: BaseException) -> bool:
    """Returns whether ``error`` only carries the exceptions beneath it."""
    if isinstance(error, (BaseExceptionGroup, asyncio.CancelledError)):
        return True
    # serve() re-raises a worker exit as ``SystemExit(1) from None``.
    return (
        isinstance(error, SystemExit)
        and error.code == 1
        and isinstance(error.__context__, SubprocessExit)
    )


def classify(
    error: BaseException | None, *, stop_signal: int | None = None
) -> tuple[Outcome, FailureReason | None]:
    """Maps how a run ended to an outcome and, for a failure, a reason.

    A signal sent to the whole process group also stops the workers, so the
    run can end with a worker's exit instead of the signal. A worker exit the
    stop signals do not explain, such as a crash during the shutdown drain,
    is a failure even when a stop exception unwinds on top of it. The newest
    exceptions decide: an error raised during shutdown, on top of a stop
    exception or a worker exit, is a failure. Older exceptions beneath a stop
    exception, such as one a signal interrupted, don't make the run a
    failure.

    Args:
        error: The error that ended the run, or ``None``.
        stop_signal: The stop signal the API server got, if any.

    Returns:
        The outcome, and the failure reason when the run failed.
    """
    if error is None or (
        isinstance(error, SystemExit) and error.code in (None, 0)
    ):
        # Shutdown can absorb the signal's exception, so a run that returns
        # normally after a stop signal still counts as stopped.
        if stop_signal is not None:
            return Outcome.STOPPED, None
        return Outcome.SUCCESS, None
    causes = list(_causes(error))
    signals = {
        signum
        for cause in causes
        if (signum := _stop_signal_of(cause)) is not None
    }
    if stop_signal is not None:
        signals.add(stop_signal)
    # Not 1: the serve workers catch KeyboardInterrupt, so a worker that
    # exits 1 raised an ordinary exception.
    expected = frozenset(
        exitcode for signum in signals for exitcode in (-signum, 128 + signum)
    )
    exits = [
        cause.exitcode for cause in causes if isinstance(cause, SubprocessExit)
    ]
    newest = [
        cause
        for cause in _causes(error, expand=_is_wrapper)
        if not _is_wrapper(cause)
    ]
    if (
        signals
        and all(exitcode in expected for exitcode in exits)
        and all(
            _stop_signal_of(cause) is not None
            or isinstance(cause, SubprocessExit)
            for cause in newest
        )
    ):
        return Outcome.STOPPED, None
    return Outcome.FAILED, _reason_for(error, expected)
