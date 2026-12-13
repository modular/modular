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
"""Tests how a ``max serve`` run's ending is classified."""

from __future__ import annotations

import asyncio
import errno
import signal
import sys

import click
import httpx
import pytest
from huggingface_hub.errors import (
    GatedRepoError,
    HFValidationError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from max.serve._exceptions import OOMError
from max.serve.process_control import MODEL_WORKER_NAME, SubprocessExit
from max.serve.telemetry._serve_run import FailureReason, Outcome, classify

if sys.version_info < (3, 11):
    from exceptiongroup import BaseExceptionGroup

_HUB_RESPONSE = httpx.Response(
    404, request=httpx.Request("GET", "https://huggingface.co")
)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (None, (Outcome.SUCCESS, None)),
        (SystemExit(0), (Outcome.SUCCESS, None)),
        (KeyboardInterrupt(), (Outcome.STOPPED, None)),
        (SystemExit(143), (Outcome.STOPPED, None)),
        (SystemExit(130), (Outcome.STOPPED, None)),
        (SystemExit(143.0), (Outcome.FAILED, FailureReason.OTHER)),
        (SystemExit([143]), (Outcome.FAILED, FailureReason.OTHER)),
        (
            click.UsageError("No model specified."),
            (Outcome.FAILED, FailureReason.INVALID_ARGUMENTS),
        ),
        (OOMError(), (Outcome.FAILED, FailureReason.OUT_OF_MEMORY)),
        (
            ModuleNotFoundError("torch"),
            (Outcome.FAILED, FailureReason.MISSING_DEPENDENCY),
        ),
        (
            SubprocessExit(-9, process_name=MODEL_WORKER_NAME),
            (Outcome.FAILED, FailureReason.MODEL_WORKER_KILLED),
        ),
        (
            SubprocessExit(-signal.SIGSEGV, process_name=MODEL_WORKER_NAME),
            (Outcome.FAILED, FailureReason.MODEL_WORKER_CRASHED),
        ),
        (
            SubprocessExit(-signal.SIGABRT, process_name=MODEL_WORKER_NAME),
            (Outcome.FAILED, FailureReason.MODEL_WORKER_CRASHED),
        ),
        (
            RepositoryNotFoundError("missing", response=_HUB_RESPONSE),
            (Outcome.FAILED, FailureReason.MODEL_NOT_FOUND),
        ),
        (
            GatedRepoError("gated", response=_HUB_RESPONSE),
            (Outcome.FAILED, FailureReason.MODEL_NOT_FOUND),
        ),
        (
            RevisionNotFoundError("missing", response=_HUB_RESPONSE),
            (Outcome.FAILED, FailureReason.MODEL_NOT_FOUND),
        ),
        (
            HFValidationError("bad repo id"),
            (Outcome.FAILED, FailureReason.MODEL_NOT_FOUND),
        ),
        (
            LocalEntryNotFoundError("offline"),
            (Outcome.FAILED, FailureReason.MODEL_DOWNLOAD_FAILED),
        ),
        (
            SubprocessExit(1, process_name=MODEL_WORKER_NAME),
            (Outcome.FAILED, FailureReason.MODEL_WORKER_FAILED),
        ),
        (
            SubprocessExit(17, process_name="Metrics Worker"),
            (Outcome.FAILED, FailureReason.OTHER_WORKER_FAILED),
        ),
        (RuntimeError("boom"), (Outcome.FAILED, FailureReason.OTHER)),
    ],
)
def test_classify(
    error: BaseException | None,
    expected: tuple[Outcome, FailureReason | None],
) -> None:
    assert classify(error) == expected


def _raised_from(error: BaseException, cause: BaseException) -> BaseException:
    try:
        raise error from cause
    except BaseException as raised:
        return raised


def test_classify_follows_causes() -> None:
    busy = OSError(errno.EADDRINUSE, "Address already in use")
    port_error = _raised_from(ValueError("port 8000 is in use"), busy)
    assert classify(port_error) == (Outcome.FAILED, FailureReason.PORT_IN_USE)


def test_classify_sees_through_suppressed_context() -> None:
    """``raise SystemExit(1) from None`` after a worker crash keeps its context."""
    try:
        try:
            raise SubprocessExit(-9, process_name=MODEL_WORKER_NAME)
        except SubprocessExit:
            raise SystemExit(1) from None
    except SystemExit as error:
        assert classify(error) == (
            Outcome.FAILED,
            FailureReason.MODEL_WORKER_KILLED,
        )


def _worker_exit(exitcode: int) -> SystemExit:
    """The error ``serve()`` raises when the model worker exits."""
    try:
        try:
            raise SubprocessExit(exitcode, process_name=MODEL_WORKER_NAME)
        except SubprocessExit:
            raise SystemExit(1) from None
    except SystemExit as error:
        return error


@pytest.mark.parametrize(
    ("stop_signal", "exitcode"),
    [
        (signal.SIGTERM, -signal.SIGTERM),
        (signal.SIGTERM, 128 + signal.SIGTERM),
    ],
)
def test_classify_reports_a_process_group_stop_as_stopped(
    stop_signal: int, exitcode: int
) -> None:
    """A stop sent to the whole process group also stops the worker."""
    error = _worker_exit(exitcode)
    assert classify(error, stop_signal=stop_signal) == (Outcome.STOPPED, None)


def test_classify_reports_a_crash_during_a_stop_as_failed() -> None:
    error = _worker_exit(-signal.SIGSEGV)
    assert classify(error, stop_signal=signal.SIGTERM) == (
        Outcome.FAILED,
        FailureReason.MODEL_WORKER_CRASHED,
    )


def test_classify_finds_a_stop_signal_in_the_chain() -> None:
    try:
        try:
            raise SystemExit(128 + signal.SIGTERM.value)
        except SystemExit as stop:
            raise SubprocessExit(-15, process_name=MODEL_WORKER_NAME) from stop
    except SubprocessExit as error:
        assert classify(error) == (Outcome.STOPPED, None)


def test_classify_reports_a_cancellation_after_a_stop_as_stopped() -> None:
    assert classify(asyncio.CancelledError(), stop_signal=signal.SIGTERM) == (
        Outcome.STOPPED,
        None,
    )


def test_classify_reports_a_shutdown_error_after_a_stop_as_failed() -> None:
    """A recorded signal explains worker exits, not other errors."""
    assert classify(RuntimeError("cleanup"), stop_signal=signal.SIGTERM) == (
        Outcome.FAILED,
        FailureReason.OTHER,
    )


def _stopped_after(stop: BaseException, exitcode: int) -> BaseException:
    """A stop exception raised while the worker exit ``exitcode`` unwinds."""
    try:
        try:
            raise _worker_exit(exitcode)
        except SystemExit:
            raise stop  # noqa: B904
    except BaseException as error:
        return error


@pytest.mark.parametrize(
    "stop", [SystemExit(128 + signal.SIGTERM.value), KeyboardInterrupt()]
)
@pytest.mark.parametrize("stop_signal", [None, signal.SIGTERM])
def test_classify_reports_a_crash_under_a_stop_as_failed(
    stop: BaseException, stop_signal: int | None
) -> None:
    error = _stopped_after(stop, -signal.SIGSEGV)
    assert classify(error, stop_signal=stop_signal) == (
        Outcome.FAILED,
        FailureReason.MODEL_WORKER_CRASHED,
    )


@pytest.mark.parametrize(
    ("stop", "exitcode"),
    [(SystemExit(128 + signal.SIGTERM.value), -signal.SIGTERM)],
)
def test_classify_reports_a_worker_the_stop_ended_as_stopped(
    stop: BaseException, exitcode: int
) -> None:
    error = _stopped_after(stop, exitcode)
    assert classify(error) == (Outcome.STOPPED, None)


def test_classify_reports_a_worker_error_after_ctrl_c_as_failed() -> None:
    """The workers catch KeyboardInterrupt, so exit code 1 is an error."""
    assert classify(_worker_exit(1), stop_signal=signal.SIGINT) == (
        Outcome.FAILED,
        FailureReason.MODEL_WORKER_FAILED,
    )


def _raised_during(
    cleanup: BaseException, first: BaseException
) -> BaseException:
    """``cleanup`` raised while ``first`` unwinds, as in a ``finally``."""
    try:
        try:
            raise first
        finally:
            raise cleanup
    except BaseException as error:
        return error


@pytest.mark.parametrize(
    ("first", "stop_signal"),
    [
        (SystemExit(128 + signal.SIGTERM.value), None),
        (SystemExit(128 + signal.SIGTERM.value), signal.SIGTERM),
        (SubprocessExit(-15, process_name=MODEL_WORKER_NAME), signal.SIGTERM),
    ],
)
def test_classify_reports_a_cleanup_error_after_a_stop_as_failed(
    first: BaseException, stop_signal: int | None
) -> None:
    error = _raised_during(RuntimeError("cleanup"), first)
    assert classify(error, stop_signal=stop_signal) == (
        Outcome.FAILED,
        FailureReason.OTHER,
    )


def test_classify_reports_a_group_with_a_cleanup_error_as_failed() -> None:
    group = BaseExceptionGroup(
        "shutdown",
        [
            SubprocessExit(-15, process_name=MODEL_WORKER_NAME),
            RuntimeError("cleanup"),
        ],
    )
    assert classify(group, stop_signal=signal.SIGTERM) == (
        Outcome.FAILED,
        FailureReason.OTHER,
    )


def test_classify_keeps_an_exit_raised_during_a_stop() -> None:
    """Only serve()'s ``SystemExit(1)`` around a worker exit is a wrapper."""
    error = _raised_during(
        SystemExit(2), SystemExit(128 + signal.SIGTERM.value)
    )
    assert classify(error, stop_signal=signal.SIGTERM) == (
        Outcome.FAILED,
        FailureReason.OTHER,
    )


def test_classify_ignores_an_error_the_stop_interrupted() -> None:
    """A signal that lands in an ``except`` block keeps that error as context."""
    try:
        try:
            raise ImportError("optional dependency")
        except ImportError:
            raise KeyboardInterrupt  # noqa: B904
    except KeyboardInterrupt as error:
        assert classify(error) == (Outcome.STOPPED, None)


@pytest.mark.parametrize("error", [None, SystemExit(0)])
def test_classify_reports_a_clean_return_after_a_stop_as_stopped(
    error: BaseException | None,
) -> None:
    assert classify(error, stop_signal=signal.SIGINT) == (
        Outcome.STOPPED,
        None,
    )


def test_classify_looks_inside_exception_groups() -> None:
    group = BaseExceptionGroup(
        "worker died before ready",
        [
            RuntimeError("failed to become ready"),
            SubprocessExit(1, process_name=MODEL_WORKER_NAME),
        ],
    )
    assert classify(group) == (
        Outcome.FAILED,
        FailureReason.MODEL_WORKER_FAILED,
    )


def test_classify_follows_causes_inside_exception_groups() -> None:
    in_use = OSError(errno.EADDRINUSE, "Address already in use")
    group = BaseExceptionGroup(
        "startup failed", [_raised_from(RuntimeError("bind failed"), in_use)]
    )
    assert classify(group) == (Outcome.FAILED, FailureReason.PORT_IN_USE)
