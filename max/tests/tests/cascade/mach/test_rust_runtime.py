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
"""Calls and results through the Cascade `RustRuntime`.

Tests taking the `adder` fixture run on both `LocalRuntime` and
`RustRuntime`, to pin down behavior the two share; the rest cover what only
`RustRuntime` does. Streams are in `test_rust_runtime_streams.py` and the
tokenizer worker in `test_rust_tokenizer.py`.
"""

from __future__ import annotations

import asyncio
import errno
import pickle
import resource
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from max.experimental.cascade import (
    LocalRuntime,
    Result,
    ResultIter,
    Worker,
    worker_method,
)
from max.experimental.cascade.core import InvalidRequestError
from max.experimental.cascade.core.pipeline_method import (
    _pipeline_method_scope,
)
from max.experimental.cascade.rust_runtime.adder import Adder
from max.experimental.cascade.rust_runtime.local_rust_runtime import (
    RustResult,
    RustResultIter,
    RustRuntime,
)
from max.experimental.cascade.workers.format_spec_parser import (
    FormatSpecParser,
)
from max.pipelines.sampling import ToolCallPolicy


@pytest.mark.asyncio
async def test_deploy_and_await_value(adder: Adder) -> None:
    """A proxied coroutine call returns the value the worker computed."""
    async with _pipeline_method_scope():
        handle = await adder.add(2, 3)
        assert isinstance(handle, Result)
        assert await handle == 5


@pytest.mark.asyncio
async def test_worker_error_propagates(adder: Adder) -> None:
    """A worker error surfaces as an exception on the awaited handle.

    LocalRuntime propagates the native ``ZeroDivisionError``; RustRuntime
    wraps it as a ``RuntimeError``.
    """
    async with _pipeline_method_scope():
        handle = await adder.divide(1, 0)
        with pytest.raises((ZeroDivisionError, RuntimeError), match="by zero"):
            await handle


@pytest.mark.asyncio
async def test_many_in_flight_calls_resolve_out_of_order(adder: Adder) -> None:
    """Each handle is bound to its own call, not to submission or completion
    order: 200 outstanding calls awaited in reverse all resolve correctly."""
    async with _pipeline_method_scope():
        handles = [await adder.add(i, i * i) for i in range(200)]
        collected = [await handle for handle in reversed(handles)]
    assert collected == [i + i * i for i in reversed(range(200))]


@pytest.mark.asyncio
async def test_gathered_calls_and_streams(adder: Adder) -> None:
    """Many calls and streams in flight at once all resolve correctly."""
    async with _pipeline_method_scope():
        handles = [await adder.add(i, i * i) for i in range(50)]
        streams = [await adder.count(n) for n in range(1, 9)]

        sums = await asyncio.gather(*handles)
        counts = []
        for stream in streams:
            counts.append([item async for item in stream])

    assert sums == [i + i * i for i in range(50)]
    assert counts == [list(range(n)) for n in range(1, 9)]


@pytest.mark.asyncio
async def test_results_are_core_results(rust_adder: Adder) -> None:
    """RustRuntime returns the core Result / ResultIter types, so callers use
    one interface whatever runtime backs them."""
    async with _pipeline_method_scope():
        added = await rust_adder.add(2, 3)
        counted = await rust_adder.count(2)
        assert isinstance(added, RustResult)
        assert isinstance(added, Result)
        assert isinstance(counted, RustResultIter)
        assert isinstance(counted, ResultIter)
        assert await added == 5
        assert [item async for item in counted] == [0, 1]


@pytest.mark.asyncio
async def test_wake_fd_exhaustion_raises_oserror(rust_adder: Adder) -> None:
    """A wake fd allocation failure surfaces as OSError, not a panic.

    Each in-flight call holds a wake fd. Dropping the fd limit below
    current usage makes the next allocation fail (EMFILE).
    """
    async with _pipeline_method_scope():
        before = await rust_adder.add(1, 1)
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (1, hard))
        try:
            with pytest.raises(OSError) as error:
                await rust_adder.add(2, 2)
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
        assert error.value.errno == errno.EMFILE
        assert "wake fd allocation failed" in str(error.value)
        assert await before == 2
        # The runtime must keep working once fds are available again.
        recovered = await rust_adder.add(3, 3)
        assert await recovered == 6


@pytest.mark.asyncio
async def test_results_chain_without_await(rust_adder: Adder) -> None:
    """Unawaited Results passed to a rust call are consumed in rust (P2P).

    Each result is single-consumer, so once passed on it cannot also be
    awaited from Python.
    """
    async with _pipeline_method_scope():
        left = await rust_adder.add(2, 3)
        right = await rust_adder.add(4, 5)
        total = await rust_adder.add(left, right)
        assert await total == 14
        with pytest.raises(RuntimeError, match="already taken"):
            await left


@pytest.mark.asyncio
async def test_call_takes_pending_python_awaitable(
    rust_runtime: RustRuntime,
) -> None:
    """The call starts before a Python awaitable arg resolves; Rust waits."""
    worker_id = await rust_runtime.deploy_worker(Adder())
    left: asyncio.Future[int] = asyncio.get_running_loop().create_future()
    async with rust_runtime.call_method(
        worker_id, "add", [left, 3], {}
    ) as resid:
        assert not left.done()
        left.set_result(2)
        assert await rust_runtime.get_result(resid) == 5


@pytest.mark.asyncio
async def test_failed_python_awaitable_fails_the_call(
    rust_runtime: RustRuntime,
) -> None:
    worker_id = await rust_runtime.deploy_worker(Adder())
    left: asyncio.Future[int] = asyncio.get_running_loop().create_future()
    async with rust_runtime.call_method(
        worker_id, "add", [left, 3], {}
    ) as resid:
        left.set_exception(ValueError("left broke"))
        with pytest.raises(RuntimeError, match="left broke"):
            await rust_runtime.get_result(resid)


@pytest.mark.asyncio
async def test_stopped_call_leaves_python_arg_running(
    rust_runtime: RustRuntime,
) -> None:
    """Stopping a call does not cancel a Python result it was waiting on."""
    worker_id = await rust_runtime.deploy_worker(Adder())
    left: asyncio.Future[int] = asyncio.get_running_loop().create_future()
    async with rust_runtime.call_method(worker_id, "add", [left, 3], {}):
        await asyncio.sleep(0)
    assert not left.cancelled()


class _LocalAdder(Worker):
    @worker_method()
    async def add(self, a: int, b: int) -> int:
        return a + b


@pytest.mark.asyncio
async def test_local_runtime_result_feeds_rust_call(rust_adder: Adder) -> None:
    async with LocalRuntime() as local_runtime, _pipeline_method_scope():
        local_adder = await local_runtime.deploy(_LocalAdder())
        left = await local_adder.add(1, 2)
        assert await (await rust_adder.add(left, 4)) == 7


@pytest.mark.asyncio
async def test_result_can_be_awaited_once(rust_adder: Adder) -> None:
    async with _pipeline_method_scope():
        added = await rust_adder.add(1, 2)
        assert await added == 3
        with pytest.raises(RuntimeError, match="already taken"):
            await added


@pytest.mark.asyncio
async def test_worker_panic_fails_the_call(rust_adder: Adder) -> None:
    """A panicking Rust method fails its call instead of hanging."""
    async with _pipeline_method_scope():
        handle = await rust_adder.panic()
        with pytest.raises(RuntimeError, match="panicked or was cancelled"):
            await asyncio.wait_for(handle, timeout=10)


@pytest.mark.asyncio
async def test_deployments_get_distinct_ids(rust_runtime: RustRuntime) -> None:
    first = await rust_runtime.deploy_worker(Adder())
    second = await rust_runtime.deploy_worker(Adder())
    assert first != second


@pytest.mark.asyncio
async def test_unknown_worker_type_raises(rust_runtime: RustRuntime) -> None:
    """Rust workers are found by class name; an unregistered name fails."""
    unregistered = type("NoSuchWorker", (Adder,), {})
    with pytest.raises(KeyError, match="unknown worker type"):
        await rust_runtime.deploy(unregistered())


@pytest.mark.asyncio
async def test_unknown_worker_id_raises(rust_runtime: RustRuntime) -> None:
    with pytest.raises(KeyError, match="unknown worker id"):
        async with rust_runtime.call_method("bogus-0", "add", [1, 2], {}):
            pass


@pytest.mark.asyncio
async def test_bad_args_propagate(rust_runtime: RustRuntime) -> None:
    """A rust method's argument check raises a refusal, not a failure."""
    worker_id = await rust_runtime.deploy_worker(Adder())
    async with rust_runtime.call_method(
        worker_id, "add", [1, 2, 3], {}
    ) as resid:
        with pytest.raises(InvalidRequestError, match="two int args") as info:
            await rust_runtime.get_result(resid)
    assert info.value.code is None
    assert info.value.param is None
    async with rust_runtime.call_method(worker_id, "count", ["x"], {}) as resid:
        with pytest.raises(InvalidRequestError, match="one int arg"):
            [item async for item in rust_runtime.stream_result(resid)]


@pytest.mark.asyncio
async def test_wrong_kind_lookup_leaves_result(
    rust_runtime: RustRuntime,
) -> None:
    """Reading a scalar result as a stream (or the reverse) raises without
    consuming it."""
    worker_id = await rust_runtime.deploy_worker(Adder())
    async with (
        rust_runtime.call_method(worker_id, "add", [1, 2], {}) as scalar_id,
        rust_runtime.call_method(worker_id, "count", [2], {}) as stream_id,
    ):
        with pytest.raises(KeyError, match="use get_result"):
            async for _ in rust_runtime.stream_result(scalar_id):
                pass
        with pytest.raises(KeyError, match="use stream_result"):
            await rust_runtime.get_result(stream_id)
        assert await rust_runtime.get_result(scalar_id) == 3
        assert [
            item async for item in rust_runtime.stream_result(stream_id)
        ] == [
            0,
            1,
        ]


@pytest.mark.asyncio
async def test_call_exit_discards_untaken_result(
    rust_runtime: RustRuntime,
) -> None:
    """A result nobody took is dropped when its call context exits."""
    worker_id = await rust_runtime.deploy_worker(Adder())
    async with rust_runtime.call_method(worker_id, "add", [1, 2], {}) as resid:
        pass
    with pytest.raises(KeyError, match="already taken"):
        await rust_runtime.get_result(resid)


def test_worker_interfaces_pickle_round_trip() -> None:
    """__setstate__ rebuilds through __init__, so pickling keeps fields the
    constructor-only state leaves out."""
    adder = pickle.loads(pickle.dumps(Adder()))
    assert adder.deploy_hints == []
    policy = ToolCallPolicy.FORCE_STRICT_TRUE_AND_REJECT_UNSUPPORTED
    response_policy = ToolCallPolicy.FORCE_STRICT_FALSE
    parser = FormatSpecParser(
        "some-org/some-llm", Path("/artifact"), policy, response_policy
    )
    assert parser.__getstate__() == {
        "model": "some-org/some-llm",
        "artifact_path": "/artifact",
        "tool_call_policy": "force_strict_true_and_reject_unsupported",
        "response_format_policy": "force_strict_false",
    }
    parser = pickle.loads(pickle.dumps(parser))
    assert (parser.model, parser.artifact) == (
        "some-org/some-llm",
        Path("/artifact"),
    )
    assert parser.tool_call_policy is policy
    assert parser.response_format_policy is response_policy
    assert parser.deploy_hints == ["rust"]
    unset = pickle.loads(
        pickle.dumps(FormatSpecParser("m", Path("/artifact"), None, None))
    )
    assert unset.__getstate__()["tool_call_policy"] is None
    assert unset.__getstate__()["response_format_policy"] is None


class _LifecycleAdder(Adder):
    """Records its lifecycle hooks; its state can delay the Rust constructor."""

    def __init__(
        self,
        construct_delay_s: float = 0.0,
        deploy_timeout: float | None = None,
    ) -> None:
        super().__init__(deploy_timeout=deploy_timeout)
        self.construct_delay_s = construct_delay_s
        self.events: list[str] = []

    @asynccontextmanager
    async def open(self) -> AsyncIterator[_LifecycleAdder]:
        self.events.append("open")
        try:
            yield self
        finally:
            self.events.append("close")

    def __getstate__(self) -> dict[str, object]:
        self.events.append("getstate")
        return {"construct_delay_s": self.construct_delay_s}


def _lifecycle_adder(
    construct_delay_s: float = 0.0, deploy_timeout: float | None = None
) -> _LifecycleAdder:
    """Builds a :class:`_LifecycleAdder` named for the Rust ``Adder``."""
    worker = type("Adder", (_LifecycleAdder,), {})(
        construct_delay_s, deploy_timeout
    )
    assert isinstance(worker, _LifecycleAdder)
    return worker


@pytest.mark.asyncio
async def test_deploy_opens_worker_before_reading_state() -> None:
    """The worker is opened before its state is read for the Rust
    constructor, and stays open until the runtime closes."""
    worker = _lifecycle_adder()
    async with RustRuntime() as runtime:
        adder = await runtime.deploy(worker)
        assert worker.events == ["open", "getstate"]
        async with _pipeline_method_scope():
            assert await (await adder.add(1, 2)) == 3
    assert worker.events == ["open", "getstate", "close"]


@pytest.mark.asyncio
async def test_deploy_timeout_bounds_construction(
    rust_runtime: RustRuntime,
) -> None:
    """The Rust constructor fails after the worker's ``deploy_timeout``."""
    worker = _lifecycle_adder(construct_delay_s=2.0, deploy_timeout=0.1)
    with pytest.raises(RuntimeError, match="timed out after 100ms"):
        await rust_runtime.deploy_worker(worker)


@pytest.mark.asyncio
async def test_deploy_timeout_is_in_seconds(rust_runtime: RustRuntime) -> None:
    """A constructor that finishes within ``deploy_timeout`` deploys."""
    worker = _lifecycle_adder(construct_delay_s=0.2, deploy_timeout=10.0)
    assert await rust_runtime.deploy_worker(worker)


@pytest.mark.asyncio
async def test_invalid_deploy_timeout_raises(rust_runtime: RustRuntime) -> None:
    with pytest.raises(ValueError, match="invalid deploy timeout"):
        await rust_runtime.deploy_worker(_lifecycle_adder(deploy_timeout=-1.0))


class _WatchedAdder(Adder):
    """An ``Adder`` whose ``closed`` event the runtime sets when it stops."""

    def __init__(self) -> None:
        super().__init__()
        self.closed = asyncio.Event()


def _watched_adder() -> _WatchedAdder:
    """Builds a :class:`_WatchedAdder` named for the Rust ``Adder``."""
    worker = type("Adder", (_WatchedAdder,), {})()
    assert isinstance(worker, _WatchedAdder)
    return worker


@pytest.mark.asyncio
async def test_a_stopped_worker_sets_its_closed_event(
    rust_runtime: RustRuntime,
) -> None:
    worker = _watched_adder()
    adder = await rust_runtime.deploy(worker)
    assert not worker.closed.is_set()
    async with _pipeline_method_scope():
        await (await adder.stop())
    await asyncio.wait_for(worker.closed.wait(), timeout=10)


@pytest.mark.asyncio
async def test_closing_the_runtime_undeploys_without_closing() -> None:
    worker = _watched_adder()
    async with RustRuntime() as runtime:
        worker_id = await runtime.deploy_worker(worker)
    with pytest.raises(KeyError, match="unknown worker id"):
        runtime._binding.call_method(worker_id, "add", [1, 2], {})
    await asyncio.sleep(0)
    assert not worker.closed.is_set()
