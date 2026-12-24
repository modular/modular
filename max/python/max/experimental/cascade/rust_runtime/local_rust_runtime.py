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
"""Cascade :py:class:`Runtime` backed by the in-process Rust runtime.

``RustRuntime`` implements the asyncio side of the interface (call
lifetimes, input pumps, waiting on handle fds) over the synchronous
:py:class:`RustRuntimeBinding`. Its calls return :py:class:`RustResult` /
:py:class:`RustResultIter`: the core :py:class:`Result` /
:py:class:`ResultIter` types, holding the rust handle they wait on.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Mapping,
    Sequence,
)
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
from max.experimental.cascade.core import Result, ResultIter, Runtime, Worker
from max.experimental.cascade.core.type_hints import CascadeValue
from max.experimental.cascade.rust_runtime import (
    local_rust_runtime_core as rust,
)
from max.support._taskgroups import CancelGroup, TaskGroup
from pydantic import BaseModel
from typing_extensions import TypeForm

logger = logging.getLogger(__name__)

T = TypeVar("T")

_PLAIN_VALUE_TYPES = (bytes, str, float, bool, int, dict, list, type(None))

# None before Python 3.11, which added a default object.__getstate__.
_OBJECT_GETSTATE = getattr(object, "__getstate__", None)


# Helper functions to bridge data types, file-descriptors, asyncio, etc


def _chunk_to_wire(chunk: object) -> CascadeValue:
    """Convert one streamed input chunk to a value the rust ResultIter accepts."""
    if isinstance(chunk, np.ndarray) and np.issubdtype(chunk.dtype, np.integer):
        return chunk
    if isinstance(chunk, np.ndarray):
        return chunk.tolist()
    if isinstance(chunk, BaseModel):
        return chunk.model_dump(mode="python")
    assert isinstance(chunk, _PLAIN_VALUE_TYPES), (
        f"unsupported stream chunk type: {type(chunk).__name__}"
    )
    return chunk


async def _await_readable(fd: int) -> None:
    """Park until ``fd`` is readable, then drain it.

    Each Result and ResultIter has its own fd, so a wakeup targets one waiter
    instead of broadcasting across every in-flight call.
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future[None] = loop.create_future()

    def on_ready() -> None:
        while True:
            try:
                os.read(fd, 8)
            except BlockingIOError:
                break
        loop.remove_reader(fd)
        if not future.done():
            future.set_result(None)

    loop.add_reader(fd, on_ready)
    try:
        await future
    finally:
        loop.remove_reader(fd)


async def _pump(source: AsyncIterable[object], sink: rust.ResultIter) -> None:
    """Feed ``source`` into ``sink`` until it ends or the consumer drops.

    Closes ``source`` on the way out so an early stop runs its cleanup
    here rather than at loop shutdown.
    """
    chunks = aiter(source)
    try:
        async for chunk in chunks:
            wire = _chunk_to_wire(chunk)
            while not sink.send_nowait(wire):
                await _await_readable(sink.fd)
    except BrokenPipeError:
        # The consumer reports its own failure on its output handle;
        # raising here would cancel the request with a less useful error.
        return
    finally:
        sink.close()
        if isinstance(chunks, AsyncGenerator):
            await chunks.aclose()


@dataclass(frozen=True, slots=True, kw_only=True)
class RustResult(Result[T]):
    """A :py:class:`Result` that waits on its rust handle's fd directly."""

    handle: rust.Result

    async def _resolve(self) -> T:
        if not self.handle.done():
            await _await_readable(self.handle.fd)
        return self._decode(self.handle.result())


@dataclass(frozen=True, slots=True, kw_only=True)
class RustResultIter(ResultIter[T]):
    """A :py:class:`ResultIter` that drains its rust handle directly."""

    handle: rust.ResultIter

    async def _resolve(self) -> AsyncIterator[T]:
        try:
            while True:
                values, closed = self.handle.try_recv_batch()
                for item in values:
                    yield self._decode(item)
                if closed:
                    return
                await _await_readable(self.handle.fd)
        finally:
            self.handle.drop_receiver()


class RustRuntime(Runtime):
    """Cascade runtime for Rust workers, over :py:class:`RustRuntimeBinding`.

    A :py:class:`RustResult` or :py:class:`RustResultIter` from this runtime
    passed to another of its calls is consumed in Rust without a Python
    await or pump. Rust handles are single-consumer: each result can be
    awaited, iterated, or passed on once.
    """

    def __init__(self, num_threads: int = 8) -> None:
        super().__init__()
        self._binding = rust.RustRuntimeBinding(num_threads)

    async def deploy_worker(self, worker: Worker) -> str:
        """Construct the Rust worker registered under ``type(worker).__name__``.

        The Rust constructor receives the worker's pickle state, e.g.
        ``{"model": "gemma-4"}`` for the tokenizer. The worker class must
        define ``__getstate__`` itself; the default (all instance
        attributes) would silently hand Rust whatever happens to be set.
        ``worker.open()`` is entered first, and ``deploy_timeout`` bounds the
        Rust constructor. Closing this runtime undeploys the worker. If the
        worker has a ``closed`` :py:class:`asyncio.Event`, it is set once the
        Rust worker stops serving.
        """
        getstate = getattr(type(worker), "__getstate__", None)
        if getstate is None or getstate is _OBJECT_GETSTATE:
            raise TypeError(
                f"{type(worker).__name__} must define __getstate__ returning"
                " its Rust constructor state to deploy on RustRuntime"
            )
        await self.enter_async_context(worker.open())
        state = getstate(worker)
        if not isinstance(state, dict):
            raise TypeError(
                f"{type(worker).__name__} state must be a dict to deploy on"
                f" RustRuntime, got {type(state).__name__}"
            )
        name = type(worker).__name__
        deploy, stop = self._binding.deploy_worker(
            name, state, worker.deploy_timeout
        )
        worker_id: RustResult[str] = RustResult(
            f"{name}.deploy", self, str, handle=deploy
        )
        deployed = await worker_id
        self.callback(self._binding.undeploy_worker, deployed)
        closed = getattr(worker, "closed", None)
        if isinstance(closed, asyncio.Event):
            stopped: RustResult[str] = RustResult(
                f"{name}.stopped", self, str, handle=stop
            )
            watch = asyncio.create_task(self._watch(deployed, stopped, closed))
            # Runs before the undeploy above, so undeploying never reads as
            # the worker stopping.
            self.callback(watch.cancel)
        logger.info("Deployed Rust worker %s as %s", name, deployed)
        return deployed

    async def _watch(
        self, worker_id: str, stopped: RustResult[str], closed: asyncio.Event
    ) -> None:
        """Set *closed* once the Rust worker reports it stopped serving."""
        try:
            reason = await stopped
        except RuntimeError as exc:
            # The watch itself failed, so the worker's state is unknown.
            reason = str(exc)
        logger.error("Rust worker %s stopped: %s", worker_id, reason)
        closed.set()

    @asynccontextmanager
    async def call_method(
        self,
        worker_id: str,
        func: str,
        args: Sequence[object],
        kwargs: Mapping[str, object],
    ) -> AsyncGenerator[str]:
        """Enqueue a call on the pool and yield its ``result_id``.

        Input pumps run in a group scoped to this context: they are
        cancelled when the call ends or fails to start, and a pump error
        fails the call instead of silently truncating the stream. On exit
        the call's rust handle is discarded if nobody took it, so an unused
        result releases its fd and an unread stream's producer stops.
        """
        async with CancelGroup() as pumps:
            wired_args = [self._to_wire(arg, pumps) for arg in args]
            wired_kwargs = {
                key: self._to_wire(value, pumps)
                for key, value in kwargs.items()
            }
            result_id = self._binding.call_method(
                worker_id, func, wired_args, wired_kwargs
            )
            try:
                yield result_id
            finally:
                self._binding.discard(result_id)

    def _to_wire(self, arg: object, pumps: TaskGroup) -> CascadeValue:
        """Convert a call arg into a rust ``CascadeValue``.

        A :py:class:`RustResult` / :py:class:`RustResultIter` from this
        runtime passes its rust handle, so rust consumes it directly (P2P).
        This must run before the AsyncIterable check, which would otherwise
        pump a ResultIter through Python. Other async iterables are fed into
        a new rust ResultIter, and other awaitables into a new rust Result,
        by a task in ``pumps``. Pydantic models dump to dict/list
        (``encode_chat``); delete that once we are on FlatBuffers.
        """
        if (
            isinstance(arg, (RustResult, RustResultIter))
            and arg.runtime is self
        ):
            return arg.handle
        if isinstance(arg, AsyncIterable):
            stream = rust.ResultIter()
            pumps.create_task(_pump(arg, stream))
            return stream
        if isinstance(arg, Awaitable):
            result = rust.Result()
            pumps.create_task(self._fill(arg, result, pumps))
            return result
        if isinstance(arg, BaseModel):
            return arg.model_dump(mode="python")
        if isinstance(arg, list) and arg and isinstance(arg[0], BaseModel):
            return [item.model_dump(mode="python") for item in arg]
        if not isinstance(arg, (np.ndarray, *_PLAIN_VALUE_TYPES)):
            raise TypeError(f"unsupported CascadeValue: {type(arg).__name__}")
        return arg

    async def _fill(
        self, source: Awaitable[object], sink: rust.Result, pumps: TaskGroup
    ) -> None:
        """Await ``source`` and send its value, or its error, into ``sink``.

        ``source`` is shielded: stopping this call must not cancel a result
        that its producer and other readers still own.
        """
        try:
            sink.send(self._to_wire(await asyncio.shield(source), pumps))
        except Exception as exc:
            sink.send(error=f"{type(exc).__name__}: {exc}")

    def make_result(
        self, result_id: str, type_hint: TypeForm[Any] | None
    ) -> RustResult[T]:
        """Take the call's rust handle and wrap it in a :py:class:`RustResult`."""
        return RustResult(
            result_id,
            self,
            type_hint,
            handle=self._binding.get_result(result_id),
        )

    def make_result_iter(
        self, result_id: str, type_hint: TypeForm[Any] | None
    ) -> RustResultIter[T]:
        """Take the call's rust handle and wrap it in a :py:class:`RustResultIter`."""
        return RustResultIter(
            result_id,
            self,
            type_hint,
            handle=self._binding.stream_result(result_id),
        )

    async def get_result(self, resid: str) -> CascadeValue:
        """Await a result by id, for callers that did not go through a proxy."""
        result: RustResult[CascadeValue] = self.make_result(resid, None)
        return await result

    async def stream_result(self, resid: str) -> AsyncIterator[CascadeValue]:
        """Iterate a result by id, for callers that did not go through a proxy."""
        stream: RustResultIter[CascadeValue] = self.make_result_iter(
            resid, None
        )
        async for item in stream:
            yield item

    async def get_metrics(self) -> str:
        """Return Prometheus exposition text for this runtime."""
        return ""
