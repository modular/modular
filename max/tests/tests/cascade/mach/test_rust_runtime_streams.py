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
"""Streams through the Cascade `RustRuntime`: stream results, input streams
pumped from Python, and rust-to-rust (P2P) streams.

Tests taking the `adder` fixture run on both `LocalRuntime` and
`RustRuntime`; the rest cover what only `RustRuntime` does.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator

import pytest
from max.experimental.cascade.core.pipeline_method import (
    _pipeline_method_scope,
)
from max.experimental.cascade.rust_runtime.adder import Adder
from max.experimental.cascade.rust_runtime.local_rust_runtime import (
    RustResultIter,
    RustRuntime,
)


async def _endless(closed: asyncio.Event | None = None) -> AsyncIterator[int]:
    i = 0
    try:
        while True:
            yield i
            i += 1
    finally:
        if closed is not None:
            closed.set()


async def _fails_after(n: int) -> AsyncIterator[int]:
    for i in range(n):
        yield i
    raise ValueError("source broke")


@pytest.mark.asyncio
async def test_streaming_result(adder: Adder) -> None:
    """A proxied async-gen call streams the worker's items in order."""
    async with _pipeline_method_scope():
        stream = await adder.count(3)
        items = [item async for item in stream]
        assert items == [0, 1, 2]


@pytest.mark.asyncio
async def test_interleaved_streams_stay_independent(adder: Adder) -> None:
    """Several live streams pulled round-robin each keep their own items."""
    async with _pipeline_method_scope():
        streams = [aiter(await adder.count(5)) for _ in range(8)]
        items: list[list[int]] = [[] for _ in streams]
        active = set(range(len(streams)))
        while active:
            for i in sorted(active):
                try:
                    items[i].append(await anext(streams[i]))
                except StopAsyncIteration:
                    active.discard(i)
    assert items == [list(range(5))] * 8


@pytest.mark.asyncio
async def test_echo_stream_from_count(adder: Adder) -> None:
    """A streamed count can be passed as the input to echo_stream.

    On RustRuntime this is ResultIter-to-ResultIter with no Python pump; on
    LocalRuntime the ResultIter is just another async iterable.
    """
    async with _pipeline_method_scope():
        counted = await adder.count(4)
        echoed = await adder.echo_stream(counted)
        items = [item async for item in echoed]
    assert items == [0, 1, 2, 3]


@pytest.mark.asyncio
async def test_sum_stream_from_count(adder: Adder) -> None:
    """Reducing a count stream yields a single total."""
    async with _pipeline_method_scope():
        counted = await adder.count(5)
        summed = await adder.sum_stream(counted)
        items = [item async for item in summed]
    assert items == [10]


@pytest.mark.asyncio
async def test_count_from_pending_result(adder: Adder) -> None:
    """An unawaited Result can be the scalar input to a streaming call."""
    async with _pipeline_method_scope():
        n = await adder.add(1, 2)
        counted = await adder.count(n)
        items = [item async for item in counted]
    assert items == [0, 1, 2]


@pytest.mark.asyncio
async def test_input_source_error_fails_call(adder: Adder) -> None:
    """A failing input source fails the call rather than truncating it."""
    with pytest.raises(ValueError, match="source broke"):
        async with _pipeline_method_scope():
            echoed = await adder.echo_stream(_fails_after(2))
            async for _ in echoed:
                pass


@pytest.mark.asyncio
async def test_stream_chain_starts_no_pump(rust_adder: Adder) -> None:
    """Chaining rust streams starts no Python task between the two calls."""
    async with _pipeline_method_scope():
        counted = await rust_adder.count(3)
        assert isinstance(counted, RustResultIter)
        tasks_before = asyncio.all_tasks()
        echoed = await rust_adder.echo_stream(counted)
        assert asyncio.all_tasks() == tasks_before
        items = [item async for item in echoed]
    assert items == [0, 1, 2]


@pytest.mark.asyncio
async def test_stream_panic_fails_after_earlier_items(
    rust_adder: Adder,
) -> None:
    """A stream that panics delivers its earlier items, then fails."""
    items: list[int] = []
    async with _pipeline_method_scope():
        stream = await rust_adder.panic_stream()

        async def drain() -> None:
            async for item in stream:
                items.append(item)

        with pytest.raises(RuntimeError, match="panicked or was cancelled"):
            await asyncio.wait_for(drain(), timeout=10)
    assert items == [0]


@pytest.mark.asyncio
async def test_panicking_input_stream_fails_the_consumer(
    rust_adder: Adder,
) -> None:
    """A P2P input whose producer panics fails the call consuming it, after
    the items it did produce."""
    items: list[int] = []
    async with _pipeline_method_scope():
        echoed = await rust_adder.echo_stream(await rust_adder.panic_stream())

        async def drain() -> None:
            async for item in echoed:
                items.append(item)

        with pytest.raises(RuntimeError, match="before finishing"):
            await asyncio.wait_for(drain(), timeout=10)
    assert items == [0]


@pytest.mark.asyncio
async def test_scalar_call_rejects_input_stream(
    rust_runtime: RustRuntime,
) -> None:
    worker_id = await rust_runtime.deploy_worker(Adder())
    with pytest.raises(TypeError, match="only valid for streaming-input"):
        async with rust_runtime.call_method(
            worker_id, "add", [1, _endless()], {}
        ):
            pass


@pytest.mark.asyncio
async def test_failed_call_cancels_input_pump(
    rust_runtime: RustRuntime,
) -> None:
    """A call rust rejects up front leaves no pump task behind."""
    tasks_before = asyncio.all_tasks()
    with pytest.raises(KeyError):
        async with rust_runtime.call_method(
            "bogus-0", "echo_stream", [_endless()], {}
        ):
            pass
    assert asyncio.all_tasks() == tasks_before


@pytest.mark.asyncio
async def test_worker_error_not_masked_by_input_pump(
    rust_runtime: RustRuntime,
) -> None:
    """A worker that rejects its args drops its input end; the pump must
    stop quietly so the worker's error is the one the caller sees, and
    close its source."""
    source_closed = asyncio.Event()
    worker_id = await rust_runtime.deploy_worker(Adder())
    async with rust_runtime.call_method(
        worker_id, "echo_stream", [_endless(source_closed), 1], {}
    ) as resid:
        stream = rust_runtime.stream_result(resid)
        # Block rather than await so the worker drops its input end
        # before the pump makes its first send.
        time.sleep(0.05)
        with pytest.raises(RuntimeError, match="only a ResultIter"):
            async for _ in stream:
                pass
        await asyncio.sleep(0)
    assert source_closed.is_set()


@pytest.mark.asyncio
async def test_discarded_stream_stops_a_worker_waiting_for_its_first_item(
    rust_runtime: RustRuntime,
) -> None:
    """A stream discarded before its first item drops the worker's stream
    instead of waiting for an item to fail to send."""
    worker_id = await rust_runtime.deploy_worker(Adder())

    async def until_waiting(count: int) -> None:
        while True:
            async with rust_runtime.call_method(
                worker_id, "waiting", [], {}
            ) as resid:
                if await rust_runtime.get_result(resid) == count:
                    return
            await asyncio.sleep(0.01)

    async with rust_runtime.call_method(worker_id, "wait", [], {}):
        await asyncio.wait_for(until_waiting(1), timeout=10)
    await asyncio.wait_for(until_waiting(0), timeout=10)
