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
"""Shared workers and fixtures for the `RustRuntime` tests."""

from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator

import pytest
import pytest_asyncio
from max.experimental.cascade import LocalRuntime, Worker, worker_method
from max.experimental.cascade.core.fd_limits import raise_nofile_soft_limit
from max.experimental.cascade.rust_runtime.adder import Adder
from max.experimental.cascade.rust_runtime.local_rust_runtime import RustRuntime


class PythonAdder(Worker):
    """Pure-Python mirror of the Rust ``Adder``, for the LocalRuntime case."""

    @worker_method()
    async def add(self, a: int, b: int) -> int:
        return a + b

    @worker_method()
    async def divide(self, a: int, b: int) -> float:
        return a / b

    @worker_method()
    async def count(self, n: int) -> AsyncIterator[int]:
        for i in range(n):
            yield i

    @worker_method()
    async def echo_stream(
        self, values: AsyncIterable[int]
    ) -> AsyncIterator[int]:
        async for value in values:
            yield value

    @worker_method()
    async def sum_stream(
        self, values: AsyncIterable[int]
    ) -> AsyncIterator[int]:
        total = 0
        async for value in values:
            total += value
        yield total


@pytest.fixture(autouse=True, scope="session")
def _raise_nofile_soft_limit() -> None:
    raise_nofile_soft_limit()


_BACKENDS = [(LocalRuntime, PythonAdder), (RustRuntime, Adder)]


@pytest_asyncio.fixture(params=_BACKENDS, ids=["local", "rust"])
async def adder(request: pytest.FixtureRequest) -> AsyncIterator[Adder]:
    """An ``Adder`` on each backend, for behavior the runtimes must share."""
    runtime_cls, worker_cls = request.param
    async with runtime_cls() as rt:
        yield await rt.deploy(worker_cls())


@pytest_asyncio.fixture
async def rust_runtime() -> AsyncIterator[RustRuntime]:
    async with RustRuntime() as rt:
        yield rt


@pytest_asyncio.fixture
async def rust_adder(rust_runtime: RustRuntime) -> Adder:
    """The Rust ``Adder`` on ``rust_runtime``, for RustRuntime-only behavior."""
    return await rust_runtime.deploy(Adder())
