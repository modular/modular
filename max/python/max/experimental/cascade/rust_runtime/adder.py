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
"""Cascade :py:class:`Worker` interface for the Rust ``Adder`` worker.

Declares the method names and signatures Cascade introspects; the Rust
implementation does the actual work.
"""

from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator

from max.experimental.cascade.core import Worker, worker_method


class Adder(Worker):
    """Interface mirror of the registered Rust ``Adder`` worker."""

    def __getstate__(self) -> dict[str, object]:
        """Returns no constructor args; the Rust ``Adder`` takes none."""
        return {}

    def __setstate__(self, state: dict[str, object]) -> None:
        """Rebuilds from :py:meth:`__getstate__` so unpickling runs ``__init__``."""
        Adder.__init__(self)

    @worker_method()
    async def add(self, a: int, b: int) -> int:
        """Returns ``a + b``."""
        raise NotImplementedError("implemented by the Rust Adder worker")

    @worker_method()
    async def divide(self, a: int, b: int) -> float:
        """Returns ``a // b`` as a float, or an error when ``b`` is zero."""
        raise NotImplementedError("implemented by the Rust Adder worker")

    @worker_method()
    async def count(self, n: int) -> AsyncIterator[int]:
        """Yields ``0`` through ``n - 1``."""
        raise NotImplementedError("implemented by the Rust Adder worker")
        # yield marks this as an async generator so it dispatches as a stream
        yield 0

    @worker_method()
    async def echo_stream(
        self, values: AsyncIterable[int]
    ) -> AsyncIterator[int]:
        """Yields each input value as it arrives."""
        raise NotImplementedError("implemented by the Rust Adder worker")
        yield 0

    @worker_method()
    async def sum_stream(
        self, values: AsyncIterable[int]
    ) -> AsyncIterator[int]:
        """Yields the sum of the input values once the input ends."""
        raise NotImplementedError("implemented by the Rust Adder worker")
        yield 0

    @worker_method()
    async def stop(self) -> None:
        """Resolves the Rust worker's ``stopped`` future."""
        raise NotImplementedError("implemented by the Rust Adder worker")

    @worker_method()
    async def panic(self) -> int:
        """Panics in Rust, to exercise panic handling."""
        raise NotImplementedError("implemented by the Rust Adder worker")

    @worker_method()
    async def panic_stream(self) -> AsyncIterator[int]:
        """Yields 0, then panics in Rust, to exercise panic handling."""
        raise NotImplementedError("implemented by the Rust Adder worker")
        yield 0
