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
"""A runtime that routes each worker to a child runtime by device hint.

:class:`HybridRuntime` routes each worker to a named child runtime by matching
the worker's ``deploy_hints``. For example, a ``"cpu"``-hinted worker deploys
into the ``"cpu"`` child, and a ``"gpu"``-hinted worker into the ``"gpu"``
child.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager

from max.experimental.cascade.core import Runtime, Worker, WorkerType


class HybridRuntime(Runtime):
    """Route each worker to a named child runtime by its ``deploy_hints``.

    ``deploy`` returns a proxy bound to the child runtime, so the per-call
    wire primitives (:meth:`call_method`, :meth:`get_result`,
    :meth:`stream_result`) run on the child and are never invoked on the
    router. They raise if called, so any misuse fails loudly.
    """

    def __init__(self, runtimes: Mapping[str, Runtime]) -> None:
        super().__init__()
        if not runtimes:
            raise ValueError(
                "HybridRuntime requires at least one child runtime"
            )
        self._runtimes = dict(runtimes)

    async def __aenter__(self) -> HybridRuntime:
        """Open each child runtime once; they close when this router closes."""
        await super().__aenter__()
        opened = {
            runtime: await self.enter_async_context(runtime)
            for runtime in dict.fromkeys(self._runtimes.values())
        }
        self._runtimes = {
            name: opened[runtime] for name, runtime in self._runtimes.items()
        }
        return self

    def _select(self, worker: Worker) -> str:
        """Pick the child runtime whose name is in the worker's hints."""
        for name in self._runtimes:
            if name in worker.deploy_hints:
                return name
        known = ", ".join(sorted(self._runtimes))
        raise ValueError(
            f"No worker pool for {type(worker).__name__} with deploy_hints "
            f"{worker.deploy_hints!r}. Configured pools: {known}"
        )

    async def deploy(self, worker: WorkerType) -> WorkerType:
        """Deploy the worker to the child runtime its hints select."""
        return await self._runtimes[self._select(worker)].deploy(worker)

    async def get_metrics(self) -> str:
        """Aggregate Prometheus text across all child runtimes."""
        parts = await asyncio.gather(
            *(runtime.get_metrics() for runtime in self._runtimes.values())
        )
        return "\n".join(part for part in parts if part)

    async def deploy_worker(self, worker: Worker) -> str:
        """Raises ``NotImplementedError``; use :meth:`deploy`."""
        raise NotImplementedError(
            "HybridRuntime deploys via deploy(), not deploy_worker()"
        )

    def call_method(
        self,
        worker_id: str,
        func: str,
        args: Sequence[object],
        kwargs: Mapping[str, object],
    ) -> AbstractAsyncContextManager[str]:
        """Raises ``NotImplementedError``; child proxies make calls."""
        raise NotImplementedError(
            "HybridRuntime routes calls through per-child proxies"
        )

    def get_result(self, resid: str) -> Awaitable[object]:
        """Raises ``NotImplementedError``; child proxies hold results."""
        raise NotImplementedError(
            "HybridRuntime routes calls through per-child proxies"
        )

    def stream_result(self, resid: str) -> AsyncIterator[object]:
        """Raises ``NotImplementedError``; child proxies hold results."""
        raise NotImplementedError(
            "HybridRuntime routes calls through per-child proxies"
        )
