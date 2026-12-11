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
"""Tests for device-hint routing in :class:`HybridRuntime`.

Recording stubs stand in for the child runtimes, so the tests stay fast and
launch no subprocesses.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from types import TracebackType

import pytest
from max.experimental.cascade import Runtime, Worker, worker_method
from max.experimental.cascade.deployment.routing import HybridRuntime


class _RecordingRuntime(Runtime):
    """Minimal runtime that records the workers deployed to it."""

    def __init__(self) -> None:
        super().__init__()
        self.deployed: list[Worker] = []

    async def deploy_worker(self, worker: Worker) -> str:
        self.deployed.append(worker)
        return f"{type(worker).__name__}-{len(self.deployed)}"

    def call_method(
        self,
        worker_id: str,
        func: str,
        args: Sequence[object],
        kwargs: Mapping[str, object],
    ) -> AbstractAsyncContextManager[str]:
        raise NotImplementedError

    def get_result(self, resid: str) -> Awaitable[object]:
        raise NotImplementedError

    def stream_result(self, resid: str) -> AsyncIterator[object]:
        raise NotImplementedError

    async def get_metrics(self) -> str:
        return ""


class _CpuWorker(Worker):
    def __init__(self) -> None:
        super().__init__(deploy_hints=["cpu"])

    @worker_method()
    async def noop(self) -> int:
        return 0


class _GpuWorker(Worker):
    def __init__(self) -> None:
        super().__init__(deploy_hints=["gpu"])

    @worker_method()
    async def noop(self) -> int:
        return 0


class _TpuWorker(Worker):
    def __init__(self) -> None:
        super().__init__(deploy_hints=["tpu"])

    @worker_method()
    async def noop(self) -> int:
        return 0


@pytest.mark.asyncio
async def test_hybrid_routes_by_deploy_hints() -> None:
    """Each worker deploys to the child runtime its hints select."""
    cpu_rt, gpu_rt = _RecordingRuntime(), _RecordingRuntime()
    async with HybridRuntime({"cpu": cpu_rt, "gpu": gpu_rt}) as hybrid:
        await hybrid.deploy(_CpuWorker())
        await hybrid.deploy(_GpuWorker())
    assert [type(w).__name__ for w in cpu_rt.deployed] == ["_CpuWorker"]
    assert [type(w).__name__ for w in gpu_rt.deployed] == ["_GpuWorker"]


@pytest.mark.asyncio
async def test_hybrid_rejects_unknown_hint() -> None:
    """A worker with no matching pool raises a clear error."""
    async with HybridRuntime({"cpu": _RecordingRuntime()}) as hybrid:
        with pytest.raises(ValueError, match="No worker pool"):
            await hybrid.deploy(_TpuWorker())


class _CountingRuntime(_RecordingRuntime):
    """Counts how many times it is opened and closed."""

    def __init__(self) -> None:
        super().__init__()
        self.opened = 0
        self.closed = 0

    async def __aenter__(self) -> _CountingRuntime:
        self.opened += 1
        await super().__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool | None:
        self.closed += 1
        return await super().__aexit__(exc_type, exc, tb)


@pytest.mark.asyncio
async def test_hybrid_opens_and_closes_a_shared_runtime_once() -> None:
    """A runtime used by two pools is opened and closed once and serves both."""
    shared = _CountingRuntime()
    async with HybridRuntime({"cpu": shared, "gpu": shared}) as hybrid:
        await hybrid.deploy(_CpuWorker())
        await hybrid.deploy(_GpuWorker())
        assert shared.closed == 0
    assert shared.opened == 1
    assert shared.closed == 1
    assert [type(w).__name__ for w in shared.deployed] == [
        "_CpuWorker",
        "_GpuWorker",
    ]
