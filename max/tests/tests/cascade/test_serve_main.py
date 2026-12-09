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
"""Tests for how ``serve_deployed`` sets up the worker context and server."""

from __future__ import annotations

import asyncio
import sys
import types

import pytest
from httpx import ASGITransport, AsyncClient
from max.experimental.cascade import LocalRuntime, Runtime, Worker
from max.experimental.cascade.deployment.context_config import ContextConfig
from max.experimental.cascade.deployment.routing import HybridRuntime
from max.experimental.cascade.interfaces.pipeline import CascadePipeline
from max.experimental.cascade.serve import main
from max.experimental.cascade.serve.cascade_fastapi import CascadeFastAPI
from max.pipelines.lib import PipelineArgs
from max.serve.config import Settings

_RUST_RUNTIME_MODULE = (
    "max.experimental.cascade.rust_runtime.local_rust_runtime"
)


class _Pipeline(CascadePipeline):
    model_name = "test-model"

    def __init__(self, hint: str) -> None:
        self.first = Worker(deploy_hints=[hint])
        self.second = Worker(deploy_hints=["cpu"])


class _Stop(Exception):
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hint", "pools"),
    [("rust", {"cpu", "gpu", "rust"}), ("gpu", {"cpu", "gpu"})],
)
async def test_serve_starts_rust_pool_for_rust_workers(
    monkeypatch: pytest.MonkeyPatch, hint: str, pools: set[str]
) -> None:
    stub = types.ModuleType(_RUST_RUNTIME_MODULE)
    monkeypatch.setattr(stub, "RustRuntime", LocalRuntime, raising=False)
    monkeypatch.setitem(sys.modules, _RUST_RUNTIME_MODULE, stub)
    runtimes: list[Runtime] = []

    async def build_pipeline(
        args: PipelineArgs,
        settings: object = None,
        mach_artifact: object = None,
    ) -> _Pipeline:
        return _Pipeline(hint)

    async def build_router(
        pipeline: _Pipeline,
        runtime: Runtime,
        emit: bool,
        settings: object = None,
    ) -> None:
        runtimes.append(runtime)
        raise _Stop

    monkeypatch.setattr(main, "build_pipeline", build_pipeline)
    monkeypatch.setattr(main, "build_router", build_router)
    with pytest.raises(_Stop):
        await main.serve_deployed(
            PipelineArgs(),
            Settings(),
            ContextConfig(),
        )

    (runtime,) = runtimes
    assert isinstance(runtime, HybridRuntime)
    assert set(runtime._runtimes) == pools


@pytest.mark.asyncio
async def test_serve_deployed_serves_settings_host_and_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cascade server binds what ``Settings`` resolved, not its own
    defaults, so ``MAX_SERVE_HOST`` / ``MAX_SERVE_PORT`` behave as on
    ``max serve``."""
    served: list[tuple[str, int]] = []
    middleware: list[tuple[object, dict[str, object]]] = []

    class _App:
        def include_router(self, router: object) -> None:
            pass

        def add_middleware(self, cls: object, **kwargs: object) -> None:
            middleware.append((cls, kwargs))

        async def serve(
            self, host: str, port: int, settings: object = None
        ) -> None:
            served.append((host, port))

    async def build_pipeline(
        args: PipelineArgs,
        settings: object = None,
        mach_artifact: object = None,
    ) -> _Pipeline:
        return _Pipeline("cpu")

    async def build_router(
        pipeline: _Pipeline,
        runtime: Runtime,
        emit: bool,
        settings: object = None,
    ) -> None:
        return None

    monkeypatch.setattr(main, "build_pipeline", build_pipeline)
    monkeypatch.setattr(main, "build_router", build_router)
    monkeypatch.setattr(main, "CascadeFastAPI", _App)
    monkeypatch.setattr(main, "configure_telemetry", lambda *a, **k: None)

    await main.serve_deployed(
        PipelineArgs(),
        Settings(
            host="127.0.0.1",
            port=9123,
            max_request_bytes=1024,
            request_body_timeout_s=7,
        ),
        ContextConfig(),
    )

    assert served == [("127.0.0.1", 9123)]
    # The standard server's request-body bounds, from the same settings.
    assert middleware == [
        (
            main.RequestBodySizeLimitMiddleware,
            {"max_bytes": 1024, "body_timeout_s": 7},
        )
    ]


class _ServeForever(CascadeFastAPI):
    """Serves until cancelled, and records the cancellation."""

    def __init__(self) -> None:
        super().__init__()
        self.cancelled = False

    async def serve(
        self, host: str, port: int, settings: Settings | None = None
    ) -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise


class _ServeOnce(CascadeFastAPI):
    """Returns at once, as uvicorn does on a clean shutdown."""

    async def serve(
        self, host: str, port: int, settings: Settings | None = None
    ) -> None:
        return None


@pytest.mark.asyncio
async def test_a_closed_worker_stops_the_server_with_a_failure() -> None:
    app = _ServeForever()
    closed = asyncio.Event()
    asyncio.get_running_loop().call_soon(closed.set)
    with pytest.raises(SystemExit) as exit_info:
        await main._serve_until_worker_exits(
            app,
            Settings(),
            [closed],
        )
    assert exit_info.value.code == 1
    assert app.cancelled


@pytest.mark.asyncio
async def test_a_server_that_stops_first_stops_the_worker_watch() -> None:
    closed = asyncio.Event()
    await asyncio.wait_for(
        main._serve_until_worker_exits(
            _ServeOnce(),
            Settings(),
            [closed],
        ),
        timeout=5,
    )
    assert not closed.is_set()


@pytest.mark.parametrize(
    ("method", "path", "status", "error_type"),
    [
        ("GET", "/no-such-route", 404, "not_found_error"),
        ("POST", "/health", 405, "invalid_request_error"),
    ],
)
@pytest.mark.asyncio
async def test_router_errors_use_the_openai_error_envelope(
    method: str, path: str, status: int, error_type: str
) -> None:
    app = CascadeFastAPI()

    @app.get("/health")
    async def health() -> str:
        return "OK"

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.request(method, path)
    assert response.status_code == status
    assert response.json()["error"]["type"] == error_type
