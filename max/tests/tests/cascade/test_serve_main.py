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
import contextlib
import signal
import sys
import types
from collections.abc import AsyncIterable, AsyncIterator, Callable, Iterator
from types import SimpleNamespace
from typing import Literal

import pytest
from httpx import ASGITransport, AsyncClient
from max.experimental.cascade import LocalRuntime, Runtime, Worker
from max.experimental.cascade.deployment.routing import HybridRuntime
from max.experimental.cascade.interfaces.gen_ai import (
    GenAIChunk,
    GenAIInterface,
    GenAIRequest,
    Modality,
)
from max.experimental.cascade.interfaces.pipeline import CascadePipeline
from max.experimental.cascade.pipelines.legacy_serve import LegacyServePipeline
from max.experimental.cascade.serve import all_routes, main
from max.experimental.cascade.serve.all_routes import build_router
from max.experimental.cascade.serve.cascade_fastapi import CascadeFastAPI
from max.pipelines.lib import PipelineArgs
from max.pipelines.modeling.types import PipelineTask
from max.serve.api_server import configure_app, fastapi_app, health, version
from max.serve.config import MetricRecordingMethod, Settings
from max.serve.process_control import SubprocessExit
from max.serve.telemetry.metrics import METRICS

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
        engine: object = None,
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
        await main.serve_deployed(PipelineArgs(), Settings(), engine="python")

    (runtime,) = runtimes
    assert isinstance(runtime, HybridRuntime)
    assert set(runtime._runtimes) == pools
    # Every worker runs in this process: cpu and gpu share one runtime.
    assert isinstance(runtime._runtimes["cpu"], LocalRuntime)
    assert runtime._runtimes["gpu"] is runtime._runtimes["cpu"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("engine", "recording", "served"),
    [
        ("mach", MetricRecordingMethod.PROCESS, [(9124, "127.0.0.1")]),
        # The standard server mounts these metrics on its own port instead.
        ("mach", MetricRecordingMethod.ASYNCIO, []),
        # The model worker's telemetry process serves the port.
        ("python", MetricRecordingMethod.PROCESS, []),
    ],
)
async def test_mach_serves_the_metrics_port(
    monkeypatch: pytest.MonkeyPatch,
    engine: Literal["mach", "python"],
    recording: MetricRecordingMethod,
    served: list[tuple[int, str]],
) -> None:
    started: list[tuple[int, str]] = []

    async def build_pipeline(
        args: PipelineArgs,
        settings: object = None,
        mach_artifact: object = None,
        engine: object = None,
    ) -> _Pipeline:
        return _Pipeline("cpu")

    async def build_router(
        pipeline: _Pipeline,
        runtime: Runtime,
        emit: bool,
        settings: object = None,
    ) -> None:
        raise _Stop

    def start_http_server(port: int, addr: str) -> None:
        started.append((port, addr))

    monkeypatch.setattr(main, "build_pipeline", build_pipeline)
    monkeypatch.setattr(main, "build_router", build_router)
    monkeypatch.setattr(
        main.prometheus_client, "start_http_server", start_http_server
    )
    settings = Settings(
        host="127.0.0.1",
        metrics_port=9124,
        metric_recording=recording,
    )
    with pytest.raises(_Stop):
        await main.serve_deployed(PipelineArgs(), settings, engine=engine)

    assert started == served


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
        engine: object = None,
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

    await main.serve_deployed(
        PipelineArgs(),
        Settings(
            host="127.0.0.1",
            port=9123,
            max_request_bytes=1024,
            request_body_timeout_s=7,
        ),
        engine="python",
    )

    assert served == [("127.0.0.1", 9123)]
    # The standard server's request-body bounds, from the same settings.
    assert middleware == [
        (
            main.RequestBodySizeLimitMiddleware,
            {"max_bytes": 1024, "body_timeout_s": 7},
        )
    ]


@pytest.mark.asyncio
async def test_the_server_binds_only_after_the_pipeline_deploys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class _DeployingPipeline(_Pipeline):
        async def deploy(self, runtime: Runtime) -> None:
            await super().deploy(runtime)
            events.append("deploy")

    class _App:
        def include_router(self, router: object) -> None:
            pass

        def add_middleware(self, cls: object, **kwargs: object) -> None:
            pass

        async def serve(
            self, host: str, port: int, settings: object = None
        ) -> None:
            events.append("serve")

    async def build_pipeline(
        args: PipelineArgs,
        settings: object = None,
        mach_artifact: object = None,
        engine: object = None,
    ) -> _Pipeline:
        return _DeployingPipeline("cpu")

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

    await main.serve_deployed(PipelineArgs(), Settings(), engine="python")

    assert events == ["deploy", "serve"]


class _NoOutputPipeline(GenAIInterface):
    def supported_input_modalities(self) -> set[Modality]:
        return {Modality.TEXT}

    def supported_output_modalities(self) -> set[Modality]:
        return set()

    async def _generate_iterator(
        self, req: GenAIRequest
    ) -> AsyncIterable[GenAIChunk]:
        raise NotImplementedError


@pytest.mark.asyncio
async def test_health_answers_as_the_standard_server() -> None:
    app = CascadeFastAPI()
    async with LocalRuntime() as runtime:
        app.include_router(
            await build_router(
                _NoOutputPipeline(), runtime, settings=Settings()
            )
        )
    legacy = await health()
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        for path in ("/health", "/v1/health"):
            response = await client.get(path)
            assert response.status_code == legacy.status_code, path
            assert response.content == legacy.body, path
            assert "content-type" not in response.headers, path


@pytest.mark.asyncio
async def test_version_answers_as_the_standard_server() -> None:
    app = CascadeFastAPI()
    async with LocalRuntime() as runtime:
        app.include_router(
            await build_router(
                _NoOutputPipeline(), runtime, settings=Settings()
            )
        )
    legacy = version()
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/version")
    assert response.status_code == legacy.status_code
    assert response.content == legacy.body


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


def _legacy_pipeline() -> LegacyServePipeline:
    serving = SimpleNamespace(
        pipeline_config=SimpleNamespace(
            models=SimpleNamespace(model_name="legacy-model")
        ),
        task=PipelineTask.TEXT_GENERATION,
    )
    return LegacyServePipeline(serving)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def _port_is_free(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skips the real port check, so the tests never depend on which ports
    the host has free."""
    monkeypatch.setattr(main, "validate_port_is_free", lambda port: port)


@pytest.fixture
def restore_sigterm() -> Iterator[None]:
    """Restores the test process's SIGTERM handler, which serving replaces."""
    handler = signal.getsignal(signal.SIGTERM)
    yield
    signal.signal(signal.SIGTERM, handler)


def _serve_legacy_stubs(
    monkeypatch: pytest.MonkeyPatch,
    pipeline: LegacyServePipeline,
    serve_error: BaseException | None = None,
    on_serve: Callable[[], None] | None = None,
) -> tuple[list[str], list[object]]:
    """Stubs what the legacy branch calls.

    Returns:
        The calls in order, and the engine each ``build_pipeline`` got.
    """
    calls: list[str] = []
    engines: list[object] = []

    async def build_pipeline(
        args: PipelineArgs,
        settings: object = None,
        mach_artifact: object = None,
        engine: object = None,
    ) -> LegacyServePipeline:
        engines.append(engine)
        return pipeline

    async def build_router(*args: object, **kwargs: object) -> None:
        raise AssertionError("the legacy branch serves the standard routes")

    def configure_app(
        app: object, settings: object, serving: object, zmq_base: str
    ) -> None:
        assert serving is pipeline.serving_settings
        calls.append("configure_app")

    @contextlib.asynccontextmanager
    async def lifespan(
        app: object, settings: object, serving: object, zmq_base: str
    ) -> AsyncIterator[None]:
        assert serving is pipeline.serving_settings
        calls.append("lifespan enter")
        try:
            yield
        finally:
            calls.append("lifespan exit")

    class _App(_ServeOnce):
        async def serve(
            self, host: str, port: int, settings: Settings | None = None
        ) -> None:
            calls.append(f"serve {host}:{port}")
            if on_serve is not None:
                on_serve()
            if serve_error is not None:
                raise serve_error

    monkeypatch.setattr(main, "build_pipeline", build_pipeline)
    monkeypatch.setattr(main, "build_router", build_router)
    monkeypatch.setattr(main, "configure_app", configure_app)
    monkeypatch.setattr(main, "lifespan", lifespan)
    monkeypatch.setattr(main, "CascadeFastAPI", _App)
    return calls, engines


@pytest.mark.asyncio
@pytest.mark.usefixtures("restore_sigterm")
async def test_a_legacy_pipeline_serves_the_standard_routes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, engines = _serve_legacy_stubs(monkeypatch, _legacy_pipeline())
    await main.serve_deployed(
        PipelineArgs(),
        Settings(host="127.0.0.1", port=9124),
        engine="python",
    )
    assert calls == [
        "configure_app",
        "lifespan enter",
        "serve 127.0.0.1:9124",
        "lifespan exit",
    ]
    assert engines == ["python"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("restore_sigterm")
async def test_a_legacy_model_worker_crash_stops_the_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve_legacy_stubs(
        monkeypatch, _legacy_pipeline(), SubprocessExit("model worker")
    )
    with pytest.raises(SystemExit) as exited:
        await main.serve_deployed(PipelineArgs(), Settings(), engine="python")
    assert exited.value.code == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("restore_sigterm")
async def test_sigterm_tears_the_legacy_model_worker_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # uvicorn re-raises SIGTERM once serve() returns. Under the default
    # disposition that kills the process inside the lifespan, so its teardown
    # (the model worker) never runs; serving installs a handler that unwinds.
    def sigterm() -> None:
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler), "serving installs no SIGTERM handler"
        handler(signal.SIGTERM, None)

    calls, _ = _serve_legacy_stubs(
        monkeypatch, _legacy_pipeline(), on_serve=sigterm
    )
    with pytest.raises(SystemExit) as exited:
        await main.serve_deployed(PipelineArgs(), Settings(), engine="python")
    assert exited.value.code == 128 + signal.SIGTERM
    assert calls[-1] == "lifespan exit"


@pytest.mark.asyncio
async def test_the_legacy_app_answers_errors_as_the_standard_server() -> None:
    # Unstubbed: CascadeFastAPI installs its own error handlers, and
    # configure_app must leave the standard server's in their place.
    settings = Settings()
    standard = fastapi_app(settings, None)
    cascade = CascadeFastAPI()
    configure_app(cascade, settings, None, "ipc:///tmp/unused")
    assert cascade.exception_handlers == standard.exception_handlers
    paths = {getattr(route, "path", None) for route in standard.routes}
    assert {getattr(route, "path", None) for route in cascade.routes} == paths
    for method, path in (("GET", "/no-such-route"), ("POST", "/health")):
        answers = []
        for app in (standard, cascade):
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                response = await client.request(method, path)
            answers.append((response.status_code, response.json()))
        assert answers[0] == answers[1], (method, path)


@pytest.mark.asyncio
async def test_the_legacy_app_counts_each_request_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Both cascade's middleware and the standard server's count requests;
    # the composed app must record each one once.
    counted: list[tuple[int, str]] = []
    monkeypatch.setattr(
        METRICS,
        "request_count",
        lambda code, path: counted.append((code, path)),
    )
    app = main._legacy_app(Settings(), None, "ipc:///tmp/unused")

    async def completions() -> dict[str, str]:
        return {}

    app.add_api_route("/v1/chat/completions", completions, methods=["POST"])
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/v1/chat/completions")
    assert response.status_code == 200
    assert counted == [(200, "/v1/chat/completions")]


def test_a_legacy_pipeline_reports_its_task_modalities() -> None:
    pipeline = _legacy_pipeline()
    assert pipeline.model_name == "legacy-model"
    assert pipeline.supported_output_modalities() == {Modality.TEXT}


class _ModalityPipeline(GenAIInterface):
    def __init__(self, outputs: set[Modality], model_name: str = "m") -> None:
        self._outputs = outputs
        self.model_name = model_name

    def supported_input_modalities(self) -> set[Modality]:
        return {Modality.TEXT}

    def supported_output_modalities(self) -> set[Modality]:
        return set(self._outputs)

    async def _generate_iterator(
        self, req: GenAIRequest
    ) -> AsyncIterable[GenAIChunk]:
        raise NotImplementedError


async def _built_paths(
    pipeline: GenAIInterface,
    settings: Settings | None = None,
) -> set[str]:
    app = CascadeFastAPI()
    async with LocalRuntime() as runtime:
        app.include_router(
            await build_router(pipeline, runtime, settings=settings)
        )
    return set(app.openapi()["paths"])


@pytest.mark.parametrize("settings", [None, Settings()])
@pytest.mark.asyncio
async def test_build_router_mounts_image_routes_by_default(
    settings: Settings | None,
) -> None:
    paths = await _built_paths(
        _ModalityPipeline({Modality.IMAGE}), settings=settings
    )
    assert "/v1/responses" in paths
    assert "/v1/models" in paths
    assert "/v1/health" in paths
    assert "/v1/chat/completions" not in paths
    assert "/v1/completions" not in paths


@pytest.mark.asyncio
async def test_build_router_mounts_text_routes_by_default() -> None:
    paths = await _built_paths(
        _ModalityPipeline({Modality.TEXT}), settings=Settings()
    )
    assert "/v1/chat/completions" in paths
    assert "/v1/completions" in paths
    assert "/v1/models" in paths
    assert "/v1/responses" not in paths


@pytest.mark.asyncio
async def test_build_router_mounts_multimodal_routes_by_default() -> None:
    paths = await _built_paths(
        _ModalityPipeline({Modality.TEXT, Modality.IMAGE}),
        settings=Settings(),
    )
    assert "/v1/chat/completions" in paths
    assert "/v1/completions" in paths
    assert "/v1/responses" in paths


class _MachModel:
    """Stands in for the Mach model worker's proxy."""

    def __init__(self, exposition: str) -> None:
        self.exposition = exposition

    async def engine_metrics(self) -> str:
        return self.exposition


class _MachPipeline(_NoOutputPipeline):
    def __init__(self, exposition: str) -> None:
        self.model = _MachModel(exposition)


_FRONTEND_EXPOSITION = """\
# HELP max_itl_milliseconds The client's chunk gap.
# TYPE max_itl_milliseconds histogram
max_itl_milliseconds_count 1
"""

_ENGINE_EXPOSITION = """\
# HELP max_itl_milliseconds The engine's step gap.
# TYPE max_itl_milliseconds histogram
max_itl_milliseconds_count 99
# TYPE max_scheduler_num_requests_queued gauge
max_scheduler_num_requests_queued 3
"""


@pytest.mark.asyncio
async def test_metrics_add_the_engines_families_and_keep_the_frontends_copies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def urlopen(*args: object, **kwargs: object) -> None:
        raise AssertionError("the Mach path scrapes no metrics port")

    monkeypatch.setattr(all_routes.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(
        all_routes, "generate_latest", lambda: _FRONTEND_EXPOSITION.encode()
    )
    app = CascadeFastAPI()
    async with LocalRuntime() as runtime:
        app.include_router(
            await build_router(
                _MachPipeline(_ENGINE_EXPOSITION), runtime, settings=Settings()
            )
        )
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/metrics")

    assert response.status_code == 200
    assert response.text == (
        _FRONTEND_EXPOSITION
        + "# TYPE max_scheduler_num_requests_queued gauge\n"
        "max_scheduler_num_requests_queued 3\n"
    )


class _BrokenMachModel:
    async def engine_metrics(self) -> str:
        raise RuntimeError("the Mach engine installed no meter provider")


class _BrokenMachPipeline(_NoOutputPipeline):
    def __init__(self) -> None:
        self.model = _BrokenMachModel()


@pytest.mark.asyncio
async def test_metrics_fail_the_scrape_when_the_engine_cannot_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        all_routes, "generate_latest", lambda: _FRONTEND_EXPOSITION.encode()
    )
    app = CascadeFastAPI()
    async with LocalRuntime() as runtime:
        app.include_router(
            await build_router(
                _BrokenMachPipeline(), runtime, settings=Settings()
            )
        )
    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    ) as client:
        response = await client.get("/metrics")

    # A scrape without the engine's families reads as an idle engine, so the
    # scrape fails and Prometheus marks the target down.
    assert response.status_code == 500
