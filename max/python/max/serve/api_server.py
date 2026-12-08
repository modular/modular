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

"""MAX serving in Python prototype. Main API server thing."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import socket
import tempfile
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    asynccontextmanager,
)
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from max.pipelines.context import BaseContext
from max.pipelines.lib import (
    PIPELINE_REGISTRY,
    MemoryPlan,
    PipelineArgs,
    PipelineConfig,
)
from max.pipelines.logging_utils import log_basic_config, log_pipeline_info
from max.pipelines.modeling.types import (
    PipelineOutput,
    PipelinesFactory,
    PipelineTask,
    PipelineTokenizer,
)
from max.profiler import Tracer
from max.serve._body_size_limit import RequestBodySizeLimitMiddleware
from max.serve._error_envelope import openai_error_body
from max.serve.config import APIType, MetricRecordingMethod, Settings
from max.serve.media import GeneratedMediaStore
from max.serve.pipelines.echo_gen import EchoTokenGenerator
from max.serve.pipelines.eplb_stats_rpc import (
    EplbStatsFrontend,
    EplbStatsResetFrontend,
)
from max.serve.pipelines.general_handler import GeneralPipelineHandler
from max.serve.pipelines.llm import TokenGeneratorPipeline
from max.serve.pipelines.model_worker import start_model_worker
from max.serve.pipelines.reset_prefix_cache import ResetPrefixCacheFrontend
from max.serve.pipelines.telemetry_worker import start_telemetry_consumer
from max.serve.process_control import SubprocessExit
from max.serve.recordreplay.jsonl import JSONLFileRecorder
from max.serve.recordreplay.middleware import RecorderMiddleware
from max.serve.request import register_request
from max.serve.router import (
    _decisions_routes,
    _systemone_routes,
    kserve_routes,
    openai_routes,
    openresponses_routes,
    sagemaker_routes,
)
from max.serve.router._decision_format import detect_decision_format
from max.serve.router._image_resolution import fetch_media_data_uri
from max.serve.telemetry.common import (
    _telemetry_disabled,
    send_telemetry_log,
)
from max.serve.telemetry.metrics import METRICS, MetricClient
from max.serve.telemetry.ttft_join import announce_enabled
from max.serve.worker_interface import RequestQueueFull
from max.serve.worker_interface._zmq_queue import generate_zmq_ipc_path
from max.serve.worker_interface.lora_queue import LoRAQueue
from max.serve.worker_interface.zmq_interface import ZmqModelWorkerInterface
from sse_starlette.sse import unpatch_uvicorn_signal_handler
from starlette.exceptions import HTTPException as StarletteHTTPException
from uvicorn import Config

# /v1/decisions and /v1/systemone are OpenAI-style extensions served beside
# /v1/chat/*.
ROUTES = {
    APIType.KSERVE: (kserve_routes,),
    APIType.OPENAI: (openai_routes, _decisions_routes, _systemone_routes),
    APIType.SAGEMAKER: (sagemaker_routes,),
    APIType.OPENRESPONSES: (openresponses_routes,),
}

logger = logging.getLogger("max.serve")


def validate_port_is_free(port: int) -> int:
    """Returns the port after confirming it can be bound."""
    # check if port is already in use
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("", port))
            return port
        except OSError as e:
            raise ValueError(
                f"The network port {port} is already in use"
            ) from e


@dataclass(frozen=True)
class ServingTokenGeneratorSettings:
    """Settings that a serving token generator is built from."""

    # Pipeline config
    model_factory: PipelinesFactory  # type: ignore
    pipeline_config: PipelineConfig
    tokenizer: PipelineTokenizer[Any, Any, Any]
    task: PipelineTask = PipelineTask.TEXT_GENERATION
    reasoning_parser_name: str | None = None
    temperature: float | None = None
    thinking_temperature: float | None = None
    memory_plan: MemoryPlan | None = None
    """Memory plan the pipeline was sized against; ``None`` only for test
    servers built without one (e.g. echo pipelines)."""


def build_serving_settings(
    pipeline_args: PipelineArgs,
) -> ServingTokenGeneratorSettings:
    """Resolves *pipeline_args* into the model this host serves.

    Loads the tokenizer and plans memory through the registry, as
    ``max serve`` does before it starts the model worker. Cascade calls this
    too when it serves a model on the MAX model worker.

    Args:
        pipeline_args: The arguments ``max serve`` resolved.

    Returns:
        The settings :func:`fastapi_app` and :func:`lifespan` serve from.
    """
    # Register custom architectures before any architecture-name lookup. Both
    # retrieve_pipeline_task and retrieve_factory below resolve by name; a custom
    # arch that overrides a built-in must be imported first, or the stale lazy
    # built-in entry is materialized instead (and may fail to import).
    PIPELINE_REGISTRY._import_custom_architectures(
        pipeline_args.runtime.custom_architectures
    )

    # Auto-detect pipeline task from the model architecture if not explicitly set.
    if pipeline_args.task == PipelineTask.UNDEFINED:
        arch_name = pipeline_args.main_architecture_name
        pipeline_args = pipeline_args.model_copy(
            update={"task": PIPELINE_REGISTRY.retrieve_pipeline_task(arch_name)}
        )
        logger.info(
            f"Auto-detected pipeline task: {pipeline_args.task.value} "
            f"(model architecture: {arch_name})"
        )

    override_architecture: str | None = None

    # Load tokenizer and pipeline from PIPELINE_REGISTRY.
    pipeline_config = PipelineConfig.from_args(pipeline_args)
    PIPELINE_REGISTRY.refuse_mach_only(pipeline_config)
    retrieved = PIPELINE_REGISTRY.retrieve_factory(
        pipeline_config,
        task=pipeline_args.task,
        override_architecture=override_architecture,
    )
    tokenizer = retrieved.tokenizer
    pipeline_factory = retrieved.factory
    memory_plan = retrieved.memory_plan
    log_basic_config(pipeline_config, memory_plan=memory_plan)
    log_pipeline_info(pipeline_config, memory_plan=memory_plan)

    # Dummy model is for diagnostics and overhead benchmarking
    if os.getenv("MAX_SERVE_DUMMY_MODEL"):
        assert pipeline_config.task == PipelineTask.TEXT_GENERATION, (
            "dummy model only implemented for text gen models"
        )
        logger.warning("Replacing pipeline model with dummy model!")
        pipeline_factory = EchoTokenGenerator

    return ServingTokenGeneratorSettings(
        model_factory=pipeline_factory,
        pipeline_config=pipeline_config,
        tokenizer=tokenizer,
        task=pipeline_config.task,
        reasoning_parser_name=pipeline_config.runtime.reasoning_parser,
        temperature=pipeline_config.runtime.temperature,
        thinking_temperature=pipeline_config.runtime.thinking_temperature,
        memory_plan=memory_plan,
    )


@asynccontextmanager
async def lifespan(
    app: FastAPI,
    settings: Settings,
    serving_settings: ServingTokenGeneratorSettings | None,
    zmq_endpoint_base: str,
) -> AsyncGenerator[None]:
    """Runs the app's startup and shutdown work.

    ``serving_settings`` describes the model this host serves. It is ``None``
    when the caller supplies routes without a local model worker or pipeline.
    """
    try:
        if serving_settings is not None and not _telemetry_disabled(settings):
            send_telemetry_log(
                serving_settings.pipeline_config.models.model_name
            )
    except Exception as e:
        logger.warning("Failed to send telemetry log: %s", e)

    if settings.offline_inference:
        raise ValueError(
            "It is not valid to start the API Server if the server is in offline inference mode"
        )

    logger.info("Starting server...")
    announce_enabled()

    async with AsyncExitStack() as exit_stack:
        media_root = Path(
            exit_stack.enter_context(
                tempfile.TemporaryDirectory(prefix="max_serve_media_")
            )
        )
        app.state.media_store = GeneratedMediaStore(
            media_root,
            max_storage_bytes=(
                settings.generated_media_storage_mb * 1024 * 1024
            ),
        )

        # start telemetry worker and configure Metrics to use it

        metric_client = await exit_stack.enter_async_context(
            start_telemetry_consumer(settings)
        )
        METRICS.configure(client=metric_client)
        METRICS.export_zero_client_disconnect_cancellations()
        METRICS.export_zero_structured_output_requests()

        if serving_settings is None:
            logger.info("Serving API routes without a local model worker.")
        else:
            await _start_local_pipeline(
                app,
                settings,
                serving_settings,
                exit_stack,
                metric_client,
                zmq_endpoint_base,
            )

        logger.info(
            f"\n\n{'*' * 80}\n\n"
            f"{f'🚀 Server ready on http://{settings.host}:{settings.port} (Press CTRL+C to quit)'.center(80)}\n\n"
            f"{'*' * 80}\n"
        )

        yield

        logger.info("Shutting down workers...")


async def _start_local_pipeline(
    app: FastAPI,
    settings: Settings,
    serving_settings: ServingTokenGeneratorSettings,
    exit_stack: AsyncExitStack,
    metric_client: MetricClient,
    zmq_endpoint_base: str,
) -> None:
    """Starts the model worker and the pipeline routes are served from.

    Everything here needs a local model, which is exactly what a
    remote-engine host does not have.
    """
    override_architecture: str | None = None

    model_worker_interface = ZmqModelWorkerInterface[
        BaseContext, PipelineOutput
    ](
        serving_settings.task,
        PIPELINE_REGISTRY.retrieve_context_type(
            serving_settings.pipeline_config,
            override_architecture=override_architecture,
            task=serving_settings.task,
        ),
        # Cap the in-transit request backlog to the model worker (HTTP 429
        # when full). ``None`` keeps the queue unbounded.
        request_queue_size=settings.max_queue_size,
    )
    model_worker = await exit_stack.enter_async_context(
        start_model_worker(
            serving_settings.model_factory,
            serving_settings.pipeline_config,
            settings,
            metric_client,
            model_worker_interface=model_worker_interface,
            zmq_endpoint_base=zmq_endpoint_base,
            memory_plan=serving_settings.memory_plan,
        )
    )

    lora_queue: LoRAQueue | None = (
        LoRAQueue(
            zmq_endpoint_base,
            serving_settings.pipeline_config.lora.lora_paths,
        )
        if serving_settings.pipeline_config.lora
        else None
    )

    METRICS.pipeline_load(serving_settings.pipeline_config.models.model_name)

    pipeline = {
        PipelineTask.TEXT_GENERATION: lambda: TokenGeneratorPipeline(
            model_name=serving_settings.pipeline_config.models.model_name,
            tokenizer=serving_settings.tokenizer,
            lora_queue=lora_queue,
            model_worker=model_worker,
            reasoning_parser_name=serving_settings.reasoning_parser_name,
            min_chunk_tokens=settings.stream_min_chunk_tokens,
        ),
        PipelineTask.EMBEDDINGS_GENERATION: lambda: TokenGeneratorPipeline(
            model_name=serving_settings.pipeline_config.models.model_name,
            tokenizer=serving_settings.tokenizer,
            lora_queue=lora_queue,
            model_worker=model_worker,
        ),
        # Pixel generation uses only the OpenResponses API via GeneralPipelineHandler
        PipelineTask.PIXEL_GENERATION: lambda: GeneralPipelineHandler(
            model_name=serving_settings.pipeline_config.models.model_name,
            tokenizer=serving_settings.tokenizer,
            model_worker=model_worker,
            lora_queue=lora_queue,
        ),
        # Audio generation serves /v1/audio/speech and /v1/responses, both
        # of which go through GeneralPipelineHandler.
        PipelineTask.AUDIO_GENERATION: lambda: GeneralPipelineHandler(
            model_name=serving_settings.pipeline_config.models.model_name,
            tokenizer=serving_settings.tokenizer,
            model_worker=model_worker,
            lora_queue=lora_queue,
        ),
    }[serving_settings.task]()

    # Store pipeline (may be GeneralPipelineHandler or modality-specific wrapper)
    # Legacy API routes (OpenAI, KServe, SageMaker) use modality-specific wrappers
    # OpenResponses API uses GeneralPipelineHandler
    app.state.pipeline = pipeline
    app.state.pipeline_config = serving_settings.pipeline_config
    # The worker sized its KV cache once loaded and may have lowered the
    # planned max length; the tokenizer refuses prompts past it.
    app.state.memory_plan = (
        model_worker.memory_plan or serving_settings.memory_plan
    )
    served_length = (
        app.state.memory_plan.planned_max_length
        if app.state.memory_plan is not None
        else None
    )
    tokenizer_length = getattr(serving_settings.tokenizer, "max_length", None)
    if (
        served_length is not None
        and isinstance(tokenizer_length, int)
        and served_length < tokenizer_length
    ):
        tokenizer: Any = serving_settings.tokenizer
        tokenizer.max_length = served_length
    # The served task, for routes that only mean something for one of them:
    # every API type is mounted regardless, so a route with no counterpart
    # in the served model has to refuse the request itself.
    app.state.task = serving_settings.task
    if serving_settings.task == PipelineTask.TEXT_GENERATION:
        # Probes the checkpoint (a Hub request for a repo id), so keep it
        # off the event loop.
        app.state.decision_format = await asyncio.to_thread(
            detect_decision_format,
            serving_settings.pipeline_config.models["main"].model_path,
        )

    # Also store as handler for OpenResponses API route compatibility
    # For the media tasks, this is the same as pipeline
    # For other tasks, we also create a separate handler instance
    if serving_settings.task in (
        PipelineTask.PIXEL_GENERATION,
        PipelineTask.AUDIO_GENERATION,
    ):
        app.state.handler = pipeline
    else:
        app.state.handler = GeneralPipelineHandler(
            model_name=serving_settings.pipeline_config.models.model_name,
            tokenizer=serving_settings.tokenizer,
            model_worker=model_worker,
            lora_queue=lora_queue,
        )


def version() -> JSONResponse:
    """Returns max-serve version information."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        package_version = version("max")
        return JSONResponse({"version": package_version})
    except PackageNotFoundError:
        logger.debug("Version could not be reported for max.")
        return JSONResponse({"version": "unknown"})


async def health() -> Response:
    """Health check, tools like lm-eval use this to check for readiness."""
    return Response(status_code=200)


def make_metrics_app() -> Callable[..., Any]:
    """Builds the ASGI app that serves Prometheus metrics."""
    from prometheus_client import disable_created_metrics, make_asgi_app

    disable_created_metrics()
    return make_asgi_app()


async def _routing_error_handler(request: Request, exc: Exception) -> Response:
    """Answers a routing error (404, 405) with FastAPI's default body."""
    assert isinstance(exc, StarletteHTTPException)
    return await http_exception_handler(request, exc)


async def _openai_http_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    assert isinstance(exc, HTTPException)
    return JSONResponse(
        status_code=exc.status_code,
        content=openai_error_body(exc.status_code, str(exc.detail)),
        headers=getattr(exc, "headers", None),
    )


async def _openai_validation_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    return JSONResponse(
        status_code=422, content=openai_error_body(422, str(exc))
    )


async def _request_queue_full_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Map a full model-worker request queue to HTTP 429.

    ``RequestQueueFull`` is raised at admission (the push to the worker, awaited
    before any response status is committed) by any endpoint that submits to the
    worker, so it is handled centrally here rather than per route. Returns the
    OpenAI ``rate_limit_error`` envelope with a ``Retry-After`` hint; the
    rejection rate is observable via ``max.request_count{code="429"}``.
    """
    assert isinstance(exc, RequestQueueFull)
    request_id = getattr(request.state, "request_id", "<unknown>")
    logger.warning("Request queue full for request %s", request_id)
    return JSONResponse(
        status_code=429,
        content=openai_error_body(
            429, "Server is at capacity. Please retry later."
        ),
        headers={"Retry-After": "1"},
    )


def fastapi_app(
    settings: Settings,
    serving_settings: ServingTokenGeneratorSettings | None,
) -> FastAPI:
    """Builds the FastAPI app from the server settings.

    Args:
        settings: Server settings.
        serving_settings: The model this host serves, or ``None`` for a host
            that serves a remote engine and loads no local model. In that
            mode only routes that do not need a model worker are mounted.
            The caller attaches any additional routes and their lifespan.
    """
    zmq_endpoint_base = generate_zmq_ipc_path()

    @asynccontextmanager
    async def lifespan_wrap(app: FastAPI) -> AsyncGenerator[None, None]:
        # Binds the extra arguments so this matches the FastAPI lifespan
        # signature. Used by ASGI test clients (e.g. starlette TestClient).
        # The production entrypoint instead enters `lifespan` directly around
        # `uvicorn` running with `lifespan="off"` (see
        # `serve_api_server_and_model_worker`), so a worker crash tears down
        # the server via task cancellation rather than fragile signal handling.
        async with lifespan(app, settings, serving_settings, zmq_endpoint_base):
            yield

    app = FastAPI(title="MAX Serve", lifespan=lifespan_wrap)
    configure_app(app, settings, serving_settings, zmq_endpoint_base)
    return app


def configure_app(
    app: FastAPI,
    settings: Settings,
    serving_settings: ServingTokenGeneratorSettings | None,
    zmq_endpoint_base: str,
) -> None:
    """Installs the standard server's middleware, routes and handlers.

    :func:`fastapi_app` builds its app with this, and cascade installs the
    same pieces on its own app when it serves a model on the MAX model
    worker, so the two cannot drift. :func:`lifespan` then starts the model
    worker the routes answer from.

    Args:
        app: The app to configure.
        settings: Server settings.
        serving_settings: The model this host serves, or ``None`` for a host
            that serves a remote engine (see :func:`fastapi_app`).
        zmq_endpoint_base: The ZMQ endpoint base the model worker and the
            frontends here share; :func:`lifespan` takes the same one.
    """
    app.state.zmq_endpoint_base = zmq_endpoint_base

    app.add_middleware(
        RequestBodySizeLimitMiddleware,
        max_bytes=settings.max_request_bytes,
        body_timeout_s=settings.request_body_timeout_s,
    )

    if settings.transaction_recording_file is not None:
        transaction_recording_file = settings.transaction_recording_file
        app.add_middleware(
            RecorderMiddleware,  # type: ignore
            recorder_factory=(
                lambda: JSONLFileRecorder(transaction_recording_file)
            ),
            include_responses=settings.transaction_recording_include_responses,
        )

    # Deliberately the raw setting, not _telemetry_disabled: /metrics is a
    # local pull surface, not egress, so OTEL_SDK_DISABLED must not remove it.
    if (
        not settings.disable_telemetry
        and settings.metric_recording == MetricRecordingMethod.ASYNCIO
    ):
        app.mount("/metrics", make_metrics_app())

    app.add_api_route("/version", version)
    app.add_api_route("/health", health)

    if serving_settings is not None:
        # Every route here answers from a local model worker, which this
        # host does not have when it serves a remote engine.
        reset_prefix_cache_frontend = ResetPrefixCacheFrontend(
            zmq_endpoint_base
        )

        async def reset_prefix_cache() -> Response:
            """Reset the prefix cache."""
            # Declared optional; the guard above is what mounts this route.
            assert serving_settings is not None
            try:
                model_config = serving_settings.pipeline_config.model
            except ValueError:
                return Response(
                    status_code=400,
                    content="No main model configured (diffusion pipeline). Ignoring request",
                )
            if not model_config.kv_cache.enable_prefix_caching:
                return Response(
                    status_code=400,
                    content="Prefix caching is not enabled. Ignoring request",
                )

            reset_prefix_cache_frontend.enqueue_reset_prefix_cache()
            return Response(status_code=200, content="Success")

        app.add_api_route(
            "/reset_prefix_cache", reset_prefix_cache, methods=["POST"]
        )

        eplb_stats_frontend = EplbStatsFrontend(zmq_endpoint_base)

        async def eplb_stats() -> Response:
            """Get the EPLB stats snapshot."""
            if not settings.eplb_profile:
                return Response(
                    status_code=404,
                    content="EPLB stats profiling is not enabled.",
                )
            try:
                snap = await eplb_stats_frontend.fetch_snapshot()
            except TimeoutError:
                return Response(
                    status_code=504,
                    content="EPLB stats fetch timed out.",
                )
            return JSONResponse(snap.to_dict())

        app.add_api_route(
            "/max_internal/eplb_stats", eplb_stats, methods=["GET"]
        )

        # reset eplb stat endpoint
        eplb_stats_reset_frontend = EplbStatsResetFrontend(zmq_endpoint_base)

        async def eplb_stats_reset() -> Response:
            """Reset the EP stats accumulator on the worker."""
            if not settings.eplb_profile:
                return Response(
                    status_code=404,
                    content="EP stats profiling is not enabled.",
                )
            eplb_stats_reset_frontend.enqueue_reset()
            return Response(status_code=200, content="Success")

        app.add_api_route(
            "/max_internal/eplb_stats_reset", eplb_stats_reset, methods=["POST"]
        )

        for api_type in settings.api_types:
            for route_module in ROUTES[api_type]:
                app.include_router(route_module.router)

    app.state.settings = settings

    # The /v1/responses input schema takes data: URIs only, so a client-supplied
    # http(s) image must be fetched and inlined before the body validates. The
    # request library cannot do that itself (it does not depend on max.serve, and
    # a second downloader there would be a second SSRF surface), so hand it the
    # shared resolver, which carries the byte caps and host validation.
    async def fetch_media_data_uri_for_app(url: str) -> str:
        return await fetch_media_data_uri(url, settings)

    app.state.media_data_uri_fetcher = fetch_media_data_uri_for_app

    register_request(app, structured_logging=settings.structured_logging)

    # A routing error (404, 405) gets FastAPI's default body, as on the
    # standard server's own app, even on an app that installed its own.
    app.add_exception_handler(StarletteHTTPException, _routing_error_handler)
    app.add_exception_handler(HTTPException, _openai_http_exception_handler)
    app.add_exception_handler(
        RequestValidationError, _openai_validation_exception_handler
    )
    app.add_exception_handler(
        RequestQueueFull, _request_queue_full_exception_handler
    )


def _exit_on_signal(signum: int, frame: FrameType | None) -> None:
    """Turns SIGTERM into an exception that unwinds the serving stack.

    The serving context manager (model worker, pipeline, telemetry) wraps
    uvicorn's ``server.serve()``, so its teardown runs when that ``async with``
    block exits. uvicorn re-raises a handled signal once ``serve()`` returns;
    ``SIGTERM``'s default disposition silently terminates the process, which
    would skip that teardown and leak the model worker subprocess. Raising here
    unwinds through the context managers instead, so they tear the worker down.
    (``SIGINT`` already raises ``KeyboardInterrupt`` by default, so it does not
    need this.)
    """
    raise SystemExit(128 + signum)


async def serve_in_lifespan(
    serving_context: AbstractAsyncContextManager[object],
    serve: Callable[[], Awaitable[None]],
) -> None:
    """Runs *serve* inside the serving context until shutdown.

    ``max serve`` and cascade's MAX-worker branch both serve through this, so
    they shut down the same way. Call it from the main thread of a CLI
    process: it installs a ``SIGTERM`` handler and does not restore it.

    Args:
        serving_context: The context that runs the model worker, such as
            :func:`lifespan`. It is entered before the server starts.
        serve: Runs the HTTP server until it stops.

    Raises:
        SystemExit: With code 1 if the model worker exits, or ``128 +
            SIGTERM`` on ``SIGTERM``, after the serving context tears down.
    """
    # uvicorn re-raises a handled signal once serve() returns; SIGTERM's
    # default action would silently kill us before the serving context's
    # teardown, so raise instead to unwind through it. SIGINT is left alone:
    # its default handler already raises KeyboardInterrupt, which unwinds the
    # same way (and is less surprising for interactive use/tests).
    signal.signal(signal.SIGTERM, _exit_on_signal)

    # sse-starlette patches uvicorn's Server.handle_exit on import so a signal
    # tears down every in-flight EventSourceResponse immediately, which cuts
    # streaming completions off mid-generation with no terminal chunk. Its patch
    # guards against SSE streams that never end; ours always do, and uvicorn
    # already bounds the wait by timeout_graceful_shutdown and cancels whatever
    # is left, so restore uvicorn's handler and let that timeout be the only
    # authority. Upstream replaced this helper with
    # AppStatus.disable_automatic_graceful_drain(), and also learned to find the
    # Server by introspecting the SIGTERM handler, so bumping sse-starlette past
    # 2.1.2 means switching to that call.
    unpatch_uvicorn_signal_handler()

    with Tracer("openai_compatible_frontend_server"):
        # Enter the serving context first, then run the server. Because both
        # run in the same task, a model-worker crash (which surfaces as the
        # worker's TaskGroup cancelling this task) tears down the running
        # server directly, without signaling.
        try:
            async with serving_context:
                await serve()
        except SubprocessExit as e:
            logger.error("Worker crashed (%s), shutting down...", e)
            # quietly unwind the api-server to keep logs cleaner
            # so users can focus on the real error printed by the subprocess
            raise SystemExit(1) from None


def fastapi_config(app: FastAPI, server_settings: Settings) -> Config:
    """Builds the uvicorn config for a FastAPI app."""
    config = Config(
        app=app,
        log_config=None,
        loop="uvloop",
        host=server_settings.host,
        port=server_settings.port,
        timeout_graceful_shutdown=server_settings.graceful_shutdown_timeout_s,
        # uvicorn defaults to closing idle connections after 5s, far below the
        # idle timeout of a pooling client, which makes the server the side
        # that closes and turns the race into client-visible TCP resets.
        timeout_keep_alive=server_settings.http_keepalive_timeout_s,
        # The serving lifespan (model worker, pipeline, telemetry) is entered
        # explicitly by the entrypoint around `server.serve()` so that a worker
        # crash cancels the serving task directly. Keep uvicorn out of the
        # lifespan business to avoid the previous double-SIGINT shutdown hack.
        lifespan="off",
    )

    for route in app.routes:
        logger.debug("Route enabled : %s", route)
    return config
