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
"""Run a cascade-deployed pipeline as an OpenAI-compatible HTTP server.

``max serve --cascade`` is the only entry point. It builds the
:class:`~max.pipelines.lib.PipelineArgs` and
:class:`~max.serve.config.Settings` once, then calls :func:`serve_deployed`,
which owns everything after argument parsing: the pipeline, the worker
context, the routes, and uvicorn.

The transport and the local worker pool are cascade's own decisions. Local
workers run in this process; remote worker endpoints, when supplied, replace
them and pick the transport from their address.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Sequence
from pathlib import Path

from max.experimental.cascade.core.fd_limits import raise_nofile_soft_limit
from max.experimental.cascade.deployment.context_config import ContextConfig
from max.experimental.cascade.pipelines.all_pipelines import build_pipeline
from max.experimental.cascade.serve.all_routes import build_router
from max.experimental.cascade.serve.cascade_fastapi import CascadeFastAPI
from max.experimental.cascade.telemetry import configure_telemetry
from max.pipelines.lib import PipelineArgs
from max.serve._body_size_limit import RequestBodySizeLimitMiddleware
from max.serve.config import Settings
from sse_starlette.sse import unpatch_uvicorn_signal_handler

logger = logging.getLogger(__name__)


async def serve_deployed(
    pipeline_args: PipelineArgs,
    settings: Settings,
    context_config: ContextConfig,
    mach_artifact: Path | None = None,
) -> None:
    """Serve *pipeline_args* until shutdown.

    Args:
        pipeline_args: Fully built pipeline arguments. ``max serve --cascade``
            builds them through :meth:`PipelineArgs.from_flat_kwargs`, so this
            path gets the same config-file merge, draft-model inheritance, and
            manifest probe as the standard server.
        settings: The server settings the CLI and the environment resolved.
            Host, port, admission caps, health, metrics, and shutdown all read
            from here, so cascade cannot drift from ``max serve``.
        context_config: The worker context to deploy into.
        mach_artifact: The pipeline artifact ``max serve``'s engine selection
            exported when it picked Mach, which the Mach model worker boots.
    """
    raise_nofile_soft_limit()

    # Before any worker subprocess inherits the environment: the OTLP
    # exporters read the endpoint from it themselves, in every process.
    context_config.export_otlp_endpoint()

    logger.info("Building cascade pipeline ...")
    pipeline = await build_pipeline(pipeline_args, settings, mach_artifact)

    # The standard server records its request-level metrics in the API process.
    # Cascade's frontend is that process, and this client commits into the
    # Prometheus registry its /metrics serves, so the same max_* families
    # exist on one surface.
    from max.serve.telemetry.metrics import METRICS, SyncClient

    METRICS.configure(client=SyncClient())
    METRICS.export_zero_client_disconnect_cancellations()
    METRICS.export_zero_structured_output_requests()
    METRICS.pipeline_load(pipeline.model_name)
    # Collected before deploy, which replaces each worker attribute with its
    # proxy. A worker's context exits on a crash or a missed heartbeat; the
    # server then leaves with it, as the standard server does.
    worker_closes = [
        closed
        for worker in pipeline._get_workers().values()
        if isinstance(closed := getattr(worker, "closed", None), asyncio.Event)
    ]
    rust_pool = any(
        "rust" in worker.deploy_hints
        for worker in pipeline._get_workers().values()
    )

    async with context_config.open_context(rust_pool) as runtime:
        logger.info("Deploying cascade pipeline ...")
        await pipeline.deploy(runtime)

        logger.info(
            "Serving OpenAI-compatible endpoint on %s:%d",
            settings.host,
            settings.port,
        )
        app = CascadeFastAPI()
        # The same request-body bounds as the standard server.
        app.add_middleware(
            RequestBodySizeLimitMiddleware,
            max_bytes=settings.max_request_bytes,
            body_timeout_s=settings.request_body_timeout_s,
        )
        app.include_router(
            await build_router(
                pipeline,
                runtime,
                pipeline_args.runtime.emit_reasoning_content,
            )
        )
        configure_telemetry(
            "cascade.frontend", f"{settings.host}:{settings.port}"
        )

        # sse-starlette patches uvicorn's exit handler on import so a signal
        # aborts every in-flight SSE stream. Our streams always end, and
        # uvicorn's graceful-shutdown timeout is the only authority we want
        # over them, so restore uvicorn's handler. Must run after the import
        # that installs the patch.
        unpatch_uvicorn_signal_handler()

        await _serve_until_worker_exits(app, settings, worker_closes)


async def _serve_until_worker_exits(
    app: CascadeFastAPI,
    settings: Settings,
    worker_closes: Sequence[asyncio.Event],
) -> None:
    """Serve until uvicorn stops or a worker context ends.

    A worker that crashes, or misses its ``MAX_SERVE_USE_HEARTBEAT`` deadline,
    sets its ``closed`` event. The standard server tears down with the model
    worker rather than answering ``/health`` from a host that can no longer
    generate, and ``/health`` probes rely on that: their liveness check is the
    process, not a body.

    Raises:
        SystemExit: If a worker ended before the server did.
    """
    serve_task = asyncio.create_task(
        app.serve(settings.host, settings.port, settings)
    )
    if not worker_closes:
        await serve_task
        return

    watch_task = asyncio.create_task(_first_to_close(worker_closes))
    done, _ = await asyncio.wait(
        {serve_task, watch_task}, return_when=asyncio.FIRST_COMPLETED
    )

    if watch_task in done and not watch_task.cancelled():
        serve_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await serve_task
        logger.error("A cascade worker exited; shutting the server down.")
        raise SystemExit(1)

    watch_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await watch_task
    await serve_task


async def _first_to_close(closes: Sequence[asyncio.Event]) -> None:
    """Return when the first worker context ends."""
    waits = [asyncio.create_task(close.wait()) for close in closes]
    try:
        await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for wait in waits:
            wait.cancel()
