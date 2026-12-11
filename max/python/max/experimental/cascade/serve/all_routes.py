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
"""Provide a router that exposes all supported cascade inference routes."""

import asyncio
import inspect
import logging
import re
import time
import urllib.error
import urllib.request
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version

from fastapi import APIRouter
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from max.experimental.cascade.core import Runtime, pipeline_method
from max.experimental.cascade.interfaces.gen_ai import GenAIInterface, Modality
from max.experimental.cascade.serve import (
    chat_completions,
    completions,
    open_responses,
)
from max.serve.config import APIType, MetricRecordingMethod, Settings
from max.serve.schemas.openai import ListModelsResponse, MaxModel
from prometheus_client import generate_latest

logger = logging.getLogger(__name__)

_FAMILY_HEADER = re.compile(r"^# HELP (\S+)", re.MULTILINE)


def merge_prometheus_expositions(expositions: list[str]) -> str:
    """Concatenate metric families from several processes.

    A family (its ``HELP``/``TYPE`` headers and samples) is kept once, from
    the first exposition that declares it. Cascade's own ``cascade_*``
    families and the model worker's ``max_*`` families do not overlap, so the
    merged text is the same set of names a scrape of either process finds
    alone. When two processes do declare the same family (two model workers),
    the first one wins rather than summing samples, which would corrupt
    histograms.
    """
    seen: set[str] = set()
    blocks: list[str] = []
    for exposition in expositions:
        for block in re.split(r"(?=^# HELP )", exposition, flags=re.MULTILINE):
            if not block.strip():
                continue
            header = _FAMILY_HEADER.match(block)
            if header is not None:
                family = header.group(1)
                if family in seen:
                    continue
                seen.add(family)
            blocks.append(block.rstrip("\n"))
    return "\n".join(blocks) + "\n"


async def _worker_metrics(settings: Settings | None) -> str | None:
    """Returns the model worker's exposition, when one is served.

    The worker's telemetry consumer runs in a process of its own and serves
    Prometheus text on ``settings.metrics_port`` (the legacy server's
    default is 8001). Reading it here puts every ``max_*`` series on the
    frontend's ``/metrics``, which is the one surface a scrape targets.
    """
    if settings is None:
        logger.debug("No settings; serving frontend metrics only.")
        return None
    if settings.metric_recording is not MetricRecordingMethod.PROCESS:
        logger.debug(
            "metric_recording is %s; serving frontend metrics only.",
            settings.metric_recording,
        )
        return None

    url = f"http://127.0.0.1:{settings.metrics_port}/metrics"

    def fetch() -> str | None:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as response:
                return response.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.warning("Model worker metrics unavailable: %s", exc)
            return None

    return await asyncio.to_thread(fetch)


async def _max_model_len(pipeline: GenAIInterface) -> int | None:
    """Returns the served context length, as the standard server reports it.

    The smallest limit any stage declares: the tokenizer's and the model
    worker's. A stage with no limit, or a pipeline without that worker, does
    not contribute.
    """
    values: list[int] = []
    for attr in ("tokenizer", "model"):
        worker = getattr(pipeline, attr, None)
        method = getattr(worker, "max_length", None)
        if not callable(method):
            continue
        try:
            value = await method()
            if inspect.isawaitable(value):
                value = await value
        except Exception:
            # A worker that does not implement the query (the Rust tokenizer,
            # for one) says nothing about the model's limit.
            continue
        if value:
            values.append(int(value))
    return min(values) if values else None


async def build_router(
    pipeline: GenAIInterface,
    runtime: Runtime,
    emit_reasoning_content: bool = False,
    settings: Settings | None = None,
) -> APIRouter:
    """Auto-configure routes based on what the pipeline can generate.

    ``runtime`` is the one ``pipeline`` was deployed on; routes that need
    serving-side workers of their own deploy them there. ``settings`` gates the
    route set by ``MAX_SERVE_API_TYPES``, as the standard server does; without
    it, every route the pipeline's modality supports is mounted.
    """
    router = APIRouter()
    api_types = (
        settings.api_types
        if settings is not None
        else [APIType.OPENAI, APIType.SAGEMAKER]
    )

    # The router is only built (and served) after the pipeline's workers are
    # deployed, so a plain 200 here signals readiness. This matches the
    # ``/health`` endpoint standard tooling (load balancers, k8s probes, and the
    # serving benchmark's readiness check) expects.
    @router.get("/health")
    async def health() -> Response:
        return Response(status_code=200)

    @router.get("/version")
    async def version() -> JSONResponse:
        """Report the installed ``max`` version, as the standard server does."""
        try:
            return JSONResponse({"version": package_version("max")})
        except PackageNotFoundError:
            logger.debug("Version could not be reported for max.")
            return JSONResponse({"version": "unknown"})

    @router.get("/metrics", response_class=PlainTextResponse)
    async def get_metrics() -> str:
        """Expose this process's and the model worker's metrics together."""
        expositions = [generate_latest().decode("utf-8")]
        worker = await _worker_metrics(settings)
        if worker is not None:
            expositions.append(worker)
        return merge_prometheus_expositions(expositions)

    output_modalities = pipeline.supported_output_modalities()

    @router.post("/reset_prefix_cache", response_model=None)
    @pipeline_method
    async def reset_prefix_cache() -> Response:
        """Queue a prefix-cache reset on the model worker."""
        worker = getattr(pipeline, "model", None)
        reset = getattr(worker, "reset_prefix_cache", None)
        if not callable(reset):
            return Response(
                status_code=400,
                content="Prefix caching is not enabled. Ignoring request",
            )
        queued = await reset()
        if inspect.isawaitable(queued):
            queued = await queued
        if not queued:
            return Response(
                status_code=400,
                content="Prefix caching is not enabled. Ignoring request",
            )
        return Response(status_code=200, content="Success")

    if APIType.OPENAI in api_types:
        # The probes production runs hit the versioned path; the unversioned
        # one above stays for the load balancers that already use it.
        @router.get("/v1/health")
        async def v1_health() -> Response:
            """Health check on the OpenAI-prefixed path."""
            return Response(status_code=200)

        @router.get("/v1/models", response_model=None)
        @pipeline_method
        async def models() -> ListModelsResponse:
            """List the model this server serves."""
            return ListModelsResponse(
                object="list",
                data=[
                    MaxModel(
                        id=pipeline.model_name,
                        object="model",
                        created=int(time.time()),
                        owned_by="",
                        max_model_len=await _max_model_len(pipeline),
                    )
                ],
            )

        if Modality.TEXT in output_modalities:
            router.include_router(
                await chat_completions.build_router(
                    pipeline, runtime, emit_reasoning_content, settings
                )
            )
            router.include_router(
                await completions.build_router(pipeline, settings)
            )

    if (
        Modality.IMAGE in output_modalities
        and APIType.OPENRESPONSES in api_types
    ):
        router.include_router(open_responses.build_router(pipeline))

    return router
