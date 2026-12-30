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
"""Cascade worker that delegates decode work to a MAX Serve model worker.

This worker does **not** load the model in its own process. Instead it spawns a
``max.serve`` model-worker subprocess (the same one ``max.serve.api_server``
uses) and communicates with it over ZMQ (via :class:`ZmqModelWorkerInterface`). As in ``max.serve``, a single
fan-out task on the proxy side pulls ``SchedulerResult`` batches off the response
socket and routes individual outputs to per-request ``asyncio.Queue`` instances.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import logging
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt
from max.experimental.cascade.core import InvalidRequestError, worker_method
from max.experimental.cascade.interfaces.gen_ai import (
    GenAIStreamMetadata,
    TextGenOptions,
)
from max.experimental.cascade.workers.model_worker import (
    ModelWorker,
    TokenStreamItem,
)
from max.pipelines.architectures import register_all_models
from max.pipelines.context import (
    EOSTracker,
    GrammarEnforcementState,
    SamplingParams,
    SamplingParamsInput,
    TextAndVisionContext,
    TextContext,
    TextGenerationOutput,
    TextGenerationResponseFormat,
    TokenBuffer,
)
from max.pipelines.lib import PIPELINE_REGISTRY, PipelineConfig
from max.pipelines.lib.tokenizer import encode_dkv_cache_hint
from max.pipelines.modeling.types import RequestID

if TYPE_CHECKING:
    from max.serve.config import Settings
    from max.serve.pipelines.reset_prefix_cache import ResetPrefixCacheFrontend

logger = logging.getLogger(__name__)

Int32Array = npt.NDArray[np.int32]


def _sampling_params_input(req: TextGenOptions) -> SamplingParamsInput:
    """Map cascade :class:`TextGenOptions` onto ``SamplingParamsInput``.

    Forwards every request-configurable sampling field so a request routed
    through the cascade pipeline resolves the same parameters as one sent to
    ``max.serve``'s OpenAI routes. ``None`` fields fall back to the model's
    ``GenerationConfig`` defaults (then the ``SamplingParams`` class defaults).
    """
    return SamplingParamsInput(
        max_new_tokens=req.num_tokens,
        min_new_tokens=req.min_new_tokens,
        ignore_eos=req.ignore_eos,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        min_p=req.min_p,
        thinking_temperature=req.thinking_temperature,
        seed=req.seed,
        frequency_penalty=req.frequency_penalty,
        presence_penalty=req.presence_penalty,
        repetition_penalty=req.repetition_penalty,
        stop_token_ids=req.stop_token_ids,
    )


def _eos_tracker(req: TextGenOptions, model_eos: set[int]) -> EOSTracker:
    """Build the token ids that end *req*, as ``max.serve``'s tokenizer does.

    The request's ``stop_token_ids`` join the model's EOS ids, so the
    scheduler masks them until ``min_new_tokens`` and stops at them after.
    ``ignore_eos`` strips the whole set: the scheduler ends a request at any
    token in it, whatever ``sampling_params.ignore_eos`` says.
    """
    if req.ignore_eos:
        return EOSTracker(eos_token_ids=set())
    return EOSTracker(eos_token_ids=model_eos | set(req.stop_token_ids or ()))


def _structured_output(
    req: TextGenOptions,
) -> tuple[str | None, GrammarEnforcementState]:
    """Build the schema and enforcement state the scheduler compiles.

    Mirrors the standard server's ``TextContext`` construction for a
    ``response_format`` request: the schema is enforced from the first token.
    """
    response_format = req.response_format
    if not response_format:
        return None, GrammarEnforcementState()
    schema = response_format.get("json_schema")
    if not isinstance(schema, dict):
        schema = {}
    format_spec = TextGenerationResponseFormat(
        type="json_schema",
        json_schema=schema,
        grammar_enforced=True,
        requires_structured_output_flag=True,
        has_json_schema=True,
    )
    return (
        json.dumps(schema),
        GrammarEnforcementState.from_response_format(format_spec),
    )


class MAXModelWorker(ModelWorker):
    """Cascade worker backed by a MAX Serve model-worker subprocess.

    The worker is constructed with a :py:class:`PipelineConfig` (typically built
    once by the entrypoint/CLI and shared across the cascade pipeline's
    workers). It does **not** load the model in its own process; instead it
    spawns a ``max.serve`` model-worker subprocess (the same one
    ``max.serve.api_server`` uses) and communicates with it over ZMQ. Per-request streaming is handled by the proxy's single
    response-fan-out task.
    """

    def __init__(
        self,
        pipeline_config: PipelineConfig,
        settings: Settings | None = None,
    ) -> None:
        device_specs = pipeline_config.model.device_specs
        on_cpu = all(spec.device_type == "cpu" for spec in device_specs)
        super().__init__(deploy_hints=["cpu"] if on_cpu else ["gpu"])
        self.pipeline_config = pipeline_config

        retrieved = PIPELINE_REGISTRY.retrieve_factory(pipeline_config)
        # ``_max_length`` is populated from the memory plan in open().
        self._max_length: int | None = None
        self._memory_plan = retrieved.memory_plan
        self._eos_token_ids: set[int] = set(retrieved.tokenizer.eos_token_ids)
        self._vocab_size: int | None = getattr(
            retrieved.tokenizer, "tokenizer_vocab_size", None
        )
        self._token_id_bound: int | None = getattr(
            retrieved.tokenizer, "token_id_bound", None
        )
        self._model_factory = retrieved.factory
        self._context_type: type[TextContext] = TextContext

        # lazy import to avoid circular imports when defining
        # CascadePipelines in model arch.py layers
        from max.serve.config import Settings
        from max.serve.worker_interface import ModelWorkerProxy

        # The server settings the model worker's queue caps, heartbeat, and
        # telemetry read. ``None`` builds them from the environment.
        self.settings = settings if settings is not None else Settings()
        self.deploy_timeout = self.settings.mw_timeout_s
        # Set when the worker context exits, whether by shutdown or by a crash
        # or missed heartbeat. The server watches it so a failed worker takes
        # the process down, as the standard server does.
        self.closed = asyncio.Event()
        self._zmq_endpoint_base: str | None = None
        self._reset_frontend: ResetPrefixCacheFrontend | None = None
        self._proxy: (
            ModelWorkerProxy[
                TextAndVisionContext | TextContext, TextGenerationOutput
            ]
            | None
        ) = None

    @contextlib.asynccontextmanager
    async def open(self) -> AsyncGenerator[MAXModelWorker]:
        """Bring up the model-worker subprocess and proxy.

        Mirrors ``max.serve.api_server``: the config was already resolved and
        the factory built in the orchestrator (passed to the constructor), so
        here we only spawn the ``max.serve`` model-worker subprocess with that
        factory and resolved config -- the worker never resolves or mutates the
        config. ``retrieve_pipeline_task``/``retrieve_context_type`` are plain
        registry lookups (no config mutation, no network). The telemetry
        consumer, model-worker subprocess and proxy (with its single response
        fan-out task) stay alive for the worker's lifetime -- the same async
        context managers ``max.serve.api_server`` uses.
        """
        # lazy import to avoid circular imports when defining
        # CascadePipelines in model arch.py layers
        from max.serve.pipelines.model_worker import start_model_worker
        from max.serve.pipelines.telemetry_worker import (
            start_telemetry_consumer,
        )
        from max.serve.worker_interface._zmq_queue import generate_zmq_ipc_path
        from max.serve.worker_interface.zmq_interface import (
            ZmqModelWorkerInterface,
        )

        assert self._model_factory is not None, (
            "MAXModelWorker needs a model_factory to deploy; construct it via "
            "build_pipeline, which resolves the config and builds the factory."
        )
        max_length = self._memory_plan.planned_max_length
        assert max_length is not None, (
            "memory plan must carry a planned_max_length"
        )
        self._max_length = max_length
        t0 = time.monotonic()
        register_all_models()

        pipeline_task = PIPELINE_REGISTRY.retrieve_pipeline_task(
            self.pipeline_config.models.main_architecture_name
        )
        context_type = PIPELINE_REGISTRY.retrieve_context_type(
            self.pipeline_config
        )
        assert issubclass(context_type, TextContext)
        self._context_type = context_type

        # Offline inference only stops ``max.serve`` starting its own API
        # server; everything else (queue caps, pending-request cap, heartbeat,
        # telemetry) is the serve settings verbatim, so cascade enforces the
        # same admission and reports the same ``max_*`` metrics as ``max
        # serve``.
        settings = self.settings.model_copy(update={"offline_inference": True})

        model_worker_interface = ZmqModelWorkerInterface[
            TextAndVisionContext | TextContext, TextGenerationOutput
        ](
            pipeline_task,
            context_type=context_type,
            request_queue_size=settings.max_queue_size,
            sample_admission_backlog=False,
        )

        self._zmq_endpoint_base = generate_zmq_ipc_path()
        # One push socket for this worker's lifetime, like the standard
        # server. A fresh socket per reset blocks on its second connect.
        from max.serve.pipelines.reset_prefix_cache import (
            ResetPrefixCacheFrontend,
        )

        self._reset_frontend = ResetPrefixCacheFrontend(self._zmq_endpoint_base)

        async with contextlib.AsyncExitStack() as exit_stack:
            metric_client = await exit_stack.enter_async_context(
                start_telemetry_consumer(settings)
            )
            self._proxy = await exit_stack.enter_async_context(
                start_model_worker(
                    model_factory=self._model_factory,
                    pipeline_config=self.pipeline_config,
                    settings=settings,
                    metric_client=metric_client,
                    model_worker_interface=model_worker_interface,
                    zmq_endpoint_base=self._zmq_endpoint_base,
                    memory_plan=self._memory_plan,
                )
            )
            # The managed scope only notices a dead worker when it exits, and
            # this context stays suspended for the worker's lifetime. Watch
            # its lifecycle tasks directly so a crash or a missed heartbeat
            # closes the worker now, which the server observes.
            for watcher in (
                getattr(self._proxy, "process_task", None),
                getattr(self._proxy, "heartbeat_task", None),
            ):
                if watcher is not None:
                    watcher.add_done_callback(lambda _task: self.closed.set())

            # The worker sized its KV cache once loaded and may serve a
            # shorter max_length than the plan made here.
            served = self._proxy.memory_plan
            if served is not None and served.planned_max_length is not None:
                self._max_length = served.planned_max_length
            logger.info("MAXModelWorker ready in %.1fs", time.monotonic() - t0)
            try:
                yield self
            finally:
                self._proxy = None
                self.closed.set()

    @worker_method()
    async def max_length(self) -> int | None:
        """Return the context length this worker serves."""
        return self._max_length

    @worker_method()
    async def reset_prefix_cache(self) -> bool:
        """Queue a prefix-cache reset on the model worker.

        Returns:
            Whether a reset was queued. ``False`` when the model does not keep
            a prefix cache, which the route reports as a 400.
        """
        if not self.pipeline_config.model.kv_cache.enable_prefix_caching:
            return False
        assert self._reset_frontend is not None, (
            "MAXModelWorker must be deployed before resetting the prefix cache"
        )
        self._reset_frontend.enqueue_reset_prefix_cache()
        return True

    @worker_method()
    async def decode(
        self, req: TextGenOptions, tokens: Int32Array
    ) -> AsyncIterator[TokenStreamItem]:
        """Submit a decode request and stream generated token ids.

        The proxy's response-fan-out task delivers ``TextGenerationOutput``
        batches to a per-request ``asyncio.Queue``; we collect any tokens
        produced in a single fan-out delivery and forward them as one
        ``np.int32`` array to the cascade stream.
        """
        assert self._proxy is not None
        assert self._max_length is not None

        bound = self._token_id_bound
        if bound is not None:
            out_of_range = np.flatnonzero((tokens < 0) | (tokens >= bound))
            if out_of_range.size:
                position = int(out_of_range[0])
                raise InvalidRequestError(
                    f"Prompt token id {tokens[position]} at position "
                    f"{position} is out of range. Token ids must be from 0 "
                    f"to {bound - 1}.",
                    param="prompt",
                )

        request_id = RequestID()

        prompt_tokens = tokens.astype(np.int64)
        # Layer the request's fields over the model's GenerationConfig defaults,
        # exactly as ``max.serve``'s OpenAI routes do, so the two paths resolve
        # sampling parameters identically.
        sampling_params = SamplingParams.from_input_and_generation_config(
            _sampling_params_input(req),
            sampling_params_defaults=self.pipeline_config.model.sampling_params_defaults,
        )
        request_max_length = self._max_length
        if req.num_tokens is not None:
            request_max_length = min(
                request_max_length, int(prompt_tokens.shape[0]) + req.num_tokens
            )
        json_schema, grammar_state = _structured_output(req)
        ctx = self._context_type(
            request_id=request_id,
            max_length=request_max_length,
            tokens=TokenBuffer(prompt_tokens),
            eos_tracker=_eos_tracker(req, self._eos_token_ids),
            sampling_params=sampling_params,
            dkv_cache_hint=encode_dkv_cache_hint(req.dkv_cache_hint),
            cache_salt=req.cache_salt,
            json_schema=json_schema,
            grammar_state=grammar_state,
            vocab_size=self._vocab_size,
            **self._context_type._padding_context_required_fields(),
        )

        response_stream = await self._proxy.stream(request_id, ctx)
        metadata_sent = False
        async for outputs, _batch_id in response_stream:
            # The first output carries the prefix-cache count, as the
            # standard server reads it. It goes ahead of the tokens so a
            # consumer that stops early still gets it.
            if outputs and not metadata_sent:
                metadata_sent = True
                yield GenAIStreamMetadata(
                    cached_prompt_tokens=outputs[0].num_cached_tokens
                )
            token_arrays = [
                np.asarray(output.tokens, dtype=np.int32)
                for output in outputs
                if output.tokens
            ]
            if token_arrays:
                yield np.concatenate(token_arrays)

    @worker_method()
    async def echo(self, tokens: Int32Array) -> AsyncIterator[np.int32]:
        """Echo the tokens back to the caller, for debugging."""
        for token in tokens:
            yield np.int32(token)


def make_model_worker(
    config: PipelineConfig,
    model_worker_impl: str | type[ModelWorker] | None = None,
    settings: Settings | None = None,
    mach_artifact: Path | None = None,
) -> ModelWorker:
    """Builds the model worker for *config*.

    Args:
        config: The pipeline config the worker is constructed from.
        model_worker_impl: The ``ModelWorker`` subclass to construct, either
            as the class itself or as a ``"module.path:ClassName"`` import
            path. ``None`` builds :class:`MAXModelWorker`.
        settings: The server settings :class:`MAXModelWorker` reads for its
            queue caps, heartbeat, and telemetry.
        mach_artifact: The pipeline artifact the Mach model worker boots,
            passed to the worker with *settings* when set.

    Raises:
        ValueError: If *model_worker_impl* is a string that is not in
            ``"module.path:ClassName"`` form.
        TypeError: If *model_worker_impl* does not name a ``ModelWorker``
            subclass.
    """
    if model_worker_impl is None:
        return MAXModelWorker(config, settings)
    if isinstance(model_worker_impl, str):
        module_path, sep, class_name = model_worker_impl.partition(":")
        if not sep:
            raise ValueError(
                f"model_worker_impl {model_worker_impl!r} must be in "
                "'module.path:ClassName' form."
            )
        cls = getattr(importlib.import_module(module_path), class_name)
    else:
        cls = model_worker_impl
    if not (isinstance(cls, type) and issubclass(cls, ModelWorker)):
        raise TypeError(
            f"{model_worker_impl} is {cls!r}, expected a ModelWorker subclass"
        )
    if issubclass(cls, MAXModelWorker):
        return cls(config, settings)
    if mach_artifact is not None:
        return cast(
            "Callable[[PipelineConfig, Path, Settings | None], ModelWorker]",
            cls,
        )(config, mach_artifact, settings)
    return cast(Callable[[PipelineConfig], ModelWorker], cls)(config)
