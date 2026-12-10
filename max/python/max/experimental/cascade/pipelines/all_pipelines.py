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
"""Top-level pipeline dispatch helpers for cascade.

Selects and builds the correct :class:`GenAIPipeline` for a
:class:`PipelineArgs` by constructing a :class:`PipelineConfig` via
:meth:`PipelineConfig.from_args`, resolving the model's architecture against
the MAX :obj:`~max.pipelines.PIPELINE_REGISTRY`, and building the cascade
pipeline class the architecture declares
(:attr:`~max.pipelines.lib.registry.SupportedArchitecture.cascade_pipeline_factory`).
There is no task-based routing: the resulting pipeline's interfaces (see
``serve.all_routes``) determine which HTTP routes it serves.

The ``dummy_textgen`` and ``dummy_imgen`` model paths are in-process test
fixtures with no Hugging Face config, so they are selected by an exact
model-path match on the raw arguments and never construct a config or touch
the registry.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING

from max.experimental.cascade.interfaces.pipeline import GenAIPipeline
from max.experimental.cascade.pipelines.common_textgen import (
    CommonTextGenPipeline,
)
from max.experimental.cascade.pipelines.dummy_imgen import (
    build_dummy_imgen_pipeline,
)
from max.experimental.cascade.pipelines.dummy_textgen import (
    build_dummy_textgen_pipeline,
)
from max.experimental.cascade.pipelines.echo_textgen import EchoTextGenPipeline
from max.experimental.cascade.pipelines.legacy_serve import LegacyServePipeline
from max.experimental.cascade.workers.max_model_worker import MAXModelWorker
from max.experimental.cascade.workers.model_worker import ModelWorker
from max.experimental.cascade.workers.tokenizer_worker import TokenizerWorker
from max.pipelines.architectures import register_all_models
from max.pipelines.lib import PIPELINE_REGISTRY, PipelineArgs, serve_engine
from max.pipelines.lib.arch_lookup import ServeEngine
from max.pipelines.lib.config import PipelineConfig
from max.pipelines.lib.pipeline_args import (
    CASCADE_ECHO_PREFIX,
    CASCADE_LOCAL_MODEL_PATHS,
)
from max.pipelines.lib.registry import SupportedArchitecture

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from max.serve.config import Settings

# Dummy pipelines are in-process test fixtures selected by an exact model-path
# sentinel; they have no Hugging Face config and never hit the registry. The
# keys must match ``CASCADE_LOCAL_MODEL_PATHS``, which is how the argument
# layer skips the Hugging Face manifest probe for them.
_DUMMY_BUILDERS: dict[str, Callable[[], Awaitable[GenAIPipeline]]] = {
    "dummy_textgen": build_dummy_textgen_pipeline,
    "dummy_imgen": build_dummy_imgen_pipeline,
}
assert set(_DUMMY_BUILDERS) == CASCADE_LOCAL_MODEL_PATHS, (
    "The dummy builders and the model paths that skip the Hugging Face probe "
    "must name the same fixtures."
)

# An ``echo:<repo-id>`` model path selects the echo text-gen pipeline: the real
# tokenizer for ``<repo-id>`` paired with a token-echoing worker in place of the
# model. Like the dummy sentinels, selection lives entirely in the model path,
# so no separate flag threads through the serve CLI and dispatcher.
_ECHO_PREFIX = CASCADE_ECHO_PREFIX

# The Mach workers ship only in builds that carry the Mach engine; the
# open-source build currently leaves the package out, so it is imported
# by name.
_MACH_PACKAGE = "max.experimental.cascade.mach"


def mach_unavailable_reason() -> str | None:
    """Returns why this build cannot serve on Mach, or ``None`` if it can.

    Returns:
        ``None`` when the build carries the Mach workers and a runtime that
        registers them, otherwise a short reason for a log line or an error.

    Raises:
        RuntimeError: If the build carries the Mach runtime but it fails to
            load.
    """
    availability_module = f"{_MACH_PACKAGE}.availability"
    try:
        spec = importlib.util.find_spec(availability_module)
    except ModuleNotFoundError:
        spec = None
    if spec is None:
        return "Mach is not part of this build"
    reason = importlib.import_module(
        availability_module
    ).mach_unavailable_reason()
    assert reason is None or isinstance(reason, str)
    return reason


def _mach_model_worker(arch: SupportedArchitecture) -> type[ModelWorker] | None:
    """Picks the Mach model worker for *arch*, or ``None`` to keep MAX's.

    Args:
        arch: The architecture being served.

    Returns:
        The model worker class that serves on Mach, or ``None`` when Mach is
        unavailable and *arch* can run on the MAX model worker.

    Raises:
        ValueError: If *arch* runs only on Mach and Mach is unavailable.
        RuntimeError: If the build carries the Mach runtime but it fails to
            load.
    """
    reason = mach_unavailable_reason()
    if reason is not None:
        if arch.engine is ServeEngine.MACH_ONLY:
            raise ValueError(
                f"{arch.name} runs only on Mach, and Mach is unavailable: "
                f"{reason}"
            )
        logger.info("Serving %s on the MAX model worker: %s", arch.name, reason)
        return None
    model = importlib.import_module(
        f"{_MACH_PACKAGE}.mach_model_worker"
    ).MachModelWorker
    assert isinstance(model, type) and issubclass(model, ModelWorker)
    return model


def _export_mach_artifact(args: PipelineArgs, config: PipelineConfig) -> Path:
    """Returns *config*'s cached pipeline artifact, exporting it on a miss.

    ``max serve`` exports while picking the engine and passes the artifact
    in; a caller that builds the pipeline directly gets it here.
    """
    # Imported here: only a Mach pick exports.
    from max._artifact.export import SubprocessExporter

    artifact, cached = serve_engine.mach_artifact(
        args, config, SubprocessExporter()
    )
    logger.info(
        "Mach worker boots %s artifact %s",
        "cached" if cached else "exported",
        artifact,
    )
    return artifact


def _resolve_architecture(config: PipelineConfig) -> SupportedArchitecture:
    """Resolve the ``SupportedArchitecture`` for *config*'s main model.

    Registers the built-in architectures (idempotent), reads the architecture
    class name from the model's Hugging Face config, and looks it up in the
    MAX registry.

    Args:
        config: Fully-specified ``PipelineConfig`` for a real (non-dummy) model.

    Raises:
        ValueError: If the architecture is unknown to the MAX registry.
    """
    architecture_name = config.models.main_architecture_name
    arch = PIPELINE_REGISTRY.retrieve_architecture(
        architecture_name=architecture_name,
        prefer_module_v3=config.runtime.prefer_module_v3,
    )
    if arch is None:
        raise ValueError(
            f"No MAX architecture found for {architecture_name!r}."
        )
    return arch


async def build_pipeline(
    args: PipelineArgs,
    settings: Settings | None = None,
    mach_artifact: Path | None = None,
    *,
    engine: str | None = None,
) -> GenAIPipeline:
    """Build the cascade pipeline described by *args*.

    Selection is driven entirely by the model path, read from the raw
    arguments. Dummy fixtures (``dummy_textgen`` / ``dummy_imgen``) are
    matched by exact model path and need no resolution. An ``echo:<repo-id>``
    path builds an :class:`EchoTextGenPipeline` for ``<repo-id>``'s real
    tokenizer with the model worker replaced by a token-echoing worker -- no
    config is ever constructed and no weights are downloaded, so it measures
    cascade framework overhead without a model forward pass. Every other model
    is constructed into a :class:`PipelineConfig` via
    :meth:`PipelineConfig.from_args` -- the same construction boundary
    ``max.serve``'s entrypoints use -- then resolved against the MAX
    architectures registry, and its
    :attr:`~max.pipelines.lib.registry.SupportedArchitecture.cascade_pipeline_factory`
    class is constructed from the config.

    Config construction and model-factory construction happen here, exactly
    where ``max.serve``'s API process does them:
    :meth:`PipelineConfig.from_args` builds and validates the config, and
    ``retrieve_factory`` (invoked while the pipeline constructs its workers)
    runs memory planning and returns the picklable factory the model worker
    invokes. That factory (and the tokenizer's eos set) is bound onto any
    :class:`MAXModelWorker` in the pipeline. Callers just pass the raw
    ``args`` and get back a deployable pipeline; the constructed config is
    never mutated again downstream, so workers never construct or resolve it
    themselves.

    Args:
        args: The flat pipeline arguments, typically constructed by
            :meth:`PipelineArgs.from_flat_kwargs` from the ``max serve``
            flags. ``args.tokenizer_impl`` names the
            ``TokenizerWorker`` subclass the text-gen pipelines use, as
            ``"module.path:ClassName"``. ``args.model_worker_impl`` likewise
            names the ``ModelWorker`` subclass the common text-generation
            pipeline uses. When both are ``None`` (the default), the common
            text-generation pipeline serves on the Mach model worker if the
            build can (see :func:`mach_unavailable_reason`), and otherwise on
            the MAX Serve model worker; the tokenizer is the Mach fast
            tokenizer for a model it serves and HuggingFace's otherwise. A
            Mach-only architecture takes the Mach model worker unless
            ``model_worker_impl`` is set, even when only ``tokenizer_impl``
            is.
        settings: The server settings the model worker's queue caps, heartbeat,
            and telemetry read. ``None`` builds them from the environment, as
            a test or library caller does.
        mach_artifact: The pipeline artifact ``max serve``'s engine
            selection exported for this config, which the Mach model worker
            boots from. ``None`` exports one when the worker opens.
        engine: The engine ``max serve``'s engine selection picked.
            ``"mach"`` serves the common text-generation pipeline on the Mach
            model worker. ``"python"`` serves on the MAX model worker: through
            the common text-generation pipeline when ``tokenizer_impl`` or
            ``model_worker_impl`` names a cascade worker, and otherwise
            through :class:`LegacyServePipeline`, the standard server's
            request handling. ``None`` keeps the pick here: the common
            text-generation pipeline on Mach when the build can, and
            :class:`LegacyServePipeline` for an architecture with no cascade
            pipeline.

    Raises:
        ValueError: If no model is specified, if ``tokenizer_impl`` or
            ``model_worker_impl`` is set for a pipeline that cannot use it, or
            if the architecture runs only on Mach and Mach is unavailable.
        NotImplementedError: If *engine* is ``"mach"``, there is no
            *mach_artifact*, and the architecture declares no cascade
            pipeline.
    """
    model_path = args.model_path
    if not model_path:
        raise ValueError(
            "No models specified. Pass a model path via --model-path <repo-id>."
        )

    if dummy_builder := _DUMMY_BUILDERS.get(model_path):
        pipeline = await dummy_builder()
        pipeline.model_name = model_path
        return pipeline

    if model_path.startswith(_ECHO_PREFIX):
        pipeline = EchoTextGenPipeline(
            model_path.removeprefix(_ECHO_PREFIX), args.tokenizer_impl
        )
        pipeline.model_name = model_path
        return pipeline

    # We need to call register models explicitly instead of having it run when
    # importing max.pipelines.architectures, because we have cascade as a library
    # to be able to be exported to multiple Bazel targets.
    register_all_models()

    config = PipelineConfig.from_args(args)

    arch = _resolve_architecture(config)
    factory = arch.cascade_pipeline_factory
    # A max export artifact records its graphs and inputs, so Mach serves
    # any text-generation architecture from one, with or without a factory.
    if factory is None and engine == "mach" and mach_artifact is not None:
        factory = CommonTextGenPipeline
    overridden = (
        args.tokenizer_impl is not None or args.model_worker_impl is not None
    )
    if (
        factory in (None, CommonTextGenPipeline)
        and engine != "mach"
        and not overridden
        and (engine == "python" or factory is None)
    ):
        logger.info(
            "Serving %s on the MAX model worker with the standard server's "
            "request handling",
            arch.name,
        )
        legacy = await asyncio.to_thread(LegacyServePipeline.from_args, args)
        return legacy
    if factory is None:
        raise NotImplementedError(
            f"Architecture {arch.name!r} (model {model_path!r}) has no cascade "
            "pipeline. Set cascade_pipeline_factory on its "
            "SupportedArchitecture to enable cascade serving."
        )

    if factory is CommonTextGenPipeline:
        tokenizer_impl: str | type[TokenizerWorker] | None = args.tokenizer_impl
        model_worker_impl: str | type[ModelWorker] | None = (
            args.model_worker_impl
        )
        mach_only = arch.engine is ServeEngine.MACH_ONLY
        # An explicit --model-worker-impl wins. Otherwise a Mach-only
        # architecture always takes the Mach model worker, even when only
        # the tokenizer is overridden. An unset tokenizer is picked per model
        # by ``make_tokenizer_worker``.
        artifact = None
        if (
            engine != "python"
            and model_worker_impl is None
            and (tokenizer_impl is None or mach_only)
        ):
            if mach_model_worker := _mach_model_worker(arch):
                model_worker_impl = mach_model_worker
                artifact = mach_artifact or _export_mach_artifact(args, config)
                # Mach decides capture for itself, so its worker gets the
                # serve flag as given. Resolution turns an unset flag off for
                # architectures the Python engine can't capture, which
                # would turn Mach's capture off too.
                config = config.model_copy(
                    update={
                        "runtime": config.runtime.model_copy(
                            update={
                                "device_graph_capture": (
                                    args.runtime.device_graph_capture
                                )
                            }
                        )
                    }
                )
        pipeline = CommonTextGenPipeline(
            config, tokenizer_impl, model_worker_impl, settings, artifact
        )
        pipeline.model_name = config.models.model_name
        pipeline.structured_output_enabled = (
            config.sampling.enable_structured_output
        )
        if not (
            isinstance(pipeline.model, MAXModelWorker)
            or pipeline.plans_constraints
        ):
            pipeline.structured_output_unsupported = (
                f"response_format is not supported by the "
                f"{type(pipeline.model).__name__} model worker without a "
                "FormatSpec document in its artifact. Serve the model with "
                "--no-cascade to use schema-constrained responses."
            )
        return pipeline
    for flag, value in (
        ("--tokenizer-impl", args.tokenizer_impl),
        ("--model-worker-impl", args.model_worker_impl),
    ):
        if value is not None:
            raise ValueError(
                f"{flag} {value!r} is only supported for the common "
                f"text-generation pipeline, not {arch.name!r}."
            )

    built = factory(config)
    assert isinstance(built, GenAIPipeline)
    built.model_name = config.models.model_name
    return built
