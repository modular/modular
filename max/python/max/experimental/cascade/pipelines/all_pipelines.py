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

Builds the :class:`GenAIPipeline` for a :class:`PipelineArgs` on the engine
``max serve``'s engine selection picked
(:func:`~max.pipelines.lib.serve_engine.select_engine`). Text generation on
Mach serves through :class:`CommonTextGenPipeline`; on the Python engine it
serves through the standard server's request handling, unless the
architecture declares another cascade pipeline
(:attr:`~max.pipelines.lib.registry.SupportedArchitecture.cascade_pipeline_factory`).
The resulting pipeline's interfaces (see ``serve.all_routes``) determine
which HTTP routes it serves.

The ``dummy_textgen`` and ``dummy_imgen`` model paths are in-process test
fixtures with no Hugging Face config, so they are selected by an exact
model-path match on the raw arguments and never construct a config or touch
the registry.
"""

from __future__ import annotations

import asyncio
import importlib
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
from max.experimental.cascade.workers.model_worker import ModelWorker
from max.pipelines.architectures import register_all_models
from max.pipelines.lib import PIPELINE_REGISTRY, PipelineArgs
from max.pipelines.lib.config import PipelineConfig
from max.pipelines.lib.pipeline_args import (
    CASCADE_ECHO_PREFIX,
    CASCADE_LOCAL_MODEL_PATHS,
)
from max.pipelines.lib.serve_engine import Engine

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
_MACH_MODEL_WORKER = "max.experimental.cascade.mach.mach_model_worker"


def _mach_model_worker() -> type[ModelWorker]:
    """Returns the Mach model worker class."""
    model = importlib.import_module(_MACH_MODEL_WORKER).MachModelWorker
    assert isinstance(model, type) and issubclass(model, ModelWorker)
    return model


async def build_pipeline(
    args: PipelineArgs,
    settings: Settings | None = None,
    mach_artifact: Path | None = None,
    *,
    engine: Engine,
) -> GenAIPipeline:
    """Build the cascade pipeline described by *args* on *engine*.

    Dummy fixtures (``dummy_textgen`` / ``dummy_imgen``) are matched by exact
    model path and need no resolution. An ``echo:<repo-id>`` path builds an
    :class:`EchoTextGenPipeline` for ``<repo-id>``'s real tokenizer with the
    model worker replaced by a token-echoing worker -- no config is ever
    constructed and no weights are downloaded, so it measures cascade
    framework overhead without a model forward pass. Every other model is
    constructed into a :class:`PipelineConfig` via
    :meth:`PipelineConfig.from_args` -- the same construction boundary
    ``max.serve``'s entrypoints use.

    Config construction and model-factory construction happen here, exactly
    where ``max.serve``'s API process does them:
    :meth:`PipelineConfig.from_args` builds and validates the config, and
    ``retrieve_factory`` (invoked while the pipeline constructs its workers)
    runs memory planning and returns the picklable factory the model worker
    invokes. That factory (and the tokenizer's eos set) is bound onto any
    :class:`MAXModelWorker` in the pipeline. The constructed config is never
    mutated again downstream, so workers never construct or resolve it
    themselves.

    Args:
        args: The flat pipeline arguments, typically constructed by
            :meth:`PipelineArgs.from_flat_kwargs` from the ``max serve``
            flags. ``args.tokenizer_impl`` names the
            ``TokenizerWorker`` subclass the text-gen pipelines use, as
            ``"module.path:ClassName"``. An unset tokenizer is the Rust
            tokenizer for a model it serves and HuggingFace's otherwise.
        settings: The server settings the model worker's queue caps, heartbeat,
            and telemetry read. ``None`` builds them from the environment, as
            a test or library caller does.
        mach_artifact: The pipeline artifact the Mach model worker boots,
            which ``max serve``'s engine selection exported. Required for
            ``"mach"``.
        engine: The engine ``max serve``'s engine selection picked.
            ``"mach"`` serves the common text-generation pipeline on the Mach
            model worker. ``"python"`` serves the architecture's cascade
            pipeline when it declares one, and otherwise
            :class:`LegacyServePipeline`, the standard server's request
            handling.

    Raises:
        ValueError: If no model is specified, *engine* is ``"mach"`` with no
            *mach_artifact*, or ``tokenizer_impl`` is set for an
            architecture's own cascade pipeline, which cannot use it.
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

    if engine == "mach":
        if mach_artifact is None:
            raise ValueError(
                "The Mach model worker boots the pipeline artifact max serve"
                " exports; pass mach_artifact."
            )
        # Mach decides capture for itself, so its worker gets the serve flag
        # as given. Resolution turns an unset flag off for architectures the
        # Python engine can't capture, which would turn Mach's capture off
        # too. A synthesized device graph cannot run under stream capture, so
        # synthesis keeps the resolved capture off.
        config = config.model_copy(
            update={
                "runtime": config.runtime.model_copy(
                    update={
                        "device_graph_capture": (
                            False
                            if config.runtime.experimental_device_graph_synthesis
                            else args.runtime.device_graph_capture
                        )
                    }
                )
            }
        )
        return _mach_textgen(config, args, settings, mach_artifact)

    arch = PIPELINE_REGISTRY.architecture_for_config(config)
    factory = None if arch is None else arch.cascade_pipeline_factory
    if factory is None:
        logger.info(
            "Serving %s on the MAX model worker with the standard server's "
            "request handling",
            model_path,
        )
        return await asyncio.to_thread(LegacyServePipeline.from_args, args)
    if args.tokenizer_impl is not None:
        raise ValueError(
            f"--tokenizer-impl {args.tokenizer_impl!r} is only supported for"
            f" the common text-generation pipeline, not {model_path!r}."
        )

    built = factory(config)
    assert isinstance(built, GenAIPipeline)
    built.model_name = config.models.model_name
    return built


def _mach_textgen(
    config: PipelineConfig,
    args: PipelineArgs,
    settings: Settings | None,
    mach_artifact: Path,
) -> CommonTextGenPipeline:
    """Builds the common text-generation pipeline on the Mach model worker."""
    pipeline = CommonTextGenPipeline(
        config,
        args.tokenizer_impl,
        _mach_model_worker(),
        settings,
        mach_artifact,
    )
    pipeline.model_name = config.models.model_name
    pipeline.structured_output_enabled = (
        config.sampling.enable_structured_output
    )
    if not pipeline.plans_constraints:
        pipeline.structured_output_unsupported = (
            f"response_format is not supported by the "
            f"{type(pipeline.model).__name__} model worker without a "
            "FormatSpec document in its artifact. Pass --legacy to serve on "
            "the Python engine."
        )
    return pipeline
