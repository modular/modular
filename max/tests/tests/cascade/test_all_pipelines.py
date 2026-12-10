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
"""Tests for cascade pipeline dispatch in ``all_pipelines``.

Covers the two dispatch paths ``build_pipeline`` exposes: exact-match dummy
fixtures, and architecture-driven selection via
``SupportedArchitecture.cascade_pipeline_factory``. The architecture-driven
cases stub ``_resolve_architecture`` so no Hugging Face config is downloaded,
while a dedicated test exercises the real registry wiring (a text-generation
architecture declares the common text pipeline class).
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import importlib.machinery
import json
import logging
import sys
from collections.abc import AsyncIterable, AsyncIterator, Iterator, Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import ClassVar, Literal, cast
from unittest.mock import patch

import numpy as np
import pytest
from max.experimental.cascade import LocalRuntime
from max.experimental.cascade.core import (
    InvalidRequestError,
    Worker,
    worker_method,
)
from max.experimental.cascade.interfaces.gen_ai import (
    ChatMessage,
    GenAIChunk,
    GenAIImageChunk,
    GenAIReasoningChunk,
    GenAIRequest,
    GenAIStreamMetadata,
    GenAITextChunk,
    GenAITool,
    GenAIToolCall,
    Modality,
    RawTextChunk,
    TextGenOptions,
)
from max.experimental.cascade.pipelines import all_pipelines, common_textgen
from max.experimental.cascade.pipelines.common_textgen import (
    CommonTextGenPipeline,
    chat_parser_config,
)
from max.experimental.cascade.pipelines.dummy_imgen import DummyImageGenPipeline
from max.experimental.cascade.pipelines.dummy_textgen import (
    DummyTextGenPipeline,
)
from max.experimental.cascade.pipelines.echo_textgen import EchoTextGenPipeline
from max.experimental.cascade.pipelines.legacy_serve import LegacyServePipeline
from max.experimental.cascade.serve.openai_chat_pipeline import (
    to_gen_ai_request,
)
from max.experimental.cascade.workers import max_tokenizer
from max.experimental.cascade.workers.format_spec_parser import (
    FormatPlan,
    FormatSpecParser,
)
from max.experimental.cascade.workers.max_model_worker import (
    MAXModelWorker,
    _eos_tracker,
    _sampling_params_input,
    make_model_worker,
)
from max.experimental.cascade.workers.max_tokenizer import (
    MAXTokenizer,
    make_tokenizer_worker,
)
from max.experimental.cascade.workers.model_worker import (
    Int32Array,
    ModelWorker,
    TokenStreamItem,
)
from max.experimental.cascade.workers.tokenizer_worker import (
    TokenizerWorker,
    stream_incremental_text,
)
from max.pipelines.architectures import register_all_models
from max.pipelines.architectures.gemma4.reasoning import Gemma4ReasoningParser
from max.pipelines.architectures.laguna.reasoning import LagunaReasoningParser
from max.pipelines.context import (
    SamplingParams,
    SamplingParamsGenerationConfigDefaults,
    TextContext,
    TokenBuffer,
)
from max.pipelines.lib import (
    PIPELINE_REGISTRY,
    PipelineArgs,
    PipelineRuntimeConfig,
    serve_engine,
)
from max.pipelines.lib.arch_lookup import ServeEngine
from max.pipelines.lib.config import PipelineConfig
from max.pipelines.lib.reasoning import get_parser_cls as reasoning_parser_cls
from max.pipelines.lib.reasoning import register as register_reasoning_parser
from max.pipelines.modeling.types import (
    ParsedReasoningDelta,
    PipelineTask,
    ReasoningParser,
)
from max.pipelines.sampling import SamplingConfig, ToolCallPolicy
from max.serve.config import Settings
from max.serve.schemas.openai import CreateChatCompletionRequest


class _StubReasoningParser(ReasoningParser):
    """Never instantiated: these stubs exist to declare (or omit) delimiters."""

    def stream(
        self,
        delta_token_ids: Sequence[int],
        is_currently_reasoning: bool = True,
    ) -> ParsedReasoningDelta:
        raise NotImplementedError


@register_reasoning_parser("_test_no_delimiters")
class _NoDelimiterParser(_StubReasoningParser):
    """Stands in for a parser written only for the token domain."""


@register_reasoning_parser("_test_half_declared_delimiters")
class _HalfDeclaredParser(_StubReasoningParser):
    """Declares a closing delimiter with no opening one."""

    REASONING_END: ClassVar[str | None] = "</think>"


class _StubModelWorker(ModelWorker):
    """Model worker named by ``model_worker_impl`` in these tests."""

    seen: ClassVar[list[TextGenOptions]] = []

    def __init__(
        self,
        config: PipelineConfig,
        artifact: Path | None = None,
        settings: Settings | None = None,
    ) -> None:
        super().__init__(deploy_hints=["rust"])
        self.config = config
        self.artifact = artifact
        self.settings = settings

    @worker_method()
    async def decode(
        self, options: TextGenOptions, tokens: Int32Array
    ) -> AsyncIterator[TokenStreamItem]:
        self.seen.append(options)
        yield tokens


_STUB_MODEL_WORKER = f"{__name__}:_StubModelWorker"


def _rendered_kwargs(chat_template_kwargs: dict[str, object] | None) -> str:
    """Spells the chat-template kwargs the stub tokenizers put in the prompt."""
    return json.dumps(chat_template_kwargs) if chat_template_kwargs else ""


class _CodePointTokenizer(TokenizerWorker):
    """Offline tokenizer: one token per character, its Unicode code point."""

    def __init__(self, model_path: str, artifact: Path | None = None) -> None:
        super().__init__(deploy_hints=["cpu"])
        self.model_path = model_path
        self.artifact = artifact

    @worker_method()
    async def encode(
        self,
        messages: list[ChatMessage],
        chat_template_kwargs: dict[str, object] | None,
    ) -> Int32Array:
        text = _rendered_kwargs(chat_template_kwargs) + "".join(
            part.text
            for message in messages
            for part in message.content
            if isinstance(part, GenAITextChunk)
        )
        return np.array([ord(char) for char in text], dtype=np.int32)

    @worker_method()
    async def encode_prompt(self, prompt: str) -> Int32Array:
        return np.array([ord(char) for char in prompt], dtype=np.int32)

    @worker_method()
    async def decode(
        self, tokens: Int32Array, skip_special_tokens: bool
    ) -> str:
        return "".join(map(chr, tokens.tolist()))

    @worker_method()
    async def decode_stream(
        self,
        token_iter: AsyncIterable[TokenStreamItem],
        skipped_special_ids: list[int] | None,
    ) -> AsyncIterator[RawTextChunk | GenAIStreamMetadata]:
        async for piece in stream_incremental_text(
            token_iter, lambda ids: "".join(map(chr, ids))
        ):
            yield piece


class _FixedReplyModelWorker(ModelWorker):
    """Generates the code points of a fixed reply, ignoring the prompt."""

    REPLY: ClassVar[str] = "from the custom worker"

    def __init__(self, config: PipelineConfig) -> None:
        super().__init__(deploy_hints=["gpu"])

    @worker_method()
    async def decode(
        self, options: TextGenOptions, tokens: Int32Array
    ) -> AsyncIterator[TokenStreamItem]:
        for char in self.REPLY:
            yield np.array([ord(char)], dtype=np.int32)


class _EchoModelWorker(ModelWorker):
    """Generates the prompt tokens back, so the output shows the prompt."""

    def __init__(self, config: PipelineConfig) -> None:
        super().__init__(deploy_hints=["gpu"])

    @worker_method()
    async def decode(
        self, options: TextGenOptions, tokens: Int32Array
    ) -> AsyncIterator[TokenStreamItem]:
        yield tokens


class _ToolMenuTokenizer(_CodePointTokenizer):
    """Prefixes the prompt with a marker when the tool menu is rendered."""

    @worker_method()
    async def encode_with_tools(
        self,
        messages: list[ChatMessage],
        tools: list[GenAITool],
        chat_template_kwargs: dict[str, object] | None,
    ) -> Int32Array:
        text = (
            "TOOLS:"
            + _rendered_kwargs(chat_template_kwargs)
            + "".join(
                part.text
                for message in messages
                for part in message.content
                if isinstance(part, GenAITextChunk)
            )
        )
        return np.array([ord(char) for char in text], dtype=np.int32)


class _SettingsSpyModelWorker(MAXModelWorker):
    """Records the settings it was built with, without loading a model."""

    def __init__(
        self, config: PipelineConfig, settings: Settings | None = None
    ) -> None:
        ModelWorker.__init__(self, deploy_hints=["gpu"])
        self.received_settings = settings


class _PolicySpyTokenizer(MAXTokenizer):
    """Records the tool-call policy it was built with."""

    def __init__(
        self, model_path: str, tool_call_policy: ToolCallPolicy | None = None
    ) -> None:
        super().__init__(model_path, tool_call_policy)
        self.policy = tool_call_policy


def _args(
    model_path: str,
    tokenizer_impl: str | None = None,
    model_worker_impl: str | None = None,
) -> PipelineArgs:
    """Build raw pipeline args for construction-only (no-download) tests."""
    return PipelineArgs(
        model_path=model_path,
        tokenizer_impl=tokenizer_impl,
        model_worker_impl=model_worker_impl,
    )


@pytest.mark.asyncio
async def test_build_pipeline_dummy_textgen() -> None:
    pipeline = await all_pipelines.build_pipeline(_args("dummy_textgen"))
    assert isinstance(pipeline, DummyTextGenPipeline)


@pytest.mark.asyncio
async def test_build_pipeline_dummy_imgen() -> None:
    pipeline = await all_pipelines.build_pipeline(_args("dummy_imgen"))
    assert isinstance(pipeline, DummyImageGenPipeline)


@pytest.mark.asyncio
async def test_build_pipeline_echo() -> None:
    # An ``echo:`` model-path prefix skips config construction and architecture
    # resolution entirely (no network), building an echo pipeline for the
    # remaining tokenizer path.
    pipeline = await all_pipelines.build_pipeline(
        _args("echo:some-org/some-llm")
    )
    assert isinstance(pipeline, EchoTextGenPipeline)
    assert pipeline.tokenizer.model_path == "some-org/some-llm"


# Stands in for the Mach package, which these tests' runfiles leave out.
# Nothing is importable under it until a test installs stub modules there.
_FAKE_MACH_PACKAGE = "_cascade_test_mach"


def _stub_llama_arch(
    monkeypatch: pytest.MonkeyPatch, mach_only: bool = False
) -> None:
    """Route dispatch to the real Llama arch, stubbing arch resolution and
    ``retrieve_factory`` so tests never hit the network.

    The build looks as if it has no Mach until a test calls
    :func:`_install_mach`.
    """
    register_all_models()
    arch = PIPELINE_REGISTRY.retrieve_architecture("LlamaForCausalLM")
    assert arch is not None
    if mach_only:
        arch = dataclasses.replace(arch, engine=ServeEngine.MACH_ONLY)
    monkeypatch.setattr(all_pipelines, "_MACH_PACKAGE", _FAKE_MACH_PACKAGE)
    monkeypatch.setattr(
        all_pipelines, "_resolve_architecture", lambda config: arch
    )
    monkeypatch.setattr(
        all_pipelines.PIPELINE_REGISTRY,
        "retrieve_factory",
        lambda config: SimpleNamespace(
            tokenizer=SimpleNamespace(eos_token_ids=set()),
            factory=lambda: None,
            memory_plan=None,
        ),
    )


def _stub_module(
    monkeypatch: pytest.MonkeyPatch, name: str, **attrs: object
) -> None:
    module = ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None)
    for attr, value in attrs.items():
        setattr(module, attr, value)
    monkeypatch.setitem(sys.modules, name, module)


class _FastCodePointTokenizer(_CodePointTokenizer):
    """Stands in for the Mach fast tokenizer, with its constructor."""

    def __init__(
        self,
        model_path: str,
        tool_call_policy: object = None,
        artifact: Path | None = None,
        hf: max_tokenizer.HFTokenizerOptions | None = None,
    ) -> None:
        super().__init__(model_path, artifact)
        self.hf = hf


_MACH_ARTIFACT = Path("/cache/model.m")


def _install_mach(monkeypatch: pytest.MonkeyPatch, reason: str | None) -> None:
    """Installs a Mach package whose availability check returns *reason*.

    Its tokenizer and model workers are the offline stand-ins
    :class:`_CodePointTokenizer` and :class:`_StubModelWorker`.
    """
    _stub_module(
        monkeypatch,
        f"{_FAKE_MACH_PACKAGE}.availability",
        mach_unavailable_reason=lambda: reason,
    )
    fast_tokenizer = ModuleType("fast_tokenizer_worker")
    fast_tokenizer.FastTokenizer = _FastCodePointTokenizer  # type: ignore[attr-defined]
    fast_tokenizer.serves = lambda model_path, artifact, revision: True  # type: ignore[attr-defined]
    monkeypatch.setattr(
        max_tokenizer, "_fast_tokenizer_module", lambda: fast_tokenizer
    )
    monkeypatch.setattr(
        all_pipelines,
        "_export_mach_artifact",
        lambda args, config: _MACH_ARTIFACT,
    )
    _stub_module(
        monkeypatch,
        f"{_FAKE_MACH_PACKAGE}.mach_model_worker",
        MachModelWorker=_StubModelWorker,
    )
    # These artifacts are only paths, so none holds a FormatSpec document or
    # a vision component.
    monkeypatch.setattr(
        common_textgen, "carries_format_spec", lambda artifact: False
    )
    monkeypatch.setattr(common_textgen, "takes_images", lambda artifact: False)


@pytest.mark.asyncio
async def test_build_pipeline_uses_arch_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_llama_arch(monkeypatch)
    pipeline = await all_pipelines.build_pipeline(_args("some-org/some-llm"))
    assert isinstance(pipeline, CommonTextGenPipeline)
    assert isinstance(pipeline.model, MAXModelWorker)


@pytest.mark.asyncio
async def test_build_pipeline_arch_factory_threads_tokenizer_impl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An explicit tokenizer_impl must survive the registry-factory path
    # rather than being lost to the constructor default.
    _stub_llama_arch(monkeypatch)
    pipeline = await all_pipelines.build_pipeline(
        _args(
            "some-org/some-llm",
            "max.experimental.cascade.workers.max_tokenizer:MAXTokenizer",
        )
    )
    assert isinstance(pipeline, CommonTextGenPipeline)
    assert isinstance(pipeline.tokenizer, MAXTokenizer)


@pytest.mark.asyncio
async def test_build_pipeline_arch_factory_threads_model_worker_impl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_llama_arch(monkeypatch)
    pipeline = await all_pipelines.build_pipeline(
        _args("some-org/some-llm", model_worker_impl=_STUB_MODEL_WORKER)
    )
    assert isinstance(pipeline, CommonTextGenPipeline)
    assert isinstance(pipeline.model, _StubModelWorker)
    assert pipeline.model.config.model.model_path == "some-org/some-llm"


@pytest.mark.asyncio
async def test_build_pipeline_serves_on_mach_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_llama_arch(monkeypatch)
    _install_mach(monkeypatch, reason=None)
    pipeline = await all_pipelines.build_pipeline(_args("some-org/some-llm"))
    assert isinstance(pipeline, CommonTextGenPipeline)
    assert isinstance(pipeline.tokenizer, _CodePointTokenizer)
    assert isinstance(pipeline.model, _StubModelWorker)
    assert not pipeline.plans_constraints
    assert pipeline.structured_output_unsupported is not None
    assert "_StubModelWorker" in pipeline.structured_output_unsupported


@pytest.mark.parametrize("capture", [None, True, False])
@pytest.mark.asyncio
async def test_the_mach_worker_gets_the_capture_flag_as_given(
    monkeypatch: pytest.MonkeyPatch, capture: bool | None
) -> None:
    # Resolution turns an unset flag off here (no GPU), and for any
    # architecture the Python engine can't capture. Mach must not see that.
    _stub_llama_arch(monkeypatch)
    _install_mach(monkeypatch, reason=None)
    args = PipelineArgs(
        model_path="some-org/some-llm",
        runtime=PipelineRuntimeConfig(device_graph_capture=capture),
    )
    pipeline = await all_pipelines.build_pipeline(
        args, mach_artifact=Path("/exported/model.m")
    )
    assert isinstance(pipeline, CommonTextGenPipeline)
    assert isinstance(pipeline.model, _StubModelWorker)
    assert pipeline.model.config.runtime.device_graph_capture is capture


@pytest.mark.asyncio
async def test_build_pipeline_boots_the_artifact_max_serve_exported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_llama_arch(monkeypatch)
    _install_mach(monkeypatch, reason=None)
    exported = Path("/exported/model.m")
    settings = Settings(mw_timeout_s=5)
    pipeline = await all_pipelines.build_pipeline(
        _args("some-org/some-llm"), settings, mach_artifact=exported
    )
    assert isinstance(pipeline, CommonTextGenPipeline)
    assert isinstance(pipeline.model, _StubModelWorker)
    assert pipeline.model.artifact == exported
    assert pipeline.model.settings is settings
    assert isinstance(pipeline.tokenizer, _CodePointTokenizer)
    assert pipeline.tokenizer.artifact == exported


@pytest.mark.asyncio
async def test_build_pipeline_keeps_max_worker_without_mach_package(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _stub_llama_arch(monkeypatch)
    with caplog.at_level(logging.INFO, logger=all_pipelines.__name__):
        pipeline = await all_pipelines.build_pipeline(
            _args("some-org/some-llm")
        )
    assert isinstance(pipeline, CommonTextGenPipeline)
    assert isinstance(pipeline.tokenizer, MAXTokenizer)
    assert isinstance(pipeline.model, MAXModelWorker)
    assert pipeline.structured_output_unsupported is None
    assert (
        "Serving LlamaForCausalLM on the MAX model worker: Mach is not part "
        "of this build" in caplog.messages
    )


@pytest.mark.asyncio
async def test_build_pipeline_keeps_max_worker_when_runtime_lacks_mach(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    reason = "the cascade Rust runtime was built without the mach feature"
    _stub_llama_arch(monkeypatch)
    _install_mach(monkeypatch, reason=reason)
    with caplog.at_level(logging.INFO, logger=all_pipelines.__name__):
        pipeline = await all_pipelines.build_pipeline(
            _args("some-org/some-llm")
        )
    assert isinstance(pipeline, CommonTextGenPipeline)
    assert isinstance(pipeline.model, MAXModelWorker)
    assert (
        f"Serving LlamaForCausalLM on the MAX model worker: {reason}"
        in caplog.messages
    )


_MAX_TOKENIZER = "max.experimental.cascade.workers.max_tokenizer:MAXTokenizer"


@pytest.mark.asyncio
async def test_build_pipeline_tokenizer_impl_overrides_mach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_llama_arch(monkeypatch)
    _install_mach(monkeypatch, reason=None)
    pipeline = await all_pipelines.build_pipeline(
        _args("some-org/some-llm", _MAX_TOKENIZER)
    )
    assert isinstance(pipeline, CommonTextGenPipeline)
    assert isinstance(pipeline.tokenizer, MAXTokenizer)
    assert isinstance(pipeline.model, MAXModelWorker)


@pytest.mark.asyncio
async def test_build_pipeline_mach_only_tokenizer_impl_keeps_mach_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_llama_arch(monkeypatch, mach_only=True)
    _install_mach(monkeypatch, reason=None)
    pipeline = await all_pipelines.build_pipeline(
        _args("some-org/some-llm", _MAX_TOKENIZER)
    )
    assert isinstance(pipeline, CommonTextGenPipeline)
    assert isinstance(pipeline.tokenizer, MAXTokenizer)
    assert isinstance(pipeline.model, _StubModelWorker)


@pytest.mark.asyncio
async def test_build_pipeline_mach_only_tokenizer_impl_needs_mach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_llama_arch(monkeypatch, mach_only=True)
    with pytest.raises(ValueError, match="runs only on Mach"):
        await all_pipelines.build_pipeline(
            _args("some-org/some-llm", _MAX_TOKENIZER)
        )


@pytest.mark.asyncio
async def test_build_pipeline_mach_only_model_worker_impl_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_llama_arch(monkeypatch, mach_only=True)
    pipeline = await all_pipelines.build_pipeline(
        _args(
            "some-org/some-llm",
            model_worker_impl=(
                "max.experimental.cascade.workers.max_model_worker"
                ":MAXModelWorker"
            ),
        )
    )
    assert isinstance(pipeline, CommonTextGenPipeline)
    assert isinstance(pipeline.model, MAXModelWorker)


@pytest.mark.asyncio
async def test_build_pipeline_mach_only_arch_serves_on_mach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_llama_arch(monkeypatch, mach_only=True)
    _install_mach(monkeypatch, reason=None)
    pipeline = await all_pipelines.build_pipeline(_args("some-org/some-llm"))
    assert isinstance(pipeline, CommonTextGenPipeline)
    assert isinstance(pipeline.model, _StubModelWorker)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("installed_reason", "reason"),
    [
        (None, "Mach is not part of this build"),
        (
            "the cascade Rust runtime was built without the mach feature",
            "the cascade Rust runtime was built without the mach feature",
        ),
    ],
)
async def test_build_pipeline_mach_only_arch_never_falls_back(
    monkeypatch: pytest.MonkeyPatch, installed_reason: str | None, reason: str
) -> None:
    _stub_llama_arch(monkeypatch, mach_only=True)
    if installed_reason is not None:
        _install_mach(monkeypatch, reason=installed_reason)
    with pytest.raises(
        ValueError,
        match=f"LlamaForCausalLM runs only on Mach, and Mach is unavailable: "
        f"{reason}",
    ):
        await all_pipelines.build_pipeline(_args("some-org/some-llm"))


@pytest.mark.asyncio
async def test_build_pipeline_rejects_model_worker_impl_for_other_pipelines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the common text-generation pipeline uses ``model_worker_impl``."""
    stub_arch = SimpleNamespace(
        name="SomeForCausalLM", cascade_pipeline_factory=DummyTextGenPipeline
    )
    monkeypatch.setattr(
        all_pipelines, "_resolve_architecture", lambda config: stub_arch
    )
    with pytest.raises(ValueError, match="--model-worker-impl"):
        await all_pipelines.build_pipeline(
            _args("some-org/some-model", model_worker_impl=_STUB_MODEL_WORKER)
        )


@pytest.mark.asyncio
async def test_common_textgen_generates_through_custom_model_worker() -> None:
    """``model_worker_impl`` swaps the model worker the pipeline decodes with."""
    pipeline = CommonTextGenPipeline(
        PipelineConfig.from_args(_args("some-org/some-llm")),
        tokenizer_impl=f"{__name__}:_CodePointTokenizer",
        model_worker_impl=f"{__name__}:_FixedReplyModelWorker",
    )
    request = GenAIRequest(
        messages=[ChatMessage.text("user", "hello")],
        text=TextGenOptions(num_tokens=64),
    )
    async with LocalRuntime() as runtime:
        await pipeline.deploy(runtime)
        chunks = [chunk async for chunk in pipeline.generate(request)]

    assert all(isinstance(chunk, GenAITextChunk) for chunk in chunks)
    assert (
        "".join(
            chunk.text for chunk in chunks if isinstance(chunk, GenAITextChunk)
        )
        == _FixedReplyModelWorker.REPLY
    )


def test_make_model_worker_requires_module_and_class() -> None:
    config = PipelineConfig.from_args(_args("some-org/some-llm"))
    with pytest.raises(ValueError, match=r"module\.path:ClassName"):
        make_model_worker(config, "no_class_name")


def test_make_model_worker_requires_a_model_worker() -> None:
    config = PipelineConfig.from_args(_args("some-org/some-llm"))
    with pytest.raises(TypeError, match="expected a ModelWorker subclass"):
        make_model_worker(
            config,
            "max.experimental.cascade.workers.max_tokenizer:MAXTokenizer",
        )


def test_make_model_worker_accepts_a_class() -> None:
    config = PipelineConfig.from_args(_args("some-org/some-llm"))
    worker = make_model_worker(config, _StubModelWorker)
    assert isinstance(worker, _StubModelWorker)
    assert worker.config is config


def test_make_tokenizer_worker_accepts_a_class() -> None:
    worker = make_tokenizer_worker("some-org/some-llm", _CodePointTokenizer)
    assert isinstance(worker, _CodePointTokenizer)
    assert worker.model_path == "some-org/some-llm"


@pytest.mark.parametrize(
    "impl", [_SettingsSpyModelWorker, f"{__name__}:_SettingsSpyModelWorker"]
)
def test_explicit_max_model_worker_gets_the_settings(
    impl: str | type[ModelWorker],
) -> None:
    config = PipelineConfig.from_args(_args("some-org/some-llm"))
    settings = Settings(max_queue_size=3)
    worker = make_model_worker(config, impl, settings)
    assert isinstance(worker, _SettingsSpyModelWorker)
    assert worker.received_settings is settings


@pytest.mark.parametrize(
    "impl", [_PolicySpyTokenizer, f"{__name__}:_PolicySpyTokenizer"]
)
def test_explicit_max_tokenizer_gets_the_tool_call_policy(
    impl: str | type[TokenizerWorker],
) -> None:
    policy = ToolCallPolicy.FORCE_STRICT_TRUE_AND_BEST_EFFORT
    worker = make_tokenizer_worker("some-org/some-llm", impl, policy)
    assert isinstance(worker, _PolicySpyTokenizer)
    assert worker.policy is policy


@pytest.mark.parametrize(
    ("tool_choice", "rendered"), [("auto", True), ("none", False)]
)
@pytest.mark.asyncio
async def test_tool_choice_none_keeps_the_tool_menu_out_of_the_prompt(
    tool_choice: Literal["auto", "none"], rendered: bool
) -> None:
    pipeline = CommonTextGenPipeline(
        PipelineConfig.from_args(_args("some-org/some-llm")),
        tokenizer_impl=f"{__name__}:_ToolMenuTokenizer",
        model_worker_impl=f"{__name__}:_EchoModelWorker",
    )
    request = GenAIRequest(
        messages=[ChatMessage.text("user", "hello")],
        tools=[GenAITool(name="lookup")],
        tool_choice=tool_choice,
        text=TextGenOptions(num_tokens=64),
    )
    async with LocalRuntime() as runtime:
        await pipeline.deploy(runtime)
        chunks = [chunk async for chunk in pipeline.generate(request)]
    text = "".join(
        chunk.text for chunk in chunks if isinstance(chunk, GenAITextChunk)
    )
    assert text.startswith("TOOLS:") is rendered


class _ToolCallingModelWorker(ModelWorker):
    """Replies with text and then a call in the echo tool grammar."""

    REPLY: ClassVar[str] = 'Sure. <tool_call>lookup\n{"q": 1}</tool_call>'

    def __init__(self, config: PipelineConfig) -> None:
        super().__init__(deploy_hints=["gpu"])

    @worker_method()
    async def decode(
        self, options: TextGenOptions, tokens: Int32Array
    ) -> AsyncIterator[TokenStreamItem]:
        yield np.array([ord(char) for char in self.REPLY], dtype=np.int32)


@pytest.mark.parametrize(
    ("tool_choice", "calls"), [("auto", ["lookup"]), ("none", [])]
)
@pytest.mark.asyncio
async def test_tool_choice_none_drops_a_call_the_model_writes(
    tool_choice: Literal["auto", "none"], calls: list[str]
) -> None:
    pipeline = CommonTextGenPipeline(
        PipelineConfig.from_args(
            PipelineArgs(
                model_path="some-org/some-llm",
                runtime=PipelineRuntimeConfig(tool_parser="echo"),
            )
        ),
        tokenizer_impl=f"{__name__}:_CodePointTokenizer",
        model_worker_impl=f"{__name__}:_ToolCallingModelWorker",
    )
    request = GenAIRequest(
        messages=[ChatMessage.text("user", "hello")],
        tools=[GenAITool(name="lookup")],
        tool_choice=tool_choice,
        text=TextGenOptions(num_tokens=64),
    )
    async with LocalRuntime() as runtime:
        await pipeline.deploy(runtime)
        chunks = [chunk async for chunk in pipeline.generate(request)]
    assert (
        "".join(c.text for c in chunks if isinstance(c, GenAITextChunk))
        == "Sure. "
    )
    assert [
        c.name for c in chunks if isinstance(c, GenAIToolCall) and c.name
    ] == calls


@pytest.mark.parametrize("tools", [[], [GenAITool(name="lookup")]])
@pytest.mark.asyncio
async def test_chat_template_kwargs_reach_the_tokenizer(
    tools: list[GenAITool],
) -> None:
    pipeline = CommonTextGenPipeline(
        PipelineConfig.from_args(_args("some-org/some-llm")),
        tokenizer_impl=f"{__name__}:_ToolMenuTokenizer",
        model_worker_impl=f"{__name__}:_EchoModelWorker",
    )
    request = GenAIRequest(
        messages=[ChatMessage.text("user", "hello")],
        tools=tools,
        chat_template_kwargs={"enable_thinking": False},
        text=TextGenOptions(num_tokens=64),
    )
    async with LocalRuntime() as runtime:
        await pipeline.deploy(runtime)
        chunks = [chunk async for chunk in pipeline.generate(request)]
    text = "".join(
        chunk.text for chunk in chunks if isinstance(chunk, GenAITextChunk)
    )
    menu = "TOOLS:" if tools else ""
    assert text == menu + '{"enable_thinking": false}hello'


def test_make_tokenizer_worker_rejects_a_non_tokenizer_class() -> None:
    not_a_tokenizer = cast(type[TokenizerWorker], _StubModelWorker)
    with pytest.raises(TypeError, match="expected a TokenizerWorker subclass"):
        make_tokenizer_worker("some-org/some-llm", not_a_tokenizer)


def _stub_legacy(monkeypatch: pytest.MonkeyPatch) -> list[PipelineArgs]:
    """Stands in for the standard server's model resolution.

    Returns:
        The arguments each :class:`LegacyServePipeline` was resolved from.
    """
    resolved: list[PipelineArgs] = []

    def from_args(args: PipelineArgs) -> LegacyServePipeline:
        resolved.append(args)
        serving = SimpleNamespace(
            pipeline_config=SimpleNamespace(
                models=SimpleNamespace(model_name=args.model_path)
            ),
            task=PipelineTask.TEXT_GENERATION,
        )
        return LegacyServePipeline(serving)  # type: ignore[arg-type]

    monkeypatch.setattr(LegacyServePipeline, "from_args", from_args)
    return resolved


@pytest.mark.asyncio
async def test_build_pipeline_arch_without_factory_serves_the_legacy_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_arch = SimpleNamespace(
        name="SomeForCausalLM", cascade_pipeline_factory=None
    )
    monkeypatch.setattr(
        all_pipelines, "_resolve_architecture", lambda config: stub_arch
    )
    resolved = _stub_legacy(monkeypatch)
    pipeline = await all_pipelines.build_pipeline(_args("some-org/some-model"))
    assert isinstance(pipeline, LegacyServePipeline)
    assert pipeline.model_name == "some-org/some-model"
    assert len(resolved) == 1


@pytest.mark.asyncio
async def test_build_pipeline_mach_needs_a_cascade_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_arch = SimpleNamespace(
        name="SomeForCausalLM", cascade_pipeline_factory=None
    )
    monkeypatch.setattr(
        all_pipelines, "_resolve_architecture", lambda config: stub_arch
    )
    with pytest.raises(NotImplementedError, match="no cascade"):
        await all_pipelines.build_pipeline(
            _args("some-org/some-model"), engine="mach"
        )


@pytest.mark.asyncio
async def test_build_pipeline_python_engine_serves_the_legacy_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A python pick keeps the standard server's handling even when the build
    # carries Mach and the architecture declares the common pipeline.
    _stub_llama_arch(monkeypatch)
    _install_mach(monkeypatch, reason=None)
    _stub_legacy(monkeypatch)
    pipeline = await all_pipelines.build_pipeline(
        _args("some-org/some-llm"), engine="python"
    )
    assert isinstance(pipeline, LegacyServePipeline)


@pytest.mark.asyncio
async def test_build_pipeline_python_engine_keeps_a_named_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_llama_arch(monkeypatch)
    _install_mach(monkeypatch, reason=None)
    resolved = _stub_legacy(monkeypatch)
    pipeline = await all_pipelines.build_pipeline(
        _args(
            "some-org/some-llm",
            "max.experimental.cascade.workers.max_tokenizer:MAXTokenizer",
        ),
        engine="python",
    )
    assert isinstance(pipeline, CommonTextGenPipeline)
    assert isinstance(pipeline.tokenizer, MAXTokenizer)
    # The python pick never takes the Mach model worker.
    assert isinstance(pipeline.model, MAXModelWorker)
    assert not resolved


@pytest.mark.asyncio
async def test_build_pipeline_mach_engine_serves_on_mach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_llama_arch(monkeypatch)
    _install_mach(monkeypatch, reason=None)
    pipeline = await all_pipelines.build_pipeline(
        _args("some-org/some-llm"), engine="mach"
    )
    assert isinstance(pipeline, CommonTextGenPipeline)
    assert isinstance(pipeline.model, _StubModelWorker)


@pytest.mark.asyncio
async def test_build_pipeline_no_models() -> None:
    with pytest.raises(ValueError, match="No models specified"):
        await all_pipelines.build_pipeline(PipelineArgs())


@pytest.fixture(autouse=True)
def _offline_hf_construction() -> Iterator[None]:
    """Keep ``MAXModelConfig`` construction offline (CI runs
    ``HF_HUB_OFFLINE=1``): ``__init__`` eagerly builds the HuggingFace repo
    handles. Real cached repos resolve normally; uncached/placeholder repos
    get a fake path.
    """

    with (
        patch("max.pipelines.lib.config.model_config.validate_hf_repo_access"),
        patch("max.pipelines.weights.hf_utils.validate_hf_repo_access"),
        patch(
            "max.pipelines.weights.hf_utils.generate_local_model_path",
            side_effect=lambda repo_id, revision=None: f"/fake/cache/{repo_id}",
        ),
    ):
        yield


def test_every_arch_reasoning_parser_declares_text_delimiters() -> None:
    # Cascade parses after detokenization, so it takes each model's thinking
    # region from the delimiters its ReasoningParser declares. A parser that
    # declares none would silently surface reasoning as ordinary content, which
    # is what a hand-maintained table of delimiters used to do by omission.
    register_all_models()
    missing = sorted(
        {
            arch.reasoning_parser
            for arch in PIPELINE_REGISTRY.all_architectures()
            if arch.reasoning_parser is not None
            and not (
                (cls := reasoning_parser_cls(arch.reasoning_parser))
                and cls.REASONING_START
                and cls.REASONING_END
            )
        }
    )
    assert not missing, (
        "Reasoning parsers named by an architecture but declaring no "
        f"REASONING_START/REASONING_END: {missing}"
    )


def _config_using_reasoning_parser(name: str) -> PipelineConfig:
    args = PipelineArgs(
        model_path="some-org/some-llm",
        runtime=PipelineRuntimeConfig(reasoning_parser=name),
    )
    return PipelineConfig.from_args(args)


def test_reasoning_parser_without_delimiters_opts_out() -> None:
    # A parser with no text form is a deliberate opt-out, not a
    # misconfiguration: reasoning stays in the assistant's content.
    parser_config = chat_parser_config(
        _config_using_reasoning_parser("_test_no_delimiters")
    )
    assert parser_config.reasoning_start is None
    assert parser_config.reasoning_end is None
    assert not parser_config.reasoning_enabled


class _ReasoningVocabulary:
    """The model tokenizer a reasoning parser is built from.

    Each delimiter is one private-use code point, so a prompt from
    :class:`_CodePointTokenizer` carries it as one token, as a real
    tokenizer carries a special token.
    """

    IDS: ClassVar[dict[str, int]] = {
        LagunaReasoningParser.REASONING_START: 0xE000,
        LagunaReasoningParser.REASONING_END: 0xE001,
        Gemma4ReasoningParser.REASONING_START: 0xE002,
        Gemma4ReasoningParser.REASONING_END: 0xE003,
        "<|think|>": 0xE004,
        "<|tool_call>": 0xE005,
        "<tool_call|>": 0xE006,
        '<|"|>': 0xE007,
        "<turn|>": 0xE008,
    }

    async def encode(
        self, prompt: str, add_special_tokens: bool = False
    ) -> Int32Array:
        if prompt in self.IDS:
            return np.array([self.IDS[prompt]], dtype=np.int32)
        return np.array([ord(char) for char in prompt], dtype=np.int32)


(
    _OPEN,
    _CLOSE,
    _CHANNEL,
    _CHANNEL_END,
    _THINK,
    _TOOL_CALL,
    _TOOL_CALL_END,
    _STRING,
    _TURN_END,
) = map(chr, _ReasoningVocabulary.IDS.values())


def _thinking_reply(parser: str | None) -> str:
    """Reasoning, the parser's closing delimiter, then the answer."""
    assert parser is not None
    parser_cls = reasoning_parser_cls(parser)
    assert parser_cls is not None
    return f"Greet back.{parser_cls.REASONING_END}Hello!"


class _ThinkingModelWorker(ModelWorker):
    """Generates :func:`_thinking_reply` for the configured parser."""

    def __init__(self, config: PipelineConfig) -> None:
        super().__init__(deploy_hints=["gpu"])
        self.reply = _thinking_reply(config.runtime.reasoning_parser)

    @worker_method()
    async def decode(
        self, options: TextGenOptions, tokens: Int32Array
    ) -> AsyncIterator[TokenStreamItem]:
        yield np.array([ord(char) for char in self.reply], dtype=np.int32)


@pytest.mark.parametrize(
    ("parser", "prompt", "reasoning"),
    [
        ("laguna", f"hi{_OPEN}\n", "Greet back."),
        # Thinking off: the template renders an empty region.
        ("laguna", f"hi{_OPEN}{_CLOSE}", ""),
        # Laguna's rule reads the whole prompt: an opener with no closer
        # after it leaves reasoning open, wherever it sits.
        ("laguna", f"say {_OPEN} then answer", "Greet back."),
        # A closed region earlier in the prompt closes it.
        ("laguna", f"{_OPEN}a{_CLOSE}b{_OPEN}", ""),
        ("laguna", "hi", ""),
        # Gemma 4's parser predicts reasoning from the thinking hint alone,
        # but the model may answer without opening a channel.
        ("gemma4", f"{_THINK}hi", ""),
        ("gemma4", f"{_THINK}hi{_CHANNEL}thought\n", "Greet back."),
        ("gemma4", f"{_THINK}{_CHANNEL}a{_CHANNEL_END}hi", ""),
    ],
)
@pytest.mark.asyncio
async def test_reasoning_the_prompt_opens_is_kept_out_of_content(
    parser: str,
    prompt: str,
    reasoning: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a reasoning region the prompt leaves open, by the model's own
    reasoning parser, starts the reply in reasoning."""
    monkeypatch.setattr(
        PIPELINE_REGISTRY,
        "retrieve_tokenizer",
        lambda config: _ReasoningVocabulary(),
    )
    pipeline = CommonTextGenPipeline(
        _config_using_reasoning_parser(parser),
        tokenizer_impl=f"{__name__}:_CodePointTokenizer",
        model_worker_impl=f"{__name__}:_ThinkingModelWorker",
    )
    request = GenAIRequest(
        messages=[ChatMessage.text("user", prompt)],
        text=TextGenOptions(num_tokens=64),
    )
    async with LocalRuntime() as runtime:
        await pipeline.deploy(runtime)
        chunks = [chunk async for chunk in pipeline.generate(request)]
    assert (
        "".join(c.text for c in chunks if isinstance(c, GenAIReasoningChunk))
        == reasoning
    )
    assert "".join(c.text for c in chunks if isinstance(c, GenAITextChunk)) == (
        "Hello!" if reasoning else _thinking_reply(parser)
    )


class _Gemma4Vocabulary(_ReasoningVocabulary):
    """Names the special tokens Gemma 4's tokenizer drops: all but its
    tool-call tokens."""

    skipped_special_token_ids: ClassVar[set[int]] = {
        _ReasoningVocabulary.IDS[token]
        for token in ("<|channel>", "<channel|>", "<|think|>", "<turn|>")
    }


class _SpecialTokenTokenizer(_CodePointTokenizer):
    """Spells each vocabulary id as its special token, which a decode that
    skips special tokens drops."""

    @worker_method()
    async def decode_stream(
        self,
        token_iter: AsyncIterable[TokenStreamItem],
        skipped_special_ids: list[int] | None,
    ) -> AsyncIterator[RawTextChunk | GenAIStreamMetadata]:
        tokens = {id_: token for token, id_ in _ReasoningVocabulary.IDS.items()}

        def text(ids: Sequence[int]) -> str:
            return "".join(
                tokens.get(id_, chr(id_))
                for id_ in ids
                if skipped_special_ids is not None or id_ not in tokens
            )

        async for piece in stream_incremental_text(
            token_iter, text, skipped_special_ids or ()
        ):
            yield piece


class _Gemma4ModelWorker(_FixedReplyModelWorker):
    REPLY: ClassVar[str] = (
        f"{_CHANNEL}thought\nGreet back.{_CHANNEL_END}Hello!"
        f"{_TOOL_CALL}call:lookup{{q:{_STRING}x{_STRING}}}{_TOOL_CALL_END}"
        f"{_TURN_END}"
    )


@pytest.mark.asyncio
async def test_gemma4_special_tokens_reach_its_parsers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemma 4's channel and tool-call tags are special tokens. They reach
    the parsers, which split the reply as the standard server does, and its
    turn end stays out of the text."""
    monkeypatch.setattr(
        PIPELINE_REGISTRY,
        "retrieve_tokenizer",
        lambda config: _Gemma4Vocabulary(),
    )
    args = PipelineArgs(
        model_path="some-org/some-llm",
        runtime=PipelineRuntimeConfig(
            reasoning_parser="gemma4", tool_parser="gemma4"
        ),
    )
    pipeline = CommonTextGenPipeline(
        PipelineConfig.from_args(args),
        tokenizer_impl=f"{__name__}:_SpecialTokenTokenizer",
        model_worker_impl=f"{__name__}:_Gemma4ModelWorker",
    )
    tool = GenAITool(
        name="lookup",
        description="Looks it up.",
        parameters={"type": "object", "properties": {"q": {"type": "string"}}},
    )
    request = GenAIRequest(
        messages=[ChatMessage.text("user", f"{_THINK}hi")],
        tools=[tool],
        text=TextGenOptions(num_tokens=64),
    )
    async with LocalRuntime() as runtime:
        await pipeline.deploy(runtime)
        chunks = [chunk async for chunk in pipeline.generate(request)]
    calls = [c for c in chunks if isinstance(c, GenAIToolCall)]
    assert (
        "".join(c.text for c in chunks if isinstance(c, GenAIReasoningChunk))
        == "Greet back."
    )
    assert (
        "".join(c.text for c in chunks if isinstance(c, GenAITextChunk))
        == "Hello!"
    )
    assert "".join(c.name or "" for c in calls) == "lookup"
    assert json.loads("".join(c.arguments or "" for c in calls)) == {"q": "x"}


class _EndlessModelWorker(ModelWorker):
    """Leads with metadata as Mach does, then generates ``Hi!there``
    forever, recording the options it was sent."""

    sent: ClassVar[list[TextGenOptions]] = []

    def __init__(self, config: PipelineConfig) -> None:
        super().__init__(deploy_hints=["gpu"])

    @worker_method()
    async def decode(
        self, options: TextGenOptions, tokens: Int32Array
    ) -> AsyncIterator[TokenStreamItem]:
        self.sent.append(options)
        yield GenAIStreamMetadata(cached_prompt_tokens=3)
        while True:
            yield np.array([ord(char) for char in "Hi!there"], dtype=np.int32)


class _SpecialBangTokenizer(_CodePointTokenizer):
    """Treats ``!`` as a special token, which a skipping decode drops."""

    @worker_method()
    async def decode_stream(
        self,
        token_iter: AsyncIterable[TokenStreamItem],
        skipped_special_ids: list[int] | None,
    ) -> AsyncIterator[RawTextChunk | GenAIStreamMetadata]:
        def text(ids: Sequence[int]) -> str:
            chars = map(chr, ids)
            return "".join(
                char
                for char in chars
                if char != "!" or skipped_special_ids is not None
            )

        async for piece in stream_incremental_text(token_iter, text):
            yield piece


@pytest.mark.parametrize(
    ("tokenizer", "expected"),
    [
        pytest.param("_CodePointTokenizer", "Hi!", id="kept_as_text"),
        pytest.param("_SpecialBangTokenizer", "Hi", id="special_dropped"),
    ],
)
@pytest.mark.asyncio
async def test_a_stop_token_ends_the_response_in_cascade(
    tokenizer: str, expected: str
) -> None:
    """The stop token ends the text as MAX Serve's EOS set does: a special
    token is skipped by the detokenizer, any other is kept. The worker's
    metadata still arrives, since it leads the tokens."""
    pipeline = CommonTextGenPipeline(
        PipelineConfig.from_args(_args("some-org/some-llm")),
        tokenizer_impl=f"{__name__}:{tokenizer}",
        model_worker_impl=f"{__name__}:_EndlessModelWorker",
    )
    request = GenAIRequest(
        messages=[ChatMessage.text("user", "hello")],
        text=TextGenOptions(stop_token_ids=[ord("!")]),
    )
    async with LocalRuntime() as runtime:
        await pipeline.deploy(runtime)

        async def collect() -> list[GenAIChunk]:
            return [chunk async for chunk in pipeline.generate(request)]

        chunks = await asyncio.wait_for(collect(), timeout=30)
    text = "".join(c.text for c in chunks if isinstance(c, GenAITextChunk))
    assert text == expected
    assert [c for c in chunks if isinstance(c, GenAIStreamMetadata)] == [
        GenAIStreamMetadata(cached_prompt_tokens=3)
    ]
    assert _EndlessModelWorker.sent[-1].stop_token_ids == [ord("!")]


class _MAXReplyModelWorker(MAXModelWorker):
    """A MAX model worker that generates ``Hi!there`` without a model."""

    def __init__(
        self, config: PipelineConfig, settings: Settings | None = None
    ) -> None:
        ModelWorker.__init__(self, deploy_hints=["gpu"])

    @contextlib.asynccontextmanager
    async def open(self) -> AsyncIterator[_MAXReplyModelWorker]:
        yield self

    @worker_method()
    async def decode(
        self, options: TextGenOptions, tokens: Int32Array
    ) -> AsyncIterator[TokenStreamItem]:
        yield np.array([ord(char) for char in "Hi!there"], dtype=np.int32)


@pytest.mark.asyncio
async def test_a_max_worker_stops_at_stop_tokens_itself() -> None:
    """The pipeline leaves stop tokens to a MAX model worker, which holds them
    back until ``min_new_tokens``."""
    pipeline = CommonTextGenPipeline(
        PipelineConfig.from_args(_args("some-org/some-llm")),
        tokenizer_impl=f"{__name__}:_CodePointTokenizer",
        model_worker_impl=f"{__name__}:_MAXReplyModelWorker",
    )
    request = GenAIRequest(
        messages=[ChatMessage.text("user", "hello")],
        text=TextGenOptions(stop_token_ids=[ord("!")], min_new_tokens=4),
    )
    async with LocalRuntime() as runtime:
        await pipeline.deploy(runtime)
        chunks = [chunk async for chunk in pipeline.generate(request)]
    assert (
        "".join(c.text for c in chunks if isinstance(c, GenAITextChunk))
        == "Hi!there"
    )


@pytest.mark.parametrize(
    ("ignore_eos", "ends"), [(False, {2, 33}), (True, set())]
)
def test_a_max_worker_context_masks_stop_tokens_until_min_new_tokens(
    ignore_eos: bool, ends: set[int]
) -> None:
    options = TextGenOptions(
        stop_token_ids=[33], min_new_tokens=2, ignore_eos=ignore_eos
    )
    context = TextContext(
        max_length=16,
        tokens=TokenBuffer(np.array([1, 5], dtype=np.int64)),
        eos_tracker=_eos_tracker(options, {2}),
        sampling_params=SamplingParams.from_input_and_generation_config(
            _sampling_params_input(options),
            SamplingParamsGenerationConfigDefaults(),
        ),
    )
    assert context.eos_tracker.eos_token_ids == ends
    first, second, third = context.get_min_token_logit_mask(3)
    assert {int(token) for _, token in first} == ends
    assert {int(token) for _, token in second} == ends
    assert third.size == 0


def test_half_declared_reasoning_delimiters_are_fatal() -> None:
    # One end of a span cannot bound it, so neither honoring nor ignoring the
    # declaration is right; fail while the pipeline is being built.
    with pytest.raises(ValueError, match="declare both delimiters or neither"):
        chat_parser_config(
            _config_using_reasoning_parser("_test_half_declared_delimiters")
        )


def test_llama_arch_declares_cascade_factory() -> None:
    # End-to-end check of the integration the dispatcher depends on: a real
    # text-generation architecture declares the common text pipeline class.
    register_all_models()
    arch = PIPELINE_REGISTRY.retrieve_architecture("LlamaForCausalLM")
    assert arch is not None
    assert arch.cascade_pipeline_factory is CommonTextGenPipeline


class _NoExport:
    format_version = "1"

    def __call__(self, args: PipelineArgs, destination: Path) -> None:
        raise AssertionError("engine selection exported an artifact")


@pytest.mark.parametrize(
    ("architecture", "engine", "reason"),
    [
        ("LlamaForCausalLM", ServeEngine.MACH, "no Mach here"),
        ("NemotronHForCausalLM", ServeEngine.MACH, "no Mach here"),
        ("Qwen2ForCausalLM", ServeEngine.PYTHON, "not migrated to Mach"),
    ],
)
def test_real_architectures_reach_their_engine(
    monkeypatch: pytest.MonkeyPatch,
    architecture: str,
    engine: ServeEngine,
    reason: str,
) -> None:
    # Only the Hugging Face config read is stubbed: the registry, the
    # prefer_module_v3 default and select_engine are real. Llama 3.1 and
    # Nemotron 3.5 reach Mach through their ModuleV3 architectures.
    register_all_models()
    monkeypatch.setattr(
        PipelineArgs,
        "main_architecture_name",
        property(lambda self: architecture),
    )
    args = PipelineArgs(model_path="some-org/some-llm")
    arch = serve_engine._resolve_architecture(args)
    assert arch is not None
    assert arch.engine is engine
    # With Mach missing, a migrated model stops at the availability check,
    # before the config read and the export.
    monkeypatch.setattr(
        serve_engine, "_mach_unavailable_reason", lambda: "no Mach here"
    )
    choice = serve_engine.select_engine(
        args, force_cascade=None, exporter=_NoExport()
    )
    assert (choice.engine, choice.server) == ("python", "cascade")
    assert choice.reason == reason


def test_every_mach_only_architecture_declares_cascade_factory() -> None:
    # Cascade is the only path that serves a Mach-only architecture, so each
    # one needs the pipeline that runs the Mach worker.
    register_all_models()
    mach_only = [
        arch
        for arch in PIPELINE_REGISTRY.all_architectures()
        if arch.engine is ServeEngine.MACH_ONLY
    ]
    assert mach_only, "no architecture is Mach-only"
    missing = sorted(
        arch.name
        for arch in mach_only
        if arch.cascade_pipeline_factory is not CommonTextGenPipeline
    )
    assert not missing, missing


def test_every_modulev3_port_of_a_cascade_architecture_declares_it() -> None:
    # Cascade looks the architecture up with prefer_module_v3, which defaults
    # to true, so a ModuleV3 port needs the factory its graph architecture
    # declares. Derive the list from the registry, so a new port is covered
    # without editing this test.
    register_all_models()
    graphs = {
        arch.name: arch
        for arch in PIPELINE_REGISTRY.all_architectures()
        if not arch.name.endswith("_ModuleV3")
        and arch.cascade_pipeline_factory is not None
    }
    assert graphs, "no graph architecture declares a cascade pipeline"

    checked = []
    for name, graph in sorted(graphs.items()):
        resolved = PIPELINE_REGISTRY.retrieve_architecture(
            name, prefer_module_v3=True
        )
        assert resolved is not None, name
        if resolved.name == graph.name:
            continue
        assert (
            resolved.cascade_pipeline_factory is graph.cascade_pipeline_factory
        ), resolved.name
        checked.append(resolved.name)
    assert checked, "no ModuleV3 port was checked"


class _FormatSpecParserStandIn(Worker):
    """Runs where the Rust ``FormatSpecParser`` would, recording its calls."""

    plans: ClassVar[list[tuple[str, list[int]]]] = []
    parses: ClassVar[list[tuple[list[int], str]]] = []

    def __init__(
        self,
        model: str,
        artifact: Path,
        tool_call_policy: ToolCallPolicy | None,
        response_format_policy: ToolCallPolicy | None,
    ) -> None:
        super().__init__(deploy_hints=["cpu"])
        self.model = model
        self.artifact = artifact
        self.tool_call_policy = tool_call_policy
        self.response_format_policy = response_format_policy

    @worker_method()
    async def plan(self, request: str, prompt: Int32Array) -> FormatPlan:
        self.plans.append((request, prompt.tolist()))
        return {"grammar": "frame", "parser": "opaque"}

    @worker_method()
    async def parse_stream(
        self,
        token_iter: AsyncIterable[TokenStreamItem],
        prompt: Int32Array,
        parser: str,
    ) -> AsyncIterator[GenAIChunk]:
        self.parses.append((prompt.tolist(), parser))
        async for tokens in token_iter:
            assert isinstance(tokens, np.ndarray)
            yield GenAITextChunk(text="".join(map(chr, tokens.tolist())))


def _artifact(
    directory: Path, *, format_spec: bool, vision: bool = False
) -> Path:
    """Writes the ``artifact.json`` of a pipeline artifact into *directory*."""
    sections: dict[str, object] = {}
    if format_spec:
        sections["format_spec"] = {"document": {"$file": "format_spec.json"}}
    if vision:
        sections["vision"] = {"config": {"$file": "vision_config.json"}}
        sections["tokenizer"] = {"family": "gemma4"}
    (directory / "artifact.json").write_text(json.dumps(sections))
    return directory


def _mach_pipeline(
    artifact: Path, sampling: SamplingConfig | None = None
) -> CommonTextGenPipeline:
    args = _args("some-org/some-llm")
    if sampling is not None:
        args = args.model_copy(update={"sampling": sampling})
    return CommonTextGenPipeline(
        PipelineConfig.from_args(args),
        tokenizer_impl=f"{__name__}:_CodePointTokenizer",
        model_worker_impl=f"{__name__}:_StubModelWorker",
        mach_artifact=artifact,
    )


def test_a_mach_artifact_with_a_format_spec_parses_with_it(
    tmp_path: Path,
) -> None:
    sampling = SamplingConfig(
        tool_call_policy=ToolCallPolicy.FORCE_UNCONSTRAINED,
        response_format_policy=ToolCallPolicy.FORCE_STRICT_FALSE,
    )
    pipeline = _mach_pipeline(_artifact(tmp_path, format_spec=True), sampling)
    assert isinstance(pipeline.format_parser, FormatSpecParser)
    assert pipeline.format_parser.model == "some-org/some-llm"
    assert pipeline.format_parser.artifact == tmp_path
    # The Rust worker plans every request under the server's policies.
    state = pipeline.format_parser.__getstate__()
    assert state["tool_call_policy"] == "force_unconstrained"
    assert state["response_format_policy"] == "force_strict_false"


def test_a_mach_artifact_without_a_format_spec_keeps_the_python_parsers(
    tmp_path: Path,
) -> None:
    assert (
        _mach_pipeline(_artifact(tmp_path, format_spec=False)).format_parser
        is None
    )


@pytest.mark.asyncio
async def test_one_plan_grammars_the_engine_and_seeds_the_parser(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        common_textgen, "FormatSpecParser", _FormatSpecParserStandIn
    )
    pipeline = _mach_pipeline(_artifact(tmp_path, format_spec=True))
    assert pipeline.plans_constraints
    constraints = '{"response_format": {"type": "json_object"}}'
    request = GenAIRequest(
        messages=[ChatMessage.text("user", "hello")],
        constraints_json=constraints,
        text=TextGenOptions(
            stop=["lo"],
            response_format={"type": "json_schema", "json_schema": {}},
        ),
    )
    async with LocalRuntime() as runtime:
        await pipeline.deploy(runtime)
        chunks = [chunk async for chunk in pipeline.generate(request)]

    # The stand-in returns the generated tokens, which the stub model worker
    # echoes from the prompt: no detokenizer or Python parser ran first.
    assert [c.text for c in chunks if isinstance(c, GenAITextChunk)] == [
        "hello"
    ]
    prompt = [ord(char) for char in "hello"]
    assert _FormatSpecParserStandIn.plans[-1] == (constraints, prompt)
    options = _StubModelWorker.seen[-1]
    assert options.grammar == "frame"
    assert options.response_format is None, "the grammar holds it instead"
    assert _FormatSpecParserStandIn.parses[-1] == (prompt, "opaque")


@pytest.mark.asyncio
async def test_a_planning_pipeline_refuses_a_chat_request_it_cannot_plan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A response_format without the plan's members is never served
    unconstrained."""
    monkeypatch.setattr(
        common_textgen, "FormatSpecParser", _FormatSpecParserStandIn
    )
    pipeline = _mach_pipeline(_artifact(tmp_path, format_spec=True))
    request = GenAIRequest(
        messages=[ChatMessage.text("user", "hello")],
        text=TextGenOptions(response_format={"type": "json_object"}),
    )
    decoded = len(_StubModelWorker.seen)
    async with LocalRuntime() as runtime:
        await pipeline.deploy(runtime)
        with pytest.raises(ValueError, match="constraints_json"):
            [chunk async for chunk in pipeline.generate(request)]
    assert len(_StubModelWorker.seen) == decoded, "nothing was decoded"


@pytest.mark.asyncio
async def test_a_completion_prompt_keeps_the_python_parsers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A raw prompt is not the chat template's, which the document reads."""
    monkeypatch.setattr(
        common_textgen, "FormatSpecParser", _FormatSpecParserStandIn
    )
    pipeline = _mach_pipeline(_artifact(tmp_path, format_spec=True))
    request = GenAIRequest(prompt="hello", text=TextGenOptions(stop=["lo"]))
    calls = len(_FormatSpecParserStandIn.parses)
    async with LocalRuntime() as runtime:
        await pipeline.deploy(runtime)
        chunks = [chunk async for chunk in pipeline.generate(request)]

    assert len(_FormatSpecParserStandIn.parses) == calls
    # The stand-in ignores stop strings; the Python parser cuts at one.
    assert "".join(c.text for c in chunks if isinstance(c, GenAITextChunk)) == (
        "hel"
    )


@pytest.mark.asyncio
async def test_a_mach_pipeline_without_a_format_spec_sends_no_grammar(
    tmp_path: Path,
) -> None:
    pipeline = _mach_pipeline(_artifact(tmp_path, format_spec=False))
    assert not pipeline.plans_constraints
    request = GenAIRequest(messages=[ChatMessage.text("user", "hi")])
    async with LocalRuntime() as runtime:
        await pipeline.deploy(runtime)
        [chunk async for chunk in pipeline.generate(request)]
    assert _StubModelWorker.seen[-1].grammar is None


class _ImageModelWorker(_StubModelWorker):
    """Records the images each decode receives, ``None`` when it got none."""

    images: ClassVar[list[list[bytes] | None]] = []

    @worker_method()
    async def decode(
        self,
        options: TextGenOptions,
        tokens: Int32Array,
        images: list[bytes] | None = None,
    ) -> AsyncIterator[TokenStreamItem]:
        self.images.append(images)
        yield tokens


def _image_request() -> GenAIRequest:
    return GenAIRequest(
        messages=[
            ChatMessage(
                role="user",
                content=[
                    GenAIImageChunk(data=b"first"),
                    GenAITextChunk(text="hi"),
                    GenAIImageChunk(data=b"second"),
                ],
            ),
            ChatMessage(role="user", content=[GenAIImageChunk(data=b"third")]),
        ]
    )


@pytest.mark.asyncio
async def test_a_mach_pipeline_decodes_with_the_images_in_prompt_order(
    tmp_path: Path,
) -> None:
    pipeline = CommonTextGenPipeline(
        PipelineConfig.from_args(_args("some-org/some-llm")),
        tokenizer_impl=f"{__name__}:_CodePointTokenizer",
        model_worker_impl=f"{__name__}:_ImageModelWorker",
        mach_artifact=_artifact(tmp_path, format_spec=False, vision=True),
    )
    assert Modality.IMAGE in pipeline.supported_input_modalities()
    async with LocalRuntime() as runtime:
        await pipeline.deploy(runtime)
        [chunk async for chunk in pipeline.generate(_image_request())]
        text_only = GenAIRequest(messages=[ChatMessage.text("user", "hi")])
        [chunk async for chunk in pipeline.generate(text_only)]
    assert _ImageModelWorker.images[-2:] == [
        [b"first", b"second", b"third"],
        None,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("on_mach", [False, True])
async def test_a_pipeline_without_a_vision_artifact_refuses_images(
    tmp_path: Path, on_mach: bool
) -> None:
    pipeline = CommonTextGenPipeline(
        PipelineConfig.from_args(_args("some-org/some-llm")),
        tokenizer_impl=f"{__name__}:_CodePointTokenizer",
        model_worker_impl=f"{__name__}:_ImageModelWorker",
        mach_artifact=_artifact(tmp_path, format_spec=False)
        if on_mach
        else None,
    )
    assert pipeline.supported_input_modalities() == {Modality.TEXT}
    decoded = len(_ImageModelWorker.images)
    async with LocalRuntime() as runtime:
        await pipeline.deploy(runtime)
        with pytest.raises(InvalidRequestError, match="text only"):
            [chunk async for chunk in pipeline.generate(_image_request())]
    assert len(_ImageModelWorker.images) == decoded, "nothing was decoded"


_ORDERED_SCHEMA = {
    "type": "object",
    "properties": {"zeta": {"type": "string"}, "alpha": {"type": "integer"}},
    "required": ["zeta", "alpha"],
}


def _chat_request(**members: object) -> CreateChatCompletionRequest:
    return CreateChatCompletionRequest.model_validate(
        {
            "model": "some-org/some-llm",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": _ORDERED_SCHEMA,
                    },
                }
            ],
            **members,
        }
    )


async def _built_mach_pipeline(
    monkeypatch: pytest.MonkeyPatch, *, format_spec: bool
) -> CommonTextGenPipeline:
    _stub_llama_arch(monkeypatch)
    _install_mach(monkeypatch, reason=None)
    monkeypatch.setattr(
        common_textgen, "carries_format_spec", lambda artifact: format_spec
    )
    monkeypatch.setattr(common_textgen, "takes_images", lambda artifact: False)
    monkeypatch.setattr(
        common_textgen, "FormatSpecParser", _FormatSpecParserStandIn
    )
    pipeline = await all_pipelines.build_pipeline(_args("some-org/some-llm"))
    assert isinstance(pipeline, CommonTextGenPipeline)
    # As --enable-structured-output sets it, so only the capability decides.
    pipeline.structured_output_enabled = True
    return pipeline


@pytest.mark.parametrize(
    "members",
    [
        {"tool_choice": "required"},
        {"tool_choice": {"type": "function", "function": {"name": "lookup"}}},
        {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": True,
                    "schema": _ORDERED_SCHEMA,
                },
            }
        },
        {"response_format": {"type": "json_object"}},
    ],
)
@pytest.mark.asyncio
async def test_a_format_spec_mach_pipeline_enforces_what_the_client_forces(
    monkeypatch: pytest.MonkeyPatch, members: dict[str, object]
) -> None:
    pipeline = await _built_mach_pipeline(monkeypatch, format_spec=True)
    assert pipeline.plans_constraints
    assert pipeline.structured_output_unsupported is None
    req = to_gen_ai_request(
        _chat_request(parallel_tool_calls=False, **members),
        pipeline.structured_output_enabled,
        pipeline.structured_output_unsupported,
        pipeline.plans_constraints,
    )
    async with LocalRuntime() as runtime:
        await pipeline.deploy(runtime)
        [chunk async for chunk in pipeline.generate(req)]

    # A forced choice reaches the plan, not the generic field.
    assert req.tool_choice == "auto"
    body = json.loads(_FormatSpecParserStandIn.plans[-1][0])
    for name, value in members.items():
        assert body[name] == value
    assert body["parallel_tool_calls"] is False
    # The grammar enforces property order, so the plan sees the client's.
    tools = body["tools"]
    assert isinstance(tools, list)
    assert list(tools[0]["function"]["parameters"]["properties"]) == [
        "zeta",
        "alpha",
    ]
    response_format = body.get("response_format")
    if isinstance(response_format, dict) and "json_schema" in response_format:
        schema = response_format["json_schema"]["schema"]
        assert list(schema["properties"]) == ["zeta", "alpha"]
    assert _StubModelWorker.seen[-1].grammar == "frame"


@pytest.mark.parametrize(
    ("members", "field"),
    [
        ({"tool_choice": "required"}, "tool_choice"),
        (
            {"tool_choice": {"type": "function", "function": {"name": "x"}}},
            "tool_choice",
        ),
        ({"response_format": {"type": "json_object"}}, "response_format"),
    ],
)
@pytest.mark.asyncio
async def test_a_mach_pipeline_without_a_format_spec_refuses_what_it_cannot_force(
    monkeypatch: pytest.MonkeyPatch, members: dict[str, object], field: str
) -> None:
    pipeline = await _built_mach_pipeline(monkeypatch, format_spec=False)
    with pytest.raises(ValueError, match=field):
        to_gen_ai_request(
            _chat_request(**members),
            pipeline.structured_output_enabled,
            pipeline.structured_output_unsupported,
            pipeline.plans_constraints,
        )
