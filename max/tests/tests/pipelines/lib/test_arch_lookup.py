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
"""Tests for the architecture lookup tables."""

from __future__ import annotations

import dataclasses
import sys
import types
from typing import Any

import pytest
from max.graph.weights import WeightsFormat
from max.pipelines.context import TextContext
from max.pipelines.lib import PipelineArgs, auto_model
from max.pipelines.lib.arch_lookup import (
    ArchitectureTaskMismatch,
    ArchLookup,
    SupportedArchitecture,
)
from max.pipelines.lib.config import PipelineConfig
from max.pipelines.lib.config import config as config_module
from max.pipelines.lib.config.model_config import MAXModelConfig
from max.pipelines.lib.interfaces import (
    ArchConfig,
    ModelInputs,
    ModelOutputs,
)
from max.pipelines.lib.interfaces.pipeline_model import PipelineModel
from max.pipelines.lib.registry import PipelineRegistry
from max.pipelines.lib.tokenizer import TextTokenizer
from max.pipelines.modeling.types import PipelineTask
from transformers import PreTrainedConfig


class StubPipelineModel(PipelineModel[TextContext]):
    def execute(self, model_inputs: ModelInputs) -> ModelOutputs:
        raise NotImplementedError


class StubArchConfig(ArchConfig):
    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int = 1,
    ) -> StubArchConfig:
        return cls()

    @classmethod
    def calculate_max_seq_len(
        cls,
        huggingface_config: PreTrainedConfig,
        model_config: MAXModelConfig,
    ) -> int:
        return 1

    def get_max_seq_len(self) -> int:
        return 1


def make_arch(name: str, task: PipelineTask) -> SupportedArchitecture:
    return SupportedArchitecture(
        name=name,
        task=task,
        example_repo_ids=[],
        default_encoding="bfloat16",
        supported_encodings={"bfloat16"},
        pipeline_model=StubPipelineModel,
        tokenizer=TextTokenizer,
        context_type=TextContext,
        default_weights_format=WeightsFormat.safetensors,
        config=StubArchConfig,
    )


def register_lazy_module(
    monkeypatch: pytest.MonkeyPatch,
    lookup: ArchLookup,
    arch: SupportedArchitecture,
    module_name: str,
    *,
    builtin: bool = False,
) -> None:
    """Registers ``arch`` lazily behind a fake importable module."""
    module = types.ModuleType(module_name)
    monkeypatch.setattr(module, "ARCH", arch, raising=False)
    monkeypatch.setitem(sys.modules, module_name, module)
    if builtin:
        lookup._register_builtin_lazy(arch.name, module_name, "ARCH")
    else:
        lookup.register_lazy(arch.name, module=module_name, symbol="ARCH")


def test_materialize_imports_lazy_architecture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lookup = ArchLookup()
    builtin = make_arch("LlamaForCausalLM", PipelineTask.TEXT_GENERATION)
    register_lazy_module(monkeypatch, lookup, builtin, "fake_builtin_llama")

    resolved = lookup.resolve("LlamaForCausalLM", PipelineTask.TEXT_GENERATION)

    assert resolved is builtin


def test_materialize_preserves_explicit_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An eagerly registered arch (e.g. --custom-architectures) wins over the
    lazy built-in with the same name and task."""
    lookup = ArchLookup()
    builtin = make_arch("LlamaForCausalLM", PipelineTask.TEXT_GENERATION)
    register_lazy_module(monkeypatch, lookup, builtin, "fake_builtin_llama")

    custom = make_arch("LlamaForCausalLM", PipelineTask.TEXT_GENERATION)
    lookup.register(custom, allow_override=True)

    resolved = lookup.resolve("LlamaForCausalLM", PipelineTask.TEXT_GENERATION)

    assert resolved is custom


def test_materialize_registers_lazy_arch_with_different_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lookup = ArchLookup()
    builtin = make_arch("LlamaForCausalLM", PipelineTask.EMBEDDINGS_GENERATION)
    register_lazy_module(monkeypatch, lookup, builtin, "fake_builtin_llama")

    custom = make_arch("LlamaForCausalLM", PipelineTask.TEXT_GENERATION)
    lookup.register(custom, allow_override=True)

    assert (
        lookup.resolve("LlamaForCausalLM", PipelineTask.EMBEDDINGS_GENERATION)
        is builtin
    )
    assert (
        lookup.resolve("LlamaForCausalLM", PipelineTask.TEXT_GENERATION)
        is custom
    )


def test_is_builtin_only_for_lazily_registered_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lookup = ArchLookup()
    builtin = make_arch("LlamaForCausalLM", PipelineTask.TEXT_GENERATION)
    register_lazy_module(
        monkeypatch, lookup, builtin, "fake_builtin_llama", builtin=True
    )
    lookup.register(
        make_arch("PrivateForCausalLM", PipelineTask.TEXT_GENERATION)
    )

    assert lookup.is_builtin("LlamaForCausalLM")
    assert not lookup.is_builtin("PrivateForCausalLM")
    assert not lookup.is_builtin("UnknownForCausalLM")


def test_custom_override_of_builtin_name_is_not_builtin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lookup = ArchLookup()
    builtin = make_arch("LlamaForCausalLM", PipelineTask.TEXT_GENERATION)
    register_lazy_module(
        monkeypatch, lookup, builtin, "fake_builtin_llama", builtin=True
    )
    custom_module = types.ModuleType("fake_custom_llama")
    monkeypatch.setattr(
        custom_module,
        "ARCHITECTURES",
        [make_arch("LlamaForCausalLM", PipelineTask.TEXT_GENERATION)],
        raising=False,
    )
    monkeypatch.setitem(sys.modules, "fake_custom_llama", custom_module)

    lookup.import_custom_architectures(["fake_custom_llama"])

    assert not lookup.is_builtin("LlamaForCausalLM")


def test_custom_override_after_materialize_is_not_builtin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lookup = ArchLookup()
    builtin = make_arch("LlamaForCausalLM", PipelineTask.TEXT_GENERATION)
    register_lazy_module(
        monkeypatch, lookup, builtin, "fake_builtin_llama", builtin=True
    )
    assert lookup.resolve("LlamaForCausalLM") is builtin
    custom = make_arch("LlamaForCausalLM", PipelineTask.TEXT_GENERATION)
    custom_module = types.ModuleType("fake_custom_llama_late")
    monkeypatch.setattr(custom_module, "ARCHITECTURES", [custom], raising=False)
    monkeypatch.setitem(sys.modules, "fake_custom_llama_late", custom_module)

    lookup.import_custom_architectures(["fake_custom_llama_late"])

    assert lookup.resolve("LlamaForCausalLM") is custom
    assert not lookup.is_builtin("LlamaForCausalLM")


def test_task_lookup_rejects_another_tasks_architecture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A name registered for one task must not answer a lookup for another.

    Qwen3's embeddings architecture holds ``Qwen3ForCausalLM``, the name a
    Qwen3 text-generation lookup asks for; answering with the embeddings
    declaration runs the wrong task.
    """
    lookup = ArchLookup()
    embeddings = make_arch(
        "Qwen3ForCausalLM", PipelineTask.EMBEDDINGS_GENERATION
    )
    register_lazy_module(
        monkeypatch, lookup, embeddings, "fake_qwen3_embedding"
    )

    assert (
        lookup.resolve("Qwen3ForCausalLM", PipelineTask.EMBEDDINGS_GENERATION)
        is embeddings
    )
    with pytest.raises(
        ArchitectureTaskMismatch,
        match=(
            "'Qwen3ForCausalLM' does not support the 'text_generation' task:"
            " it is registered for 'embeddings_generation'"
        ),
    ):
        lookup.resolve("Qwen3ForCausalLM", PipelineTask.TEXT_GENERATION)


def test_find_reports_the_architecture_asked_for_when_no_variant_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both variants serve other tasks: the error names the asked-for name."""
    lookup = ArchLookup()
    embeddings = make_arch(
        "MPNetForMaskedLM_ModuleV3", PipelineTask.EMBEDDINGS_GENERATION
    )
    register_lazy_module(
        monkeypatch, lookup, embeddings, "fake_mpnet_embedding"
    )
    graph_api = make_arch(
        "MPNetForMaskedLM", PipelineTask.EMBEDDINGS_GENERATION
    )
    lookup.register(graph_api)

    with pytest.raises(
        ArchitectureTaskMismatch,
        match=(
            "'MPNetForMaskedLM' does not support the 'text_generation' task:"
            " it is registered for 'embeddings_generation'"
        ),
    ):
        lookup.find(
            "MPNetForMaskedLM",
            prefer_module_v3=True,
            task=PipelineTask.TEXT_GENERATION,
        )


def test_find_falls_back_to_base_name_when_the_suffixed_name_is_another_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ModuleV3 preference falls back to the base name for text generation."""
    lookup = ArchLookup()
    embeddings = make_arch(
        "ExampleForCausalLM_ModuleV3", PipelineTask.EMBEDDINGS_GENERATION
    )
    register_lazy_module(
        monkeypatch, lookup, embeddings, "fake_example_embedding"
    )
    text = make_arch("ExampleForCausalLM", PipelineTask.TEXT_GENERATION)
    lookup.register(text)

    assert (
        lookup.find(
            "ExampleForCausalLM",
            prefer_module_v3=True,
            task=PipelineTask.TEXT_GENERATION,
        )
        is text
    )
    assert (
        lookup.find(
            "ExampleForCausalLM",
            prefer_module_v3=True,
            task=PipelineTask.EMBEDDINGS_GENERATION,
        )
        is embeddings
    )


def test_find_probe_returns_none_for_another_tasks_registration() -> None:
    """A caller that only asks whether a name serves a task gets ``None``.

    ``generate_images`` and ``AutoModel`` probe the task before requesting it,
    so another task's registration answers no instead of raising.
    """
    lookup = ArchLookup()
    embeddings = make_arch(
        "MPNetForMaskedLM", PipelineTask.EMBEDDINGS_GENERATION
    )
    lookup.register(embeddings)

    assert (
        lookup.find(
            "MPNetForMaskedLM",
            task=PipelineTask.EMBEDDINGS_GENERATION,
            tolerate_other_task=True,
        )
        is embeddings
    )
    assert (
        lookup.find(
            "MPNetForMaskedLM",
            task=PipelineTask.TEXT_GENERATION,
            tolerate_other_task=True,
        )
        is None
    )
    # The preferred name is unregistered, so the probe may use the base name.
    assert (
        lookup.find(
            "MPNetForMaskedLM",
            prefer_module_v3=True,
            task=PipelineTask.EMBEDDINGS_GENERATION,
            tolerate_other_task=True,
        )
        is embeddings
    )


def test_find_architecture_task_reads_a_single_registration() -> None:
    """A name with one registered task answers with that task."""
    text = ArchLookup()
    text.register(make_arch("LlamaForCausalLM", PipelineTask.TEXT_GENERATION))
    assert (
        text.find_architecture_task("LlamaForCausalLM")
        is PipelineTask.TEXT_GENERATION
    )

    embeddings = ArchLookup()
    embeddings.register(
        make_arch("MPNetForMaskedLM", PipelineTask.EMBEDDINGS_GENERATION)
    )
    assert (
        embeddings.find_architecture_task("MPNetForMaskedLM")
        is PipelineTask.EMBEDDINGS_GENERATION
    )


def test_find_architecture_task_prefers_text_when_both_are_registered() -> None:
    """A name that serves both tasks keeps text generation the default."""
    lookup = ArchLookup()
    lookup.register(
        make_arch("Qwen3ForCausalLM", PipelineTask.EMBEDDINGS_GENERATION)
    )
    lookup.register(make_arch("Qwen3ForCausalLM", PipelineTask.TEXT_GENERATION))
    assert (
        lookup.find_architecture_task("Qwen3ForCausalLM")
        is PipelineTask.TEXT_GENERATION
    )


def test_find_architecture_task_returns_none_without_a_registration() -> None:
    lookup = ArchLookup()
    assert lookup.find_architecture_task("UnknownForCausalLM") is None
    assert lookup.find_architecture_task(None) is None


def test_find_architecture_task_reads_the_module_v3_variant_first() -> None:
    """A ModuleV3 preference answers without importing the bare name."""
    lookup = ArchLookup()
    lookup.register_lazy(
        "Flux2Pipeline", "max.pipelines.architectures.not_installed", "arch"
    )
    lookup.register(
        make_arch("Flux2Pipeline_ModuleV3", PipelineTask.PIXEL_GENERATION)
    )
    assert (
        lookup.find_architecture_task("Flux2Pipeline", prefer_module_v3=True)
        is PipelineTask.PIXEL_GENERATION
    )
    with pytest.raises(ModuleNotFoundError):
        lookup.find_architecture_task("Flux2Pipeline")


def test_find_architecture_task_names_the_extra_a_qwen3_text_model_needs() -> (
    None
):
    """Without ``max[contrib]``, Qwen3's embeddings declaration must not answer.

    The built-in tree registers ``Qwen3ForCausalLM`` for embeddings only, so
    adopting that task when ``--task`` is unset served an embeddings pipeline
    for a text checkpoint.
    """
    lookup = ArchLookup()
    lookup.register(
        make_arch("Qwen3ForCausalLM", PipelineTask.EMBEDDINGS_GENERATION)
    )
    with pytest.raises(ArchitectureTaskMismatch, match=r"max\[contrib\]"):
        lookup.find_architecture_task("Qwen3ForCausalLM")


def test_text_lookup_for_a_community_architecture_names_the_extra() -> None:
    """An explicit text request reports how to install the implementation."""
    lookup = ArchLookup()
    lookup.register(
        make_arch("Qwen3ForCausalLM", PipelineTask.EMBEDDINGS_GENERATION)
    )
    with pytest.raises(ArchitectureTaskMismatch, match=r"max\[contrib\]"):
        lookup.find(
            "Qwen3ForCausalLM",
            prefer_module_v3=True,
            task=PipelineTask.TEXT_GENERATION,
        )


def test_from_args_reports_a_text_model_whose_extra_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unset ``--task`` must not adopt the only other registered task.

    ``from_args`` takes the task the checkpoint's architecture registers.
    When the text implementation lives in an uninstalled extra, that task is
    not available, and the error has to say which extra provides it.
    """
    lookup = ArchLookup()
    lookup.register(
        make_arch("Qwen3ForCausalLM", PipelineTask.EMBEDDINGS_GENERATION)
    )
    monkeypatch.setattr(
        config_module, "find_architecture_task", lookup.find_architecture_task
    )
    monkeypatch.setattr(
        config_module,
        "architecture_name_for",
        lambda *_args: "Qwen3ForCausalLM",
    )

    with pytest.raises(ArchitectureTaskMismatch, match=r"max\[contrib\]"):
        PipelineConfig.from_args(PipelineArgs())


def test_auto_model_rewrites_a_task_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AutoModel keeps its own wording but preserves the lookup's cause."""
    embeddings = make_arch(
        "Qwen3ForCausalLM", PipelineTask.EMBEDDINGS_GENERATION
    )
    monkeypatch.setattr(
        auto_model, "PIPELINE_REGISTRY", PipelineRegistry([embeddings])
    )
    config: Any = types.SimpleNamespace(
        models=types.SimpleNamespace(main_architecture_name="Qwen3ForCausalLM"),
        runtime=types.SimpleNamespace(prefer_module_v3=True),
        speculative=None,
    )

    with pytest.raises(
        ValueError,
        match="loads Qwen3ForCausalLM for embeddings generation",
    ) as info:
        auto_model._text_generation_architecture(config, "Qwen/Qwen3-8B")

    assert isinstance(info.value.__cause__, ArchitectureTaskMismatch)


def _registry_config(
    mach_only: bool = False, dcp: int = 1, hisparse: bool = False
) -> tuple[PipelineRegistry, Any]:
    arch = make_arch("MachOnlyForCausalLM", PipelineTask.TEXT_GENERATION)
    registry = PipelineRegistry(
        [dataclasses.replace(arch, mach_only=mach_only)]
    )
    model = types.SimpleNamespace(
        decode_context_parallel_degree=dcp,
        prefill_context_parallel=None,
        kv_cache=types.SimpleNamespace(hisparse_offload=hisparse),
    )
    config = types.SimpleNamespace(
        models=types.SimpleNamespace(
            main_architecture_name="MachOnlyForCausalLM",
            get={"main": model}.get,
        ),
        runtime=types.SimpleNamespace(prefer_module_v3=False),
        speculative=None,
        model=model,
    )
    return registry, config


@pytest.mark.parametrize(
    ("config", "reason"),
    [
        ({"mach_only": True}, "MachOnlyForCausalLM runs only on Mach"),
        ({"dcp": 2}, "context parallelism runs only on Mach"),
        ({"hisparse": True}, "HiSparse offload runs only on Mach"),
    ],
)
def test_max_serve_refuses_what_only_mach_serves(
    config: dict[str, Any], reason: str
) -> None:
    registry, pipeline_config = _registry_config(**config)
    with pytest.raises(ValueError, match=rf"{reason}.*--legacy"):
        registry.refuse_mach_only(pipeline_config)


def test_max_serve_serves_any_other_architecture() -> None:
    registry, config = _registry_config()
    registry.refuse_mach_only(config)


def test_max_serve_serves_a_pipeline_without_a_main_model() -> None:
    # A diffusion pipeline's config names components, and reading its main
    # model raises.
    registry, config = _registry_config()
    config.models.get = {}.get
    del config.model
    registry.refuse_mach_only(config)
