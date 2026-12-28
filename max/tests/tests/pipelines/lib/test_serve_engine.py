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
"""``max serve``'s engine selection, with a fake runtime, cache and exporter.

No test downloads a config, opens a device or exports a real artifact.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from max._artifact import ArtifactError, HuggingFaceRef
from max._artifact.metadata import ARTIFACT_VERSION, ArtifactMetadata
from max._artifact.value_types import JsonValue
from max.pipelines.architectures import register_all_models
from max.pipelines.lib import (
    PIPELINE_REGISTRY,
    KVCacheConfig,
    MAXModelConfig,
    PipelineArgs,
    PipelineConfig,
    PipelineModel,
    PipelineRuntimeConfig,
    SupportedArchitecture,
    WeightTransform,
    serve_engine,
)
from max.pipelines.lib.config import config as config_module
from max.pipelines.lib.interfaces.pipeline_model import (
    GraphPipelineModelWithKVCache,
)
from max.pipelines.lib.pipeline_variants import spec_decode_pipeline_model
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    SpecDecodePipelineModel,
)
from max.pipelines.lib.registration_runtime import (
    DeploymentConfig,
    ExpertParallelDeploymentConfig,
)
from max.pipelines.lib.serve_engine import (
    ARTIFACT_CACHE_ENV,
    ArtifactCache,
    CascadeSupport,
    EngineChoice,
    _build_identity,
    _default_cache_root,
    _gpu_target,
    artifact_pipeline_args,
    cascade_support,
    is_artifact_path,
    select_engine,
)
from max.pipelines.modeling.types import InputModality, PipelineTask

_NO_MACH = "Mach is not part of this build"


class _Runtime:
    """Stands in for the build's Mach availability check."""

    def __init__(self, has_mach: bool = True) -> None:
        self.has_mach = has_mach
        self.probes = 0

    def __call__(self) -> str | None:
        self.probes += 1
        return None if self.has_mach else _NO_MACH


class _Decoder(PipelineModel[Any, Any, Any]):
    """Registers its decoder by role and names its weights."""

    def graph_specs(self, model_config: Any) -> Any:
        raise NotImplementedError

    @classmethod
    def names_decoder_weights(
        cls, config: PipelineConfig, arch: SupportedArchitecture
    ) -> bool:
        return True


class _UnnamedDecoder(_Decoder):
    """Registers its decoder by role but names none of its weights."""

    @classmethod
    def names_decoder_weights(
        cls, config: PipelineConfig, arch: SupportedArchitecture
    ) -> bool:
        return False


class _UnregisteredGraph(PipelineModel[Any, Any, Any]):
    """Compiles its graph without ``graph_specs``."""


class _LegacyGraph(GraphPipelineModelWithKVCache[Any, Any]):
    """Implements ``graph_specs`` but still loads through the legacy hook."""

    def graph_specs(self, model_config: Any) -> Any:
        raise NotImplementedError

    def _build_graph_for_compile(self, *args: Any) -> Any:
        raise NotImplementedError


class _Exporter:
    format_version = "1"

    def __init__(self, error: str | None = None) -> None:
        self.error = error
        self.exports: list[Path] = []

    def __call__(self, args: PipelineArgs, destination: Path) -> None:
        self.exports.append(destination)
        if self.error is not None:
            raise RuntimeError(self.error)
        destination.write_bytes(b"artifact")


def _config(**dumped: Any) -> PipelineConfig:
    """A stand-in for the resolved config the cache key reads."""
    model = SimpleNamespace(
        huggingface_weight_repo=SimpleNamespace(
            repo_id="org/model", revision="main"
        ),
        huggingface_model_repo=SimpleNamespace(repo_id="org/model"),
        decode_context_parallel_degree=dumped.get("dcp", 1),
        prefill_context_parallel=None,
        kv_cache=SimpleNamespace(
            hisparse_offload=dumped.get("hisparse", False)
        ),
    )
    return cast(
        PipelineConfig,
        SimpleNamespace(
            model_dump=lambda **_: {
                "runtime": {"disable_overlap": False},
                **dumped,
            },
            models=SimpleNamespace(get={"main": model}.get),
            model=model,
            sampling=SimpleNamespace(
                enable_structured_output=dumped.get("structured", False)
            ),
        ),
    )


class _ComponentPipelineConfig:
    """A diffusion pipeline's resolved config: components, no main model."""

    models = SimpleNamespace(get={}.get)

    @property
    def model(self) -> object:
        raise ValueError("No main model configured.")


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAX_SERVE_DUMMY_MODEL", raising=False)
    monkeypatch.setattr(serve_engine, "_gpu_target", lambda: "B200")
    monkeypatch.setattr(serve_engine, "_build_identity", lambda: "b1")
    monkeypatch.setattr(
        serve_engine,
        "PipelineConfig",
        SimpleNamespace(from_args=lambda args: _config()),
    )


@pytest.fixture
def no_config_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(serve_engine, "mach_worker_gap", lambda c, a: None)


def _use_arch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    mach_only: bool = False,
    task: PipelineTask = PipelineTask.TEXT_GENERATION,
    images: bool = False,
    format_spec: Path | Callable[[object], Path | None] | None = None,
) -> None:
    arch = SimpleNamespace(
        name="SomeForCausalLM",
        format_spec=format_spec,
        mach_only=mach_only,
        cascade_pipeline_factory=None,
        task=task,
        pipeline_model=_Decoder,
        modules={"decoder": object},
        input_modalities={InputModality.TEXT}
        | ({InputModality.IMAGE} if images else set()),
    )
    monkeypatch.setattr(serve_engine, "_resolve_architecture", lambda a: arch)


def _select(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    legacy: bool = False,
    runtime: _Runtime | None = None,
    exporter: _Exporter | None = None,
    model_path: str = "org/model",
    flags: dict[str, Any] | None = None,
    artifact: Path | None = None,
) -> EngineChoice:
    monkeypatch.setattr(
        serve_engine, "_mach_unavailable_reason", runtime or _Runtime()
    )
    return select_engine(
        PipelineArgs(model_path=model_path, **(flags or {})),
        legacy=legacy,
        exporter=exporter or _Exporter(),
        cache=ArtifactCache(tmp_path),
        artifact=artifact,
    )


def test_legacy_is_legacy_without_probing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runtime = _Runtime()
    choice = _select(tmp_path, monkeypatch, legacy=True, runtime=runtime)
    assert (choice.engine, choice.server) == ("python", "legacy")
    assert runtime.probes == 0


def test_a_cascade_fixture_stays_on_cascade(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    choice = _select(tmp_path, monkeypatch, model_path="dummy_textgen")
    assert (choice.engine, choice.server) == ("python", "cascade")


def test_an_unknown_architecture_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(serve_engine, "_resolve_architecture", lambda a: None)
    with pytest.raises(ValueError, match="no architecture for org/model"):
        _select(tmp_path, monkeypatch)


@pytest.mark.parametrize(
    ("arch", "reason"),
    [
        (
            {"task": PipelineTask.EMBEDDINGS_GENERATION},
            "the Mach worker serves text generation, not embeddings_generation",
        ),
        (
            {"images": True},
            "SomeForCausalLM takes images but registers no vision encoder for"
            " the Mach worker",
        ),
    ],
)
def test_an_architecture_gap_is_python_on_cascade(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    arch: dict[str, Any],
    reason: str,
) -> None:
    _use_arch(monkeypatch, **arch)
    runtime = _Runtime()
    choice = _select(tmp_path, monkeypatch, runtime=runtime)
    assert (choice.engine, choice.server) == ("python", "cascade")
    assert choice.reason == reason
    assert choice.describe("some-org/some-llm") == (
        f"Engine: some-org/some-llm → Python engine on cascade: {reason}"
        " [SomeForCausalLM]"
    )
    assert runtime.probes == 0


@pytest.mark.parametrize(
    ("encoding", "variant"),
    [
        ("bfloat16", "LlamaForCausalLM_ModuleV3"),
        ("float8_e4m3fn", "LlamaForCausalLM"),
    ],
)
def test_the_pick_reads_the_architecture_the_config_resolves_to(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    encoding: str,
    variant: str,
) -> None:
    # ModuleV3 Llama serves no FP8 checkpoint, so an FP8 config resolves to
    # the graph API variant, which is what max export builds.
    register_all_models()
    name = "LlamaForCausalLM"
    checkpoint = cast(
        MAXModelConfig,
        SimpleNamespace(
            quantization_encoding=encoding, _resolved_dtype_cast=(None, None)
        ),
    )
    model = SimpleNamespace(
        pipeline_stage=None,
        decode_context_parallel_degree=1,
        prefill_context_parallel=None,
        kv_cache=SimpleNamespace(hisparse_offload=False),
    )
    config = SimpleNamespace(
        models=SimpleNamespace(
            main_architecture_name=name, get={"main": model}.get
        ),
        runtime=SimpleNamespace(
            prefer_module_v3=config_module._resolve_prefer_module_v3(
                True, {"main": checkpoint}, name, PipelineTask.TEXT_GENERATION
            )
        ),
        task=PipelineTask.UNDEFINED,
        speculative=None,
        model=model,
        draft_model=None,
    )
    monkeypatch.setattr(
        serve_engine,
        "PipelineConfig",
        SimpleNamespace(from_args=lambda args: config),
    )
    picked: list[SupportedArchitecture] = []

    def spy(arch: SupportedArchitecture) -> CascadeSupport:
        picked.append(arch)
        return cascade_support(arch)

    monkeypatch.setattr(serve_engine, "cascade_support", spy)
    choice = _select(tmp_path, monkeypatch, runtime=_Runtime(has_mach=False))
    resolved = PIPELINE_REGISTRY.architecture_for_config(
        cast(PipelineConfig, config), PipelineTask.TEXT_GENERATION
    )
    assert resolved is not None and resolved.name == variant
    assert picked == [resolved]
    assert choice.reason == _NO_MACH


def test_a_pipeline_without_a_main_model_serves_on_the_python_engine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_arch(monkeypatch, task=PipelineTask.PIXEL_GENERATION)
    monkeypatch.setattr(
        serve_engine,
        "PipelineConfig",
        SimpleNamespace(from_args=lambda args: _ComponentPipelineConfig()),
    )
    choice = _select(tmp_path, monkeypatch)
    assert (choice.engine, choice.server) == ("python", "cascade")
    assert choice.reason == (
        "the Mach worker serves text generation, not pixel_generation"
    )
    assert (
        PIPELINE_REGISTRY.mach_only_reason(
            cast(PipelineConfig, _ComponentPipelineConfig()), None
        )
        is None
    )


def test_a_named_tokenizer_keeps_mach(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_config_gap: None
) -> None:
    _use_arch(monkeypatch)
    choice = _select(
        tmp_path, monkeypatch, flags={"tokenizer_impl": "pkg.mod:Tokenizer"}
    )
    assert (choice.engine, choice.server) == ("mach", "cascade")


def test_a_text_architecture_exports_once_then_boots_the_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_config_gap: None
) -> None:
    _use_arch(monkeypatch)
    exporter = _Exporter()

    first = _select(tmp_path, monkeypatch, exporter=exporter)
    assert (first.engine, first.server) == ("mach", "cascade")
    assert first.reason.startswith("artifact exported")
    assert first.describe("org/model").startswith(
        "Engine: org/model → Mach on cascade (artifact exported: "
    )
    assert first.describe("org/model").endswith(") [SomeForCausalLM]")
    assert first.artifact is not None and first.artifact.read_bytes()

    second = _select(tmp_path, monkeypatch, exporter=exporter)
    assert second.reason.startswith("artifact cached")
    assert second.artifact == first.artifact
    assert len(exporter.exports) == 1
    # Nothing but the artifact's directory is left in the cache.
    assert [p.name for p in tmp_path.iterdir()] == [first.artifact.parent.name]


def _fill(
    cache: ArtifactCache,
    exporter: _Exporter,
    model_path: str = "org/model",
    **dumped: JsonValue,
) -> tuple[Path, bool]:
    # Shaped like PipelineConfig.model_dump, which holds only ``models``.
    config = _config(models={"main": {"model_path": model_path}}, **dumped)
    return cache.fill(
        cache.keyed_inputs(config, exporter.format_version),
        lambda destination: exporter(PipelineArgs(model_path="m"), destination),
    )


def _reexport_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("Re-exporting")
    ]


def test_a_fill_records_its_keyed_inputs_next_to_the_artifact(
    tmp_path: Path,
) -> None:
    cache = ArtifactCache(tmp_path)
    artifact, cached = _fill(cache, _Exporter(), max_batch_size=16)
    assert not cached
    recorded = json.loads((artifact.parent / "key.json").read_text())
    assert recorded["config"]["max_batch_size"] == 16
    assert recorded["format"] == "1"
    assert recorded["gpu"] == "B200"


def test_a_changed_setting_is_named_when_the_artifact_is_re_exported(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cache = ArtifactCache(tmp_path)
    exporter = _Exporter()
    with caplog.at_level(logging.INFO, logger="max.pipelines"):
        _fill(cache, exporter, runtime={"max_batch_size": 16})
        assert _reexport_lines(caplog) == []
        _fill(cache, exporter, runtime={"max_batch_size": 15})
        assert _reexport_lines(caplog) == [
            "Re-exporting org/model: runtime.max_batch_size: 16 -> 15"
        ]
        # A cache hit explains nothing.
        _fill(cache, exporter, runtime={"max_batch_size": 15})
    assert len(_reexport_lines(caplog)) == 1


def test_a_build_change_is_reported_without_dumping_hashes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cache = ArtifactCache(tmp_path)
    exporter = _Exporter()
    _fill(cache, exporter, max_batch_size=16)
    monkeypatch.setattr(serve_engine, "_build_identity", lambda: "b2")
    with caplog.at_level(logging.INFO, logger="max.pipelines"):
        _fill(cache, exporter, max_batch_size=15)
    assert _reexport_lines(caplog) == [
        "Re-exporting org/model: max_batch_size: 16 -> 15; build changed"
    ]


def test_an_earlier_entry_without_key_json_adds_no_reason(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cache = ArtifactCache(tmp_path)
    exporter = _Exporter()
    artifact, _ = _fill(cache, exporter, max_batch_size=16)
    (artifact.parent / "key.json").unlink()
    with caplog.at_level(logging.INFO, logger="max.pipelines"):
        _fill(cache, exporter, max_batch_size=15)
    assert _reexport_lines(caplog) == []


def test_an_earlier_entry_of_another_model_adds_no_reason(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cache = ArtifactCache(tmp_path)
    exporter = _Exporter()
    _fill(cache, exporter, model_path="org/other", max_batch_size=16)
    with caplog.at_level(logging.INFO, logger="max.pipelines"):
        _fill(cache, exporter, max_batch_size=15)
    assert _reexport_lines(caplog) == []


def test_the_reason_diffs_against_the_newest_earlier_entry(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cache = ArtifactCache(tmp_path)
    exporter = _Exporter()
    older, _ = _fill(cache, exporter, max_batch_size=16)
    newer, _ = _fill(cache, exporter, max_batch_size=14)
    os.utime(older.parent / "key.json", ns=(1_000_000_000, 1_000_000_000))
    os.utime(newer.parent / "key.json", ns=(2_000_000_000, 2_000_000_000))
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="max.pipelines"):
        _fill(cache, exporter, max_batch_size=15)
    assert _reexport_lines(caplog) == [
        "Re-exporting org/model: max_batch_size: 14 -> 15"
    ]


def test_a_corrupt_key_json_never_fails_the_export(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cache = ArtifactCache(tmp_path)
    exporter = _Exporter()
    artifact, _ = _fill(cache, exporter, max_batch_size=16)
    (artifact.parent / "key.json").write_text("{not json")
    with caplog.at_level(logging.INFO, logger="max.pipelines"):
        _, cached = _fill(cache, exporter, max_batch_size=15)
    assert not cached
    assert _reexport_lines(caplog) == []


def test_a_failed_key_json_write_keeps_the_export(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    write_text = Path.write_text

    def refuse_key_json(
        path: Path,
        data: str,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> int:
        if path.name == "key.json":
            # Leaves a partial file, as a write that runs out of space does.
            write_text(path, data[:10], encoding, errors, newline)
            raise OSError("disk full")
        return write_text(path, data, encoding, errors, newline)

    monkeypatch.setattr(Path, "write_text", refuse_key_json)
    artifact, cached = _fill(ArtifactCache(tmp_path), _Exporter())
    assert not cached
    assert artifact.exists()
    assert not (artifact.parent / "key.json").exists()


def test_a_text_architecture_falls_back_in_a_build_without_mach(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_arch(monkeypatch)
    exporter = _Exporter()
    choice = _select(
        tmp_path, monkeypatch, runtime=_Runtime(False), exporter=exporter
    )
    assert (choice.engine, choice.server) == ("python", "cascade")
    assert choice.reason == _NO_MACH
    assert not exporter.exports


@pytest.mark.parametrize(
    ("mach_only", "message"),
    [
        (False, "boom. Pass --legacy to serve on the Python engine.$"),
        (True, "^boom$"),
    ],
)
def test_a_failed_export_fails_startup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    no_config_gap: None,
    mach_only: bool,
    message: str,
) -> None:
    _use_arch(monkeypatch, mach_only=mach_only)
    with pytest.raises(RuntimeError, match=message):
        _select(tmp_path, monkeypatch, exporter=_Exporter("boom"))
    # A failed export leaves no partial artifact behind.
    assert not list(tmp_path.iterdir())


def test_a_config_gap_falls_back_before_exporting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_arch(monkeypatch)
    monkeypatch.setattr(
        serve_engine, "mach_worker_gap", lambda c, a: "LoRA is not supported"
    )
    exporter = _Exporter()
    choice = _select(tmp_path, monkeypatch, exporter=exporter)
    assert choice.engine == "python"
    assert choice.reason == "LoRA is not supported"
    assert not exporter.exports


def test_structured_output_without_a_format_spec_falls_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_config_gap: None
) -> None:
    monkeypatch.setattr(
        serve_engine,
        "PipelineConfig",
        SimpleNamespace(from_args=lambda args: _config(structured=True)),
    )
    _use_arch(monkeypatch)
    exporter = _Exporter()
    choice = _select(tmp_path, monkeypatch, exporter=exporter)
    assert choice.engine == "python"
    assert choice.server == "cascade"
    assert choice.reason == (
        "SomeForCausalLM names no FormatSpec document for org/model, which"
        " the Mach worker needs for --enable-structured-output"
    )
    assert not exporter.exports
    _use_arch(monkeypatch, format_spec=tmp_path / "formatspec.json")
    assert _select(tmp_path, monkeypatch).engine == "mach"
    _use_arch(monkeypatch, format_spec=lambda repo: None)
    assert _select(tmp_path, monkeypatch).engine == "python"
    _use_arch(monkeypatch, format_spec=lambda repo: tmp_path / "spec.json")
    assert _select(tmp_path, monkeypatch).engine == "mach"


def test_structured_output_without_a_format_spec_fails_a_mach_only_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_config_gap: None
) -> None:
    monkeypatch.setattr(
        serve_engine,
        "PipelineConfig",
        SimpleNamespace(from_args=lambda args: _config(structured=True)),
    )
    _use_arch(monkeypatch, mach_only=True)
    with pytest.raises(
        ValueError,
        match="runs only on Mach, and SomeForCausalLM names no FormatSpec",
    ):
        _select(tmp_path, monkeypatch)


def test_a_mach_only_architecture_fails_on_a_miss(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_arch(monkeypatch, mach_only=True)
    with pytest.raises(ValueError, match=f"runs only on Mach, and {_NO_MACH}"):
        _select(tmp_path, monkeypatch, runtime=_Runtime(False))


@pytest.mark.parametrize(
    ("config", "reason"),
    [
        ({"dcp": 2}, "context parallelism runs only on Mach"),
        ({"hisparse": True}, "HiSparse offload runs only on Mach"),
    ],
)
def test_what_only_mach_serves_takes_mach_or_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config: dict[str, Any],
    reason: str,
) -> None:
    _use_arch(monkeypatch, images=True)
    monkeypatch.setattr(
        serve_engine,
        "PipelineConfig",
        SimpleNamespace(from_args=lambda args: _config(**config)),
    )
    monkeypatch.setattr(
        serve_engine, "mach_worker_gap", lambda c, a: "LoRA is not supported"
    )
    with pytest.raises(ValueError, match=f"{reason}, and LoRA"):
        _select(tmp_path, monkeypatch)
    monkeypatch.setattr(serve_engine, "mach_worker_gap", lambda c, a: None)
    assert _select(tmp_path, monkeypatch).engine == "mach"


def test_an_artifact_boots_on_mach_without_exporting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_config_gap: None
) -> None:
    _use_arch(monkeypatch)
    exporter = _Exporter()
    artifact = tmp_path / "model.m"
    choice = _select(
        tmp_path, monkeypatch, exporter=exporter, artifact=artifact
    )
    assert (choice.engine, choice.server) == ("mach", "cascade")
    assert choice.artifact == artifact
    assert not exporter.exports


@pytest.mark.parametrize(
    ("legacy", "has_mach", "gap", "reason"),
    [
        (True, True, None, "--legacy"),
        (False, False, None, _NO_MACH),
        (False, True, "the Mach worker needs a GPU", "needs a GPU"),
    ],
)
def test_an_artifact_never_falls_back_to_the_python_engine(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    legacy: bool,
    has_mach: bool,
    gap: str | None,
    reason: str,
) -> None:
    _use_arch(monkeypatch)
    monkeypatch.setattr(serve_engine, "mach_worker_gap", lambda c, a: gap)
    with pytest.raises(ValueError, match=f"max export artifact.*{reason}"):
        _select(
            tmp_path,
            monkeypatch,
            legacy=legacy,
            runtime=_Runtime(has_mach),
            artifact=tmp_path / "model.m",
        )


def _write_artifact(
    path: Path,
    pipeline: PipelineArgs,
    *,
    version: int = ARTIFACT_VERSION,
    **inputs: Any,
) -> Path:
    path.mkdir()
    metadata = ArtifactMetadata(
        artifact_version=version,
        model_sources=(HuggingFaceRef("org/model", "abc123"),),
        max_version="26.8.0",
        export_time="2026-12-08T00:00:00Z",
        host_system="Linux",
        host_machine="x86_64",
        files={},
        export_inputs={
            "pipeline": pipeline.model_dump(
                mode="json",
                exclude={"config_file", "section_name"},
            ),
            **inputs,
        },
    )
    (path / "metadata.json").write_text(json.dumps(metadata.to_dict()))
    return path


def test_artifact_args_are_the_exported_ones(tmp_path: Path) -> None:
    exported = PipelineArgs(
        model_path="org/model",
        trust_remote_code=True,
        runtime=PipelineRuntimeConfig(max_batch_size=16),
        quantization_format="nvfp4",
        targets=["down_proj"],
    )
    artifact = _write_artifact(tmp_path / "model.m", exported)
    assert is_artifact_path(str(artifact))
    assert not is_artifact_path(str(tmp_path))

    args = artifact_pipeline_args(artifact, {"served_model_name": "chat"})
    assert args.model_path == "org/model"
    assert args.trust_remote_code
    assert args.runtime.max_batch_size == 16
    assert args.served_model_name == "chat"
    # The weights are the commit the export read.
    assert args.huggingface_model_revision == "abc123"
    assert args.huggingface_weight_revision == "abc123"
    # The quantizers are in the graphs already.
    assert args.quantization_format is None
    assert args.targets == []


def test_artifact_args_refuse_what_the_artifact_fixes(tmp_path: Path) -> None:
    artifact = _write_artifact(
        tmp_path / "model.m", PipelineArgs(model_path="org/model")
    )
    with pytest.raises(ValueError, match="fixes trust_remote_code"):
        artifact_pipeline_args(artifact, {"trust_remote_code": True})


@pytest.mark.parametrize(
    ("version", "inputs", "message"),
    [
        (ARTIFACT_VERSION - 1, {}, "Regenerate the artifact"),
        (
            ARTIFACT_VERSION,
            {"pipeline_parallel_partition": [10, 10]},
            "pipeline stages",
        ),
    ],
)
def test_artifact_args_refuse_an_artifact_serve_cannot_boot(
    tmp_path: Path, version: int, inputs: dict[str, Any], message: str
) -> None:
    artifact = _write_artifact(
        tmp_path / "model.m",
        PipelineArgs(model_path="org/model"),
        version=version,
        **inputs,
    )
    with pytest.raises(ArtifactError, match=message):
        artifact_pipeline_args(artifact)


def test_cache_key_ignores_overlap_but_tracks_its_inputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cache = ArtifactCache(tmp_path)
    base = cache.key(_config(), "1")
    overlap_off = _config(runtime={"disable_overlap": True})
    assert cache.key(overlap_off, "1") == base
    assert cache.key(_config(max_batch_size=8), "1") != base
    # The KV tier is built at boot, so it doesn't change the graphs.
    tier = {"type": "rust_tiered", "host_offload_max_gb": 400}
    no_tier = cache.key(_config(models={"main": {"kv_cache": {}}}), "1")
    assert (
        cache.key(
            _config(
                models={"main": {"kv_cache": {"kv_connector_config": tier}}}
            ),
            "1",
        )
        == no_tier
    )
    assert (
        cache.key(
            _config(models={"main": {"kv_cache": {"page_size": 64}}}), "1"
        )
        != no_tier
    )
    # The engine pins the HiSparse host mirror at boot.
    mirror = {"hisparse_host_gb": 64}
    assert (
        cache.key(_config(models={"main": {"kv_cache": mirror}}), "1")
        == no_tier
    )
    assert cache.key(_config(), "2") != base
    monkeypatch.setattr(serve_engine, "_gpu_target", lambda: "MI355")
    assert cache.key(_config(), "1") != base
    monkeypatch.setattr(serve_engine, "_gpu_target", lambda: "B200")
    monkeypatch.setattr(serve_engine, "_build_identity", lambda: "b2")
    assert cache.key(_config(), "1") != base


_MI355_JSON = json.dumps(
    {
        "gpu_data": [
            {
                "gpu": gpu,
                "asic": {
                    "market_name": "AMD Instinct MI355X",
                    "target_graphics_version": "gfx950",
                },
            }
            for gpu in range(2)
        ]
    }
)


def _fake_smi(
    monkeypatch: pytest.MonkeyPatch,
    outputs: Mapping[str, str | None],
    seen_env: list[Mapping[str, str]] | None = None,
) -> None:
    """Installs fake GPU listing tools; a ``None`` output exits nonzero."""
    monkeypatch.setattr(
        serve_engine.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in outputs else None,
    )

    def run(command: list[str], **kwargs: Any) -> SimpleNamespace:
        if seen_env is not None:
            seen_env.append(kwargs["env"])
        output = outputs[command[0]]
        if output is None:
            raise subprocess.CalledProcessError(1, command)
        return SimpleNamespace(stdout=output)

    monkeypatch.setattr(serve_engine.subprocess, "run", run)


def test_gpu_target_reads_amd_smi_json_without_bazel_python_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(serve_engine, "_KFD_NODES", tmp_path)
    monkeypatch.setenv("PYTHONPATH", "/bazel/runfiles")
    monkeypatch.setenv("RUNFILES_DIR", "/bazel/runfiles")
    seen_env: list[Mapping[str, str]] = []
    _fake_smi(monkeypatch, {"amd-smi": _MI355_JSON}, seen_env)
    assert _gpu_target() == "AMD Instinct MI355X,gfx950"
    assert "PYTHONPATH" not in seen_env[0]
    assert "RUNFILES_DIR" not in seen_env[0]


def test_gpu_target_falls_back_to_kfd_topology_when_amd_smi_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for node, version in (("0", "0"), ("1", "90500"), ("2", "90500")):
        (tmp_path / node).mkdir()
        (tmp_path / node / "properties").write_text(
            f"cpu_cores_count 0\ngfx_target_version {version}\n"
        )
    monkeypatch.setattr(serve_engine, "_KFD_NODES", tmp_path)
    _fake_smi(monkeypatch, {"amd-smi": None})
    assert _gpu_target() == "gfx_target_version 90500"


def test_gpu_target_survives_every_listing_failing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(serve_engine, "_KFD_NODES", tmp_path)
    _fake_smi(monkeypatch, {"nvidia-smi": None, "amd-smi": "not json"})
    assert _gpu_target() == "no-gpu-listing"


def test_gpu_target_reads_nvidia_smi(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(serve_engine, "_KFD_NODES", tmp_path)
    _fake_smi(
        monkeypatch,
        {"nvidia-smi": "NVIDIA B200, 10.0\nNVIDIA B200, 10.0\n"},
    )
    assert _gpu_target() == "NVIDIA B200, 10.0"


@pytest.mark.parametrize(
    "rebuilt", ["max/lib/libmax.so", "max/lib/mojo/kernels.mojopkg"]
)
def test_build_identity_tracks_native_libraries_and_kernels(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rebuilt: str
) -> None:
    # A dev build keeps its version string, so rebuilding a kernel package or
    # a native library must still change the key, not boot stale MEFs.
    package = tmp_path / "max"
    for name in ("graph.py", "lib/libmax.so", "lib/mojo/kernels.mojopkg"):
        (package / name).parent.mkdir(parents=True, exist_ok=True)
        (package / name).write_bytes(b"v1")
    monkeypatch.setattr(
        importlib.import_module("max"), "__path__", [str(package)]
    )
    before = _build_identity()
    (tmp_path / rebuilt).write_bytes(b"v2, longer")
    assert _build_identity() != before


def _gap_config(**overrides: Any) -> PipelineConfig:
    """A config the Mach worker serves, with *overrides* replacing fields."""
    connector = overrides.pop("connector", {})
    model = SimpleNamespace(
        weight_path=overrides.pop(
            "weight_path", [Path("model-00001-of-00002.safetensors")]
        ),
        huggingface_config=SimpleNamespace(),
        default_device_spec=SimpleNamespace(device_type="gpu"),
        device_specs=[object()] * overrides.pop("devices", 8),
        data_parallel_degree=overrides.pop("dp", 1),
        kv_cache=SimpleNamespace(
            kv_connector_config=SimpleNamespace(
                type=SimpleNamespace(value=connector.get("type", "null")),
                block_store_endpoint=connector.get("block_store_endpoint"),
                host_offload_max_gb=connector.get("host_offload_max_gb"),
            ),
            enable_prefix_caching=overrides.pop("prefix_caching", True),
            hisparse_offload=overrides.pop("hisparse", False),
            hisparse_host_gb=overrides.pop("hisparse_host_gb", None),
            kv_cache_hash_algo=overrides.pop("hash_algo", "ahash64"),
            kv_cache_hash_seed=overrides.pop("hash_seed", None),
        ),
    )
    fields: dict[str, Any] = {
        "model": model,
        "draft_model": None,
        "speculative": None,
        "runtime": SimpleNamespace(ep_size=overrides.pop("ep", 1)),
        "lora": None,
    }
    fields.update(overrides)
    return cast(PipelineConfig, SimpleNamespace(**fields))


class _ReplicatedDecoder:
    supports_data_parallel = True


class _ExpertParallelConfig(ExpertParallelDeploymentConfig):
    pass


class _LocalExpertConfig(DeploymentConfig):
    expert_parallel_communication = False


def _gap_arch(**overrides: Any) -> Any:
    fields: dict[str, Any] = {
        "name": "Arch",
        "task": PipelineTask.TEXT_GENERATION,
        "input_modalities": {InputModality.TEXT},
        "modules": {"decoder": object},
        "pipeline_model": _Decoder,
        "config": object,
        "prefix_caching_in_artifacts": False,
        "required_arguments": {},
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _spec(**overrides: Any) -> SimpleNamespace:
    fields: dict[str, Any] = {
        "speculative_method": "mtp",
        "synthetic_acceptance_rate": None,
        "use_relaxed_acceptance_for_thinking": False,
        "use_greedy_acceptance": False,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_mach_worker_gap_names_unsupported_features() -> None:
    config = _gap_config
    arch = _gap_arch()
    assert serve_engine.mach_worker_gap(config(), arch) is None
    assert "LoRA" in str(
        serve_engine.mach_worker_gap(
            config(lora=SimpleNamespace(enable_lora=True)), arch
        )
    )
    embeddings = cast(
        Any, SimpleNamespace(task=PipelineTask.EMBEDDINGS_GENERATION)
    )
    assert "text generation" in str(
        serve_engine.mach_worker_gap(config(), embeddings)
    )


def test_mach_worker_gap_refuses_block_diffusion() -> None:
    # The engine boots a block-diffusion artifact only with flags the worker
    # doesn't pass, so it serves on the Python engine.
    denoiser = {"decoder": object, "block_diffusion": object}
    gap = serve_engine.mach_worker_gap(
        _gap_config(), _gap_arch(modules=denoiser)
    )
    assert gap == "the Mach worker does not serve block diffusion yet"


def test_mach_worker_gap_needs_a_hisparse_host_mirror_size() -> None:
    gap = serve_engine.mach_worker_gap
    assert gap(_gap_config(hisparse=True), _gap_arch()) == (
        "--hisparse-offload needs --hisparse-host-gb, the host mirror size"
    )
    sized = _gap_config(hisparse=True, hisparse_host_gb=64.0)
    assert gap(sized, _gap_arch()) is None


def test_mach_worker_gap_refuses_a_kv_hash_other_than_unseeded_ahash() -> None:
    # The engine and the router key blocks by unseeded aHash, so another
    # hash serves on the Python engine instead of being ignored.
    gap = serve_engine.mach_worker_gap
    arch = _gap_arch()
    assert gap(_gap_config(hash_algo="sha256"), arch) == (
        "--kv-cache-hash-algo sha256 is not supported by the Mach engine,"
        " which hashes KV blocks with unseeded ahash64"
    )
    seed = "ab" * 32
    assert gap(_gap_config(hash_seed=seed), arch) == (
        "--kv-cache-hash-seed is not supported by the Mach engine, which"
        " hashes KV blocks with unseeded ahash64"
    )

    def hash_gap(kv_cache: KVCacheConfig) -> str | None:
        model = SimpleNamespace(kv_cache=kv_cache)
        config = cast(PipelineConfig, SimpleNamespace(model=model))
        return serve_engine._kv_hash_gap(config)

    assert hash_gap(KVCacheConfig()) is None
    assert "sha256" in str(hash_gap(KVCacheConfig(kv_cache_hash_algo="sha256")))
    assert "seed" in str(hash_gap(KVCacheConfig(kv_cache_hash_seed=seed)))


def test_mach_worker_gap_needs_safetensors_weights() -> None:
    gap = serve_engine.mach_worker_gap
    arch = _gap_arch()
    gguf = [Path("llama-3.1-8b-instruct-q4_k_m.gguf")]
    assert gap(_gap_config(weight_path=gguf), arch) == (
        "the Mach engine loads safetensors weights, not"
        " llama-3.1-8b-instruct-q4_k_m.gguf"
    )
    draft = SimpleNamespace(weight_path=gguf)
    assert "q4_k_m.gguf" in str(gap(_gap_config(draft_model=draft), arch))


def test_mach_worker_gap_needs_a_vision_encoder_for_images() -> None:
    gap = serve_engine.mach_worker_gap
    images = {InputModality.TEXT, InputModality.IMAGE}
    vision = {"decoder": object, "vision": object}
    assert gap(_gap_config(), _gap_arch(input_modalities=images)) == (
        "Arch takes images but registers no vision encoder for the Mach worker"
    )
    assert (
        gap(_gap_config(), _gap_arch(input_modalities=images, modules=vision))
        is None
    )
    # Its pipeline model builds the graphs of an architecture that registers
    # none.
    assert (
        gap(_gap_config(), _gap_arch(input_modalities=images, modules={}))
        is None
    )


def test_mach_worker_gap_serves_spec_decode_the_engine_boots() -> None:
    arch = _gap_arch()
    gap = serve_engine.mach_worker_gap
    assert gap(_gap_config(speculative=_spec()), arch) is None
    assert (
        gap(_gap_config(speculative=_spec(speculative_method=None)), arch)
        is None
    )
    assert "synthetic acceptance" in str(
        gap(_gap_config(speculative=_spec(synthetic_acceptance_rate=0.5)), arch)
    )
    assert "relaxed acceptance" in str(
        gap(
            _gap_config(
                speculative=_spec(use_relaxed_acceptance_for_thinking=True)
            ),
            arch,
        )
    )
    assert "greedy-acceptance" in str(
        gap(_gap_config(speculative=_spec(use_greedy_acceptance=True)), arch)
    )


def test_mach_worker_gap_serves_data_parallel_decoders() -> None:
    gap = serve_engine.mach_worker_gap
    replicated = _gap_arch(modules={"decoder": _ReplicatedDecoder})
    assert gap(_gap_config(dp=8), replicated) is None
    assert "does not support data parallelism (dp=8)" in str(
        gap(_gap_config(dp=8), _gap_arch())
    )
    # A registration without modules has no decoder to check.
    assert "data parallelism" in str(
        gap(_gap_config(dp=8), _gap_arch(modules={}))
    )
    assert "one replica per device" in str(gap(_gap_config(dp=4), replicated))


def test_mach_worker_gap_serves_single_node_expert_parallelism() -> None:
    gap = serve_engine.mach_worker_gap
    exchange = _gap_arch(config=_ExpertParallelConfig)
    assert gap(_gap_config(ep=8), exchange) is None
    assert gap(_gap_config(ep=8), _gap_arch(config=_LocalExpertConfig)) is None
    assert "across nodes" in str(gap(_gap_config(ep=16), exchange))
    assert "does not support expert parallelism (ep=8)" in str(
        gap(_gap_config(ep=8), _gap_arch())
    )
    assert "does not support expert parallelism" in str(
        gap(_gap_config(ep=8), _gap_arch(config=DeploymentConfig))
    )


def test_a_spec_decode_pairing_serves_its_targets_expert_parallelism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def gap(target_config: type) -> str | None:
        pairing = SimpleNamespace(target=_gap_arch(config=target_config))
        monkeypatch.setattr(
            spec_decode_pipeline_model._Pairing,
            "from_pipeline_config",
            lambda config: pairing,
        )
        return serve_engine._expert_parallel_gap(
            _gap_config(ep=8),
            _gap_arch(name="Arch+mtp", pipeline_model=SpecDecodePipelineModel),
        )

    assert gap(_ExpertParallelConfig) is None
    assert gap(DeploymentConfig) == (
        "Arch+mtp does not support expert parallelism (ep=8)"
    )


def test_mach_worker_gap_serves_the_engine_kv_tiers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gap = serve_engine.mach_worker_gap
    arch = _gap_arch()
    tiered = {"type": "rust_tiered", "host_offload_max_gb": 400}
    assert gap(_gap_config(connector=tiered), arch) is None
    assert "needs host_offload_max_gb" in str(
        gap(_gap_config(connector={"type": "rust_tiered"}), arch)
    )
    no_prefix = _gap_arch(required_arguments={"enable_prefix_caching": False})
    assert "needs prefix caching" in str(
        gap(_gap_config(connector=tiered), no_prefix)
    )
    in_artifacts = _gap_arch(
        required_arguments={"enable_prefix_caching": False},
        prefix_caching_in_artifacts=True,
    )
    assert (
        gap(_gap_config(connector=tiered, prefix_caching=False), in_artifacts)
        is None
    )
    assert "needs prefix caching" in str(
        gap(_gap_config(connector=tiered, prefix_caching=False), arch)
    )
    assert "local KV connector" in str(
        gap(_gap_config(connector={"type": "local"}), arch)
    )

    dkv = {"type": "dkv", "block_store_endpoint": "ipc:///run/dkv.sock"}
    monkeypatch.setattr(serve_engine.sys, "platform", "linux")
    monkeypatch.setattr(serve_engine.platform, "machine", lambda: "x86_64")
    assert gap(_gap_config(connector=dkv), arch) is None
    assert "needs prefix caching" in str(
        gap(_gap_config(connector=dkv, prefix_caching=False), arch)
    )
    assert "block_store_endpoint" in str(
        gap(_gap_config(connector={"type": "dkv"}), arch)
    )
    monkeypatch.setattr(serve_engine.platform, "machine", lambda: "aarch64")
    assert "x86_64" in str(gap(_gap_config(connector=dkv), arch))


def test_mach_worker_gap_needs_a_decoder_graph_by_role() -> None:
    gap = serve_engine.mach_worker_gap
    assert gap(_gap_config(), _gap_arch(pipeline_model=_Decoder)) is None
    assert (
        serve_engine._architecture_gap(
            _gap_arch(pipeline_model=SpecDecodePipelineModel)
        )
        is None
    )
    for unregistered in (None, _UnregisteredGraph, _LegacyGraph):
        assert "registers no decoder graph by role" in str(
            gap(_gap_config(), _gap_arch(pipeline_model=unregistered))
        )


_UNNAMED = (
    "names no checkpoint weights for its decoder graph, which the Mach engine"
    " loads by name"
)


def _registered(name: str, *, module_v3: bool) -> SupportedArchitecture:
    register_all_models()
    arch = PIPELINE_REGISTRY.retrieve_architecture(
        name, prefer_module_v3=module_v3
    )
    assert arch is not None
    return arch


def test_mach_worker_gap_needs_named_decoder_weights() -> None:
    gap = serve_engine.mach_worker_gap
    # The graph-API Llama loads safetensors through an adapter function.
    graph_api = _registered("LlamaForCausalLM", module_v3=False)
    assert gap(_gap_config(), graph_api) == f"LlamaForCausalLM {_UNNAMED}"
    rules = replace(graph_api, use_weight_rules=True, weight_rules=lambda c: ())
    assert gap(_gap_config(), rules) is None
    module_v3 = _registered("LlamaForCausalLM", module_v3=True)
    assert gap(_gap_config(), module_v3) is None
    assert _UNNAMED in str(
        gap(_gap_config(), _gap_arch(pipeline_model=_UnnamedDecoder))
    )


class _NamedDraftConfig:
    """A legacy draft's config class, whose builder names its weights."""

    @classmethod
    def weight_entries(cls, context: object, config: object) -> list[object]:
        raise NotImplementedError


def _pair(
    monkeypatch: pytest.MonkeyPatch, target: type, draft: SimpleNamespace
) -> None:
    pairing = SimpleNamespace(
        target=_gap_arch(pipeline_model=target), draft=draft
    )
    monkeypatch.setattr(
        spec_decode_pipeline_model._Pairing,
        "from_pipeline_config",
        lambda config: pairing,
    )


def test_mach_worker_gap_needs_a_spec_decode_pairing_to_name_both(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def gap() -> str | None:
        return serve_engine.mach_worker_gap(
            _gap_config(speculative=_spec()),
            _gap_arch(name="Arch+mtp", pipeline_model=SpecDecodePipelineModel),
        )

    legacy = {"draft": None, "pipeline_model": None}
    _pair(monkeypatch, _Decoder, SimpleNamespace(**legacy, config=object))
    assert gap() == f"Arch+mtp {_UNNAMED}"
    named = SimpleNamespace(**legacy, config=_NamedDraftConfig)
    _pair(monkeypatch, _Decoder, named)
    assert gap() is None
    _pair(monkeypatch, _UnnamedDecoder, named)
    assert gap() == f"Arch+mtp {_UNNAMED}"

    def registered(adapter: object) -> SimpleNamespace:
        return SimpleNamespace(
            draft=object(), artifact_adapter=lambda config: adapter
        )

    _pair(monkeypatch, _Decoder, registered(WeightTransform(())))
    assert gap() is None
    _pair(monkeypatch, _Decoder, registered(lambda state_dict: state_dict))
    assert gap() == f"Arch+mtp {_UNNAMED}"


_CACHE_ENVS = (
    ARTIFACT_CACHE_ENV,
    "MODULAR_CACHE_DIR",
    "MODULAR_HOME",
    "XDG_CACHE_HOME",
)


@pytest.fixture
def fake_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    for name in _CACHE_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: home)
    return home


@pytest.mark.parametrize(
    ("env", "make_modular_dir", "expected"),
    [
        ({}, False, "home/.cache/modular/artifacts"),
        ({}, True, "home/.modular/artifacts"),
        ({"XDG_CACHE_HOME": "xdg"}, False, "xdg/modular/artifacts"),
        ({"XDG_CACHE_HOME": "xdg"}, True, "home/.modular/artifacts"),
        ({"MODULAR_HOME": "mh"}, True, "mh/cache/artifacts"),
        (
            {"MODULAR_HOME": "mh", "XDG_CACHE_HOME": "xdg"},
            False,
            "mh/cache/artifacts",
        ),
        (
            {"MODULAR_CACHE_DIR": "mcd", "MODULAR_HOME": "mh"},
            True,
            "mcd/artifacts",
        ),
        (
            {"MODULAR_CACHE_DIR": "mcd", ARTIFACT_CACHE_ENV: "serve"},
            True,
            "serve",
        ),
    ],
)
def test_artifact_cache_root_follows_max_cache_precedence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake_home: Path,
    env: dict[str, str],
    make_modular_dir: bool,
    expected: str,
) -> None:
    if make_modular_dir:
        (fake_home / ".modular").mkdir()
    for name, value in env.items():
        monkeypatch.setenv(name, str(tmp_path / value))
    assert ArtifactCache().root == tmp_path / expected


def test_default_cache_root_reads_the_environment_when_called(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_home: Path
) -> None:
    assert _default_cache_root() == fake_home / ".cache/modular/artifacts"
    monkeypatch.setenv("MODULAR_CACHE_DIR", str(tmp_path / "late"))
    assert _default_cache_root() == tmp_path / "late/artifacts"


def test_artifact_cache_root_needs_no_home_when_xdg_is_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_home: Path
) -> None:
    def no_home() -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.delenv("HOME")
    monkeypatch.setattr(Path, "home", no_home)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert _default_cache_root() == tmp_path / "xdg/modular/artifacts"


def test_an_explicit_artifact_cache_root_beats_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_home: Path
) -> None:
    monkeypatch.setenv(ARTIFACT_CACHE_ENV, str(tmp_path / "serve"))
    monkeypatch.setenv("MODULAR_CACHE_DIR", str(tmp_path / "mcd"))
    assert ArtifactCache(tmp_path / "explicit").root == tmp_path / "explicit"
