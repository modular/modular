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
import subprocess
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from max._artifact import ArtifactError, HuggingFaceRef
from max._artifact.metadata import ARTIFACT_VERSION, ArtifactMetadata
from max.pipelines.lib import (
    PipelineArgs,
    PipelineConfig,
    PipelineRuntimeConfig,
    ServeEngine,
    serve_engine,
)
from max.pipelines.lib.registration_runtime import (
    DeploymentConfig,
    ExpertParallelDeploymentConfig,
)
from max.pipelines.lib.serve_engine import (
    ARTIFACT_CACHE_ENV,
    ENGINE_ENV,
    ArtifactCache,
    EngineChoice,
    _build_identity,
    _default_cache_root,
    _gpu_target,
    artifact_pipeline_args,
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


class CommonTextGenPipeline:
    """Stands in for cascade's common text-generation pipeline, by name."""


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
    return cast(
        PipelineConfig,
        SimpleNamespace(
            model_dump=lambda **_: {
                "runtime": {"disable_overlap": False},
                **dumped,
            },
            model=SimpleNamespace(
                huggingface_weight_repo=SimpleNamespace(
                    repo_id="org/model", revision="main"
                )
            ),
        ),
    )


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENGINE_ENV, raising=False)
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
    engine: ServeEngine | None,
    factory: object = CommonTextGenPipeline,
) -> None:
    arch = (
        None
        if engine is None
        else SimpleNamespace(
            name="SomeForCausalLM",
            engine=engine,
            cascade_pipeline_factory=factory,
            task=PipelineTask.TEXT_GENERATION,
        )
    )
    monkeypatch.setattr(serve_engine, "_resolve_architecture", lambda a: arch)


def _select(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    force_cascade: bool | None = None,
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
        force_cascade=force_cascade,
        exporter=exporter or _Exporter(),
        cache=ArtifactCache(tmp_path),
        artifact=artifact,
    )


def test_no_cascade_is_legacy_without_probing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runtime = _Runtime()
    choice = _select(
        tmp_path, monkeypatch, force_cascade=False, runtime=runtime
    )
    assert (choice.engine, choice.server) == ("python", "legacy")
    assert runtime.probes == 0


def test_a_cascade_fixture_stays_on_cascade(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    choice = _select(tmp_path, monkeypatch, model_path="dummy_textgen")
    assert (choice.engine, choice.server) == ("python", "cascade")


def test_an_unknown_architecture_stays_on_legacy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Cascade cannot build a pipeline without an architecture, so the
    # automatic pick leaves the model on the legacy server and says so.
    _use_arch(monkeypatch, None)
    choice = _select(tmp_path, monkeypatch)
    assert (choice.engine, choice.server) == ("python", "legacy")
    assert "legacy server" in choice.describe("some-org/some-llm")


def test_an_unmigrated_architecture_is_python_on_cascade(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # With no flag, every model cascade can build serves on cascade: the
    # MAX model worker when the architecture has not migrated to Mach.
    _use_arch(monkeypatch, ServeEngine.PYTHON)
    runtime = _Runtime()
    choice = _select(tmp_path, monkeypatch, runtime=runtime)
    assert (choice.engine, choice.server) == ("python", "cascade")
    assert choice.reason == "not migrated to Mach"
    assert "on cascade" in choice.describe("some-org/some-llm")
    assert runtime.probes == 0


def test_cascade_keeps_an_unmigrated_model_on_the_python_engine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # --cascade picks the server; the declaration still picks the engine.
    _use_arch(monkeypatch, ServeEngine.PYTHON)
    exporter = _Exporter()
    choice = _select(
        tmp_path, monkeypatch, force_cascade=True, exporter=exporter
    )
    assert (choice.engine, choice.server) == ("python", "cascade")
    assert choice.reason == "not migrated to Mach"
    assert not exporter.exports


def test_cascade_keeps_the_config_gap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_arch(monkeypatch, ServeEngine.MACH)
    monkeypatch.setattr(
        serve_engine, "mach_worker_gap", lambda c, a: "LoRA is not supported"
    )
    choice = _select(tmp_path, monkeypatch, force_cascade=True)
    assert (choice.engine, choice.server) == ("python", "cascade")
    assert choice.reason == "LoRA is not supported"


def test_cascade_serves_a_migrated_model_on_mach(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_config_gap: None
) -> None:
    _use_arch(monkeypatch, ServeEngine.MACH)
    choice = _select(tmp_path, monkeypatch, force_cascade=True)
    assert (choice.engine, choice.server) == ("mach", "cascade")
    assert choice.artifact is not None


def test_cascade_keeps_the_max_worker_without_mach(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_arch(monkeypatch, ServeEngine.MACH)
    exporter = _Exporter()
    choice = _select(
        tmp_path,
        monkeypatch,
        force_cascade=True,
        runtime=_Runtime(False),
        exporter=exporter,
    )
    assert (choice.engine, choice.server) == ("python", "cascade")
    assert choice.reason == _NO_MACH
    assert not exporter.exports


@pytest.mark.parametrize(
    ("args", "reason"),
    [
        (
            {"model_worker_impl": "pkg.mod:Worker"},
            "--model-worker-impl names the model worker",
        ),
        (
            {"tokenizer_impl": "pkg.mod:Tokenizer"},
            "--tokenizer-impl keeps the MAX model worker",
        ),
    ],
)
@pytest.mark.parametrize("force_cascade", [True, None])
def test_cascade_worker_overrides_skip_the_export(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    args: dict[str, str],
    reason: str,
    force_cascade: bool | None,
) -> None:
    # A migrated model keeps cascade with the named worker, flag or not.
    _use_arch(monkeypatch, ServeEngine.MACH)
    exporter = _Exporter()
    choice = _select(
        tmp_path,
        monkeypatch,
        force_cascade=force_cascade,
        exporter=exporter,
        flags=args,
    )
    assert (choice.engine, choice.server) == ("python", "cascade")
    assert choice.reason == reason
    assert not exporter.exports


def test_a_worker_override_serves_an_unmigrated_model_on_cascade(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_arch(monkeypatch, ServeEngine.PYTHON)
    choice = _select(
        tmp_path, monkeypatch, flags={"model_worker_impl": "pkg.mod:Worker"}
    )
    assert (choice.engine, choice.server) == ("python", "cascade")


def test_cascade_keeps_other_pipelines_on_the_python_engine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_arch(monkeypatch, ServeEngine.PYTHON, factory=object())
    choice = _select(tmp_path, monkeypatch, force_cascade=True)
    assert (choice.engine, choice.server) == ("python", "cascade")


def test_a_mach_architecture_exports_once_then_boots_the_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_config_gap: None
) -> None:
    _use_arch(monkeypatch, ServeEngine.MACH)
    exporter = _Exporter()

    first = _select(tmp_path, monkeypatch, exporter=exporter)
    assert (first.engine, first.server) == ("mach", "cascade")
    assert first.reason.startswith("artifact exported")
    assert first.artifact is not None and first.artifact.read_bytes()

    second = _select(tmp_path, monkeypatch, exporter=exporter)
    assert second.reason.startswith("artifact cached")
    assert second.artifact == first.artifact
    assert len(exporter.exports) == 1
    # Nothing but the artifact's directory is left in the cache.
    assert [p.name for p in tmp_path.iterdir()] == [first.artifact.parent.name]


def test_a_mach_architecture_falls_back_in_a_build_without_mach(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_arch(monkeypatch, ServeEngine.MACH)
    exporter = _Exporter()
    choice = _select(
        tmp_path, monkeypatch, runtime=_Runtime(False), exporter=exporter
    )
    assert (choice.engine, choice.server) == ("python", "cascade")
    assert choice.reason == _NO_MACH
    assert not exporter.exports


def test_a_failed_export_fails_startup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_config_gap: None
) -> None:
    _use_arch(monkeypatch, ServeEngine.MACH)
    with pytest.raises(RuntimeError, match="boom"):
        _select(tmp_path, monkeypatch, exporter=_Exporter("boom"))
    # A failed export leaves no partial artifact behind.
    assert not list(tmp_path.iterdir())


def test_a_mach_architecture_without_a_cascade_pipeline_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_arch(monkeypatch, ServeEngine.MACH, factory=None)
    with pytest.raises(ValueError, match="no cascade pipeline factory"):
        _select(tmp_path, monkeypatch)


def test_a_config_gap_falls_back_before_exporting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_arch(monkeypatch, ServeEngine.MACH)
    monkeypatch.setattr(
        serve_engine, "mach_worker_gap", lambda c, a: "LoRA is not supported"
    )
    exporter = _Exporter()
    choice = _select(tmp_path, monkeypatch, exporter=exporter)
    assert choice.engine == "python"
    assert choice.reason == "LoRA is not supported"
    assert not exporter.exports


def test_a_mach_only_architecture_fails_on_a_miss(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_arch(monkeypatch, ServeEngine.MACH_ONLY)
    with pytest.raises(ValueError, match=f"runs only on Mach, and {_NO_MACH}"):
        _select(tmp_path, monkeypatch, runtime=_Runtime(False))


def test_engine_env_mach_forces_an_unmigrated_architecture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_config_gap: None
) -> None:
    _use_arch(monkeypatch, ServeEngine.PYTHON)
    monkeypatch.setenv(ENGINE_ENV, "mach")
    assert _select(tmp_path, monkeypatch, exporter=_Exporter()).engine == "mach"
    with pytest.raises(ValueError, match=f"{ENGINE_ENV}=mach"):
        _select(tmp_path, monkeypatch, runtime=_Runtime(False))


def test_engine_env_mach_names_itself_without_a_pipeline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_arch(monkeypatch, ServeEngine.PYTHON, factory=None)
    monkeypatch.setenv(ENGINE_ENV, "mach")
    with pytest.raises(
        ValueError,
        match=f"{ENGINE_ENV}=mach asks for Mach, and SomeForCausalLM has no",
    ):
        _select(tmp_path, monkeypatch, force_cascade=True)


def test_engine_env_python_keeps_a_mach_architecture_on_python(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_arch(monkeypatch, ServeEngine.MACH_ONLY)
    monkeypatch.setenv(ENGINE_ENV, "python")
    exporter = _Exporter()
    assert _select(tmp_path, monkeypatch, exporter=exporter).engine == "python"
    assert not exporter.exports


def test_an_artifact_boots_on_mach_without_exporting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_config_gap: None
) -> None:
    # Neither the declaration nor a cascade factory matters for an artifact.
    _use_arch(monkeypatch, ServeEngine.PYTHON, factory=None)
    exporter = _Exporter()
    artifact = tmp_path / "model.m"
    choice = _select(
        tmp_path, monkeypatch, exporter=exporter, artifact=artifact
    )
    assert (choice.engine, choice.server) == ("mach", "cascade")
    assert choice.artifact == artifact
    assert not exporter.exports


@pytest.mark.parametrize(
    ("force_cascade", "has_mach", "gap", "reason"),
    [
        (False, True, None, "--no-cascade"),
        (None, False, None, _NO_MACH),
        (None, True, "the Mach worker needs a GPU", "needs a GPU"),
    ],
)
def test_an_artifact_never_falls_back_to_the_python_engine(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    force_cascade: bool | None,
    has_mach: bool,
    gap: str | None,
    reason: str,
) -> None:
    _use_arch(monkeypatch, ServeEngine.MACH)
    monkeypatch.setattr(serve_engine, "mach_worker_gap", lambda c, a: gap)
    with pytest.raises(ValueError, match=f"max export artifact.*{reason}"):
        _select(
            tmp_path,
            monkeypatch,
            force_cascade=force_cascade,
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
                exclude={"cascade", "config_file", "section_name"},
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


def test_engine_env_rejects_other_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_arch(monkeypatch, ServeEngine.MACH)
    monkeypatch.setenv(ENGINE_ENV, "rust")
    with pytest.raises(ValueError, match="mach or python"):
        _select(tmp_path, monkeypatch)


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
        default_device_spec=SimpleNamespace(device_type="gpu"),
        device_specs=[object()] * overrides.pop("devices", 8),
        data_parallel_degree=overrides.pop("dp", 1),
        kv_cache=SimpleNamespace(
            kv_connector_config=SimpleNamespace(
                type=SimpleNamespace(value=connector.get("type", "null")),
                block_store_endpoint=connector.get("block_store_endpoint"),
                host_offload_max_gb=connector.get("host_offload_max_gb"),
            )
        ),
    )
    fields: dict[str, Any] = {
        "model": model,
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
    assert gap(_gap_config(connector=tiered), in_artifacts) is None
    assert "local KV connector" in str(
        gap(_gap_config(connector={"type": "local"}), arch)
    )

    dkv = {"type": "dkv", "block_store_endpoint": "ipc:///run/dkv.sock"}
    monkeypatch.setattr(serve_engine.sys, "platform", "linux")
    monkeypatch.setattr(serve_engine.platform, "machine", lambda: "x86_64")
    assert gap(_gap_config(connector=dkv), arch) is None
    assert "block_store_endpoint" in str(
        gap(_gap_config(connector={"type": "dkv"}), arch)
    )
    monkeypatch.setattr(serve_engine.platform, "machine", lambda: "aarch64")
    assert "x86_64" in str(gap(_gap_config(connector=dkv), arch))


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
