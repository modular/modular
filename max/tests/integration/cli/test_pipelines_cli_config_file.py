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
"""Tests that the pipeline CLI commands read ``--config-file``."""

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from max import driver
from max._artifact import export as export_module
from max._entrypoints import pipelines
from max._entrypoints.cli import generate as generate_module
from max._entrypoints.cli import quantize as quantize_module
from max.pipelines.lib import PipelineArgs

# Past every option check, export_input_changes refuses this output, so the
# export stops before it builds the pipeline.
_NOT_AN_ARTIFACT = "is not a model artifact"


def _env(name: str) -> str:
    value = os.getenv(name)
    if value is None:
        raise ValueError(f"{name} environment variable is not set")
    return value


def _model_args() -> list[str]:
    return [
        "--model-path",
        _env("TEST_LLAMA_REPO"),
        f"--custom-architectures={_env('PIPELINES_CUSTOM_ARCHITECTURE')}",
        "--no-prefer-module-v3",
        "--quantization-encoding=float32",
        "--max-length=128",
    ]


def _config_file(tmp_path: Path, text: str) -> str:
    path = tmp_path / "cfg.yaml"
    path.write_text(text, encoding="utf-8")
    return str(path)


@pytest.fixture
def taken_output(tmp_path: Path) -> Path:
    (tmp_path / "taken.m").mkdir()
    return tmp_path / "taken"


@pytest.fixture(autouse=True)
def _no_export(monkeypatch: pytest.MonkeyPatch) -> None:
    def export(*args: object, **kwargs: object) -> Path:
        raise AssertionError("the export should stop before it compiles")

    monkeypatch.setattr(export_module, "export_pipeline", export)


@pytest.fixture
def _reset_virtual_devices() -> Iterator[None]:
    yield
    driver.set_virtual_device_count(0)


def _export(output: Path, *args: str) -> str:
    result = CliRunner().invoke(
        pipelines.main,
        ["export", *_model_args(), "--output", str(output), *args],
        catch_exceptions=False,
    )
    assert result.exit_code == 1, result.output
    return result.output


@pytest.mark.usefixtures("_reset_virtual_devices")
def test_export_target_reads_max_batch_size_from_config_file(
    tmp_path: Path, taken_output: Path
) -> None:
    cfg = _config_file(tmp_path, "runtime:\n  max_batch_size: 1\n")
    output = _export(
        taken_output,
        "--devices=gpu:0,1",
        "--target",
        "cuda:sm_100a",
        "--config-file",
        cfg,
    )
    assert _NOT_AN_ARTIFACT in output


@pytest.mark.usefixtures("_reset_virtual_devices")
def test_export_target_without_max_batch_size_names_both_sources(
    tmp_path: Path,
) -> None:
    result = CliRunner().invoke(
        pipelines.main,
        [
            "export",
            *_model_args(),
            "--output",
            str(tmp_path / "out"),
            "--devices=gpu:0,1",
            "--target",
            "cuda:sm_100a",
        ],
    )
    assert result.exit_code == 2, result.output
    assert "--max-batch-size or set runtime.max_batch_size" in result.output


@pytest.mark.parametrize(
    ("flags", "config"),
    [
        (["--targets", "mlp"], "quantization_format: nvfp4\n"),
        (["--quantization-format", "nvfp4"], "targets: [mlp]\n"),
        (
            ["--error-report-dir", "errors"],
            "quantization_format: nvfp4\ntargets: [mlp]\n",
        ),
    ],
)
def test_export_quantization_checks_read_config_file(
    tmp_path: Path, taken_output: Path, flags: list[str], config: str
) -> None:
    cfg = _config_file(tmp_path, f"runtime:\n  max_batch_size: 1\n{config}")
    output = _export(
        taken_output, "--devices=cpu", *flags, "--config-file", cfg
    )
    assert _NOT_AN_ARTIFACT in output


def test_export_refuses_error_report_dir_from_config_file_without_format(
    tmp_path: Path, taken_output: Path
) -> None:
    cfg = _config_file(
        tmp_path, "runtime:\n  max_batch_size: 1\nerror_report_dir: errors\n"
    )
    output = _export(taken_output, "--devices=cpu", "--config-file", cfg)
    assert "needs --quantization-format or quantization_format" in output


@pytest.mark.parametrize(
    ("config", "expected_format"),
    [
        ("targets: [mlp]\n", "nvfp4"),
        ("quantization_format: mxfp8\ntargets: [mlp]\n", "mxfp8"),
    ],
)
def test_quantize_reads_config_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config: str,
    expected_format: str,
) -> None:
    calls: list[PipelineArgs] = []

    def quantize(pipeline_args: PipelineArgs, *, output: Path) -> None:
        calls.append(pipeline_args)

    monkeypatch.setattr(quantize_module, "quantize_pipeline", quantize)
    result = CliRunner().invoke(
        pipelines.main,
        [
            "quantize",
            *_model_args(),
            "--devices=cpu",
            "--output",
            str(tmp_path / "out"),
            "--config-file",
            _config_file(tmp_path, config),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    [pipeline_args] = calls
    assert pipeline_args.quantization_format == expected_format
    assert pipeline_args.targets == ["mlp"]


@pytest.mark.parametrize(
    ("extra_args", "expected_temperature", "expected_top_k"),
    [
        ([], 0.3, 7),
        (["--temperature", "0.9", "--top-k", "3"], 0.9, 3),
    ],
)
def test_generate_reads_runtime_sampling_from_config_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_args: list[str],
    expected_temperature: float,
    expected_top_k: int,
) -> None:
    calls: list[tuple[PipelineArgs, Any]] = []

    def record(
        pipeline_args: PipelineArgs,
        *,
        sampling_params: Any,
        **kwargs: object,
    ) -> None:
        calls.append((pipeline_args, sampling_params))

    monkeypatch.setattr(generate_module, "generate_text_for_pipeline", record)
    result = CliRunner().invoke(
        pipelines.main,
        [
            "generate",
            *_model_args(),
            "--devices=cpu",
            "--prompt",
            "hello",
            "--max-new-tokens",
            "4",
            "--config-file",
            _config_file(
                tmp_path, "runtime:\n  temperature: 0.3\n  top_k: 7\n"
            ),
            *extra_args,
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    [(pipeline_args, sampling_params)] = calls
    assert pipeline_args.runtime.temperature == 0.3
    assert pipeline_args.runtime.top_k == 7
    assert sampling_params.temperature == expected_temperature
    assert sampling_params.top_k == expected_top_k
