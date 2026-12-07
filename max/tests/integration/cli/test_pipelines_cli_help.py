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

import subprocess
import time
from pathlib import Path

import pytest
import python.runfiles
from click.testing import CliRunner
from max._entrypoints import pipelines
from max.experimental.cascade.serve import main as cascade_main
from max.pipelines.lib import PipelineArgs


def test_main_help() -> None:
    """Test that the top-level help message works."""
    runner = CliRunner()
    result = runner.invoke(pipelines.main, ["--help"])
    assert result.exit_code == 0
    assert "Usage:" in result.output
    assert "Commands:" in result.output


def test_help_performance() -> None:
    """This test is here to make sure that `max --help` executes quickly.

    This test has the potential to be flaky, since the time it takes to execute
    the command is dependent on the system.

    If you're here debugging this test, it's up to you to figure out if someone
    recently introduced a regression or if we simply bump the threshold.

    Regression has been because we added an import in
    pipelines.py. Importing _anything_ from MAX will cause a significant slowdown,
    so make sure to check that all imports are function local first.

    """
    THRESHOLD_MILLISECONDS = 1000

    runfiles = python.runfiles.Create()
    assert runfiles is not None, "Unable to find runfiles tree"
    loc = runfiles.Rlocation("_main/max/python/max/_entrypoints/pipelines")
    assert loc is not None, "Unable to find pipelines entrypoint"

    start_time = time.time()
    result = subprocess.run([loc, "--help"])
    assert result.returncode == 0, f"Failed to execute `{loc} --help`"

    seconds_to_milliseconds = 1000
    execution_time = (time.time() - start_time) * seconds_to_milliseconds

    print(f"`{loc} --help` executed in {execution_time:.1f} milliseconds")

    assert execution_time < THRESHOLD_MILLISECONDS, (
        f"pipelines --help command took {execution_time:.1f} milliseconds, "
        f"which exceeds the {THRESHOLD_MILLISECONDS} milliseconds threshold"
    )

    print(f"`pipelines --help` executed in {execution_time:.1f} milliseconds")


def test_serve_no_device_graph_capture_flag() -> None:
    # Regression for #83943: changing the field type of `device_graph_capture`
    # from `bool` to `bool | None` silently dropped the `--no-device-graph-capture`
    # form, breaking smoke tests and dataset eval configs that rely on it.
    runner = CliRunner()
    result = runner.invoke(pipelines.main, ["serve", "--help"])
    assert result.exit_code == 0
    assert "--no-device-graph-capture" in result.output


def test_serve_cascade_flag_published() -> None:
    # ``max serve --cascade`` routes to the experimental Cascade server; the
    # bool must publish both flag forms so callers can opt out.
    runner = CliRunner()
    result = runner.invoke(pipelines.main, ["serve", "--help"])
    assert result.exit_code == 0
    assert "--cascade" in result.output
    assert "--no-cascade" in result.output


def test_serve_cascade_remote_options_are_hidden() -> None:
    # The remote pool endpoints are experimental and have no users. They parse,
    # but they stay out of the user-facing help.
    runner = CliRunner()
    result = runner.invoke(pipelines.main, ["serve", "--help"])
    assert result.exit_code == 0
    for flag in (
        "--cascade-remote-cpu-workers",
        "--cascade-remote-gpu-workers",
    ):
        assert flag not in result.output
    for removed in (
        "--cascade-transport",
        "--cascade-local-cpu-workers",
        "--cascade-local-gpu-workers",
    ):
        assert removed not in result.output


def test_serve_cascade_impl_flags_are_hidden() -> None:
    # Internal builds inject their tokenizer and model workers through these
    # imports, but they stay out of the user-facing help.
    runner = CliRunner()
    result = runner.invoke(pipelines.main, ["serve", "--help"])
    assert result.exit_code == 0
    assert "--model-worker-impl" not in result.output


@pytest.mark.parametrize(
    "flag",
    [
        "--cascade-remote-cpu-workers=a:9001",
        "--cascade-remote-gpu-workers=a:9001",
        "--model-worker-impl=pkg.mod:Worker",
    ],
)
def test_serve_cascade_only_flags_require_cascade(flag: str) -> None:
    # The Cascade deployment knobs are meaningless on the standard serve path;
    # a per-option callback (with ``--cascade`` eager) rejects them before the
    # server starts instead of silently dropping them.
    runner = CliRunner()
    result = runner.invoke(
        pipelines.main, ["serve", "--model", "org/model", flag]
    )
    assert result.exit_code == 2  # Click UsageError -> exit code 2
    assert "requires --cascade" in result.output


@pytest.mark.parametrize(
    "flag",
    [
        "--cascade-remote-cpu-workers=a:9001",
        "--cascade-remote-gpu-workers=b:9001",
        "--model-worker-impl=pkg.mod:Worker",
    ],
)
def test_serve_cascade_only_flags_allowed_with_cascade(flag: str) -> None:
    # With ``--cascade`` set, the same knobs must parse cleanly (i.e. the
    # guard callbacks do not reject them). The server itself is not started:
    # without ``--model`` the callback stops at the ``No model specified``
    # check, which runs after parsing but before the cascade branch / any
    # worker or network startup.
    runner = CliRunner()
    result = runner.invoke(pipelines.main, ["serve", "--cascade", flag])
    # Parsing passed the guard; the failure (if any) is the missing-model
    # check, never the cascade guard.
    assert "requires --cascade" not in result.output
    assert "No model specified" in result.output


def test_serve_cascade_refuses_headless() -> None:
    result = CliRunner().invoke(
        pipelines.main,
        ["serve", "--cascade", "--headless", "--model", "echo:org/model"],
    )
    assert result.exit_code == 2
    assert "--headless is not supported with --cascade" in result.output
    assert "--no-cascade" in result.output


def test_serve_cascade_refuses_eplb_stats(tmp_path: Path) -> None:
    snapshot = tmp_path / "eplb.json"
    snapshot.write_text("{}")
    result = CliRunner().invoke(
        pipelines.main,
        [
            "serve",
            "--cascade",
            "--eplb-stats",
            str(snapshot),
            "--model",
            "echo:org/model",
        ],
    )
    assert result.exit_code == 2
    assert "--eplb-stats is not supported with --cascade" in result.output
    assert "--no-cascade" in result.output


def _write_cascade_recipe(tmp_path: Path) -> Path:
    recipe = tmp_path / "cascade.yaml"
    recipe.write_text("cascade: true\nmodel:\n  model_path: echo:org/model\n")
    return recipe


def test_serve_recipe_enables_cascade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served: list[str] = []

    async def fake_serve(pipeline_args: PipelineArgs, **kwargs: object) -> None:
        served.append(pipeline_args.model_path)

    monkeypatch.setattr(cascade_main, "serve_deployed", fake_serve)
    result = CliRunner().invoke(
        pipelines.main,
        ["serve", "--config-file", str(_write_cascade_recipe(tmp_path))],
    )
    assert result.exit_code == 0, result.output
    assert served == ["echo:org/model"]


def test_serve_no_cascade_flag_overrides_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served: list[str] = []

    async def fake_serve(**kwargs: object) -> None:
        served.append("cascade")

    monkeypatch.setattr(cascade_main, "serve_deployed", fake_serve)
    CliRunner().invoke(
        pipelines.main,
        [
            "serve",
            "--no-cascade",
            "--config-file",
            str(_write_cascade_recipe(tmp_path)),
        ],
    )
    assert served == []
