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
from typing import Any

import click
import pytest
import python.runfiles
from click.testing import CliRunner, Result
from max._entrypoints import pipelines, workers
from max._entrypoints.cli import serve as cli_serve
from max.experimental.cascade.serve import main as cascade_main
from max.pipelines.lib import PipelineArgs, serve_engine
from max.pipelines.lib.serve_engine import EngineChoice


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


def test_serve_cascade_defaults_to_automatic_selection() -> None:
    # Unset, --cascade lets max serve pick the engine per model; the flag
    # forms force cascade or the standard server.
    command = pipelines.main.get_command(click.Context(pipelines.main), "serve")
    assert command is not None
    [option] = [p for p in command.params if p.name == "cascade"]
    assert option.default is None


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
def test_serve_cascade_only_flags_refused_with_no_cascade(flag: str) -> None:
    # The Cascade deployment knobs are meaningless on the standard server; a
    # per-option callback (with ``--cascade`` eager) rejects them before the
    # server starts instead of silently dropping them.
    runner = CliRunner()
    result = runner.invoke(
        pipelines.main, ["serve", "--no-cascade", "--model", "org/model", flag]
    )
    assert result.exit_code == 2  # Click UsageError -> exit code 2
    assert "not supported with --no-cascade" in result.output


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
    assert "not supported with --no-cascade" not in result.output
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


class _Served:
    """Records which server ``max serve`` started, with what."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.selected: list[dict[str, Any]] = []

        async def cascade(**kwargs: Any) -> None:
            self.calls.append(("cascade", kwargs))

        def legacy(**kwargs: Any) -> None:
            self.calls.append(("legacy", kwargs))

        def headless(**kwargs: Any) -> None:
            self.calls.append(("headless", kwargs))

        monkeypatch.setattr(cascade_main, "serve_deployed", cascade)
        monkeypatch.setattr(
            cli_serve, "serve_api_server_and_model_worker", legacy
        )
        monkeypatch.setattr(workers, "start_workers", headless)

    def pick(
        self, monkeypatch: pytest.MonkeyPatch, choice: EngineChoice
    ) -> None:
        def select(args: PipelineArgs, **kwargs: Any) -> EngineChoice:
            self.selected.append(kwargs)
            return choice

        monkeypatch.setattr(serve_engine, "select_engine", select)

    @property
    def servers(self) -> list[str]:
        return [server for server, _ in self.calls]


_MACH = EngineChoice(
    "mach", "cascade", "artifact cached", Path("/cache/model.m")
)
_LEGACY = EngineChoice("python", "legacy", "no MAX architecture for this model")


def _serve(*flags: str) -> Result:
    return CliRunner().invoke(
        pipelines.main, ["serve", "--model", "echo:org/model", *flags]
    )


def test_serve_without_a_flag_boots_the_picked_artifact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served = _Served(monkeypatch)
    served.pick(monkeypatch, _MACH)
    result = _serve()
    assert result.exit_code == 0, result.output
    assert served.selected[0]["force_cascade"] is None
    assert served.selected[0]["legacy_only"] is None
    [(server, kwargs)] = served.calls
    assert server == "cascade"
    assert kwargs["mach_artifact"] == _MACH.artifact


def test_serve_without_a_flag_falls_through_to_legacy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served = _Served(monkeypatch)
    served.pick(monkeypatch, _LEGACY)
    result = _serve()
    assert result.exit_code == 0, result.output
    assert served.servers == ["legacy"]


def test_serve_headless_without_a_flag_runs_the_standard_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The real select_engine: --headless needs the legacy model worker.
    served = _Served(monkeypatch)
    result = _serve("--headless")
    assert result.exit_code == 0, result.output
    assert served.servers == ["headless"]


def test_serve_eplb_stats_without_a_flag_runs_on_legacy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    snapshot = tmp_path / "eplb.json"
    snapshot.write_text("{}")
    served = _Served(monkeypatch)
    result = _serve("--eplb-stats", str(snapshot))
    assert result.exit_code == 0, result.output
    assert served.servers == ["legacy"]


def test_serve_cascade_knobs_follow_a_cascade_pick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served = _Served(monkeypatch)
    served.pick(monkeypatch, _MACH)
    result = _serve("--cascade-remote-gpu-workers=a:9001")
    assert result.exit_code == 0, result.output
    [(server, kwargs)] = served.calls
    assert server == "cascade"
    assert kwargs["context_config"].remote_gpu_workers == ("a:9001",)


def test_serve_cascade_knobs_refused_on_a_legacy_pick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served = _Served(monkeypatch)
    served.pick(monkeypatch, _LEGACY)
    result = _serve("--cascade-remote-gpu-workers=a:9001")
    assert result.exit_code == 2, result.output
    assert "--cascade-remote-gpu-workers configures Cascade" in result.output
    assert "no MAX architecture for this model" in result.output
    assert "Pass --cascade" in result.output
    assert served.calls == []
