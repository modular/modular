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

import os
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
import python.runfiles
from click.testing import CliRunner, Result
from max._entrypoints import pipelines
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


def test_serve_legacy_flag_published() -> None:
    # --legacy is the one server flag; cascade is the default.
    runner = CliRunner()
    result = runner.invoke(pipelines.main, ["serve", "--help"])
    assert result.exit_code == 0
    assert "--legacy" in result.output
    assert "--cascade" not in result.output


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


@pytest.mark.parametrize(
    "flag",
    [
        "--cascade-remote-cpu-workers=a:9001",
        "--cascade-remote-gpu-workers=a:9001",
    ],
)
def test_serve_cascade_only_flags_refused_with_legacy(flag: str) -> None:
    # The cascade deployment knobs are meaningless on the legacy server, so
    # they fail before the server starts instead of being dropped.
    result = CliRunner().invoke(
        pipelines.main,
        ["serve", "--legacy", "--model", "echo:org/model", flag],
    )
    assert result.exit_code == 2, result.output
    assert "configures cascade" in result.output
    assert "(--legacy)" in result.output


class _Served:
    """Records which server ``max serve`` started, with what."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.selected: list[dict[str, Any]] = []

        async def cascade(**kwargs: Any) -> None:
            self.calls.append(("cascade", kwargs))

        def legacy(**kwargs: Any) -> None:
            self.calls.append(("legacy", kwargs))

        monkeypatch.setattr(cascade_main, "serve_deployed", cascade)
        monkeypatch.setattr(
            cli_serve, "serve_api_server_and_model_worker", legacy
        )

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
    assert served.selected[0]["legacy"] is False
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


def test_serve_legacy_serves_on_the_legacy_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The real select_engine: --legacy needs no probe or export.
    served = _Served(monkeypatch)
    result = _serve("--legacy")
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
    assert "--cascade-remote-gpu-workers configures cascade" in result.output
    assert "no MAX architecture for this model" in result.output
    assert served.calls == []


def test_serve_artifact_cache_dir_reaches_select_engine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Register the variable with monkeypatch so the CLI's write is undone.
    monkeypatch.setenv(serve_engine.ARTIFACT_CACHE_ENV, "unset-me")
    monkeypatch.delenv(serve_engine.ARTIFACT_CACHE_ENV)
    served = _Served(monkeypatch)
    served.pick(monkeypatch, _LEGACY)
    cache_dir = tmp_path / "artifacts"
    result = _serve("--artifact-cache-dir", str(cache_dir))
    assert result.exit_code == 0, result.output
    cache = served.selected[0]["cache"]
    assert isinstance(cache, serve_engine.ArtifactCache)
    assert cache.root == cache_dir
    assert os.environ[serve_engine.ARTIFACT_CACHE_ENV] == str(cache_dir)


def test_serve_without_artifact_cache_dir_leaves_the_cache_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(serve_engine.ARTIFACT_CACHE_ENV, raising=False)
    served = _Served(monkeypatch)
    served.pick(monkeypatch, _LEGACY)
    result = _serve()
    assert result.exit_code == 0, result.output
    assert served.selected[0]["cache"] is None
    assert serve_engine.ARTIFACT_CACHE_ENV not in os.environ
