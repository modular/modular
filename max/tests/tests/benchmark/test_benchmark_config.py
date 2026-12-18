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
"""Benchmark config utility functions unit tests"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypedDict

import pytest
import yaml
from max.benchmark import benchmark_serving
from max.benchmark.benchmark_serving import (
    _load_workload_yaml,
    main_with_parsed_args,
    parse_args,
)
from max.benchmark.benchmark_shared.backend_names import Backend
from max.benchmark.benchmark_shared.config import (
    DEFAULT_BENCHMARK_SEED,
    Endpoint,
    ServingBenchmarkConfig,
)
from max.benchmark.benchmark_shared.datasets import DistributionParameter
from max.benchmark.benchmark_shared.datasets.all import (
    _resolve_agentic_tool_profiles,
)
from max.benchmark.benchmark_shared.datasets.types import RequestSamples
from max.benchmark.benchmark_shared.goodput import GoodputTargets
from max.benchmark.benchmark_shared.iteration import resolve_seed
from max.benchmark.benchmark_shared.metrics import (
    BenchmarkResult,
    RunTokenRates,
)
from max.benchmark.benchmark_shared.workload import (
    _apply_workload_to_config,
    apply_workload,
    load_workload_file,
)
from max.benchmark.benchmark_shared.workload_stats import (
    EngineState,
    WorkloadStats,
    write_workload_stats,
)
from pydantic import ValidationError
from pytest_mock import MockerFixture

_CONFIG_LOGGER = "max.benchmark.benchmark_shared.config"


class TestServingSweepFields:
    """Test that sweep/workload-related fields exist on ServingBenchmarkConfig."""

    def test_sweep_fields_on_serving_config(self) -> None:
        """Test that sweep-related fields exist on ServingBenchmarkConfig with correct defaults."""
        config = ServingBenchmarkConfig()

        assert config.workload_config is None
        assert config.log_dir is None
        assert config.dry_run is False
        assert config.upload_results is False
        assert config.benchmark_sha is None
        assert config.cluster_information_path is None
        assert config.benchmark_config_name is None
        assert config.metadata == []
        assert config.latency_percentiles == "50,90,95,99"
        assert config.num_iters == 1
        assert config.num_prompts_multiplier is None
        assert config.flush_prefix_cache is True
        assert list(config.max_concurrency) == [None]
        assert list(config.request_rate) == [float("inf")]

    def test_sweep_config_field_metadata(self) -> None:
        """Test that sweep-related fields have proper json_schema_extra metadata."""
        model_fields = ServingBenchmarkConfig.model_fields

        for name, field_info in model_fields.items():
            extra = field_info.json_schema_extra
            if extra is None or not isinstance(extra, dict):
                continue
            if name == "workload_config":
                assert "group" in extra
                assert extra["group"] == "Workload Configuration"
            elif name in [
                "upload_results",
                "benchmark_sha",
                "cluster_information_path",
                "benchmark_config_name",
            ]:
                assert "group" in extra
                assert extra["group"] == "Result Upload Configuration"
            elif name in [
                "num_iters",
                "flush_prefix_cache",
                "num_prompts_multiplier",
            ]:
                assert "group" in extra
                assert extra["group"] == "Sweep Configuration"
            elif name == "max_concurrency":
                assert "group" in extra
                assert extra["group"] == "Request Configuration"
            elif name == "request_rate":
                assert "group" in extra
                assert extra["group"] == "Traffic Control"


# ===----------------------------------------------------------------------=== #
# ConfigFileModel / cyclopts config-file loading tests
# ===----------------------------------------------------------------------=== #


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    with open(path, "w") as f:
        yaml.dump(data, f)


class TestServingConfigFileLoading:
    """Tests for ``--config-file`` loading with ServingBenchmarkConfig.

    These verify that the cyclopts/ConfigFileModel approach works correctly
    after removal of the legacy argparse infrastructure.

    Config YAML format notes
    ------------------------
    ``ServingBenchmarkConfig`` uses ``section_name = "benchmark_config"`` as
    its default. The section is extracted when the file has it; a file
    without it is read from the top level.

    Two valid file formats therefore exist:

    * **Flat** (no section wrapper)::

          model: myorg/model
          host: 10.0.0.1

    * **Sectioned**::

          benchmark_config:
              model: myorg/model
              host: 10.0.0.1
    """

    # ------------------------------------------------------------------
    # Flat YAML (no section wrapper)
    # ------------------------------------------------------------------

    def test_flat_yaml_loads_model_and_host(self, tmp_path: Path) -> None:
        """Flat YAML values are applied to ServingBenchmarkConfig."""
        cfg_path = tmp_path / "serving.yaml"
        _write_yaml(cfg_path, {"model": "myorg/llama", "host": "10.0.0.1"})

        config = ServingBenchmarkConfig(config_file=str(cfg_path))
        assert config.model == "myorg/llama"
        assert config.host == "10.0.0.1"

    def test_flat_yaml_applies_port_and_backend(self, tmp_path: Path) -> None:
        """Numeric and string fields from flat YAML are applied correctly."""
        cfg_path = tmp_path / "serving.yaml"
        _write_yaml(
            cfg_path, {"model": "myorg/llama", "port": 9000, "backend": "vllm"}
        )

        config = ServingBenchmarkConfig(config_file=str(cfg_path))
        assert config.port == 9000
        assert config.backend == "vllm"

    # ------------------------------------------------------------------
    # Sectioned YAML (benchmark_config section, explicit section_name)
    # ------------------------------------------------------------------

    def test_sectioned_yaml_with_explicit_section_name(
        self, tmp_path: Path
    ) -> None:
        """Sectioned YAML is parsed correctly when section_name is explicit."""
        cfg_path = tmp_path / "serving.yaml"
        _write_yaml(
            cfg_path,
            {
                "benchmark_config": {
                    "model": "myorg/llama",
                    "host": "10.0.0.1",
                    "port": 9000,
                },
                "other_section": {"ignored": True},
            },
        )

        config = ServingBenchmarkConfig(
            config_file=str(cfg_path), section_name="benchmark_config"
        )
        assert config.model == "myorg/llama"
        assert config.host == "10.0.0.1"
        assert config.port == 9000

    def test_missing_section_raises_key_error(self, tmp_path: Path) -> None:
        """A KeyError is raised when the requested section is absent."""
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, {"other_section": {"model": "x"}})

        with pytest.raises(KeyError, match="benchmark_config"):
            ServingBenchmarkConfig(
                config_file=str(cfg_path), section_name="benchmark_config"
            )

    def test_non_dict_yaml_raises_type_error(self, tmp_path: Path) -> None:
        """A TypeError is raised when the YAML root is not a mapping."""
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("- item1\n- item2\n")

        with pytest.raises(TypeError, match="mapping"):
            ServingBenchmarkConfig(config_file=str(cfg_path))

    # ------------------------------------------------------------------
    # Precedence: explicit kwargs beat config file
    # ------------------------------------------------------------------

    def test_multiple_overrides_beat_config_file(self, tmp_path: Path) -> None:
        """Multiple explicit kwargs all override the corresponding file values."""
        cfg_path = tmp_path / "serving.yaml"
        _write_yaml(
            cfg_path, {"model": "file/model", "host": "1.2.3.4", "port": 9000}
        )

        config = ServingBenchmarkConfig(
            config_file=str(cfg_path),
            model="cli/model",
            host="localhost",
        )
        assert config.model == "cli/model"
        assert config.host == "localhost"
        assert config.port == 9000  # not overridden → from file

    # ------------------------------------------------------------------
    # model_fields_set semantics
    # ------------------------------------------------------------------

    def test_model_fields_set_includes_both_cli_and_file_fields(
        self, tmp_path: Path
    ) -> None:
        """Both explicit kwargs and config-file fields appear in model_fields_set.

        ``ConfigFileModel.load_config_file`` is a ``model_validator(mode="before")``
        that injects file values into the input dict before Pydantic validation.
        Pydantic therefore treats them as explicitly supplied, so both the CLI
        kwarg (``model``) and the file value (``host``) end up in
        ``model_fields_set``.
        """
        cfg_path = tmp_path / "serving.yaml"
        _write_yaml(cfg_path, {"model": "file/model", "host": "10.0.0.1"})

        config = ServingBenchmarkConfig(
            config_file=str(cfg_path), model="cli/model"
        )
        # Both the explicit kwarg and the file-sourced field are tracked.
        assert "model" in config.model_fields_set
        assert "host" in config.model_fields_set
        # The CLI value still wins over the file value.
        assert config.model == "cli/model"


# ===----------------------------------------------------------------------=== #
# Workload YAML max-concurrency Tests
# ===----------------------------------------------------------------------=== #


class _CliOverrides(TypedDict, total=False):
    max_concurrency: list[int]


@pytest.mark.usefixtures("offline_dryrun_mocks")
class TestWorkloadMaxConcurrency:
    """Tests that max-concurrency from a workload YAML is applied correctly."""

    @pytest.mark.parametrize(
        ("cli_overrides", "expected"),
        [
            pytest.param({}, 1, id="workload_applied_when_cli_not_set"),
            pytest.param(
                {"max_concurrency": [4]}, 4, id="cli_beats_workload_yaml"
            ),
        ],
    )
    def test_max_concurrency_precedence(
        self,
        tmp_path: Path,
        cli_overrides: _CliOverrides,
        expected: int,
    ) -> None:
        """Workload YAML max-concurrency applies unless the caller set one."""
        workload = tmp_path / "workload.yaml"
        workload.write_text("max-concurrency: 1\nnum-prompts: 10\n")

        config = ServingBenchmarkConfig(
            model="HuggingFaceTB/SmolLM2-135M",
            workload_config=str(workload),
            dry_run=True,
            **cli_overrides,
        )

        results = list(main_with_parsed_args(config))
        assert len(results) == 1
        assert results[0].max_concurrency == expected


@pytest.mark.usefixtures("offline_dryrun_mocks")
def test_session_waits_for_the_server_limit_before_sampling(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    """The dataset downloads before the wait, and sampling sees the limit."""
    events: list[str] = []
    stats_path = tmp_path / "stats.json"
    # The server is unreachable at the first probe and reports its limit
    # once ready.
    mocker.patch.object(
        benchmark_serving,
        "fetch_server_max_model_len",
        side_effect=[None, 2048],
    )
    mocker.patch.object(
        benchmark_serving,
        "wait_for_server_ready",
        side_effect=lambda *a, **kw: events.append("wait"),
    )

    def dataset(*args: object, **kwargs: object) -> object:
        events.append("dataset")
        return mocker.MagicMock()

    def tokenizer(*args: object, **kwargs: object) -> object:
        events.append("tokenizer")
        return mocker.MagicMock()

    def sample(*args: object, **kwargs: object) -> RequestSamples:
        events.append("sample")
        return RequestSamples(requests=[])

    mocker.patch.object(benchmark_serving, "resolve_dataset", dataset)
    mocker.patch.object(benchmark_serving, "get_tokenizer", tokenizer)
    sample_for_seed = mocker.patch.object(
        benchmark_serving, "_sample_for_seed", side_effect=sample
    )
    mocker.patch.object(
        benchmark_serving, "_run_benchmark_sweep", return_value=iter(())
    )

    config = ServingBenchmarkConfig(
        model="HuggingFaceTB/SmolLM2-135M",
        workload_stats_json=str(stats_path),
    )
    list(main_with_parsed_args(config))

    assert events[:4] == ["dataset", "tokenizer", "wait", "sample"]
    sample_for_seed.assert_called_once()
    assert json.loads(stats_path.read_text())["context_limit"] == 2048


@pytest.mark.usefixtures("offline_dryrun_mocks")
def test_session_falls_back_to_the_model_config_limit(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    """A server that reports no limit leaves the model config's."""
    stats_path = tmp_path / "stats.json"
    mocker.patch.object(
        benchmark_serving, "fetch_server_max_model_len", return_value=None
    )
    mocker.patch.object(
        benchmark_serving, "fetch_model_config_max_length", return_value=8192
    )
    wait = mocker.patch.object(benchmark_serving, "wait_for_server_ready")
    mocker.patch.object(
        benchmark_serving, "_run_benchmark_sweep", return_value=iter(())
    )

    config = ServingBenchmarkConfig(
        model="HuggingFaceTB/SmolLM2-135M",
        workload_stats_json=str(stats_path),
    )
    list(main_with_parsed_args(config))

    assert wait.call_count == 2
    assert json.loads(stats_path.read_text())["context_limit"] == 8192


@pytest.mark.usefixtures("offline_dryrun_mocks")
def test_dry_run_samples_without_waiting_for_a_server(
    mocker: MockerFixture,
) -> None:
    """A dry run previews the workload without a server."""
    mocker.patch.object(
        benchmark_serving, "fetch_server_max_model_len", return_value=None
    )
    mocker.patch.object(
        benchmark_serving, "fetch_model_config_max_length", return_value=4096
    )
    wait = mocker.patch.object(benchmark_serving, "wait_for_server_ready")

    config = ServingBenchmarkConfig(
        model="HuggingFaceTB/SmolLM2-135M", dry_run=True
    )
    list(main_with_parsed_args(config))

    wait.assert_not_called()


def test_mach_metrics_settle_before_they_are_read(
    mocker: MockerFixture,
) -> None:
    wait = mocker.patch.object(benchmark_serving, "wait_for_metrics_to_settle")
    config = ServingBenchmarkConfig(model="HuggingFaceTB/SmolLM2-135M")

    benchmark_serving._settle_server_metrics(
        config, "mach", "http://localhost:8091"
    )

    wait.assert_called_once()


def test_other_backends_do_not_wait_for_their_metrics(
    mocker: MockerFixture,
) -> None:
    wait = mocker.patch.object(benchmark_serving, "wait_for_metrics_to_settle")
    config = ServingBenchmarkConfig(model="HuggingFaceTB/SmolLM2-135M")

    benchmark_serving._settle_server_metrics(
        config, "modular", "http://localhost:8000"
    )

    wait.assert_not_called()


@pytest.mark.parametrize(
    "sweep",
    [
        pytest.param({"max_concurrency": [8, 16]}, id="max_concurrency"),
        pytest.param({"request_rate": [1.0, 2.0]}, id="request_rate"),
    ],
)
def test_engine_state_json_rejects_a_multi_point_sweep(
    sweep: Mapping[str, Any],
) -> None:
    config = ServingBenchmarkConfig(
        model="HuggingFaceTB/SmolLM2-135M",
        engine_state_json="state.json",
        **sweep,
    )
    with pytest.raises(ValueError, match="single --max-concurrency"):
        list(main_with_parsed_args(config))


def test_engine_state_json_rejects_a_dry_run() -> None:
    config = ServingBenchmarkConfig(
        model="HuggingFaceTB/SmolLM2-135M",
        engine_state_json="state.json",
        dry_run=True,
    )
    with pytest.raises(ValueError, match="needs a real run"):
        list(main_with_parsed_args(config))


_TOKEN_RATES = RunTokenRates(uncached_input=6000.0, output=900.0)


def _engine_state_result(
    mocker: MockerFixture,
    *,
    cached_tokens_reported: bool = True,
    cache_hit_rate: float = 0.7,
    token_rates: RunTokenRates | None = _TOKEN_RATES,
) -> BenchmarkResult:
    result = mocker.Mock(spec=BenchmarkResult)
    result.text_data = mocker.Mock(request_records=[])
    result.run_cache_hit_rate = (
        cache_hit_rate if cached_tokens_reported else None
    )
    result.mean_decode_batch_size = 9.0
    result.run_token_rates = token_rates
    return result


def test_engine_state_is_written_from_the_run(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    path = tmp_path / "state.json"
    config = ServingBenchmarkConfig(
        model="HuggingFaceTB/SmolLM2-135M", engine_state_json=str(path)
    )

    benchmark_serving._emit_engine_state(
        config, mocker.Mock(), _engine_state_result(mocker), 32, True
    )

    assert EngineState.model_validate_json(path.read_text()) == EngineState(
        cache_hit_rate=0.7,
        decode_batch_size_mean=9.0,
        uncached_input_tokens_per_minute=6000.0,
        output_tokens_per_minute=900.0,
        max_concurrency=32,
        engine="max",
    )


@pytest.mark.parametrize(
    ("backend", "engine"),
    [
        ("modular", "max"),
        ("modular-chat", "max"),
        ("mach", "mach"),
        ("vllm", None),
    ],
)
def test_engine_state_names_the_engine_the_backend_drives(
    tmp_path: Path,
    mocker: MockerFixture,
    backend: Backend,
    engine: str | None,
) -> None:
    path = tmp_path / "state.json"
    config = ServingBenchmarkConfig(
        model="HuggingFaceTB/SmolLM2-135M",
        backend=backend,
        engine_state_json=str(path),
    )

    benchmark_serving._emit_engine_state(
        config, mocker.Mock(), _engine_state_result(mocker), 32, True
    )

    assert EngineState.model_validate_json(path.read_text()).engine == engine


def test_engine_state_has_no_cache_hit_rate_when_the_server_reports_none(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    path = tmp_path / "state.json"
    config = ServingBenchmarkConfig(
        model="HuggingFaceTB/SmolLM2-135M", engine_state_json=str(path)
    )

    benchmark_serving._emit_engine_state(
        config,
        mocker.Mock(),
        _engine_state_result(mocker, cached_tokens_reported=False),
        32,
        True,
    )

    state = EngineState.model_validate_json(path.read_text())
    assert state.cache_hit_rate is None
    assert state.decode_batch_size_mean == 9.0


def test_engine_state_has_no_token_rates_when_the_server_reports_none(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    path = tmp_path / "state.json"
    config = ServingBenchmarkConfig(
        model="HuggingFaceTB/SmolLM2-135M", engine_state_json=str(path)
    )
    benchmark_serving._emit_engine_state(
        config,
        mocker.Mock(),
        _engine_state_result(mocker, token_rates=None),
        32,
        True,
    )

    state = EngineState.model_validate_json(path.read_text())
    assert state.uncached_input_tokens_per_minute is None
    assert state.output_tokens_per_minute is None
    assert state.cache_hit_rate == 0.7


def test_engine_state_is_not_written_when_the_hit_rate_exceeds_one(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    path = tmp_path / "state.json"
    config = ServingBenchmarkConfig(
        model="HuggingFaceTB/SmolLM2-135M", engine_state_json=str(path)
    )

    benchmark_serving._emit_engine_state(
        config,
        mocker.Mock(),
        _engine_state_result(mocker, cache_hit_rate=1.2),
        32,
        True,
    )

    assert not path.exists()


def test_engine_state_is_not_written_for_a_failed_run(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    path = tmp_path / "state.json"
    config = ServingBenchmarkConfig(
        model="HuggingFaceTB/SmolLM2-135M", engine_state_json=str(path)
    )

    benchmark_serving._emit_engine_state(
        config, mocker.Mock(), _engine_state_result(mocker), 32, False
    )

    assert not path.exists()


@pytest.mark.parametrize(
    ("success", "cancelled", "written"),
    [(True, False, True), (False, True, True), (False, False, False)],
    ids=["succeeded", "cancelled", "failed"],
)
def test_engine_state_is_not_written_when_a_request_failed(
    tmp_path: Path,
    mocker: MockerFixture,
    success: bool,
    cancelled: bool,
    written: bool,
) -> None:
    """Validation leaves failed requests out, so a run that lost most of its
    requests still passes it."""
    path = tmp_path / "state.json"
    result = _engine_state_result(mocker)
    result.text_data = mocker.Mock(
        request_records=[
            mocker.Mock(success=True, cancelled=False),
            mocker.Mock(success=success, cancelled=cancelled),
        ],
    )
    config = ServingBenchmarkConfig(
        model="HuggingFaceTB/SmolLM2-135M", engine_state_json=str(path)
    )

    benchmark_serving._emit_engine_state(
        config, mocker.Mock(), result, 32, True
    )

    assert path.exists() == written


def test_a_few_failed_requests_are_recorded_in_the_engine_state(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    path = tmp_path / "state.json"
    result = _engine_state_result(mocker)
    result.text_data = mocker.Mock(
        request_records=[mocker.Mock(success=True, cancelled=False)] * 199
        + [mocker.Mock(success=False, cancelled=False)]
    )
    config = ServingBenchmarkConfig(
        model="HuggingFaceTB/SmolLM2-135M", engine_state_json=str(path)
    )

    benchmark_serving._emit_engine_state(
        config, mocker.Mock(), result, 32, True
    )

    assert (
        EngineState.model_validate_json(path.read_text()).failed_requests == 1
    )


def test_engine_state_comes_from_the_first_iteration(
    mocker: MockerFixture,
) -> None:
    """Later iterations replay the same requests against a warm cache."""
    results = [
        mocker.Mock(aggregates=mocker.Mock(request_throughput=t))
        for t in (1.0, 3.0, 2.0)
    ]
    outcomes = iter([(r, True) for r in results])

    async def fake_benchmark(*_: object) -> tuple[object, bool]:
        return next(outcomes)

    mocker.patch.object(benchmark_serving, "benchmark", fake_benchmark)
    mocker.patch.object(benchmark_serving, "retain_result")
    mocker.patch.object(benchmark_serving, "flush_prefix_cache")
    emit = mocker.patch.object(benchmark_serving, "_emit_engine_state")
    config = ServingBenchmarkConfig(
        model="HuggingFaceTB/SmolLM2-135M",
        max_concurrency=[8],
        num_iters=3,
        seed=0,
    )

    list(
        benchmark_serving._run_benchmark_sweep(
            config, mocker.Mock(), mocker.Mock(num_prompts_for=lambda _: 8)
        )
    )

    assert emit.call_args.args[2] is results[0]


def test_engine_state_is_not_written_without_text_results(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    path = tmp_path / "state.json"
    result = _engine_state_result(mocker)
    result.text_data = None
    config = ServingBenchmarkConfig(
        model="HuggingFaceTB/SmolLM2-135M", engine_state_json=str(path)
    )

    benchmark_serving._emit_engine_state(
        config, mocker.Mock(), result, 32, True
    )

    assert not path.exists()


def test_engine_state_is_not_written_without_the_flag(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    config = ServingBenchmarkConfig(model="HuggingFaceTB/SmolLM2-135M")
    benchmark_serving._emit_engine_state(
        config, mocker.Mock(), mocker.Mock(spec=BenchmarkResult), 32, True
    )
    assert list(tmp_path.iterdir()) == []


def _dry_stats() -> WorkloadStats:
    return WorkloadStats(
        requests=10,
        context_limit=None,
        turns_dropped_at_context_limit=0,
        input_len=None,
        input_len_first_turn=None,
        input_len_later_turn=None,
        output_len=None,
        tool_request_fraction=None,
        tools_per_request=None,
        image_request_fraction=None,
        constrained_request_fraction=None,
    )


def _stats_config(tmp_path: Path, **overrides: Any) -> ServingBenchmarkConfig:
    stats_path = tmp_path / "stats.json"
    write_workload_stats(_dry_stats(), stats_path)
    return ServingBenchmarkConfig(
        model="HuggingFaceTB/SmolLM2-135M",
        workload_stats_json=str(stats_path),
        **overrides,
    )


def test_real_run_rewrites_the_stats_file_with_the_engine_state(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    mocker.patch.object(
        benchmark_serving, "_compute_session_stats", return_value=_dry_stats()
    )
    config = _stats_config(tmp_path)
    before = WorkloadStats.model_validate_json(
        Path(config.workload_stats_json or "").read_text()
    )
    assert before.engine_state is None

    benchmark_serving._emit_engine_state(
        config, mocker.Mock(), _engine_state_result(mocker), 32, True
    )

    after = WorkloadStats.model_validate_json(
        Path(config.workload_stats_json or "").read_text()
    )
    assert after.engine_state == EngineState(
        cache_hit_rate=0.7,
        decode_batch_size_mean=9.0,
        uncached_input_tokens_per_minute=6000.0,
        output_tokens_per_minute=900.0,
        max_concurrency=32,
        engine="max",
    )
    assert after.model_copy(update={"engine_state": None}) == before


def test_both_files_are_written_when_both_flags_are_set(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    mocker.patch.object(
        benchmark_serving, "_compute_session_stats", return_value=_dry_stats()
    )
    state_path = tmp_path / "state.json"
    config = _stats_config(tmp_path, engine_state_json=str(state_path))

    benchmark_serving._emit_engine_state(
        config, mocker.Mock(), _engine_state_result(mocker), 32, True
    )

    state = EngineState.model_validate_json(state_path.read_text())
    stats = WorkloadStats.model_validate_json(
        Path(config.workload_stats_json or "").read_text()
    )
    assert stats.engine_state == state


def test_stats_file_keeps_its_pre_run_content_for_a_failed_run(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    config = _stats_config(tmp_path)
    path = Path(config.workload_stats_json or "")
    before = path.read_text()

    benchmark_serving._emit_engine_state(
        config, mocker.Mock(), _engine_state_result(mocker), 32, False
    )

    assert path.read_text() == before


def test_stats_file_keeps_its_pre_run_content_across_a_sweep(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    """Both figures depend on the load, so a sweep has no single state."""
    config = _stats_config(tmp_path, max_concurrency=[8, 16])
    path = Path(config.workload_stats_json or "")
    before = path.read_text()

    benchmark_serving._emit_engine_state(
        config, mocker.Mock(), _engine_state_result(mocker), 8, True
    )

    assert path.read_text() == before


# ===----------------------------------------------------------------------=== #
# Seed handling (PERF-2587)
# ===----------------------------------------------------------------------=== #


class TestSeedDefaultAndOverride:
    """The seed is pinned by default; ``none`` opts into a fresh random draw."""

    def test_default_seed_is_pinned(self) -> None:
        """An unset seed defaults to the fixed constant, not ``None``."""
        assert ServingBenchmarkConfig().seed == DEFAULT_BENCHMARK_SEED

    def test_explicit_int_is_kept(self) -> None:
        """An explicit integer seed is preserved verbatim."""
        assert ServingBenchmarkConfig(seed=1234).seed == 1234

    def test_explicit_none_is_kept(self) -> None:
        """A ``null`` seed (Python ``None``) is preserved as ``None``."""
        assert ServingBenchmarkConfig(seed=None).seed is None

    def test_parse_args_default(self) -> None:
        """``parse_args`` with no ``--seed`` yields the pinned default."""
        assert parse_args(["--model", "m"]).seed == DEFAULT_BENCHMARK_SEED

    def test_parse_args_int(self) -> None:
        """``--seed 7`` parses to the integer 7."""
        assert parse_args(["--model", "m", "--seed", "7"]).seed == 7

    @pytest.mark.parametrize("value", ["none", "None", "NONE"])
    def test_cli_none_maps_to_random(self, value: str) -> None:
        """``--seed none`` (any case) parses to ``None`` (draw a random seed)."""
        assert parse_args(["--model", "m", "--seed", value]).seed is None


class TestNumGpusValidation:
    """``num_gpus`` divides total throughput, so only positive counts parse."""

    def test_positive_count_is_kept(self) -> None:
        """A real GPU count parses and round-trips."""
        assert ServingBenchmarkConfig(num_gpus=4).num_gpus == 4

    def test_unset_stays_none(self) -> None:
        """The default leaves per-GPU throughput unreported, not divided."""
        assert ServingBenchmarkConfig().num_gpus is None

    @pytest.mark.parametrize("value", [0, -1, -8])
    def test_non_positive_count_is_rejected(self, value: int) -> None:
        """Zero or negative counts fail at the config boundary rather than
        dividing through into a degenerate per-GPU figure."""
        with pytest.raises(ValidationError):
            ServingBenchmarkConfig(num_gpus=value)

    def test_assignment_is_revalidated(self) -> None:
        """Workload YAML application assigns fields, so the bound must hold
        there too, not only at construction."""
        config = ServingBenchmarkConfig(num_gpus=2)
        with pytest.raises(ValidationError):
            config.num_gpus = 0


class TestRenamedWarmupOption:
    """``--warmup-to-steady-state`` became ``--warmup-multiturn``; the old name
    keeps its meaning everywhere an option can be set, with a warning."""

    @pytest.mark.parametrize(
        ("flag", "expected"),
        [
            ("--warmup-to-steady-state", True),
            ("--no-warmup-to-steady-state", False),
            ("--warmup-to-steady-state=false", False),
            ("--warmup_to_steady_state", True),
            ("--no_warmup_to_steady_state", False),
        ],
    )
    def test_cli_old_flag(
        self, flag: str, expected: bool, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=_CONFIG_LOGGER):
            config = parse_args(["--model", "m", flag])
        assert config.warmup_multiturn is expected
        assert "warmup_multiturn" in config.model_fields_set
        assert "deprecated" in caplog.text

    def test_env_var_old_name(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setenv("MODULAR_WARMUP_TO_STEADY_STATE", "false")
        monkeypatch.delenv("MODULAR_WARMUP_MULTITURN", raising=False)
        with caplog.at_level(logging.WARNING, logger=_CONFIG_LOGGER):
            config = parse_args(["--model", "m"])
        assert config.warmup_multiturn is False
        assert "deprecated" in caplog.text
        assert "MODULAR_WARMUP_MULTITURN" not in os.environ

        monkeypatch.setenv("MODULAR_WARMUP_TO_STEADY_STATE", "true")
        assert parse_args(["--model", "m"]).warmup_multiturn is True

    def test_env_var_new_name_wins(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MODULAR_WARMUP_TO_STEADY_STATE", "false")
        monkeypatch.setenv("MODULAR_WARMUP_MULTITURN", "true")
        assert parse_args(["--model", "m"]).warmup_multiturn is True

    def test_config_file_old_key(self, tmp_path: Path) -> None:
        cfg_path = tmp_path / "serving.yaml"
        _write_yaml(
            cfg_path, {"model": "myorg/llama", "warmup_to_steady_state": False}
        )

        config = ServingBenchmarkConfig(config_file=str(cfg_path))
        assert config.warmup_multiturn is False

    def test_config_file_old_key_outside_section(self, tmp_path: Path) -> None:
        cfg_path = tmp_path / "serving.yaml"
        _write_yaml(
            cfg_path,
            {
                "benchmark_config": {"model": "myorg/llama"},
                "warmup_to_steady_state": False,
            },
        )

        with pytest.raises(ValueError, match="would be ignored"):
            ServingBenchmarkConfig(config_file=str(cfg_path))

    def test_workload_old_key(self, tmp_path: Path) -> None:
        config = ServingBenchmarkConfig(model="myorg/llama")
        apply_workload(
            config, {"warmup-to-steady-state": False}, base_dir=tmp_path
        )
        assert config.warmup_multiturn is False


class TestSeedConfigFileLoading:
    """Seed loaded from a YAML config/workload file."""

    @pytest.mark.parametrize(
        "seed_yaml",
        [
            # YAML null loads as None directly.
            pytest.param("null", id="yaml_null"),
            # The string "none" is mapped to None by the validator.
            pytest.param("none", id="yaml_string_none"),
        ],
    )
    def test_yaml_null_maps_to_random(
        self, tmp_path: Path, seed_yaml: str
    ) -> None:
        """A null-like YAML seed loads as ``None`` (draw a random seed)."""
        cfg_path = tmp_path / "serving.yaml"
        cfg_path.write_text(f"model: myorg/llama\nseed: {seed_yaml}\n")

        assert ServingBenchmarkConfig(config_file=str(cfg_path)).seed is None

    def test_yaml_int_is_kept(self, tmp_path: Path) -> None:
        """YAML ``seed: 1234`` loads as the integer 1234."""
        cfg_path = tmp_path / "serving.yaml"
        _write_yaml(cfg_path, {"model": "myorg/llama", "seed": 1234})

        assert ServingBenchmarkConfig(config_file=str(cfg_path)).seed == 1234

    def test_yaml_unset_uses_pinned_default(self, tmp_path: Path) -> None:
        """A YAML file that omits ``seed`` uses the pinned default."""
        cfg_path = tmp_path / "serving.yaml"
        _write_yaml(cfg_path, {"model": "myorg/llama"})

        config = ServingBenchmarkConfig(config_file=str(cfg_path))
        assert config.seed == DEFAULT_BENCHMARK_SEED


class TestResolveSeed:
    """``resolve_seed`` draws a concrete seed only when one was not pinned."""

    def test_random_seed_is_drawn(self) -> None:
        """A ``None`` seed is resolved to a concrete int in ``[0, 10000)``."""
        config = ServingBenchmarkConfig(model="m", seed=None)
        resolve_seed(config)
        assert isinstance(config.seed, int)
        assert 0 <= config.seed < 10000

    def test_pinned_seed_is_unchanged(self) -> None:
        """A pinned seed is left exactly as supplied."""
        config = ServingBenchmarkConfig(model="m", seed=1234)
        resolve_seed(config)
        assert config.seed == 1234


# ===----------------------------------------------------------------------=== #
# extra_body validator
# ===----------------------------------------------------------------------=== #


class TestExtraBodyValidator:
    """``ServingBenchmarkConfig.extra_body`` accepts dict / inline JSON / file."""

    # Covers the shapes the merge must preserve verbatim: a top-level array
    # (with a tricky ``}``), a scalar, and a nested object.
    _NESTED = {
        "stop": ["}"],
        "max_tokens": 15,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }

    @staticmethod
    def _build_with_extra(value: object) -> ServingBenchmarkConfig:
        """Build a config routing ``value`` through the ``extra_body`` validator.

        ``extra_body`` is typed ``dict[str, Any]`` (its resolved form), but the
        CLI/file forms feed it a ``str``. ``model_validate`` accepts ``Any``, so
        this exercises the same validator without a type-checker complaint at the
        call site (mirroring how cyclopts hands the raw token to the model).
        """
        return ServingBenchmarkConfig.model_validate(
            {"model": "m", "extra_body": value}
        )

    def test_dict_passthrough_preserves_nested(self) -> None:
        """A mapping is stored verbatim with nested objects/arrays intact."""
        config = ServingBenchmarkConfig(model="m", extra_body=self._NESTED)
        assert config.extra_body == self._NESTED

    def test_inline_json_string(self) -> None:
        """An inline JSON string parses into the equivalent mapping."""
        config = self._build_with_extra(json.dumps(self._NESTED))
        assert config.extra_body == self._NESTED

    def test_file_path(self, tmp_path: Path) -> None:
        """A path to a YAML/JSON file is read and parsed."""
        payload = tmp_path / "payload.yaml"
        _write_yaml(payload, self._NESTED)
        config = self._build_with_extra(str(payload))
        assert config.extra_body == self._NESTED

    def test_missing_file_rejected(self) -> None:
        """A path that does not exist surfaces a clear, dual-cause error."""
        with pytest.raises(ValueError, match="not a readable file path"):
            self._build_with_extra("/nonexistent/payload.yaml")

    def test_file_beside_a_workload_resolves(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A path in a workload YAML is relative to that file, not to cwd."""
        _write_yaml(tmp_path / "payload.yaml", self._NESTED)
        workload = tmp_path / "workload.yaml"
        workload.write_text("extra-body: payload.yaml\nnum-prompts: 4\n")
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)

        args = ServingBenchmarkConfig(model="m", workload_config=str(workload))
        _load_workload_yaml(args)
        assert args.extra_body == self._NESTED

    def test_inline_json_in_a_workload_is_not_a_path(
        self, tmp_path: Path
    ) -> None:
        """Path resolution must not touch a value that is the content itself."""
        workload = tmp_path / "workload.yaml"
        workload.write_text(
            f"extra-body: '{json.dumps(self._NESTED)}'\nnum-prompts: 4\n"
        )
        args = ServingBenchmarkConfig(model="m", workload_config=str(workload))
        _load_workload_yaml(args)
        assert args.extra_body == self._NESTED


_RESPONSE_FORMAT: dict[str, Any] = {"type": "json_object"}
_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {"name": "f", "parameters": {"type": "object"}},
    }
]


@pytest.mark.parametrize(
    "field",
    ["extra_body", "agentic_tool_profiles", "response_format", "tools"],
)
@pytest.mark.parametrize("content", ["", "null\n", "# only a comment\n"])
def test_empty_file_rejected(tmp_path: Path, field: str, content: str) -> None:
    """A file that loads as nothing is an error, not an unset field."""
    payload = tmp_path / "payload.yaml"
    payload.write_text(content)
    with pytest.raises(ValueError, match=rf"{field} \(file .*\) is empty"):
        ServingBenchmarkConfig.model_validate(
            {"model": "m", field: str(payload)}
        )


@pytest.mark.parametrize(
    "field",
    ["extra_body", "agentic_tool_profiles", "response_format", "tools"],
)
def test_at_prefixed_file_path_rejected(tmp_path: Path, field: str) -> None:
    """``@`` is part of the path, not a prefix to strip."""
    payload = tmp_path / "payload.yaml"
    payload.write_text("{}\n")
    with pytest.raises(ValueError, match=rf"{field} .* not a readable file"):
        ServingBenchmarkConfig.model_validate(
            {"model": "m", field: f"@{payload}"}
        )


@pytest.mark.parametrize("field", ["extra_body", "agentic_tool_profiles"])
@pytest.mark.parametrize("content", ["- stop\n", "42\n"])
def test_non_mapping_file_rejected(
    tmp_path: Path, field: str, content: str
) -> None:
    """A file holding something other than a mapping is an error."""
    payload = tmp_path / "payload.yaml"
    payload.write_text(content)
    with pytest.raises(ValidationError, match=field):
        ServingBenchmarkConfig.model_validate(
            {"model": "m", field: str(payload)}
        )


class TestApplyWorkload:
    """`apply_workload` applies an in-memory workload like a YAML file."""

    def test_resolves_paths_against_base_dir(self, tmp_path: Path) -> None:
        (tmp_path / "payload.yaml").write_text("k: v\n")
        args = ServingBenchmarkConfig(model="m")
        apply_workload(
            args,
            {"extra-body": "payload.yaml", "num-prompts": 7},
            base_dir=tmp_path,
        )
        assert args.extra_body == {"k": "v"}
        assert args.num_prompts == 7

    def test_resolves_response_format_and_tools_against_base_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Bare paths resolve beside the workload, not in cwd."""
        (tmp_path / "schema.json").write_text(json.dumps(_RESPONSE_FORMAT))
        (tmp_path / "tools.json").write_text(json.dumps(_TOOLS))
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)

        args = ServingBenchmarkConfig(model="m")
        apply_workload(
            args,
            {"response-format": "schema.json", "tools": "tools.json"},
            base_dir=tmp_path,
        )
        assert args.response_format == _RESPONSE_FORMAT
        assert args.tools == _TOOLS

    def test_falls_back_to_cwd_when_nothing_is_beside_the_workload(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A repo-root path in a workload written elsewhere still resolves."""
        (tmp_path / "repo" / "tools").mkdir(parents=True)
        (tmp_path / "repo" / "tools" / "t.json").write_text(json.dumps(_TOOLS))
        (tmp_path / "workloads").mkdir()
        monkeypatch.chdir(tmp_path / "repo")

        args = ServingBenchmarkConfig(model="m")
        apply_workload(
            args, {"tools": "tools/t.json"}, base_dir=tmp_path / "workloads"
        )
        assert args.tools == _TOOLS

    def test_at_prefixed_path_rejected(self, tmp_path: Path) -> None:
        """A workload path keeps its ``@``, so the file it names is missing."""
        (tmp_path / "tools.json").write_text(json.dumps(_TOOLS))

        args = ServingBenchmarkConfig(model="m")
        with pytest.raises(ValueError, match="not a readable file path"):
            apply_workload(args, {"tools": "@tools.json"}, base_dir=tmp_path)

    def test_inline_response_format_and_tools_are_not_paths(
        self, tmp_path: Path
    ) -> None:
        """Path resolution must not touch a value that is the content itself."""
        for options in (
            {"response-format": _RESPONSE_FORMAT, "tools": _TOOLS},
            {
                "response-format": json.dumps(_RESPONSE_FORMAT),
                "tools": json.dumps(_TOOLS),
            },
        ):
            args = ServingBenchmarkConfig(model="m")
            apply_workload(args, options, base_dir=tmp_path)
            assert args.response_format == _RESPONSE_FORMAT
            assert args.tools == _TOOLS

    def test_invalid_response_format_rejected(self) -> None:
        with pytest.raises(ValueError, match="Invalid response_format"):
            ServingBenchmarkConfig.model_validate(
                {"model": "m", "response_format": '{"type": "nope"}'}
            )


class TestLoadWorkloadFile:
    """Options must be at the root or inside of a native block."""

    _OPTIONS = {"dataset-name": "random", "num-prompts": 7}

    def test_flat(self, tmp_path: Path) -> None:
        path = tmp_path / "workload.yaml"
        _write_yaml(path, self._OPTIONS)
        assert load_workload_file(path) == self._OPTIONS

    @pytest.mark.parametrize(
        "document",
        [
            {"runner": "native", "native": _OPTIONS},
            {"native": _OPTIONS},
        ],
        ids=["explicit-runner", "implicit-runner"],
    )
    def test_native_block(
        self, tmp_path: Path, document: dict[str, Any]
    ) -> None:
        path = tmp_path / "workload.yaml"
        _write_yaml(path, document)
        assert load_workload_file(path) == self._OPTIONS

    @pytest.mark.parametrize(
        ("document", "match"),
        [
            (
                {"runner": "other", "other": {"dataset-name": "random"}},
                "selects runner 'other'",
            ),
            ({"runner": "other", "native": _OPTIONS}, "selects runner"),
            (
                {"runner": "native", "native": _OPTIONS, "num-prompts": 3},
                "must hold flat options",
            ),
            ({"runner": "native", "native": "random"}, "must hold flat"),
            ({"runner": "native"}, "has no 'native:' block"),
        ],
        ids=[
            "other-runner",
            "mismatched-block",
            "extra-top-level-key",
            "non-mapping-block",
            "missing-block",
        ],
    )
    def test_rejected(
        self, tmp_path: Path, document: dict[str, Any], match: str
    ) -> None:
        path = tmp_path / "workload.yaml"
        _write_yaml(path, document)
        with pytest.raises(ValueError, match=match):
            load_workload_file(path)

    def test_non_mapping_document_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "workload.yaml"
        path.write_text("- dataset-name: random\n")
        with pytest.raises(ValueError, match="must be a dict"):
            load_workload_file(path)


# ---------------------------------------------------------------------------
# --agentic-tool-profiles validation
# ---------------------------------------------------------------------------

_PROFILES: dict[str, Any] = {"tools": [{"input-len": "10", "output-len": "5"}]}


def _fitted_config(
    *,
    agentic_tool_profiles: dict[str, Any] | None = None,
    agentic_rounds_per_turn: DistributionParameter | None = None,
) -> ServingBenchmarkConfig:
    """A fitted multiturn run, the only shape that reaches the agent loop."""
    return ServingBenchmarkConfig(
        model="m",
        dataset_name="instruct-coder",
        fit_distributions=True,
        num_chat_sessions=4,
        agentic_tool_profiles=agentic_tool_profiles,
        agentic_rounds_per_turn=agentic_rounds_per_turn,
    )


def test_agentic_tool_profiles_accepts_every_spelling(tmp_path: Path) -> None:
    """A mapping, an inline JSON string and a file path resolve alike."""
    profiles = {"tools": [{"input-len": "10", "output-len": "5"}]}
    config = tmp_path / "tools.yaml"
    _write_yaml(config, profiles)
    for value in (profiles, json.dumps(profiles), str(config)):
        # model_validate takes Any, so the str forms reach the validator the
        # way cyclopts hands it the raw token.
        args = ServingBenchmarkConfig.model_validate(
            {"model": "m", "agentic_tool_profiles": value}
        )
        assert args.agentic_tool_profiles == profiles


def test_agentic_tool_profiles_missing_file_is_reported() -> None:
    """A path that does not exist names the field, not a bare parse error."""
    with pytest.raises(
        ValueError, match=r"agentic_tool_profiles .* not a readable file path"
    ):
        ServingBenchmarkConfig.model_validate(
            {"model": "m", "agentic_tool_profiles": "/nonexistent/tools.yaml"}
        )


def test_agentic_absent_by_default() -> None:
    assert (
        _resolve_agentic_tool_profiles(ServingBenchmarkConfig(model="m"))
        is None
    )


@pytest.mark.parametrize(
    ("tool_profiles", "rounds_per_turn"),
    [(_PROFILES, None), (None, 3)],
    ids=["tools-without-rounds", "rounds-without-tools"],
)
def test_agentic_flags_must_be_set_together(
    tool_profiles: dict[str, Any] | None,
    rounds_per_turn: DistributionParameter | None,
) -> None:
    args = _fitted_config(
        agentic_tool_profiles=tool_profiles,
        agentic_rounds_per_turn=rounds_per_turn,
    )
    with pytest.raises(ValueError, match="must be set together"):
        _resolve_agentic_tool_profiles(args)


@pytest.mark.parametrize(
    ("dataset_name", "fit_distributions", "num_chat_sessions"),
    [
        ("instruct-coder", False, 4),
        # Any dataset off the fitted list takes the same branch.
        ("random", True, 4),
        # The agent loop lives on the multiturn path; a single-turn run would
        # otherwise accept the flags and silently send plain requests.
        ("instruct-coder", True, None),
    ],
)
def test_agentic_needs_a_run_that_reaches_the_builder(
    dataset_name: str, fit_distributions: bool, num_chat_sessions: int | None
) -> None:
    """Only a fitted multiturn run on the three datasets assembles it."""
    args = ServingBenchmarkConfig(
        model="m",
        dataset_name=dataset_name,
        fit_distributions=fit_distributions,
        num_chat_sessions=num_chat_sessions,
        agentic_tool_profiles=_PROFILES,
        agentic_rounds_per_turn=3,
    )
    with pytest.raises(ValueError, match="needs --fit-distributions with"):
        _resolve_agentic_tool_profiles(args)


def test_agentic_resolves_when_fully_specified() -> None:
    args = _fitted_config(
        agentic_tool_profiles=_PROFILES,
        agentic_rounds_per_turn="NB(33,0.3)",
    )
    tools = _resolve_agentic_tool_profiles(args)
    assert tools is not None and len(tools) == 1


# ---------------------------------------------------------------------------
# The agent loop in a workload YAML
# ---------------------------------------------------------------------------

_WORKLOAD_BASE = (
    "dataset-name: instruct-coder\n"
    "fit-distributions: true\n"
    "num-chat-sessions: 4\n"
    "agentic-rounds-per-turn: '3'\n"
)

_NESTED = """agentic-tool-profiles:
  tools:
    - weight: 5
      input-len: 'N(30,20)'
      output-len: 'N(25,8)'
"""
_QUOTED = (
    "agentic-tool-profiles:"
    ' \'{"tools":[{"weight":5,"input-len":"N(30,20)",'
    '"output-len":"N(25,8)"}]}\'\n'
)
_BY_FILENAME = "agentic-tool-profiles: agentic_tools.yaml\n"
_BY_FILENAME_NO_EXT = "agentic-tool-profiles: agentic_tools\n"


def _workload(tmp_path: Path, profiles: str) -> Path:
    """A workload file, with a tool file beside it for the by-filename form."""
    body = (
        "tools:\n"
        "  - weight: 5\n"
        "    input-len: N(30,20)\n"
        "    output-len: N(25,8)\n"
    )
    (tmp_path / "agentic_tools.yaml").write_text(body)
    # A tool file need not be named for its format to be found.
    (tmp_path / "agentic_tools").write_text(body)
    workload = tmp_path / "workload.yaml"
    workload.write_text(_WORKLOAD_BASE + profiles)
    return workload


@pytest.mark.parametrize(
    "profiles",
    [_NESTED, _QUOTED, _BY_FILENAME, _BY_FILENAME_NO_EXT],
    ids=[
        "nested-mapping",
        "quoted-string",
        "by-filename",
        "by-filename-no-extension",
    ],
)
def test_workload_yaml_spellings_agree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profiles: str
) -> None:
    """Three ways to write one tool resolve to that one tool.

    Run from an unrelated directory, so the by-filename form is resolved
    against the workload file rather than the caller's cwd.
    """
    workload = _workload(tmp_path, profiles)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    args = ServingBenchmarkConfig(model="m", workload_config=str(workload))
    _load_workload_yaml(args)
    tools = _resolve_agentic_tool_profiles(args)

    assert tools is not None
    assert [(t.weight, t.input_len, t.output_len) for t in tools] == [
        (5.0, "N(30,20)", "N(25,8)")
    ]


# ===----------------------------------------------------------------------=== #
# General image-mixing flags
# ===----------------------------------------------------------------------=== #


class TestGpuMetricsPrometheus:
    """A Prometheus GPU source needs a selector, checked at parse time."""

    def test_url_without_selector_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="requires --gpu-metrics-selector"):
            ServingBenchmarkConfig(
                gpu_metrics_prometheus_url="http://prom:9090"
            )

    def test_blank_selector_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="requires --gpu-metrics-selector"):
            ServingBenchmarkConfig(
                gpu_metrics_prometheus_url="http://prom:9090",
                gpu_metrics_selector="  ",
            )

    def test_url_with_selector_is_accepted(self) -> None:
        config = ServingBenchmarkConfig(
            gpu_metrics_prometheus_url="http://prom:9090",
            gpu_metrics_selector='namespace="bench"',
        )
        assert config.gpu_metrics_selector == 'namespace="bench"'


class TestImageFlags:
    """--image-fraction is mutually exclusive with --random-image-*."""

    def test_defaults_allow_construction(self) -> None:
        config = ServingBenchmarkConfig()
        assert config.image_fraction == 0.0
        assert config.image_turn == "first"

    @pytest.mark.parametrize(
        "random_image_flag",
        [
            pytest.param({"random_image_count": 1}, id="count"),
            pytest.param({"random_image_size": "512,512"}, id="size"),
        ],
    )
    def test_conflicts_with_random_image_flags(
        self, random_image_flag: dict[str, int | str]
    ) -> None:
        with pytest.raises(ValueError, match="cannot be combined"):
            ServingBenchmarkConfig.model_validate(
                {"image_fraction": 0.1, **random_image_flag}
            )

    def test_rejects_unknown_image_turn(self) -> None:
        """Rejected by the TurnSelector literal itself, so there is no hand-rolled
        check to keep in sync with the type.

        Goes through ``model_validate`` rather than the constructor: mypy now
        rejects a bad literal statically, which is the point of the change, so
        the runtime check has to come in through the untyped parsing entry
        point the CLI itself uses.
        """
        with pytest.raises(ValidationError, match="image_turn"):
            ServingBenchmarkConfig.model_validate(
                {"image_fraction": 0.1, "image_turn": "middle"}
            )

    def test_accepts_every_image_turn_value(self) -> None:
        for value in ("first", "last", "every"):
            config = ServingBenchmarkConfig(
                image_fraction=0.1, image_turn=value
            )
            assert config.image_turn == value

    def test_rejects_out_of_range_fraction(self) -> None:
        """The description promises 0.0-1.0; -0.1 used to slip past `> 0` and
        silently produce a text-only run."""
        for bad in (-0.1, 1.5, float("nan"), float("inf")):
            with pytest.raises(ValidationError):
                ServingBenchmarkConfig(image_fraction=bad)

    def test_rejects_out_of_range_reuse_flags(self) -> None:
        for bad in (-0.1, 1.5, float("nan")):
            with pytest.raises(ValidationError):
                ServingBenchmarkConfig(
                    image_fraction=0.1, image_reuse_fraction=bad
                )
        with pytest.raises(ValidationError):
            ServingBenchmarkConfig(image_fraction=0.1, image_reuse_pool_size=0)

    def test_rejects_zero_warmup_concurrency(self) -> None:
        """Priming waits on a semaphore of this size, so zero would hang."""
        with pytest.raises(ValidationError):
            ServingBenchmarkConfig(warmup_concurrency=0)

    def test_workload_may_set_reuse_before_fraction(self) -> None:
        """A workload YAML assigns its keys one at a time, in file order."""
        config = ServingBenchmarkConfig()
        _apply_workload_to_config(
            config, {"image-reuse-fraction": 0.5, "image-fraction": 0.1}
        )
        assert config.image_reuse_fraction == 0.5
        assert config.image_fraction == 0.1

    def test_rejects_reuse_without_fraction_before_sampling(
        self, mocker: MockerFixture
    ) -> None:
        sample = mocker.patch.object(benchmark_serving, "sample_requests")
        config = ServingBenchmarkConfig(
            model="HuggingFaceTB/SmolLM2-135M", image_reuse_fraction=0.5
        )
        with pytest.raises(ValueError, match="set --image-fraction too"):
            list(main_with_parsed_args(config))
        sample.assert_not_called()

    def test_rejects_pixel_generation_task(self) -> None:
        with pytest.raises(ValueError, match="does not apply"):
            ServingBenchmarkConfig(
                image_fraction=0.1, benchmark_task="text-to-image"
            )

    @pytest.mark.parametrize(
        "endpoint",
        [
            # A text-only driver would drop the images while stats still
            # count them.
            pytest.param("/v1/completions", id="text_only_endpoint"),
            # /v1/responses only routes to OpenResponsesRequestDriver for
            # pixel-generation tasks, and that driver takes only
            # PixelGenerationRequestFuncInput, so it never carries input
            # images.
            pytest.param("/v1/responses", id="responses_endpoint"),
        ],
    )
    def test_rejects_non_image_endpoint(self, endpoint: Endpoint) -> None:
        with pytest.raises(ValueError, match="image-capable endpoint"):
            ServingBenchmarkConfig(image_fraction=0.1, endpoint=endpoint)

    def test_allows_chat_completions_endpoint(self) -> None:
        config = ServingBenchmarkConfig(
            image_fraction=0.1, endpoint="/v1/chat/completions"
        )
        assert config.image_fraction == 0.1

    def test_accepts_distribution_strings(self) -> None:
        config = ServingBenchmarkConfig(
            image_fraction=0.2,
            image_count="DU(1,3)",
            image_long_side="U(256,1024)",
            image_aspect_ratio=1.0,
            image_turn="last",
        )
        assert config.image_count == "DU(1,3)"
        assert config.image_long_side == "U(256,1024)"
        assert config.image_turn == "last"


@pytest.mark.parametrize("value", [0, -1])
def test_max_output_len_must_be_positive(value: int) -> None:
    # Single-turn once read 0 as "no cap" while the fitted path rejected it.
    with pytest.raises(ValidationError, match="max_output_len"):
        ServingBenchmarkConfig.model_validate(
            {"model": "m", "max_output_len": value}
        )


class TestGoodputFlag:
    """``--goodput`` takes vLLM's space-separated ``key:value`` targets."""

    def test_unset_by_default(self) -> None:
        config = parse_args(["--model", "m"])
        assert config.goodput is None
        assert config.goodput_targets is None

    def test_cli_takes_several_targets(self) -> None:
        config = parse_args(
            ["--model", "m", "--goodput", "ttft:500", "tpot:50", "--port", "9"]
        )
        assert config.goodput == ["ttft:500", "tpot:50"]
        assert config.goodput_targets == GoodputTargets(
            ttft_ms=500.0, tpot_ms=50.0
        )
        assert config.port == 9

    def test_cli_takes_one_quoted_string(self) -> None:
        config = parse_args(["--model", "m", "--goodput", "e2el:2500.5 ttft:1"])
        assert config.goodput_targets == GoodputTargets(
            ttft_ms=1.0, e2el_ms=2500.5
        )

    @pytest.mark.parametrize(
        "value",
        [pytest.param("itl:5", id="unknown_key"), pytest.param("", id="empty")],
    )
    def test_cli_rejects_invalid_goodput(self, value: str) -> None:
        with pytest.raises(SystemExit):
            parse_args(["--model", "m", "--goodput", value])

    @pytest.mark.parametrize(
        ("value", "match"),
        [
            ("itl:5", "unknown key 'itl'"),
            ("ttft", "not a 'key:value' pair"),
            ("ttft:fast", "needs a number of milliseconds"),
            ("ttft:-1", "positive, finite"),
            ("ttft:0", "positive, finite"),
            ("ttft:inf", "positive, finite"),
            ("ttft:1 ttft:2", "more than once"),
            ("", "at least one target"),
            ([], "at least one target"),
            ({}, "at least one target"),
            (5, "expected space-separated"),
            (["ttft", 500], "expected 'key:value' strings"),
        ],
    )
    def test_rejects_invalid_targets(self, value: object, match: str) -> None:
        with pytest.raises(ValidationError, match=match):
            ServingBenchmarkConfig.model_validate({"goodput": value})

    def test_env_var_takes_space_separated_targets(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MODULAR_GOODPUT", "ttft:500 tpot:50")
        config = parse_args(["--model", "m"])
        assert config.goodput_targets == GoodputTargets(
            ttft_ms=500.0, tpot_ms=50.0
        )

    @pytest.mark.parametrize(
        "value",
        [
            "ttft:500 tpot:50",
            ["ttft:500", "tpot:50"],
            {"ttft": 500, "tpot": 50},
        ],
        ids=["string", "list", "mapping"],
    )
    def test_workload_yaml_forms_agree(self, value: object) -> None:
        config = ServingBenchmarkConfig(model="m")
        _apply_workload_to_config(config, {"goodput": value})
        assert config.goodput_targets == GoodputTargets(
            ttft_ms=500.0, tpot_ms=50.0
        )

    def test_config_file_mapping(self, tmp_path: Path) -> None:
        cfg_path = tmp_path / "serving.yaml"
        _write_yaml(
            cfg_path,
            {"benchmark_config": {"model": "m", "goodput": {"tpot": 40}}},
        )
        config = ServingBenchmarkConfig(config_file=str(cfg_path))
        assert config.goodput_targets == GoodputTargets(tpot_ms=40.0)

    def test_workload_yaml_value_is_validated(self) -> None:
        config = ServingBenchmarkConfig(model="m")
        with pytest.raises(ValidationError, match="unknown key"):
            _apply_workload_to_config(config, {"goodput": "slo:5"})
