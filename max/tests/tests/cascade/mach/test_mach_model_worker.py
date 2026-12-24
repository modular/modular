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
"""MachModelWorker's boot state, with the weights download faked."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from max.experimental.cascade.core import ResultIter
from max.experimental.cascade.core.local_runtime import LocalRuntime
from max.experimental.cascade.core.type_hints import stream_elem_type
from max.experimental.cascade.interfaces.gen_ai import GenAIStreamMetadata
from max.experimental.cascade.mach import mach_model_worker
from max.experimental.cascade.mach.mach_model_worker import MachModelWorker
from max.experimental.cascade.workers.model_worker import TokenStreamItem
from max.nn.kv_cache import KVConnectorType
from max.pipelines.kv_cache import KVConnectorConfig
from max.pipelines.lib import PipelineConfig
from max.pipelines.speculative.config import VerifyWidthRange
from max.serve.config import Settings
from max.serve.telemetry.common import METRICS_RESOURCE_ATTRS
from max.serve.telemetry.metrics import SERVE_METRICS

MODEL = "google/gemma-4-12B-it"
REVISION = "0123abcd"


def _model(
    repo: str,
    local_path: str | None = None,
    subfolder: str | None = None,
    **fields: Any,
) -> Any:
    return SimpleNamespace(
        model_path=local_path or repo,
        huggingface_weight_repo=SimpleNamespace(
            repo_id=local_path or repo,
            revision=REVISION,
            repo_type="local" if local_path else "online",
            local_path=local_path,
            subfolder=subfolder,
        ),
        **fields,
    )


def _config(
    disable_overlap: bool = False,
    local_path: str | None = None,
    connector: KVConnectorConfig | None = None,
    speculative: Any = None,
    draft: Any = None,
    in_flight_batching: bool = False,
    device_graph_capture: bool | None = None,
    prefix_caching: bool = True,
    utilization: float = 0.95,
    hisparse_host_gb: float | None = None,
) -> PipelineConfig:
    return cast(
        PipelineConfig,
        SimpleNamespace(
            runtime=SimpleNamespace(
                disable_overlap=disable_overlap,
                enable_in_flight_batching=in_flight_batching,
                device_graph_capture=device_graph_capture,
            ),
            model=_model(
                MODEL,
                local_path,
                kv_cache=SimpleNamespace(
                    kv_connector_config=connector or KVConnectorConfig(),
                    enable_prefix_caching=prefix_caching,
                    device_memory_utilization=utilization,
                    hisparse_host_gb=hisparse_host_gb,
                ),
            ),
            speculative=speculative,
            draft_model=draft,
        ),
    )


def _spec(**fields: Any) -> Any:
    return SimpleNamespace(
        **{
            "speculative_method": "dspark",
            "num_speculative_tokens_mixed_batch": None,
            "num_speculative_tokens_per_batch_size": None,
            **fields,
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("disable_overlap", [False, True])
async def test_open_builds_the_boot_state_for_the_cached_artifact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, disable_overlap: bool
) -> None:
    downloads: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def download(*args: object, **kwargs: object) -> str:
        downloads.append((args, kwargs))
        return "/weights"

    monkeypatch.setattr(mach_model_worker, "snapshot_download", download)
    artifact = tmp_path / "model.m"
    artifact.mkdir()
    worker = MachModelWorker(_config(disable_overlap), artifact, Settings())
    assert worker.deploy_hints == ["rust"]

    async with worker.open():
        state = worker.__getstate__()

    # No scratch directory, so the Rust worker leaves the cache in place.
    assert state == {
        "model_id": MODEL,
        "artifact_path": str(artifact),
        "disable_overlap": disable_overlap,
        "max_queue_size": None,
        "weights_path": "/weights",
        "log_level": logging.getLogger().getEffectiveLevel(),
        "otlp_traces": mach_model_worker.engine_traces(Settings()),
        "otlp_metrics": state["otlp_metrics"],
        "otlp_metrics_endpoint": state["otlp_metrics_endpoint"],
        "drop_metrics": list(mach_model_worker._FRONTEND_METRICS),
        "metrics_resource": METRICS_RESOURCE_ATTRS,
        "engine_args": [],
    }
    assert artifact.is_dir()
    # The snapshot is the revision the export bound into the artifact.
    [((repo_id,), kwargs)] = downloads
    assert repo_id == MODEL
    assert kwargs["revision"] == REVISION


def test_the_boot_state_carries_the_serve_log_level(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        mach_model_worker, "snapshot_download", lambda *a, **k: "/weights"
    )
    caplog.set_level(logging.DEBUG)
    state = mach_model_worker._boot_state(_config(), tmp_path, Settings())
    assert state["log_level"] == logging.DEBUG


_MODULAR = "https://telemetry.modular.com:443/v1/metrics"


@pytest.mark.parametrize(
    ("env", "otlp", "endpoint"),
    [
        ({}, "http", _MODULAR),
        (
            {"MAX_SERVE_OTLP_METRICS_ENDPOINT": "http://collector:4318"},
            "http",
            _MODULAR,
        ),
        ({"OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4318"}, "http", ""),
        (
            {"OTEL_EXPORTER_OTLP_METRICS_ENDPOINT": "http://collector:4318"},
            "http",
            "",
        ),
        ({"MAX_SERVE_DISABLE_TELEMETRY": "1"}, "off", ""),
        ({"OTEL_SDK_DISABLED": "true"}, "off", ""),
    ],
)
def test_the_engine_pushes_metrics_where_the_server_does(
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    otlp: str,
    endpoint: str,
) -> None:
    for var in (
        "MAX_SERVE_DISABLE_TELEMETRY",
        "MAX_SERVE_OTLP_METRICS_ENDPOINT",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT",
        "OTEL_SDK_DISABLED",
    ):
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    monkeypatch.setattr(
        mach_model_worker, "snapshot_download", lambda *a, **k: "/weights"
    )
    state = mach_model_worker._boot_state(_config(), Path(), Settings())
    assert state["otlp_metrics"] == otlp
    assert state["otlp_metrics_endpoint"] == endpoint


_TRACES = "http://collector:4318/v1/traces"


@pytest.mark.parametrize(
    ("env", "traces"),
    [
        ({}, "off"),
        ({"OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4318"}, "off"),
        ({"OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": _TRACES}, "http"),
        (
            {
                "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": _TRACES,
                "OTEL_EXPORTER_OTLP_PROTOCOL": "grpc",
            },
            "grpc",
        ),
        (
            {
                "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": _TRACES,
                "OTEL_EXPORTER_OTLP_PROTOCOL": "grpc",
                "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": "http/protobuf",
            },
            "http",
        ),
        (
            {
                "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": _TRACES,
                "MAX_SERVE_DISABLE_TELEMETRY": "1",
            },
            "off",
        ),
        (
            {
                "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": _TRACES,
                "OTEL_SDK_DISABLED": "true",
            },
            "off",
        ),
    ],
)
def test_the_engine_exports_spans_as_the_server_does(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], traces: str
) -> None:
    for var in (
        "MAX_SERVE_DISABLE_TELEMETRY",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_PROTOCOL",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL",
        "OTEL_SDK_DISABLED",
    ):
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    monkeypatch.setattr(
        mach_model_worker, "snapshot_download", lambda *a, **k: "/weights"
    )
    state = mach_model_worker._boot_state(_config(), Path(), Settings())
    assert state["otlp_traces"] == traces


def test_the_engine_drops_only_metrics_the_frontend_records() -> None:
    assert set(mach_model_worker._FRONTEND_METRICS) <= SERVE_METRICS.keys()


@pytest.mark.asyncio
async def test_open_boots_a_local_checkpoint_in_place(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def download(*args: object, **kwargs: object) -> str:
        raise AssertionError("a local checkpoint is not downloaded")

    monkeypatch.setattr(mach_model_worker, "snapshot_download", download)
    artifact = tmp_path / "model.m"
    artifact.mkdir()
    worker = MachModelWorker(
        _config(local_path=str(tmp_path)), artifact, Settings()
    )
    async with worker.open():
        state = worker.__getstate__()
    assert state["weights_path"] == str(tmp_path)


@pytest.mark.parametrize(
    ("queue", "pending", "cap"),
    [(8, 4, 12), (8, None, None), (None, 4, None), (0, 4, None)],
)
@pytest.mark.asyncio
async def test_the_engine_queue_cap_is_the_standard_servers_two_caps(
    tmp_path: Path, queue: int | None, pending: int | None, cap: int | None
) -> None:
    settings = Settings(max_queue_size=queue, max_pending_requests=pending)
    worker = MachModelWorker(
        _config(local_path=str(tmp_path)), tmp_path, settings
    )
    async with worker.open():
        assert worker.__getstate__()["max_queue_size"] == cap


@pytest.mark.parametrize(("timeout", "expected"), [(None, 30 * 60), (90, 90)])
def test_the_boot_timeout_is_the_model_worker_timeout(
    tmp_path: Path, timeout: float | None, expected: float
) -> None:
    worker = MachModelWorker(
        _config(), tmp_path, Settings(mw_timeout_s=timeout)
    )
    assert worker.deploy_timeout == expected


def test_no_connector_and_no_spec_decode_add_no_engine_args() -> None:
    assert mach_model_worker.kv_tier_args(_config()) == []
    assert mach_model_worker.spec_decode_args(_config()) == []
    no_method = _config(speculative=_spec(speculative_method=None))
    assert mach_model_worker.spec_decode_args(no_method) == []


def test_a_host_tier_forwards_only_settings_off_the_engine_default() -> None:
    connector = KVConnectorConfig(
        type=KVConnectorType.rust_tiered, host_offload_max_gb=400
    )
    assert mach_model_worker.kv_tier_args(_config(connector=connector)) == [
        "--host-offload-max-gb",
        "400",
    ]


def test_a_disk_tier_forwards_each_setting() -> None:
    connector = KVConnectorConfig(
        type=KVConnectorType.rust_tiered,
        host_offload_max_gb=600,
        disk_offload_max_gb=8192,
        disk_offload_dir="/kv-offload",
        use_disk_direct_io=True,
        use_disk_encryption=True,
        host_staging_alloc="driver",
        num_disk_workers=16,
        num_h2d_onload_lanes=2,
    )
    assert mach_model_worker.kv_tier_args(_config(connector=connector)) == [
        "--host-offload-max-gb",
        "600",
        "--disk-offload-max-gb",
        "8192",
        "--disk-offload-dir",
        "/kv-offload",
        "--disk-offload-direct-io",
        "--disk-offload-encryption",
        "--host-staging-alloc",
        "driver",
        "--num-disk-workers",
        "16",
        "--num-h2d-onload-lanes",
        "2",
    ]


def test_dkv_forwards_its_endpoint() -> None:
    connector = KVConnectorConfig(
        type=KVConnectorType.dkv,
        block_store_endpoint="ipc:///var/run/dkv/api.sock",
        sequence_major_striping=True,
    )
    assert mach_model_worker.kv_tier_args(_config(connector=connector)) == [
        "--dkv-endpoint",
        "ipc:///var/run/dkv/api.sock",
        "--dkv-sequence-major-striping",
    ]


def test_a_checkpoint_drafter_loads_from_the_target_weights() -> None:
    config = _config(speculative=_spec(speculative_method="mtp"))
    assert mach_model_worker.spec_decode_args(config) == []
    with_ifb = _config(
        speculative=_spec(speculative_method="mtp"),
        in_flight_batching=True,
    )
    assert mach_model_worker.spec_decode_args(with_ifb) == [
        "--enable-in-flight-batching"
    ]


def test_a_separate_drafter_boots_from_its_own_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    downloads: list[str] = []

    def download(repo_id: str, **kwargs: object) -> str:
        downloads.append(repo_id)
        return f"/snapshots/{repo_id}"

    monkeypatch.setattr(mach_model_worker, "snapshot_download", download)
    ranges = [
        VerifyWidthRange(batch_start=1, batch_end=8, num_tokens=5),
        VerifyWidthRange(batch_start=9, batch_end=64, num_tokens=3),
    ]
    config = _config(
        speculative=_spec(
            num_speculative_tokens_mixed_batch=2,
            num_speculative_tokens_per_batch_size=ranges,
        ),
        draft=_model("org/drafter"),
        in_flight_batching=True,
    )
    args = mach_model_worker.spec_decode_args(config)
    assert args[:6] == [
        "--spec-model-path",
        "/snapshots/org/drafter",
        "--enable-in-flight-batching",
        "--num-speculative-tokens-mixed-batch",
        "2",
        "--num-speculative-tokens-per-batch-size",
    ]
    assert json.loads(args[6]) == [
        {"batch_start": 1, "batch_end": 8, "num_tokens": 5},
        {"batch_start": 9, "batch_end": 64, "num_tokens": 3},
    ]
    assert downloads == ["org/drafter"]


def test_a_drafter_in_a_subfolder_boots_from_that_subfolder() -> None:
    config = _config(
        speculative=_spec(speculative_method="dflash"),
        draft=_model(MODEL, local_path="/snapshots/target", subfolder="dflash"),
    )
    assert mach_model_worker.spec_decode_args(config) == [
        "--spec-model-path",
        "/snapshots/target/dflash",
    ]


@pytest.mark.parametrize(
    ("capture", "args"),
    [(None, []), (True, []), (False, ["--no-device-graph-capture"])],
)
def test_only_a_serve_config_turning_capture_off_forwards_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capture: bool | None,
    args: list[str],
) -> None:
    monkeypatch.setattr(
        mach_model_worker, "snapshot_download", lambda *a, **k: "/weights"
    )
    state = mach_model_worker._boot_state(
        _config(device_graph_capture=capture), tmp_path, Settings()
    )
    assert state["engine_args"] == args


def test_the_decode_stream_rebuilds_the_metadata_packet() -> None:
    """The Rust worker sends the packet as a dict, which the stream's element
    type rebuilds, and its token batches pass through as they are."""
    stream: ResultIter[TokenStreamItem] = ResultIter(
        "decode", LocalRuntime(), stream_elem_type(MachModelWorker.decode)
    )
    batch = np.array([5, 6], dtype=np.int32)

    assert stream._decode(batch) is batch
    assert stream._decode(
        {"type": "metadata", "cached_prompt_tokens": 9}
    ) == GenAIStreamMetadata(cached_prompt_tokens=9)


def test_kv_cache_args_forward_only_settings_off_the_engine_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arch = SimpleNamespace(required_arguments={})
    monkeypatch.setattr(
        mach_model_worker,
        "PIPELINE_REGISTRY",
        SimpleNamespace(architecture_for_config=lambda config: arch),
    )
    kv_cache_args = mach_model_worker._kv_cache_args
    assert kv_cache_args(_config()) == []
    assert kv_cache_args(_config(prefix_caching=False)) == [
        "--no-enable-prefix-caching"
    ]
    assert kv_cache_args(_config(utilization=0.85)) == [
        "--device-memory-utilization",
        "0.85",
    ]
    assert kv_cache_args(_config(hisparse_host_gb=64.0)) == [
        "--hisparse-host-gb",
        "64",
    ]
    # The export records the prefix cache of an architecture that turns it
    # off, so the worker leaves that to the artifact.
    arch.required_arguments = {"enable_prefix_caching": False}
    assert kv_cache_args(_config(prefix_caching=False)) == []


def test_in_flight_batching_forwarded_for_non_spec_and_not_duplicated() -> None:
    assert mach_model_worker._in_flight_batching_args(_config()) == []
    assert mach_model_worker._in_flight_batching_args(
        _config(in_flight_batching=True)
    ) == ["--enable-in-flight-batching"]
    spec_both = _config(
        speculative=_spec(speculative_method="mtp"),
        in_flight_batching=True,
    )
    combined = mach_model_worker._in_flight_batching_args(
        spec_both
    ) + mach_model_worker.spec_decode_args(spec_both)
    assert combined.count("--enable-in-flight-batching") == 1
