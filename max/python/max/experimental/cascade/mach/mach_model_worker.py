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
"""The Mach engine as a Cascade model worker that runs in the Rust runtime."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncGenerator, AsyncIterator
from pathlib import Path

from huggingface_hub import snapshot_download
from max.experimental.cascade.core import worker_method
from max.experimental.cascade.interfaces.gen_ai import TextGenOptions
from max.experimental.cascade.workers.model_worker import (
    Int32Array,
    ModelWorker,
    TokenStreamItem,
)
from max.pipelines.lib import PIPELINE_REGISTRY, MAXModelConfig, PipelineConfig
from max.pipelines.lib.serve_engine import prefix_caching_turned_off
from max.serve.config import Settings
from max.serve.telemetry._tracing import engine_traces
from max.serve.telemetry.common import (
    METRICS_RESOURCE_ATTRS,
    engine_metrics_endpoint,
)

logger = logging.getLogger(__name__)

# The checkpoint files the engine reads at boot: the weights, the configs, the tokenizer
# and, for a checkpoint with remote code, its modules.
_WEIGHT_PATTERNS = [
    "*.safetensors",
    "*.json",
    "*.jinja",
    "*.model",
    "*.txt",
    "*.tiktoken",
    "*.py",
]


def _snapshot(model: MAXModelConfig) -> str:
    """Returns the local checkout of *model*'s weights."""
    # The worker boots the weights snapshot, so it must be the same revision
    # the export bound into the artifact.
    weights = model.huggingface_weight_repo
    if weights.repo_type == "local":
        return weights.local_path
    return snapshot_download(
        weights.repo_id,
        revision=weights.revision,
        allow_patterns=_WEIGHT_PATTERNS,
    )


def kv_tier_args(config: PipelineConfig) -> list[str]:
    """Returns the engine-cli flags for *config*'s KV connector.

    The artifact records no tier: the engine builds one from these boot flags.
    A setting at the engine's own default is left out, because the engine
    refuses some of them when the tier they tune is off.
    """
    connector = config.model.kv_cache.kv_connector_config
    kind = connector.type.value
    if kind == "dkv":
        args = ["--dkv-endpoint", str(connector.block_store_endpoint)]
        if connector.sequence_major_striping:
            args.append("--dkv-sequence-major-striping")
        return args
    if kind not in ("rust_tiered", "tiered"):
        return []
    # mach_worker_gap refuses a tier without a host size.
    assert connector.host_offload_max_gb is not None
    args = ["--host-offload-max-gb", f"{connector.host_offload_max_gb:g}"]
    if connector.disk_offload_max_gb is not None:
        args += ["--disk-offload-max-gb", f"{connector.disk_offload_max_gb:g}"]
    if connector.disk_offload_dir is not None:
        args += ["--disk-offload-dir", str(connector.disk_offload_dir)]
    if connector.use_disk_direct_io:
        args.append("--disk-offload-direct-io")
    if connector.use_disk_encryption:
        args.append("--disk-offload-encryption")
    if connector.host_staging_alloc != "registered":
        args += ["--host-staging-alloc", str(connector.host_staging_alloc)]
    if connector.host_staging_mlock:
        args.append("--host-staging-mlock")
    if connector.num_disk_workers != 32:
        args += ["--num-disk-workers", str(connector.num_disk_workers)]
    if connector.num_h2d_onload_lanes != 1:
        args += ["--num-h2d-onload-lanes", str(connector.num_h2d_onload_lanes)]
    return args


def spec_decode_args(config: PipelineConfig) -> list[str]:
    """Returns the engine-cli flags for *config*'s speculative decoding.

    The artifact holds the fused speculative graph and its plan; the boot
    takes the drafter's weights and the batch-shape settings.
    """
    speculative = config.speculative
    if speculative is None or speculative.speculative_method is None:
        return []
    args: list[str] = []
    # A drafter from its own repo loads from its own snapshot, or from the
    # snapshot's subfolder when it names one; a drafter in the target's
    # checkpoint loads from --weights.
    if (draft := config.draft_model) is not None:
        path = _snapshot(draft)
        if (subfolder := draft.huggingface_weight_repo.subfolder) is not None:
            path = str(Path(path) / subfolder)
        args += ["--spec-model-path", path]
    if config.runtime.enable_in_flight_batching:
        args.append("--enable-in-flight-batching")
    if speculative.num_speculative_tokens_mixed_batch is not None:
        args += [
            "--num-speculative-tokens-mixed-batch",
            str(speculative.num_speculative_tokens_mixed_batch),
        ]
    if speculative.num_speculative_tokens_per_batch_size:
        ranges = [
            r.model_dump(mode="json")
            for r in speculative.num_speculative_tokens_per_batch_size
        ]
        args += ["--num-speculative-tokens-per-batch-size", json.dumps(ranges)]
    return args


def _kv_cache_args(config: PipelineConfig) -> list[str]:
    """Returns the engine-cli flags for *config*'s KV cache settings.

    A setting at the engine's own default is left out.
    """
    kv_cache = config.model.kv_cache
    args: list[str] = []
    if not kv_cache.enable_prefix_caching:
        arch = PIPELINE_REGISTRY.architecture_for_config(config)
        if arch is not None and prefix_caching_turned_off(config, arch):
            args.append("--no-enable-prefix-caching")
    if kv_cache.device_memory_utilization != 0.95:
        args += [
            "--device-memory-utilization",
            f"{kv_cache.device_memory_utilization:g}",
        ]
    if kv_cache.hisparse_host_gb is not None:
        args += ["--hisparse-host-gb", f"{kv_cache.hisparse_host_gb:g}"]
    return args


def _in_flight_batching_args(config: PipelineConfig) -> list[str]:
    """Returns `--enable-in-flight-batching` for non-speculative configs.

    Speculative configs emit it inside :func:`spec_decode_args`, so this avoids
    emitting the flag twice when both are active.
    """
    speculative = config.speculative
    if speculative is not None and speculative.speculative_method is not None:
        return []
    if config.runtime.enable_in_flight_batching:
        return ["--enable-in-flight-batching"]
    return []


def _capture_args(config: PipelineConfig) -> list[str]:
    """Returns the engine-cli flag for a serve config that turns capture off.

    The engine captures device graphs by default; ``--no-device-graph-capture``
    on ``max serve`` turns that off for Mach as it does for the Python engine.
    """
    if config.runtime.device_graph_capture is False:
        return ["--no-device-graph-capture"]
    return []


_FRONTEND_METRICS = (
    "max.itl",
    "max.request_count",
    "max.request.client_disconnect_cancellations",
)


def _boot_state(
    config: PipelineConfig, artifact_path: Path, settings: Settings
) -> dict[str, object]:
    """Returns the Rust boot state for *config*'s artifact at *artifact_path*."""
    metrics_endpoint = engine_metrics_endpoint(settings)
    return {
        "model_id": config.model.model_path,
        "artifact_path": str(artifact_path),
        # The engine turns overlap on by default; the serve flags can turn it
        # off, and the Rust worker forwards that as engine-cli's --no-overlap.
        "disable_overlap": config.runtime.disable_overlap,
        # The engine caps every request still waiting to run. The standard
        # server splits that wait into the request queue and the scheduler's
        # pending queue, and refuses only once both are capped and full.
        "max_queue_size": settings.max_queue_size
        + settings.max_pending_requests
        if settings.max_queue_size and settings.max_pending_requests
        else None,
        "weights_path": _snapshot(config.model),
        # The level max serve's logging config set; the engine logs at it.
        "log_level": logging.getLogger().getEffectiveLevel(),
        "otlp_traces": engine_traces(settings),
        "otlp_metrics": "off" if metrics_endpoint is None else "http",
        "otlp_metrics_endpoint": metrics_endpoint or "",
        "drop_metrics": list(_FRONTEND_METRICS),
        "metrics_resource": dict(METRICS_RESOURCE_ATTRS),
        # Data and expert parallelism need no flag: the artifact records them.
        "engine_args": kv_tier_args(config)
        + _kv_cache_args(config)
        + _in_flight_batching_args(config)
        + spec_decode_args(config)
        + _capture_args(config),
    }


class MachModelWorker(ModelWorker):
    """The Mach engine, configured from the serve flags."""

    def __init__(
        self,
        pipeline_config: PipelineConfig,
        artifact: Path,
        settings: Settings | None = None,
    ) -> None:
        """Builds the worker for *pipeline_config*.

        Args:
            pipeline_config: The resolved serve config.
            artifact: The pipeline artifact ``max serve``'s engine selection
                exported and cached for this config. The worker boots it and
                leaves it in place.
            settings: The server settings the queue cap and boot timeout read.
                ``None`` builds them from the environment.
        """
        self._settings = settings if settings is not None else Settings()
        super().__init__(
            deploy_hints=["rust"],
            deploy_timeout=self._settings.mw_timeout_s
            if self._settings.mw_timeout_s is not None
            else 30 * 60,
        )
        if self._settings.use_heartbeat:
            logger.warning(
                "MAX_SERVE_USE_HEARTBEAT has no effect on the Mach engine: it "
                "reports no forward progress, so a hang is not detected."
            )
        self._config = pipeline_config
        self._artifact = artifact
        # Set by the Rust runtime once the engine stops serving.
        self.closed = asyncio.Event()
        self._state: dict[str, object] | None = None

    @contextlib.asynccontextmanager
    async def open(self) -> AsyncGenerator[MachModelWorker]:
        """Downloads the weights the artifact boots with."""
        self._state = await asyncio.to_thread(
            _boot_state, self._config, self._artifact, self._settings
        )
        yield self

    def __getstate__(self) -> dict[str, object]:
        """Returns the state the Rust worker boots the engine from."""
        assert self._state is not None, "MachModelWorker must be opened"
        return self._state

    @worker_method()
    async def decode(
        self,
        options: TextGenOptions,
        tokens: Int32Array,
        images: list[bytes] | None = None,
    ) -> AsyncIterator[TokenStreamItem]:
        """Runs only in the Rust runtime, never in Python.

        *images* are the bytes of the images the prompt's image markers stand
        for, in marker order. The stream ends with the first of *options*'
        ``stop_token_ids``, as MAX Serve's scheduler ends a request at one.
        """
        raise TypeError("MachModelWorker.decode runs only in the Rust runtime")
        yield tokens

    @worker_method()
    async def max_length(self) -> int | None:
        """Returns the engine's context length, or ``None`` if it has none.

        Runs only in the Rust runtime, never in Python.
        """
        raise TypeError(
            "MachModelWorker.max_length runs only in the Rust runtime"
        )

    @worker_method()
    async def reset_prefix_cache(self) -> bool:
        """Queues a prefix-cache reset on the engine.

        Runs only in the Rust runtime, never in Python.

        Returns:
            Whether a reset was queued. ``False`` when the engine keeps no
            prefix cache, which the route reports as a 400.
        """
        raise TypeError(
            "MachModelWorker.reset_prefix_cache runs only in the Rust runtime"
        )

    @worker_method()
    async def engine_metrics(self) -> str:
        """Runs only in the Rust runtime, never in Python.

        Returns:
            The engine's metrics in the Prometheus text format, as of the call.
        """
        raise TypeError(
            "MachModelWorker.engine_metrics runs only in the Rust runtime"
        )
