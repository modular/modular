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

"""Picks the engine and server ``max serve`` runs a model on.

:func:`select_engine` runs once at startup, before the server starts. Every
model serves on Mach on cascade unless the Mach worker can't serve its config
(:func:`mach_worker_gap`), the config enables structured output and the
architecture names no FormatSpec document for its checkpoint, or the build
has no Mach runtime. Such a model
falls back to the Python engine on cascade, behind the standard server's
request handling, unless only Mach serves it
(:meth:`PipelineRegistry.mach_only_reason`); then it fails
startup. A Mach pick exports the config's pipeline artifact, or reuses its
cached one; a failed export fails startup. Only ``--legacy`` picks the legacy
server.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from max import _core
from max._artifact.metadata import ArtifactMetadata, check_format_version
from max._artifact.value_types import (
    ARTIFACT_SUFFIX,
    METADATA_FILE_NAME,
    ArtifactError,
    JsonValue,
    flatten_json,
)
from max.pipelines.modeling.types import InputModality, PipelineTask

from .arch_lookup import SupportedArchitecture, checkpoint_format_spec
from .config import PipelineConfig
from .graph_specs import GraphRole
from .interfaces.pipeline_model import PipelineModel
from .module_registration import (
    supports_data_parallel,
    supports_multi_device_replicas,
)
from .pipeline_args import PipelineArgs, is_cascade_local_model_path
from .registration_runtime import (
    DeploymentConfig,
    ExpertParallelDeploymentConfig,
)
from .registry import PIPELINE_REGISTRY

_logger = logging.getLogger("max.pipelines")

_KEY_FILE = "key.json"
"""Where a cache entry records the inputs its key hashes."""

_KEYED_CHANGE_LABELS = (
    ("weights", "weights changed"),
    ("gpu", "GPU changed"),
    ("build", "build changed"),
    ("format", "artifact format changed"),
)

ARTIFACT_CACHE_ENV = "MAX_SERVE_ARTIFACT_CACHE_DIR"
"""The environment variable that sets where exported artifacts are cached."""


def _default_cache_root() -> Path:
    """Returns the ``artifacts`` directory under the Modular cache root.

    The Modular cache root follows MAX's documented precedence:
    ``MODULAR_CACHE_DIR``, then ``$MODULAR_HOME/cache``, then ``~/.modular``
    when it exists, then ``$XDG_CACHE_HOME/modular``, then
    ``~/.cache/modular``.

    ``HOME`` is read from the environment, as the MAX runtime reads it, so
    a container that runs as a UID with no passwd entry and no ``HOME``
    still reaches ``XDG_CACHE_HOME``.
    """
    home = os.environ.get("HOME")
    if cache_dir := os.environ.get("MODULAR_CACHE_DIR"):
        root = Path(cache_dir)
    elif modular_home := os.environ.get("MODULAR_HOME"):
        root = Path(modular_home) / "cache"
    elif home and _is_dir(legacy := Path(home) / ".modular"):
        root = legacy
    elif xdg_cache_home := os.environ.get("XDG_CACHE_HOME"):
        root = Path(xdg_cache_home) / "modular"
    else:
        root = (Path(home) if home else Path.home()) / ".cache" / "modular"
    return root.expanduser() / "artifacts"


def _is_dir(path: Path) -> bool:
    """Returns whether *path* is a directory, treating any error as no.

    ``Path.is_dir`` raises on EACCES, which a ``HOME`` built for another UID
    gives.
    """
    try:
        return path.is_dir()
    except OSError:
        return False


Engine = Literal["mach", "python"]
Server = Literal["cascade", "legacy"]


@dataclass(frozen=True)
class EngineChoice:
    """Where ``max serve`` runs a model, and why."""

    engine: Engine
    """``mach`` for the Rust engine, ``python`` for the Python engine."""

    server: Server
    """``cascade`` or the ``legacy`` API server and model worker."""

    reason: str
    """Why, in a phrase that completes the startup line."""

    artifact: Path | None = None
    """The cached pipeline artifact the Mach worker boots, for ``mach``."""

    architecture: str | None = None
    """The architecture the config resolved to, once the pick looked it up."""

    def describe(self, model: str) -> str:
        """Returns the startup line for *model*."""
        if self.engine == "mach":
            picked = f"Mach on cascade ({self.reason})"
        elif self.server == "cascade":
            picked = f"Python engine on cascade: {self.reason}"
        else:
            picked = f"Python engine on the legacy server: {self.reason}"
        if self.architecture is not None:
            picked += f" [{self.architecture}]"
        return f"Engine: {model} → {picked}"


class Exporter(Protocol):
    """Exports a pipeline artifact for ``max serve``'s cache."""

    format_version: str
    """The artifact format version, part of the cache key."""

    def __call__(self, args: PipelineArgs, destination: Path) -> None:
        """Exports *args*'s pipeline artifact to *destination*.

        Raises:
            RuntimeError: If the export fails.
        """
        ...


_AVAILABILITY_MODULE = "max.experimental.cascade.mach.availability"
"""Reports whether the build can serve on Mach; only builds with Mach ship it."""


def _mach_unavailable_reason() -> str | None:
    """Returns why this build cannot serve on Mach, or ``None`` if it can."""
    try:
        spec = importlib.util.find_spec(_AVAILABILITY_MODULE)
    except ModuleNotFoundError:
        spec = None
    if spec is None:
        return "Mach is not part of this build"
    reason = importlib.import_module(
        _AVAILABILITY_MODULE
    ).mach_unavailable_reason()
    assert reason is None or isinstance(reason, str)
    return reason


_BUILD_FILE_PATTERNS = ("*.py", "*.so", "*.dylib", "*.mojopkg")
"""The files under the ``max`` package whose stats identify a dev build."""


def _build_identity() -> str:
    """Identifies the MAX build, for the cache key.

    Dev builds share one version string, so the stat of every Python source,
    native module and kernel package in the ``max`` package stands in for a
    build hash: editing a model's graph code or rebuilding a kernel exports a
    new artifact.
    """
    digest = hashlib.sha256()
    for root in importlib.import_module("max").__path__:
        for pattern in _BUILD_FILE_PATTERNS:
            for file in sorted(Path(root).rglob(pattern)):
                stat = file.stat()
                digest.update(
                    f"{file}:{stat.st_size}:{stat.st_mtime_ns}".encode()
                )
    return digest.hexdigest()


_KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")


def _get_command_stdout(command: list[str]) -> str | None:
    """Returns *command*'s stdout, or ``None`` if it is absent or fails."""
    if shutil.which(command[0]) is None:
        return None
    # amd-smi is a Python program: under a bazel-launched server it would
    # import from MAX's interpreter and runfiles and exit nonzero.
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("PYTHON") and "RUNFILES" not in key
    }
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
            env=env,
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        stderr = getattr(error, "stderr", None) or ""
        _logger.warning("%s failed: %s %s", command[0], error, stderr.strip())
        return None


def _amd_smi_target(listed: str) -> str | None:
    """Names the GPUs in ``amd-smi static --json`` output."""
    try:
        data = json.loads(listed)
        gpus = data["gpu_data"] if isinstance(data, dict) else data
        names = {
            f"{gpu['asic']['market_name']},"
            f"{gpu['asic']['target_graphics_version']}"
            for gpu in gpus
        }
    except (ValueError, KeyError, TypeError) as error:
        _logger.warning("Can't read amd-smi's GPU listing: %s", error)
        return None
    return ";".join(sorted(names)) or None


def _kfd_target(nodes: Path) -> str | None:
    """Names the AMD GPUs from the kernel driver's topology in sysfs.

    The fallback when ``amd-smi`` fails. CPU nodes report version 0.
    """
    versions: set[str] = set()
    for properties in nodes.glob("*/properties"):
        try:
            lines = properties.read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            name, _, value = line.partition(" ")
            if name == "gfx_target_version" and value.strip() not in ("", "0"):
                versions.add(f"gfx_target_version {value.strip()}")
    return ";".join(sorted(versions)) or None


def _gpu_target() -> str:
    """Names the visible GPUs' architecture, for the cache key.

    Reads ``nvidia-smi``, ``amd-smi`` or the AMD driver's sysfs topology, so
    this process never opens a device context: the legacy model worker plans
    its KV cache from free memory. A failed listing falls through to the next
    source instead of failing startup.
    """
    listed = _get_command_stdout(
        ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"]
    )
    if listed is not None:
        return ";".join(sorted(set(listed.split("\n")) - {""}))
    listed = _get_command_stdout(["amd-smi", "static", "--json"])
    if listed is not None and (target := _amd_smi_target(listed)):
        return target
    return _kfd_target(_KFD_NODES) or "no-gpu-listing"


def _stable(value: object) -> object:
    """A stand-in for a value JSON can't encode, with no memory address."""
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    return f"<{type(value).__module__}.{type(value).__qualname__}>"


class ArtifactCache:
    """Pipeline artifacts exported for ``max serve``, keyed by their config.

    The key covers every resolved config field except the boot-only overlap
    switch, the weights revision, the GPU target, the MAX build and the
    artifact format version. A changed input therefore exports a new
    artifact instead of booting a stale one.

    Each entry also records its keyed inputs in ``key.json``. On a miss, the
    cache diffs them against the newest earlier entry of the same model and
    logs what changed, so a re-export is never unexplained.
    """

    def __init__(self, root: Path | None = None) -> None:
        """Builds the cache in *root*.

        ``None`` reads ``MAX_SERVE_ARTIFACT_CACHE_DIR``, then defaults to
        ``artifacts`` under the Modular cache directory (``~/.cache/modular``
        unless ``MODULAR_CACHE_DIR``, ``MODULAR_HOME`` or ``XDG_CACHE_HOME``
        say otherwise). The environment is read here, not at import.
        """
        if root is None:
            env_root = os.environ.get(ARTIFACT_CACHE_ENV)
            root = Path(env_root) if env_root else _default_cache_root()
        self.root = root.expanduser()

    @staticmethod
    def _model_dumps(dumped: dict[str, Any]) -> list[dict[str, Any]]:
        """Returns the dumped config's per-role model configs."""
        models = dumped.get("models")
        if not isinstance(models, dict):
            return []
        return [model for model in models.values() if isinstance(model, dict)]

    def keyed_inputs(
        self, config: PipelineConfig, format_version: str
    ) -> dict[str, JsonValue]:
        """Returns everything the cache key of *config*'s artifact covers."""
        dumped = config.model_dump(mode="json", fallback=_stable)
        # Overlap is chosen at boot: every accelerator export ships the
        # overlap helper graphs.
        dumped.get("runtime", {}).pop("disable_overlap", None)
        # The KV tier is built at boot from engine flags; the graphs don't
        # depend on it.
        for model in self._model_dumps(dumped):
            model.get("kv_cache", {}).pop("kv_connector_config", None)
            # The engine pins the HiSparse mirror at boot.
            model.get("kv_cache", {}).pop("hisparse_host_gb", None)
        weights = config.model.huggingface_weight_repo
        return {
            "config": dumped,
            "weights": [weights.repo_id, weights.revision],
            "gpu": _gpu_target(),
            "build": _build_identity(),
            "format": format_version,
        }

    @staticmethod
    def key_of(keyed: Mapping[str, JsonValue]) -> str:
        """Returns the cache key for the inputs from :meth:`keyed_inputs`."""
        encoded = json.dumps(keyed, sort_keys=True)
        return hashlib.sha256(encoded.encode()).hexdigest()[:32]

    def key(self, config: PipelineConfig, format_version: str) -> str:
        """Returns the cache key for *config*'s artifact."""
        return self.key_of(self.keyed_inputs(config, format_version))

    def artifact(self, key: str) -> Path:
        """Returns where the artifact for *key* lives."""
        return self.root / key / "model.m"

    def lookup(self, key: str) -> Path | None:
        """Returns the cached artifact for *key*, or ``None``."""
        path = self.artifact(key)
        return path if path.exists() else None

    def fill(
        self,
        key: str,
        export: Callable[[Path], None],
        keyed: Mapping[str, JsonValue] | None = None,
    ) -> tuple[Path, bool]:
        """Exports the artifact for *key* unless it is cached.

        Exports into a private directory, then renames it into place, so a
        concurrent start never sees a partial artifact.

        Args:
            key: The cache key, from :meth:`key`.
            export: Writes the artifact to the path it gets.
            keyed: The inputs *key* hashes, from :meth:`keyed_inputs`. When
                given, they are stored next to the artifact, and a miss logs
                how they differ from the last export of the same model.

        Returns:
            The artifact path, and whether it was already cached.
        """
        if (cached := self.lookup(key)) is not None:
            return cached, True
        if keyed is not None:
            self._log_reexport_reason(keyed)
        self.root.mkdir(parents=True, exist_ok=True)
        # Unique even across PID namespaces sharing one cache volume.
        scratch = Path(tempfile.mkdtemp(prefix=f"{key}.tmp-", dir=self.root))
        try:
            export(scratch / "model.m")
            if keyed is not None:
                (scratch / _KEY_FILE).write_text(
                    json.dumps(keyed, sort_keys=True, indent=2)
                )
            # A concurrent start may have filled the key while this exported.
            if self.lookup(key) is None:
                scratch.rename(self.root / key)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        return self.artifact(key), False

    @staticmethod
    def _model_path(keyed: Mapping[str, JsonValue]) -> str | None:
        """Returns the main model path recorded in *keyed*, or ``None``."""
        # PipelineConfig.model is a property over models["main"], so the
        # dump holds only the models mapping.
        config = keyed.get("config")
        models = config.get("models") if isinstance(config, dict) else None
        main = models.get("main") if isinstance(models, dict) else None
        path = main.get("model_path") if isinstance(main, dict) else None
        return path if isinstance(path, str) and path else None

    def _previous_inputs(
        self, keyed: Mapping[str, JsonValue]
    ) -> dict[str, JsonValue] | None:
        """Returns the newest recorded inputs of the same model, if any."""
        model_path = self._model_path(keyed)
        if model_path is None:
            return None
        entries = [
            path
            for path in self.root.glob(f"*/{_KEY_FILE}")
            if ".tmp-" not in path.parent.name
        ]
        dated: list[tuple[int, Path]] = []
        for path in entries:
            try:
                dated.append((path.stat().st_mtime_ns, path))
            except OSError:
                continue
        for _, path in sorted(dated, reverse=True):
            try:
                previous = json.loads(path.read_text())
                if (
                    isinstance(previous, dict)
                    and self._model_path(previous) == model_path
                ):
                    return previous
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return None

    def _log_reexport_reason(self, keyed: Mapping[str, JsonValue]) -> None:
        """Logs what changed since the last export of the same model.

        Never raises: a failure here must not fail startup.
        """
        try:
            previous = self._previous_inputs(keyed)
            if previous is None:
                return
            old = flatten_json(previous.get("config"))
            new = flatten_json(keyed.get("config"))
            changes = [
                f"{name}: {_show_input(old.get(name))} ->"
                f" {_show_input(new.get(name))}"
                for name in sorted(old.keys() | new.keys())
                if old.get(name) != new.get(name)
            ]
            changes.extend(
                label
                for field, label in _KEYED_CHANGE_LABELS
                if previous.get(field) != keyed.get(field)
            )
            if changes:
                _logger.info(
                    "Re-exporting %s: %s",
                    self._model_path(keyed),
                    "; ".join(changes),
                )
        except (OSError, ValueError, KeyError, TypeError):
            _logger.debug("Could not explain the re-export", exc_info=True)


def _show_input(value: object) -> str:
    return "unset" if value is None else json.dumps(value)


def mach_worker_gap(
    config: PipelineConfig, arch: SupportedArchitecture
) -> str | None:
    """Returns the first part of *config* cascade's Mach worker can't serve.

    This is the declaration of what Mach serves: a config it passes serves on
    Mach, and the worker is assumed to serve it. These are the worker's
    limits in ``max/mach/docs/cascade-worker.md``. A config the export or the
    engine boot would refuse must fail here instead, so ``max serve`` falls
    back to the Python engine rather than failing to start.

    Returns:
        A phrase naming the feature, or ``None`` when the worker can serve it.
    """
    if (gap := _architecture_gap(arch)) is not None:
        return gap
    if config.model.default_device_spec.device_type == "cpu":
        return "the Mach worker needs a GPU"
    if config.lora is not None and config.lora.enable_lora:
        return "LoRA is not supported by the Mach worker"
    kv_cache = config.model.kv_cache
    if kv_cache.hisparse_offload and kv_cache.hisparse_host_gb is None:
        # The engine boot refuses an offloaded cache without its host mirror.
        return (
            "--hisparse-offload needs --hisparse-host-gb, the host mirror size"
        )
    return (
        _kv_hash_gap(config)
        or _weights_gap(config)
        or _spec_decode_gap(config)
        or _weight_naming_gap(config, arch)
        or _data_parallel_gap(config, arch)
        or _expert_parallel_gap(config, arch)
        or _kv_connector_gap(config, arch)
    )


def _architecture_gap(arch: SupportedArchitecture) -> str | None:
    """Returns why the Mach worker can't serve *arch* in any config."""
    if arch.task is not PipelineTask.TEXT_GENERATION:
        return f"the Mach worker serves text generation, not {arch.task.value}"
    model = arch.pipeline_model
    if not (
        isinstance(model, type)
        and issubclass(model, PipelineModel)
        and model.registers_decoder_graph()
    ):
        return (
            f"{arch.name} registers no decoder graph by role, which max"
            " export needs"
        )
    if GraphRole.BLOCK_DIFFUSION.value in arch.modules:
        # The engine boots a block-diffusion artifact only with chunked
        # prefill and prefix caching off, which the worker doesn't pass.
        return "the Mach worker does not serve block diffusion yet"
    if arch.name == "Qwen3VLForConditionalGeneration":
        # The decoder declares its M-RoPE token_positions on the host, and
        # Mach feeds mrope_positions only from device memory. Host positions
        # keep the multi-GPU frequency copy capturable; moving them to the
        # device would broadcast them first. Drop this once one side changes.
        return (
            "the Mach engine feeds Qwen3-VL's M-RoPE positions from the device"
        )
    return _image_gap(arch)


def _image_gap(arch: SupportedArchitecture) -> str | None:
    """Returns why the Mach worker can't serve *arch*'s images.

    The worker runs images through the artifact's vision encoder, and the
    export records the graphs an architecture registers by role. An
    architecture that registers none is built by its pipeline model, so its
    graphs are not known here.
    """
    if (
        InputModality.IMAGE in arch.input_modalities
        and arch.modules
        and GraphRole.VISION.value not in arch.modules
    ):
        return (
            f"{arch.name} takes images but registers no vision encoder for"
            " the Mach worker"
        )
    return None


def _kv_hash_gap(config: PipelineConfig) -> str | None:
    """Returns the KV block hash setting the Mach engine can't serve.

    The engine keys its pages by unseeded aHash
    (``max/mach/crates/block-hash``), the hash the router keys prefixes by,
    and takes no hash flag.
    """
    kv_cache = config.model.kv_cache
    if kv_cache.kv_cache_hash_algo != "ahash64":
        flag = f"--kv-cache-hash-algo {kv_cache.kv_cache_hash_algo}"
    elif kv_cache.kv_cache_hash_seed is not None:
        flag = "--kv-cache-hash-seed"
    else:
        return None
    return (
        f"{flag} is not supported by the Mach engine, which hashes KV blocks"
        " with unseeded ahash64"
    )


def _weights_gap(config: PipelineConfig) -> str | None:
    """Returns why the Mach engine can't load *config*'s weights.

    The worker downloads, and the engine loads, safetensors only.
    """
    for model in filter(None, (config.model, config.draft_model)):
        for path in model.weight_path:
            if path.suffix != ".safetensors":
                return (
                    "the Mach engine loads safetensors weights, not"
                    f" {path.name}"
                )
    return None


def _spec_decode_gap(config: PipelineConfig) -> str | None:
    """Returns the speculative decoding setting the Mach engine can't boot."""
    speculative = config.speculative
    if speculative is None or speculative.speculative_method is None:
        return None
    if speculative.synthetic_acceptance_rate is not None:
        return (
            "synthetic acceptance is a benchmark mode the Mach worker does not"
            " serve"
        )
    if speculative.use_relaxed_acceptance_for_thinking:
        return "the Mach engine has no relaxed acceptance for thinking"
    if speculative.use_greedy_acceptance:
        # Its boot also refuses a checkpoint that samples by default.
        return (
            "a greedy-acceptance spec-decode artifact refuses sampled requests"
            " on the Mach engine"
        )
    return None


def _weight_naming_gap(
    config: PipelineConfig, arch: SupportedArchitecture
) -> str | None:
    """Returns why the Mach engine can't load *arch*'s decoder weights.

    The engine loads them by the names the export records, which only some
    pipeline models and checkpoints record.
    """
    model = arch.pipeline_model
    assert isinstance(model, type) and issubclass(model, PipelineModel)
    if model.names_decoder_weights(config, arch):
        return None
    return (
        f"{arch.name} names no checkpoint weights for its decoder graph,"
        " which the Mach engine loads by name"
    )


def _decoder(arch: SupportedArchitecture) -> type | None:
    """Returns *arch*'s registered decoder module, if it registers modules."""
    return arch.modules.get(GraphRole.DECODER.value)


def _data_parallel_gap(
    config: PipelineConfig, arch: SupportedArchitecture
) -> str | None:
    """Returns why *arch* can't export *config*'s data-parallel replicas.

    The export records the replicas and the engine places requests on them,
    so the worker needs no flag; this mirrors the export's own check.
    """
    dp = config.model.data_parallel_degree
    if dp <= 1:
        return None
    decoder = _decoder(arch)
    if decoder is None or not supports_data_parallel(decoder):
        return f"{arch.name} does not support data parallelism (dp={dp})"
    devices = len(config.model.device_specs)
    if dp != devices and not (
        supports_multi_device_replicas(decoder) and devices % dp == 0
    ):
        return (
            f"data parallelism needs one replica per device, got {dp} replicas"
            f" over {devices} devices"
        )
    return None


def _expert_parallel_gap(
    config: PipelineConfig, arch: SupportedArchitecture
) -> str | None:
    """Returns why the worker can't serve *config*'s expert parallelism.

    The export records the expert-parallel group and its init graph, so the
    worker needs no flag on one node.
    """
    ep = config.runtime.ep_size
    if ep <= 1:
        return None
    devices = len(config.model.device_specs)
    if ep > devices:
        return (
            f"expert parallelism across nodes (ep={ep} over {devices} devices)"
            " is not configured by the Mach worker"
        )
    model = arch.pipeline_model
    if isinstance(model, type) and issubclass(model, PipelineModel):
        # A speculative pairing runs its target's expert parallelism.
        model_config = model.deployment_architecture(config, arch).config
    else:
        model_config = arch.config
    if not (
        isinstance(model_config, type)
        and issubclass(model_config, DeploymentConfig)
        and (
            issubclass(model_config, ExpertParallelDeploymentConfig)
            or not model_config.expert_parallel_communication
        )
    ):
        return f"{arch.name} does not support expert parallelism (ep={ep})"
    return None


def prefix_caching_turned_off(
    config: PipelineConfig, arch: SupportedArchitecture
) -> bool:
    """Returns whether the serve flags turn off the prefix cache Mach serves.

    An architecture that requires prefix caching off turns it off in every
    config, and the export records whether Mach serves it anyway, so only
    the serve flags turn it off on Mach.
    """
    return (
        not config.model.kv_cache.enable_prefix_caching
        and arch.required_arguments.get("enable_prefix_caching") is not False
    )


def _kv_connector_gap(
    config: PipelineConfig, arch: SupportedArchitecture
) -> str | None:
    """Returns why the Mach engine can't boot *config*'s KV connector."""
    connector = config.model.kv_cache.kv_connector_config
    kind = connector.type.value
    if kind == "null":
        return None
    if kind not in ("rust_tiered", "tiered", "dkv"):
        return f"the {kind} KV connector is not supported by the Mach worker"
    # The engine serves the prefix cache the artifact records, which follows
    # the architecture (max._artifact.export.serves_prefix_caching), unless
    # the serve flags turn it off.
    if (
        not arch.prefix_caching_in_artifacts
        and arch.required_arguments.get("enable_prefix_caching") is False
    ) or prefix_caching_turned_off(config, arch):
        return f"the {kind} KV connector needs prefix caching"
    if kind == "dkv":
        if not connector.block_store_endpoint:
            return "the dkv KV connector needs a block_store_endpoint"
        if (sys.platform, platform.machine()) != ("linux", "x86_64"):
            return "the Mach engine builds the dkv KV connector only for x86_64"
    elif connector.host_offload_max_gb is None:
        # The engine has no default host-tier size.
        return (
            f"the {kind} KV connector needs host_offload_max_gb on the Mach"
            " worker"
        )
    return None


ARTIFACT_SERVE_ARGS = frozenset(
    {"force_download", "served_model_name", "verbose"}
)
"""The ``PipelineArgs`` fields ``max serve`` takes beside an artifact.

``max export`` records every other field, and the artifact's graphs are
compiled for those values.
"""

_EXPORT_ONLY_ARGS = ("quantization_format", "targets", "error_report_dir")
"""Export-time settings an artifact's graphs already hold.

The quantizers are ops in the exported graphs, so serving the artifact
builds no quantization config.
"""


def is_artifact_path(model_path: str) -> bool:
    """Returns whether *model_path* names a ``max export`` artifact.

    The rule is the engine's: a directory whose name ends in ``.m``.
    """
    path = Path(model_path)
    return path.suffix == ARTIFACT_SUFFIX and path.is_dir()


def artifact_pipeline_args(
    artifact: Path, overrides: Mapping[str, object] | None = None
) -> PipelineArgs:
    """Rebuilds the arguments *artifact* was exported with, to serve it.

    The model and weight revisions are pinned to the commit the export
    read, so the tokenizer, chat template and weights match the graphs.

    Args:
        artifact: A ``max export`` artifact directory.
        overrides: Values for fields in :data:`ARTIFACT_SERVE_ARGS`.

    Returns:
        The arguments, with the export-only quantization settings cleared.

    Raises:
        ArtifactError: If *artifact* has no readable metadata, is of another
            format version, records no export settings, or holds pipeline
            stages.
        ValueError: If *overrides* names a field the artifact fixes.
    """
    metadata_file = artifact / METADATA_FILE_NAME
    if not metadata_file.is_file():
        raise ArtifactError(
            f"{artifact} is not a max export artifact: it has no "
            f"{METADATA_FILE_NAME}"
        )
    metadata = ArtifactMetadata.from_dict(json.loads(metadata_file.read_text()))
    check_format_version(artifact, metadata, _core.__version__)
    inputs = metadata.export_inputs or {}
    recorded = inputs.get("pipeline")
    if not isinstance(recorded, dict):
        raise ArtifactError(
            f"{artifact} records no export settings to serve it with; "
            "export it again with this MAX build"
        )
    if inputs.get("pipeline_parallel_partition") is not None:
        raise ArtifactError(
            f"{artifact} holds pipeline stages, which max serve does not "
            "serve; export it without --pipeline-parallel-partition"
        )
    fixed = sorted(set(overrides or {}) - ARTIFACT_SERVE_ARGS)
    if fixed:
        raise ValueError(
            f"{artifact} fixes {', '.join(fixed)}; pass them to max export"
        )
    values: dict[str, object] = {
        k: v for k, v in recorded.items() if k not in _EXPORT_ONLY_ARGS
    }
    values.update(overrides or {})
    model_path = values.get("model_path")
    if not values.get("weight_path"):
        for ref in metadata.model_sources:
            if ref.repo_id == model_path:
                values["huggingface_model_revision"] = ref.revision
                values["huggingface_weight_revision"] = ref.revision
                break
    return PipelineArgs.model_validate(values)


def _resolve_architecture(
    config: PipelineConfig,
) -> SupportedArchitecture | None:
    """Resolves the architecture *config* runs, as ``max export`` does.

    The config, not the arguments, says whether the ModuleV3 variant serves
    the checkpoint's encoding.
    """
    task = config.task
    if task == PipelineTask.UNDEFINED:
        task = PIPELINE_REGISTRY.retrieve_pipeline_task(
            config.models.main_architecture_name
        )
    return PIPELINE_REGISTRY.architecture_for_config(config, task)


def select_engine(
    args: PipelineArgs,
    *,
    legacy: bool = False,
    exporter: Exporter,
    cache: ArtifactCache | None = None,
    artifact: Path | None = None,
) -> EngineChoice:
    """Picks the engine and server for *args*, once, at startup.

    Args:
        args: The resolved ``max serve`` arguments.
        legacy: Whether ``--legacy`` asks for the legacy server.
        exporter: Exports an artifact on a cache miss.
        cache: Where exported artifacts live. ``None`` uses the default.
        artifact: The ``max export`` artifact ``--model`` names, which
            *args* were rebuilt from. Only Mach serves it, and it is booted
            as it is, with no export.

    Returns:
        The pick. A Mach pick carries the artifact to boot.

    Raises:
        ValueError: If no architecture serves *args*, only Mach serves this
            config and Mach can't, or Mach can't serve *artifact*.
        RuntimeError: If the export fails.
    """
    if artifact is not None:
        return _artifact_choice(args, artifact, legacy)
    if legacy:
        return EngineChoice("python", "legacy", "--legacy")
    if is_cascade_local_model_path(args.model_path):
        return EngineChoice("python", "cascade", "a cascade test fixture")

    if os.environ.get("MAX_SERVE_DUMMY_MODEL"):
        return EngineChoice(
            "python", "cascade", "MAX_SERVE_DUMMY_MODEL serves a dummy model"
        )

    config = PipelineConfig.from_args(args)
    arch = _resolve_architecture(config)
    if arch is None:
        raise ValueError(f"MAX has no architecture for {args.model_path}.")

    name = arch.name

    def python(reason: str) -> EngineChoice:
        return EngineChoice("python", "cascade", reason, architecture=name)

    needs_mach = PIPELINE_REGISTRY.mach_only_reason(config, arch)
    support = cascade_support(arch)
    if support.engine == "python" and needs_mach is None:
        return python(support.reason)

    gap = _mach_unavailable_reason() or mach_worker_gap(config, arch)
    if (
        gap is None
        and config.sampling.enable_structured_output
        and checkpoint_format_spec(arch, config.model.huggingface_model_repo)
        is None
    ):
        gap = (
            f"{name} names no FormatSpec document for {args.model_path},"
            " which the Mach worker needs for --enable-structured-output"
        )
    if gap is not None:
        if needs_mach is None:
            return python(gap)
        raise ValueError(f"{needs_mach}, and {gap}.")

    try:
        artifact, cached = mach_artifact(args, config, exporter, cache)
    except RuntimeError as error:
        if needs_mach is not None:
            raise
        raise RuntimeError(
            f"Exporting {args.model_path} for Mach failed: {error}. Pass"
            " --legacy to serve on the Python engine."
        ) from error
    how = "artifact cached" if cached else "artifact exported"
    return EngineChoice(
        "mach", "cascade", f"{how}: {artifact}", artifact, arch.name
    )


def _artifact_choice(
    args: PipelineArgs,
    artifact: Path,
    legacy: bool,
) -> EngineChoice:
    """Picks Mach for a ``max export`` artifact, or says why it can't.

    The Python engine can't read an artifact, so there is no fallback.
    """

    def refuse(reason: str) -> ValueError:
        return ValueError(
            f"{artifact} is a max export artifact, which only the Rust engine "
            f"(Mach) serves, and {reason}."
        )

    if legacy:
        raise refuse("--legacy serves on the legacy server")
    if (unavailable := _mach_unavailable_reason()) is not None:
        raise refuse(unavailable)
    config = PipelineConfig.from_args(args)
    arch = _resolve_architecture(config)
    if arch is None:
        raise refuse(f"MAX has no architecture for {args.model_path}")
    gap = mach_worker_gap(config, arch)
    if gap is not None:
        raise refuse(gap)
    return EngineChoice(
        "mach",
        "cascade",
        f"max export artifact {artifact}",
        artifact,
        arch.name,
    )


@dataclass(frozen=True)
class CascadeSupport:
    """How cascade serves an architecture, from its declarations alone."""

    engine: Engine
    """The engine before the per-config gaps are checked."""

    handling: str
    """What answers the request on cascade: the pipeline Mach serves
    through, or the standard server's request handling."""

    reason: str
    """Why, for the coverage report and the startup log."""


STANDARD_HANDLING = "standard server handling"


def cascade_support(arch: SupportedArchitecture) -> CascadeSupport:
    """Reports how ``max serve`` serves *arch* on cascade.

    :func:`select_engine` picks from this, and the coverage report renders
    it, so the two cannot disagree.

    Returns:
        The engine and handling. A Mach engine may still fall back to the
        Python engine for a config the Mach worker does not serve.
    """
    gap = _architecture_gap(arch)
    if gap is None:
        reason = "runs only on Mach" if arch.mach_only else "text generation"
        return CascadeSupport("mach", "CommonTextGenPipeline", reason)
    factory = arch.cascade_pipeline_factory
    handling = (
        STANDARD_HANDLING
        if factory is None
        else getattr(factory, "__name__", repr(factory))
    )
    return CascadeSupport("python", handling, gap)


def mach_artifact(
    args: PipelineArgs,
    config: PipelineConfig,
    exporter: Exporter,
    cache: ArtifactCache | None = None,
) -> tuple[Path, bool]:
    """Returns the cached pipeline artifact for *config*, exporting on a miss.

    Args:
        args: The arguments *config* was built from, which the exporter reads.
        config: The resolved config, which keys the cache.
        exporter: Exports the artifact on a cache miss.
        cache: Where exported artifacts live. ``None`` uses the default.

    Returns:
        The artifact path, and whether it was already cached.

    Raises:
        RuntimeError: If the export fails.
    """
    cache = cache or ArtifactCache()
    keyed = cache.keyed_inputs(config, exporter.format_version)
    return cache.fill(
        cache.key_of(keyed),
        lambda destination: exporter(args, destination),
        keyed,
    )


__all__ = [
    "ARTIFACT_CACHE_ENV",
    "ARTIFACT_SERVE_ARGS",
    "STANDARD_HANDLING",
    "ArtifactCache",
    "CascadeSupport",
    "EngineChoice",
    "Exporter",
    "artifact_pipeline_args",
    "cascade_support",
    "is_artifact_path",
    "mach_artifact",
    "mach_worker_gap",
    "prefix_caching_turned_off",
    "select_engine",
]
