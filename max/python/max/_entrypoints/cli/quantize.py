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
from __future__ import annotations

import contextlib
import json
import logging
import re
from collections import defaultdict
from collections.abc import Collection, Generator, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from max import tree
from max.driver import (
    CPU,
    Accelerator,
    accelerator_architecture_name,
    accelerator_count,
)
from max.nn import Embedding, Module
from max.nn._weight_utils import (
    _ExternalWeight,
    name_weights,
    shard_checkpoint,
)
from max.nn.common_layers.quant_tensor import (
    MXFP4Quantizer,
    MXFP8Quantizer,
    NVFP4TensorQuantizer,
    QTensor,
)
from max.nn.quant_config import MXFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE
from max.pipelines import PIPELINE_REGISTRY
from max.pipelines.lib import (
    PipelineArgs,
    PipelineConfig,
    SupportedEncoding,
)
from max.pipelines.lib.pipeline_variants.text_generation import (
    TextGenerationPipelineInterface,
)
from max.pipelines.lib.quantization import (
    SOURCE_FORMATS,
    _check_expert_parallel_target,
    _enable_error_prints,
    _graphs_without_compile,
    _projection_hits,
    _retarget_dispatch,
    fused_quantizer_groups,
    insert_quantized_linears,
    on_the_fly_config,
    pin_fused_global_amax,
    quant_formats,
    quantizing_factory,
)
from max.pipelines.weights.checkpoint_files import (
    ShardWriter,
    _host_tensor,
    _SavedTensor,
    copy_auxiliary_files,
    write_quantization_config,
)
from max.pipelines.weights.fp4_quantization import (
    FP4Format,
    nvfp4_quantization_config,
)
from max.pipelines.weights.hf_utils import fetch_repo_file
from max.tensor import Tensor, compilation
from max.tensor.support import _session

from .quant_error_report import JSON_NAME, write_report

logger = logging.getLogger("max._entrypoints")

# Re-export for callers and tests that still import these from the CLI module.
__all__ = [
    "SOURCE_FORMATS",
    "_check_expert_parallel_target",
    "_enable_error_prints",
    "_graphs_without_compile",
    "_retarget_dispatch",
    "check_device_support",
    "checkpoint_quantization_config",
    "export_quantized_checkpoint",
    "insert_quantized_linears",
    "on_the_fly_config",
    "quant_formats",
    "quantize_pipeline",
    "quantizing_factory",
    "warn_if_unservable",
]


# Leaves each on-the-fly quantizer writes, in checkpoint order. The name is
# the safetensors suffix: ``weight`` becomes ``{path}.weight``.
_QUANTIZER_LEAVES: tuple[tuple[type[Any], tuple[str, ...]], ...] = (
    (
        NVFP4TensorQuantizer,
        ("weight", "weight_scale", "weight_scale_2", "input_scale"),
    ),
    (MXFP8Quantizer, ("weight", "weight_scale")),
    (MXFP4Quantizer, ("weight", "weight_scale")),
)


def quantized_host_tensors(
    path: str, leaves: Mapping[str, Tensor]
) -> list[tuple[str, _SavedTensor]]:
    """The quantized weight and its scale tensors, under ``path``."""
    return [
        (f"{path}.{name}", _host_tensor(tensor))
        for name, tensor in leaves.items()
    ]


#: Each format's ``quantized_layers`` entry: its modelopt algorithm name and
#: the inputs one weight scale covers. Both MX formats scale 32 inputs.
_MODULE_QUANT: dict[str, dict[str, object]] = {
    "nvfp4": {"quant_algo": "NVFP4", "group_size": NVFP4_BLOCK_SIZE},
    "mxfp8": {"quant_algo": "MXFP8", "group_size": MXFP4_BLOCK_SIZE},
    "mxfp4": {"quant_algo": "MXFP4", "group_size": MXFP4_BLOCK_SIZE},
}


def checkpoint_quantization_config(
    fmt: str, ignored: Sequence[str], quantized: Iterable[str] = ()
) -> dict[str, object]:
    """The ``quantization_config`` block written for a ``fmt`` checkpoint.

    Every format records which modules are quantized in two ways. ``ignore``
    holds globs for the modules copied unchanged, which the generic parser
    reads. ``quantized_layers`` maps each quantized module to its algorithm
    and group size, as a modelopt ``MIXED_PRECISION`` export does, for the
    architectures that read the format of each module. Both describe the same
    set of modules.

    NVFP4 and MXFP8 are flat modelopt configs with one ``quant_algo``, the
    shape of a modelopt ``config.json``. MXFP4 keeps ``quant_method``
    ``mxfp4``: every MXFP4 loader dispatches on it.

    Args:
        fmt: The format name, one of :func:`quant_formats`.
        ignored: Globs for the modules left at the source dtype.
        quantized: Checkpoint names of the quantized modules, without the
            ``.weight`` suffix.
    """
    entry = _MODULE_QUANT.get(fmt)
    if entry is None:
        raise ValueError(
            f"unknown quantization format {fmt!r}; this command can "
            f"produce {', '.join(quant_formats())}"
        )
    config: dict[str, object]
    if fmt == "nvfp4":
        config = nvfp4_quantization_config(FP4Format.NVFP4, ignored)
        config["group_size"] = entry["group_size"]
    elif fmt == "mxfp8":
        config = {
            "quant_method": "modelopt",
            "quant_algo": "MXFP8",
            "group_size": entry["group_size"],
            "ignore": list(ignored),
        }
    else:
        config = {"quant_method": "mxfp4", "ignore": list(ignored)}
    config["quantized_layers"] = {
        module: dict(entry) for module in sorted(quantized)
    }
    return config


#: Architecture prefixes each quantization format's GPU kernel supports.
#: NVFP4 runs on NVIDIA Blackwell (SM100/SM120), MXFP4 runs on AMD CDNA4
#: (gfx950), and MXFP8 runs on both.
_SUPPORTED_DEVICE_ARCHS: dict[str, tuple[str, ...]] = {
    "nvfp4": ("sm_10", "sm_12"),
    "mxfp4": ("gfx950",),
    "mxfp8": ("sm_10", "sm_12", "gfx950"),
}

_FORMAT_DEVICE_DESCRIPTION: dict[str, str] = {
    "nvfp4": "NVIDIA Blackwell GPUs (sm_10x/sm_12x)",
    "mxfp4": "AMD CDNA4 GPUs (gfx950)",
    "mxfp8": "NVIDIA Blackwell (sm_10x/sm_12x) or AMD CDNA4 (gfx950) GPUs",
}


def check_device_support(
    quantization_format: str,
    device_arch: str | None = None,
) -> None:
    """Raises when the current accelerator cannot run this format's quantizer.

    Args:
        quantization_format: One of ``nvfp4``, ``mxfp4``, or ``mxfp8``.
        device_arch: Accelerator architecture name (for example ``sm_100a`` or
            ``gfx950``). Defaults to the host's accelerator architecture, or
            raises when no accelerator is present.
    """
    prefixes = _SUPPORTED_DEVICE_ARCHS.get(quantization_format)
    if prefixes is None:
        return
    if device_arch is None:
        if accelerator_count() == 0:
            raise ValueError(
                f"Quantization format {quantization_format!r} requires a GPU "
                f"({_FORMAT_DEVICE_DESCRIPTION[quantization_format]}), but no "
                "accelerator was detected."
            )
        device_arch = accelerator_architecture_name()
    if any(device_arch.startswith(prefix) for prefix in prefixes):
        return
    raise ValueError(
        f"Quantization format {quantization_format!r} is not supported on "
        f"this device ({device_arch!r}); it requires "
        f"{_FORMAT_DEVICE_DESCRIPTION[quantization_format]}."
    )


#: The encoding serving detects for a checkpoint written in each format.
#: NVFP4 and MXFP4 both store packed FP4, which detection reports as
#: ``float4_e2m1fnx2``; MXFP8 is ``float8_e4m3fn``.
_SERVING_ENCODING: dict[str, SupportedEncoding] = {
    "nvfp4": "float4_e2m1fnx2",
    "mxfp4": "float4_e2m1fnx2",
    "mxfp8": "float8_e4m3fn",
}


def warn_if_unservable(
    arch_name: str,
    supported_encodings: Collection[SupportedEncoding],
    quantization_format: str,
) -> bool:
    """Warns when an architecture cannot serve a checkpoint in this format.

    Quantizing runs in the bf16 graph, so it succeeds for any architecture.
    Serving the exported checkpoint instead needs the architecture to list
    the checkpoint's encoding.

    Returns:
        ``True`` if a warning was logged.
    """
    encoding = _SERVING_ENCODING.get(quantization_format)
    if encoding is None or encoding in supported_encodings:
        return False
    logger.warning(
        "A %s checkpoint exported for %s will not be servable: serving it "
        "needs the %r encoding, but the architecture supports only: %s.",
        quantization_format,
        arch_name,
        encoding,
        ", ".join(sorted(supported_encodings)),
    )
    return True


def _ignore_pattern(name: str, quantized_stems: Iterable[str]) -> str | None:
    """The ignore glob for one tensor that was copied unchanged.

    A layer subtree that also holds a quantized weight keeps this tensor's
    own module, so ``mlp.gate*`` does not unquantize the experts beside it.
    A subtree with nothing quantized is ignored whole, as ``self_attn*``.
    """
    match = re.search(r"^(.*\.layers\.\d+\.)([^.]+)", name)
    if match is None:
        return None
    top = f"{match.group(1)}{match.group(2)}"
    if any(stem.startswith(f"{top}.") for stem in quantized_stems):
        return f"{name.rsplit('.', 1)[0]}*"
    return f"{top}*"


def _block_of(path: str) -> str:
    """The block that holds the linear at ``path``.

    Siblings share a block. A numeric segment after the layer index is an
    element of an expert list, and the whole list is one block.
    """
    parts = path.split(".")[:-1]
    numeric = [i for i, part in enumerate(parts) if part.isdigit()]
    return ".".join(parts[: numeric[1]] if len(numeric) > 1 else parts)


def _require_whole_blocks(
    module: Module[..., Any], targets: Iterable[str]
) -> None:
    """Rejects targets that quantize only part of a block.

    Loaders decide quantization per block, not per projection: one flag
    per layer for the MLP and for attention, and all routed experts
    together. They then build every projection in the block with the
    quantized dtype and shape, so a bf16 sibling fails to load. Linears
    are found as in ``insert_quantized_linears``, before or after its
    quantizers are inserted. An embedding is a lookup table, not a
    projection, so it is never part of a block.

    Raises:
        ValueError: If a block is partly targeted.
    """
    patterns = [re.compile(pattern) for pattern in targets]
    blocks: dict[str, dict[str, None]] = defaultdict(dict)
    for path, node in tree.nodes(module, Module, leaf=QTensor).items():
        if isinstance(node, Embedding):
            continue
        weight = (
            node if isinstance(node, QTensor) else getattr(node, "weight", None)
        )
        if isinstance(weight, QTensor) or (
            type(weight) is Tensor and weight.rank == 2
        ):
            linear = path.removesuffix(".weight")
            blocks[_block_of(linear)][linear] = None
    for block, linears in blocks.items():
        paths = list(linears)
        hits = _projection_hits(paths, patterns)
        if not hits or len(hits) == len(paths):
            continue
        names = sorted(
            {
                r"\.".join(
                    r"\d+" if part.isdigit() else re.escape(part)
                    for part in path.removeprefix(f"{block}.").split(".")
                )
                for path in paths
            }
        )
        parent = block.rsplit(".", 1)[-1]
        prefix = rf"{re.escape(parent)}\." if parent else "^"
        suggestion = f"{prefix}({'|'.join(names)})$"
        raise ValueError(
            f"{block} is built with one dtype, so quantize all of it or "
            f"none of it. Matched {hits}; left out "
            f"{[path for path in paths if path not in hits]}. Target the "
            f"whole block, for example '{suggestion}'."
        )


def _state_key(path: str) -> str:
    """The checkpoint key for a quantizer found at ``path``."""
    return path if path.endswith(".weight") else f"{path}.weight"


def _source_files(model: Any) -> dict[str, str]:
    """Maps a checkpoint tensor name to the safetensors file holding it."""
    src = Path(model.pipeline_config.model.resolved_weight_paths()[0]).parent
    index_path = src / "model.safetensors.index.json"
    if not index_path.is_file():
        return {}
    weight_map = json.loads(index_path.read_text()).get("weight_map", {})
    return weight_map if isinstance(weight_map, dict) else {}


def _write_checkpoint_metadata(
    model: Any, dest: Path, quantization_config: Mapping[str, object]
) -> None:
    """Writes ``config.json`` and the tokenizer files beside the shards.

    The files come from the model repo, which is where the pipeline read its
    config. The directory that holds the weight shards does not always hold
    them: the weights can come from another repo or subfolder, and a Hub
    cache snapshot holds only the files a process downloaded.
    """
    model_config = model.pipeline_config.model
    config_path = fetch_repo_file(
        model_config.huggingface_model_repo, "config.json"
    )
    src = (
        config_path.parent
        if config_path is not None
        else Path(model_config.resolved_weight_paths()[0]).parent
    )
    write_quantization_config(src, dest, quantization_config)
    copy_auxiliary_files(src, dest)


def _release_cached_weight(model: Any, checkpoint_name: str) -> None:
    """Drops one safetensors view from the loader cache."""
    cache = getattr(getattr(model, "weights", None), "_st_weight_map", None)
    if isinstance(cache, dict):
        cache.pop(checkpoint_name, None)


def _module_at_paths(quantizers: Mapping[str, Any]) -> Module[Any, Any]:
    """A module whose parameters sit at the same paths as ``quantizers``."""
    root: Module[Any, Any] = Module()
    for path, quantizer in quantizers.items():
        cursor = root
        parts = path.split(".")
        for part in parts[:-1]:
            child = getattr(cursor, part, None)
            if not isinstance(child, Module):
                child = Module()
                setattr(cursor, part, child)
            cursor = child
        setattr(cursor, parts[-1], quantizer)
    return root


@contextlib.contextmanager
def _place_host_quantizers(module: Module[..., Any]) -> Generator[None]:
    """Moves host-only quantizers onto a GPU for the body of the block.

    The block-scaled quantize kernel runs on a GPU. MiniMax keeps each
    routed expert on the host until ``stacked()`` places it. With no
    accelerator the weights stay where they are. The wrapped tensor is
    moved back to the host when the block ends.
    """
    placed: list[Any] = []
    gpu: Accelerator | None = None
    if accelerator_count() == 0:
        yield
        return
    for cls, _names in _QUANTIZER_LEAVES:
        for quantizer in tree.nodes(module, cls).values():
            tensor = getattr(quantizer, "_tensor", None)
            if not isinstance(tensor, Tensor) or not all(
                isinstance(device, CPU)
                for device in tensor.mapping.mesh.devices
            ):
                continue
            if gpu is None:
                gpu = Accelerator(0)
            placed.append(quantizer)
            quantizer.to(gpu)
    try:
        yield
    finally:
        for quantizer in placed:
            quantizer.to(CPU())


def _quantized_leaves(
    module: Module[..., Any],
) -> dict[str, dict[str, Tensor]]:
    """Reads the packed weight and scales of each quantizer in ``module``.

    Call it inside the export trace. No forward runs there, so the fused
    NVFP4 groups are pinned to their shared global amax before any
    quantizer is read (see :func:`pin_fused_global_amax`).
    """
    pin_fused_global_amax(module)
    exported: dict[str, dict[str, Tensor]] = {}
    for cls, names in _QUANTIZER_LEAVES:
        for path, quantizer in tree.nodes(module, cls).items():
            quantized = quantizer.quant_tensor
            exported[path] = {name: getattr(quantized, name) for name in names}
    return exported


def _materialize_quantizers(
    module: Module[..., Any],
    state_dict: Mapping[str, Any],
) -> dict[str, dict[str, Tensor]]:
    """Runs the quantizers and returns packed weights and scales.

    The generate trace's quant tensors are graph values with no host bytes,
    so this graph produces the buffers that get written.
    """
    with _place_host_quantizers(module):
        declared = tree.map(
            _ExternalWeight.like, module, leaf=Tensor, shared=True
        )
        name_weights(declared)
        registry = shard_checkpoint(declared, state_dict)

        def export_quants() -> dict[str, dict[str, Tensor]]:
            return _quantized_leaves(declared)

        # ``compile`` returns a function of input types. This graph takes none.
        # The session is the process-wide one: the weights carry their devices.
        compiled = compilation.compile(export_quants, weights=registry)()
        try:
            return compiled()
        finally:
            del compiled


def export_quantized_checkpoint(
    model: Any,
    dest: Path,
    quantization_format: str,
    error_report_dir: Path | None = None,
) -> None:
    """Writes a new sharded checkpoint from the quantizers on ``model``.

    Quantizers are grouped by the safetensors file that holds their source
    weight. Each file is quantized, written, and dropped from the loader
    cache before the next file is read. The members of a fused NVFP4 group
    share one global amax, so they are quantized together, in the batch of
    the first file that holds one of them. A member from a later file is
    written with that file. Tensors left unquantized are copied
    under their original names. Anything not on the decoder is copied from
    the source shard unchanged.

    With ``error_report_dir``, each quantizer's error dump is written there.
    """
    # Set once, before the first file compiles: clearing dumps per file would
    # delete the earlier files' dumps.
    _enable_error_prints(_session(), error_report_dir)
    module = model.nn_module
    if not isinstance(module, Module):
        raise TypeError(
            f"{type(module).__name__} is not a ModuleV3 module, so its "
            "quantizers cannot be exported"
        )
    state_dict = dict(model.final_state_dict)
    # ``found`` is what ``ready`` will be, before this file is quantized.
    found: list[tuple[str, Any, str]] = []
    for cls, _names in _QUANTIZER_LEAVES:
        for path, quantizer in tree.nodes(module, cls).items():
            state_key = _state_key(path)
            found.append((path, quantizer, state_dict[state_key].name))
    if not found:
        logger.info("No quantizers inserted, aborting export.")
        return

    files = _source_files(model)
    quantized_keys = {_state_key(path) for path, _, _ in found}
    quantized_stems = [name.removesuffix(".weight") for _, _, name in found]

    def source_file(checkpoint_name: str) -> str:
        return str(files.get(checkpoint_name, ""))

    batch_file = {path: source_file(name) for path, _, name in found}
    nvfp4_paths = [
        path
        for path, quantizer, _ in found
        if isinstance(quantizer, NVFP4TensorQuantizer)
    ]
    for group in fused_quantizer_groups(nvfp4_paths):
        first = min(batch_file[path] for path in group)
        for path in group:
            batch_file[path] = first
    groups: dict[str, list[tuple[str, Any]]] = defaultdict(list)
    for path, quantizer, _ in found:
        groups[batch_file[path]].append((path, quantizer))
    copied: dict[str, list[tuple[str, Any]]] = defaultdict(list)
    for key, value in state_dict.items():
        if key not in quantized_keys:
            copied[source_file(value.name)].append((key, value))

    src = Path(model.pipeline_config.model.resolved_weight_paths()[0]).parent
    shards = set(files.values())
    writer = ShardWriter(dest)
    ignore: set[str] = set()
    exported = 0
    # Leaves quantized in an earlier file's batch, keyed by their own file.
    deferred: dict[str, dict[str, _SavedTensor]] = defaultdict(dict)
    for filename in sorted(set(groups) | set(copied) | shards):
        batch = groups.get(filename, [])
        ready: dict[str, dict[str, Tensor]] = {}
        if batch:
            logger.info(
                "Quantizing %s (%d weights).",
                filename or "checkpoint",
                len(batch),
            )
            ready = _materialize_quantizers(
                _module_at_paths(dict(batch)), state_dict
            )
            exported += len(ready)
        saved = deferred.pop(filename, {})
        for path, leaves in ready.items():
            source = state_dict[_state_key(path)]
            checkpoint_path = source.name.removesuffix(".weight")
            own_file = source_file(source.name)
            target = saved if own_file == filename else deferred[own_file]
            for name, tensor in quantized_host_tensors(checkpoint_path, leaves):
                target[name] = tensor
            _release_cached_weight(model, source.name)
        if filename in shards:
            for name in writer.copy_except(src / filename, saved):
                _release_cached_weight(model, name)
        else:
            for name, tensor in saved.items():
                writer.add(name, tensor)
        for key, value in copied.get(filename, []):
            if value.name not in files:
                writer.add(value.name, _host_tensor(value))
            pattern = _ignore_pattern(value.name, quantized_stems)
            if pattern is not None:
                ignore.add(pattern)
            _release_cached_weight(model, value.name)
            del state_dict[key]
        del ready
    if deferred:
        raise RuntimeError(
            f"quantized weights for {sorted(deferred)} were never written"
        )
    writer.close()

    _write_checkpoint_metadata(
        model,
        dest,
        checkpoint_quantization_config(
            quantization_format, sorted(ignore), quantized_stems
        ),
    )
    logger.info("Exported %d quantized weights to %s", exported, dest)


def quantize_pipeline(
    pipeline_args: PipelineArgs,
    *,
    output: Path,
) -> None:
    """Quantizes the targeted layers and writes a quantized checkpoint.

    On-the-fly settings come from ``pipeline_args.quantization_format``
    (``nvfp4``, ``mxfp4``, or ``mxfp8``) and related fields, assembled into
    ``PipelineConfig.quant_config``. The pipeline is built with
    ``export_only`` so no generate graph is compiled. A warning is logged
    up front if the architecture could not serve the checkpoint. Targets
    that cover part of a block raise before any weight is quantized (see
    :func:`_require_whole_blocks`).
    """
    if pipeline_args.quantization_format is None:
        raise ValueError("quantize needs quantization_format")
    check_device_support(pipeline_args.quantization_format)
    pipeline_config = PipelineConfig.from_args(pipeline_args)
    quant_config = pipeline_config.quant_config
    if quant_config is None:
        raise ValueError("quantize needs a QuantConfig on the pipeline config")
    arch = PIPELINE_REGISTRY.architecture_for_config(pipeline_config)
    if arch is not None:
        warn_if_unservable(
            arch.name,
            arch.supported_encodings,
            pipeline_args.quantization_format,
        )
    pipeline_config = pipeline_config.model_copy(update={"export_only": True})
    retrieved = PIPELINE_REGISTRY.retrieve_factory(
        pipeline_config, plan_memory=False
    )
    # Export uses this same pipeline. Its constructor returns once the model
    # exists, before the KV cache and the sampler.
    pipeline = retrieved.factory()
    if not isinstance(pipeline, TextGenerationPipelineInterface):
        raise TypeError(
            f"{type(pipeline).__name__} has no pipeline model to export"
        )
    # The quantizers are in place but hold no quantized bytes until export.
    module = getattr(pipeline._pipeline_model, "nn_module", None)
    if not isinstance(module, Module):
        raise TypeError(
            f"{type(module).__name__} is not a ModuleV3 module, so its "
            "quantizers cannot be exported"
        )
    _require_whole_blocks(module, quant_config.targets)
    logger.info(
        "Exporting quantized weights to %s",
        output,
    )
    export_quantized_checkpoint(
        pipeline._pipeline_model,
        output,
        pipeline_args.quantization_format,
        error_report_dir=pipeline_args.error_report_dir,
    )
    if pipeline_args.error_report_dir is not None:
        write_report(pipeline_args.error_report_dir)
        logger.info(f"Wrote {pipeline_args.error_report_dir / JSON_NAME}")
