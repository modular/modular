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
"""Maps text-trunk weights and extracts the pinned host Engram tables.

Every dense FP8 pair retains its compact E8M0 scales, wo_a included: the
adapter never converts a byte, so the model loads the checkpoint's own
codes and Mach hands the compiled graph the checkpoint's own tensors.
Routed NVFP4 projections keep their separate per-expert input and weight
scales; routed MXFP4 projections keep their packed codes and E8M0 scales,
relabeled to the tree's ``uint8`` and ``float8_e8m0fnu``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from max.driver import Buffer, DLPackArray
from max.dtype import DType
from max.graph.type import Shape
from max.graph.weights import WeightData, Weights
from max.pipelines.lib.weight_transform import (
    Bitcast,
    Ignore,
    WeightRenaming,
    WeightRule,
)
from max.pipelines.weights import (
    read_modelopt_quantized_layers,
    resolve_hf_quant_config,
)
from transformers.configuration_utils import PretrainedConfig

from .interface import has_vision_tower
from .model_config import (
    DeepseekV41Config,
    EngramTableFormat,
    RoutedExpertFormat,
    num_dspark_stages,
    vision_config,
)

# (first, second, stacked, sharded) module-path suffixes: two projections
# that read the same activation, stacked into one leaf that runs as one
# GEMM. ``stacked`` holds ``[first; second]`` along N over one device;
# ``sharded`` marks a pair whose leaf shards along N over the mesh, where
# the interleave places each rank's slice as ``[first_r; second_r]``.
# keep in sync with `STACKED_PROJECTIONS` in interface.py
STACKED_PROJECTIONS = (
    (".attn.wq_a", ".attn.wkv", ".attn.wqa_wkv", False),
    (
        ".ffn.shared_experts.w1",
        ".ffn.shared_experts.w3",
        ".ffn.shared_experts.w13",
        True,
    ),
)
# Only this pair splits at norm widths; add an entry if a new pair does.
_STACKED_PROJECTION_NORMS = {
    STACKED_PROJECTIONS[0]: (".attn.q_norm.weight", ".attn.kv_norm.weight"),
}

# The one-byte dtypes a safetensors header may spell differently from what
# the tree declares; `_relabel` only ever relabels within this set.
_E8M0 = DType.float8_e8m0fnu

# Rename table A, the only checkpoint-name -> tree-name rename: an MXFP4
# expert's ``scale`` is its projection's ``weight_scale``.
_EXPERT_SCALE = re.compile(r"^(?P<head>.*\.ffn\.experts\.\d+\.w[123])\.scale$")

# A routed expert's packed weight, which an MXFP4 checkpoint stores as ``I8``.
_EXPERT_WEIGHT = re.compile(r"^.*\.ffn\.experts\.\d+\.w[123]\.weight$")

# The routed experts' static gate/up scalars a derived leaf reduces: the
# EP dispatch quantizes with one uniform scale per layer, the max of the
# layer's experts' ``w1`` and ``w3`` ``input_scale`` values -- both
# projections read the same dispatched activation, so either one's
# calibrated range can bind.
_EXPERT_GATE_INPUT_SCALE = re.compile(
    r"^(?P<layer>layers\.\d+)\.ffn\.experts\.\d+\.w[13]\.input_scale$"
)

_GLOBAL_INPUT_SCALE = "ffn.global_input_scale"
"""The derived leaf's suffix under the layer: ``layers.{L}.ffn.<this>``."""

# The Engram embed tables: graph inputs, never module parameters.
_ENGRAM_EMBED = re.compile(r"^layers\.\d+\.engram\.embed\.(weight|scale)$")
# Bytes per pinned Engram weight row: 256 E4M3 codes.
ENGRAM_WEIGHT_COLS = 256

# The E4M3 code of each E2M1 code (+-0, 0.5, 1, 1.5, 2, 3, 4, 6), all exact.
_E2M1_TO_E4M3 = np.array(
    [0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C]
    + [0x80, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC],
    dtype=np.uint8,
)
# A packed byte's two E4M3 codes, low nibble first in memory.
_E2M1_PAIR_TO_E4M3 = _E2M1_TO_E4M3[np.arange(256) & 0x0F].astype("<u2") | (
    _E2M1_TO_E4M3[np.arange(256) >> 4].astype("<u2") << 8
)

# Checkpoint tensors the tree does not hold, each for a stated reason; the
# skip lists account for all 2,671 of them (2,401 mtp + 259 vision + 4
# aligner + 3 image delimiters + 4 engram tables; 188,245 checkpoint
# tensors - 185,574 tree leaves). An unlisted new ``mtp.*``/``vision.*``/
# ``aligner.*`` name must fail loudly here, never silently pass.
_MTP_PREFIX = "mtp."
_VISION_PREFIXES = ("vision.", "aligner.")
_IMAGE_DELIMITERS = ("image_start", "image_end", "image_newline")


# Rows and columns covered by one e8m0 scale of an MXFP8 dense weight.
MXFP8_BLOCK_SIZE = 32


def as_uint8(data: DLPackArray) -> np.ndarray:
    """The raw bytes of a one-byte-per-element tensor (fp8, e8m0, int8)."""
    buffer = data if isinstance(data, Buffer) else Buffer.from_dlpack(data)
    return np.from_dlpack(_view_same_width(buffer, DType.uint8))


def with_dtype(array: np.ndarray, dtype: DType, name: str) -> WeightData:
    """``WeightData`` whose bytes are ``array`` reinterpreted as ``dtype``."""
    buffer = Buffer.from_numpy(np.ascontiguousarray(array))
    if dtype != DType.from_numpy(array.dtype):
        buffer = buffer.view(dtype)
    return WeightData(buffer, name, dtype, Shape(buffer.shape))


def bfloat16_to_float32(weight: WeightData, name: str) -> WeightData:
    """A bf16 weight widened to float32 (exact: bf16 is f32's top 16 bits)."""
    buffer = (
        weight.data
        if isinstance(weight.data, Buffer)
        else Buffer.from_dlpack(weight.data)
    )
    bits = np.from_dlpack(buffer.view(DType.uint16)).astype(np.uint32) << 16
    return with_dtype(bits, DType.float32, name)


_NVFP4_ALGO = "NVFP4"
_NVFP4_GROUP_SIZE = 16


@dataclass(frozen=True)
class V41QuantizationInfo:
    """The validated facts this checkpoint's ``quantization_config`` carries.

    ``nvfp4_expert_layers`` is the allow-list from ``quantized_layers``,
    not the complement of ``ignore_patterns``; both are empty for MXFP4
    experts, whose config declares neither.
    """

    routed_expert_format: RoutedExpertFormat
    nvfp4_expert_layers: frozenset[int]
    ignore_patterns: tuple[str, ...]


def resolve_quantization_info(
    huggingface_config: PretrainedConfig,
    state_dict: Mapping[str, object],
    num_hidden_layers: int,
) -> V41QuantizationInfo | None:
    """Validates and parses the checkpoint's quantization config.

    Resolves the routed experts' :class:`~.model_config.RoutedExpertFormat`.
    For NVFP4, parses the MIXED_PRECISION config with
    :func:`read_modelopt_quantized_layers` after normalizing the
    checkpoint's ``quant_method`` of ``"fp8"`` to ``"modelopt"``. For MXFP4,
    checks DeepSeek's own ``fp8`` config.

    Args:
        huggingface_config: The checkpoint's top-level Hugging Face config.
        state_dict: The checkpoint's weights; only the keys are read.
        num_hidden_layers: The trunk's layer count; every
            ``layers.{i}.ffn.experts`` must be declared NVFP4.

    Returns:
        The parsed info, or ``None`` for an unquantized checkpoint.

    Raises:
        ValueError: If ``quantization_config`` declares an algorithm,
            KV-cache format, per-expert group size, MXFP8 weight block size
            or scale format other than this checkpoint's.
    """
    hf_quant_config = resolve_hf_quant_config(huggingface_config, state_dict)
    if not hf_quant_config:
        return None
    expert_format = RoutedExpertFormat.from_quantization_config(hf_quant_config)
    if expert_format is RoutedExpertFormat.MXFP4:
        _check_mxfp4_quant_config(hf_quant_config)
        return V41QuantizationInfo(
            routed_expert_format=expert_format,
            nvfp4_expert_layers=frozenset(),
            ignore_patterns=(),
        )

    method = hf_quant_config.get("quant_method")
    if method not in (None, "modelopt", "fp8"):
        raise ValueError(
            "DeepSeek-V4.1-Flash NVFP4 expects quantization_config.quant_method "
            f"'fp8' or 'modelopt'; got {method!r}"
        )
    # Optional: hf_quant_config.json omits it; quantized_layers is checked
    # per module below.
    moe_quant_algo = hf_quant_config.get("moe_quant_algo")
    if moe_quant_algo is not None and moe_quant_algo != _NVFP4_ALGO:
        raise ValueError(
            "DeepSeek-V4.1-Flash NVFP4 expects quantization_config.moe_quant_algo "
            f"{_NVFP4_ALGO!r}; got {moe_quant_algo!r}"
        )
    block_size = hf_quant_config.get("weight_block_size")
    if block_size is not None and list(block_size) != [MXFP8_BLOCK_SIZE] * 2:
        raise ValueError(
            "DeepSeek-V4.1-Flash NVFP4 expects quantization_config."
            f"weight_block_size {[MXFP8_BLOCK_SIZE] * 2} for its MXFP8 dense "
            f"linears; got {block_size!r}"
        )

    # The shared reader requires quant_method "modelopt".
    normalized = dict(hf_quant_config, quant_method="modelopt")
    expert_modules = {
        f"layers.{i}.ffn.experts" for i in range(num_hidden_layers)
    }
    modules = read_modelopt_quantized_layers(
        normalized,
        allowed={(_NVFP4_ALGO, _NVFP4_GROUP_SIZE)},
        expected_modules=expert_modules,
        kv_cache_quant_algos=(None,),
        model_name="DeepSeek-V4.1-Flash",
    )

    ignore = hf_quant_config.get("ignore")
    if ignore is None:
        ignore = hf_quant_config.get("exclude_modules", [])

    return V41QuantizationInfo(
        routed_expert_format=expert_format,
        nvfp4_expert_layers=frozenset(
            int(module.removeprefix("layers.").removesuffix(".ffn.experts"))
            for module in modules
        ),
        ignore_patterns=tuple(str(pattern) for pattern in ignore),
    )


def _check_mxfp4_quant_config(hf_quant_config: Mapping[str, Any]) -> None:
    """Checks DeepSeek's own config for MXFP4 experts and MXFP8 linears.

    Raises:
        ValueError: If it declares a ``quant_method`` other than ``"fp8"``,
            a weight block size other than 32 x 32, or a scale format other
            than ``ue8m0``.
    """
    method = hf_quant_config.get("quant_method")
    if method not in (None, "fp8"):
        raise ValueError(
            "DeepSeek-V4.1-Flash MXFP4 experts expect quantization_config."
            f"quant_method 'fp8'; got {method!r}"
        )
    block_size = hf_quant_config.get("weight_block_size")
    if block_size is not None and list(block_size) != [MXFP8_BLOCK_SIZE] * 2:
        raise ValueError(
            "DeepSeek-V4.1-Flash MXFP4 experts expect quantization_config."
            f"weight_block_size {[MXFP8_BLOCK_SIZE] * 2}; got {block_size!r}"
        )
    scale_fmt = hf_quant_config.get("scale_fmt")
    if scale_fmt not in (None, "ue8m0"):
        raise ValueError(
            "DeepSeek-V4.1-Flash MXFP4 experts expect quantization_config."
            f"scale_fmt 'ue8m0'; got {scale_fmt!r}"
        )


def is_skipped_checkpoint_tensor(name: str) -> bool:
    """Whether the frozen tree deliberately does not hold ``name``.

    One shared predicate for every load-path filter, so the skip lists
    cannot desync.

    * ``mtp.*`` -- the DSpark drafter (2,401 tensors). The prefix
      allows every stage tensor by design: the base trunk does not wire
      the drafter, so the whole subtree is intentionally filtered.
    * ``vision.*`` (259), ``aligner.*`` (4), and the three image delimiters
      -- the vision encoder's (:func:`is_vision_tensor`), a module of its
      own. ``gate.bias_vl`` is NOT here: the router holds it whenever the
      config has ``vision_config``, and the adapter drops it with the
      config.
    * ``layers.{EG}.engram.embed.{weight,scale}`` -- the 4 host tables,
      ABI graph inputs, returned by :func:`engram_embed_tables` instead.
    """
    if name.startswith(_MTP_PREFIX) or is_vision_tensor(name):
        return True
    return _ENGRAM_EMBED.match(name) is not None


def is_vision_tensor(name: str) -> bool:
    """Returns whether ``name`` is a weight of the vision encoder.

    Its checkpoint names are the encoder module's own parameter paths, so the
    adapter passes them through unchanged.
    """
    return name.startswith(_VISION_PREFIXES) or name in _IMAGE_DELIMITERS


def to_tree_name(name: str) -> str:
    """Maps a checkpoint tensor name onto its frozen-tree path.

    The identity except rename table A (see the module docstring). Raises
    for nothing: names the tree does not hold are the caller's business
    (see :func:`is_skipped_checkpoint_tensor`).
    """
    match = _EXPERT_SCALE.match(name)
    if match is None:
        return name
    return f"{match['head']}.weight_scale"


def _as_buffer(data: DLPackArray) -> Buffer:
    """``data`` as a ``Buffer``, without copying when it already is one."""
    return data if isinstance(data, Buffer) else Buffer.from_dlpack(data)


def _view_same_width(buffer: Buffer, dtype: DType) -> Buffer:
    """Views ``buffer`` as ``dtype``, same byte width, including 0-d scalars.

    ``Buffer.view`` deduces an unspecified shape from the last axis, which a
    0-d (scalar) buffer like ``weight_scale_2``/``input_scale`` does not
    have; older drivers raise ``IndexError`` there, so the rank-0
    shape is passed through explicitly.
    """
    shape = buffer.shape if buffer.rank == 0 else None
    return buffer.view(dtype, shape)


def _relabel_e8m0(data: WeightData) -> WeightData:
    """Relabels a ``uint8`` read of an ``F8_E8M0`` tensor to ``float8_e8m0fnu``.

    A safetensors reader may yield ``uint8`` for the ``F8_E8M0`` header
    dtype (numpy has no e8m0). The relabel is a view: no byte changes, no
    value conversion (the scale bytes are consumed raw). Any other
    dtype is refused loudly -- a ``float32``/``bfloat16`` ``.scale``
    silently relabeled to e8m0 would keep its real dtype in the buffer
    while lying about it in ``WeightData.dtype``.
    """
    if data.dtype not in (DType.uint8, _E8M0):
        raise ValueError(
            f"{data.name}: F8_E8M0 scale read as {data.dtype}, expected "
            f"uint8 (or {_E8M0}); refusing to relabel"
        )
    buffer = _as_buffer(data.data)
    if data.dtype == DType.uint8:
        buffer = _view_same_width(buffer, _E8M0)
    return WeightData(buffer, data.name, _E8M0, data.shape)


def _relabel_dense_scale(name: str, data: WeightData) -> WeightData:
    """The compact E8M0 ``<proj>.scale`` leaf, dtype-relabeled only.

    No expansion here -- the per-row expansion happens in the graph after
    the TP slice -- and never a value conversion: the bytes are consumed
    raw as ``float8_e8m0fnu``.
    """
    assert name.endswith(".scale"), name
    return _relabel_e8m0(data)


# Rows covered by one E8M0 scale block of a dense MXFP8 weight. A stack's
# first part must end on a whole block so the second part's scale rows land
# on its own weight rows, and a sharded stack's per-rank boundary must not
# split one.
_SCALE_BLOCK = 32


def _check_compact_scale(weight: WeightData, scale: WeightData) -> None:
    """Check each part's compact scale; aggregate totals can hide mismatches."""
    if len(weight.shape) != 2 or len(scale.shape) != 2:
        raise ValueError(f"{weight.name}: weight and scale must be rank-2")
    rows, cols = (int(d) for d in weight.shape)
    if rows == 0:
        return
    compact = [rows // _SCALE_BLOCK, cols // _SCALE_BLOCK]
    if (
        rows % _SCALE_BLOCK
        or cols % _SCALE_BLOCK
        or [int(d) for d in scale.shape] != compact
    ):
        raise ValueError(
            f"{scale.name}: must be the compact {compact} scale over weight "
            f"[{rows}, {cols}] in whole {_SCALE_BLOCK}x{_SCALE_BLOCK} "
            f"blocks, got {list(scale.shape)}"
        )


def _check_norm_width(
    weight: WeightData, norm: WeightData | None, label: str
) -> None:
    if norm is None:
        return
    if len(norm.shape) != 1:
        raise ValueError(f"{norm.name}: norm weight must be rank-1")
    if int(weight.shape[0]) != int(norm.shape[0]):
        raise ValueError(
            f"{weight.name}: {label} rows {int(weight.shape[0])} do not "
            f"match {norm.name} width {int(norm.shape[0])}"
        )


def _row_bytes(weight: WeightData) -> np.ndarray:
    """``weight``'s bytes as ``[N, row_bytes]`` uint8, whatever its dtype."""
    buffer = _as_buffer(weight.data)
    rows = int(weight.shape[0])
    width = buffer.num_elements * buffer.element_size // rows
    return np.from_dlpack(buffer.view(DType.uint8, [rows, width]))


def concat_rows(first: WeightData, second: WeightData, name: str) -> WeightData:
    """``[first; second]`` along axis 0, bytes copied unchanged.

    Zero-byte stand-ins (shaped headers carrying no data) stack by
    name and shape alone, as they load.
    """
    dims = [[int(d) for d in w.shape] for w in (first, second)]
    if first.dtype != second.dtype or dims[0][1:] != dims[1][1:]:
        raise ValueError(
            f"{name}: cannot stack {first.name} {first.dtype} {dims[0]} "
            f"with {second.name} {second.dtype} {dims[1]}"
        )
    shape = [dims[0][0] + dims[1][0], *dims[0][1:]]
    if not dims[0][0] or not dims[1][0]:
        return WeightData(
            Buffer.from_dlpack(np.zeros((0,), np.uint8)),
            name,
            first.dtype,
            Shape(shape),
        )
    joined = np.concatenate([_row_bytes(first), _row_bytes(second)], axis=0)
    buffer = Buffer.from_numpy(joined).view(first.dtype, shape)
    return WeightData(buffer, name, first.dtype, Shape(shape))


def _slice_rows(weight: WeightData, start: int, count: int) -> WeightData:
    """Rows ``[start, start + count)`` of ``weight``, bytes copied."""
    shape = [count, *[int(d) for d in weight.shape[1:]]]
    rows = _row_bytes(weight)[start : start + count].copy()
    buffer = Buffer.from_numpy(rows).view(weight.dtype, shape)
    return WeightData(buffer, weight.name, weight.dtype, Shape(shape))


def _stack_sharded(
    first: WeightData,
    second: WeightData,
    name: str,
    n_devices: int,
) -> WeightData:
    """Stacks a sharded pair at per-rank row-block granularity.

    The stacked leaf shards along N over the mesh, and a rank's contiguous
    slice of a plain ``[first; second]`` concat would hold only one part's
    rows. Interleaving per rank instead -- ``[first_r; second_r]`` for each
    rank ``r`` -- makes every rank's slice the rows it needs, and the
    generic ``Sharded(0)`` host split loads it unchanged. Both parts carry
    equal rows per rank by construction, and the caller checks the split
    lands on whole scale blocks (which makes this leaf's row count divide
    evenly too, at 32 rows per scale row).
    """
    rows = int(first.shape[0])
    if n_devices == 1 or rows == 0:
        # One rank interleaves with itself, and a zero-byte stand-in (a
        # shaped header carrying no data) has nothing to interleave:
        # both are the plain concatenation.
        return concat_rows(first, second, name)
    if rows % n_devices:
        raise ValueError(
            f"{name}: {rows} rows do not split evenly over {n_devices}"
        )
    per_rank = rows // n_devices
    stacked: WeightData | None = None
    for r in range(n_devices):
        block = concat_rows(
            _slice_rows(first, r * per_rank, per_rank),
            _slice_rows(second, r * per_rank, per_rank),
            name,
        )
        stacked = (
            block if stacked is None else concat_rows(stacked, block, name)
        )
    assert stacked is not None
    return stacked


def stack_projections(
    state_dict: dict[str, WeightData], n_devices: int = 1
) -> None:
    """Replaces each :data:`STACKED_PROJECTIONS` pair with its stack, in place.

    ``weight`` always, ``scale`` with it: every dense FP8 projection's N is
    a multiple of the 32-row scale block, so scale block ``i`` of the second
    part lands at block ``N1 / 32 + i``, as its rows do. Nothing here
    changes a byte of either part -- the stack is the parts' own rows, so
    every output column keeps its separate-launch value. A ``sharded`` pair
    interleaves its parts per rank (:func:`_stack_sharded`) so each rank's
    contiguous slice holds both of its halves; ``n_devices`` is the TP
    degree the leaf shards over.

    A pair arrives as its parts or already stacked, never a mix: a prefix
    that carries any of the pair's four leaves must carry all of them (a
    half pair would otherwise boot a silently half-stacked projection --
    the parts are gone from the folded tree, so nothing downstream could
    catch it), parts beside their own stacked leaf are refused rather than
    resolved by overwriting one side with the other, and a stacked leaf
    with no parts passes through untouched (a pre-stacked checkpoint).
    """
    for first, second, stacked, sharded in STACKED_PROJECTIONS:
        first_norm, second_norm = _STACKED_PROJECTION_NORMS.get(
            (first, second, stacked, sharded), (None, None)
        )
        leaves = tuple(
            f"{side}.{part}"
            for side in (first, second)
            for part in ("weight", "scale")
        )
        prefixes = sorted(
            {
                name[: -len(leaf)]
                for leaf in leaves
                for name in state_dict
                if name.endswith(leaf)
            }
        )
        for prefix in prefixes:
            present = {
                leaf for leaf in leaves if f"{prefix}{leaf}" in state_dict
            }
            missing = set(leaves) - present
            if missing:
                raise ValueError(
                    f"{prefix}{first} and {prefix}{second} must both be "
                    f"present (missing {', '.join(sorted(missing))})"
                )
            n_first = int(state_dict[f"{prefix}{first}.weight"].shape[0])
            if sharded and n_first != int(
                state_dict[f"{prefix}{second}.weight"].shape[0]
            ):
                # The interleave slices both parts at one per-rank row
                # count; unequal parts would clamp or drop rows and build a
                # wrong-shaped stack (numpy slicing does not raise).
                raise ValueError(
                    f"{prefix}{first}.weight and {prefix}{second}.weight "
                    f"must carry equal rows to interleave per rank over "
                    f"{n_devices}"
                )
            for side in (first, second):
                _check_compact_scale(
                    state_dict[f"{prefix}{side}.weight"],
                    state_dict[f"{prefix}{side}.scale"],
                )
            for side, norm_suffix, label in (
                (first, first_norm, first.rsplit(".", 1)[-1]),
                (second, second_norm, second.rsplit(".", 1)[-1]),
            ):
                norm = (
                    state_dict.get(f"{prefix}{norm_suffix}")
                    if norm_suffix is not None
                    else None
                )
                _check_norm_width(
                    state_dict[f"{prefix}{side}.weight"], norm, label
                )
            for part in ("weight", "scale"):
                a = f"{prefix}{first}.{part}"
                b = f"{prefix}{second}.{part}"
                out = f"{prefix}{stacked}.{part}"
                if out in state_dict:
                    raise ValueError(
                        f"{a} and {b} stack onto {out}, which the "
                        "checkpoint also supplies: a pair arrives as its "
                        "parts or already stacked, never both"
                    )
                if part == "scale" and n_first % _SCALE_BLOCK:
                    # The second part's scale rows would land on the wrong
                    # weight rows.
                    raise ValueError(
                        f"{a}: {n_first} rows are not whole "
                        f"{_SCALE_BLOCK}-row scale blocks"
                    )
                if sharded and n_first % (n_devices * _SCALE_BLOCK):
                    # A rank boundary would split a scale block of the
                    # first part, and the in-graph per-rank gate/up split
                    # would land mid-block.
                    raise ValueError(
                        f"{a}: {n_first} rows do not shard into whole "
                        f"{_SCALE_BLOCK}-row scale blocks per rank over "
                        f"{n_devices}"
                    )
                pair = (state_dict.pop(a), state_dict.pop(b))
                state_dict[out] = (
                    concat_rows(pair[0], pair[1], out)
                    if not sharded
                    else _stack_sharded(pair[0], pair[1], out, n_devices)
                )


def _max_input_scale(parts: list[WeightData], name: str) -> WeightData:
    """The uniform dispatch scale of one MoE layer, as a ``[1]`` f32 leaf.

    The value is the max of ``parts`` (the layer's experts' static
    ``w1``/``w3`` ``input_scale`` scalars), reusing the winning scalar's
    own bytes so the derived leaf is bit-identical to the in-graph max
    the EP forward used to compute. A zero-byte part marks a shape-only
    stand-in, which carries no values to reduce; the leaf then stands in
    the same way (``concat_rows``'s rule).

    Raises:
        ValueError: If a part is not a one-value float32 scalar (real
            parts) or the stand-ins disagree with real ones.
    """
    values: list[WeightData] = []
    stand_ins = sum(
        1 for part in parts if _as_buffer(part.data).num_elements == 0
    )
    if stand_ins:
        if stand_ins != len(parts):
            raise ValueError(
                f"{name}: zero-byte scale stand-ins beside real ones"
            )
        # A shapes-only dict carries no data; the leaf stands in the
        # same way (``concat_rows``'s rule for zero-byte parts).
        return WeightData(
            Buffer.from_dlpack(np.zeros((0,), np.uint8)),
            name,
            DType.float32,
            Shape([1]),
        )
    for part in parts:
        buffer = _as_buffer(part.data)
        if part.dtype != DType.float32 or buffer.num_elements != 1:
            raise ValueError(
                f"{part.name}: the NVFP4 global scale reduces one-value "
                f"float32 scalars, got {part.dtype} "
                f"{[int(d) for d in part.shape]}"
            )
        values.append(part)
    if not values:
        raise ValueError(f"{name}: no expert scales to reduce")
    best = max(
        values,
        key=lambda part: float(
            np.from_dlpack(_as_buffer(part.data).view(DType.float32, [1]))[0]
        ),
    )
    # Own bytes: the part's buffer is a view into the checkpoint mapping.
    array = np.array(
        np.from_dlpack(_as_buffer(best.data).view(DType.float32, [1]))
    )
    return WeightData(Buffer.from_numpy(array), name, DType.float32, Shape([1]))


def derive_global_input_scales(
    state_dict: dict[str, WeightData],
) -> None:
    """Materializes each MoE layer's uniform NVFP4 dispatch scale, in place.

    The EP dispatch quantizes every rank's activations with one global
    scale per layer -- the max of the layer's experts' static ``w1`` and
    ``w3`` ``input_scale`` values (both projections read the same
    dispatched activation, so either's calibrated range can bind), the
    exact reduction the
    EP forward ran in-graph as a cross-device scalar hub (whose
    per-step gather/scatter lowered to ``mgp.device_wait`` pairs). The
    graph now reads the derived leaf, replicated at load; the per-expert
    scales it reduces stay in the dict untouched, so every consumer of
    the originals is unchanged.

    A layer is derived only when the checkpoint supplies at least one of
    its expert gate scales (a full checkpoint supplies all of them); the
    reduction over what is present is exact for the full checkpoint and
    deterministic for partial fixtures.
    """
    per_layer: dict[str, list[WeightData]] = {}
    for name, data in sorted(state_dict.items()):
        match = _EXPERT_GATE_INPUT_SCALE.match(name)
        if match is not None:
            per_layer.setdefault(match["layer"], []).append(data)
    for layer, parts in per_layer.items():
        state_dict[f"{layer}.{_GLOBAL_INPUT_SCALE}"] = _max_input_scale(
            parts, f"{layer}.{_GLOBAL_INPUT_SCALE}"
        )


# The expert gate/up scalar whose value the fused kernel shares: an EP
# checkpoint must calibrate ``w1`` and ``w3`` alike, because the fused
# gate/up weight keeps one ``weight_scale_2`` for both halves.
_EXPERT_GATE_UP_SCALE_2 = re.compile(
    r"^(?P<path>.*\.ffn\.experts\.(?P<expert>\d+))\.w(?P<proj>[13])"
    r"\.weight_scale_2$"
)


def _f32_scalar(data: WeightData) -> float:
    """The value of a one-element float32 scalar leaf."""
    buffer = _as_buffer(data.data)
    if data.dtype != DType.float32 or buffer.num_elements != 1:
        raise ValueError(
            f"{data.name}: expected a one-value float32 scalar, got "
            f"{data.dtype} {[int(d) for d in data.shape]}"
        )
    return float(np.from_dlpack(buffer.view(DType.float32, [1]))[0])


def check_expert_gate_up_scale_pairs(
    state_dict: Mapping[str, WeightData],
) -> None:
    """Refuses a checkpoint whose expert gate/up scalar scales disagree.

    The EP forward fuses each expert's ``w1``/``w3`` into one grouped
    kernel, and the NVFP4 concat keeps the first tensor's
    ``weight_scale_2`` for both halves; a checkpoint calibrating the two
    projections apart would silently mis-scale the up half (the trunk's
    tensor-parallel path keeps them separate and stays exact). The check
    runs
    only under expert parallelism, where the fusion's assumption is
    load-bearing; it reads checkpoint names, before rename table A.

    Raises:
        ValueError: If any expert's ``w1`` and ``w3`` carry a different
            ``weight_scale_2``, or one arrives without the other.
    """
    per_expert: dict[str, dict[str, WeightData]] = {}
    for name, data in sorted(state_dict.items()):
        match = _EXPERT_GATE_UP_SCALE_2.match(name)
        if match is not None:
            per_expert.setdefault(match["path"], {})[match["proj"]] = data
    for path, projections in sorted(per_expert.items()):
        missing = {"1", "3"} - projections.keys()
        if missing:
            raise ValueError(
                f"{path}: the expert's w1 and w3 must both carry "
                f"weight_scale_2 (missing w{min(missing)})"
            )
        w1, w3 = projections["1"], projections["3"]
        if _f32_scalar(w1) != _f32_scalar(w3):
            raise ValueError(
                f"{path}: w1 and w3 weight_scale_2 disagree "
                f"({_f32_scalar(w1)} vs {_f32_scalar(w3)}); the "
                "expert-parallel forward fuses the two projections with "
                "one shared scalar scale, so a checkpoint that calibrates "
                "them apart cannot serve under --ep-size. Serve with "
                "--ep-size 1 instead: the tensor-parallel path runs the "
                "projections separately and stays exact."
            )


class AdapterResult(dict[str, WeightData]):
    """Module weights with the host Engram tables kept alongside them."""

    def __init__(
        self,
        state_dict: dict[str, WeightData],
        engram_tables: list[EngramTable],
    ) -> None:
        super().__init__(state_dict)
        self.engram_tables = engram_tables

    @property
    def state_dict(self) -> dict[str, WeightData]:
        """The state dict the result carries."""
        return self


def unpack_e2m1_to_e4m3(packed: np.ndarray, out: np.ndarray) -> None:
    """Writes packed E2M1 pairs into ``out`` as E4M3 codes, low nibble first.

    Args:
        packed: uint8 ``[..., K / 2]``, two E2M1 codes per byte.
        out: uint8 ``[..., K]``, contiguous along its last axis.
    """
    # Every byte indexes the table, and "clip" writes ``out`` unbuffered.
    np.take(_E2M1_PAIR_TO_E4M3, packed, out=out.view("<u2"), mode="clip")


@dataclass(frozen=True)
class EngramTable:
    """One Engram embed table, as zero-copy views for the loader.

    ``weight_codes``/``scale_codes`` alias the checkpoint's own mapping
    (``float8_e4m3fn`` [rows, 256] / ``float8_e8m0fnu`` [rows, 8], viewed
    as uint8 bytes; widening either would materialize ~12.3 GB per
    table). An MXFP4 checkpoint packs the weight codes as E2M1 pairs,
    uint8 [rows, 128] (:attr:`packed`), which the loader unpacks to E4M3
    as it pins them. The loader copies them into its pinned allocation and
    then drops the table: at production size a held copy is ~98 GB of host
    RAM. ``layer`` is the tree layer id that owns it, so the loader can
    name the ABI inputs by ordinal.
    """

    layer: int
    rows: int
    weight_codes: np.ndarray
    scale_codes: np.ndarray

    @property
    def packed(self) -> bool:
        """Whether ``weight_codes`` are E2M1 pairs, half the pinned width."""
        return self.weight_codes.shape[-1] != ENGRAM_WEIGHT_COLS

    def table_names(self, ordinal: int) -> tuple[str, str]:
        """The ABI graph-input names this table feeds.

        :func:`.interface.extra_inputs` declares
        ``engram_table_{ordinal}_{weight,scale}``.
        """
        return (
            f"engram_table_{ordinal}_weight",
            f"engram_table_{ordinal}_scale",
        )


def _engram_tables(
    state_dict: Mapping[str, WeightData], engram_layer_ids: tuple[int, ...]
) -> list[EngramTable]:
    """Extracts the Engram embed tables from ``state_dict`` as views.

    Zero-copy uint8 views of the checkpoint mapping, never widened and
    never read into Python memory, and the tensors are dropped from the
    returned weight dict because the tables are graph inputs. Dummy
    loads must never random-fill these: a loader that has no table
    simply passes nothing, and this function rejects the missing or
    incomplete table; the model's bind validation checks the rows and
    columns the tables carry against the ABI.
    """
    tables: list[EngramTable] = []
    by_layer: dict[int, tuple[np.ndarray | None, np.ndarray | None, int]] = {}
    for name, data in state_dict.items():
        match = _ENGRAM_EMBED.match(name)
        if match is None:
            continue
        layer = int(name.split(".")[1])
        codes = as_uint8(data.data)
        weight, scale, rows = by_layer.get(layer, (None, None, 0))
        if match[1] == "weight":
            # FP8 codes, or uint8 MXFP4 pairs at half their width.
            if codes.ndim != 2 or (
                codes.shape[1] != ENGRAM_WEIGHT_COLS
                and (
                    data.dtype != DType.uint8
                    or 2 * codes.shape[1] != ENGRAM_WEIGHT_COLS
                )
            ):
                raise ValueError(
                    f"{name}: expected [rows, {ENGRAM_WEIGHT_COLS}] E4M3 "
                    f"codes or uint8 [rows, {ENGRAM_WEIGHT_COLS // 2}] "
                    f"MXFP4 pairs; got {data.dtype} {list(codes.shape)}"
                )
            weight = codes
            rows = int(data.shape[0])
        else:
            scale = codes
        by_layer[layer] = (weight, scale, rows)
    for layer in engram_layer_ids:
        if layer not in by_layer:
            raise ValueError(
                f"layers.{layer}.engram.embed: missing from the checkpoint"
            )
        weight, scale, rows = by_layer[layer]
        if weight is None or scale is None:
            raise ValueError(f"layers.{layer}.engram.embed: incomplete table")
        tables.append(EngramTable(layer, rows, weight, scale))
    return tables


def engram_embed_tables(
    weights: Weights, engram_layer_ids: Sequence[int]
) -> list[EngramTable]:
    """Reads only the checkpoint's Engram embed tables, as zero-copy views.

    For a loader that binds the tables apart from the module's weights.
    """
    return _engram_tables(
        {
            name: value.data()
            for name, value in weights.items()
            if _ENGRAM_EMBED.match(name) is not None
        },
        tuple(engram_layer_ids),
    )


def convert_weight_data(
    state_dict: Mapping[str, WeightData],
    *,
    has_vision: bool = True,
    engram_layer_ids: tuple[int, ...] = (),
    n_devices: int = 1,
) -> AdapterResult:
    """Applies the frozen representation rules to loaded ``WeightData``.

    The transform list, as data:

    1. Rename table A on every MXFP4 expert scale (the only rename).
    2. Dtype relabel ``uint8`` -> ``float8_e8m0fnu`` on ``F8_E8M0`` scale
       leaves (dense ``.scale`` and the expert ``.weight_scale`` never
       needs it -- the expert scale is ``F8_E4M3``, one byte either way).
    3. Drop ``gate.bias_vl`` when the config has no ``vision_config``;
       every other gate tensor stays required.
    4. Extract the Engram embed tables into :class:`EngramTable` views.
    5. Derive each MoE layer's uniform NVFP4 dispatch scale
       (:func:`derive_global_input_scales`) -- the max of the layer's
       experts' static ``w1``/``w3`` ``input_scale`` values, a new tree
       leaf the EP dispatch reads instead of reducing it in-graph.
    6. Stack the :data:`STACKED_PROJECTIONS` pairs into their one-GEMM
       leaves, trunk tensors only.

    Nothing else changes a byte: no dense scale expansion, no norm
    upcast, no head upcast; ``wo_a`` keeps its checkpoint E4M3 codes
    and compact E8M0 scales like every other dense FP8 pair, so the
    graph runs the MXFP8 projection on the checkpoint's own bytes.

    Args:
        state_dict: The checkpoint's weights, keyed by checkpoint tensor
            name, allow-list entries already filtered by the caller (or
            not: they are skipped here either way).
        has_vision: Whether the config carries ``vision_config``; when it
            does not, ``gate.bias_vl`` is dropped from the output (the
            tree declares no such leaf).
        engram_layer_ids: The tree layers that own an Engram module; the
            embed tables of exactly these layers are extracted, in order.
        n_devices: The TP degree the sharded stacked pairs interleave at;
            the pipeline entry point reads it off the pipeline config's
            ``device_specs``.

    Raises:
        ValueError: If an Engram layer's table is missing or incomplete,
            if two checkpoint tensors rename onto one tree leaf (an
            adapter rule bug -- never a checkpoint property: the frozen
            map is injective), if a derived global scale reduces anything
            but one-value float32 scalars, or if a stacked pair arrives
            incomplete, beside its own stacked leaf, or off a whole
            32-row scale-block or per-rank boundary, or if an attention
            projection's rows disagree with its norm width.
    """
    if engram_layer_ids:
        tables = _engram_tables(state_dict, engram_layer_ids)
    else:
        tables = []
    out = _rename_checkpoint(state_dict, has_vision=has_vision)
    derive_global_input_scales(out)
    stack_projections(out, n_devices)
    return AdapterResult(out, tables)


def _rename_checkpoint(
    state_dict: Mapping[str, WeightData], *, has_vision: bool
) -> dict[str, WeightData]:
    """Maps each checkpoint tensor onto its tree leaf.

    Each tensor is renamed, relabeled or dropped onto its leaf, before any
    derived or stacked leaf materializes. The stage Mach's Rust adapter mirrors
    this (``WeightLoader::adapt``) and the weight-contract record covers it.
    """
    out: dict[str, WeightData] = {}
    for name in sorted(state_dict):
        if is_skipped_checkpoint_tensor(name):
            continue
        data = state_dict[name]
        if not has_vision and name.endswith(".ffn.gate.bias_vl"):
            continue
        tree_name = to_tree_name(name)
        if tree_name in out:
            raise ValueError(
                f"{name} renames onto {tree_name}, already fed by an "
                "earlier tensor: the checkpoint-to-tree map must be "
                "injective"
            )
        if name.endswith(".scale") and not name.endswith("weight_scale"):
            # The ``.scale`` leaves are E8M0: the dense FP8 compact scales
            # (``wo_a``'s included) and the MXFP4 experts' -- relabel only.
            data = _relabel_dense_scale(name, data)
        elif data.dtype == DType.int8 and _EXPERT_WEIGHT.match(tree_name):
            # MXFP4 experts store their packed E2M1 pairs as ``I8``; the
            # bytes are the tree's ``uint8`` codes.
            data = WeightData(
                _view_same_width(_as_buffer(data.data), DType.uint8),
                data.name,
                DType.uint8,
                data.shape,
            )
        out[tree_name] = data
    return out


def convert_safetensor_state_dict(
    state_dict: dict[str, Weights],
    huggingface_config: object,
    pipeline_config: Any | None = None,
    **unused_kwargs: object,
) -> AdapterResult:
    """The pipeline-facing entry point: the adapter's full result.

    Validates the checkpoint's quantization config up front (a loud
    failure before any tensor is converted rather than a silent
    misroute: ``quantized_layers``, never the ``ignore`` complement).
    Allow-listed tensors are dropped **before** ``.data()``: reading a
    skipped tensor would materialize it into host RAM (an unsupported
    header dtype on a tensor the tree never holds must not fail the
    load), so only the names the tree actually holds are read -- plus
    the Engram embeds, the one deliberate allow-listed fetch (they are
    this loader's own tables, not tree weights, and the adapter keeps
    only zero-copy views of them).

    With a vision tower (:func:`~.interface.has_vision_tower`) the routers
    keep ``gate.bias_vl``, which the leaf contract declares for such a
    checkpoint. The vision encoder's tensors pass through under their
    checkpoint names, which the encoder module declares, only when the
    deployment builds the encoder (:func:`~.model_config.vision_config`); the
    trunk declares none of them. Without ``pipeline_config`` the encoder
    follows the tower.

    Returns :class:`AdapterResult`: ``state_dict`` feeds the module's
    parameter tree, and ``engram_tables`` -- the Engram embed tables as
    zero-copy uint8 views, in ``engram_layer_ids`` order -- feed the ABI
    graph inputs ``engram_table_{ordinal}_{weight,scale}``: the pipeline
    model binds them as pinned static inputs
    (``_bind_engram_static_inputs``), named by
    :func:`.interface.extra_input_names`; the tables never enter the
    module weight dict. The interleave degree for the sharded stacked
    pairs reads off ``pipeline_config`` (the pipeline model builds one
    mesh over all its devices), so the interleave matches the mesh the
    module shards over -- except under data parallelism, where the
    stacked pairs stay whole per rank and the parts concat plainly.

    Raises:
        ValueError: Under expert parallelism (``ep_size > 1``), if any
            expert's ``w1`` and ``w3`` ``weight_scale_2`` disagree
            (:func:`check_expert_gate_up_scale_pairs`); if an Engram
            table is stored in another format than ``quantization_config``
            declares (:class:`.model_config.EngramTableFormat`); and
            everything :func:`convert_weight_data` raises.
    """
    text = DeepseekV41Config.get_text_config(huggingface_config)
    resolve_quantization_info(
        huggingface_config,
        state_dict,
        int(text.num_hidden_layers),
    )
    table_format = EngramTableFormat.of(huggingface_config)
    has_vision = has_vision_tower(huggingface_config)
    builds_encoder = has_vision and (
        pipeline_config is None or vision_config(pipeline_config) is not None
    )
    engram_layer_ids = tuple(
        int(layer) for layer in getattr(text, "engram_layer_ids", ())
    )
    if pipeline_config is None:
        n_devices = 1
        ep_size = 1
    else:
        n_devices = len(pipeline_config.model.device_specs)
        if pipeline_config.model.data_parallel_degree > 1:
            # Under data parallelism the stacked pairs stay whole on
            # every rank (``StackedSharedExpert`` skips the shard), so
            # the parts concat plainly: the per-rank interleave is the
            # TP layout the module's half-split pairs with.
            n_devices = 1
        ep_size = pipeline_config.runtime.ep_size
    loaded = {
        name: value.data()
        for name, value in sorted(state_dict.items())
        if (
            not is_skipped_checkpoint_tensor(name)
            # The Engram embeds are allow-listed but still read: the
            # one deliberate allow-listed read (they are the loader's
            # tables -- dropped from the dict, not from the load).
            or _ENGRAM_EMBED.match(name) is not None
        )
        and (has_vision or not name.endswith(".ffn.gate.bias_vl"))
    }
    if ep_size > 1:
        check_expert_gate_up_scale_pairs(loaded)
    result = convert_weight_data(
        loaded,
        has_vision=has_vision,
        engram_layer_ids=engram_layer_ids,
        n_devices=n_devices,
    )
    # The memory planner sizes the tables from the declared format.
    for table in result.engram_tables:
        if table.packed != (table_format is EngramTableFormat.MXFP4):
            raise ValueError(
                f"layers.{table.layer}.engram.embed.weight is "
                f"{list(table.weight_codes.shape)}, but quantization_config "
                f"declares {table_format.value} Engram tables"
            )
    if builds_encoder:
        result.update(
            (name, value.data())
            for name, value in sorted(state_dict.items())
            if is_vision_tensor(name)
        )
    return result


# --------------------------------------------------------------------------- #
# The DSpark drafter's weights (mtp.* -> the drafter's parameter tree)
# --------------------------------------------------------------------------- #

# The trunk's allow-list skips ``mtp.*`` because the trunk tree never holds
# them; the drafter tree this section maps is their consumer. Names, dtypes
# and shapes follow the checkpoint (2,401 mtp tensors, 27 patterns).
DSPARK_CHECKPOINT_PREFIX = _MTP_PREFIX
DSPARK_MODULE_PREFIX = "dspark"
"""The model attribute holding the drafter, so the prefix of its names."""

_DSPARK_STAGE_TENSOR = re.compile(r"^mtp\.(?P<stage>\d+)\.(?P<rest>.+)$")
_DSPARK_EXPERT_TENSOR = re.compile(
    r"^(?P<stage>mtp\.\d+)\.ffn\.experts\.(?P<expert>\d+)\."
    r"w(?P<proj>[123])\.(?P<kind>weight|scale)$"
)


def _stack_dspark_experts(
    state_dict: Mapping[str, WeightData], prefix: str
) -> dict[str, WeightData]:
    """Stacks one stage's per-expert MXFP4 tensors for the grouped kernels.

    ``_PackedExpertWeights`` reads ``[E, N, K/2]`` uint8 weights and
    ``[E, N, K/32]`` e8m0 scales stacked by expert id -- exactly this
    stacking, with ``gate_up_proj`` holding ``w1``'s rows ahead of
    ``w3``'s (the SwiGLU's gate is ``w1``'s output).

    Args:
        state_dict: The stage's whole ``mtp.*`` mapping.
        prefix: ``mtp.{stage}.ffn.experts``.

    Returns:
        ``gate_up_proj.weight/.weight_scale`` and ``down_proj.weight/
        .weight_scale`` keyed by their tree-relative names.

    Raises:
        ValueError: If expert ids are not dense ``0..E-1`` or an expert is
            missing one of its six tensors.
    """
    experts: dict[int, dict[str, str]] = {}
    for name in state_dict:
        match = _DSPARK_EXPERT_TENSOR.match(name)
        if match is None or f"{match['stage']}.ffn.experts" != prefix:
            continue
        experts.setdefault(int(match["expert"]), {})[
            f"w{match['proj']}.{match['kind']}"
        ] = name
    ids = sorted(experts)
    if not ids or ids != list(range(len(ids))):
        raise ValueError(f"{prefix}: expert ids are not dense: {ids}")

    parts: list[dict[str, np.ndarray]] = []
    for e in ids:
        held = experts[e]
        expected = {
            f"w{proj}.{kind}"
            for proj in (1, 2, 3)
            for kind in ("weight", "scale")
        }
        if set(held) != expected:
            raise ValueError(
                f"{prefix}.{e}: expected {sorted(expected)}, got {sorted(held)}"
            )
        parts.append(
            {key: as_uint8(state_dict[name].data) for key, name in held.items()}
        )
    return {
        "gate_up_proj.weight": with_dtype(
            np.stack(
                [
                    np.concatenate(
                        [part["w1.weight"], part["w3.weight"]], axis=0
                    )
                    for part in parts
                ]
            ),
            DType.uint8,
            f"{DSPARK_MODULE_PREFIX}.{prefix}.gate_up_proj.weight",
        ),
        "gate_up_proj.weight_scale": with_dtype(
            np.stack(
                [
                    np.concatenate([part["w1.scale"], part["w3.scale"]], axis=0)
                    for part in parts
                ]
            ),
            DType.float8_e8m0fnu,
            f"{DSPARK_MODULE_PREFIX}.{prefix}.gate_up_proj.weight_scale",
        ),
        "down_proj.weight": with_dtype(
            np.stack([part["w2.weight"] for part in parts]),
            DType.uint8,
            f"{DSPARK_MODULE_PREFIX}.{prefix}.down_proj.weight",
        ),
        "down_proj.weight_scale": with_dtype(
            np.stack([part["w2.scale"] for part in parts]),
            DType.float8_e8m0fnu,
            f"{DSPARK_MODULE_PREFIX}.{prefix}.down_proj.weight_scale",
        ),
    }


def rewire_dspark_state_dict(
    state_dict: Mapping[str, WeightData],
    *,
    last_stage: int,
    load_confidence_head: bool = False,
) -> dict[str, WeightData]:
    """Maps ``mtp.{i}.*`` tensors onto the DSpark drafter's parameter tree.

    The drafter's tree keeps the trunk's shapes (no shared-expert
    ``gate_up`` fusion), so the mapping is renames plus three real
    transforms: ``wq_a`` and ``wkv`` stack into the one ``wqa_wkv``
    projection the trunk's attention runs, the per-expert MXFP4
    tensors are stacked into the grouped kernels' packed layout, and the
    compact e8m0 scales the tree keeps are relabeled to
    ``float8_e8m0fnu``. Every attention projection keeps the checkpoint's
    e4m3 codes and compact scales, as the trunk's do. ``gate.bias_vl``
    drops (the drafter routes text only); the confidence head's
    projection drops by default -- the reference never runs adaptive
    verification -- and ``load_confidence_head`` loads and
    widens it instead, where a missing tensor fails loud rather than
    silently skipping the head.

    Args:
        state_dict: Only ``mtp.*`` tensors, as loaded from the checkpoint.
        last_stage: The last stage's index (``num_dspark_layers - 1``).
        load_confidence_head: Load ``confidence_head.proj.weight`` widened
            to float32 (the module holds it that way) instead of dropping.

    Returns:
        The drafter's weights keyed by tree path under ``dspark.``.

    Raises:
        ValueError: On a tensor outside ``mtp.{i}.*``, a missing partner
            (a projection without its scale, a hoisted tensor under
            the wrong stage), mismatched projection and norm widths,
            non-dense expert ids, a requested-but-missing confidence head,
            or any input name the mapping does not consume.
    """
    stages: set[int] = set()
    for name in state_dict:
        match = _DSPARK_STAGE_TENSOR.match(name)
        if match is None:
            raise ValueError(f"{name}: not a DSpark stage (mtp.*) tensor")
        stages.add(int(match["stage"]))

    out: dict[str, WeightData] = {}
    consumed: set[str] = set()

    def take(name: str) -> WeightData:
        if name not in state_dict:
            raise ValueError(f"{name}: missing from the DSpark stages")
        consumed.add(name)
        return state_dict[name]

    def put(name: str, data: WeightData) -> None:
        if name in out:
            raise ValueError(f"{name}: produced twice")
        out[name] = data

    def keep_scale(prefix: str, target: str) -> None:
        put(target, _relabel_e8m0(take(prefix)))

    d = DSPARK_MODULE_PREFIX
    for stage in sorted(stages):
        s, p = f"{d}.stages.{stage}", f"mtp.{stage}"
        put(f"{s}.attn.attn_sink", take(f"{p}.attn.attn_sink"))
        q_norm = take(f"{p}.attn.q_norm.weight")
        kv_norm = take(f"{p}.attn.kv_norm.weight")
        put(f"{s}.attn.q_norm.weight", q_norm)
        put(f"{s}.attn.kv_norm.weight", kv_norm)
        stacked = f"{s}.attn.wqa_wkv"
        wq_a = take(f"{p}.attn.wq_a.weight")
        wq_a_scale = take(f"{p}.attn.wq_a.scale")
        wkv = take(f"{p}.attn.wkv.weight")
        wkv_scale = take(f"{p}.attn.wkv.scale")
        _check_compact_scale(wq_a, wq_a_scale)
        _check_compact_scale(wkv, wkv_scale)
        _check_norm_width(wq_a, q_norm, "wq_a")
        _check_norm_width(wkv, kv_norm, "wkv")
        put(
            f"{stacked}.weight",
            concat_rows(wq_a, wkv, f"{stacked}.weight"),
        )
        put(
            f"{stacked}.scale",
            concat_rows(
                _relabel_e8m0(wq_a_scale),
                _relabel_e8m0(wkv_scale),
                f"{stacked}.scale",
            ),
        )
        for proj in ("wq_b", "wo_a", "wo_b"):
            put(f"{s}.attn.{proj}.weight", take(f"{p}.attn.{proj}.weight"))
            keep_scale(f"{p}.attn.{proj}.scale", f"{s}.attn.{proj}.scale")
        put(f"{s}.attn_norm.weight", take(f"{p}.attn_norm.weight"))
        put(f"{s}.ffn_norm.weight", take(f"{p}.ffn_norm.weight"))
        for site in ("attn", "ffn"):
            for leaf in ("fn", "base", "scale"):
                put(f"{s}.hc_{site}_{leaf}", take(f"{p}.hc_{site}_{leaf}"))
        put(f"{s}.ffn.gate.weight", take(f"{p}.ffn.gate.weight"))
        put(f"{s}.ffn.gate.bias", take(f"{p}.ffn.gate.bias"))
        if f"{p}.ffn.gate.bias_vl" in state_dict:
            consumed.add(f"{p}.ffn.gate.bias_vl")
        for proj in ("w1", "w2", "w3"):
            put(
                f"{s}.ffn.shared_experts.{proj}.weight",
                take(f"{p}.ffn.shared_experts.{proj}.weight"),
            )
            keep_scale(
                f"{p}.ffn.shared_experts.{proj}.scale",
                f"{s}.ffn.shared_experts.{proj}.scale",
            )
        for name, data in _stack_dspark_experts(
            state_dict, f"{p}.ffn.experts"
        ).items():
            put(f"{s}.ffn.experts.{name}", data)
        for name in state_dict:
            match = _DSPARK_EXPERT_TENSOR.match(name)
            if match is not None and match["stage"] == p:
                consumed.add(name)

    put(f"{d}.main_proj.weight", take("mtp.0.main_proj.weight"))
    keep_scale("mtp.0.main_proj.scale", f"{d}.main_proj.scale")
    put(f"{d}.main_norm.weight", take("mtp.0.main_norm.weight"))
    put(f"{d}.norm.weight", take(f"mtp.{last_stage}.norm.weight"))
    put(
        f"{d}.markov_head.embed.weight",
        take(f"mtp.{last_stage}.markov_head.embed.weight"),
    )
    put(
        f"{d}.markov_head.head.weight",
        take(f"mtp.{last_stage}.markov_head.head.weight"),
    )
    confidence = f"mtp.{last_stage}.confidence_head.proj.weight"
    if load_confidence_head:
        put(
            f"{d}.confidence_head.proj.weight",
            bfloat16_to_float32(take(confidence), confidence),
        )
    elif confidence in state_dict:
        consumed.add(confidence)

    leftover = sorted(set(state_dict) - consumed)
    if leftover:
        raise ValueError(f"unconsumed DSpark tensors: {leftover}")
    return out


def convert_dspark_state_dict(
    state_dict: Mapping[str, Weights],
    *,
    num_stages: int,
    load_confidence_head: bool = False,
) -> dict[str, WeightData]:
    """The drafter-facing entry point: ``mtp.*`` in, drafter tree out.

    The DSpark stages live in the target checkpoint itself (the trunk
    loader skips the prefix), so the serving wrapper passes the same
    mapping here and reads out the drafter's half.

    Args:
        state_dict: The checkpoint's weights (mtp.* picked out here).
        num_stages: The stage count from the config
            (``num_dspark_layers``); the last stage owns the final norm
            and both heads.
        load_confidence_head: See :func:`rewire_dspark_state_dict`.

    Raises:
        ValueError: If the checkpoint holds no ``mtp.*`` tensors at all.
    """
    loaded = {
        name: value.data()
        for name, value in sorted(state_dict.items())
        if name.startswith(DSPARK_CHECKPOINT_PREFIX)
    }
    if not loaded:
        raise ValueError("the checkpoint holds no mtp.* DSpark tensors")
    return rewire_dspark_state_dict(
        loaded,
        last_stage=num_stages - 1,
        load_confidence_head=load_confidence_head,
    )


def deepseek_v41_weight_rules(
    huggingface_config: object,
) -> Sequence[WeightRule]:
    """Returns name and dtype rules for raw target checkpoint tensors."""
    del huggingface_config
    return (
        Ignore(
            r"^mtp\.", reason="the DSpark stages load through the draft entry"
        ),
        # Relabel before the expert-scale rename: a native ``weight_scale``
        # (NVFP4's E4M3 block scales, which an export may store as ``U8``)
        # keeps its dtype, as in ``_rename_checkpoint``.
        Bitcast(r"\.scale$", DType.uint8, DType.float8_e8m0fnu),
        WeightRenaming(
            r"(\.ffn\.experts\.\d+\.w[123])\.scale$", r"\1.weight_scale"
        ),
        Bitcast(
            r"\.ffn\.experts\.\d+\.w[123]\.weight$", DType.int8, DType.uint8
        ),
    )


def dspark_v41_weight_rules(huggingface_config: object) -> Sequence[WeightRule]:
    """Returns name and dtype rules for raw in-checkpoint DSpark tensors.

    The stage tree keeps the checkpoint's expert ``.scale`` sibling name,
    which the shared stored-expert container reads as ``scale_name="scale"``.
    """
    text = DeepseekV41Config.get_text_config(huggingface_config)
    last = num_dspark_stages(text) - 1
    return (
        Ignore(
            r"^(?:layers|embed|norm|head|vision|aligner)\.",
            reason="target and vision graph weights",
        ),
        Ignore(
            r"^image_(?:start|end|newline)$",
            reason="vision graph image delimiters",
        ),
        Ignore(
            r"\.confidence_head\.",
            reason="fixed-width DSpark does not run adaptive confidence",
        ),
        Ignore(r"\.ffn\.gate\.bias_vl$", reason="the drafter routes text only"),
        WeightRenaming(r"^mtp\.0\.(main_proj|main_norm)\.", r"\1."),
        WeightRenaming(rf"^mtp\.{last}\.(norm|markov_head)\.", r"\1."),
        WeightRenaming(r"^mtp\.(\d+)\.", r"stages.\1."),
        Bitcast(r"\.scale$", DType.uint8, DType.float8_e8m0fnu),
        Bitcast(
            r"\.ffn\.experts\.\d+\.w[123]\.weight$", DType.int8, DType.uint8
        ),
    )


def deepseek_v41_dfly_weight_rules(
    huggingface_config: PretrainedConfig,
) -> Sequence[WeightRule]:
    """Returns the rules that name the DFly2 drafter as its module does.

    Args:
        huggingface_config: The drafter checkpoint's config.
    """
    del huggingface_config
    return (
        # The query ladder holds the checkpoint's wq_a and wkv as two raw
        # leaves, so this rename runs before the layer strip below.
        WeightRenaming(
            r"^model\.layers\.(\d+)\.attn\.(wq_a|wkv|wq_b|q_norm)\.weight$",
            r"layers.\1.attn.query_proj.\2.weight",
        ),
        WeightRenaming(r"^model\.layers\.", "layers."),
        # The attentive term nests under ``attention.`` and the correction
        # module holds it directly, so the specific rule runs first.
        WeightRenaming(
            r"^model\.hidden_correction\.attention\.", "hidden_correction."
        ),
        WeightRenaming(r"^model\.hidden_correction\.", "hidden_correction."),
        WeightRenaming(r"^model\.mtp_fusion\.", "mtp_fusion."),
        WeightRenaming(r"^model\.final_norm\.", "final_norm."),
        Ignore(r"\.ffn\.gate\.bias_vl$", reason="the drafter routes text only"),
        # The raw per-expert leaves declare uint8, where the checkpoint
        # stores I8.
        Bitcast(
            r"\.ffn\.experts\.\d+\.w[123]\.weight$", DType.int8, DType.uint8
        ),
        # Guards an export that stores the E8M0 scales as U8; this checkpoint
        # already spells them E8M0.
        Bitcast(r"\.scale$", DType.uint8, DType.float8_e8m0fnu),
    )
