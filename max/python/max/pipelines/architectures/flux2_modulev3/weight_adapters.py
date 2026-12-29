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
"""Weight adaptation utilities for the FLUX2 transformer.

Covers the checkpoint layouts the transformer reads: the BFL-to-MAX
renames, the stacked-QKV split and :func:`convert_bfl_nvfp4`. The renames
and the split only move tensors. The BFL layout fixes are graph ops, in
:func:`convert_bfl_nvfp4` and
:class:`~max.pipelines.architectures.flux2_modulev3.layers.normalizations.AdaLayerNormContinuous`.
The int8 W8A8 weights are quantized in the graph as they load
(:class:`~max.nn.common_layers.quant_tensor.Int8Quantizer`), so they need
no adapter here.
"""

from __future__ import annotations

from typing import TypeVar

from max import tree
from max.graph.shape import Shape
from max.graph.weights import WeightData
from max.nn import Module
from max.nn.common_layers.quant_tensor import NVFP4Tensor
from max.tensor import Tensor

_ModuleT = TypeVar("_ModuleT", bound=Module[..., Tensor])

BFL_TO_MAX_MAPPING = {
    "img_in.": "x_embedder.",
    "txt_in.": "context_embedder.",
    "time_in.in_layer.": "time_guidance_embed.timestep_embedder.linear_1.",
    "time_in.out_layer.": "time_guidance_embed.timestep_embedder.linear_2.",
    "guidance_in.in_layer.": "time_guidance_embed.guidance_embedder.linear_1.",
    "guidance_in.out_layer.": "time_guidance_embed.guidance_embedder.linear_2.",
    "final_layer.adaLN_modulation.1.": "norm_out.linear.",
    "final_layer.linear.": "proj_out.",
    ".lin.": ".linear.",
    "double_blocks.": "transformer_blocks.",
    "single_blocks.": "single_transformer_blocks.",
    ".img_attn.qkv.": ".attn.qkv_proj.",
    ".txt_attn.qkv.": ".attn.add_qkv_proj.",
    ".img_attn.proj.": ".attn.to_out.0.",
    ".txt_attn.proj.": ".attn.to_add_out.",
    ".img_attn.norm.query_norm.scale": ".attn.norm_q.weight",
    ".img_attn.norm.key_norm.scale": ".attn.norm_k.weight",
    ".txt_attn.norm.query_norm.scale": ".attn.norm_added_q.weight",
    ".txt_attn.norm.key_norm.scale": ".attn.norm_added_k.weight",
    ".norm.query_norm.scale": ".attn.norm_q.weight",
    ".norm.key_norm.scale": ".attn.norm_k.weight",
    ".img_mlp.0.": ".ff.linear_in.",
    ".img_mlp.2.": ".ff.linear_out.",
    ".txt_mlp.0.": ".ff_context.linear_in.",
    ".txt_mlp.2.": ".ff_context.linear_out.",
    ".linear1.": ".attn.to_qkv_mlp_proj.",
    ".linear2.": ".attn.to_out.",
}


def rename_bfl_state_dict(
    state_dict: dict[str, WeightData],
) -> dict[str, WeightData]:
    """Renames a BFL NVFP4 single-file checkpoint to MAX parameter names.

    Only the names change. The model reads each tensor's bytes as BFL
    stores them.

    Raises:
        ValueError: If the checkpoint is not in the BFL layout, which every
            published FLUX.2 NVFP4 checkpoint uses.
    """
    if not any(k.startswith("double_blocks.") for k in state_dict):
        raise ValueError(
            "FLUX.2 NVFP4 checkpoints must use the BFL single-file layout"
            " (double_blocks.*)."
        )
    renamed: dict[str, WeightData] = {}
    for key, value in state_dict.items():
        for before, after in BFL_TO_MAX_MAPPING.items():
            key = key.replace(before, after)
        renamed[key] = value
    return renamed


# Mapping from stacked QKV key infixes to the split (Q, K, V) infixes.
_STACKED_QKV_INFIXES = {
    ".attn.qkv_proj.": (".attn.to_q.", ".attn.to_k.", ".attn.to_v."),
    ".attn.add_qkv_proj.": (
        ".attn.add_q_proj.",
        ".attn.add_k_proj.",
        ".attn.add_v_proj.",
    ),
}


def _split_stacked_qkv(
    state_dict: dict[str, WeightData],
) -> dict[str, WeightData]:
    """Split fused QKV weights into separate Q, K, V entries.

    The NVFP4 ``weight_scale`` rows are still in BFL's TCGEN5-interleaved
    storage here, which groups rows in tiles of 128. A split is correct
    only when each of Q, K and V is a whole number of tiles, which holds
    for FLUX.2's 128-wide attention heads. ``_deinterleave_scales``
    rejects a part that is not.
    """
    out: dict[str, WeightData] = {}
    for key, value in state_dict.items():
        matched = False
        for stacked, (q, k, v) in _STACKED_QKV_INFIXES.items():
            if stacked not in key:
                continue
            matched = True
            if key.endswith((".weight", ".weight_scale")):
                buf = value.to_buffer()
                chunk = buf.shape[0] // 3
                for infix, i in zip([q, k, v], range(3), strict=False):
                    split_name = key.replace(stacked, infix)
                    split_buf = buf[i * chunk : (i + 1) * chunk, :]
                    out[split_name] = WeightData(
                        split_buf,
                        split_name,
                        value.dtype,
                        Shape(split_buf.shape),
                    )
            elif key.endswith((".weight_scale_2", ".input_scale")):
                # Per-tensor scales are shared across Q/K/V.
                for infix in (q, k, v):
                    out[key.replace(stacked, infix)] = value
            break
        if not matched:
            out[key] = value
    return out


def adapt_transformer_state_dict(
    state_dict: dict[str, WeightData],
) -> dict[str, WeightData]:
    """Maps a FLUX.2 transformer checkpoint onto the transformer's names.

    Renames a BFL NVFP4 checkpoint (:func:`rename_bfl_state_dict`) and
    splits stacked QKV projections (:func:`_split_stacked_qkv`). Neither
    changes a tensor's bytes; :func:`convert_bfl_nvfp4` fixes the BFL
    layout in the graph. The other fused projections load as stored.
    """
    if any(k.endswith(".weight_scale") for k in state_dict):
        state_dict = rename_bfl_state_dict(state_dict)
    if any(
        ".attn.qkv_proj." in k or ".attn.add_qkv_proj." in k for k in state_dict
    ):
        state_dict = _split_stacked_qkv(state_dict)
    return state_dict


_SF_MN_GROUP_SIZE = 128
_SF_ATOM_M0 = 32
_SF_ATOM_K = 4


def _swap_fp4_nibbles(packed: Tensor) -> Tensor:
    """Returns ``packed`` with the two FP4 values of each byte swapped.

    BFL checkpoints store the first FP4 value of a byte in its high nibble.
    The block-scaled matmul reads the low nibble first.
    """
    return packed % 16 * 16 + packed // 16


def _deinterleave_scales(scales: Tensor) -> Tensor:
    """Returns BFL's TCGEN5-interleaved block scales in row-major order.

    BFL stores ``weight_scale`` as ``[M, K // 16]``, but its bytes are the
    5-D TCGEN5 layout ``(M // 128, K // 64, 32, 4, 4)`` in row-major
    order. The result indexes ``[row, block]`` directly, which is the form
    that ``block_scales_interleave`` and the Apple W4A16 path read.

    Raises:
        ValueError: If ``M`` is not a multiple of 128 or ``K // 16`` is not
            a multiple of 4.
    """
    m, k_blocks = (int(d) for d in scales.shape)
    if m % _SF_MN_GROUP_SIZE or k_blocks % _SF_ATOM_K:
        raise ValueError(
            f"BFL NVFP4 weight scales of shape {list(scales.shape)} are not"
            f" a whole number of {_SF_MN_GROUP_SIZE}x{_SF_ATOM_K} scale tiles."
        )
    tiles = scales.reshape(
        [
            m // _SF_MN_GROUP_SIZE,
            k_blocks // _SF_ATOM_K,
            _SF_ATOM_M0,
            _SF_MN_GROUP_SIZE // _SF_ATOM_M0,
            _SF_ATOM_K,
        ]
    )
    return tiles.permute([0, 3, 2, 1, 4]).reshape([m, k_blocks])


def _convert_nvfp4_tensor(stored: NVFP4Tensor) -> NVFP4Tensor:
    return NVFP4Tensor(
        weight=_swap_fp4_nibbles(stored.weight),
        weight_scale=_deinterleave_scales(stored.weight_scale),
        weight_scale_2=stored.weight_scale_2,
        input_scale=stored.input_scale,
        block_size=stored.block_size,
    )


# TODO(MAX-1437): The device keeps the stored NVFP4 weights next to the
# converted copies that $init caches, about 16 GiB for FLUX.2-dev.
def convert_bfl_nvfp4(module: _ModuleT) -> _ModuleT:
    """Returns ``module`` with each NVFP4 weight converted from BFL's layout.

    The conversion swaps the FP4 nibbles and deinterleaves the block scales
    with graph ops on the loaded weights, so call it inside a graph. The
    graph compiler hoists those ops into the model's ``$init`` only when
    they are outside control flow: call it before a
    :func:`~max.functional.while_loop`, not in its body.
    """
    return tree.map(
        _convert_nvfp4_tensor, module, leaf=NVFP4Tensor, shared=True
    )
