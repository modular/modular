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
"""The FP8 checkpoint of Hy4-flash: what is quantized, and how.

``tencent/Hy4-flash-FP8`` quantizes the routed experts and, on every layer but
the first, the attention's ``q_b_proj``, ``o_proj`` and ``linear_gate``: E4M3
weights with one scale per 128x128 block, stored as bfloat16, and dynamic
activation scales per 128 inputs. Everything else stays as the bfloat16
checkpoint has it, including the Engram tables, the latent projections, the
shared expert and the router.

The config names the unquantized modules by their in-memory path, never the
quantized ones, so the quantized attention layers are the ones the list leaves
out. The experts are one fused parameter, not a module, and are never listed.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from max.dtype import DType
from max.nn import Linear, Module
from max.nn.common_layers import quant_ops
from max.nn.common_layers.linear import col_parallel, row_parallel
from max.nn.common_layers.mesh_axis import TP
from max.nn.common_layers.quant_tensor import FP8BlockTensor
from max.nn.quant_config import QuantConfig
from max.tensor import Tensor
from max.tensor.sharding import NamedMapping

__all__ = [
    "FP8_BLOCK",
    "FP8BlockLinear",
    "HYV4FlashQuantScheme",
    "parse_quant_scheme",
    "quantization_config",
    "shard_projection",
]

FP8_BLOCK = 128

_ATTENTION_PROJECTIONS = frozenset({"q_b_proj", "o_proj", "linear_gate"})

# Only the text model's names: the vision tower's layers carry the same
# projection names.
_UNQUANTIZED_ATTENTION = re.compile(
    r"^language_model\.(?:.*\.)?layers\.(\d+)\.self_attn\."
    r"(q_b_proj|o_proj|linear_gate)$"
)


@dataclass(frozen=True)
class HYV4FlashQuantScheme:
    """Which parts of the text model the checkpoint quantizes."""

    experts: QuantConfig
    """Block-scaled FP8 for the routed experts of every sparse layer."""

    attention_layers: frozenset[int]
    """The layers whose ``q_b_proj``, ``o_proj`` and ``linear_gate`` are FP8."""

    scale_dtype: DType = DType.bfloat16
    """The dtype the checkpoint stores the weight scales in. The matmuls read
    them as float32, so the graph casts them where it uses them."""


def quantization_config(
    huggingface_config: object,
) -> Mapping[str, object] | None:
    """Returns the quantization the checkpoint declares, or ``None``.

    The FP8 checkpoint declares it in ``text_config``, and the bfloat16
    checkpoint declares none.

    Args:
        huggingface_config: The checkpoint's config.
    """
    text = getattr(huggingface_config, "text_config", huggingface_config)
    raw = getattr(text, "quantization_config", None)
    if raw is None or isinstance(raw, Mapping):
        return raw
    return raw.to_dict()


def parse_quant_scheme(
    huggingface_config: object, mlp_layer_types: tuple[str, ...]
) -> HYV4FlashQuantScheme | None:
    """Returns the scheme a checkpoint declares, or ``None`` when it has none.

    Args:
        huggingface_config: The checkpoint's config.
        mlp_layer_types: ``"dense"`` or ``"sparse"`` for each layer.

    Raises:
        ValueError: If the config declares a quantization this model does not
            implement.
    """
    quant = quantization_config(huggingface_config)
    if quant is None:
        return None
    for key, expected in (
        ("quant_method", "fp8"),
        ("fmt", "e4m3"),
        ("activation_scheme", "dynamic"),
    ):
        if quant.get(key) != expected:
            raise ValueError(
                f"Hy4-flash FP8: quantization_config.{key} is"
                f" {quant.get(key)!r}; only {expected!r} is implemented."
            )
    block = quant.get("weight_block_size")
    if not isinstance(block, Sequence) or list(block) != [FP8_BLOCK, FP8_BLOCK]:
        raise ValueError(
            f"Hy4-flash FP8: weight_block_size is {block!r}; only"
            f" [{FP8_BLOCK}, {FP8_BLOCK}] is implemented."
        )
    names = quant.get("modules_to_not_convert", ())
    assert isinstance(names, Sequence)

    unquantized: dict[int, set[str]] = {}
    for name in names:
        match = _UNQUANTIZED_ATTENTION.match(name)
        if match:
            unquantized.setdefault(int(match.group(1)), set()).add(
                match.group(2)
            )
    attention_layers = set()
    for layer in range(len(mlp_layer_types)):
        left_out = unquantized.get(layer, set())
        if not left_out:
            attention_layers.add(layer)
        elif left_out != _ATTENTION_PROJECTIONS:
            raise ValueError(
                f"Hy4-flash FP8: layer {layer} leaves {sorted(left_out)} of"
                " its attention unquantized; the model quantizes the three"
                " projections together or none of them."
            )

    sparse = [i for i, kind in enumerate(mlp_layer_types) if kind == "sparse"]
    return HYV4FlashQuantScheme(
        experts=QuantConfig.blockscaled_fp8(
            mlp_quantized_layers=sparse,
            attn_quantized_layers=attention_layers,
            block_size=FP8_BLOCK,
            embedding_output_dtype=DType.bfloat16,
        ),
        attention_layers=frozenset(attention_layers),
    )


class FP8BlockLinear(Module[[Tensor], Tensor]):
    """A bias-free linear with a block-scaled FP8 weight.

    It declares ``weight`` and ``weight_scale_inv`` under the checkpoint's own
    names, with the scales in the dtype the checkpoint stores them in. The
    cast to the float32 the matmul reads depends on the weights alone, so the
    graph compiler runs it once at initialization.

    Args:
        in_dim: The input width.
        out_dim: The output width.
        scale_dtype: The dtype the checkpoint stores the scales in.
    """

    def __init__(
        self, in_dim: int, out_dim: int, scale_dtype: DType = DType.bfloat16
    ) -> None:
        super().__init__()
        self.weight = Tensor.zeros([out_dim, in_dim], dtype=DType.float8_e4m3fn)
        self.weight_scale_inv = Tensor.zeros(
            [-(-out_dim // FP8_BLOCK), -(-in_dim // FP8_BLOCK)],
            dtype=scale_dtype,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Returns ``x @ weight.T``, with ``x`` quantized per 128 inputs."""
        weight = FP8BlockTensor(
            weight=self.weight,
            weight_scale_inv=self.weight_scale_inv,
            block_size=(FP8_BLOCK, FP8_BLOCK),
        ).with_scale_dtype(DType.float32)
        return quant_ops.matmul(x, weight)


def shard_projection(linear: Linear | FP8BlockLinear, axis: int) -> None:
    """Splits a projection over its mesh, by output on axis 0, else by input.

    An FP8 projection splits its scale grid along the same axis, which keeps
    each device's scales with its rows only when its share is whole blocks.

    Args:
        linear: A bfloat16 or FP8 projection.
        axis: 0 for column parallel, 1 for row parallel.

    Raises:
        ValueError: If an FP8 projection's share is not whole blocks.
    """
    if isinstance(linear, Linear):
        (col_parallel if axis == 0 else row_parallel)(linear)
        return
    mesh = linear.weight.mesh
    width = int(linear.weight.shape[axis])
    if width % (FP8_BLOCK * mesh.num_devices):
        raise ValueError(
            f"Hy4-flash FP8: a width of {width} does not split into whole"
            f" {FP8_BLOCK}-wide scale blocks over {mesh.num_devices} devices."
        )
    spec = (TP, None) if axis == 0 else (None, TP)
    linear.weight = linear.weight.to(NamedMapping(mesh, spec))
    linear.weight_scale_inv = linear.weight_scale_inv.to(
        NamedMapping(mesh, spec)
    )
