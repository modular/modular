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
"""The MiMo-V2 vision tower.

Derived from the Qwen3.5 tower. MiMo has no learned position grid, normalizes
its blocks with RMSNorm, gates its MLPs with SiLU, and groups its key and
value heads. Most blocks attend within a window, some of them over the
patches reordered column by column. The tower runs on one device and yields
one row per merged patch, as wide as the decoder's hidden state.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import ClassVar

from max import functional as F
from max._artifact.vision import VisionMetadata
from max.dtype import DType
from max.graph import DeviceRef, Dim, TensorType
from max.nn import LayerNorm, Linear, Module, RMSNorm, as_subgraph
from max.nn.legacy.graph_groups import (
    VisionHostMax,
    VisionRows,
    VisionSegments,
    VisionSelfIndex,
)
from max.nn.sequential import ModuleList, Sequential
from max.pipelines.lib import PipelineConfig
from max.pipelines.lib.graph_specs import GraphSpec
from max.tensor import Tensor, default_dtype

from ..layers.linear import BiasedLinear
from ..model_config import MiMoV2Config, MiMoVisionConfig
from .attention import VisionAttention
from .preprocess import (
    image_preprocess_spec,
    load_preprocessor_config,
    mimo_v2_vision_metadata,
)

__all__ = ["MiMoVisionEncoder", "MiMoVisionTransformer"]

_ROTARY_THETA = 10000.0
_NORM_EPS = 1e-6


class _PatchProjection(Module[[Tensor], Tensor]):
    """The checkpoint's Conv3D patch projection, applied as the linear map.

    The weight keeps the stored ``[embed_dim, in_channels,
    temporal_patch_size, patch_size, patch_size]`` shape. Patches don't
    overlap, so the convolution is the matmul with that weight flattened.
    """

    def __init__(self, config: MiMoVisionConfig) -> None:
        self.embed_dim = config.hidden_size
        self.patch_dim = (
            config.in_channels
            * config.temporal_patch_size
            * config.patch_size
            * config.patch_size
        )
        self.weight = Tensor.zeros(
            [
                config.hidden_size,
                config.in_channels,
                config.temporal_patch_size,
                config.patch_size,
                config.patch_size,
            ],
            dtype=config.dtype,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Projects ``[n_patches, patch_dim]`` patches to the embedding."""
        weight = self.weight.reshape([self.embed_dim, self.patch_dim])
        return x.cast(weight.dtype) @ weight.T


class PatchEmbed(Module[[Tensor], Tensor]):
    """Embeds each flattened patch."""

    def __init__(self, config: MiMoVisionConfig) -> None:
        self.proj = _PatchProjection(config)

    @property
    def patch_dim(self) -> int:
        """The width of a flattened patch."""
        return self.proj.patch_dim

    def forward(self, x: Tensor) -> Tensor:
        """Projects ``[n_patches, patch_dim]`` patches to the embedding."""
        return self.proj(x)


def rotary_table(
    rot_pos_ids: Tensor,
    max_grid_size: Tensor,
    seq_len: Dim,
    head_dim: int,
) -> tuple[Tensor, Tensor]:
    """Returns each patch's rotary ``(cos, sin)``, ``[seq_len, head_dim]``.

    Half of each head rotates by the patch's row and half by its column.

    Args:
        rot_pos_ids: ``[seq_len, 2]`` each patch's ``(row, column)``.
        max_grid_size: The grid's larger side, max(h, w): one past the
            largest row or column index, an int32 host scalar.
        seq_len: The patch count.
        head_dim: The attention head width.
    """
    device = rot_pos_ids.device
    n = head_dim // 2
    iota = F.range(
        0, n - 1, 2, out_dim=n // 2, device=device, dtype=DType.float32
    )
    inv_freqs = 1.0 / (_ROTARY_THETA ** (iota / n))
    positions = F.range(
        0,
        max_grid_size,
        1,
        out_dim="max_grid_size",
        device=device,
        dtype=DType.float32,
    )
    table = F.gather(F.outer(positions, inv_freqs), rot_pos_ids, axis=0)
    freqs = F.flatten(table, 1).reshape([seq_len, -1])
    freqs = F.concat([freqs, freqs], axis=-1)
    return F.cos(freqs), F.sin(freqs)


class VisionMLP(Module[[Tensor], Tensor]):
    """A SiLU-gated feed-forward."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        self.gate_proj = BiasedLinear(hidden_size, intermediate_size)
        self.up_proj = BiasedLinear(hidden_size, intermediate_size)
        self.down_proj = BiasedLinear(intermediate_size, hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        """Runs the feed-forward over ``x``."""
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class VisionBlock(Module[..., Tensor]):
    """A pre-norm block: attention, then the MLP."""

    def __init__(self, config: MiMoVisionConfig, windowed: bool) -> None:
        self.norm1 = RMSNorm(config.hidden_size, eps=_NORM_EPS)
        self.norm2 = RMSNorm(config.hidden_size, eps=_NORM_EPS)
        self.attn = VisionAttention(
            config.hidden_size,
            config.num_heads,
            config.num_key_value_heads,
            config.head_dim,
            window=config.window if windowed else None,
        )
        self.mlp = VisionMLP(config.hidden_size, config.intermediate_size)

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        cu_seqlens: Tensor,
        max_seqlen: Tensor,
    ) -> Tensor:
        """Runs the block over the patches."""
        h = x + self.attn(self.norm1(x), cos, sin, cu_seqlens, max_seqlen)
        return h + self.mlp(self.norm2(h))


class _Gelu(Module[[Tensor], Tensor]):
    def forward(self, x: Tensor) -> Tensor:
        return F.gelu(x)


class PatchMerger(Module[[Tensor], Tensor]):
    """Projects each merge block of patches into the decoder's width.

    A block's patch features are normalized, concatenated and run through a
    two-layer MLP. Neither the norm nor the MLP has a bias.
    """

    def __init__(self, config: MiMoVisionConfig) -> None:
        self.hidden_size = config.hidden_size
        self.input_dim = config.hidden_size * config.spatial_merge_size**2
        self.ln_q = LayerNorm(
            config.hidden_size, eps=_NORM_EPS, keep_dtype=False, use_bias=False
        )
        self.mlp = Sequential(
            Linear(self.input_dim, self.input_dim, bias=False),
            _Gelu(),
            Linear(self.input_dim, config.out_hidden_size, bias=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Maps ``[n_patches, hidden]`` to ``[n_patches / merge**2, out]``."""
        n_patches, hidden_size = x.shape
        factor = self.input_dim // self.hidden_size
        # The patch count is a multiple of the merge unit by construction,
        # which a dynamic dim doesn't carry into the reshape.
        x = F.rebind(x, [(n_patches // factor) * factor, hidden_size])
        return self.mlp(
            self.ln_q(x).reshape([n_patches // factor, self.input_dim])
        )


class MiMoVisionTransformer(Module[..., Tensor]):
    """The vision tower: patches in, one embedding per merge block out."""

    def __init__(
        self, config: MiMoVisionConfig, embedding_dtype: DType
    ) -> None:
        self.vision_config = config
        self.embedding_dtype = embedding_dtype
        self.patch_embed = PatchEmbed(config)
        self.blocks = ModuleList(
            [
                VisionBlock(
                    config, windowed=i not in config.fullatt_block_indexes
                )
                for i in range(config.depth)
            ]
        )
        self.merger = PatchMerger(config)

    def forward(
        self,
        pixel_values: Tensor,
        rot_pos_ids: Tensor,
        max_grid_size: Tensor,
        col_index: Tensor,
        cu_seqlens: Tensor,
        max_seqlen: Tensor,
    ) -> Tensor:
        """Encodes the batch's patches.

        Args:
            pixel_values: ``[seq_len, patch_dim]`` float32 patches, a
                ``(t, h, w)`` grid per item, its merge blocks contiguous.
            rot_pos_ids: ``[seq_len, 2]`` each patch's ``(row, column)``.
            max_grid_size: The grid's larger side, max(h, w): one past the
                largest row or column index, an int32 host scalar.
            col_index: ``[seq_len]`` int64, the patches in column order:
                each frame's merge blocks column by column, the patches
                within a block in their own order.
            cu_seqlens: ``[n_segments + 1]`` uint32 offsets of the attention
                segments, one per image or temporal patch of a clip.
            max_seqlen: The longest segment, ``[1]`` uint32 on the host.

        Returns:
            ``[seq_len / merge**2, out_hidden_size]`` embeddings, in
            ``embedding_dtype``.
        """
        config = self.vision_config
        h = self.patch_embed(pixel_values)
        seq_len = h.shape[0]
        row_rotary = rotary_table(
            rot_pos_ids, max_grid_size, seq_len, config.head_dim
        )
        col_rotary = tuple(F.gather(t, col_index, axis=0) for t in row_rotary)
        row_index = F.argsort(col_index)
        in_column_order = False
        for i, block in enumerate(self.blocks):
            column_order = i in config.column_order_blocks
            if column_order != in_column_order:
                h = F.gather(
                    h, col_index if column_order else row_index, axis=0
                )
                in_column_order = column_order
            cos, sin = col_rotary if column_order else row_rotary
            name = (
                "mimo_vision_full_block"
                if block.attn.window is None
                else "mimo_vision_window_block"
            )
            h = as_subgraph(block, name=name)(
                h, cos, sin, cu_seqlens, max_seqlen
            )
        return self.merger(h).cast(self.embedding_dtype)


class MiMoVisionEncoder(MiMoVisionTransformer):
    """The vision tower, registered for the ``VISION`` role.

    Its graph takes the inputs named as a serving engine packs them, one
    group per packing rule, and runs on the config's first device.
    """

    graph_name: ClassVar[str] = "mimo_v2_vision"

    @classmethod
    def is_enabled(cls, config: MiMoV2Config) -> bool:
        """Builds the tower only for a checkpoint that ships one."""
        return config.vision_config is not None

    def __init__(self, config: MiMoV2Config) -> None:
        vision_config = config.vision_config
        assert vision_config is not None
        with default_dtype(vision_config.dtype):
            super().__init__(vision_config, config.dtype)
        self.device_ref = config.devices[0]
        self.embedding_dim = vision_config.out_hidden_size

    def input_types(self) -> OrderedDict[str, object]:
        """Returns the tower's inputs, grouped as a serving engine packs them.

        The fields are :meth:`forward`'s arguments, in its graph's order.
        ``vision_seq_len`` counts the batch's patches.
        """
        device = self.device_ref
        cpu = DeviceRef.CPU()
        return OrderedDict(
            patches=VisionRows(
                pixel_values=TensorType(
                    DType.float32,
                    ["vision_seq_len", self.patch_embed.patch_dim],
                    device,
                ),
                rot_pos_ids=TensorType(
                    DType.int32, ["vision_seq_len", 2], device
                ),
            ),
            grid_bound=VisionHostMax(
                max_grid_size=TensorType(DType.int32, [], cpu)
            ),
            windows=VisionSelfIndex(
                col_index=TensorType(DType.int64, ["vision_seq_len"], device)
            ),
            segments=VisionSegments(
                cu_seqlens=TensorType(DType.uint32, ["n_seqlens"], device)
            ),
            segment_bound=VisionHostMax(
                max_seqlen=TensorType(DType.uint32, [1], cpu)
            ),
        )

    @classmethod
    def vision_metadata(
        cls, pipeline_config: PipelineConfig, config: MiMoV2Config
    ) -> VisionMetadata | None:
        """Returns the media layout the checkpoint is served with."""
        del config
        model = pipeline_config.model
        return mimo_v2_vision_metadata(
            model.huggingface_config,
            load_preprocessor_config(
                model.model_path, model.huggingface_model_revision
            ),
        )

    @classmethod
    def vision_preprocess_spec(
        cls, pipeline_config: PipelineConfig, config: MiMoV2Config
    ) -> GraphSpec | None:
        """Returns the graph that preprocesses one image for the tower."""
        if config.vision_config is None:
            return None
        model = pipeline_config.model
        return image_preprocess_spec(
            config.vision_config,
            load_preprocessor_config(
                model.model_path, model.huggingface_model_revision
            ),
        )
