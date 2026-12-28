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
"""The attention layer of the MiMo vision tower.

Each attention segment of ``cu_seqlens`` (an image, or a temporal patch of a
clip) attends to itself, with grouped key and value heads. A full block sees
the whole segment. A window block sees only the keys at most ``window``
patches away on either side, and each head's learned sink joins its softmax
as a virtual key with no value.
"""

from __future__ import annotations

from max import functional as F
from max.dtype import DType
from max.nn import Module
from max.nn.attention_mask import MHAMaskVariant
from max.nn.kernels import flash_attention_ragged_gpu
from max.tensor import Tensor

from ..layers.linear import BiasedLinear

__all__ = ["VisionAttention", "apply_rotary_pos_emb"]


def _rotate_half(x: Tensor) -> Tensor:
    """Returns ``[-x2, x1]`` for the halves ``[x1, x2]`` of the last axis."""
    half = int(x.shape[-1]) // 2
    return F.concat([-x[:, :, half:], x[:, :, :half]], axis=-1)


def apply_rotary_pos_emb(
    q: Tensor, k: Tensor, cos: Tensor, sin: Tensor
) -> tuple[Tensor, Tensor]:
    """Rotates the query and key by the patches' rotary table, in float32.

    Args:
        q: ``[seq_len, n_heads, head_dim]``.
        k: ``[seq_len, n_kv_heads, head_dim]``.
        cos: ``[seq_len, head_dim]``.
        sin: ``[seq_len, head_dim]``.

    Returns:
        The rotated query and key, in their own dtypes.
    """
    q_dtype, k_dtype = q.dtype, k.dtype
    q, k = q.cast(DType.float32), k.cast(DType.float32)
    cos = cos.unsqueeze(-2).cast(DType.float32)
    sin = sin.unsqueeze(-2).cast(DType.float32)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed.cast(q_dtype), k_embed.cast(k_dtype)


class VisionAttention(Module[..., Tensor]):
    """Grouped-query attention over the tower's ragged attention segments."""

    def __init__(
        self,
        hidden_size: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        window: int | None,
    ) -> None:
        """Initializes the projections.

        Args:
            hidden_size: The tower's width.
            n_heads: The query heads.
            n_kv_heads: The key and value heads.
            head_dim: The width of every head.
            window: The patches a query sees on either side, and so the
                block's sinks, or ``None`` for full attention over the
                segment.
        """
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.window = window
        self.scale = head_dim**-0.5
        q_dim = n_heads * head_dim
        kv_dim = n_kv_heads * head_dim
        self.split_sizes = [q_dim, kv_dim, kv_dim]
        # The checkpoint stacks q, k and v in one projection.
        self.qkv = BiasedLinear(hidden_size, q_dim + 2 * kv_dim)
        self.proj = BiasedLinear(q_dim, hidden_size)
        # Each head's learned logit for a virtual key with no value.
        self.sinks = Tensor.zeros([n_heads]) if window is not None else None

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        cu_seqlens: Tensor,
        max_seqlen: Tensor,
    ) -> Tensor:
        """Attends within each segment and projects back.

        Args:
            x: ``[seq_len, hidden_size]``.
            cos: The rotary table's cosines, ``[seq_len, head_dim]``.
            sin: Its sines.
            cu_seqlens: ``[n_segments + 1]`` uint32 segment offsets.
            max_seqlen: The longest segment, ``[1]`` uint32 on the host.
        """
        seq_len = x.shape[0]
        q, k, v = F.split(self.qkv(x), self.split_sizes, axis=-1)
        q = q.reshape([seq_len, self.n_heads, self.head_dim])
        k = k.reshape([seq_len, self.n_kv_heads, self.head_dim])
        v = v.reshape([seq_len, self.n_kv_heads, self.head_dim])
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if self.window is None:
            out = flash_attention_ragged_gpu(
                q,
                k,
                v,
                input_row_offsets=cu_seqlens,
                max_seq_len=max_seqlen,
                mask_variant=MHAMaskVariant.NULL_MASK,
                scale=self.scale,
            )
        else:
            out = self._window_attention(q, k, v, cu_seqlens, max_seqlen)
        return self.proj(out.reshape([seq_len, -1]))

    def _window_attention(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        cu_seqlens: Tensor,
        max_seqlen: Tensor,
    ) -> Tensor:
        """Attends within the window, with each head's sink as a virtual key."""
        assert self.window is not None and self.sinks is not None
        return flash_attention_ragged_gpu(
            q,
            k,
            v,
            input_row_offsets=cu_seqlens,
            max_seq_len=max_seqlen,
            mask_variant=MHAMaskVariant.SLIDING_WINDOW_BAND_MASK,
            scale=self.scale,
            local_window_size=self.window + 1,
            sink_weights=self.sinks.cast(q.dtype),
        )
