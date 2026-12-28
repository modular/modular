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

"""MiniMax-M2 Rotary Embedding.

Partial RoPE that normalizes inv_freq by rotary_dim instead of head_dim.
MiniMax-M2 has rotary_dim=64 and head_dim=128; the HF reference computes:
1/(theta^(i/rotary_dim)) not 1/(theta^(i/head_dim)).
"""

from __future__ import annotations

from max.dtype import DType
from max.graph import DeviceRef, TensorValue, ops
from max.nn.legacy.rotary_embedding import RotaryEmbedding


class MiniMaxM2RotaryEmbedding(RotaryEmbedding):
    """Partial RoPE where inv_freq is normalized by rotary_dim, not head_dim.

    MiniMax-M2's HF reference computes:
        inv_freq = 1/(theta^(iota / rotary_dim))

    With partial_rotary_factor=0.5, rotary_dim = head_dim * 0.5, so
    normalizing by head_dim would give sqrt(correct) frequencies -- a 2x
    scaling error in the exponent that weakens positional encoding.

    Args:
        dim: The model's hidden dimension.
        n_heads: The number of attention heads.
        theta: The base for computing RoPE frequencies.
        max_seq_len: The maximum sequence length for model input.
        head_dim: The per-head dimension. Defaults to ``dim // n_heads`` if
            ``None``.
        interleaved: Whether to apply RoPE using interleaved complex
            representation.
        partial_rotary_factor: The fraction of ``head_dim`` that is rotated.
    """

    partial_rotary_factor: float = 1.0
    """The fraction of ``head_dim`` that is rotated."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        theta: float,
        max_seq_len: int,
        head_dim: int | None = None,
        interleaved: bool = False,
        partial_rotary_factor: float = 1.0,
    ) -> None:
        super().__init__(
            dim,
            n_heads,
            theta,
            max_seq_len,
            head_dim,
            interleaved=interleaved,
        )
        self.partial_rotary_factor = partial_rotary_factor

    def _compute_inv_freqs(self) -> TensorValue:
        n = self.head_dim
        rotary_dim = int(self.partial_rotary_factor * n)
        rope_angles = rotary_dim // 2

        iota = ops.range(
            0,
            2 * rope_angles,
            step=2,
            dtype=DType.float64,
            device=DeviceRef.CPU(),
        )
        # Normalize by rotary_dim (not head_dim) to match HF reference
        inv_freq_rotated = ops.cast(
            1.0 / (self.theta ** (iota / rotary_dim)), DType.float32
        )

        return inv_freq_rotated
