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
"""Scaled rotary embeddings for Qwen3, in the ModuleV3 API."""

import math

from max import functional as F
from max.driver import CPU, Device
from max.dtype import DType
from max.nn.common_layers.rotary_embedding import (
    RotaryEmbedding,
    YarnRotaryEmbedding,
)
from max.nn.rope_scaling import (
    Llama3RopeScalingParams,
    LongRoPEScalingParams,
    YarnScalingParams,
)
from max.tensor import Tensor


class Llama3RotaryEmbedding(RotaryEmbedding):
    """RotaryEmbedding with Llama3-style frequency scaling.

    Positions shorter than ``orig_max_position / low_freq_factor`` keep their
    frequencies, longer ones are divided by ``factor``, and the band between
    them interpolates.
    """

    scaling_params: Llama3RopeScalingParams | None = None

    def __init__(
        self,
        dim: int,
        n_heads: int,
        theta: float,
        max_seq_len: int,
        device: Device,
        head_dim: int | None = None,
        interleaved: bool = True,
        scaling_params: Llama3RopeScalingParams | None = None,
    ) -> None:
        super().__init__(
            dim,
            n_heads,
            theta,
            max_seq_len,
            device,
            head_dim,
            interleaved,
        )
        self.scaling_params = scaling_params

    def _compute_inv_freqs(self) -> Tensor:
        inv_freqs = super()._compute_inv_freqs()
        if self.scaling_params is not None:
            low_freq_wavelen = (
                self.scaling_params.orig_max_position
                / self.scaling_params.low_freq_factor
            )
            high_freq_wavelen = (
                self.scaling_params.orig_max_position
                / self.scaling_params.high_freq_factor
            )

            wave_len = 2 * math.pi / inv_freqs
            if (
                self.scaling_params.low_freq_factor
                != self.scaling_params.high_freq_factor
            ):
                smooth = (
                    self.scaling_params.orig_max_position / wave_len
                    - self.scaling_params.low_freq_factor
                ) / (
                    self.scaling_params.high_freq_factor
                    - self.scaling_params.low_freq_factor
                )
            else:
                smooth = F.constant(0, DType.float32, device=CPU())
            inv_freqs = F.where(
                wave_len < high_freq_wavelen,
                inv_freqs,
                F.where(
                    wave_len > low_freq_wavelen,
                    inv_freqs / self.scaling_params.factor,
                    (1 - smooth) * inv_freqs / self.scaling_params.factor
                    + smooth * inv_freqs,
                ),
            )
        return inv_freqs


class LongRoPERotaryEmbedding(RotaryEmbedding):
    """Rotary position embedding with LongRoPE scaling.

    Positions below ``original_max_position`` use ``short_factor`` and
    positions above use ``long_factor``, stitched into one frequency table.
    """

    _freqs_cis: Tensor | None = None
    scaling_params: LongRoPEScalingParams | None = None

    def __init__(
        self,
        dim: int,
        n_heads: int,
        theta: float,
        max_seq_len: int,
        device: Device,
        head_dim: int | None = None,
        interleaved: bool = True,
        scaling_params: LongRoPEScalingParams | None = None,
    ) -> None:
        super().__init__(
            dim,
            n_heads,
            theta,
            max_seq_len,
            device,
            head_dim,
            interleaved,
        )
        self.scaling_params = scaling_params

    def _compute_scaled_inv_freqs_from_factors(
        self, factors: list[float]
    ) -> Tensor:
        """Computes inverse frequencies scaled by the given factors."""
        inv_freqs = super()._compute_inv_freqs()
        num_freqs = int(inv_freqs.shape[0])
        factors_to_use = factors[:num_freqs]
        factor_tensors = [
            F.constant(factor, dtype=DType.float32, device=CPU())
            for factor in factors_to_use
        ]
        factors_tensor = F.stack(factor_tensors, axis=0)
        return inv_freqs / factors_tensor

    def freqs_cis_base(self) -> Tensor:
        """Computes the frequency tensor with LongRoPE stitched scaling."""
        if self._freqs_cis is None:
            if self.scaling_params is None:
                return super().freqs_cis_base()

            inv_freqs_short = self._compute_scaled_inv_freqs_from_factors(
                self.scaling_params.short_factor
            )
            inv_freqs_long = self._compute_scaled_inv_freqs_from_factors(
                self.scaling_params.long_factor
            )

            t_short = F.arange(
                0,
                self.scaling_params.original_max_position,
                device=CPU(),
                dtype=DType.float32,
            )
            t_long = F.arange(
                self.scaling_params.original_max_position,
                self.max_seq_len * 2,
                device=CPU(),
                dtype=DType.float32,
            )

            freqs_short = F.outer(t_short, inv_freqs_short)
            freqs_long = F.outer(t_long, inv_freqs_long)
            freqs_combined = F.concat([freqs_short, freqs_long], axis=0)

            self._freqs_cis = F.stack(
                [F.cos(freqs_combined), F.sin(freqs_combined)], axis=-1
            )

        assert isinstance(self._freqs_cis, Tensor)
        return self._freqs_cis

    def compute_scale(self, user_scale: float | None = None) -> float:
        """Computes the attention scale with the LongRoPE adjustment."""
        if user_scale is not None:
            return user_scale

        scale = super().compute_scale(user_scale)

        if self.scaling_params:
            factor = (
                self.scaling_params.max_position_embeddings
                / self.scaling_params.original_max_position
            )
            if factor > 1.0:
                attention_factor = math.sqrt(
                    1
                    + math.log(factor)
                    / math.log(self.scaling_params.original_max_position)
                )
                scale = scale * attention_factor

        return scale


def build_rotary_embedding(
    head_dim: int,
    n_heads: int,
    theta: float,
    max_seq_len: int,
    device: Device,
    rope_scaling_params: (
        Llama3RopeScalingParams
        | LongRoPEScalingParams
        | YarnScalingParams
        | None
    ),
    interleaved: bool = True,
) -> RotaryEmbedding:
    """Builds the rope matching the checkpoint's scaling configuration."""
    if isinstance(rope_scaling_params, Llama3RopeScalingParams):
        return Llama3RotaryEmbedding(
            head_dim,
            n_heads,
            theta,
            max_seq_len,
            device,
            head_dim,
            interleaved,
            rope_scaling_params,
        )
    if isinstance(rope_scaling_params, LongRoPEScalingParams):
        return LongRoPERotaryEmbedding(
            head_dim,
            n_heads,
            theta,
            max_seq_len,
            device,
            head_dim,
            interleaved,
            rope_scaling_params,
        )
    if isinstance(rope_scaling_params, YarnScalingParams):
        return YarnRotaryEmbedding(
            head_dim,
            n_heads,
            theta,
            max_seq_len,
            device,
            head_dim,
            interleaved,
            rope_scaling_params,
        )
    if rope_scaling_params is not None:
        raise ValueError(
            "Unsupported Qwen3 rope scaling:"
            f" {type(rope_scaling_params).__name__}"
        )
    return RotaryEmbedding(
        head_dim, n_heads, theta, max_seq_len, device, head_dim, interleaved
    )
