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
"""2-D rotary position embedding for the Gemma4 vision encoder."""

from __future__ import annotations

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.tensor import Tensor


def compute_vision_freqs_cis(
    pixel_position_ids: Tensor,
    head_dim: int,
    ndim: int,
    theta: float,
    dtype: DType,
) -> Tensor:
    """Compute 2-D vision RoPE frequency tensor for packed (ragged) patches.

    Implements the HuggingFace Gemma4 multi-dimensional RoPE for the SigLIP
    vision encoder.  The head dimension is split into ``ndim`` equal parts;
    each part receives independent 1-D sinusoidal frequencies driven by one
    spatial coordinate from ``pixel_position_ids``.

    Args:
        pixel_position_ids: Integer (x, y) grid coordinates, shape
            ``[total_patches, ndim]``, dtype int32.
        head_dim: Total per-head dimension (such as 72 for Gemma4).
        ndim: Number of spatial dimensions (2 for height/width RoPE).
        theta: RoPE base frequency (such as 10000.0).
        dtype: Output dtype for cos/sin values (typically bfloat16).

    Returns:
        Frequency tensor of shape ``[total_patches, head_dim // 2, 2]``
        where the last axis holds ``[cos, sin]``.
    """
    # Per-dimension channel count and frequency count.
    channels_per_dim = 2 * (head_dim // (2 * ndim))
    freqs_per_dim = channels_per_dim // 2

    # Inverse frequencies on CPU: [freqs_per_dim]
    # iota = [0, 2, 4, ..., 2*(freqs_per_dim-1)]
    iota = F.range(
        0,
        2 * freqs_per_dim,
        step=2,
        dtype=DType.float64,
        device=CPU(),
    )
    inv_freqs = (1.0 / (theta ** (iota / channels_per_dim))).cast(DType.float32)
    # Move to compute device and reshape for broadcasting: [1, freqs_per_dim]
    inv_freqs = inv_freqs.to(pixel_position_ids.device)
    inv_freqs = inv_freqs.reshape([1, freqs_per_dim])

    freqs_parts: list[Tensor] = []
    for d in range(ndim):
        # Position for spatial dimension d: [total_patches, 1]
        pos_d = pixel_position_ids[:, d].cast(DType.float32)
        pos_d = pos_d.reshape([-1, 1])

        # Broadcast multiply: [total_patches, freqs_per_dim]
        angles_d = pos_d * inv_freqs
        angles_d = angles_d.cast(dtype)

        # Stack cos/sin: [total_patches, freqs_per_dim, 2]
        freqs_d = F.stack([F.cos(angles_d), F.sin(angles_d)], axis=-1)
        freqs_parts.append(freqs_d)

    # Concatenate across spatial dims: [total_patches, ndim * freqs_per_dim, 2]
    # = [total_patches, head_dim // 2, 2]
    return F.concat(freqs_parts, axis=1)


def _apply_rope_complex(x: Tensor, freqs_cis: Tensor) -> Tensor:
    """Applies 1D RoPE to ``x`` using pre-sliced ``freqs_cis`` (complex mul).

    Uses the same complex-multiplication convention as
    :meth:`RotaryEmbedding.__call__` (non-interleaved: first half = real,
    second half = imaginary).

    Args:
        x: Activation tensor with ``head_dim`` as the last dimension.
        freqs_cis: Frequency tensor with shape broadcastable to
            ``(..., head_dim // 2, 2)`` where ``[..., 0]`` = cos,
            ``[..., 1]`` = sin.

    Returns:
        Tensor with the same shape as ``x``, with RoPE applied.
    """
    head_dim = x.shape[-1]
    half_dim = head_dim // 2
    x_re = x[..., :half_dim]
    x_im = x[..., half_dim:head_dim]

    freqs_re = freqs_cis[..., 0]
    freqs_im = freqs_cis[..., 1]

    # If freqs has one fewer dimension than x (missing head axis), insert it
    # so that freqs [patches, freqs_per_dim] broadcasts with x [patches, heads, freqs_per_dim].
    if len(freqs_re.shape) < len(x_re.shape):
        freqs_re = freqs_re.unsqueeze(-2)
        freqs_im = freqs_im.unsqueeze(-2)

    rope_re = (x_re * freqs_re) - (x_im * freqs_im)
    rope_im = (x_re * freqs_im) + (x_im * freqs_re)

    return F.concat((rope_re, rope_im), axis=-1)


def apply_multidimensional_rope(
    x: Tensor,
    freqs_cis: Tensor,
    ndim: int,
) -> Tensor:
    """Applies non-interleaved RoPE independently to each spatial slice.

    Args:
        x: Activation tensor. The last dimension is ``head_dim`` and must be
            evenly divisible by ``2 * ndim``.
        freqs_cis: Frequency tensor of shape ``(..., head_dim // 2, 2)`` where
            the last axis holds ``[cos, sin]``.
        ndim: Number of spatial dimensions (such as 2 for height/width).

    Returns:
        Tensor with the same shape as ``x``, with per-dim RoPE applied.
    """
    head_dim = int(x.shape[-1])
    channels_per_dim = 2 * (head_dim // (2 * ndim))
    freqs_per_dim = channels_per_dim // 2

    x_parts = x.split([channels_per_dim] * ndim, axis=-1)
    freqs_parts = freqs_cis.split([freqs_per_dim] * ndim, axis=-2)

    y_parts = [
        _apply_rope_complex(x_part, freqs_part)
        for x_part, freqs_part in zip(x_parts, freqs_parts, strict=True)
    ]
    return F.concat(y_parts, axis=-1)
