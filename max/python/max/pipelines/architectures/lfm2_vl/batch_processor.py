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
"""Ragged batching for Lfm2VlForConditionalGeneration (ModuleV3).

The framework packs the ragged text batch (``DecoderBatchProcessor``)
and its vision cache selects each step's not-yet-encoded images; this
processor packs the tower's inputs for those images: the processor's
unpadded patch rows, plus the host-built tables the graph cannot
derive in-graph — each patch's weights over the learned position
table, the per-tile ``cu_seqlens``, the largest tile's patch
count, and the 2x2 fold indices.

Everything the tower needs is a function of the per-tile grids the
stock tokenizer forwards from the processor (``extra_model_args
["spatial_shapes"]``, see ``tokenizer.py``), so the tables are built
here in numpy and are exact integers/floats, not a second
implementation to drift.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from max.driver import Buffer, Device
from max.engine import InferenceSession
from max.pipelines.context import ImageMetadata, TextAndVisionContext
from max.pipelines.lib.module_registration import DecoderBatchProcessor
from max.pipelines.lib.vision_encoder_cache import VisionEncodeResult
from max.tensor.compilation import CompiledCallable

from .model_config import Lfm2VlConfig
from .tokenizer import TILE_GRIDS_KEY


def upsample_bilinear2d_aa_weights(target: int, source: int) -> np.ndarray:
    """Torch's antialiased bilinear resize of one axis, as weights.

    Returns the ``[target, source]`` matrix ``W`` with
    ``F.interpolate(x, mode="bilinear", align_corners=False,
    antialias=True)`` equal to ``W @ x`` along that axis. It follows
    torch's ``_upsample_bilinear2d_aa``: a triangle filter whose support
    widens to ``source / target`` when the axis shrinks, over a window
    clamped to the source, normalized to sum to 1. When the axis grows
    or keeps its size, the support is 1 and the weights equal plain
    bilinear's, borders included.
    """
    scale = source / target
    support = max(scale, 1.0)
    invscale = 1.0 / scale if scale >= 1.0 else 1.0
    center = scale * (np.arange(target, dtype=np.float64) + 0.5)
    # Torch truncates toward zero; the lower bound is clamped to 0 after.
    lo = np.maximum(np.trunc(center - support + 0.5), 0.0)
    hi = np.minimum(np.trunc(center + support + 0.5), source)
    j = np.arange(source, dtype=np.float64)[None, :]
    inside = (j >= lo[:, None]) & (j < hi[:, None])
    taps = np.maximum(0.0, 1.0 - np.abs((j - center[:, None] + 0.5) * invscale))
    taps = np.where(inside, taps, 0.0)
    return taps / taps.sum(axis=1, keepdims=True)


def tile_position_weights(height: int, width: int, source: int) -> np.ndarray:
    """Each patch's weights over the ``source x source`` position table.

    Returns ``[height * width, source * source]`` for the tile's
    row-major patches: the resize is separable, so patch (y, x) reads
    table row ``a * source + b`` with weight ``wy[y, a] * wx[x, b]``.
    """
    wy = upsample_bilinear2d_aa_weights(height, source)
    wx = upsample_bilinear2d_aa_weights(width, source)
    return np.einsum("ya,xb->yxab", wy, wx).reshape(
        height * width, source * source
    )


@dataclass
class Lfm2VlVisionRawInputs:
    """The tower's six buffers for one launch, its input tree's order."""

    pixel_values: Buffer
    pos_weights: Buffer
    tile_offsets: Buffer
    max_tile_len: Buffer
    block_gather: Buffer


class Lfm2VlBatchProcessor(DecoderBatchProcessor):
    """Ragged text batching, plus the tower's per-launch tables.

    Single GPU, so the base class's text packing needs no device
    override (gemma4's pins the vision operands to device zero for its
    broadcast; there is nothing to pin here). Images go through the
    pipeline-owned ``VisionEncoderCache``, which selects each step's
    images and scatters the embeddings from the token spans the
    tokenizer recorded.
    """

    _vision_model: CompiledCallable[Any, Any] | None = None
    _empty_vision_embeddings: list[Buffer] | None = None

    @property
    def _arch_config(self) -> Lfm2VlConfig:
        """Reads the framework-bound finalized config rather than a cached copy."""
        assert isinstance(self.config, Lfm2VlConfig)
        return self.config

    def bind_vision_encoder(
        self,
        *,
        vision_model: CompiledCallable[Any, Any],
        session: InferenceSession,
    ) -> None:
        """Wires the compiled vision encoder."""
        del session
        self._vision_model = vision_model

    def pack_vision_inputs(
        self,
        selection: Sequence[
            tuple[TextAndVisionContext, Sequence[ImageMetadata]]
        ],
        devices: list[Device],
    ) -> Lfm2VlVisionRawInputs:
        """Packs the pipeline-selected images' pixels and tables to device."""
        config = self._arch_config
        device0 = devices[0]
        source = config.vision_position_grid

        # Unpadded patch rows, tile after tile (the tokenizer already
        # unpacked each request's canvas in processor tile order).
        pixels: list[np.ndarray] = []
        pos_rows: list[np.ndarray] = []
        tile_lengths: list[int] = []
        fold_rows: list[np.ndarray] = []
        base = 0
        for ctx, images in selection:
            raw = ctx.extra_model_args.get(TILE_GRIDS_KEY)
            if raw is None:
                raise ValueError(
                    "a context carries images but no recorded tile "
                    "grids: the tokenizer must record the processor's "
                    "`spatial_shapes` (Lfm2VlTokenizer), or the tower "
                    "cannot place its patches"
                )
            grid = np.asarray(raw, dtype=np.int64).reshape(-1, 2)
            covered = 0
            for image in images:
                rows = np.asarray(image.pixel_values, dtype=np.float32)
                if rows.ndim != 2:
                    rows = rows.reshape(-1, rows.shape[-1])
                if rows.shape[1] != config.vision_patch_dim:
                    raise ValueError(
                        f"patch rows of width {rows.shape[1]}, expected "
                        f"{config.vision_patch_dim} (16x16x3)"
                    )
                pixels.append(rows)
                covered += int(rows.shape[0])
            if covered != int(grid.prod(axis=1).sum()):
                raise ValueError(
                    f"{covered} patch rows for grids covering "
                    f"{int(grid.prod(axis=1).sum())} patches: the "
                    "processor's pixel layout changed"
                )
            for ph, pw in (tuple(map(int, row)) for row in grid):
                if (
                    ph % config.downsample_factor
                    or pw % config.downsample_factor
                ):
                    raise ValueError(
                        f"a {ph}x{pw} patch grid is not even in both axes: "
                        "the processor's 32-pixel resize did not run, and "
                        f"the {config.downsample_factor}x"
                        f"{config.downsample_factor} fold would eat a "
                        "partial block"
                    )
                pos_rows.append(tile_position_weights(ph, pw, source))
                # The 2x2 fold: block (bh, bw) gathers its four patches
                # in (jh, jw) order — top-left, top-right, bottom-left,
                # bottom-right (see vision/projector.py).
                index = np.arange(ph * pw).reshape(ph, pw)
                blocks = np.stack(
                    [
                        index[0::2, 0::2].reshape(-1),
                        index[0::2, 1::2].reshape(-1),
                        index[1::2, 0::2].reshape(-1),
                        index[1::2, 1::2].reshape(-1),
                    ],
                    axis=-1,
                )
                fold_rows.append(blocks + base)
                tile_lengths.append(ph * pw)
                base += ph * pw

        if base != sum(int(p.shape[0]) for p in pixels):
            raise ValueError(
                f"{sum(int(p.shape[0]) for p in pixels)} patch rows for "
                f"grids covering {base} patches: the tokenizer's "
                "unpick dropped or duplicated rows"
            )
        pixel_values = np.concatenate(pixels, axis=0)
        pos_weights = np.concatenate(pos_rows, axis=0).astype(np.float32)
        block_gather = (
            np.concatenate(fold_rows, axis=0).astype(np.uint32)
            if fold_rows
            else np.zeros((0, 4), dtype=np.uint32)
        )
        tile_offsets = np.concatenate(
            [np.zeros(1, dtype=np.int64), np.cumsum(tile_lengths)]
        ).astype(np.uint32)
        max_tile_len = np.array(
            [max(tile_lengths) if tile_lengths else 0], dtype=np.uint32
        )
        return Lfm2VlVisionRawInputs(
            pixel_values=Buffer.from_numpy(pixel_values).to(device0),
            pos_weights=Buffer.from_numpy(pos_weights).to(device0),
            tile_offsets=Buffer.from_numpy(tile_offsets).to(device0),
            # Stays on the HOST: the ragged kernel validates max_seq_len
            # as a CPU uint32 scalar (see max.nn.kernels).
            max_tile_len=Buffer.from_numpy(max_tile_len),
            block_gather=Buffer.from_numpy(block_gather).to(device0),
        )

    def vision_execute(
        self,
        selection: Sequence[
            tuple[TextAndVisionContext, Sequence[ImageMetadata]]
        ],
        devices: list[Device],
        packed: Lfm2VlVisionRawInputs | None,
    ) -> VisionEncodeResult:
        """Runs the tower on the packed pixels."""
        if packed is None:
            return VisionEncodeResult(
                embeddings=self.empty_vision_embeddings(devices)
            )
        if self._vision_model is None:
            raise ValueError(
                "No vision encoder is loaded; image inputs are not supported."
            )
        # The tower runs on device 0, and its embeddings are copied to
        # the other devices. Its inputs are its named tree's leaves, in
        # order.
        (device0_embeddings,) = self._vision_model.execute_raw(
            packed.pixel_values,
            packed.pos_weights,
            packed.tile_offsets,
            packed.max_tile_len,
            packed.block_gather,
        )
        return VisionEncodeResult(
            embeddings=[device0_embeddings.to(device) for device in devices]
        )

    def empty_vision_embeddings(self, devices: list[Device]) -> list[Buffer]:
        """Per-device zero-row image embeddings for text-only / decode steps.

        This is hit on every text-only step, so it must not allocate per
        call. The dtype MUST be the arch's model dtype: the language
        graph declares the vision merge at ``config.dtype`` (float32
        under the parity gate's fp32 serve), and an empty batch must
        type-match a full one.
        """
        if self._empty_vision_embeddings is None:
            host = Buffer.zeros(
                shape=[0, self._arch_config.hidden_size],
                dtype=self._arch_config.dtype,
            )
            self._empty_vision_embeddings = [host.to(d) for d in devices]
        return self._empty_vision_embeddings
