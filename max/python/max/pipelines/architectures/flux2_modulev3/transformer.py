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
"""FLUX.2 transformer (top-level), built from :mod:`max.nn` modules."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

from max import functional as F
from max.graph import TensorType
from max.nn import Module
from max.nn.common_layers.mesh_axis import TP
from max.nn.linear import Linear
from max.nn.sequential import ModuleList
from max.pipelines.diffusion.cache import fbcache_conditional_execution
from max.tensor import Tensor, default_device, default_dtype, defaults
from max.tensor.sharding import DeviceMesh

from .layers import (
    AdaLayerNormContinuous,
    Flux2Modulation,
    Flux2PosEmbed,
    Flux2TimestepGuidanceEmbeddings,
)
from .layers.attention import flux2_rope_freqs_cis
from .model_config import Flux2BlockQuant, Flux2Config
from .transformer_blocks import (
    Flux2SingleTransformerBlock,
    Flux2TransformerBlock,
)


@dataclass(frozen=True)
class _Streams:
    """The transformer's state between its stages.

    Everything but ``temb`` is on every device of the blocks' mesh.
    """

    hidden_states: Tensor
    """Image stream ``[B, S_img, inner_dim]``."""

    encoder_hidden_states: Tensor
    """Text stream ``[B, S_txt, inner_dim]``."""

    temb: Tensor
    """Timestep and guidance embedding ``[B, inner_dim]``, on the first
    device."""

    double_stream_mod_img: tuple[
        tuple[Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]
    ]
    double_stream_mod_txt: tuple[
        tuple[Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]
    ]
    single_stream_mod: tuple[Tensor, Tensor, Tensor]
    image_rotary_emb: Tensor
    """Packed RoPE table from :func:`~.layers.attention.flux2_rope_freqs_cis`."""


class Flux2Transformer2DModel(Module[..., Tensor]):
    """FLUX.2 transformer (8 dual-stream + 48 single-stream blocks).

    With more than one device in ``config.devices``, the blocks are tensor
    parallel: the attention is split by heads and each MLP by its hidden
    width, and each block sums the parts with an allreduce. The embedders,
    the modulation, ``norm_out`` and ``proj_out`` run on the first device,
    which also holds the input and the output.

    The per-Linear NVFP4 quantization plan (``Flux2BlockQuant.resolve``) is
    honored: where the plan says quantized, the Linear is a
    :class:`~max.nn.common_layers.quant_linear.QuantizedLinear`. NVFP4
    is tensor parallel as bfloat16 is; the other quantized formats need a
    single device.
    """

    def __init__(self, config: Flux2Config) -> None:
        num_attention_heads = config.num_attention_heads

        # A device holds whole attention heads and an even share of each
        # MLP: 1, 2, 4 or 8 devices for FLUX.2-dev's 48 heads.
        num_devices = len(config.devices)
        mlp_hidden_dim = int(
            num_attention_heads * config.attention_head_dim * config.mlp_ratio
        )
        if num_attention_heads % num_devices or mlp_hidden_dim % num_devices:
            raise ValueError(
                "The transformer splits its attention heads and MLPs over"
                f" its devices, so the device count ({num_devices}) must"
                f" divide the attention heads ({num_attention_heads})"
                f" and the MLP width ({mlp_hidden_dim})."
            )
        if num_devices > 1 and not (
            config.quant_config is None or config.quant_config.is_nvfp4
        ):
            raise ValueError(
                "Of the quantized FLUX.2 formats, only NVFP4 runs on several"
                f" devices, but the config has {num_devices}."
            )
        devices = tuple(ref.to_device() for ref in config.devices)
        self.mesh = DeviceMesh(devices, (num_devices,), (TP,))
        # A device scope also sets the default dtype from its first device,
        # so keep the dtype of the caller's context for the weights.
        dtype, _ = defaults()

        self.patch_size = config.patch_size
        self.out_channels = config.out_channels or config.in_channels
        self.inner_dim = num_attention_heads * config.attention_head_dim
        self.in_channels = config.in_channels
        self.joint_attention_dim = config.joint_attention_dim

        with default_device(devices[0]), default_dtype(dtype):
            self._init_head_and_tail(config)
        with default_device(self.mesh), default_dtype(dtype):
            self._init_blocks(config)

    def _init_head_and_tail(self, config: Flux2Config) -> None:
        patch_size = config.patch_size
        in_channels = config.in_channels
        joint_attention_dim = config.joint_attention_dim
        eps = config.eps
        self.pos_embed = Flux2PosEmbed(
            theta=config.rope_theta, axes_dim=config.axes_dims_rope
        )
        self.time_guidance_embed = Flux2TimestepGuidanceEmbeddings(
            in_channels=config.timestep_guidance_channels,
            embedding_dim=self.inner_dim,
            bias=False,
            guidance_embeds=config.guidance_embeds,
        )
        self.double_stream_modulation_img = Flux2Modulation(
            self.inner_dim, mod_param_sets=2, bias=False
        )
        self.double_stream_modulation_txt = Flux2Modulation(
            self.inner_dim, mod_param_sets=2, bias=False
        )
        self.single_stream_modulation = Flux2Modulation(
            self.inner_dim, mod_param_sets=1, bias=False
        )
        self.x_embedder = Linear(in_channels, self.inner_dim, bias=False)
        self.context_embedder = Linear(
            joint_attention_dim, self.inner_dim, bias=False
        )
        self.norm_out = AdaLayerNormContinuous(
            embedding_dim=self.inner_dim,
            conditioning_embedding_dim=self.inner_dim,
            elementwise_affine=False,
            eps=eps,
            bias=False,
            # Only NVFP4 runs load BFL's single-file layout, whose final
            # modulation is ordered (shift, scale).
            shift_first=config.quant_config is not None,
        )
        self.proj_out = Linear(
            self.inner_dim,
            patch_size * patch_size * self.out_channels,
            bias=False,
        )

    def _init_blocks(self, config: Flux2Config) -> None:
        num_attention_heads = config.num_attention_heads
        attention_head_dim = config.attention_head_dim
        mlp_ratio = config.mlp_ratio
        eps = config.eps
        quant_config = config.quant_config
        nvfp4_layers_bfl = config.nvfp4_layers_bfl
        self.transformer_blocks = ModuleList[Flux2TransformerBlock](
            [
                Flux2TransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    mlp_ratio=mlp_ratio,
                    eps=eps,
                    bias=False,
                    quant=Flux2BlockQuant.resolve(
                        i, quant_config, nvfp4_layers_bfl
                    ),
                )
                for i in range(config.num_layers)
            ]
        )
        self.single_transformer_blocks = ModuleList[
            Flux2SingleTransformerBlock
        ](
            [
                Flux2SingleTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    mlp_ratio=mlp_ratio,
                    eps=eps,
                    bias=False,
                    quant_config=quant_config,
                )
                for _ in range(config.num_single_layers)
            ]
        )

    def _to_blocks(self, x: Tensor) -> Tensor:
        return F.distributed_broadcast(x, self.mesh)

    def forward(
        self,
        hidden_states: Tensor,
        encoder_hidden_states: Tensor,
        timestep: Tensor,
        img_ids: Tensor,
        txt_ids: Tensor,
        guidance: Tensor,
    ) -> Tensor:
        """Run the FLUX.2 transformer.

        Args:
            hidden_states: Image latents ``[B, S_img, in_channels]``.
            encoder_hidden_states: Text embeddings
                ``[B, S_txt, joint_attention_dim]``.
            timestep: Per-batch sigma values ``[B]`` (float32).
            img_ids: Image position IDs ``[B, S_img, 4]`` or
                ``[S_img, 4]``.
            txt_ids: Text position IDs ``[B, S_txt, 4]`` or
                ``[S_txt, 4]``.
            guidance: Per-batch guidance scales ``[B]`` (float32).

        Returns:
            Tensor ``[B, S_img, patch_size^2 * out_channels]`` in the
            transformer dtype.
        """
        streams = self._embed(
            hidden_states,
            encoder_hidden_states,
            timestep,
            img_ids,
            txt_ids,
            guidance,
        )
        streams = self._run_double_blocks(streams, self.transformer_blocks)
        hidden_states = self._run_single_blocks(streams)
        return self.proj_out(self.norm_out(hidden_states, streams.temb))

    def forward_first_block_cache(
        self,
        hidden_states: Tensor,
        encoder_hidden_states: Tensor,
        timestep: Tensor,
        img_ids: Tensor,
        txt_ids: Tensor,
        guidance: Tensor,
        prev_residual: Tensor,
        prev_output: Tensor,
        residual_threshold: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Run the transformer, skipping its tail when block 0 barely moved.

        Runs the embeddings and the first dual-stream block, then compares
        that block's residual on the first ``prev_residual.shape[1]``
        image tokens with the previous step's (First-Block Cache).  When
        the relative difference is under ``residual_threshold``, the
        remaining blocks are skipped and ``prev_output`` is returned.

        Returns:
            ``(first_block_residual, output)``, both over the first
            ``prev_output.shape[1]`` image tokens.
        """
        streams = self._embed(
            hidden_states,
            encoder_hidden_states,
            timestep,
            img_ids,
            txt_ids,
            guidance,
        )
        first = self._run_double_blocks(streams, self.transformer_blocks[:1])
        num_tokens = prev_residual.shape[1]
        # Every device holds the residual; the cache keeps the first one's.
        residual = (first.hidden_states - streams.hidden_states).local_shards[0]
        first_block_residual = F.rebind(
            residual[:, :num_tokens, :], prev_residual.shape
        )

        def run_remaining_blocks() -> Tensor:
            rest = self._run_double_blocks(first, self.transformer_blocks[1:])
            return self._run_single_blocks(rest)

        def run_postamble(hidden: Tensor, temb: Tensor) -> Tensor:
            output = self.proj_out(self.norm_out(hidden, temb))
            return F.rebind(output[:, :num_tokens, :], prev_output.shape)

        return fbcache_conditional_execution(
            first_block_residual,
            prev_residual,
            prev_output,
            residual_threshold,
            run_remaining_blocks,
            {},
            run_postamble,
            first.temb,
            [
                TensorType(
                    prev_residual.dtype,
                    prev_residual.shape,
                    device=prev_residual.device,
                ),
                TensorType(
                    prev_output.dtype,
                    prev_output.shape,
                    device=prev_output.device,
                ),
            ],
        )

    def _embed(
        self,
        hidden_states: Tensor,
        encoder_hidden_states: Tensor,
        timestep: Tensor,
        img_ids: Tensor,
        txt_ids: Tensor,
        guidance: Tensor,
    ) -> _Streams:
        """Embed both streams, the timestep, guidance and positions."""
        if len(img_ids.shape) == 3:
            img_ids = img_ids[0]
        if len(txt_ids.shape) == 3:
            txt_ids = txt_ids[0]

        # Multiply by 1000 *before* the cast; bf16 rounding on the raw
        # sigma can shift the scaled result by up to 4 ulps for small
        # sigmas.
        timestep = (timestep * 1000.0).cast(hidden_states.dtype)
        guidance = (guidance * 1000.0).cast(hidden_states.dtype)
        temb = self.time_guidance_embed(timestep, guidance)

        # The modulation projections run on the first device. Each fused
        # output goes to the blocks' devices as one tensor, before the split.
        mod_img = self.double_stream_modulation_img.split(
            self._to_blocks(self.double_stream_modulation_img.project(temb))
        )
        mod_txt = self.double_stream_modulation_txt.split(
            self._to_blocks(self.double_stream_modulation_txt.project(temb))
        )
        single_stream_mod = self.single_stream_modulation.split(
            self._to_blocks(self.single_stream_modulation.project(temb))
        )[0]

        hidden_states = self._to_blocks(self.x_embedder(hidden_states))
        encoder_hidden_states = self._to_blocks(
            self.context_embedder(encoder_hidden_states)
        )
        ids = F.concat([txt_ids, img_ids], axis=0)
        # Every attention layer reads the same packed table, so it is built
        # once and sent to the blocks' devices as one tensor.
        image_rotary_emb = self._to_blocks(
            flux2_rope_freqs_cis(*self.pos_embed(ids))
        )
        return _Streams(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            temb=temb,
            double_stream_mod_img=(mod_img[0], mod_img[1]),
            double_stream_mod_txt=(mod_txt[0], mod_txt[1]),
            single_stream_mod=single_stream_mod,
            image_rotary_emb=image_rotary_emb,
        )

    def _run_double_blocks(
        self, streams: _Streams, blocks: Iterable[Flux2TransformerBlock]
    ) -> _Streams:
        """Run dual-stream ``blocks`` over both streams."""
        hidden_states = streams.hidden_states
        encoder_hidden_states = streams.encoder_hidden_states
        for block in blocks:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb_mod_params_img=streams.double_stream_mod_img,
                temb_mod_params_txt=streams.double_stream_mod_txt,
                image_rotary_emb=streams.image_rotary_emb,
            )
        return replace(
            streams,
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
        )

    def _run_single_blocks(self, streams: _Streams) -> Tensor:
        """Join the streams, run the single-stream blocks, keep the image.

        Returns the first device's image stream, where the tail runs.
        """
        num_txt_tokens = streams.encoder_hidden_states.shape[1]
        hidden_states = F.concat(
            [streams.encoder_hidden_states, streams.hidden_states], axis=1
        )
        for single_block in self.single_transformer_blocks:
            hidden_states = single_block(
                hidden_states,
                temb_mod_params=streams.single_stream_mod,
                image_rotary_emb=streams.image_rotary_emb,
            )
        # Every device holds the full state after the last block's
        # allreduce. The tail runs on the first device's copy.
        return hidden_states.local_shards[0][:, num_txt_tokens:, :]
