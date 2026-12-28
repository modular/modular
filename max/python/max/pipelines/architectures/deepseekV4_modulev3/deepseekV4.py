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
"""The DeepSeek-V4-Flash decoder on ModuleV3."""

from __future__ import annotations

from max import functional as F
from max.dtype import DType
from max.nn import Embedding, Linear, Module
from max.nn.kv_cache import KVCacheParamInterface
from max.nn.sequential import ModuleList
from max.pipelines.lib.output_tail import (
    LogitRowsArg,
    LogitsHead,
    TailOutputs,
    TapRecorder,
    unified_tail,
)
from max.tensor import Tensor, default_dtype
from max.tensor.sharding import DeviceMapping, DeviceMesh

from .layers import (
    DeepseekV4Attention,
    DeepseekV4Cache,
    DeepseekV4MoE,
    DeepseekV4RMSNorm,
    LayerIndex,
    PendingPost,
    RaggedRows,
    Streams,
    expand_copies,
    hc_head,
    hc_merge,
    hc_pre_norm,
    hyper_connection,
)
from .model_config import DeepseekV4Config

__all__ = ["DeepseekV4", "DeepseekV4Block"]


class DeepseekV4Block(Module[..., PendingPost]):
    """One decoder block: mHC-wrapped attention, then mHC-wrapped MoE."""

    def __init__(
        self, config: DeepseekV4Config, layer_idx: int, max_seq_len: int
    ) -> None:
        super().__init__()
        self.attn = DeepseekV4Attention(config, layer_idx, max_seq_len)
        self.ffn = DeepseekV4MoE(config, layer_idx)
        self.attn_norm = DeepseekV4RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.norm_dtype
        )
        self.ffn_norm = DeepseekV4RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.norm_dtype
        )
        # float32 mixer weights: the Sinkhorn chain is not safe in bf16.
        with default_dtype(DType.float32):
            self.hc_attn = hyper_connection(config)
            self.hc_ffn = hyper_connection(config)

    def forward(
        self,
        x: Streams,
        rows: RaggedRows,
        token_ids: Tensor,
        cache: DeepseekV4Cache,
        index: LayerIndex,
    ) -> PendingPost:
        """Streams in, this block's FFN write-back out, still pending.

        ``x`` is ``[T, hc, d]`` or the previous block's pending write-back,
        which this block's first site fuses. ``post`` and ``comb`` are read
        off the stream before each sublayer runs, so they describe the
        incoming stream, not the outgoing one. ``token_ids`` ``[T]`` feed
        hash routing.
        """
        residual, h, post, comb = hc_pre_norm(x, self.hc_attn, self.attn_norm)
        h = self.attn(h, rows, cache, index)
        # The heads' partial sums, completed before the (whole) mHC merge.
        h = h.to(DeviceMapping.replicated(h.mesh))
        residual, h, post, comb = hc_pre_norm(
            PendingPost(h, residual, post, comb), self.hc_ffn, self.ffn_norm
        )
        h = self.ffn(h, token_ids)
        return PendingPost(h, residual, post, comb)


class DeepseekV4(Module[..., TailOutputs]):
    """DeepSeek-V4-Flash with the flattened cache inputs unpacked."""

    def __init__(
        self,
        config: DeepseekV4Config,
        kv_params: KVCacheParamInterface,
        mesh: DeviceMesh,
    ) -> None:
        super().__init__()
        self.config = config
        self.kv_params = kv_params
        self.mesh = mesh
        self.embed = Embedding(config.vocab_size, dim=config.hidden_size)
        self.layers = ModuleList[DeepseekV4Block](
            [
                DeepseekV4Block(config, layer_idx, config.max_seq_len)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = DeepseekV4RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.norm_dtype
        )
        # The final mHC contraction; flat names, as the checkpoint has them.
        hc = config.hc_mult
        self.hc_head_fn = Tensor.zeros(
            [hc, hc * config.hidden_size], dtype=DType.float32
        )
        self.hc_head_base = Tensor.zeros([hc], dtype=DType.float32)
        self.hc_head_scale = Tensor.zeros([1], dtype=DType.float32)
        # Stored dtype, not float32: see the V2 ``head_logits``.
        self.head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        tokens: Tensor,
        logit_rows: LogitRowsArg,
        input_row_offsets: Tensor,
        *variadic_args: Tensor,
    ) -> TailOutputs:
        """Runs the trunk and the head over the host's rows."""
        if self.mesh.num_devices > 1:
            tokens = F.distributed_broadcast(tokens, self.mesh)
            input_row_offsets = F.distributed_broadcast(
                input_row_offsets, self.mesh
            )
        else:
            # The broadcast needs signal buffers, which only a multi-device
            # run allocates; onto one device it is a placement change.
            tokens = tokens.to(self.mesh)
            input_row_offsets = input_row_offsets.to(self.mesh)
        cache = DeepseekV4Cache.from_inputs(
            self.config, self.kv_params, variadic_args, tokens.mapping
        )
        rows = RaggedRows.build(
            input_row_offsets,
            cache.cache_lengths,
            tokens.shape[0],
            self.config.window_ratios,
        )

        h: Streams = expand_copies(self.embed(tokens), self.config.hc_mult)
        for block in self.layers:
            h = block(h, rows, tokens, cache, block.attn.layer_index())
        h = hc_head(
            hc_merge(h),
            self.hc_head_fn,
            self.hc_head_scale,
            self.hc_head_base,
            self.config.rms_norm_eps,
            self.config.hc_eps,
        )
        return unified_tail(
            h,
            logit_rows,
            TapRecorder(()),
            LogitsHead(norm=self._head_norm, project=self._logits),
            input_row_offsets=input_row_offsets,
        )

    def _head_norm(self, rows: Tensor) -> Tensor:
        """Returns ``rows`` normed, in the head's dtype."""
        return self.norm(rows).cast(self.head.weight.dtype)

    def _logits(self, normed: Tensor) -> Tensor:
        """Returns the logits of normed hidden-state rows, unconverted."""
        # The head is replicated, so every device computes the whole logits
        # and the tail reads the first device's, then converts them.
        return normed @ self.head.weight.T
