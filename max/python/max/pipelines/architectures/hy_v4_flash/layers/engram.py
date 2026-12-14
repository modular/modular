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
"""Engram: a hashed n-gram memory added to the residual streams.

One kernel hashes each token's n-grams into a row id per hash head and
gathers the rows. This layer normalizes them per head, and gates one shared
value per residual stream by how well that stream's query matches the
memory's key.

The reference runs these ops on bfloat16 with ``torch.nn.RMSNorm``, which
normalizes in float32, multiplies the weight in float32 and casts once, with
the float32 machine epsilon. :func:`~max.nn.norm.rms_norm` casts before the
weight, so the norms here are written out.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from max import functional as F
from max import tree
from max.dtype import DType
from max.graph import TensorType, TensorValue, ops
from max.nn import Linear, Module
from max.nn.sequential import ModuleList
from max.tensor import Tensor

from ..model_config import HYV4FlashConfig

__all__ = ["EngramBatch", "HYV4FlashEngram"]

_SEED_STRIDE = 10007

# torch.nn.RMSNorm(eps=None) resolves to the float32 epsilon on bfloat16.
_TORCH_RMS_EPS = float(np.finfo(np.float32).eps)


def draw_hash_multipliers(
    seed: int, layer_id: int, compressed_vocab_size: int, num_orders: int
) -> npt.NDArray[np.int64]:
    """Draws the odd multipliers an Engram layer mixes its n-grams with.

    They are drawn as the memory was built: NumPy's default generator seeded
    per layer by its one-based id, bounded so that a product with any
    compressed id stays within int64.
    """
    half_bound = max(1, np.iinfo(np.int64).max // compressed_vocab_size // 2)
    generator = np.random.default_rng(seed + _SEED_STRIDE * layer_id)
    drawn = generator.integers(0, half_bound, size=num_orders, dtype=np.int64)
    return drawn * 2 + 1


class _Weight(Module[..., Tensor]):
    """A parameter named ``weight``, as the checkpoint's norms and scales."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = Tensor.ones([dim])


@tree.dataclass(frozen=True)
class EngramBatch:
    """The batch tensors the hash-and-gather kernel reads."""

    ids: Tensor
    """``[tokens]`` int32 token ids."""
    positions: Tensor
    """``[tokens]`` int64 absolute positions."""
    query_start_loc: Tensor
    """``[requests + 1]`` int32 first row of each request."""
    lookback: Tensor
    """``[requests, max_ngram - 1]`` int32 tokens before each request's
    chunk, newest first, ``-1`` before the start of the sequence."""


@F.functional
def _hash_gather_rows(
    ids: TensorValue,
    positions: TensorValue,
    query_start_loc: TensorValue,
    lookback: TensorValue,
    token_map: TensorValue,
    multipliers: TensorValue,
    primes: TensorValue,
    offsets: TensorValue,
    weight: TensorValue,
    scales: TensorValue,
    *,
    pad_id: int,
    max_ngram: int,
    heads: int,
    row_dim: int,
) -> TensorValue:
    """Hashes the n-grams of every token and gathers their table rows."""
    return ops.custom(
        "engram.hash_gather_rows",
        device=ids.device,
        values=[
            ids,
            positions,
            query_start_loc,
            lookback,
            token_map,
            multipliers,
            primes,
            offsets,
            weight,
            scales,
        ],
        out_types=[
            TensorType(
                DType.bfloat16,
                [ids.shape[0], (max_ngram - 1) * heads, row_dim],
                device=ids.device,
            )
        ],
        parameters={
            "pad_id": pad_id,
            "max_ngram": max_ngram,
            "heads": heads,
            "row_dim": row_dim,
            "bf16_table": True,
        },
    )[0].tensor


@F.functional
def _engram_gate(
    hidden: TensorValue,
    kv: TensorValue,
    norm_query: TensorValue,
    norm_key: TensorValue,
    pre_gamma: TensorValue,
    scales: TensorValue,
    token_mask: TensorValue,
    *,
    epsilon: float,
) -> TensorValue:
    """Adds the Engram branch to the residual streams of the owning tokens."""
    return ops.custom(
        "engram.gate_hy4",
        device=hidden.device,
        values=[
            hidden,
            kv,
            norm_query,
            norm_key,
            pre_gamma,
            scales,
            token_mask,
        ],
        out_types=[hidden.type],
        parameters={"epsilon": epsilon},
    )[0].tensor


def _rms_norm(x: Tensor, weight: Tensor | None = None) -> Tensor:
    """Applies ``torch.nn.RMSNorm(eps=None)`` to bfloat16 ``x``."""
    xf = x.cast(DType.float32)
    out = xf * F.rsqrt(F.mean(xf * xf, axis=-1) + _TORCH_RMS_EPS)
    if weight is not None:
        out = out * weight.cast(DType.float32)
    return out.cast(x.dtype)


class HYV4FlashEngram(Module[..., Tensor]):
    """The Engram block of one decoder layer.

    Args:
        config: The model config.
        layer_idx: The zero-based decoder layer.
    """

    def __init__(self, config: HYV4FlashConfig, layer_idx: int) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        self.num_heads = config.engram_num_heads
        self.head_dim = config.engram_head_dim
        size = self.num_heads * self.head_dim
        self.pad_id = config.engram_pad_id
        self.max_ngram = config.engram_max_ngram_size
        self.heads_per_order = config.engram_n_head_per_ngram

        table = config.engram_lookup_table
        assert table is not None
        moduli = np.asarray(
            config.engram_head_vocab_sizes[layer_idx + 1], dtype=np.int64
        )
        # The hash of a head lands in the rows after those of the heads
        # before it.
        self._token_map = np.ascontiguousarray(table, dtype=np.int32)
        self._pad_compressed = int(table[self.pad_id])
        self._primes = moduli
        self._offsets = np.concatenate([[0], np.cumsum(moduli)[:-1]]).astype(
            np.int64
        )
        self._multipliers = draw_hash_multipliers(
            config.engram_seed,
            layer_idx + 1,
            int(table.max()) + 1,
            self.max_ngram,
        )

        self.lookup_per_head_norms = ModuleList(
            _Weight(self.head_dim) for _ in range(self.num_heads)
        )
        self.value_proj = Linear(size, self.hidden_size, bias=True)
        self.key_projs = ModuleList(
            Linear(size, self.hidden_size, bias=True)
            for _ in range(self.hc_mult)
        )
        self.norm_key = ModuleList(
            _Weight(self.hidden_size) for _ in range(self.hc_mult)
        )
        self.norm_query = ModuleList(
            _Weight(self.hidden_size) for _ in range(self.hc_mult)
        )
        self.unified_pre_gamma = Tensor.ones([self.hidden_size])
        self.unified_per_hc_scales = ModuleList(
            _Weight(self.hidden_size) for _ in range(self.hc_mult)
        )

    def forward(
        self, streams: Tensor, batch: EngramBatch, table: Tensor
    ) -> Tensor:
        """Returns the streams with the Engram branch added.

        Args:
            streams: ``[tokens, hc_mult, hidden_size]`` bfloat16.
            batch: The tensors the kernel hashes the tokens from.
            table: ``[rows, head_dim]`` bfloat16 rows of every hash head, in
                pinned host memory.
        """
        # On several devices each device hashes and gathers from the one host
        # table, and every device computes the same streams.
        device = streams.mesh
        owns = batch.ids != self.pad_id
        # With a bf16 table the kernel snaps each gathered row to E4M3 itself
        # and reads no scales.
        no_scales = Tensor(np.zeros(0, np.float32), device=device).cast(
            DType.bfloat16
        )
        embedded = _hash_gather_rows(
            batch.ids,
            batch.positions,
            batch.query_start_loc,
            batch.lookback,
            Tensor(self._token_map, device=device),
            Tensor(self._multipliers, device=device),
            Tensor(self._primes, device=device),
            Tensor(self._offsets, device=device),
            table,
            no_scales,
            pad_id=self._pad_compressed,
            max_ngram=self.max_ngram,
            heads=self.heads_per_order,
            row_dim=self.head_dim,
        ).rebind_mapping(streams.mapping)

        head_weights = F.stack(
            [norm.weight for norm in self.lookup_per_head_norms], axis=0
        )
        normed = _rms_norm(embedded, head_weights)
        flat = normed.reshape(
            [streams.shape[0], self.num_heads * self.head_dim]
        )

        kv_weight = F.concat(
            [proj.weight for proj in self.key_projs] + [self.value_proj.weight]
        )
        kv_bias = F.concat(
            [proj.bias for proj in self.key_projs] + [self.value_proj.bias]
        )
        return _engram_gate(
            streams,
            flat @ kv_weight.T + kv_bias,
            F.stack([norm.weight for norm in self.norm_query]),
            F.stack([norm.weight for norm in self.norm_key]),
            self.unified_pre_gamma,
            F.stack([scale.weight for scale in self.unified_per_hc_scales]),
            owns,
            epsilon=_TORCH_RMS_EPS,
        ).rebind_mapping(streams.mapping)
