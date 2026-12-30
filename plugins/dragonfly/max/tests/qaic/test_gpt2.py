# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""End-to-end GPT-2 graph tests on the Dragonfly accelerator.

Per-layer tests (`mlp`, `attention`, `block`) build a single Module on Dragonfly,
load random fp16 weights, and compare against a pure-numpy reference.

The `float16_bin` end-to-end test loads the real GPT-2 small HuggingFace
checkpoint from `gpt2.bin` and runs greedy decode. The `long_prompt` test
greedy-decodes 128 tokens from a long prompt through the KV-cached fused layer,
parametrized over model size and prompt length (see `conftest.py`'s `--ci`
flag for the reduced CI matrix).
"""

from __future__ import annotations

import json
import math
import os
import struct
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import max.functional as F
import numpy as np
from max.driver import CPU, Accelerator, Device
from max.dtype import DType
from max.graph import BufferType, DeviceRef, Dim, DimLike, TensorValue
from max.nn import (
    Embedding,
    LayerNorm,
    Linear,
    Module,
    Sequential,
)
from max.tensor.tensor import (
    Tensor,
    TensorType,
    default_device,
    default_dtype,
)

# Path to the plugin's qaic kernels source tree. Threaded into
# `Module.compile(..., custom_extensions=[...])` so the graph compiler can
# resolve `mo.matmul`, `mo.composite.reduce.layer_norm`, `masked_flash_attention_gpu`,
# `fused_attention`, `fused_transformer_layer`, and `fused_post_mha` to their
# Dragonfly overlays.


@dataclass
class GPT2Config:
    vocab_size: int = 128
    n_positions: int = 32
    n_embd: int = 64
    n_layer: int = 2
    n_head: int = 4
    n_inner: int | None = None
    layer_norm_epsilon: float = 1e-5
    # When True (default), LayerNorm runs in the input dtype. Set False for
    # float16 on CPU: fp16 variance can underflow to zero in deep networks,
    # collapsing logits. False upcasts to float32 for the reduction and casts
    # back, which is safe on CPU but would add float32 ops to the Dragonfly graph.
    layernorm_keep_dtype: bool = True
    # Selects how each transformer block is lowered onto Dragonfly. All three modes
    # share the same parameter names, so one ``state_dict`` (and the same numpy
    # reference) drives them all:
    #   "none"  -> ``GPT2Block``: plain primitive ops. Attention is fused by the
    #              graph compiler into ``masked_flash_attention_gpu`` (SDPA core
    #              only); c_attn/c_proj/bias/LN/MLP stay as separate launches.
    #   "block" -> ``GPT2BlockFused``: ``ln_1`` + ``fused_attention`` (whole
    #              attention block: c_attn + split + SDPA + c_proj in one launch)
    #              + ``fused_post_mha`` (residual1 + LN2 + MLP + residual2 in one
    #              launch). ~3 launches/layer.
    #   "layer" -> ``GPT2BlockFusedLayer``: the ENTIRE block in a single
    #              ``fused_transformer_layer`` launch (LN1 + MHA + residual1 +
    #              LN2 + MLP + residual2). 1 launch/layer (~17 cmd-buffers/fwd
    #              total), matching the hand-written ``main.mojo`` (15). Works
    #              with the @no_inline composed kernels. Used by the long-prompt
    #              test, which runs the KV-cached decode loop on this path.
    fusion_mode: str = "none"
    # When True, ``GPT2LMHeadModel.forward`` returns the int64 argmax of the
    # last-position logits instead of the full ``(B, S, V)`` fp16 tensor. Cuts
    # the per-decode-step CPU sync from 100 KB to 8 bytes and pushes the
    # argmax of a 50K-element vector onto Dragonfly, where it folds into the graph.
    greedy_argmax: bool = False


class GPT2MLP(Module):  # type: ignore[type-arg]
    def __init__(self, intermediate_size: int, config: GPT2Config) -> None:
        embed_dim = config.n_embd
        self.c_fc = Linear(embed_dim, intermediate_size, bias=True)
        self.c_proj = Linear(intermediate_size, embed_dim, bias=True)

    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_states = self.c_fc(hidden_states)
        hidden_states = F.gelu(hidden_states, approximate="tanh")
        hidden_states = self.c_proj(hidden_states)
        return hidden_states


@F.functional
def causal_mask(
    sequence_length: DimLike,
    num_tokens: DimLike,
    *,
    dtype: DType,
    device: Device,
) -> Tensor:
    n = Dim(sequence_length) + num_tokens
    mask = Tensor(float("-inf"), dtype=dtype, device=device)
    mask = F.broadcast_to(mask, shape=(sequence_length, n))
    return F.band_part(mask, num_lower=None, num_upper=0, exclude=True)


class GPT2MultiHeadAttention(Module):  # type: ignore[type-arg]
    def __init__(self, config: GPT2Config) -> None:
        self.embed_dim = config.n_embd
        self.num_heads = config.n_head
        self.head_dim = self.embed_dim // self.num_heads
        self.split_size = self.embed_dim

        self.c_attn = Linear(self.embed_dim, 3 * self.embed_dim, bias=True)
        self.c_proj = Linear(self.embed_dim, self.embed_dim, bias=True)

    def _attn(
        self,
        query: Tensor | TensorValue,
        key: Tensor | TensorValue,
        value: Tensor | TensorValue,
    ) -> Tensor | TensorValue:
        attn_weights = query @ key.transpose(-1, -2)
        attn_weights = attn_weights / math.sqrt(int(value.shape[-1]))

        seq_len = query.shape[-2]
        mask = causal_mask(seq_len, 0, dtype=query.dtype, device=query.device)
        attn_weights = attn_weights + mask

        attn_weights = F.softmax(attn_weights)
        return attn_weights @ value

    def _split_heads(
        self, tensor: Tensor | TensorValue, num_heads: int, head_size: int
    ) -> Tensor | TensorValue:
        new_shape = list(tensor.shape[:-1]) + [num_heads, head_size]
        return tensor.reshape(new_shape).transpose(-3, -2)

    def _merge_heads(
        self, tensor: Tensor | TensorValue, num_heads: int, head_size: int
    ) -> Tensor | TensorValue:
        tensor = tensor.transpose(-3, -2)
        new_shape = list(tensor.shape[:-2]) + [num_heads * head_size]
        return tensor.reshape(new_shape)

    def forward(self, hidden_states: Tensor) -> Tensor:
        qkv = self.c_attn(hidden_states)
        split = F.split(
            qkv,
            [self.split_size, self.split_size, self.split_size],
            axis=2,
        )
        query = cast(Tensor | TensorValue, split[0])
        key = cast(Tensor | TensorValue, split[1])
        value = cast(Tensor | TensorValue, split[2])

        query = self._split_heads(query, self.num_heads, self.head_dim)
        key = self._split_heads(key, self.num_heads, self.head_dim)
        value = self._split_heads(value, self.num_heads, self.head_dim)

        attn_output = self._attn(query, key, value)
        attn_output = self._merge_heads(
            attn_output, self.num_heads, self.head_dim
        )
        return cast(Tensor, self.c_proj(cast(Tensor, attn_output)))


class GPT2Block(Module):  # type: ignore[type-arg]
    def __init__(self, config: GPT2Config) -> None:
        hidden_size = config.n_embd
        inner_dim = (
            config.n_inner if config.n_inner is not None else 4 * hidden_size
        )
        self.ln_1 = LayerNorm(
            hidden_size,
            eps=config.layer_norm_epsilon,
            keep_dtype=config.layernorm_keep_dtype,
        )
        self.attn = GPT2MultiHeadAttention(config)
        self.ln_2 = LayerNorm(
            hidden_size,
            eps=config.layer_norm_epsilon,
            keep_dtype=config.layernorm_keep_dtype,
        )
        self.mlp = GPT2MLP(inner_dim, config)

    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_states = self.attn(self.ln_1(hidden_states)) + hidden_states
        hidden_states = self.mlp(self.ln_2(hidden_states)) + hidden_states
        return hidden_states


class GPT2BlockFused(GPT2Block):  # type: ignore[type-arg]
    """``fusion_mode="block"`` variant — ~3 device launches per layer.

    Per layer: ``ln_1`` (graph) -> ``fused_attention`` (the whole attention
    block — c_attn + QKV split + per-head SDPA + c_proj — in one launch) ->
    ``fused_post_mha`` (residual1 + LN2 + MLP + residual2 in one launch). On
    this path the graph-compiler ``masked_flash_attention_gpu`` pattern does
    NOT fire, because ``fused_attention`` is emitted directly and already owns
    the SDPA core.

    Shares parameters byte-for-byte with ``GPT2Block`` so the same state dict
    (and numpy reference) drive both paths.
    """

    def forward(self, hidden_states: Tensor) -> Tensor:
        residual_in = hidden_states
        normed = self.ln_1(hidden_states)

        # ``Linear.weight`` stores ``[out, in]``; the kernel expects
        # ``[in, out]`` row-major, so transpose the last two dims.
        out_type = TensorType(
            dtype=residual_in.dtype,
            shape=residual_in.shape,
            device=residual_in.device,
        )
        # Attention block (c_attn + SDPA + c_proj) fused into one launch.
        mha_out = F.custom(
            name="fused_attention",
            device=residual_in.device,
            values=[
                normed,
                self.attn.c_attn.weight,
                self.attn.c_attn.bias,
                self.attn.c_proj.weight,
                self.attn.c_proj.bias,
            ],
            out_types=[out_type],
        )[0]
        return F.custom(
            name="fused_post_mha",
            device=residual_in.device,
            values=[
                residual_in,
                mha_out,
                self.ln_2.weight,
                self.ln_2.bias,
                self.mlp.c_fc.weight,
                self.mlp.c_fc.bias,
                self.mlp.c_proj.weight,
                self.mlp.c_proj.bias,
            ],
            out_types=[out_type],
        )[0]


class GPT2BlockFusedLayer(GPT2Block):  # type: ignore[type-arg]
    """``fusion_mode="layer"`` variant: the ENTIRE block in ONE KV-cached launch.

    Calls ``fused_transformer_layer`` (LN1 + MHA + residual1 + LN2 + MLP +
    residual2), which projects the new tokens' QKV into ``kv_cache`` at the
    current position and attends over the whole cache. Prefill passes the
    prompt with ``current_t = 0``; decode passes one token with the cache
    carrying the history, so per-token cost is ~flat. ``kv_window`` conveys the
    runtime ``kv_len`` (= current_t + q_len) via its length.

    The composed sub-kernels are ``@no_inline`` (inlining the whole matmul
    chain into one kernel hangs; keeping each step a separate device function,
    see ``fused_layer.mojo``, fixes it).
    """

    def forward(
        self, hidden_states: Tensor, kv_cache: Tensor, kv_window: Tensor
    ) -> Tensor:
        # ``Linear.weight`` stores ``[out, in]``; the kernel expects
        # ``[in, out]`` row-major, so transpose the last two dims.
        out_type = TensorType(
            dtype=hidden_states.dtype,
            shape=hidden_states.shape,
            device=hidden_states.device,
        )
        return F.inplace_custom(
            name="fused_transformer_layer",
            device=hidden_states.device,
            values=[
                hidden_states,
                self.ln_1.weight,
                self.ln_1.bias,
                self.attn.c_attn.weight,
                self.attn.c_attn.bias,
                self.attn.c_proj.weight,
                self.attn.c_proj.bias,
                self.ln_2.weight,
                self.ln_2.bias,
                self.mlp.c_fc.weight,
                self.mlp.c_fc.bias,
                self.mlp.c_proj.weight,
                self.mlp.c_proj.bias,
                # Pass the cache as a BufferValue so the op is recognized as
                # in-place (a plain Tensor coerces to TensorValue and the graph
                # rejects an in-place op with no buffer operand).
                kv_cache.__buffervalue__(),
                kv_window,
            ],
            out_types=[out_type],
        )[0]


class GPT2Model(Module):  # type: ignore[type-arg]
    def __init__(self, config: GPT2Config) -> None:
        self.wte = Embedding(config.vocab_size, dim=config.n_embd)
        self.wpe = Embedding(config.n_positions, dim=config.n_embd)
        _BLOCK_BY_MODE = {
            "none": GPT2Block,
            "block": GPT2BlockFused,
            "layer": GPT2BlockFusedLayer,
        }
        if config.fusion_mode not in _BLOCK_BY_MODE:
            raise ValueError(
                "fusion_mode must be one of "
                f"{sorted(_BLOCK_BY_MODE)}; got {config.fusion_mode!r}"
            )
        block_cls = _BLOCK_BY_MODE[config.fusion_mode]
        self.h = Sequential(*(block_cls(config) for _ in range(config.n_layer)))
        self.ln_f = LayerNorm(
            config.n_embd,
            eps=config.layer_norm_epsilon,
            keep_dtype=config.layernorm_keep_dtype,
        )

    def forward(
        self,
        input_ids: Tensor,
        position_ids: Tensor | None = None,
        kv_window: Tensor | None = None,
        *kv_caches: Tensor,
    ) -> Tensor:
        # KV-cached path (``fusion_mode="layer"``): explicit positions, one
        # per-layer cache buffer threaded through each block. Selected by the
        # caller passing ``position_ids`` (and ``kv_window`` + ``kv_caches``).
        if position_ids is not None:
            assert kv_window is not None
            x = self.wte(input_ids) + self.wpe(position_ids)
            for i in range(len(self.h)):
                x = self.h[i](x, kv_caches[i], kv_window)
            return self.ln_f(x)

        # No-KV path (``fusion_mode="none"``/``"block"``): positions are 0..S-1
        # and each block is unary.
        _, seq_length = input_ids.shape
        tok_embeds = self.wte(input_ids)
        pos_embeds = self.wpe(
            Tensor.arange(
                seq_length, dtype=input_ids.dtype, device=input_ids.device
            )
        )
        x = tok_embeds + pos_embeds
        x = self.h(x)
        return self.ln_f(x)


class GPT2LMHeadModel(Module):  # type: ignore[type-arg]
    def __init__(self, config: GPT2Config) -> None:
        self.config = config
        self.transformer = GPT2Model(config)
        self.lm_head = Linear(config.n_embd, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids: Tensor,
        position_ids: Tensor | None = None,
        kv_window: Tensor | None = None,
        *kv_caches: Tensor,
    ) -> Tensor:
        if position_ids is not None:
            # KV-cached path: return last-position logits; argmax runs host-side
            # (on-device argmax lowers to a topk GPU kernel unsupported on Dragonfly).
            h = self.transformer(input_ids, position_ids, kv_window, *kv_caches)
            return self.lm_head(h)[:, -1, :]

        logits = self.lm_head(self.transformer(input_ids))
        if self.config.greedy_argmax:
            # Last-position argmax stays on device; caller copies 8 bytes per
            # decode step instead of ``vocab_size`` fp16 values.
            return F.argmax(logits[:, -1, :], axis=-1)
        return logits


# Path to the float16 .bin export of the HuggingFace ``gpt2`` checkpoint.
# Produced by ``max/tests/data/gpt2/export_gpt2_weights.py``.
# Set the ``GPT2_BIN_PATH`` environment variable to point at the export;
# otherwise fall back to the in-repo location resolved relative to this file so
# the tests work regardless of where the repo is checked out.
_DEFAULT_GPT2_BIN_PATH = (
    Path(__file__).resolve().parent / "data" / "models" / "gpt2.bin"
)
_GPT2_BIN_PATH = Path(os.environ.get("GPT2_BIN_PATH", _DEFAULT_GPT2_BIN_PATH))


# Real GPT-2 configs matching the standard HuggingFace checkpoints. All four
# sizes share vocab_size=50257, n_positions=1024, and head_dim=64
# (n_embd / n_head); they differ only in depth and width.
_GPT2_SMALL = GPT2Config(
    vocab_size=50257,
    n_positions=1024,
    n_embd=768,
    n_layer=12,
    n_head=12,
)

_GPT2_MEDIUM = GPT2Config(
    vocab_size=50257,
    n_positions=1024,
    n_embd=1024,
    n_layer=24,
    n_head=16,
)

_GPT2_LARGE = GPT2Config(
    vocab_size=50257,
    n_positions=1024,
    n_embd=1280,
    n_layer=36,
    n_head=20,
)

_GPT2_XL = GPT2Config(
    vocab_size=50257,
    n_positions=1024,
    n_embd=1600,
    n_layer=48,
    n_head=25,
)

# Tiny config for fast component tests.
_TINY = GPT2Config(
    vocab_size=128,
    n_positions=32,
    n_embd=64,
    n_layer=2,
    n_head=4,
)


def _gelu_tanh_numpy(x: np.ndarray) -> np.ndarray:
    """GELU activation with ``approximate='tanh'`` (matches ``F.gelu``)."""
    # The math runs in fp32 to avoid fp16 overflow in the cube term, then is
    # cast back. Dragonfly runs this purely in fp16; the difference is bounded by
    # the loose test tolerance.
    x32 = x.astype(np.float32)
    inner = np.sqrt(2.0 / np.pi) * (x32 + 0.044715 * x32**3)
    return (0.5 * x32 * (1.0 + np.tanh(inner))).astype(x.dtype)


def _layer_norm_numpy(
    x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float
) -> np.ndarray:
    """LayerNorm over the last dim, with fp32 reduction for stability."""
    x32 = x.astype(np.float32)
    mean = x32.mean(axis=-1, keepdims=True)
    var = x32.var(axis=-1, keepdims=True)
    normed = ((x32 - mean) / np.sqrt(var + eps)).astype(x.dtype)
    return normed * weight + bias


def _softmax_numpy(x: np.ndarray) -> np.ndarray:
    """Softmax over the last dim, max-subtracted for stability."""
    shifted = x - x.max(axis=-1, keepdims=True)
    exp = np.exp(shifted.astype(np.float32)).astype(x.dtype)
    return exp / exp.sum(axis=-1, keepdims=True)


def _gpt2_mlp_numpy(
    x: np.ndarray, state: Mapping[str, np.ndarray], _config: GPT2Config
) -> np.ndarray:
    """Numpy reference for ``GPT2MLP.forward``. Linear weights are [out, in]."""
    h = x @ state["c_fc.weight"].T + state["c_fc.bias"]
    h = _gelu_tanh_numpy(h)
    return h @ state["c_proj.weight"].T + state["c_proj.bias"]


def _gpt2_attention_numpy(
    x: np.ndarray, state: Mapping[str, np.ndarray], config: GPT2Config
) -> np.ndarray:
    """Numpy reference for ``GPT2MultiHeadAttention.forward``.

    Matches the experimental.nn module's layout: ``c_attn`` outputs ``[B, S, 3E]``,
    which is split into Q/K/V each ``[B, S, E]``; each is reshaped to
    ``[B, S, H, D]`` then transposed to ``[B, H, S, D]`` for the attention math.
    """
    batch, seq_len, embed_dim = x.shape
    head_dim = embed_dim // config.n_head

    qkv = x @ state["c_attn.weight"].T + state["c_attn.bias"]
    q_, k_, v_ = np.split(qkv, 3, axis=2)

    def split_heads(t: np.ndarray) -> np.ndarray:
        return t.reshape(batch, seq_len, config.n_head, head_dim).transpose(
            0, 2, 1, 3
        )

    q = split_heads(q_)
    k = split_heads(k_)
    v = split_heads(v_)

    scores = (q @ k.swapaxes(-1, -2)) / np.sqrt(head_dim)
    causal = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=x.dtype), k=1)
    scores = scores + causal

    attn = _softmax_numpy(scores)
    out = attn @ v
    merged = out.transpose(0, 2, 1, 3).reshape(batch, seq_len, embed_dim)
    return merged @ state["c_proj.weight"].T + state["c_proj.bias"]


def _gpt2_block_numpy(
    x: np.ndarray, state: Mapping[str, np.ndarray], config: GPT2Config
) -> np.ndarray:
    """Numpy reference for ``GPT2Block.forward``."""
    eps = config.layer_norm_epsilon
    h = _layer_norm_numpy(x, state["ln_1.weight"], state["ln_1.bias"], eps)
    attn_state = {
        k[len("attn.") :]: v for k, v in state.items() if k.startswith("attn.")
    }
    x = x + _gpt2_attention_numpy(h, attn_state, config)

    h = _layer_norm_numpy(x, state["ln_2.weight"], state["ln_2.bias"], eps)
    mlp_state = {
        k[len("mlp.") :]: v for k, v in state.items() if k.startswith("mlp.")
    }
    return x + _gpt2_mlp_numpy(h, mlp_state, config)


def _assert_dragonfly_matches_reference(
    factory: Callable[[], Module],
    reference_fn: Callable[
        [np.ndarray, Mapping[str, np.ndarray], GPT2Config], np.ndarray
    ],
    config: GPT2Config,
    seed: int,
    dragonfly_dev: Device,
    rtol: float = 5e-2,
    atol: float = 2.0,
) -> None:
    """Build the module on Dragonfly, snapshot weights, run both Dragonfly and a pure-numpy
    reference on the same input, and assert the outputs agree.

    Tolerances are deliberately loose: fp16 accumulation through the full
    Dragonfly chain (Linear + Dragonfly-fused-attention + Linear + ...) drifts more
    than the per-kernel paths, where `rtol=atol=1e-2` is enough. Tightening
    requires either an fp16 numpy reference path (matching Dragonfly's
    bit-by-bit accumulation), or shorter test chains that exercise one
    bringup-stage piece at a time.

    A CPU MAX path can't be used here: the plugin's MOGGKernelAPI overlay
    routes ``mo.matmul`` and friends through Dragonfly-only kernels with no target
    fallback, so compiling the same Module on CPU errors at runtime. The
    numpy reference avoids the overlay entirely and gives a deterministic
    fp16 golden.
    """
    with F.lazy(), default_device(dragonfly_dev), default_dtype(DType.float16):
        dragonfly_model = factory()

        # Generate deterministic Xavier-scaled fp16 weights from numpy. Lazy
        # parameters carry static shape/dtype, so introspection here does not
        # trigger realization. Linear's default init has std=1 which would
        # saturate softmax; Xavier (std=1/sqrt(fan_in)) keeps activations at
        # unit scale so the numpy reference and Dragonfly agree under fp16 rounding.
        weight_rng = np.random.default_rng(seed=seed)
        state_np: dict[str, np.ndarray] = {}
        for name, t in dragonfly_model.parameters:
            shape = tuple(int(d) for d in t.shape)
            arr = weight_rng.standard_normal(shape).astype(np.float16)
            if name.endswith(".weight") and arr.ndim == 2:
                fan_in = arr.shape[1]
                arr = (arr / np.sqrt(fan_in).astype(np.float16)).astype(
                    arr.dtype
                )
            state_np[name] = arr

        dragonfly_model.load_state_dict(state_np)
        dragonfly_model.to(dragonfly_dev)

    input_type = TensorType(
        dtype=DType.float16,
        shape=("batch", "seq_len", config.n_embd),
        device=dragonfly_dev,
    )
    # Weights are passed at compile time so we never call load_state_dict /
    # .to(dev) on eager weight tensors. Module.compile threads
    # custom_extensions into Graph(...) construction.
    dragonfly_compiled = dragonfly_model.compile(
        input_type,
    )

    # Separate RNG for the input so it doesn't depend on how many draws the
    # weight RNG consumed.
    input_rng = np.random.default_rng(seed=seed + 10_000)
    x = input_rng.standard_normal((1, 8, config.n_embd)).astype(np.float16)

    dragonfly_out = dragonfly_compiled(Tensor.from_dlpack(x).to(dragonfly_dev))
    dragonfly_np = np.from_dlpack(dragonfly_out.to(CPU()))
    ref_np = reference_fn(x, state_np, config)

    assert not np.any(np.isnan(dragonfly_np)), "Dragonfly output contains NaN"
    assert not np.any(np.isinf(dragonfly_np)), "Dragonfly output contains Inf"
    np.testing.assert_allclose(dragonfly_np, ref_np, rtol=rtol, atol=atol)


def _load_bin_weights(model: GPT2LMHeadModel, path: Path) -> None:
    """Load weights from the custom float16 .bin format into the model.

    Layout written by export_gpt2_weights.py:
      - 5 x int32 header: n_embd, n_layer, n_head, vocab_size, n_positions
      - float16 tensors: wte, wpe, then per-layer, then ln_f
      - lm_head is weight-tied to wte (not saved separately)

    Conv1D keys are stored [in, out] by HuggingFace; transposed to [out, in]
    for our Linear which stores [out_dim, in_dim].
    """
    with open(path, "rb") as f:
        n_embd, n_layer, _n_head, vocab_size, n_positions = struct.unpack(
            "iiiii", f.read(20)
        )
        inner_dim = 4 * n_embd

        def _read(shape: tuple[int, ...]) -> np.ndarray:
            count = 1
            for d in shape:
                count *= d
            return (
                np.frombuffer(f.read(count * 2), dtype=np.float16)
                .reshape(shape)
                .copy()
            )

        state: dict[str, np.ndarray] = {}
        state["transformer.wte.weight"] = _read((vocab_size, n_embd))
        state["transformer.wpe.weight"] = _read((n_positions, n_embd))

        for i in range(n_layer):
            p = f"transformer.h.{i}"
            state[f"{p}.ln_1.weight"] = _read((n_embd,))
            state[f"{p}.ln_1.bias"] = _read((n_embd,))
            state[f"{p}.attn.c_attn.weight"] = _read(
                (n_embd, 3 * n_embd)
            ).T.copy()
            state[f"{p}.attn.c_attn.bias"] = _read((3 * n_embd,))
            state[f"{p}.attn.c_proj.weight"] = _read((n_embd, n_embd)).T.copy()
            state[f"{p}.attn.c_proj.bias"] = _read((n_embd,))
            state[f"{p}.ln_2.weight"] = _read((n_embd,))
            state[f"{p}.ln_2.bias"] = _read((n_embd,))
            state[f"{p}.mlp.c_fc.weight"] = _read((n_embd, inner_dim)).T.copy()
            state[f"{p}.mlp.c_fc.bias"] = _read((inner_dim,))
            state[f"{p}.mlp.c_proj.weight"] = _read(
                (inner_dim, n_embd)
            ).T.copy()
            state[f"{p}.mlp.c_proj.bias"] = _read((n_embd,))

        state["transformer.ln_f.weight"] = _read((n_embd,))
        state["transformer.ln_f.bias"] = _read((n_embd,))
        state["lm_head.weight"] = state["transformer.wte.weight"]

    model.load_state_dict(state)


# Prompt "The capital of France is" used by the 5-token bin tests.
_PROMPT_TOKENS: list[int] = [464, 3139, 286, 4881, 318]


# Greedy 20-token references for the prompt "The capital of France is"
# (tokens [464, 3139, 286, 4881, 318]), one per GPT-2 size, produced by the
# torch fp16 reference (``data/gpt2/model.py`` test2, do_sample=False) on the
# matching HuggingFace checkpoint. These are the expected greedy completions
# the Dragonfly float16 path is checked against.
_EXPECTED_GREEDY_FP16_BY_SIZE: dict[str, list[int]] = {
    "small": [
        262, 3139, 286, 262, 4141, 2066, 11, 290, 262, 3139,
        286, 262, 4141, 2066, 318, 262, 3139, 286, 262, 4141,
    ],
    "medium": [
        6342, 11, 290, 262, 3139, 286, 4881, 318, 6342, 13,
        198, 198, 464, 3139, 286, 4881, 318, 6342, 11, 290,
    ],
    "large": [
        262, 3139, 286, 4881, 13, 198, 198, 464, 3139, 286,
        4881, 318, 262, 3139, 286, 4881, 13, 198, 198, 464,
    ],
    "xl": [
        262, 1748, 286, 6342, 11, 543, 318, 262, 4387, 1748,
        287, 4881, 13, 6342, 318, 262, 3139, 286, 4881, 290,
    ],
}  # fmt: skip

# Backwards-compatible alias for the small-size reference used by the 5-token
# bin tests below.
_EXPECTED_GREEDY_FP16: list[int] = _EXPECTED_GREEDY_FP16_BY_SIZE["small"]


# Output directory for the device JIT profiling files written when
# `GPT2_PROFILE=1` and the run is on the KV-cached `fusion_mode="layer"` path.
# Absolute (default under /tmp) so the files survive the bazel test sandbox;
# override with GPT2_PROFILE_DIR.
_PROFILE_DIR = Path(os.environ.get("GPT2_PROFILE_DIR", "/tmp/gpt2_profiling"))

# Set GPT2_PROFILE=1 to capture device JIT trace files (ttft + decode) for the
# KV-cached fused test. Off by default so the normal suite / CI writes nothing.
_RUN_PROFILE = bool(os.environ.get("GPT2_PROFILE"))


class _ProfileStart(Module):  # type: ignore[type-arg]
    """Single-op graph that starts device JIT profiling on its context.

    ``prefix``/``profile_dir`` are baked into the ``profile_start`` custom op
    as compile-time parameters (the output file name prefix and directory).
    The op passes its dummy input through unchanged.
    """

    def __init__(self, prefix: str, profile_dir: str) -> None:
        self.prefix = prefix
        self.profile_dir = profile_dir

    def forward(self, x: Tensor) -> Tensor:
        return F.custom(
            name="profile_start",
            device=x.device,
            values=[x],
            out_types=[
                TensorType(dtype=x.dtype, shape=x.shape, device=x.device)
            ],
            parameters={"prefix": self.prefix, "profile_dir": self.profile_dir},
        )[0]


class _ProfileStop(Module):  # type: ignore[type-arg]
    """Single-op graph that stops device JIT profiling and writes the file."""

    def forward(self, x: Tensor) -> Tensor:
        return F.custom(
            name="profile_stop",
            device=x.device,
            values=[x],
            out_types=[
                TensorType(dtype=x.dtype, shape=x.shape, device=x.device)
            ],
        )[0]


def _run_greedy_bin(
    config: GPT2Config,
    label: str,
    prompt_tokens: list[int],
    num_generate: int,
    weights_path: Path = _GPT2_BIN_PATH,
    is_device_graph: bool = False,
) -> list[int]:
    """Shared body for the float16-bin greedy-decode tests. Greedy-decodes
    ``num_generate`` tokens from ``prompt_tokens`` and reports host wall-clock
    latency: ``TTFT`` (the prefill forward, step 0) and ``TPOT`` (mean
    per-token decode latency over the remaining steps), the canonical
    user-facing metric ``(E2E - TTFT) / (num_generate - 1)``. A throwaway
    warmup forward runs first so TTFT captures kernel execution only, not
    one-time JIT compile.

    ``fusion_mode="layer"`` runs the KV-cached path: each decode step processes
    one token over the cached history, so TPOT is ~flat. The ``"none"`` and
    ``"block"`` paths have no KV cache, so each decode step re-runs the WHOLE
    sequence and TPOT grows with sequence length (the honest host wall-clock
    cost of this test's decode loop, not a comparable serving number).

    Profiling is enabled by ``GPT2_PROFILE=1`` and only takes effect on the
    KV-cached ``fusion_mode="layer"`` path. It brackets two real forwards with
    the Dragonfly device JIT profiler via separate
    ``profile_start`` / ``profile_stop`` graphs that share the same device
    context as the main model, writing one Chrome-trace JSON each under
    ``_PROFILE_DIR``:
      - ``ttft``:   the prefill forward over the prompt.
      - ``decode``: one steady-state 1-token decode forward (the last decode
        step, with the cache fully populated).
    Each window spans the bracketed forward plus its host readback of the
    output logits, so read per-kernel busy time (not the window span) when
    analyzing the trace. The ``profile_stop`` that writes the JSON fires after
    the per-step wall-clock timer, so the reported TTFT/TPOT stay clean.
    """
    # Profiling is env-gated and layer-only: it has no effect on the no-KV
    # paths, which lack the KV-cached decode step worth tracing.
    profile = _RUN_PROFILE and config.fusion_mode == "layer"

    dev = Accelerator(0)
    with F.lazy(), default_device(dev), default_dtype(DType.float16):
        model = GPT2LMHeadModel(config)

    _load_bin_weights(model, weights_path)
    model.to(dev)

    # KV-cached decode path (``fusion_mode="layer"``). Per-layer cache buffers
    # persist across calls (mutable BufferType graph inputs); the block writes
    # the new QKV into the cache at current_t and attends over the whole cache,
    # so each decode step processes one token over the history and TPOT is
    # ~flat. position_ids gives absolute positions; kv_window's length conveys
    # kv_len.
    if config.fusion_mode == "layer":
        n_layer = config.n_layer
        e3 = 3 * config.n_embd
        s = len(prompt_tokens)
        seq_cap = s + num_generate

        ids_t = TensorType(dtype=DType.int64, shape=(1, "seq"), device=dev)
        pos_t = TensorType(dtype=DType.int64, shape=(1, "seq"), device=dev)
        win_t = TensorType(dtype=DType.int32, shape=("kv",), device=dev)
        cache_t = BufferType(
            DType.float16, [seq_cap, e3], device=DeviceRef.from_device(dev)
        )
        compiled = model.compile(
            ids_t,
            pos_t,
            win_t,
            *([cache_t] * n_layer),
            is_device_graph=is_device_graph,
        )

        # Profiling-marker graphs, compiled once when profiling. ``ttft`` and
        # ``decode`` start graphs bake their output-file prefix/dir; ``stop``
        # closes whichever window is open and writes the JSON.
        start_ttft = start_decode = stop = profile_dummy = None
        if profile:
            dummy_t = TensorType(dtype=DType.int32, shape=(1,), device=dev)
            # Fold ``label`` into the file prefix so multi-size / multi-test
            # runs land distinguishable files in the shared ttft/decode dirs.
            start_ttft = _ProfileStart(
                f"ttft_{label}", str(_PROFILE_DIR / "ttft")
            ).compile(dummy_t)
            start_decode = _ProfileStart(
                f"decode_{label}", str(_PROFILE_DIR / "decode")
            ).compile(dummy_t)
            stop = _ProfileStop().compile(dummy_t)
            profile_dummy = Tensor.from_dlpack(
                np.zeros((1,), dtype=np.int32)
            ).to(dev)

        def _zero_caches() -> list[Tensor]:
            return [
                Tensor.from_dlpack(
                    np.zeros((seq_cap, e3), dtype=np.float16)
                ).to(dev)
                for _ in range(n_layer)
            ]

        def _step(
            token_row: list[int],
            position_row: list[int],
            kv_len: int,
            caches: list[Tensor],
        ) -> int:
            ids = Tensor.from_dlpack(np.array([token_row], dtype=np.int64)).to(
                dev
            )
            pos = Tensor.from_dlpack(
                np.array([position_row], dtype=np.int64)
            ).to(dev)
            win = Tensor.from_dlpack(np.zeros(kv_len, dtype=np.int32)).to(dev)
            out = compiled(ids, pos, win, *caches)
            # out is last-position logits (1, vocab); greedy argmax on host.
            return int(np.argmax(np.from_dlpack(out.to(CPU()))[0]))

        # Warm up both shape paths (prefill q_len=s, decode q_len=1), then start
        # from a fresh zeroed cache so the warmup does not affect output.
        warm = _zero_caches()
        _ = _step(prompt_tokens, list(range(s)), s, warm)
        _ = _step([prompt_tokens[-1]], [s], s + 1, warm)
        dev.synchronize()

        caches = _zero_caches()
        generated = []
        decode_times_ms = []
        t0 = time.perf_counter()

        # Prefill: positions 0..s-1, current_t=0, kv_len=s -> token at s.
        # When profiling, the ttft window opens before the timed forward and
        # the closing ``stop`` (which writes the JSON) fires after the
        # wall-clock read, so the slow file write does not inflate TTFT.
        if profile:
            assert start_ttft is not None and profile_dummy is not None
            start_ttft(profile_dummy)
        step_start = time.perf_counter()
        prefill_token = _step(prompt_tokens, list(range(s)), s, caches)
        ttft_ms = (time.perf_counter() - step_start) * 1e3
        if profile:
            assert stop is not None and profile_dummy is not None
            dev.synchronize()
            stop(profile_dummy)
            dev.synchronize()
        generated.append(prefill_token)

        # Decode: step k feeds the previous token at absolute position s+k-1,
        # current_t = s+k-1, kv_len = s+k (the op derives current_t = kv_len-1).
        # Profile only the last decode step (cache fully populated); TPOT is
        # flat, so one step is representative. ``stop`` again fires after the
        # timer, so the profiled step still counts cleanly toward TPOT.
        for k in range(1, num_generate):
            pos = s + k - 1
            do_profile = profile and k == num_generate - 1
            if do_profile:
                assert start_decode is not None and profile_dummy is not None
                start_decode(profile_dummy)
            step_start = time.perf_counter()
            token = _step([generated[k - 1]], [pos], pos + 1, caches)
            decode_times_ms.append((time.perf_counter() - step_start) * 1e3)
            if do_profile:
                assert stop is not None and profile_dummy is not None
                dev.synchronize()
                stop(profile_dummy)
                dev.synchronize()
            generated.append(token)
        elapsed_ms = (time.perf_counter() - t0) * 1e3

        n_decode = len(decode_times_ms)
        tpot_ms = sum(decode_times_ms) / n_decode if n_decode else float("nan")
        print(f"[{label}] TTFT (prefill, warm): {ttft_ms:.1f} ms")
        print(
            f"[{label}] TPOT (host wall, n={n_decode}): {tpot_ms:.1f} ms/token "
            "[KV cache: ~flat across decode steps]"
        )
        if n_decode:
            print(
                f"[{label}] decode min/med/max: "
                f"{min(decode_times_ms):.1f} / "
                f"{float(np.median(decode_times_ms)):.1f} / "
                f"{max(decode_times_ms):.1f} ms"
            )
        print(
            f"[{label}] E2E (prefill+{num_generate - 1} decode): "
            f"{elapsed_ms:.1f} ms"
        )
        print(f"[{label}] generated: {generated}")
        if profile:
            print(f"[{label}] profiling files under: {_PROFILE_DIR}")
        return generated

    input_type = TensorType(
        dtype=DType.int64, shape=("batch", "seq_len"), device=dev
    )
    compiled = model.compile(input_type)

    tokens = np.array([prompt_tokens], dtype=np.int64)
    # Warm up one-time kernel JIT compilation before the timed loop so the
    # TTFT measurement (step 0) captures kernel execution only, not
    # compilation. The model is stateless (no KV cache), so this throwaway
    # forward does not affect the greedy sequence built below.
    _ = compiled(Tensor.from_dlpack(tokens).to(dev))
    dev.synchronize()

    # Host wall-clock timing per step. TTFT = the prefill forward (step 0);
    # TPOT = mean wall time of the decode steps (i >= 1). The per-step end
    # marker sits after the host readback, which forces device completion, so
    # each measured step time reflects the full forward.
    generated: list[int] = []
    ttft_ms = 0.0
    decode_times_ms: list[float] = []
    t0 = time.perf_counter()
    for i in range(num_generate):
        step_start = time.perf_counter()
        input_ids = Tensor.from_dlpack(tokens).to(dev)
        out = compiled(input_ids)
        out_np = np.from_dlpack(out.to(CPU()))
        if config.greedy_argmax:
            # Output is the last-position argmax already (shape (B, 1) int64).
            next_token = int(out_np.reshape(-1)[0])
        else:
            next_token = int(np.argmax(out_np[0, -1]))
        step_ms = (time.perf_counter() - step_start) * 1e3
        if i == 0:
            ttft_ms = step_ms
        else:
            decode_times_ms.append(step_ms)
        generated.append(next_token)
        tokens = np.concatenate([tokens, [[next_token]]], axis=1)
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    n_decode = len(decode_times_ms)
    tpot_ms = sum(decode_times_ms) / n_decode if n_decode else float("nan")
    print(f"[{label}] TTFT (prefill, warm): {ttft_ms:.1f} ms")
    print(
        f"[{label}] TPOT (host wall, n={n_decode}): {tpot_ms:.1f} ms/token "
        "[no-KV-cache: grows with sequence length, NOT steady-state]"
    )
    if n_decode:
        print(
            f"[{label}] decode min/med/max: "
            f"{min(decode_times_ms):.1f} / "
            f"{float(np.median(decode_times_ms)):.1f} / "
            f"{max(decode_times_ms):.1f} ms"
        )
    print(
        f"[{label}] E2E (prefill+{num_generate - 1} decode): "
        f"{elapsed_ms:.1f} ms"
    )
    print(f"[{label}] generated: {generated}")
    return generated


def test_gpt2_tiny_block_unfused_attention() -> None:
    """A ``_TINY`` ``GPT2Block`` on Dragonfly matches the numpy reference.

    The graph compiler's MHA fusion does not take a head dim of 16, so this
    block's attention stays two ``mo.batch_matmul`` ops with a row-major B:
    ``Q @ K^T`` has N = seq_len and ``attn @ V`` has K = seq_len, and neither
    is a multiple of 32.
    """
    _assert_dragonfly_matches_reference(
        lambda: GPT2Block(_TINY),
        _gpt2_block_numpy,
        _TINY,
        seed=680,
        dragonfly_dev=Accelerator(0),
        rtol=2e-2,
        atol=5e-2,
    )


def test_gpt2_dragonfly_float16_bin_unfused() -> None:
    """GPT-2 compiles on the Dragonfly accelerator with float16 weights from .bin.

    Uses the same prompt and expects the same greedy token sequence as the
    CPU float16 reference. LayerNorm runs in float16 (keep_dtype=True, the
    default) since Dragonfly is a float16-native device.
    """
    # This unfused (no-KV) path does not support profiling; trace capture is
    # wired only into the KV-cached fused test (set GPT2_PROFILE=1 there).
    generated = _run_greedy_bin(
        _GPT2_SMALL,
        label="float16_bin",
        prompt_tokens=_PROMPT_TOKENS,
        num_generate=20,
    )
    assert generated == _EXPECTED_GREEDY_FP16, (
        f"Greedy decode mismatch.\n"
        f"  got:      {generated}\n"
        f"  expected: {_EXPECTED_GREEDY_FP16}"
    )


# Long-prompt greedy-decode fixtures (prompt + expected completion token IDs),
# produced offline by ``data/gpt2/model.py --gen_fixture`` (torch fp16
# reference on the cached HuggingFace ``gpt2``). Resolved via ``__file__`` like
# ``_GPT2_BIN_PATH`` so the bazel runfiles symlink points back to the real
# source tree (the JSON is not a declared ``data`` dep, same as ``gpt2.bin``).
_LONG_PROMPTS_PATH = (
    Path(__file__).resolve().parent / "data" / "gpt2" / "long_prompts.json"
)


@dataclass(frozen=True)
class _ModelSpec:
    """A GPT-2 size: its config plus the weight ``.bin`` and long-prompt fixture
    that go with it.

    ``bin_path`` and ``fixture_path`` are resolved via ``__file__`` (same
    runfiles-symlink mechanism as ``_GPT2_BIN_PATH`` / ``_LONG_PROMPTS_PATH``),
    so a size's files just need to exist alongside the small ones in the source
    tree; no declared ``data`` dep is required. The larger ``.bin`` / fixtures
    are generated offline by ``data/gpt2/export_gpt2_weights.py`` and
    ``data/gpt2/model.py --gen_fixture`` with the matching ``--model``.
    """

    config: GPT2Config
    bin_path: Path
    fixture_path: Path


# GPT-2 sizes the long-prompt test runs (parametrized; see ``conftest.py``).
# The bazel test rule pins ``GPT2_BIN_PATH`` to the small-weights artifact, so
# the larger sizes take their weights directory from ``GPT2_WEIGHTS_DIR`` when
# set (the benchmark runner points it at a directory holding ``<size>.bin``),
# falling back to the small weights' directory. Fixtures live beside the small
# fixture in the test's data dir.
_GPT2_WEIGHTS_DIR = Path(
    os.environ.get("GPT2_WEIGHTS_DIR", "/mnt/weights/gpt2-fp16")
)
_GPT2_MODELS: dict[str, _ModelSpec] = {
    "small": _ModelSpec(_GPT2_SMALL, _GPT2_BIN_PATH, _LONG_PROMPTS_PATH),
    "medium": _ModelSpec(
        _GPT2_MEDIUM,
        _GPT2_WEIGHTS_DIR / "medium.bin",
        _LONG_PROMPTS_PATH.parent / "long_prompts_medium.json",
    ),
    "large": _ModelSpec(
        _GPT2_LARGE,
        _GPT2_WEIGHTS_DIR / "large.bin",
        _LONG_PROMPTS_PATH.parent / "long_prompts_large.json",
    ),
    "xl": _ModelSpec(
        _GPT2_XL,
        _GPT2_WEIGHTS_DIR / "xl.bin",
        _LONG_PROMPTS_PATH.parent / "long_prompts_xl.json",
    ),
}

# The short smoke prompt: the same 5-token prompt the unfused test uses
# ("The capital of France is"), decoding its 20-token greedy completion. Its
# prompt/expected come from ``_PROMPT_TOKENS`` / ``_EXPECTED_GREEDY_FP16_BY_SIZE``
# (in-file, torch-verified per size), not the long-prompt fixture JSON.
_SMOKE_PROMPT_SIZE = len(_PROMPT_TOKENS)

# Prompt lengths the long-prompt test greedy-decodes from. ``conftest.py`` takes
# the full product of ``_GPT2_MODELS`` x ``_LONG_PROMPT_SIZES`` by default, or
# just ``(xl, 336)`` under ``--ci``. Sizes other than the smoke prompt are
# sliced from the long-prompt fixture JSON.
_LONG_PROMPT_SIZES: list[int] = [336, 768]


def _load_long_prompt(
    size: int, fixture_path: Path = _LONG_PROMPTS_PATH
) -> tuple[list[int], list[int]]:
    """Return ``(prompt_ids, expected_completion_ids)`` for ``size`` from the
    long-prompt fixture JSON."""
    with open(fixture_path) as f:
        fixture = json.load(f)
    entry = fixture[str(size)]
    return entry["prompt_ids"], entry["completion_ids"]


def test_gpt2_dragonfly_long_prompt(model_size: str, size: int) -> None:
    """Greedy-decode 128 tokens from a ``size``-token prompt on the fused
    KV-cached (``fusion_mode="layer"``) Dragonfly path, reporting TTFT/TPOT and
    comparing against the torch fp16 reference.

    Parametrized over ``(model_size, size)`` by ``conftest.py``: the full
    product of ``_GPT2_MODELS`` x ``_LONG_PROMPT_SIZES`` by default, or just
    ``(xl, 336)`` under ``--ci``. The KV cache keeps TPOT ~flat across the
    decode steps.

    Correctness contract is deliberately soft: the prefill (first) token is a
    single forward with the least fp16 drift, so it must match the reference;
    the full 128-token greedy sequence is reported (matched-prefix length +
    first divergence) but NOT asserted, because fp16 accumulation differs
    between torch and Dragonfly and a single near-tie argmax flip cascades under
    greedy decode.
    """
    spec = _GPT2_MODELS[model_size]
    if size == _SMOKE_PROMPT_SIZE:
        # Smoke prompt: reuse the unfused test's prompt and the per-size
        # torch-verified greedy completion instead of the long-prompt fixture.
        prompt_ids = _PROMPT_TOKENS
        expected = _EXPECTED_GREEDY_FP16_BY_SIZE[model_size]
    else:
        prompt_ids, expected = _load_long_prompt(size, spec.fixture_path)
    config = replace(spec.config, fusion_mode="layer")
    label = f"{model_size}_long{size}_layer"
    generated = _run_greedy_bin(
        config,
        label=label,
        prompt_tokens=prompt_ids,
        num_generate=len(expected),
        weights_path=spec.bin_path,
    )
    assert len(generated) == len(expected)

    divergence = next(
        (
            i
            for i, (g, e) in enumerate(zip(generated, expected, strict=True))
            if g != e
        ),
        None,
    )
    if divergence is None:
        print(f"[{label}] tokens MATCH reference ({len(generated)} tokens)")
    else:
        print(
            f"[{label}] first divergence at index {divergence}: "
            f"got {generated[divergence]} exp {expected[divergence]} "
            f"(matched {divergence}/{len(expected)} tokens)"
        )

    assert generated[0] == expected[0], (
        f"[{label}] prefill token mismatch: "
        f"got {generated[0]} exp {expected[0]}"
    )


def test_gpt2_dragonfly_long_prompt_device_graph(
    model_size: str, size: int
) -> None:
    """Greedy-decode 128 tokens from a ``size``-token prompt on the fused
    KV-cached (``fusion_mode="layer"``) Dragonfly path, reporting TTFT/TPOT and
    comparing against the torch fp16 reference.

    Parametrized over ``(model_size, size)`` by ``conftest.py``: the full
    product of ``_GPT2_MODELS`` x ``_LONG_PROMPT_SIZES`` by default, or just
    ``(xl, 336)`` under ``--ci``. The KV cache keeps TPOT ~flat across the
    decode steps.

    Correctness contract is deliberately soft: the prefill (first) token is a
    single forward with the least fp16 drift, so it must match the reference;
    the full 128-token greedy sequence is reported (matched-prefix length +
    first divergence) but NOT asserted, because fp16 accumulation differs
    between torch and Dragonfly and a single near-tie argmax flip cascades under
    greedy decode.
    """
    spec = _GPT2_MODELS[model_size]
    if size == _SMOKE_PROMPT_SIZE:
        # Smoke prompt: reuse the unfused test's prompt and the per-size
        # torch-verified greedy completion instead of the long-prompt fixture.
        prompt_ids = _PROMPT_TOKENS
        expected = _EXPECTED_GREEDY_FP16_BY_SIZE[model_size]
    else:
        prompt_ids, expected = _load_long_prompt(size, spec.fixture_path)
    config = replace(spec.config, fusion_mode="layer")
    label = f"{model_size}_long{size}_layer"
    generated = _run_greedy_bin(
        config,
        label=label,
        prompt_tokens=prompt_ids,
        num_generate=len(expected),
        weights_path=spec.bin_path,
        is_device_graph=True,
    )
    assert len(generated) == len(expected)

    divergence = next(
        (
            i
            for i, (g, e) in enumerate(zip(generated, expected, strict=True))
            if g != e
        ),
        None,
    )
    if divergence is None:
        print(f"[{label}] tokens MATCH reference ({len(generated)} tokens)")
    else:
        print(
            f"[{label}] first divergence at index {divergence}: "
            f"got {generated[divergence]} exp {expected[divergence]} "
            f"(matched {divergence}/{len(expected)} tokens)"
        )

    assert generated[0] == expected[0], (
        f"[{label}] prefill token mismatch: "
        f"got {generated[0]} exp {expected[0]}"
    )
