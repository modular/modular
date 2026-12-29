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
"""Numpy goldens for the GLM-5.3-Flash QAIC kernels in `qaic/glm53/`.

Each golden transcribes a torch oracle line for line into numpy:

* `max/tests/integration/architectures/glm5_next/kda/torch_reference.py`:
  `causal_conv1d`, `forget_gate` (bounded form) and `recurrence`.
* `max/tests/integration/architectures/glm5_next/mhc/torch_reference.py` at
  `4f7968f5f56`: `mhc_mapping` and `mhc_write_back`.

The oracle's float32 work runs here in float64 on the same rounded inputs the
kernel reads, so a golden carries no rounding of its own. The one exception is
`mhc_write_back`, whose oracle works in the model dtype: its fp16 roundings
are reproduced, because they are part of the function.

The Mojo tests import this module through Python interop, take the inputs it
builds from a fixed seed, run the kernel on one SoC and hand the outputs back
to `report`.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np

CONV_KERNEL = 4
GATE_LOWER_BOUND = -5.0
L2NORM_EPS = 1e-6
HC_MULT = 4
HC_EPS = 1e-6
RMS_NORM_EPS = 1e-5
SINKHORN_ITERS = 20

# Layer 0's `hc_attn_base` and `hc_attn_scale` from the GLM-5.3-Flash
# checkpoint (zai-org/GLM-5.3-Flash at 46a050bec13), rounded to 3 decimals.
# The comb block (entries 8..23) is 0 on the diagonal and -8 off it, so the
# Sinkhorn input is nearly the identity; `random_gates` cases cover the rest.
CHECKPOINT_HC_BASE = np.array(
    [-7.583, 0.575, -7.202, -7.76, 2.692, 1.496, -1.532, -1.148]
    + [0.0, -8.0, -8.0, -8.0, -8.0, 0.0, -8.0, -8.0]
    + [-8.0, -8.0, 0.0, -8.0, -8.0, -8.0, -8.0, 0.0],
    dtype=np.float32,
)
CHECKPOINT_HC_SCALE = np.array([0.061, 0.045, 0.089], dtype=np.float32)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _ragged(lengths: list[int]) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)


# ===----------------------------------------------------------------------=== #
# K1: KDA short causal conv.
# ===----------------------------------------------------------------------=== #


def causal_conv1d(
    qkv: np.ndarray, weight: np.ndarray, state: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The oracle's `causal_conv1d` for one sequence, in float64.

    `qkv` is `[seq_len, conv_dim]`, `weight` `[conv_dim, kernel]` and `state`
    `[conv_dim, kernel - 1]` oldest column first.
    """
    kernel = weight.shape[-1]
    seq_len = qkv.shape[0]
    extended = np.concatenate([state, qkv.T], axis=1).astype(np.float64)
    w = weight.astype(np.float64)
    out = sum(
        w[:, j : j + 1] * extended[:, j : j + seq_len] for j in range(kernel)
    )
    return np.asarray(out).T, extended[:, -(kernel - 1) :]


def kda_conv_case(
    lengths: list[int], slots: list[int], num_rows: int, seed: int
) -> dict[str, np.ndarray]:
    """Inputs and goldens for `attention.glm53.kda.conv1d`.

    One SoC at TP8: 3 x 8 heads x 128 = 3072 channels. The pool holds
    `num_rows` rows; rows no sequence names must come back unchanged.
    """
    rng = np.random.default_rng(seed)
    channels = 3 * 8 * 128
    total = int(sum(lengths))
    qkv = rng.standard_normal((total, channels), dtype=np.float32)
    weight = (0.05 * rng.standard_normal((channels, CONV_KERNEL))).astype(
        np.float32
    )
    pool = rng.standard_normal(
        (num_rows, channels, CONV_KERNEL - 1), dtype=np.float32
    )
    offsets = _ragged(lengths)
    out = np.zeros((total, channels), dtype=np.float64)
    pool_ref = pool.astype(np.float64)
    for b, slot in enumerate(slots):
        lo, hi = offsets[b], offsets[b + 1]
        out[lo:hi], pool_ref[slot] = causal_conv1d(
            qkv[lo:hi], weight, pool[slot]
        )
    return {
        "qkv": qkv,
        "weight": weight,
        "pool": pool,
        "slot_idx": np.asarray(slots, dtype=np.uint32),
        "row_offsets": offsets.astype(np.uint32),
        "out_ref": out,
        "pool_ref": pool_ref,
    }


# ===----------------------------------------------------------------------=== #
# K2: KDA gated delta-rule recurrence.
# ===----------------------------------------------------------------------=== #


def forget_gate_log_alpha(
    raw_gate: np.ndarray, a_log: np.ndarray, dt_bias: np.ndarray
) -> np.ndarray:
    """The oracle's bounded `forget_gate` from the raw `f_b_proj` output.

    `raw_gate` is `[seq_len, heads, head_dim]`, `a_log` `[heads]` and
    `dt_bias` `[heads, head_dim]`; returns `log alpha`, same shape as
    `raw_gate`.
    """
    g = raw_gate.astype(np.float64) + dt_bias.astype(np.float64)[None]
    decay_rate = np.exp(a_log.astype(np.float64))[None, :, None]
    return GATE_LOWER_BOUND * _sigmoid(decay_rate * g)


def _l2norm(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt((x * x).sum(axis=-1, keepdims=True) + L2NORM_EPS)


def recurrence(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    log_alpha: np.ndarray,
    beta: np.ndarray,
    state: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The oracle's `recurrence` for one sequence, in float64.

    `state` is `[heads, head_dim (key), head_dim (value)]`.
    """
    q, k, v, log_alpha, beta = (
        t.astype(np.float64) for t in (q, k, v, log_alpha, beta)
    )
    scale = 1.0 / (q.shape[-1] ** 0.5)
    q = _l2norm(q) * scale
    k = _l2norm(k)
    state = state.astype(np.float64).copy()
    out = np.zeros_like(v)
    for i in range(q.shape[0]):
        state = state * np.exp(log_alpha[i])[..., None]
        kv_mem = (state * k[i][..., None]).sum(axis=-2)
        delta = (v[i] - kv_mem) * beta[i][..., None]
        state = state + k[i][..., :, None] * delta[..., None, :]
        out[i] = (state * q[i][..., None]).sum(axis=-2)
    return out, state


def kda_recurrence_case(
    lengths: list[int],
    slots: list[int],
    num_rows: int,
    seed: int,
    zero_state: bool = False,
    heads: int = 8,
) -> dict[str, np.ndarray]:
    """Inputs and goldens for `attention.glm53.kda.recurrence` and `.chunk`.

    One SoC: `heads` of 128, 8 at TP8. q, k and v are post-`silu`, as the conv
    hands them over; `A_log` and `dt_bias` span the checkpoint's ranges over
    the 34 KDA layers ([-0.066, 2.822] and [-9.09, 0.74]). `zero_state`
    zeroes the pool after it is drawn, so the other inputs do not change.
    """
    rng = np.random.default_rng(seed)
    dim = 128
    total = int(sum(lengths))

    def act(*shape: int) -> np.ndarray:
        return _silu(rng.standard_normal(shape)).astype(np.float32)

    q = act(total, heads, dim)
    k = act(total, heads, dim)
    v = act(total, heads, dim)
    raw_gate = rng.standard_normal((total, heads, dim), dtype=np.float32)
    beta_logits = (2.0 * rng.standard_normal((total, heads))).astype(np.float32)
    a_log = rng.uniform(-0.066, 2.822, heads).astype(np.float32)
    dt_bias = rng.uniform(-9.09, 0.74, (heads, dim)).astype(np.float32)
    pool = (0.1 * rng.standard_normal((num_rows, heads, dim, dim))).astype(
        np.float32
    )
    if zero_state:
        pool = np.zeros_like(pool)
    offsets = _ragged(lengths)
    out = np.zeros((total, heads, dim), dtype=np.float64)
    pool_ref = pool.astype(np.float64)
    log_alpha = forget_gate_log_alpha(raw_gate, a_log, dt_bias)
    beta = _sigmoid(beta_logits.astype(np.float64))
    for b, slot in enumerate(slots):
        lo, hi = offsets[b], offsets[b + 1]
        out[lo:hi], pool_ref[slot] = recurrence(
            q[lo:hi],
            k[lo:hi],
            v[lo:hi],
            log_alpha[lo:hi],
            beta[lo:hi],
            pool[slot],
        )
    return {
        "q": q,
        "k": k,
        "v": v,
        "raw_gate": raw_gate,
        "beta_logits": beta_logits,
        "a_log": a_log,
        # The kernels take `exp(A_log)`, rounded to float32 once, as the
        # model's weight load stores it.
        "decay_rate": np.exp(a_log.astype(np.float64)).astype(np.float32),
        "dt_bias": dt_bias,
        "pool": pool,
        "cu_seqlens": offsets.astype(np.int32),
        "state_indices": np.asarray(slots, dtype=np.int32),
        "out_ref": out,
        "pool_ref": pool_ref,
    }


# ===----------------------------------------------------------------------=== #
# The fused KDA decode core: conv, silu, recurrence and gated RMS norm.
# ===----------------------------------------------------------------------=== #


def gated_rms_norm(
    x: np.ndarray, weight: np.ndarray, gate: np.ndarray, eps: float
) -> np.ndarray:
    """`kda.py`'s `o_norm(x) * sigmoid(gate)` over the last axis, float64."""
    x = x.astype(np.float64)
    inv_rms = 1.0 / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    return (
        x
        * inv_rms
        * weight.astype(np.float64)
        * _sigmoid(gate.astype(np.float64))
    )


def kda_decode_core_case(
    slots: list[int], num_rows: int, seed: int
) -> dict[str, np.ndarray]:
    """Inputs and goldens for `attention.glm53.kda.decode_core`: one decode token
    per sequence, the golden chaining `causal_conv1d`, `silu`, the bounded
    `forget_gate`, `recurrence` and `gated_rms_norm`.

    One SoC at TP8: 8 heads of 128. The projection outputs are fp16, as the
    graph hands them over; the conv weight is scaled so the activations reach
    the recurrence at about the scale of `kda_recurrence_case`'s.
    """
    rng = np.random.default_rng(seed)
    heads, dim = 8, 128
    width = heads * dim
    channels = 3 * width
    batch = len(slots)

    def f16(*shape: int, scale: float = 1.0) -> np.ndarray:
        return (scale * rng.standard_normal(shape)).astype(np.float16)

    q, k, v = f16(batch, width), f16(batch, width), f16(batch, width)
    raw_gate = f16(batch, width)
    beta_logits = f16(batch, heads, scale=2.0)
    out_gate = f16(batch, width)
    conv_weight = (0.5 * rng.standard_normal((channels, CONV_KERNEL))).astype(
        np.float32
    )
    a_log = rng.uniform(-0.066, 2.822, heads).astype(np.float32)
    dt_bias = rng.uniform(-9.09, 0.74, (heads, dim)).astype(np.float32)
    norm_weight = (1.0 + 0.1 * rng.standard_normal(dim)).astype(np.float32)
    conv_pool = rng.standard_normal(
        (num_rows, channels, CONV_KERNEL - 1), dtype=np.float32
    )
    state_pool = (
        0.1 * rng.standard_normal((num_rows, heads, dim, dim))
    ).astype(np.float32)

    qkv = np.concatenate([q, k, v], axis=-1).astype(np.float64)
    conv_out = np.zeros((batch, channels), dtype=np.float64)
    conv_pool_ref = conv_pool.astype(np.float64)
    for b, slot in enumerate(slots):
        conv_out[b : b + 1], conv_pool_ref[slot] = causal_conv1d(
            qkv[b : b + 1], conv_weight, conv_pool[slot]
        )
    act = _silu(conv_out).reshape(batch, 3, heads, dim)
    log_alpha = forget_gate_log_alpha(
        raw_gate.astype(np.float32).reshape(batch, heads, dim), a_log, dt_bias
    )
    beta = _sigmoid(beta_logits.astype(np.float64))
    core_out = np.zeros((batch, heads, dim), dtype=np.float64)
    state_pool_ref = state_pool.astype(np.float64)
    for b, slot in enumerate(slots):
        core_out[b : b + 1], state_pool_ref[slot] = recurrence(
            act[b : b + 1, 0],
            act[b : b + 1, 1],
            act[b : b + 1, 2],
            log_alpha[b : b + 1],
            beta[b : b + 1],
            state_pool[slot],
        )
    normed = gated_rms_norm(
        core_out,
        norm_weight,
        out_gate.reshape(batch, heads, dim),
        RMS_NORM_EPS,
    ).reshape(batch, width)
    return {
        "q": q,
        "k": k,
        "v": v,
        "raw_gate": raw_gate,
        "beta_logits": beta_logits,
        "out_gate": out_gate,
        "conv_weight": conv_weight,
        "decay_rate": np.exp(a_log.astype(np.float64)).astype(np.float32),
        "dt_bias": dt_bias,
        "norm_weight": norm_weight,
        "conv_pool": conv_pool,
        "state_pool": state_pool,
        "slot_idx": np.asarray(slots, dtype=np.uint32),
        "out_ref": normed,
        "conv_pool_ref": conv_pool_ref,
        "state_pool_ref": state_pool_ref,
    }


# (pool rows the decode batch runs in, pool rows total, seed). Rows are
# distinct, unsorted and leave untouched rows between them.
KDA_DECODE_CORE_CASES = {
    "b1": ([1], 3, 3101),
    "b8": ([3, 7, 1, 8, 0, 5, 2, 6], 10, 3102),
    "b20": (
        [17, 4, 22, 9, 0, 13, 6, 20, 2, 11, 19, 7, 15, 1, 23, 10, 5, 18, 3, 12],
        24,
        3103,
    ),
}


def kda_decode_core_named(name: str) -> dict[str, np.ndarray]:
    slots, rows, seed = KDA_DECODE_CORE_CASES[name]
    return kda_decode_core_case(slots, rows, seed)


# ===----------------------------------------------------------------------=== #
# K3 and K4: mHC mapping and write-back.
# ===----------------------------------------------------------------------=== #


def mhc_gates(
    mix: np.ndarray,
    base: np.ndarray,
    scale: np.ndarray,
    hc_eps: float = HC_EPS,
    sinkhorn_iters: int = SINKHORN_ITERS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`pre`, `post`, and `comb [tokens, 4, 4]` of a `mix [tokens, 24]`,
    in float64: the sigmoid and softmax gates and the Sinkhorn projection."""
    hc = HC_MULT
    tokens = mix.shape[0]
    mix = mix.astype(np.float64)
    pre_w, post_w, comb_w = mix[:, :hc], mix[:, hc : 2 * hc], mix[:, 2 * hc :]
    b = base.astype(np.float64)
    pre_b, post_b, comb_b = b[:hc], b[hc : 2 * hc], b[2 * hc :]
    pre_s, post_s, comb_s = scale.astype(np.float64)

    pre = _sigmoid(pre_w * pre_s + pre_b) + hc_eps
    post = 2 * _sigmoid(post_w * post_s + post_b)
    logits = comb_w.reshape(tokens, hc, hc) * comb_s + comb_b.reshape(hc, hc)
    logits = logits - logits.max(axis=-1, keepdims=True)
    comb = np.exp(logits)
    comb = comb / comb.sum(axis=-1, keepdims=True) + hc_eps
    comb = comb / (comb.sum(axis=-2, keepdims=True) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(axis=-1, keepdims=True) + hc_eps)
        comb = comb / (comb.sum(axis=-2, keepdims=True) + hc_eps)
    return pre, post, comb


def mhc_mapping(
    streams: np.ndarray, fn: np.ndarray, base: np.ndarray, scale: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The oracle's `mhc_mapping`, float64 in place of its float32.

    Returns `(post, comb, collapsed)`; `collapsed` is left unrounded so the
    test sees the kernel's single fp16 rounding against the exact value.
    """
    tokens = streams.shape[0]
    flat = streams.reshape(tokens, -1).astype(np.float64)
    flat = flat / np.sqrt((flat * flat).mean(-1, keepdims=True) + RMS_NORM_EPS)
    mix = flat @ fn.astype(np.float64).T
    pre, post, comb = mhc_gates(mix, base, scale)

    collapsed = (pre[..., None] * streams.astype(np.float64)).sum(axis=-2)
    return post, comb, collapsed


def mhc_mapping_case(
    tokens: int, seed: int, random_gates: bool
) -> dict[str, np.ndarray]:
    """Inputs and goldens for `hyper_connection.glm53.mhc.mapping`.

    Replicated per SoC: 4 streams of 4096, `fn` `[24, 16384]` fp16 (the
    checkpoint's BF16 at QAIC's compute dtype), `base` and `scale` float32.
    Each token's streams get their own magnitude, `exp(U(-2, 3))`, since the
    residual grows through the stack.
    """
    rng = np.random.default_rng(seed)
    hc, hidden = HC_MULT, 4096
    mix = (2 + hc) * hc
    magnitude = np.exp(rng.uniform(-2.0, 3.0, (tokens, 1, 1)))
    streams = (rng.standard_normal((tokens, hc, hidden)) * magnitude).astype(
        np.float16
    )
    fn = np.clip(0.033 * rng.standard_normal((mix, hc * hidden)), -0.4, 0.4)
    fn = fn.astype(np.float16)
    if random_gates:
        base = (2.0 * rng.standard_normal(mix)).astype(np.float32)
        scale = np.ones(3, dtype=np.float32)
    else:
        base = CHECKPOINT_HC_BASE.copy()
        scale = CHECKPOINT_HC_SCALE.copy()
    post, comb, collapsed = mhc_mapping(streams, fn, base, scale)
    return {
        "streams": streams,
        "fn": fn,
        "base": base,
        "scale": scale,
        "post_ref": post,
        "comb_ref": comb,
        "collapsed_ref": collapsed,
    }


def mhc_write_back(
    streams: np.ndarray, y: np.ndarray, post: np.ndarray, comb: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The oracle's `mhc_write_back` in the model dtype, fp16.

    `post * y` is one fp16 rounding of an exact product, `comb^T @ streams`
    one fp16 rounding of a sum held wider, and their sum a third rounding,
    as torch evaluates the oracle in a half dtype. Returns the result and the
    rounded `comb^T @ streams`, whose rounding is the one an fp32 sum in
    another order can flip.
    """
    dtype = streams.dtype
    post_h = post.astype(dtype).astype(np.float64)
    comb_h = comb.astype(dtype).astype(np.float64)
    placed = (post_h[..., None] * y.astype(np.float64)[:, None, :]).astype(
        dtype
    )
    mixed = np.matmul(
        np.swapaxes(comb_h, -1, -2), streams.astype(np.float64)
    ).astype(dtype)
    out = (placed.astype(np.float64) + mixed.astype(np.float64)).astype(dtype)
    return out, mixed


def mhc_write_back_case(tokens: int, seed: int) -> dict[str, np.ndarray]:
    """Inputs and goldens for `hyper_connection.glm53.mhc.write_back`.

    `post` and `comb` come from the mapping golden on random streams, so they
    have the mapping's ranges ([0, 2] and column-stochastic).
    """
    rng = np.random.default_rng(seed)
    hidden = 4096
    mapping = mhc_mapping_case(tokens, seed + 1, random_gates=True)
    streams = mapping["streams"]
    y = (4.0 * rng.standard_normal((tokens, hidden))).astype(np.float16)
    post = mapping["post_ref"].astype(np.float32)
    comb = mapping["comb_ref"].astype(np.float32)
    out, mixed = mhc_write_back(streams, y, post, comb)
    return {
        "streams": streams,
        "y": y,
        "post": post,
        "comb": comb,
        "out_ref": out,
        # Half an fp16 subnormal step, plus one ulp of the rounded mixed term
        # (a flipped rounding there survives the final add unchanged).
        "out_atol": 6e-8 + 2.0**-10 * np.abs(mixed.astype(np.float64)),
    }


class MhcGatesCase(TypedDict):
    """Inputs, scalars, and goldens of one `hyper_connection.gates` case."""

    mix: np.ndarray
    base: np.ndarray
    scale: np.ndarray
    hc_eps: float
    sinkhorn_iters: int
    pre_ref: np.ndarray
    post_ref: np.ndarray
    comb_ref: np.ndarray


def mhc_gates_case(
    tokens: int,
    seed: int,
    random_gates: bool,
    hc_eps: float,
    sinkhorn_iters: int,
) -> MhcGatesCase:
    """Inputs and goldens for the stock `hyper_connection.gates`.

    `mix` is fp32 with the spread of an RMS-normalized projection onto `fn`
    (about 4 per element), so the gates reach their saturated ranges.
    """
    rng = np.random.default_rng(seed)
    hc = HC_MULT
    width = (2 + hc) * hc
    mix = (4.0 * rng.standard_normal((tokens, width))).astype(np.float32)
    if random_gates:
        base = (2.0 * rng.standard_normal(width)).astype(np.float32)
        scale = np.ones(3, dtype=np.float32)
    else:
        base = CHECKPOINT_HC_BASE.copy()
        scale = CHECKPOINT_HC_SCALE.copy()
    pre, post, comb = mhc_gates(mix, base, scale, hc_eps, sinkhorn_iters)
    return {
        "mix": mix,
        "base": base,
        "scale": scale,
        "hc_eps": hc_eps,
        "sinkhorn_iters": sinkhorn_iters,
        "pre_ref": pre,
        "post_ref": post,
        "comb_ref": comb.reshape(tokens, hc * hc),
    }


def mhc_post(
    streams: np.ndarray, y: np.ndarray, post: np.ndarray, comb: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The stock `hyper_connection.mhc.post`:
    `post * y + comb^T @ streams` in float64,
    rounded once to the dtype of the streams.

    Returns the result and, per element,
    the magnitude of the terms the fp32 sum of the kernel adds.
    """
    placed = post.astype(np.float64)[..., None] * y.astype(np.float64)[:, None]
    comb64 = np.swapaxes(comb.astype(np.float64), -1, -2)
    streams64 = streams.astype(np.float64)
    mixed = np.matmul(comb64, streams64)
    terms = np.abs(placed) + np.matmul(np.abs(comb64), np.abs(streams64))
    return (placed + mixed).astype(streams.dtype), terms


def mhc_post_atol(out: np.ndarray, terms: np.ndarray) -> np.ndarray:
    """The per-element tolerance of `hyper_connection.mhc.post`,
    from the two results of `mhc_post`."""
    # One fp16 step at the golden, for a rounding the fp32 sum flips,
    # plus the fp32 rounding of its five terms (2^-24 each, with room).
    return np.spacing(np.abs(out)).astype(np.float64) + 2.0**-21 * terms


class MhcPostCase(TypedDict):
    """Inputs and goldens of one `hyper_connection.mhc.post` case."""

    streams: np.ndarray
    y: np.ndarray
    post: np.ndarray
    comb: np.ndarray
    out_ref: np.ndarray
    out_atol: np.ndarray


def mhc_post_case(tokens: int, seed: int) -> MhcPostCase:
    """Inputs and goldens for the stock `hyper_connection.mhc.post`,
    on the inputs of the write-back."""
    c = mhc_write_back_case(tokens, seed)
    out, terms = mhc_post(c["streams"], c["y"], c["post"], c["comb"])
    return {
        "streams": c["streams"],
        "y": c["y"],
        "post": c["post"],
        "comb": c["comb"],
        "out_ref": out,
        "out_atol": mhc_post_atol(out, terms),
    }


# ===----------------------------------------------------------------------=== #
# R1: dense absorbed MLA on the paged latent cache.
# ===----------------------------------------------------------------------=== #

MLA_DIM = 512
MLA_PAGE = 128
MLA_HEADS = 8
MLA_SCALE = 1.0 / 16.0
"""`sqrt(1 / qk_head_dim)` with `qk_head_dim` = 256 + 0 rope."""
MLA_EPS = 1e-6
"""The epsilon `glm5_next/layers/sparse_mla.py` passes
`mla_decode_graph`."""
MLA_LAYERS = 2
MLA_LAYER = 1


def _mla_pool(
    rng: np.random.Generator, lengths: list[int], cache_lens: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """A scattered paged pool `[blocks, 1, layers, PAGE, 1, 512]` of random
    fp16 rows and its `[B, pages]` lookup table, as many pages per sequence as
    `cache + length` needs."""
    pages = [
        -(-(c + n) // MLA_PAGE)
        for c, n in zip(cache_lens, lengths, strict=True)
    ]
    total = sum(pages)
    ids = rng.permutation(total)
    width = max(max(pages), 1)
    lut = np.zeros((len(lengths), width), dtype=np.uint32)
    k = 0
    for b, p in enumerate(pages):
        lut[b, :p] = ids[k : k + p]
        k += p
    pool = rng.standard_normal(
        (max(total, 1), 1, MLA_LAYERS, MLA_PAGE, 1, MLA_DIM)
    ).astype(np.float16)
    return pool, lut


def _mla_row(lut: np.ndarray, b: int, pos: int) -> tuple[int, int]:
    return int(lut[b, pos // MLA_PAGE]), pos % MLA_PAGE


def mla_store_latent(kv: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """The GPU's latent norm: `fp16(fp16(kv * rsqrt(mean(kv^2) + eps)) *
    gamma)` (`_rms_norm_warp_tiling_subkernel`, `multiply_before_cast=False`)."""
    x = kv.astype(np.float64)
    inv = 1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + MLA_EPS)
    normed = (x * inv).astype(np.float16).astype(np.float64)
    return (normed * gamma.astype(np.float64)).astype(np.float16)


def mla_store_case(
    lengths: list[int], cache_lens: list[int], seed: int
) -> dict[str, np.ndarray]:
    """Inputs and goldens for `attention.glm53.mla.store_latent`."""
    rng = np.random.default_rng(seed)
    total = int(sum(lengths))
    magnitude = np.exp(rng.uniform(-2.0, 3.0, (total, 1)))
    kv = (rng.standard_normal((total, MLA_DIM)) * magnitude).astype(np.float16)
    gamma = rng.uniform(0.2, 2.0, MLA_DIM).astype(np.float16)
    pool, lut = _mla_pool(rng, lengths, cache_lens)
    pool_ref = pool.copy()
    touched = np.zeros(pool.shape, dtype=bool)
    rows = mla_store_latent(kv, gamma)
    offsets = _ragged(lengths)
    for b in range(len(lengths)):
        for i in range(lengths[b]):
            blk, r = _mla_row(lut, b, cache_lens[b] + i)
            pool_ref[blk, 0, MLA_LAYER, r, 0] = rows[offsets[b] + i]
            touched[blk, 0, MLA_LAYER, r, 0] = True
    ref64 = pool_ref.astype(np.float64)
    return {
        "kv": kv,
        "gamma": gamma,
        "pool": pool,
        "lut": lut,
        "row_offsets": offsets.astype(np.uint32),
        "cache_lengths": np.asarray(cache_lens, dtype=np.uint32),
        "pool_ref": pool_ref,
        # Untouched rows must come back bit-exact; a written element may sit
        # one fp16 ulp off where the fp32 norm rounds the other way.
        "pool_atol": np.where(touched, 6e-8 + 2.0**-9 * np.abs(ref64), 0.0),
    }


def mla_attention(
    q: np.ndarray,
    pool: np.ndarray,
    lut: np.ndarray,
    lengths: list[int],
    cache_lens: list[int],
) -> np.ndarray:
    """Dense absorbed MLA, float64: query row `i` of sequence `b` sits at
    `cache + i` and attends latent rows `[0, cache + i]` as both K and V."""
    out = np.zeros(q.shape, dtype=np.float64)
    offsets = _ragged(lengths)
    for b in range(len(lengths)):
        ctx = cache_lens[b] + lengths[b]
        if lengths[b] == 0:
            continue
        lat = np.stack(
            [
                pool[
                    _mla_row(lut, b, p)[0],
                    0,
                    MLA_LAYER,
                    _mla_row(lut, b, p)[1],
                    0,
                ]
                for p in range(ctx)
            ]
        ).astype(np.float64)
        rows = q[offsets[b] : offsets[b + 1]].astype(np.float64)
        pos = cache_lens[b] + np.arange(lengths[b])
        visible = np.arange(ctx)[None, :] <= pos[:, None]
        for h in range(q.shape[1]):
            s = MLA_SCALE * rows[:, h] @ lat.T
            s = np.where(visible, s, -np.inf)
            s = s - s.max(-1, keepdims=True)
            p = np.exp(s)
            p = p / p.sum(-1, keepdims=True)
            out[offsets[b] : offsets[b + 1], h] = p @ lat
    return out


def mla_attention_case(
    lengths: list[int], cache_lens: list[int], seed: int
) -> dict[str, np.ndarray]:
    """Inputs and goldens for `attention.glm53.mla.decode` at GLM's TP8 shape."""
    rng = np.random.default_rng(seed)
    total = int(sum(lengths))
    q = rng.standard_normal((total, MLA_HEADS, MLA_DIM)).astype(np.float16)
    pool, lut = _mla_pool(rng, lengths, cache_lens)
    return {
        "q": q,
        "pool": pool,
        "lut": lut,
        "row_offsets": _ragged(lengths).astype(np.uint32),
        "cache_lengths": np.asarray(cache_lens, dtype=np.uint32),
        "max_prompt_length": np.asarray([max(lengths)], dtype=np.uint32),
        "out_ref": mla_attention(q, pool, lut, lengths, cache_lens),
    }


# (sequence lengths, cache lengths before the step, seed).
MLA_STORE_CASES = {
    "T1": ([1], [100], 301),
    "T64": ([64], [0], 302),
    "T2048": ([2048], [0], 303),
    "ragged": ([3, 1, 60], [0, 200, 129], 304),
}
MLA_ATTENTION_CASES = {
    # Decode: one row, context 1, 64 and 2048.
    "decode_ctx1": ([1], [0], 311),
    "decode_ctx64": ([1], [63], 312),
    "decode_ctx2048": ([1], [2047], 313),
    "decode_ragged": ([1, 1, 1, 1], [0, 63, 500, 2047], 314),
    # Prefill from an empty cache: T = 1, 64, 2048.
    "prefill_T1": ([1], [0], 321),
    "prefill_T64": ([64], [0], 322),
    "prefill_T2048": ([2048], [0], 323),
    # A second chunk on a prior context, and a mixed ragged batch.
    "prefill_chunk": ([64], [100], 324),
    "prefill_ragged": ([5, 64, 1], [0, 10, 300], 325),
}


def mla_store_named(name: str) -> dict[str, np.ndarray]:
    lengths, cache_lens, seed = MLA_STORE_CASES[name]
    return mla_store_case(lengths, cache_lens, seed)


def mla_attention_named(name: str) -> dict[str, np.ndarray]:
    lengths, cache_lens, seed = MLA_ATTENTION_CASES[name]
    return mla_attention_case(lengths, cache_lens, seed)


# ===----------------------------------------------------------------------=== #
# Sparse MLA: the same block over GLM's k-pooled DSA selection.
# ===----------------------------------------------------------------------=== #

MLA_KPOOL = 4
"""`index_kpool`: tokens per pool the indexer scores."""
MLA_POOL_TOPK = 512
"""`index_topk // index_kpool`: pools each query keeps."""
MLA_SELECTION_WIDTH = MLA_POOL_TOPK * MLA_KPOOL + MLA_KPOOL - 1
"""2051: the selected pools' tokens, then the tail of up to 3 tokens."""
MLA_SPARSE_TILE = 64
"""Key slots per K/V tile of the QAIC HMX kernel (`BN`)."""


def mla_selection_row(
    rng: np.random.Generator, visible: int, select_all: bool
) -> np.ndarray:
    """One query's selection row, packed as `mla_kpool_expand_topk` packs it.

    The query sees positions `[0, visible)`. Its `visible // 4` complete pools
    are the candidates; the indexer keeps `min(512, pools)` of them in score
    order (a random order here), or with `select_all` every pool in
    ascending order, as the dragonfly indexer emits a row with at most 512
    candidates (so the walk, in the list's order, is the dense one); each
    expanded to its 4 positions, appends the `visible % 4` positions no
    complete pool covers, and pads with -1 to 2051.
    """
    pools = visible // MLA_KPOOL
    if select_all:
        assert pools <= MLA_POOL_TOPK, "every pool fits only up to 2051 keys"
        # Drawn and then sorted, so the generator's later draws are unchanged.
        chosen = np.sort(rng.permutation(pools))
    else:
        chosen = rng.choice(
            pools, size=min(MLA_POOL_TOPK, pools), replace=False
        )
    body = (chosen[:, None] * MLA_KPOOL + np.arange(MLA_KPOOL)).reshape(-1)
    tail = np.arange(pools * MLA_KPOOL, visible)
    row = np.full(MLA_SELECTION_WIDTH, -1, dtype=np.int32)
    row[: body.size] = body
    row[body.size : body.size + tail.size] = tail
    return row


def _mla_latent(
    pool: np.ndarray, lut: np.ndarray, b: int, ctx: int
) -> np.ndarray:
    """Sequence `b`'s first `ctx` latent rows of layer `MLA_LAYER`, float64."""
    pages = lut[b, : -(-ctx // MLA_PAGE)].astype(np.int64)
    rows = pool[pages, 0, MLA_LAYER, :, 0].reshape(-1, MLA_DIM)
    return rows[:ctx].astype(np.float64)


def mla_sparse_attention(
    q: np.ndarray,
    pool: np.ndarray,
    lut: np.ndarray,
    lengths: list[int],
    cache_lens: list[int],
    selection: np.ndarray,
) -> np.ndarray:
    """Sparse absorbed MLA, float64, as
    `glm5_next/layers/sparse_mla.py` calls
    `mla_decode_graph(sparse_indices=selection, physical_indices=False)`:
    query row `t` attends the latent rows its selection names (positions
    local to its sequence, -1 unused), each row both K and V."""
    out = np.zeros(q.shape, dtype=np.float64)
    offsets = _ragged(lengths)
    for b in range(len(lengths)):
        if lengths[b] == 0:
            continue
        lat = _mla_latent(pool, lut, b, cache_lens[b] + lengths[b])
        for i in range(lengths[b]):
            t = offsets[b] + i
            ids = selection[t]
            ids = np.unique(ids[ids >= 0])
            assert ids.size > 0 and ids[-1] <= cache_lens[b] + i
            keys = lat[ids]
            s = MLA_SCALE * (q[t].astype(np.float64) @ keys.T)
            s = s - s.max(-1, keepdims=True)
            p = np.exp(s)
            p = p / p.sum(-1, keepdims=True)
            out[t] = p @ keys
    return out


def mla_sparse_descriptors(
    lut: np.ndarray, b: int, row: np.ndarray, visible: int
) -> int:
    """KV gather descriptors one query row's unit issues, mirroring the kernel:
    the row's entries in the indexer's order up to its first -1
    (`leading_valid_rows`), gathered in 64-slot
    tiles by `gather_rows[coalesce=True]`, which emits one 2-D descriptor per
    run of slots adjacent in the cache and starts a new run at every tile;
    the last tile's unused slots are not loaded (the kernel zeroes them).
    Rows of one page are adjacent; pages of a multi-layer pool never are."""
    first_pad = np.flatnonzero(row < 0)
    ids = row[: first_pad[0] if first_pad.size else row.size].astype(np.int64)
    stride = MLA_LAYERS * MLA_PAGE
    addr = lut[b, ids // MLA_PAGE].astype(np.int64) * stride + ids % MLA_PAGE
    count = 0
    r = 0
    while r < ids.size:
        run_start = r
        count += 1
        r += 1
        while (
            r < ids.size
            and r % MLA_SPARSE_TILE != 0
            and addr[r] == addr[run_start] + (r - run_start)
        ):
            r += 1
    return count


def mla_sparse_case(
    lengths: list[int], cache_lens: list[int], seed: int, select_all: bool
) -> dict[str, np.ndarray]:
    """Inputs and goldens for `attention.glm53.mla.sparse` at GLM's TP8 shape."""
    rng = np.random.default_rng(seed)
    total = int(sum(lengths))
    q = rng.standard_normal((total, MLA_HEADS, MLA_DIM)).astype(np.float16)
    pool, lut = _mla_pool(rng, lengths, cache_lens)
    offsets = _ragged(lengths)
    selection = np.full((total, MLA_SELECTION_WIDTH), -1, dtype=np.int32)
    descriptors = np.zeros(total, dtype=np.int64)
    for b in range(len(lengths)):
        for i in range(lengths[b]):
            t = offsets[b] + i
            visible = cache_lens[b] + i + 1
            selection[t] = mla_selection_row(rng, visible, select_all)
            descriptors[t] = mla_sparse_descriptors(
                lut, b, selection[t], visible
            )
    return {
        "q": q,
        "pool": pool,
        "lut": lut,
        "row_offsets": offsets.astype(np.uint32),
        "cache_lengths": np.asarray(cache_lens, dtype=np.uint32),
        "max_prompt_length": np.asarray([max(lengths)], dtype=np.uint32),
        "selection": selection,
        "descriptors": descriptors,
        "out_ref": mla_sparse_attention(
            q, pool, lut, lengths, cache_lens, selection
        ),
    }


# (sequence lengths, cache lengths before the step, seed, every pool
# selected). At a context of at most 2051 keys the format selects every
# visible key, so the `*_all` cases are dense attention reached through the
# sparse load; the others keep 512 random pools of up to 2048.
MLA_SPARSE_CASES = {
    "decode_ctx2048_all": ([1], [2047], 411, True),
    "decode_ctx8192": ([1], [8191], 412, False),
    "decode_ragged": ([1, 1, 1, 1], [100, 2047, 5000, 8191], 413, False),
    "prefill_T64_all": ([64], [0], 421, True),
    "prefill_T64_ctx8192": ([64], [8128], 422, False),
    "prefill_T2048_all": ([2048], [0], 423, True),
    "prefill_T2048_ctx8192": ([2048], [6144], 424, False),
    "prefill_ragged": ([5, 64, 1], [0, 3000, 8191], 425, False),
}


def mla_sparse_named(name: str) -> dict[str, np.ndarray]:
    lengths, cache_lens, seed, select_all = MLA_SPARSE_CASES[name]
    return mla_sparse_case(lengths, cache_lens, seed, select_all)


def mla_sparse_is_all(name: str) -> bool:
    return MLA_SPARSE_CASES[name][3]


# ===----------------------------------------------------------------------=== #
# The whole stock op `attention.mla.graph.decode.paged.sparse`, as the stock
# `glm5_next` layer calls it in fp16.
# ===----------------------------------------------------------------------=== #

STOCK_MLA_ROPE = 64
"""Columns the stock layer adds to the 512-wide latent and each query head,
`mla_latent_pad_to - kv_lora_rank`."""
STOCK_MLA_ROW = MLA_DIM + STOCK_MLA_ROPE
STOCK_MLA_QK = 256
STOCK_MLA_V = 256
STOCK_MLA_TARGET_SCORE = 9.0
"""The score a query gives the key it is aimed at,
against a spread of about 0.6 for the others.
It holds most of the softmax over 2051 keys.
From about 10 on, the fp16 `exp` of the attention flushes the others to 0."""


class StockMlaRef(TypedDict):
    out: np.ndarray
    pool: np.ndarray
    latent: np.ndarray
    q_latent: np.ndarray
    attn_latent: np.ndarray


class StockMlaCase(TypedDict):
    q: np.ndarray
    kv: np.ndarray
    gamma: np.ndarray
    freqs: np.ndarray
    w_uk: np.ndarray
    w_uv: np.ndarray
    pool: np.ndarray
    lut: np.ndarray
    row_offsets: np.ndarray
    cache_lengths: np.ndarray
    max_prompt_length: np.ndarray
    max_cache_length: np.ndarray
    selection: np.ndarray
    topk_lengths: np.ndarray
    out_ref: np.ndarray
    pool_ref: np.ndarray
    pool_atol: np.ndarray


def stock_mla_freqs(positions: int) -> np.ndarray:
    """`RotaryEmbedding.freqs_cis` of the stock model, cast to fp16:
    `[positions, 64]` interleaved `(cos, sin)` pairs, theta 10000."""
    inv = 1.0 / 10000.0 ** (
        np.arange(0, STOCK_MLA_ROPE, 2, dtype=np.float32) / STOCK_MLA_ROPE
    )
    angle = np.arange(positions, dtype=np.float32)[:, None] * inv[None]
    pairs = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    return pairs.reshape(positions, STOCK_MLA_ROPE).astype(np.float16)


def stock_rope(x: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """`rope_value` in float64: the complex product of interleaved pairs."""
    x, freqs = x.astype(np.float64), freqs.astype(np.float64)
    re, im = x[..., 0::2], x[..., 1::2]
    cos, sin = freqs[..., 0::2], freqs[..., 1::2]
    out = np.empty(np.broadcast_shapes(x.shape, freqs.shape))
    out[..., 0::2] = re * cos - im * sin
    out[..., 1::2] = re * sin + im * cos
    return out


def stock_mla_positions(
    lengths: list[int], cache_lens: list[int]
) -> list[tuple[int, int]]:
    """`(sequence, position)` of every row of a ragged step."""
    return [
        (b, c + i)
        for b, (n, c) in enumerate(zip(lengths, cache_lens, strict=True))
        for i in range(n)
    ]


def stock_selection_length(visible: int) -> int:
    """`SparseRowLayout.valid_len` of the k-pooled row: at most 512 pools of 4,
    then the keys no complete pool covers."""
    pools, tail = divmod(visible, MLA_KPOOL)
    return MLA_KPOOL * min(pools, MLA_POOL_TOPK) + tail


def stock_mla_store(
    kv: np.ndarray, gamma: np.ndarray, freqs: np.ndarray
) -> np.ndarray:
    """The fp16 cache rows of `kv [T, 576]`, `freqs` being each row's own.

    The RMS norm covers the 512 latent columns only,
    and the last 64 columns are rotated instead.
    """
    latent = mla_store_latent(kv[:, :MLA_DIM], gamma)
    rope = stock_rope(kv[:, MLA_DIM:], freqs).astype(np.float16)
    return np.concatenate([latent, rope], axis=-1)


def stock_mla_ref(
    q: np.ndarray,
    kv: np.ndarray,
    gamma: np.ndarray,
    freqs: np.ndarray,
    w_uk: np.ndarray,
    w_uv: np.ndarray,
    pool: np.ndarray,
    lut: np.ndarray,
    lengths: list[int],
    cache_lens: list[int],
    selection: np.ndarray,
) -> StockMlaRef:
    """The stock op in float64, from `mla_decode_branch_bf16`.

    Only the cache rows are rounded to fp16, since the op stores them so.
    `latent` holds the rows this step writes,
    `q_latent [T, H, 576]` the absorbed query,
    and `attn_latent [T, H, 512]` the attention output before `w_uv`.
    """
    rows = stock_mla_positions(lengths, cache_lens)
    positions = np.asarray([p for _, p in rows], dtype=np.int64)
    row_freqs = freqs[positions]
    latent = stock_mla_store(kv, gamma, row_freqs)
    pool = pool.copy()
    for t, (b, pos) in enumerate(rows):
        block, slot = _mla_row(lut, b, pos)
        pool[block, 0, MLA_LAYER, slot, 0] = latent[t]

    absorbed = np.einsum(
        "thk,hlk->thl",
        q[..., :STOCK_MLA_QK].astype(np.float64),
        w_uk.astype(np.float64),
        optimize=True,
    )
    q_latent = np.concatenate(
        [absorbed, stock_rope(q[..., STOCK_MLA_QK:], row_freqs[:, None])],
        axis=-1,
    )
    attn = np.zeros((*q.shape[:2], MLA_DIM), dtype=np.float64)
    for t, (b, pos) in enumerate(rows):
        # The softmax takes the packed entries before the first -1,
        # up to the row's closed-form length, at or before the query.
        ids = selection[t, : stock_selection_length(pos + 1)]
        pads = np.flatnonzero(ids < 0)
        ids = ids[: pads[0]] if pads.size else ids
        ids = ids[ids <= pos].astype(np.int64)
        keys = pool[
            lut[b, ids // MLA_PAGE], 0, MLA_LAYER, ids % MLA_PAGE, 0
        ].astype(np.float64)
        # The key is the whole row, the value its latent columns.
        s = MLA_SCALE * (q_latent[t] @ keys.T)
        p = np.exp(s - s.max(-1, keepdims=True))
        p = p / p.sum(-1, keepdims=True)
        attn[t] = p @ keys[:, :MLA_DIM]
    out = np.einsum(
        "thl,hvl->thv", attn, w_uv.astype(np.float64), optimize=True
    )
    return {
        "out": out,
        "pool": pool,
        "latent": latent,
        "q_latent": q_latent,
        "attn_latent": attn,
    }


def _stock_mla_target(
    t: int, h: int, pos: int, chunk_start: int, ids: np.ndarray
) -> int | None:
    """The position head `h` of row `t` aims its query at, or `None`.

    The targets cycle over the entries
    a wrong gather, mask, or length would lose,
    and over positions the row must not read.
    """
    if h % 2 == 0:
        return None
    chosen = set(ids.tolist())
    unread = next((p for p in range(pos, -1, -1) if p not in chosen), None)
    targets = [
        pos,  # The row this very token stores.
        int(ids[0]),
        int(ids[-1]),
        unread,  # Visible but not selected.
        chunk_start if chunk_start in chosen else pos,
        pos + 1,  # A later row of the same chunk, if there is one.
        int(ids[min(63, ids.size - 1)]),
        int(ids[min(64, ids.size - 1)]),
        int(ids[min(2047, ids.size - 1)]),
    ]
    return targets[(t + h // 2) % len(targets)]


def stock_mla_case(
    heads: int,
    lengths: list[int],
    cache_lens: list[int],
    seed: int,
    rope_tail: bool = False,
    physical_pages: int | None = None,
    selection: np.ndarray | None = None,
) -> StockMlaCase:
    """Inputs and goldens for one step of the stock op.

    Even heads draw random queries.
    Odd heads aim at one key each (`_stock_mla_target`),
    so a wrong position changes the output by its own size,
    where the mean of 2051 random keys would hide it.
    `rope_tail` fills the columns the NoPE model leaves zero.
    `physical_pages` caches the old tokens in that many pages,
    which the lookup table repeats, to keep a long context small.
    `selection` replaces the random pools.
    """
    rng = np.random.default_rng([seed, heads])
    total = int(sum(lengths))
    rows = stock_mla_positions(lengths, cache_lens)
    offsets = _ragged(lengths)
    pad = STOCK_MLA_ROPE

    def normal(*shape: int) -> np.ndarray:
        return rng.standard_normal(shape, dtype=np.float32)

    pages = [
        -(-(c + n) // MLA_PAGE)
        for c, n in zip(cache_lens, lengths, strict=True)
    ]
    lut = np.zeros((len(lengths), max(max(pages), 1)), dtype=np.uint32)
    if physical_pages is None:
        blocks = max(sum(pages), 1)
        ids = rng.permutation(blocks)
        ends = np.cumsum(pages)
        for b, p in enumerate(pages):
            lut[b, :p] = ids[ends[b] - p : ends[b]]
    else:
        assert len(lengths) == 1
        written = pages[0] - cache_lens[0] // MLA_PAGE
        blocks = physical_pages + written
        old = pages[0] - written
        lut[0, :old] = rng.integers(0, physical_pages, old)
        lut[0, old : pages[0]] = physical_pages + np.arange(written)
    gamma = rng.uniform(0.5, 1.5, MLA_DIM).astype(np.float16)
    pool = np.zeros(
        (blocks, 1, MLA_LAYERS, MLA_PAGE, 1, STOCK_MLA_ROW), dtype=np.float16
    )
    pool[..., :MLA_DIM] = normal(*pool.shape[:-1], MLA_DIM)
    # Row magnitudes from 0.14 to 20, which the norm must remove.
    kv = np.zeros((total, STOCK_MLA_ROW), dtype=np.float16)
    kv[:, :MLA_DIM] = normal(total, MLA_DIM) * np.exp(
        rng.uniform(-2.0, 3.0, (total, 1))
    )
    w_uk = (normal(heads, MLA_DIM, STOCK_MLA_QK) / 16.0).astype(np.float16)
    w_uv = (normal(heads, STOCK_MLA_V, MLA_DIM) / MLA_DIM**0.5).astype(
        np.float16
    )
    q = np.zeros((total, heads, STOCK_MLA_QK + pad), dtype=np.float16)
    q[..., :STOCK_MLA_QK] = normal(total, heads, STOCK_MLA_QK)
    if rope_tail:
        pool[..., MLA_DIM:] = normal(*pool.shape[:-1], pad)
        kv[:, MLA_DIM:] = normal(total, pad)
        q[..., STOCK_MLA_QK:] = normal(total, heads, pad)
    last = max(c + n for c, n in zip(cache_lens, lengths, strict=True))
    freqs = stock_mla_freqs(last + 1)

    if selection is None:
        selection = np.full((total, MLA_SELECTION_WIDTH), -1, dtype=np.int32)
        for t, (_, pos) in enumerate(rows):
            selection[t] = mla_selection_row(rng, pos + 1, select_all=False)
    latent = stock_mla_store(
        kv, gamma, freqs[np.asarray([p for _, p in rows], dtype=np.int64)]
    )
    for t, (b, pos) in enumerate(rows):
        chunk_start = cache_lens[b]
        ids = selection[t][selection[t] >= 0]
        for h in range(heads):
            target = _stock_mla_target(t, h, pos, chunk_start, ids)
            if target is None or target >= chunk_start + lengths[b]:
                continue
            if target >= chunk_start:
                key = latent[offsets[b] + target - chunk_start]
            else:
                block, slot = _mla_row(lut, b, target)
                key = pool[block, 0, MLA_LAYER, slot, 0]
            aim = key[:MLA_DIM].astype(np.float64) @ w_uk[h].astype(np.float64)
            score = MLA_SCALE * float(aim @ aim)
            # The rope columns are drawn already, and add their own score.
            rope = stock_rope(q[t, h, STOCK_MLA_QK:], freqs[pos])
            rest = MLA_SCALE * float(rope @ key[MLA_DIM:].astype(np.float64))
            q[t, h, :STOCK_MLA_QK] = aim * (
                (STOCK_MLA_TARGET_SCORE - rest) / score
            )

    ref = stock_mla_ref(
        q,
        kv,
        gamma,
        freqs,
        w_uk,
        w_uv,
        pool,
        lut,
        lengths,
        cache_lens,
        selection,
    )
    pool_atol = np.zeros(pool.shape, dtype=np.float32)
    for t, (b, pos) in enumerate(rows):
        block, slot = _mla_row(lut, b, pos)
        row = np.abs(latent[t].astype(np.float32))
        # The norm rounds to fp16 before and after gamma, so an fp32 error
        # that flips the first rounding can move the result by two ulps.
        row[:MLA_DIM] = 6e-8 + 2.0**-9 * row[:MLA_DIM]
        # Two fp16 roundings of terms no larger than the pair,
        # and exactly zero for the zero columns.
        pairs = np.abs(kv[t, MLA_DIM:].astype(np.float32)).reshape(-1, 2)
        row[MLA_DIM:] = 2.0**-9 * np.repeat(pairs.sum(-1), 2)
        pool_atol[block, 0, MLA_LAYER, slot, 0] = row
    return {
        "q": q,
        "kv": kv,
        "gamma": gamma,
        "freqs": freqs,
        "w_uk": w_uk,
        "w_uv": w_uv,
        "pool": pool,
        "lut": lut,
        "row_offsets": offsets.astype(np.uint32),
        "cache_lengths": np.asarray(cache_lens, dtype=np.uint32),
        "max_prompt_length": np.asarray([max(lengths)], dtype=np.uint32),
        "max_cache_length": np.asarray([last], dtype=np.uint32),
        "selection": selection,
        # The stock layer passes the width, not the count of valid entries.
        "topk_lengths": np.full(total, MLA_SELECTION_WIDTH, dtype=np.int32),
        "out_ref": ref["out"],
        "pool_ref": ref["pool"],
        "pool_atol": pool_atol,
    }


# (sequence lengths, cache lengths before the step, seed).
# A query sees its cache length plus one:
# 2051 is the first to rank its pools, 2050 fills all 2051 entries,
# and 2047 leaves the tail empty.
STOCK_MLA_CASES: dict[str, tuple[list[int], list[int], int]] = {
    "decode_first": ([1], [0], 701),
    "decode_1": ([1], [8192], 702),
    "decode_8": ([1] * 8, [0, 1, 2, 2047, 2048, 2050, 2051, 8191], 703),
    "decode_32": (
        [1] * 32,
        [*range(2044, 2054), *range(8), *range(60, 68), 127, 128, 129, 255]
        + [8191, 8192],
        704,
    ),
    "prefill_3": ([3], [0], 711),
    "prefill_4": ([4], [2046], 712),
    "prefill_5": ([5], [8189], 713),
    "prefill_128": ([128], [0], 714),
    "prefill_128_ctx2000": ([128], [2000], 715),
    "ragged": ([5, 1, 3, 1, 128, 4], [0, 2047, 2048, 8191, 2052, 3], 721),
    "empty_sequence": ([1, 0, 2], [7, 5, 2047], 722),
    # The 2048 rows of a full prefill step, split over three sequences.
    "ragged_2048": ([2045, 1, 2], [2052, 8191, 0], 723),
    # Positions past 16 bits.
    "decode_ctx65540": ([1], [65540], 731),
    # Outside the NoPE model: the op also takes nonzero rope columns.
    # 34 rows take the weight products to HMX,
    # which must not read or write the rope columns.
    "rope_tail": ([33, 1], [2046, 131], 732),
    "no_rows": ([0, 0], [5, 0], 741),
}


def stock_mla_case_names(heads: int, selected: str = "") -> list[str]:
    """The cases a head count runs, or the comma-separated `selected`."""
    if selected:
        return str(selected).split(",")
    if heads == 16:
        return list(STOCK_MLA_CASES)
    return ["decode_8", "prefill_5", "prefill_128_ctx2000", "ragged", "no_rows"]


def stock_mla_named(name: str, heads: int) -> StockMlaCase:
    lengths, cache_lens, seed = STOCK_MLA_CASES[name]
    return stock_mla_case(
        heads,
        lengths,
        cache_lens,
        seed,
        rope_tail=name == "rope_tail",
        physical_pages=16 if name == "decode_ctx65540" else None,
    )


STOCK_MLA_ROW_TOL = 1e-2
"""The relative RMS error an output row may have.

The attention's fp16 `exp` sets the error, up to 6e-3 over the cases:
it is a quadratic, and flushes keys that score about 10 below the running
maximum, which is what a row with a peak of 9 loses most to."""


def stock_mla_out_report(
    name: str, got: np.ndarray, ref: np.ndarray
) -> tuple[bool, str]:
    """Grades each `(token, head)` row on its own, by `||err|| / ||ref||`,
    so one wrong row can't hide among thousands of right ones."""
    got64 = got.astype(np.float64)
    finite = bool(np.isfinite(got64).all())
    if not ref.size:
        return got.shape == ref.shape, f"{name}: no rows, shape {got.shape}"
    err = np.linalg.norm(got64 - ref, axis=-1) / np.linalg.norm(ref, axis=-1)
    worst = np.unravel_index(int(np.argmax(err)), err.shape)
    ok = finite and bool((err <= STOCK_MLA_ROW_TOL).all())
    return ok, (
        f"{name}: worst row (token, head)=({worst[0]}, {worst[1]}) "
        f"rel_rms={float(err[worst]):.3e} median={float(np.median(err)):.3e} "
        f"over={int((err > STOCK_MLA_ROW_TOL).sum())}/{err.size} "
        f"finite={finite} tol={STOCK_MLA_ROW_TOL:g} "
        f"-> {'PASS' if ok else 'FAIL'}"
    )


def stock_mla_pool_report(
    name: str, got: np.ndarray, c: StockMlaCase
) -> tuple[bool, str]:
    """Whether the rows the step writes are within `pool_atol`,
    and every other element, the other layer's included, is unchanged."""
    ref, atol = c["pool_ref"], c["pool_atol"]
    err = np.abs(got.astype(np.float32) - ref.astype(np.float32))
    # A NaN fails this comparison too.
    bad = ~(err <= atol)
    written = np.zeros(got.shape[:-1], dtype=bool)
    batch = zip(c["row_offsets"], c["row_offsets"][1:], strict=False)
    lengths = [int(hi) - int(lo) for lo, hi in batch]
    cache_lens = [int(n) for n in c["cache_lengths"]]
    for b, pos in stock_mla_positions(lengths, cache_lens):
        block, slot = _mla_row(c["lut"], b, pos)
        written[block, 0, MLA_LAYER, slot, 0] = True
    stray = int(bad[~written].sum())
    wrong = int(bad[written].sum())
    ok = not stray and not wrong
    return ok, (
        f"{name}: rows written={int(written.sum())} elements wrong={wrong} "
        f"changed elsewhere={stray} -> {'PASS' if ok else 'FAIL'}"
    )


# ===----------------------------------------------------------------------=== #
# Sparse MLA over a token-level top-2048 selection: Mistral Large 4.
# ===----------------------------------------------------------------------=== #

ML4_TOPK = 2048
"""`index_topk`: tokens a token-level indexer keeps, the selection width."""
ML4_SCALE = 128.0**-0.5
"""`qk_head_dim ** -0.5` from the config's 128, on rope and NoPE layers."""


def ml4_selection_row(rng: np.random.Generator, visible: int) -> np.ndarray:
    """One query's top-k row: `min(2048, visible)` distinct positions of
    `[0, visible)` in a random (score) order, then -1."""
    chosen = rng.choice(visible, size=min(ML4_TOPK, visible), replace=False)
    row = np.full(ML4_TOPK, -1, dtype=np.int32)
    row[: chosen.size] = chosen
    return row


def ml4_mla_case(
    lengths: list[int],
    cache_lens: list[int],
    seed: int,
    rope_dim: int,
    with_ref: bool = True,
    width: int = ML4_TOPK,
) -> dict[str, np.ndarray]:
    """Inputs and the float64 golden for `attention.glm53.mla.sparse` at
    `selection_width` 2048 and scale `128 ** -0.5`, 8 heads (TP8): `q` and
    cache rows `512 + rope_dim` wide, the key the whole row and the value
    its leading 512. `with_ref=False` skips the golden (benchmark inputs);
    `width` above 2048 pads each selection row with -1."""
    rng = np.random.default_rng(seed)
    row = MLA_DIM + rope_dim
    total = int(sum(lengths))
    q = rng.standard_normal((total, MLA_HEADS, row)).astype(np.float16)
    pages = [
        -(-(c + n) // MLA_PAGE)
        for c, n in zip(cache_lens, lengths, strict=True)
    ]
    ids = rng.permutation(sum(pages))
    lut = np.zeros((len(lengths), max(max(pages), 1)), dtype=np.uint32)
    k = 0
    for b, p in enumerate(pages):
        lut[b, :p] = ids[k : k + p]
        k += p
    pool = rng.standard_normal(
        (max(sum(pages), 1), 1, MLA_LAYERS, MLA_PAGE, 1, row)
    ).astype(np.float16)
    offsets = _ragged(lengths)
    selection = np.full((total, width), -1, dtype=np.int32)
    for b in range(len(lengths)):
        for i in range(lengths[b]):
            selection[offsets[b] + i, :ML4_TOPK] = ml4_selection_row(
                rng, cache_lens[b] + i + 1
            )
    inputs = {
        "q": q,
        "q_alt": rng.standard_normal(q.shape).astype(np.float16),
        "pool": pool,
        "lut": lut,
        "row_offsets": offsets.astype(np.uint32),
        "cache_lengths": np.asarray(cache_lens, dtype=np.uint32),
        "selection": selection,
        "out_ref": None,
    }
    if with_ref:
        inputs["out_ref"] = ml4_mla_ref(inputs, lengths)
    return inputs


def ml4_mla_ref(
    inputs: dict[str, np.ndarray], lengths: list[int]
) -> np.ndarray:
    """The float64 golden of `ml4_mla_case`'s inputs: per row, softmax over
    the selected keys of `ML4_SCALE * q . key`, times their latent parts."""
    q, pool, lut = inputs["q"], inputs["pool"], inputs["lut"]
    selection = inputs["selection"]
    row = q.shape[-1]
    offsets = _ragged(lengths)
    out = np.zeros((q.shape[0], MLA_HEADS, MLA_DIM), dtype=np.float64)
    for b in range(len(lengths)):
        ctx = int(inputs["cache_lengths"][b]) + lengths[b]
        rows = pool[
            lut[b, : -(-ctx // MLA_PAGE)].astype(np.int64),
            0,
            MLA_LAYER,
            :,
            0,
        ].reshape(-1, row)[:ctx]
        lat = rows.astype(np.float64)
        for i in range(lengths[b]):
            t = offsets[b] + i
            sel = selection[t]
            sel = sel[sel >= 0]
            keys = lat[sel]
            s = ML4_SCALE * (q[t].astype(np.float64) @ keys.T)
            s = s - s.max(-1, keepdims=True)
            p = np.exp(s)
            p = p / p.sum(-1, keepdims=True)
            out[t] = p @ keys[:, :MLA_DIM]
    return out


ML4_LAZY_GAPS = (5.0, 4.0, 3.0, 2.5, 1.9, 1.0, 0.0, -2.0)
"""Per head, how far the scores of keys 704-767 sit above every other key's
(0) in `ml4_mla_lazy_rescale_case`."""


def ml4_mla_lazy_rescale_case(rope_dim: int) -> dict[str, np.ndarray]:
    """One decode row over 772 keys in order (cache length 771) whose keys
    704-767, the 12th 64-key tile, score `ML4_LAZY_GAPS[h]` above all the
    others and carry 40 in value channel 100. On Skye 200 (4 cores, one key
    group a core, tiles 10-12 on the last) the core's first tile sets the
    running max at 0, so a held max over-scales the 12th tile's P by
    exp(gap): above exp(3.24) its fp16 P.V tile in channel 100 passes 65504.
    Mistral Large 4's latent rows hit this at a gap of 5.41 under the
    kernel's default lazy threshold of 5.5."""
    inputs = ml4_mla_case([1], [771], 531, rope_dim, with_ref=False)
    q = np.zeros_like(inputs["q"])
    pool = inputs["pool"]
    lut = inputs["lut"]
    # Scores come from one rope channel: q is `gap` there and 0 elsewhere,
    # the key 128 ** 0.5 on the tile and 0 on every other key.
    col = MLA_DIM
    q[0, :, col] = np.asarray(ML4_LAZY_GAPS, dtype=np.float16)
    flat = pool[lut[0].astype(np.int64), 0, MLA_LAYER, :, 0].reshape(
        -1, pool.shape[-1]
    )
    flat[:, col] = 0
    flat[704:768, col] = np.float16(128.0**0.5)
    flat[704:768, 100] = 40
    pool[lut[0].astype(np.int64), 0, MLA_LAYER, :, 0] = flat.reshape(
        lut.shape[1], MLA_PAGE, -1
    )
    selection = np.full((1, ML4_TOPK), -1, dtype=np.int32)
    selection[0, :772] = np.arange(772, dtype=np.int32)
    inputs["q"] = q
    inputs["selection"] = selection
    inputs["out_ref"] = ml4_mla_ref(inputs, [1])
    return inputs


# (sequence lengths, cache lengths before the step, seed), smallest first:
# prime and ragged row counts and contexts, below, at and past 2048 keys.
ML4_MLA_CASES = {
    "decode_ctx1": ([1], [0], 511),
    "decode_ctx7": ([1], [6], 512),
    "decode_ragged": ([1, 1, 1, 1, 1], [0, 12, 2046, 2047, 5003], 513),
    "prefill_T7": ([7], [0], 521),
    "prefill_T131_ctx1990": ([131], [1990], 522),
    "prefill_ragged": ([5, 67, 1, 13], [0, 3001, 8190, 2039], 523),
    "prefill_T521_ctx2500": ([521], [2500], 524),
}


def ml4_mla_named(name: str, rope_dim: int) -> dict[str, np.ndarray]:
    if name == "decode_lazy_rescale":
        return ml4_mla_lazy_rescale_case(rope_dim)
    lengths, cache_lens, seed = ML4_MLA_CASES[name]
    return ml4_mla_case(lengths, cache_lens, seed + rope_dim, rope_dim)


def bit_identical(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two arrays hold the same bytes."""
    return a.tobytes() == b.tobytes()


# ===----------------------------------------------------------------------=== #
# Rope tails of Mistral Large 4's rope layers: the latent store with a 64-wide
# rope key and the query's rope part into the absorbed query.
# ===----------------------------------------------------------------------=== #

ML4_ROPE = 64


def ml4_freqs(positions: int) -> np.ndarray:
    """`[positions, 64]` fp16: 32 interleaved (cos, sin) pairs a position."""
    inv = 10000.0 ** (-np.arange(0, ML4_ROPE, 2, dtype=np.float64) / ML4_ROPE)
    ang = np.arange(positions, dtype=np.float64)[:, None] * inv[None, :]
    out = np.empty((positions, ML4_ROPE), dtype=np.float64)
    out[:, 0::2] = np.cos(ang)
    out[:, 1::2] = np.sin(ang)
    return out.astype(np.float16)


def ml4_rope(x16: np.ndarray, f16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interleaved RoPE of `x16 [..., 64]` by `f16 [..., 64]` in fp32, rounded
    to fp16, and the per-element tolerance of the device's fp32 rounding:
    one fp16 ulp plus 2^-21 of `|re cos| + |im sin|`."""
    f = np.float32
    x = x16.astype(f)
    c = f16[..., 0::2].astype(f)
    s = f16[..., 1::2].astype(f)
    re = x[..., 0::2]
    im = x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = (re * c).astype(f) - (im * s).astype(f)
    out[..., 1::2] = (re * s).astype(f) + (im * c).astype(f)
    mag = np.empty_like(x, dtype=np.float64)
    mag[..., 0::2] = np.abs(re * c) + np.abs(im * s)
    mag[..., 1::2] = np.abs(re * s) + np.abs(im * c)
    out16 = out.astype(np.float16)
    tol = np.spacing(np.abs(out16)).astype(np.float64) + mag * 2.0**-21
    return out16, tol


def _ml4_positions(lengths: list[int], cache_lens: list[int]) -> np.ndarray:
    return np.concatenate(
        [c + np.arange(n) for n, c in zip(lengths, cache_lens, strict=True)]
    ).astype(np.int64)


def ml4_store_rope_case(
    lengths: list[int], cache_lens: list[int], seed: int
) -> dict[str, np.ndarray]:
    """Inputs and goldens for `attention.glm53.mla.store_latent_rope`: `kv
    [T, 576]`, the pool `[blocks, 1, 2, 128, 1, 576]` written at layer 1."""
    rng = np.random.default_rng(seed)
    total = int(sum(lengths))
    width = MLA_DIM + ML4_ROPE
    magnitude = np.exp(rng.uniform(-2.0, 3.0, (total, 1)))
    kv = (rng.standard_normal((total, width)) * magnitude).astype(np.float16)
    kv_alt = (rng.standard_normal((total, width)) * magnitude).astype(
        np.float16
    )
    gamma = rng.uniform(0.2, 2.0, MLA_DIM).astype(np.float16)
    pages = [
        -(-(c + n) // MLA_PAGE)
        for c, n in zip(cache_lens, lengths, strict=True)
    ]
    ids = rng.permutation(sum(pages))
    lut = np.zeros((len(lengths), max(pages)), dtype=np.uint32)
    k = 0
    for b, p in enumerate(pages):
        lut[b, :p] = ids[k : k + p]
        k += p
    pool = rng.standard_normal(
        (sum(pages), 1, MLA_LAYERS, MLA_PAGE, 1, width)
    ).astype(np.float16)
    pos = _ml4_positions(lengths, cache_lens)
    freqs = ml4_freqs(int(pos.max()) + 1)
    rows = np.empty_like(kv)
    rows[:, :MLA_DIM] = mla_store_latent(kv[:, :MLA_DIM], gamma)
    tail, tail_tol = ml4_rope(kv[:, MLA_DIM:], freqs[pos])
    rows[:, MLA_DIM:] = tail
    head_tol = 6e-8 + 2.0**-9 * np.abs(rows[:, :MLA_DIM].astype(np.float64))
    offsets = _ragged(lengths)
    slot = np.zeros((total, 2), dtype=np.int64)
    for b in range(len(lengths)):
        for i in range(lengths[b]):
            p = cache_lens[b] + i
            slot[offsets[b] + i] = (lut[b, p // MLA_PAGE], p % MLA_PAGE)
    return {
        "kv": kv,
        "kv_alt": kv_alt,
        "gamma": gamma,
        "pool": pool,
        "lut": lut,
        "freqs": freqs,
        "row_offsets": offsets.astype(np.uint32),
        "cache_lengths": np.asarray(cache_lens, dtype=np.uint32),
        "rows_ref": rows,
        "rows_tol": np.concatenate([head_tol, tail_tol], axis=1),
        "slot": slot,
    }


def ml4_stored_rows(pool: np.ndarray, slot: np.ndarray) -> np.ndarray:
    """The pool rows a store wrote, in token order."""
    return pool[slot[:, 0], 0, MLA_LAYER, slot[:, 1], 0]


def ml4_rope_q_case(
    lengths: list[int], cache_lens: list[int], seed: int, heads: int = 8
) -> dict[str, np.ndarray]:
    """Inputs and goldens for `attention.glm53.mla.rope_q`: `q [T, H, 192]`
    (128 + 64), `q_latent [T, H, 576]` whose leading 512 must stay."""
    rng = np.random.default_rng(seed)
    total = int(sum(lengths))
    q = (rng.standard_normal((total, heads, 128 + ML4_ROPE)) * 3).astype(
        np.float16
    )
    q_alt = (rng.standard_normal(q.shape) * 3).astype(np.float16)
    q_latent = rng.standard_normal((total, heads, MLA_DIM + ML4_ROPE)).astype(
        np.float16
    )
    pos = _ml4_positions(lengths, cache_lens)
    freqs = ml4_freqs(int(pos.max()) + 1)
    tail, tol = ml4_rope(q[:, :, 128:], freqs[pos][:, None, :])
    ref = q_latent.copy()
    ref[:, :, MLA_DIM:] = tail
    full_tol = np.zeros(ref.shape, dtype=np.float64)
    full_tol[:, :, MLA_DIM:] = tol
    return {
        "q": q,
        "q_alt": q_alt,
        "q_latent": q_latent,
        "freqs": freqs,
        "row_offsets": _ragged(lengths).astype(np.uint32),
        "cache_lengths": np.asarray(cache_lens, dtype=np.uint32),
        "ref": ref,
        "tol": full_tol,
    }


# (lengths, cache lengths, seed), smallest first, prime and ragged.
ML4_ROPE_CASES = {
    "decode_ctx1": ([1], [0], 711),
    "decode_ctx2048": ([1], [2047], 712),
    "ragged": ([3, 1, 61], [0, 200, 129], 713),
    "prefill_T131_ctx1990": ([131], [1990], 714),
}


def ml4_rope_case(kind: str, name: str) -> dict[str, np.ndarray]:
    lengths, cache_lens, seed = ML4_ROPE_CASES[name]
    if kind == "store":
        return ml4_store_rope_case(lengths, cache_lens, seed)
    return ml4_rope_q_case(lengths, cache_lens, seed)


def within(
    label: str, got: np.ndarray, ref: np.ndarray, tol: np.ndarray
) -> tuple[bool, str]:
    """Every element within its tolerance (0 = bit-exact)."""
    err = np.abs(got.astype(np.float64) - ref.astype(np.float64))
    ok = bool(np.isfinite(got.astype(np.float64)).all()) and bool(
        (err <= tol).all()
    )
    ratio = float((err / np.maximum(tol, 1e-30)).max()) if err.size else 0.0
    exact = int((got.view(np.int16) == ref.view(np.int16)).sum())
    return ok, (
        f"{label}: bit-identical {exact}/{got.size}, max err / tol"
        f" {ratio:.2f}, max abs err {float(err.max()):.3e}"
        f" -> {'PASS' if ok else 'FAIL'}"
    )


def kernel_compare(
    name: str, got: np.ndarray, ref: np.ndarray, atol: float, rtol: float
) -> tuple[bool, str]:
    """Compares two fp16 kernel outputs element for element.

    Passes when every element is within `atol + rtol * |ref|`, the golden
    tolerance with the other kernel as the reference. The summary counts the
    differing elements, the largest difference in fp16 ulps of the element
    (inflated near zero, where an ulp is tiny) and in ulps at the output's
    peak magnitude, and says whether the two are bit-identical.
    """
    a = got.astype(np.float16).view(np.int16).astype(np.int64)
    b = ref.astype(np.float16).view(np.int16).astype(np.int64)
    # Order the fp16 bit patterns so neighbours differ by 1 across zero.
    a = np.where(a < 0, -32768 - a, a)
    b = np.where(b < 0, -32768 - b, b)
    ulps = np.abs(a - b)
    got64 = got.astype(np.float64)
    ref64 = ref.astype(np.float64)
    diff = np.abs(got64 - ref64)
    peak = float(np.abs(ref64).max()) if ref64.size else 0.0
    peak_ulp = float(np.spacing(np.float16(peak))) if peak else 1.0
    ok = bool(np.isfinite(got64).all()) and bool(
        (diff <= atol + rtol * np.abs(ref64)).all()
    )
    differing = int((ulps > 0).sum())
    line = (
        f"{name}: differing={differing}/{ulps.size} "
        f"bit_identical={differing == 0} "
        f"max_ulps={int(ulps.max()) if ulps.size else 0} "
        f"max_abs={float(diff.max()) if diff.size else 0.0:.3e} "
        f"=({float(diff.max()) / peak_ulp if diff.size else 0.0:.2f} ulp at "
        f"max|ref|={peak:.3e}) tol={atol:g}+{rtol:g}|ref| "
        f"-> {'PASS' if ok else 'FAIL'}"
    )
    return ok, line


# ===----------------------------------------------------------------------=== #
# Comparison.
# ===----------------------------------------------------------------------=== #


def empty(shape: list[int], dtype: str) -> np.ndarray:
    """A C-contiguous output buffer the Mojo side copies the device into."""
    return np.zeros(tuple(int(s) for s in shape), dtype=np.dtype(dtype))


def report(
    name: str,
    got: np.ndarray,
    ref: np.ndarray,
    atol: float,
    rtol: float,
    atol_scale: np.ndarray | None = None,
) -> tuple[bool, str]:
    """Compares a device output with its golden.

    Passes when every element is finite and within `atol * atol_scale +
    rtol * |ref|`, `atol_scale` being 1 when not given.
    Returns the verdict and a one-line summary: max abs error, max relative
    error over elements with `|ref| > 1e-3 * max|ref|`, and relative RMS
    error `||got - ref|| / ||ref||`.
    """
    got64 = got.astype(np.float64)
    ref64 = np.asarray(ref, dtype=np.float64)
    finite = bool(np.isfinite(got64).all())
    err = np.abs(got64 - ref64)
    max_abs = float(err.max()) if err.size else 0.0
    peak = float(np.abs(ref64).max()) if ref64.size else 0.0
    sig = np.abs(ref64) > 1e-3 * peak
    max_rel = float((err[sig] / np.abs(ref64[sig])).max()) if sig.any() else 0.0
    differing = int((got64 != ref64).sum())
    norm = float(np.linalg.norm(ref64))
    rel_rms = float(np.linalg.norm(got64 - ref64) / norm) if norm else 0.0
    scale = 1.0 if atol_scale is None else np.asarray(atol_scale, np.float64)
    ok = finite and bool((err <= atol * scale + rtol * np.abs(ref64)).all())
    line = (
        f"{name}: max_abs={max_abs:.3e} max_rel={max_rel:.3e} "
        f"rel_rms={rel_rms:.3e} max|ref|={peak:.3e} "
        f"differing={differing}/{ref64.size} finite={finite} "
        f"tol={'per-element' if atol_scale is not None else f'{atol:g}'}"
        f"+{rtol:g}|ref| "
        f"-> {'PASS' if ok else 'FAIL'}"
    )
    return ok, line


# ===----------------------------------------------------------------------=== #
# Named cases, so the seeds live in one place.
# ===----------------------------------------------------------------------=== #

# (sequence lengths, pool rows they run in, pool rows, seed). `T*` are the
# phase 3 gate's single-sequence cases; `ragged` runs three sequences in a
# permuted pool, one shorter than the conv window.
KDA_CASES = {
    "T1": ([1], [1], 3, 101),
    "T64": ([64], [1], 3, 102),
    "T2048": ([2048], [1], 3, 103),
    "ragged": ([1, 2, 61], [2, 0, 1], 3, 104),
}


def kda_conv_named(name: str) -> dict[str, np.ndarray]:
    lengths, slots, rows, seed = KDA_CASES[name]
    return kda_conv_case(lengths, slots, rows, seed)


def kda_recurrence_named(name: str) -> dict[str, np.ndarray]:
    lengths, slots, rows, seed = KDA_CASES[name]
    return kda_recurrence_case(lengths, slots, rows, seed + 1000)


# (tokens, seed, random gates). `T*` use layer 0's checkpoint `base` and
# `scale`; `T64_random_gates` drives Sinkhorn far from the identity.
MHC_CASES = {
    "T1": (1, 201, False),
    "T64": (64, 202, False),
    "T2048": (2048, 203, False),
    "T64_random_gates": (64, 204, True),
    # Prefill row counts (one token per row, so a ragged batch is a flat
    # run of its rows: 1031 = 17 + 500 + 507 + 7).
    "T17": (17, 205, False),
    "T128": (128, 206, False),
    "T1024": (1024, 207, False),
    "T1031": (1031, 208, False),
}


def mhc_mapping_named(name: str) -> dict[str, np.ndarray]:
    tokens, seed, random_gates = MHC_CASES[name]
    return mhc_mapping_case(tokens, seed, random_gates)


def mhc_write_back_named(name: str) -> dict[str, np.ndarray]:
    tokens, seed, _ = MHC_CASES[name]
    return mhc_write_back_case(tokens, seed + 1000)


# The stock `hyper_connection.gates` (tokens, seed, random gates, `hc_eps`,
# Sinkhorn iterations).
# `T4100` gives the first NSPs 257 tokens, so a second tile of one token.
# `T64_eps` moves `hc_eps` off the model's value,
# which arrives as a runtime scalar,
# and `T64_iters1` stops after the first row and column normalization.
# Its checkpoint gates give a `comb` close to the identity,
# where one pass and twenty agree within the tolerance.
# `T64_eps_iters1` has random gates, where they differ,
# so the graph test sees whether `hc_sinkhorn_iters` reaches the kernel.
MHC_GATES_CASES = {
    "T1": (1, 211, False, HC_EPS, SINKHORN_ITERS),
    "T17": (17, 212, False, HC_EPS, SINKHORN_ITERS),
    "T64": (64, 213, False, HC_EPS, SINKHORN_ITERS),
    "T1031": (1031, 214, False, HC_EPS, SINKHORN_ITERS),
    "T4100": (4100, 218, False, HC_EPS, SINKHORN_ITERS),
    "T64_random_gates": (64, 215, True, HC_EPS, SINKHORN_ITERS),
    "T64_eps": (64, 216, False, 1e-3, SINKHORN_ITERS),
    "T64_iters1": (64, 217, False, HC_EPS, 1),
    "T64_eps_iters1": (64, 219, True, 1e-3, 1),
}


def mhc_gates_named(name: str) -> MhcGatesCase:
    return mhc_gates_case(*MHC_GATES_CASES[name])


def mhc_post_named(name: str) -> MhcPostCase:
    tokens, seed, _ = MHC_CASES[name]
    return mhc_post_case(tokens, seed + 1000)


# `attention.glm53.kda.chunk`: (sequence lengths, pool rows, pool rows total, seed,
# zero starting state). `ragged` has a one-token sequence, partial chunks and
# a sequence that spans two 1024-token blocks.
KDA_CHUNK_CASES = {
    "T64_zero": ([64], [1], 3, 2101, True),
    "T256_zero": ([256], [1], 3, 2102, True),
    "T2048_zero": ([2048], [1], 3, 2103, True),
    "T64": ([64], [1], 3, 2104, False),
    "T256": ([256], [1], 3, 2105, False),
    "T2048": ([2048], [1], 3, 2106, False),
    "ragged": ([1, 17, 1100, 250], [2, 0, 4, 1], 6, 2107, False),
}


def kda_chunk_named(name: str) -> dict[str, np.ndarray]:
    lengths, slots, rows, seed, zero = KDA_CHUNK_CASES[name]
    return kda_recurrence_case(lengths, slots, rows, seed, zero_state=zero)


# `kda_chunk`'s bounds against its fp64 oracle in the GPU op suite
# (`test_kda_chunk_prefill.py`: REL_RMSE_TOL, MAX_ABS_TOL).
CHUNK_REL_RMS_TOL = 5e-3
CHUNK_MAX_ABS_TOL = 1e-2


def rms_report(
    name: str,
    got: np.ndarray,
    ref: np.ndarray,
    rel_rms_tol: float,
    max_abs_tol: float,
) -> tuple[bool, str]:
    """Passes when every element is finite, the relative RMS error is under
    `rel_rms_tol` and the max abs error under `max_abs_tol`."""
    got64 = got.astype(np.float64)
    ref64 = np.asarray(ref, dtype=np.float64)
    finite = bool(np.isfinite(got64).all())
    err = np.abs(got64 - ref64)
    max_abs = float(err.max()) if err.size else 0.0
    ref_rms = float(np.sqrt(np.mean(ref64**2))) if ref64.size else 0.0
    rel_rms = (
        float(np.sqrt(np.mean((got64 - ref64) ** 2)) / (ref_rms + 1e-8))
        if ref64.size
        else 0.0
    )
    ok = finite and rel_rms < rel_rms_tol and max_abs < max_abs_tol
    line = (
        f"{name}: max_abs={max_abs:.3e} rel_rms={rel_rms:.3e} "
        f"max|ref|={float(np.abs(ref64).max()) if ref64.size else 0.0:.3e} "
        f"finite={finite} tol=rel_rms<{rel_rms_tol:g},"
        f"max_abs<{max_abs_tol:g} -> {'PASS' if ok else 'FAIL'}"
    )
    return ok, line


def rms_pool_report(
    name: str,
    got: np.ndarray,
    ref: np.ndarray,
    initial: np.ndarray,
    slots: np.ndarray,
    rel_rms_tol: float,
    max_abs_tol: float,
) -> tuple[bool, str]:
    """`rms_report` over the pool rows the batch names; every other row
    must come back bit-exact."""
    rows = sorted({int(s) for s in np.asarray(slots).ravel()})
    ok, line = rms_report(
        name, got[rows], np.asarray(ref)[rows], rel_rms_tol, max_abs_tol
    )
    others = [r for r in range(got.shape[0]) if r not in rows]
    untouched = bool(np.array_equal(got[others], initial[others]))
    return ok and untouched, f"{line} untouched_rows_exact={untouched}"


def chunk_report(
    name: str, got: np.ndarray, ref: np.ndarray
) -> tuple[bool, str]:
    """Grades a chunked result the way the GPU suite grades `kda_chunk`."""
    return rms_report(name, got, ref, CHUNK_REL_RMS_TOL, CHUNK_MAX_ABS_TOL)


def chunk_pool_report(
    name: str,
    got: np.ndarray,
    ref: np.ndarray,
    initial: np.ndarray,
    slots: np.ndarray,
) -> tuple[bool, str]:
    """`chunk_report` over the pool rows the batch names; every other row
    must come back bit-exact."""
    return rms_pool_report(
        name, got, ref, initial, slots, CHUNK_REL_RMS_TOL, CHUNK_MAX_ABS_TOL
    )


# ===----------------------------------------------------------------------=== #
# KDA prefill stages that fold the layer's pointwise ops: the conv over fp16
# q/k/v with `silu`, the chunk over fp16 gates, the gated output norm.
# ===----------------------------------------------------------------------=== #


def kda_stage_conv_case(
    lengths: list[int], slots: list[int], num_rows: int, seed: int
) -> dict[str, np.ndarray]:
    """Inputs and goldens for `kda_conv1d_fused`: the conv of
    `kda_conv_case` over q, k and v as the projections hand them over (fp16,
    `[tokens, 1024]` each), then `silu`. The conv state holds the widened
    inputs, so its golden is exact."""
    case = kda_conv_case(lengths, slots, num_rows, seed)
    width = case["qkv"].shape[1] // 3
    parts = [
        case["qkv"][:, i * width : (i + 1) * width].astype(np.float16)
        for i in range(3)
    ]
    qkv = np.concatenate(parts, axis=1).astype(np.float32)
    offsets = case["row_offsets"].astype(np.int64)
    out = np.zeros(qkv.shape, dtype=np.float64)
    pool_ref = case["pool"].astype(np.float64)
    for b, slot in enumerate(slots):
        lo, hi = offsets[b], offsets[b + 1]
        out[lo:hi], pool_ref[slot] = causal_conv1d(
            qkv[lo:hi], case["weight"], case["pool"][slot]
        )
    case.update(
        {
            "q": parts[0],
            "k": parts[1],
            "v": parts[2],
            "out_ref": _silu(out),
            "pool_ref": pool_ref,
        }
    )
    del case["qkv"]
    return case


def kda_stage_chunk_case(
    lengths: list[int], slots: list[int], num_rows: int, seed: int
) -> dict[str, np.ndarray]:
    """Inputs and goldens for `kda_chunk` over fp16 `raw_gate` and
    `beta_logits`, as `f_b_proj` and `b_proj` produce them."""
    case = kda_recurrence_case(lengths, slots, num_rows, seed)
    case["raw_gate"] = case["raw_gate"].astype(np.float16)
    case["beta_logits"] = case["beta_logits"].astype(np.float16)
    offsets = case["cu_seqlens"].astype(np.int64)
    log_alpha = forget_gate_log_alpha(
        case["raw_gate"], case["a_log"], case["dt_bias"]
    )
    beta = _sigmoid(case["beta_logits"].astype(np.float64))
    out = np.zeros(case["q"].shape, dtype=np.float64)
    pool_ref = case["pool"].astype(np.float64)
    for b, slot in enumerate(slots):
        lo, hi = offsets[b], offsets[b + 1]
        out[lo:hi], pool_ref[slot] = recurrence(
            case["q"][lo:hi],
            case["k"][lo:hi],
            case["v"][lo:hi],
            log_alpha[lo:hi],
            beta[lo:hi],
            case["pool"][slot],
        )
    case["out_ref"] = out
    case["pool_ref"] = pool_ref
    return case


def kda_stage_norm_case(tokens: int, seed: int) -> dict[str, np.ndarray]:
    """Inputs and golden for `kda_gated_norm`: the chunk kernel's fp32
    output `[tokens, 8 * 128]`, the fp16 output gate and the fp32 norm
    weight."""
    rng = np.random.default_rng(seed)
    heads, dim = 8, 128
    values = (0.3 * rng.standard_normal((tokens, heads * dim))).astype(
        np.float32
    )
    gate = (2.0 * rng.standard_normal((tokens, heads * dim))).astype(np.float16)
    weight = (1.0 + 0.1 * rng.standard_normal(dim)).astype(np.float32)
    ref = gated_rms_norm(
        values.reshape(tokens, heads, dim),
        weight,
        gate.reshape(tokens, heads, dim),
        RMS_NORM_EPS,
    ).reshape(tokens, heads * dim)
    return {"values": values, "gate": gate, "weight": weight, "out_ref": ref}


# (sequence lengths, pool rows, pool rows total, seed): the prefill chunk
# lengths 128 and 1024 and a ragged batch with sequences shorter than the
# conv window's tile.
KDA_STAGE_CASES = {
    "T128": ([128], [1], 3, 3101),
    "T1024": ([1024], [1], 3, 3102),
    "ragged": ([17, 500, 507], [2, 0, 1], 3, 3103),
}
KDA_STAGE_NORM_TOKENS = {"T1": 1, "T128": 128, "T517": 517, "T1024": 1024}

STAGE_CONV_REL_RMS_TOL = 1e-3
STAGE_CONV_MAX_ABS_TOL = 1e-3
STAGE_NORM_REL_RMS_TOL = 2e-3
STAGE_NORM_MAX_ABS_TOL = 1e-2


def kda_stage_conv_named(name: str) -> dict[str, np.ndarray]:
    lengths, slots, rows, seed = KDA_STAGE_CASES[name]
    return kda_stage_conv_case(lengths, slots, rows, seed)


def kda_stage_chunk_named(name: str) -> dict[str, np.ndarray]:
    lengths, slots, rows, seed = KDA_STAGE_CASES[name]
    return kda_stage_chunk_case(lengths, slots, rows, seed + 1000)


def kda_stage_norm_named(name: str) -> dict[str, np.ndarray]:
    return kda_stage_norm_case(KDA_STAGE_NORM_TOKENS[name], 3200)
