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
"""Inputs and golden for one shifted mHC step: the single-rounding
`hyper_connection.glm53.mhc.write_back`, then
`hyper_connection.glm53.mhc.mapping_shifted`.

The oracle is the fused `hyper_connection.mega_mhc` step with `shifted=True`
that DeepSeek-V4.1-Flash's `fused_hc_step` runs
(`Kernels/lib/mega_mhc/fallback.mojo`): the write-back `post * out + comb^T @
streams` in fp32, rounded once to the stream dtype; the gates of the new
streams (RMS with the config's `rms_norm_eps` 1e-20, `pre` the sigmoid plus
`hc_eps`, `post` twice the sigmoid, `comb` a row softmax plus `hc_eps` then
20 Sinkhorn passes); and the collapse of the new streams with the earlier
site's `pre`, rounded once. Shapes are the model's: 4 streams of 5120 fp16,
`fn [24, 20480]` (fp32 in the checkpoint, fp16 on QAIC). `base` and `scale`
are layer 3's `hc_ffn` values.
"""

from __future__ import annotations

import numpy as np

HC_MULT = 4
HIDDEN = 5120
HC_EPS = 1e-6
RMS_NORM_EPS = 1e-20
SINKHORN_ITERS = 20
OUT_MAX_MAGNITUDE = 4096.0

BASE = np.array(
    [
        -3.0801334, -2.59923, -2.8158724, 2.6680276, -1.2058359, -0.5480499,
        -1.8451481, -1.4930733, 2.828282, -1.7069411, -3.7218509, -3.091653,
        -1.6435908, 2.2394493, -3.1007507, -3.1614065, -3.1905255, -3.2975025,
        2.5076482, -2.1004531, -3.5910017, -2.3485978, -3.4168627, 2.747591,
    ],
    dtype=np.float32,
)  # fmt: skip
SCALE = np.array([0.06698279, 0.0383312, 0.18011098], dtype=np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def gates(
    streams: np.ndarray, fn: np.ndarray, base: np.ndarray, scale: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(pre, post, comb)` of `streams [T, 4, H]` in float64."""
    hc = HC_MULT
    tokens = streams.shape[0]
    flat = streams.reshape(tokens, -1).astype(np.float64)
    flat = flat / np.sqrt((flat * flat).mean(-1, keepdims=True) + RMS_NORM_EPS)
    mix = flat @ fn.astype(np.float64).T
    b = base.astype(np.float64)
    s = scale.astype(np.float64)
    pre = _sigmoid(mix[:, :hc] * s[0] + b[:hc]) + HC_EPS
    post = 2 * _sigmoid(mix[:, hc : 2 * hc] * s[1] + b[hc : 2 * hc])
    logits = mix[:, 2 * hc :].reshape(tokens, hc, hc) * s[2] + b[
        2 * hc :
    ].reshape(hc, hc)
    logits = logits - logits.max(axis=-1, keepdims=True)
    comb = np.exp(logits)
    comb = comb / comb.sum(axis=-1, keepdims=True) + HC_EPS
    comb = comb / (comb.sum(axis=-2, keepdims=True) + HC_EPS)
    for _ in range(SINKHORN_ITERS - 1):
        comb = comb / (comb.sum(axis=-1, keepdims=True) + HC_EPS)
        comb = comb / (comb.sum(axis=-2, keepdims=True) + HC_EPS)
    return pre, post, comb


def make_case(
    tokens: int,
    seed: int,
    stream_dtype: type = np.float16,
    log_magnitude: tuple[float, float] = (-2.0, 3.0),
) -> dict[str, np.ndarray]:
    """One step's inputs and goldens for `tokens` tokens.

    Each token's streams get their own magnitude, `exp(U(-2, 3))`, as the
    residual grows through the stack; `post` and `comb` of the earlier site
    come from the gates of other random streams, `prev_pre` is random in the
    sigmoid's range.

    `stream_dtype` np.float32 makes the streams, the new streams and
    `collapsed` fp32 while `out` stays fp16; `log_magnitude` then sets the
    range of the log magnitudes, and `out`'s magnitude is capped at
    `OUT_MAX_MAGNITUDE` to stay finite in fp16.
    """
    rng = np.random.default_rng(seed)
    hc, hidden = HC_MULT, HIDDEN
    mix = (2 + hc) * hc
    magnitude = np.exp(rng.uniform(*log_magnitude, (tokens, 1, 1)))
    streams = (rng.standard_normal((tokens, hc, hidden)) * magnitude).astype(
        stream_dtype
    )
    out_magnitude = magnitude[:, 0]
    if stream_dtype == np.float32:
        out_magnitude = np.minimum(out_magnitude, OUT_MAX_MAGNITUDE)
    out = (out_magnitude * rng.standard_normal((tokens, hidden))).astype(
        np.float16
    )
    fn = np.clip(0.033 * rng.standard_normal((mix, hc * hidden)), -13.0, 3.3)
    fn = fn.astype(np.float16)
    _, post, comb = gates(
        (rng.standard_normal((tokens, hc, hidden))).astype(np.float16),
        fn,
        BASE,
        SCALE,
    )
    post = post.astype(np.float32)
    comb = comb.astype(np.float32)
    prev_pre = (rng.uniform(0.0, 1.0, (tokens, hc)) + HC_EPS).astype(np.float32)

    written = post.astype(np.float64)[..., None] * out.astype(np.float64)[
        :, None, :
    ] + np.matmul(
        np.swapaxes(comb.astype(np.float64), -1, -2),
        streams.astype(np.float64),
    )
    # The magnitude the fp32 sum's rounding errors scale with.
    terms = np.abs(post.astype(np.float64))[..., None] * np.abs(
        out.astype(np.float64)
    )[:, None, :] + np.matmul(
        np.swapaxes(np.abs(comb.astype(np.float64)), -1, -2),
        np.abs(streams.astype(np.float64)),
    )
    new_streams_ref = written.astype(stream_dtype)
    pre, new_post, new_comb = gates(new_streams_ref, fn, BASE, SCALE)
    collapsed = (
        prev_pre.astype(np.float64)[..., None]
        * new_streams_ref.astype(np.float64)
    ).sum(axis=-2)
    return {
        "streams": streams,
        "out": out,
        "post": post,
        "comb": comb,
        "prev_pre": prev_pre,
        "fn": fn,
        "base": BASE.copy(),
        "scale": SCALE.copy(),
        "new_streams_exact": written,
        "new_streams_terms": terms,
        "new_streams_ref": new_streams_ref,
        "pre_ref": pre,
        "post_ref": new_post,
        "comb_ref": new_comb,
        "collapsed_ref": collapsed,
    }


def single_rounding_report(
    name: str,
    got: np.ndarray,
    exact: np.ndarray,
    terms: np.ndarray,
    dtype: type = np.float16,
) -> tuple[bool, str]:
    """Passes when every element is finite and within one fp16 step of the
    exact value plus the rounding error of an fp32 sum of five terms
    (`2^-20` of the sum of their magnitudes `terms`): where the terms
    cancel, the fp32 sum's error is many steps of the small result, as on
    the GPU kernel the oracle runs. `dtype` np.float32 takes the step of
    fp32 results instead."""
    got64 = got.astype(np.float64)
    finite = bool(np.isfinite(got64).all())
    ulp = np.spacing(np.abs(exact.astype(dtype))).astype(np.float64)
    ulp = np.maximum(ulp, float(np.spacing(dtype(0))))
    err = np.abs(got64 - exact) / (ulp + 2.0**-20 * terms)
    exact_match = float(np.mean(got == exact.astype(dtype)))
    ok = finite and float(err.max()) <= 1.0
    line = (
        f"{name}: max err {float(err.max()):.3f} of the bound, "
        f"{exact_match:.6f} equal to the rounded exact value, finite={finite}"
        f" -> {'PASS' if ok else 'FAIL'}"
    )
    return ok, line


def collapse_exact(
    prev_pre: np.ndarray, streams: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The collapse `sum_i prev_pre[i] * streams[i]` of `streams [T, 4, H]`
    in float64, and the sum of its terms' magnitudes, for
    `single_rounding_report`: it checks the kernel's collapse of its own new
    streams at any magnitude."""
    weights = prev_pre.astype(np.float64)[..., None]
    values = streams.astype(np.float64)
    return (weights * values).sum(axis=-2), (np.abs(weights * values)).sum(
        axis=-2
    )
