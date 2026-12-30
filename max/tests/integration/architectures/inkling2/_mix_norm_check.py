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
"""The reference and runner shared by the inkling2_mix_norm GPU tests."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

import numpy as np
from max.driver import CPU, Accelerator, Buffer
from max.driver.bfloat16 import float32_to_bfloat16_as_uint16
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.nn import Module
from max.pipelines.architectures.inkling2.layers.attn_res import (
    ATTN_RES_EPS,
    attn_res_mix_norm,
)
from max.tensor import Tensor

MixNormKey = tuple[int, int, DType, int]
"""A compiled graph's ``(hidden, num_blocks, partial_dtype, query_row)``."""

# Both sides round once to bfloat16 at the end. They reduce in different
# orders (per-thread partials against whole-axis sums), so one rounding can
# land a bfloat16 ulp apart: 2**-8 relative. Allow two ulps.
_RTOL = 2 * 2**-8
_ATOL = 2 * 2**-8
_NORM_EPS = 1e-6


class _MixNorm(Module[..., Tensor]):
    def __init__(self, num_blocks: int, query_row: int) -> None:
        super().__init__()
        self.num_blocks = num_blocks
        self.query_row = query_row

    def forward(self, *args: Tensor) -> Tensor:
        blocks = list(args[: self.num_blocks])
        partial, queries, gamma = args[self.num_blocks :]
        return attn_res_mix_norm(
            blocks,
            partial,
            queries,
            gamma,
            query_row=self.query_row,
            norm_eps=_NORM_EPS,
            normalize_values=True,
        ).cast(DType.float32)


def compile_cases(
    keys: Iterable[MixNormKey],
) -> dict[MixNormKey, Callable[..., Tensor]]:
    """Compiles each unique key with symbolic token and query counts."""
    gpu = DeviceRef.GPU()
    compiled: dict[MixNormKey, Callable[..., Tensor]] = {}
    for key in keys:
        if key in compiled:
            continue
        hidden, num_blocks, partial_dtype, query_row = key
        block_type = TensorType(DType.bfloat16, ["tokens", hidden], gpu)
        compiled[key] = _MixNorm(num_blocks, query_row).compile(
            *(block_type for _ in range(num_blocks)),
            TensorType(partial_dtype, ["tokens", hidden], gpu),
            TensorType(DType.float32, ["num_queries", hidden], gpu),
            TensorType(DType.bfloat16, [hidden], gpu),
        )
    return compiled


def _to_device_tensor(
    x: np.ndarray, dtype: DType, device: Accelerator
) -> Tensor:
    if dtype == DType.bfloat16:
        bits = float32_to_bfloat16_as_uint16(x.astype(np.float32))
        buf = Buffer.from_numpy(bits).view(DType.bfloat16).to(device)
    else:
        buf = Buffer.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(
            device
        )
    return Tensor(storage=buf)


def _bf16(x: np.ndarray) -> np.ndarray:
    """Rounds float32 to the nearest bfloat16, ties to even, kept as float32."""
    bits = x.astype(np.float32).view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return rounded.astype(np.uint32).view(np.float32)


def _reference(
    sources: list[np.ndarray], query: np.ndarray, gamma: np.ndarray
) -> np.ndarray:
    """``Inkling2RMSNorm(attn_res_mix(sources, query))`` in float32, numpy.

    The same math as the unfused ops: scores from the RMS-normalized sources,
    the normalized values mixed, the mixture kept in float32, and gamma
    applied before the single rounding to bfloat16.
    """
    hidden = sources[0].shape[-1]
    stack = np.stack(sources, axis=1)  # [tokens, sources, hidden]
    inv = 1.0 / np.sqrt((stack * stack).mean(-1, keepdims=True) + ATTN_RES_EPS)
    normed = stack * inv
    scores = (normed * query).sum(-1) * hidden**-0.5  # [tokens, sources]
    scores = scores - scores.max(-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / probs.sum(-1, keepdims=True)
    mixed = (probs[..., None] * normed).sum(1)  # [tokens, hidden]
    inv_out = 1.0 / np.sqrt((mixed * mixed).mean(-1, keepdims=True) + _NORM_EPS)
    return _bf16(mixed * inv_out * gamma)


def run_case(
    compiled: Mapping[MixNormKey, Callable[..., Tensor]],
    hidden: int,
    tokens: int,
    num_blocks: int,
    partial_dtype: DType,
    num_queries: int,
    rows: tuple[int, ...] | None = None,
) -> None:
    rng = np.random.default_rng(hidden * 1000 + tokens * 10 + num_blocks)
    blocks_np = [
        _bf16(rng.standard_normal((tokens, hidden)).astype(np.float32))
        for _ in range(num_blocks)
    ]
    partial_np = rng.standard_normal((tokens, hidden)).astype(np.float32)
    if partial_dtype == DType.bfloat16:
        partial_np = _bf16(partial_np)
    queries_np = rng.standard_normal((num_queries, hidden)).astype(np.float32)
    gamma_np = _bf16(
        (1.0 + 0.1 * rng.standard_normal(hidden)).astype(np.float32)
    )

    device = Accelerator(0)
    blocks = [_to_device_tensor(b, DType.bfloat16, device) for b in blocks_np]
    partial = _to_device_tensor(partial_np, partial_dtype, device)
    queries = _to_device_tensor(queries_np, DType.float32, device)
    gamma = _to_device_tensor(gamma_np, DType.bfloat16, device)

    for row in range(num_queries) if rows is None else rows:
        want = _reference([*blocks_np, partial_np], queries_np[row], gamma_np)
        model = compiled[hidden, num_blocks, partial_dtype, row]
        got = model(*blocks, partial, queries, gamma).to(CPU()).to_numpy()
        np.testing.assert_allclose(
            got,
            want,
            rtol=_RTOL,
            atol=_ATOL,
            err_msg=(
                f"hidden={hidden} tokens={tokens} blocks={num_blocks}"
                f" partial={partial_dtype} row={row}"
            ),
        )
