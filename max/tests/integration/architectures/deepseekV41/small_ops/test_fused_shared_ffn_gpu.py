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
"""The data-parallel shared expert with and without its fused op.

``MAX_DSV41_FUSED_SHARED_FFN=1`` routes ``StackedSharedExpert.partial``
through ``dsv41.shared_ffn.mxfp8``, whose gate_up GEMM writes the quantized
SwiGLU itself at decode M and which runs the unfused ops past it. Both
paths must give the same bits at the production shapes: the served 66 and
144 rows a rank, and a row past the fused rows (the fallback).
"""

from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest
import torch
from max.driver import CPU, Accelerator, Buffer, Device, accelerator_count
from max.dtype import DType
from max.pipelines.architectures.deepseekV41.layers import moe
from max.pipelines.architectures.deepseekV41.layers.moe import (
    StackedSharedExpert,
)
from max.pipelines.architectures.deepseekV41.layers.mxfp8_linear import (
    MXFP8Linear,
    Mxfp8Rows,
)
from max.pipelines.architectures.deepseekV41.model_config import (
    FUSED_SHARED_FFN_ENV,
)
from max.tensor import realization_context as rc
from max.tensor.sharding import DeviceMesh
from max.tensor.tensor import Tensor, realization_context

_HIDDEN = 5120
_INTER = 2304
_LIMIT = 10.0
# One token, rows inside one tile, the 66 and 144 rows a rank serves at
# concurrency 44 and 96, and a prefill count past the op's fused rows.
_ROWS = [1, 54, 66, 96, 144, 200]

_requires_gpu = pytest.mark.skipif(
    accelerator_count() == 0, reason="needs an SM100 GPU"
)


def _bytes_tensor(data: np.ndarray, dtype: DType, device: Device) -> Tensor:
    return Tensor(
        storage=Buffer.from_numpy(np.ascontiguousarray(data))
        .view(dtype)
        .to(device)
    )


def _e4m3(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    values = rng.standard_normal(shape).astype(np.float32)
    return values.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)


def _compact_scales(
    rng: np.random.Generator, rows: int, cols: int, lo: int, hi: int
) -> np.ndarray:
    """E8M0 bytes (biased exponents) of one scale per 32 x 32 block."""
    e8m0_bias = 127
    scale_block = 32
    return rng.integers(
        e8m0_bias + lo,
        e8m0_bias + hi + 1,
        (rows // scale_block, cols // scale_block),
    ).astype(np.uint8)


def _token_scales(rng: np.random.Generator, rows: int) -> np.ndarray:
    """Interleaved [ceil(M / 128), K / 128, 32, 4, 4] token scale bytes;
    the rows past M zero, as the quantize writes them."""
    groups = -(-rows // 128)
    out = np.zeros((groups, _HIDDEN // 128, 32, 4, 4), np.uint8)
    for t in range(rows):
        out[t // 128, :, t % 32, (t % 128) // 32, :] = rng.integers(
            125, 128, (_HIDDEN // 128, 4)
        )
    return out


def _run(
    rows: int, enabled: bool, monkeypatch: pytest.MonkeyPatch
) -> tuple[np.ndarray, int]:
    """The layer's partial for `rows` tokens, and the fused op's call count."""
    monkeypatch.setenv(FUSED_SHARED_FFN_ENV, "1" if enabled else "0")
    calls = 0
    fused_op = moe.shared_ffn_op

    def counted(*args: object) -> Tensor:
        nonlocal calls
        calls += 1
        return fused_op(*args)

    monkeypatch.setattr(moe, "shared_ffn_op", counted)
    rng = np.random.default_rng(rows)
    with rc.EagerRealizationContext() as ctx, realization_context(ctx):
        device = Accelerator()
        mesh = DeviceMesh((device,), (1,), ("tp",))
        expert = StackedSharedExpert(
            _HIDDEN,
            _INTER,
            mesh=mesh,
            swiglu_limit=_LIMIT,
            data_parallel=True,
        )
        w13 = expert.w13
        assert isinstance(w13, MXFP8Linear)
        w13.weight = _bytes_tensor(
            _e4m3(rng, (2 * _INTER, _HIDDEN)), DType.float8_e4m3fn, device
        )
        w13.scale = _bytes_tensor(
            _compact_scales(rng, 2 * _INTER, _HIDDEN, -6, -4),
            DType.float8_e8m0fnu,
            device,
        )
        expert.w2.weight = _bytes_tensor(
            _e4m3(rng, (_HIDDEN, _INTER)), DType.float8_e4m3fn, device
        )
        expert.w2.scale = _bytes_tensor(
            _compact_scales(rng, _HIDDEN, _INTER, -6, -5),
            DType.float8_e8m0fnu,
            device,
        )
        x_rows = Mxfp8Rows(
            _bytes_tensor(
                _e4m3(rng, (rows, _HIDDEN)), DType.float8_e4m3fn, device
            ),
            _bytes_tensor(
                _token_scales(rng, rows), DType.float8_e8m0fnu, device
            ),
        )
        # The bf16 activation is unread once its MXFP8 rows are given.
        x = Tensor.zeros((rows, _HIDDEN), dtype=DType.bfloat16, device=device)
        out = expert.partial(x, x_rows)
    return torch.from_dlpack(out.to(CPU())).numpy(), calls


@_requires_gpu
@pytest.mark.parametrize("rows", _ROWS)
def test_fused_shared_expert_matches_the_unfused_layer(
    rows: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    unfused, unfused_calls = _run(rows, False, monkeypatch)
    fused, fused_calls = _run(rows, True, monkeypatch)
    assert unfused_calls == 0
    assert fused_calls == 1, "the switch did not route through the fused op"
    assert unfused.dtype == np.float32 and fused.shape == unfused.shape
    assert float(np.abs(unfused).max()) > 0.0
    differing = int((fused.view(np.uint32) != unfused.view(np.uint32)).sum())
    assert differing == 0, f"{differing} of {fused.size} outputs differ"
