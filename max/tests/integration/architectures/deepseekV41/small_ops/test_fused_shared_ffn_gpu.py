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

from collections.abc import Callable

import ml_dtypes
import numpy as np
import pytest
import torch
from max import functional as F
from max.driver import CPU, Accelerator, Buffer, Device, accelerator_count
from max.dtype import DType
from max.graph import DeviceRef, Dim, TensorType
from max.nn.module import Module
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
from max.tensor.sharding import DeviceMesh
from max.tensor.tensor import Tensor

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


def _compile(enabled: bool) -> tuple[Callable[..., Tensor], int]:
    """Compiles the layer's partial with symbolic rows, and counts fused calls."""
    calls = 0
    fused_op = moe.shared_ffn_op

    def counted(*args: object) -> Tensor:
        nonlocal calls
        calls += 1
        return fused_op(*args)

    device = Accelerator()
    ref = DeviceRef.from_device(device)
    with F.lazy():
        mesh = DeviceMesh((device,), (1,), ("tp",))
        expert = StackedSharedExpert(
            _HIDDEN,
            _INTER,
            mesh=mesh,
            swiglu_limit=_LIMIT,
            data_parallel=True,
        )

    class _SharedExpertPartial(Module[..., Tensor]):
        def forward(
            self,
            x: Tensor,
            codes: Tensor,
            scales: Tensor,
            w13_weight: Tensor,
            w13_scale: Tensor,
            w2_weight: Tensor,
            w2_scale: Tensor,
        ) -> Tensor:
            w13 = expert.w13
            assert isinstance(w13, MXFP8Linear)
            w13.weight = w13_weight
            w13.scale = w13_scale
            expert.w2.weight = w2_weight
            expert.w2.scale = w2_scale
            return expert.partial(x, Mxfp8Rows(codes, scales))

    rows = Dim("rows")
    groups = Dim("groups")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(FUSED_SHARED_FFN_ENV, "1" if enabled else "0")
        mp.setattr(moe, "shared_ffn_op", counted)
        compiled = _SharedExpertPartial().compile(
            TensorType(DType.bfloat16, [rows, _HIDDEN], ref),
            TensorType(DType.float8_e4m3fn, [rows, _HIDDEN], ref),
            TensorType(
                DType.float8_e8m0fnu,
                [groups, _HIDDEN // 128, 32, 4, 4],
                ref,
            ),
            TensorType(DType.float8_e4m3fn, [2 * _INTER, _HIDDEN], ref),
            TensorType(
                DType.float8_e8m0fnu, [2 * _INTER // 32, _HIDDEN // 32], ref
            ),
            TensorType(DType.float8_e4m3fn, [_HIDDEN, _INTER], ref),
            TensorType(
                DType.float8_e8m0fnu, [_HIDDEN // 32, _INTER // 32], ref
            ),
        )
    return compiled, calls


@pytest.fixture(scope="session")
def compiled_arms() -> tuple[Callable[..., Tensor], Callable[..., Tensor]]:
    """Compiles both arms up front so precompile_mefs records them on CPU."""
    unfused, unfused_calls = _compile(False)
    fused, fused_calls = _compile(True)
    assert unfused_calls == 0
    assert fused_calls == 1, "the switch did not route through the fused op"
    return unfused, fused


def _inputs(rows: int, device: Device) -> tuple[Tensor, ...]:
    rng = np.random.default_rng(rows)
    w13_weight = _bytes_tensor(
        _e4m3(rng, (2 * _INTER, _HIDDEN)), DType.float8_e4m3fn, device
    )
    w13_scale = _bytes_tensor(
        _compact_scales(rng, 2 * _INTER, _HIDDEN, -6, -4),
        DType.float8_e8m0fnu,
        device,
    )
    w2_weight = _bytes_tensor(
        _e4m3(rng, (_HIDDEN, _INTER)), DType.float8_e4m3fn, device
    )
    w2_scale = _bytes_tensor(
        _compact_scales(rng, _HIDDEN, _INTER, -6, -5),
        DType.float8_e8m0fnu,
        device,
    )
    codes = _bytes_tensor(
        _e4m3(rng, (rows, _HIDDEN)), DType.float8_e4m3fn, device
    )
    scales = _bytes_tensor(
        _token_scales(rng, rows), DType.float8_e8m0fnu, device
    )
    # The bf16 activation is unread once its MXFP8 rows are given.
    x = Tensor(
        storage=Buffer.from_numpy(np.zeros((rows, _HIDDEN), dtype=np.uint16))
        .view(DType.bfloat16)
        .to(device)
    )
    return x, codes, scales, w13_weight, w13_scale, w2_weight, w2_scale


@_requires_gpu
@pytest.mark.parametrize("rows", _ROWS)
def test_fused_shared_expert_matches_the_unfused_layer(
    rows: int,
    compiled_arms: tuple[Callable[..., Tensor], Callable[..., Tensor]],
) -> None:
    unfused_arm, fused_arm = compiled_arms
    args = _inputs(rows, Accelerator())
    unfused = torch.from_dlpack(unfused_arm(*args).to(CPU())).numpy()
    fused = torch.from_dlpack(fused_arm(*args).to(CPU())).numpy()
    assert unfused.dtype == np.float32 and fused.shape == unfused.shape
    assert float(np.abs(unfused).max()) > 0.0
    differing = int((fused.view(np.uint32) != unfused.view(np.uint32)).sum())
    assert differing == 0, f"{differing} of {fused.size} outputs differ"
