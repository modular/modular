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
"""The shared expert on a side stream: the same bits, and a forked region.

``StackedSharedExpert.partial_on_side_stream`` must return exactly what
:meth:`StackedSharedExpert.partial` returns -- it runs the same ops on the
same operands -- and its region must fork on the rows the mHC step makes.
The concurrency itself is a schedule property, so these tests pin the bits,
a captured replay, and the graph's shape: one ``mo.sequence`` tagged with
the shared expert's stream id, fed by the already-quantized rows.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from max import functional as F
from max.driver import Accelerator, Buffer, accelerator_count
from max.dtype import DType
from max.engine import Model
from max.graph import DeviceRef, TensorType
from max.nn import Module
from max.pipelines.architectures.deepseekV41.layers.moe import (
    SHARED_FFN_STREAM_ID,
    StackedSharedExpert,
)
from max.pipelines.architectures.deepseekV41.layers.mxfp8_linear import (
    MXFP8Linear,
    Mxfp8Rows,
    _quantize,
)
from max.tensor import Tensor

# V4.1-Flash's expert widths, at a decode batch.
_HIDDEN = 4096
_MOE_DIM = 2048
_ROWS = 96
# Stand-in for the main-stream work the shared FFN overlaps: the gate, the
# dispatch, the routed FFN and the combine.
_MAIN_GEMMS = 8
_REPLAYS = 20


def _device(values: np.ndarray, dtype: DType) -> Tensor:
    """The array's values as a device tensor of ``dtype``."""
    return (
        Tensor.from_dlpack(np.ascontiguousarray(values))
        .to(Accelerator())
        .cast(dtype)
    )


def _e8m0_scales(rows: int, cols: int, rng: np.random.Generator) -> Tensor:
    """Compact block scales: powers of two, exactly representable as UE8M0."""
    exponents = rng.integers(-6, 1, size=(rows, cols))
    values = np.power(2.0, exponents).astype(np.float32)
    return _device(values, DType.float8_e8m0fnu)


def _expert(rng: np.random.Generator) -> StackedSharedExpert:
    """A data-parallel shared expert with compact MXFP8 weights."""
    scale_block = 32
    expert = StackedSharedExpert(_HIDDEN, _MOE_DIM, data_parallel=True)
    w13 = expert.w13
    assert isinstance(w13, MXFP8Linear)
    w13.weight = _device(
        rng.standard_normal((2 * _MOE_DIM, _HIDDEN)).astype(np.float32) * 0.05,
        DType.float8_e4m3fn,
    )
    w13.scale = _e8m0_scales(
        (2 * _MOE_DIM + scale_block - 1) // scale_block,
        _HIDDEN // scale_block,
        rng,
    )
    expert.w2.weight = _device(
        rng.standard_normal((_HIDDEN, _MOE_DIM)).astype(np.float32) * 0.05,
        DType.float8_e4m3fn,
    )
    expert.w2.scale = _e8m0_scales(
        (_HIDDEN + scale_block - 1) // scale_block,
        _MOE_DIM // scale_block,
        rng,
    )
    return expert


def _rows(rng: np.random.Generator) -> np.ndarray:
    return (rng.standard_normal((_ROWS, _HIDDEN)) * 0.5).astype(np.float32)


def _f32(t: Tensor) -> np.ndarray:
    return t.cast(DType.float32).to_numpy()


class _SharedBlock(Module[[Tensor], Tensor]):
    """The shared FFN, and the main-stream work it must overlap.

    ``forward`` quantizes the rows on the main stream (as the mHC step does),
    issues the shared FFN on its own stream or inline, and runs independent
    main-stream GEMMs that stand in for the routed path before summing the
    two. The sum is the side stream's only main-stream reader.
    """

    expert: StackedSharedExpert
    main_weight: Tensor

    def __init__(
        self,
        expert: StackedSharedExpert,
        main_weight: Tensor,
        *,
        side: bool,
        quantized: bool = True,
    ) -> None:
        super().__init__()
        self.expert = expert
        self.main_weight = main_weight
        self.side = side
        self.quantized = quantized

    def forward(self, x: Tensor) -> Tensor:
        rows = None
        if self.quantized:
            codes, scales = F.functional(_quantize)(x)
            rows = Mxfp8Rows(codes, scales)
        shared = (
            self.expert.partial_on_side_stream(x, rows)
            if self.side
            else self.expert.partial(x, rows)
        )
        routed = x
        for _ in range(_MAIN_GEMMS):
            routed = F.matmul(routed, self.main_weight)
        return shared + F.cast(routed, DType.float32)


def _blocks(
    rng: np.random.Generator, *, quantized: bool
) -> tuple[_SharedBlock, _SharedBlock]:
    """The same expert inline and on the side stream."""
    expert = _expert(rng)
    main_weight = _device(
        rng.standard_normal((_HIDDEN, _HIDDEN)).astype(np.float32) * 0.05,
        DType.float32,
    )
    return (
        _SharedBlock(expert, main_weight, side=False, quantized=quantized),
        _SharedBlock(expert, main_weight, side=True, quantized=quantized),
    )


def _require_gpu() -> None:
    if accelerator_count() == 0:
        pytest.skip("GPU not available")


def _x_type() -> TensorType:
    """The block's input type, on the first accelerator.

    Float32 rows, which ``_quantize`` rounds to bfloat16 exactly as it does the
    block's real input; the type carries the values to the replay's Buffer
    without a numpy bfloat16 stand-in.
    """
    return TensorType(
        DType.float32,
        [_ROWS, _HIDDEN],
        DeviceRef.from_device(Accelerator()),
    )


def _inputs(rng: np.random.Generator) -> tuple[Tensor, Buffer]:
    """The block's rows as the callable's Tensor and the replay's Buffer."""
    host = _rows(rng)
    return (
        Tensor.from_dlpack(host).to(Accelerator()),
        Buffer.from_numpy(host).to(Accelerator()),
    )


def test_traced_block_runs_the_shared_ffn_on_its_own_stream() -> None:
    """The block's graph holds one ``mo.sequence`` on the shared stream,
    fed by the rows quantized outside it."""
    _require_gpu()
    rng = np.random.default_rng(12)
    _, side = _blocks(rng, quantized=True)
    mlir = str(side.trace(_x_type()))

    sequence = f"mo.sequence[{SHARED_FFN_STREAM_ID}]"
    assert sequence in mlir
    # Nesting is rejected by the MO verifier, so exactly one region exists.
    assert mlir.count("mo.sequence[") == 1
    # The region consumes the caller's quantized rows instead of quantizing
    # again: the activation quantize runs once, outside it.
    quantize = (
        'mo.custom [symbol = "quantization.quantize.dynamic.block.scaled"'
    )
    assert mlir.count(quantize) == 1
    assert mlir.index(quantize) < mlir.index(sequence)


def _capture_and_replay(
    model: Model, x_buffer: Buffer, device: Accelerator
) -> tuple[Buffer, float]:
    """Captures ``model`` once, replays it, and returns its output and time.

    ``replay`` writes into the buffers ``capture`` returned, so the output
    read here is the last replay's.
    """
    (captured,) = model.capture(1, x_buffer)
    timings = []
    for _ in range(_REPLAYS):
        start = time.perf_counter()
        model.replay(1, x_buffer)
        device.synchronize()
        timings.append(time.perf_counter() - start)
    return captured, min(timings)


@pytest.mark.parametrize("quantized", [True, False])
def test_compiled_block_matches_and_replays(quantized: bool) -> None:
    """Compiled inline vs side-stream blocks agree bit for bit and replay.

    ``quantized`` picks the rows the block hands the expert: the mHC step's
    MXFP8 operands, or the raw rows for the expert to quantize in its own
    region. Both paths must return the inline bits, and the side stream's
    fork must live inside the device graph capture, which ``replay`` proves
    by returning the same values.
    """
    _require_gpu()
    rng = np.random.default_rng(13)
    inline, side = _blocks(rng, quantized=quantized)
    device = Accelerator()
    x, x_buffer = _inputs(rng)
    x_type = _x_type()

    inline_run = inline.compile(x_type)
    side_run = side.compile(x_type)

    want = _f32(inline_run(x))
    got = _f32(side_run(x))
    np.testing.assert_array_equal(got, want)

    _, inline_s = _capture_and_replay(inline_run.engine_model, x_buffer, device)
    replayed, side_s = _capture_and_replay(
        side_run.engine_model, x_buffer, device
    )
    np.testing.assert_array_equal(replayed.to_numpy(), want)
    print(
        f"[receipt] quantized={quantized}: inline {inline_s * 1e6:.1f} us, "
        f"side stream {side_s * 1e6:.1f} us, "
        f"saved {(inline_s - side_s) * 1e6:.1f} us/step"
    )
