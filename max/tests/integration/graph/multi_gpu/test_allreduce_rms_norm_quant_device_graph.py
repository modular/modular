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
"""Device-graph synthesis of the fused allreduce + add + rms_norm + fp8 chain.

Pattern fusion turns a tensor-parallel block's ``allreduce.sum``, residual
add, ``rms_norm`` and dynamic FP8 quantize into one distributed composite. A
graph marked ``is_device_graph`` must still compile and match the plain
graph's values, so the composite has to expand into per-device bundled ops
the way the plain collectives do.
"""

from __future__ import annotations

from typing import Any

import ml_dtypes
import numpy as np
import pytest
from max.driver import CPU, Accelerator, Buffer, Device, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType, Type, ops
from max.nn._graph_ops import quantize_dynamic_scaled_float8
from max.nn.legacy import Signals
from max.nn.quant_config import (
    InputScaleSpec,
    ScaleGranularity,
    ScaleOrigin,
    WeightScaleSpec,
)

DEVICES = [DeviceRef.GPU(0), DeviceRef.GPU(1)]
HIDDEN = 4096
ROWS = 8
EPS = 1e-6


def _build(is_device_graph: bool) -> Graph:
    num = len(DEVICES)
    signals = Signals(DEVICES)
    input_types: list[Type[Any]] = [
        *(TensorType(DType.bfloat16, ["n", HIDDEN], device=d) for d in DEVICES),
        *(TensorType(DType.bfloat16, ["n", HIDDEN], device=d) for d in DEVICES),
        *(TensorType(DType.bfloat16, [HIDDEN], device=d) for d in DEVICES),
        *signals.input_types(),
    ]
    name = f"allreduce_rms_norm_quant_{'dg' if is_device_graph else 'plain'}"
    with Graph(
        name, input_types=input_types, is_device_graph=is_device_graph
    ) as graph:
        xs = [graph.inputs[i].tensor for i in range(num)]
        residuals = [graph.inputs[num + i].tensor for i in range(num)]
        gammas = [graph.inputs[2 * num + i].tensor for i in range(num)]
        signal_buffers = [graph.inputs[3 * num + i].buffer for i in range(num)]
        reduced = ops.allreduce.sum(xs, signal_buffers)
        outputs = []
        for r, res, gamma in zip(reduced, residuals, gammas, strict=True):
            normed = ops.rms_norm(
                res + r, gamma, EPS, multiply_before_cast=True
            )
            q, s = quantize_dynamic_scaled_float8(
                normed,
                InputScaleSpec(
                    granularity=ScaleGranularity.COLWISE,
                    origin=ScaleOrigin.DYNAMIC,
                    dtype=DType.float32,
                ),
                WeightScaleSpec(
                    granularity=ScaleGranularity.ROWWISE, dtype=DType.float32
                ),
                scales_type=DType.float32,
            )
            outputs += [q, s]
        graph.output(*outputs)
    return graph


def _bf16_buffer(arr: np.ndarray, device: Device) -> Buffer:
    bits = np.ascontiguousarray(arr.astype(ml_dtypes.bfloat16).view(np.uint16))
    return Buffer.from_numpy(bits).view(DType.bfloat16).to(device)


def _to_numpy(buf: Buffer) -> np.ndarray:
    host = buf.to(CPU())
    if host.dtype == DType.float8_e4m3fn:
        return host.view(DType.uint8).to_numpy().view(ml_dtypes.float8_e4m3fn)
    return host.to_numpy()


def _run(
    session: InferenceSession, model: Model, inputs: list[np.ndarray]
) -> list[np.ndarray]:
    signals = Signals(DEVICES)
    args = [
        _bf16_buffer(x, session.devices[i % len(DEVICES)])
        for i, x in enumerate(inputs)
    ]
    outs = model.execute(*args, *signals.buffers())
    return [_to_numpy(o) for o in outs]


def _reference(
    xs: list[np.ndarray], residuals: list[np.ndarray], gammas: list[np.ndarray]
) -> list[np.ndarray]:
    bf16 = lambda a: a.astype(ml_dtypes.bfloat16).astype(np.float32)
    summed = sum(bf16(x) for x in xs)
    normed = []
    for res, gamma in zip(residuals, gammas, strict=True):
        h = bf16(summed + bf16(res))
        rms = np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + EPS)
        normed.append(h / rms * bf16(gamma))
    return normed


@pytest.mark.skipif(accelerator_count() < 2, reason="needs 2 GPUs")
def test_fused_allreduce_chain_two_gpus() -> None:
    """The device graph produces the plain graph's quantized values."""
    session = InferenceSession(devices=[Accelerator(i) for i in range(2)])
    rng = np.random.default_rng(0)
    xs = [
        rng.standard_normal((ROWS, HIDDEN)).astype(np.float32) for _ in DEVICES
    ]
    residuals = [
        rng.standard_normal((ROWS, HIDDEN)).astype(np.float32) for _ in DEVICES
    ]
    gammas = [rng.uniform(0.5, 1.5, HIDDEN).astype(np.float32) for _ in DEVICES]
    inputs = [*xs, *residuals, *gammas]

    # Both graphs compile before either runs, so a compile-on-CPU recording
    # covers the device graph too.
    plain_model = session.load(_build(is_device_graph=False))
    dg_model = session.load(_build(is_device_graph=True))
    plain = _run(session, plain_model, inputs)
    dg = _run(session, dg_model, inputs)
    assert len(plain) == len(dg) == 2 * len(DEVICES)

    for i, normed in enumerate(_reference(xs, residuals, gammas)):
        for outs in (plain, dg):
            q, s = outs[2 * i], outs[2 * i + 1]
            assert q.shape == (ROWS, HIDDEN)
            scale = s.astype(np.float32).reshape(ROWS, 1)
            dequant = q.astype(np.float32) * scale
            # One FP8 (e4m3) step is an eighth of the value.
            np.testing.assert_allclose(dequant, normed, rtol=0.13, atol=0.05)
    for p_out, d_out in zip(plain, dg, strict=True):
        np.testing.assert_array_equal(
            p_out.view(np.uint8), d_out.view(np.uint8)
        )
