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
"""`moe.glm53.router.matmul_f32` through its graph registration on one SoC.

`test_glm53_router_matmul.mojo` launches the kernel directly at T = 1, 64 and
2048. This test builds the op the way the pipeline will, with `ops.custom` over
the QAIC kernel sources, and checks it against a float64 numpy golden at T = 1
and 64, so the op name, operand order, dtypes and the weight layout are pinned:
`logits [T, 288] f32 = hidden_states [T, 4096] f32 @ gate_weight^T`, the weight
in the gate's stored `[288, 4096]` layout.
"""

from __future__ import annotations

import functools

import glm53_golden as golden
import numpy as np
import pytest
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops

_HIDDEN = 4096
_EXPERTS = 288
_WEIGHT_STD = 0.031
_REL_TOL = 1e-4


@functools.cache
def _session() -> tuple[InferenceSession, Accelerator]:
    accelerator = Accelerator(0)
    return InferenceSession(devices=[accelerator]), accelerator


@pytest.mark.parametrize("tokens,seed", [(1, 601), (64, 602)])
def test_router_matmul_f32(tokens: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((tokens, _HIDDEN), dtype=np.float32)
    w = (rng.standard_normal((_EXPERTS, _HIDDEN)) * _WEIGHT_STD).astype(
        np.float32
    )
    expected = x.astype(np.float64) @ w.astype(np.float64).T

    session, accelerator = _session()
    dev = DeviceRef.from_device(accelerator)
    with Graph(
        f"glm53_router_matmul_f32_T{tokens}",
        input_types=[
            TensorType(DType.float32, [tokens, _HIDDEN], dev),
            TensorType(DType.float32, [_EXPERTS, _HIDDEN], dev),
        ],
    ) as graph:
        hidden_states, gate_weight = graph.inputs
        graph.output(
            *ops.custom(
                "moe.glm53.router.matmul_f32",
                device=dev,
                values=[hidden_states, gate_weight],
                out_types=[TensorType(DType.float32, [tokens, _EXPERTS], dev)],
            )
        )

    model = session.load(graph)
    outs = model.execute(
        Buffer.from_numpy(x).to(accelerator),
        Buffer.from_numpy(w).to(accelerator),
    )
    logits = outs[0].to(CPU()).to_numpy()

    peak = float(np.abs(expected).max())
    ok, line = golden.report(
        f"graph router_matmul_f32 T{tokens} logits",
        logits,
        expected,
        _REL_TOL * peak,
        0.0,
    )
    print(line)
    assert ok, line
