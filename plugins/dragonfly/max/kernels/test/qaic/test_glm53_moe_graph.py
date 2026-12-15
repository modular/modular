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
"""`moe.glm53.decode` through `ops.custom` on one SoC, next to the
separate ops it replaces in the same graph.

Per case of `glm53_moe_golden.py`, one graph holds both paths on the same
inputs, as the model's `ops.cond` holds both: the separate ops
`layers/moe.py` builds for one device (router logits, sigmoid, biased top-k,
weights, `moe.create.indices`, gather, the three MXFP4 grouped matmuls
around the clamped SwiGLU, un-permute and `moe.combine`, the MXFP8 shared
expert, the sum) and the fused op. Both are checked against the golden, and
against each other, at the kernel test's tolerance.
"""

from __future__ import annotations

import functools

import glm53_golden as golden
import glm53_moe_golden as moe
import numpy as np
import pytest
from glm53_moe_graphs import NAMES, dtype_of, fused, separate
from max.driver import CPU, Accelerator, Buffer
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType

_TOL = 4e-3


@functools.cache
def _session() -> tuple[InferenceSession, Accelerator]:
    accelerator = Accelerator(0)
    return InferenceSession(devices=[accelerator]), accelerator


@pytest.mark.parametrize(
    "tokens,seed,spread",
    [
        (1, 801, False),
        (8, 802, False),
        (20, 803, False),
        (20, 804, True),
        (32, 901, False),
        (128, 805, False),
    ],
)
def test_glm53_moe_fused_vs_separate(
    tokens: int, seed: int, spread: bool
) -> None:
    case = moe.make_case(tokens, seed, spread)
    expected = moe.reference(case)
    session, accelerator = _session()
    dev = DeviceRef.from_device(accelerator)
    arrays = [case[name] for name in NAMES]
    with Graph(
        f"glm53_moe_T{tokens}_{seed}",
        input_types=[
            TensorType(dtype_of(a), list(a.shape), dev) for a in arrays
        ],
    ) as graph:
        values = [v.tensor for v in graph.inputs]
        graph.output(separate(values, dev), fused(values, dev))

    model = session.load(graph)
    outs = model.execute(
        *[Buffer.from_numpy(a).to(accelerator) for a in arrays]
    )
    separate_out, fused_out = (o.to(CPU()).to_numpy() for o in outs)

    peak = float(np.abs(expected).max())
    label = f"T{tokens}{' spread' if spread else ''}"
    results = [
        golden.report(
            f"graph glm53 moe {label} separate vs golden",
            separate_out,
            expected,
            _TOL * peak,
            _TOL,
        ),
        golden.report(
            f"graph glm53 moe {label} fused vs golden",
            fused_out,
            expected,
            _TOL * peak,
            _TOL,
        ),
        golden.report(
            f"graph glm53 moe {label} fused vs separate",
            fused_out,
            separate_out.astype(np.float32),
            _TOL * peak,
            _TOL,
        ),
    ]
    for _, line in results:
        print(line)
    assert all(ok for ok, _ in results), [line for _, line in results]


def test_glm53_moe_fused_interleaved_queue() -> None:
    """The fused op queued behind the separate path and a one-op graph
    sharing its inputs, row counts 1, 8, 20 and 32 in turn, nothing synced
    between executes but every tenth round. This is the sequence that hung
    the first version of the op at 32 rows, in its second pass, about one
    process in two; the output must still match the golden."""
    session, accelerator = _session()
    dev = DeviceRef.from_device(accelerator)
    for tokens in (1, 8, 20, 32):
        case = moe.make_case(tokens, 901)
        expected = moe.reference(case)
        arrays = [case[name] for name in NAMES]
        types = [TensorType(dtype_of(a), list(a.shape), dev) for a in arrays]
        models = []
        for name, body in (
            ("fused", fused),
            ("separate", separate),
            ("floor", lambda v, d: v[0] + v[0]),
        ):
            with Graph(
                f"glm53_moe_queue_{name}_T{tokens}",
                input_types=types,
            ) as graph:
                graph.output(body([v.tensor for v in graph.inputs], dev))
            models.append(session.load(graph))
        inputs = [Buffer.from_numpy(a).to(accelerator) for a in arrays]
        fused_out = None
        for i in range(40):
            for j, model in enumerate(models):
                result = model.execute(*inputs)
                if j == 0:
                    fused_out = result[0]
            if i % 10 == 9:
                accelerator.synchronize()
        assert fused_out is not None
        got = fused_out.to(CPU()).to_numpy()
        peak = float(np.abs(expected).max())
        ok, line = golden.report(
            f"graph glm53 moe queued T{tokens}",
            got,
            expected,
            _TOL * peak,
            _TOL,
        )
        print(line)
        assert ok, line
