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
"""Runs the stock `ep.fused_silu` through a MAX graph on dragonfly, against NumPy.

The V3 MoE emits this op between its grouped matmuls, so the stock Python op
must bind to a dragonfly kernel: the generic kernel compiles only for a SIMT GPU.
Each case compiles one graph with a dynamic row count. The kernel's shapes and
numerics belong to the Mojo test `test_fused_silu.mojo`.
"""

import numpy as np
import numpy.typing as npt
import pytest
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType
from max.nn._graph_ops.ep import fused_silu
from max.nn.activation import GatedActivation

# Gemma 4 26B-A4B routes each token to 8 of its 128 experts, each 704 wide.
TOP_K = 8
EXPERTS = 128
COLS = 704

# `(activation, columns)` of one `ep.fused_silu`.
Case = tuple[str, int]

CASES: list[Case] = [
    ("gelu_tanh", COLS),
    ("silu", COLS),
    # Four devices split the columns, which leaves rows that are not a whole
    # number of vectors.
    ("gelu_tanh", COLS // 4),
]


def _reference(
    activation: str, gate_up: npt.NDArray[np.float16]
) -> npt.NDArray[np.float64]:
    """Returns `activation(gate) * up` over rows of `[gate | up]`."""
    x = gate_up.astype(np.float64)
    gate, up = np.split(x, 2, axis=1)
    if activation == "silu":
        return gate / (1 + np.exp(-gate)) * up
    assert activation == "gelu_tanh"
    inner = np.sqrt(2 / np.pi) * (gate + 0.044715 * gate**3)
    return 0.5 * gate * (1 + np.tanh(inner)) * up


@pytest.fixture(
    scope="module", params=CASES, ids=lambda case: f"{case[0]}-{case[1]}"
)
def compiled(request: pytest.FixtureRequest) -> tuple[Case, Model]:
    """Compiles one `ep.fused_silu` whose row count is dynamic."""
    activation, cols = request.param
    assert isinstance(activation, str) and isinstance(cols, int)
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        f"fused_silu_{activation}_{cols}",
        input_types=[
            TensorType(DType.float16, ["rows", 2 * cols], device=dev_ref),
            TensorType(DType.uint32, [EXPERTS + 1], device=dev_ref),
        ],
    ) as graph:
        gate_up, row_offsets = graph.inputs
        graph.output(
            fused_silu(
                gate_up.tensor,
                row_offsets.tensor,
                activation=GatedActivation(activation),
            )
        )
    return (activation, cols), InferenceSession(devices=[dev]).load(graph)


# One decode token, then a prefill of 128, through the same compiled graph.
@pytest.mark.parametrize("tokens", [1, 128])
def test_fused_silu(compiled: tuple[Case, Model], tokens: int) -> None:
    (activation, cols), model = compiled
    rows = TOP_K * tokens
    rng = np.random.default_rng(rows)
    gate_up = rng.standard_normal((rows, 2 * cols)).astype(np.float16)
    # The first row of each expert, then the end of the last: every row is
    # live, as in the tensor-parallel MoE.
    counts = rng.multinomial(rows, [1 / EXPERTS] * EXPERTS)
    row_offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.uint32)

    (result,) = model.execute(
        *(
            Buffer.from_numpy(value).to(device)
            for value, device in zip(
                (gate_up, row_offsets), model.input_devices, strict=True
            )
        )
    )
    assert isinstance(result, Buffer)
    np.testing.assert_allclose(
        result.to_numpy().astype(np.float64),
        _reference(activation, gate_up),
        rtol=2e-2,
        atol=2e-2,
    )
