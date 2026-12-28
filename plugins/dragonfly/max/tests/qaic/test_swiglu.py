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
"""Runs `dragonfly.swiglu` through a MAX graph on dragonfly, against NumPy.

FLUX.2 calls the op on two kinds of row: in a single-stream block, the
attention input followed by `[gate | up]`, and in a feed-forward layer,
exactly `[gate | up]`. Each case compiles one graph with a dynamic row count.
The kernel's numerics at more shapes belong to the Mojo test
`test_fused_silu.mojo`.
"""

import numpy as np
import numpy.typing as npt
import pytest
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType, ops

# FLUX.2-dev on four devices: a single-stream block row holds the attention
# input, 3 * 1536 columns, then `gate` and `up`, each 4608 wide.
FLUX2_ATTN_TP4 = 3 * 1536
FLUX2_MLP_TP4 = 4608

# `(leading, cols)`: rows of `leading` columns the op must not read, then
# `gate` and `up`, each `cols` wide.
Case = tuple[int, int]

CASES: list[Case] = [
    (FLUX2_ATTN_TP4, FLUX2_MLP_TP4),
    (0, FLUX2_MLP_TP4),
    # The row stride and the first column of `gate` are not whole vectors.
    (37, 65),
]


def _reference(
    rows: npt.NDArray[np.float16], cols: int
) -> npt.NDArray[np.float64]:
    """Returns `silu(gate) * up` from the last `2 * cols` columns of `rows`."""
    gate, up = np.split(rows[..., -2 * cols :].astype(np.float64), 2, axis=-1)
    return gate / (1 + np.exp(-gate)) * up


def _load(
    name: str,
    input_shape: list[int | str],
    output_shape: list[int | str],
) -> Model:
    """Compiles one `dragonfly.swiglu` from `input_shape` to `output_shape`."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        name,
        input_types=[TensorType(DType.float16, input_shape, device=dev_ref)],
    ) as graph:
        (rows,) = graph.inputs
        (out,) = ops.custom(
            "dragonfly.swiglu",
            device=dev_ref,
            values=[rows.tensor],
            out_types=[TensorType(DType.float16, output_shape, device=dev_ref)],
        )
        graph.output(out)
    return InferenceSession(devices=[dev]).load(graph)


def _execute(model: Model, rows: npt.NDArray[np.float16]) -> Buffer:
    (result,) = model.execute(
        Buffer.from_numpy(rows).to(model.input_devices[0])
    )
    assert isinstance(result, Buffer)
    return result


@pytest.fixture(
    scope="module", params=CASES, ids=lambda case: f"{case[0]}+2x{case[1]}"
)
def compiled(request: pytest.FixtureRequest) -> tuple[Case, Model]:
    """Compiles one `dragonfly.swiglu` whose row count is dynamic."""
    leading, cols = request.param
    assert isinstance(leading, int) and isinstance(cols, int)
    model = _load(
        f"swiglu_{leading}_{cols}",
        [1, "rows", leading + 2 * cols],
        [1, "rows", cols],
    )
    return (leading, cols), model


# One row, then a prefill of 128, through the same compiled graph.
@pytest.mark.parametrize("num_rows", [1, 128])
def test_swiglu(compiled: tuple[Case, Model], num_rows: int) -> None:
    (leading, cols), model = compiled
    rng = np.random.default_rng(num_rows)
    rows = rng.standard_normal((1, num_rows, leading + 2 * cols))
    # A read of a leading column makes the result infinite or NaN.
    rows[..., :leading] = np.inf
    rows = rows.astype(np.float16)

    result = _execute(model, rows)
    np.testing.assert_allclose(
        result.to_numpy().astype(np.float64),
        _reference(rows, cols),
        rtol=2e-2,
        atol=2e-2,
    )


@pytest.mark.parametrize(
    "input_shape",
    [[1, 4, 2 * 13 - 1], [1, 5, 2 * 13]],
    ids=["narrow", "rows"],
)
def test_swiglu_rejects_input_shape(input_shape: list[int | str]) -> None:
    """The op raises before launch for an input narrower than `2 * K`, or
    with a row count other than the output's."""
    model = _load(
        f"swiglu_bad_{'x'.join(map(str, input_shape))}",
        input_shape,
        [1, 4, 13],
    )
    rows = np.zeros(input_shape, dtype=np.float16)
    with pytest.raises(
        Exception, match=r"dragonfly\.swiglu: the input must be"
    ):
        _execute(model, rows)
