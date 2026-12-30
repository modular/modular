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
"""Checks that a graph's `mo.silu` runs the dragonfly registration.

The dragonfly `Silu` runs on whole HVX registers and takes the reciprocal with
Newton steps; the generic `silu` divides, which HVX runs one element at a
time. They agree on ordinary inputs, but below -80 the dragonfly one returns 0,
while the generic one returns `x / (1 + e^-x)`, about -1e-34 in float32. The
lanes below -80 therefore show which one the graph compiler picked.
"""

import numpy as np
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops

# Whole 32-lane fp32 vectors for every HVX thread at any power-of-two thread
# count up to 2048: a lane in a partial vector takes the generic `silu`.
_SHAPE = (1024, 64)
# Columns whose inputs lie below -80.
_LOW = slice(0, 64, 9)


def test_silu_runs_the_dragonfly_registration() -> None:
    """float32 `silu` matches float64, and is 0 below -80."""
    rng = np.random.default_rng(seed=0)
    x = rng.uniform(-12.0, 12.0, size=_SHAPE).astype(np.float32)
    x[:, _LOW] = rng.uniform(-84.0, -81.0, size=x[:, _LOW].shape)

    device = Accelerator(0)
    session = InferenceSession(devices=[device])
    input_type = TensorType(
        DType.float32, _SHAPE, device=DeviceRef.from_device(device)
    )
    with Graph("silu", input_types=[input_type]) as graph:
        graph.output(ops.silu(graph.inputs[0].tensor))
    model = session.load(graph)
    buffer = Buffer.from_numpy(x).to(model.input_devices[0])
    out = model.execute(buffer)[0].to_numpy()

    x64 = x.astype(np.float64)
    np.testing.assert_allclose(
        out.astype(np.float64), x64 / (1 + np.exp(-x64)), rtol=1e-5, atol=1e-30
    )
    low = out[:, _LOW]
    assert (low == 0).all(), (
        f"silu below -80 gave {low[low != 0][:4]}, not 0: the graph ran the"
        " generic silu, not the dragonfly registration"
    )
