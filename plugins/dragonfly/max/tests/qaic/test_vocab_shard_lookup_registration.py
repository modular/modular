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
"""Checks that `ops.vocab_shard_lookup` runs the dragonfly kernel on its device.

The op stages the `vocab_shard_lookup` custom op where the device registers a
kernel of that name, and a gather and a mask elsewhere. Both give the same
rows, so the values don't show which one a graph holds, and each graph is
checked for the custom op before it compiles. Only the dragonfly kernel rejects
a row that is not a multiple of 64 float16 values wide, because it copies
whole HVX vectors.
"""

import numpy as np
import pytest
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, ShapeLike, TensorType, ops

_VOCAB_START = 300
_ROWS = 1000
_HIDDEN = 256
# Not a whole number of HVX vectors.
_ODD_HIDDEN = 100

# The kernel has two paths, chosen by how many indices one lookup has: up to
# `_ROW_MAP_MAX_TOKENS` it maps each row it reads, and past that it maps the
# whole shard once. `_FEW` takes the first path and `_MANY` the second. Both
# cover the shard's first and last rows and indices on either side of it.
_FEW = np.array([[300, 301, 1299, 299, 1300, 0, 777, 777, -1]], dtype=np.int64)
_MANY = (250 + 29 * np.arange(40, dtype=np.int64)).reshape(2, 20)


def _lookup_model(
    session: InferenceSession,
    device: Accelerator,
    name: str,
    hidden: int,
    indices_shape: ShapeLike,
) -> Model:
    dev_ref = DeviceRef.from_device(device)
    types = [
        TensorType(DType.float16, [_ROWS, hidden], device=dev_ref),
        TensorType(DType.int64, indices_shape, device=dev_ref),
    ]
    with Graph(name, input_types=types) as graph:
        weight, indices = (value.tensor for value in graph.inputs)
        graph.output(
            ops.vocab_shard_lookup(
                weight, indices, _VOCAB_START, _VOCAB_START + _ROWS
            )
        )
    ir = str(graph)
    (custom,) = [line for line in ir.splitlines() if "mo.custom" in line]
    assert 'symbol = "vocab_shard_lookup"' in custom
    assert "mo.gather" not in ir
    return session.load(graph)


@pytest.fixture(scope="module")
def models() -> tuple[Accelerator, Model, Model]:
    """Compiles both graphs before either runs, so one recording holds both."""
    device = Accelerator(0)
    session = InferenceSession(devices=[device])
    return (
        device,
        _lookup_model(
            session, device, "vocab_shard_lookup", _HIDDEN, ["batch", "seq"]
        ),
        _lookup_model(
            session, device, "vocab_shard_lookup_odd", _ODD_HIDDEN, [4]
        ),
    )


def _weight(hidden: int) -> np.ndarray:
    rng = np.random.default_rng(seed=0)
    return rng.uniform(-4.0, 4.0, size=(_ROWS, hidden)).astype(np.float16)


@pytest.mark.parametrize("indices", [_FEW, _MANY], ids=["few", "many"])
def test_lookup_matches_the_masked_gather(
    models: tuple[Accelerator, Model, Model], indices: np.ndarray
) -> None:
    """An index in the shard reads its row, bit for bit, and any other index
    reads zeros."""
    device, model, _ = models
    weight = _weight(_HIDDEN)
    (result,) = model.execute(
        Buffer.from_numpy(weight).to(device),
        Buffer.from_numpy(indices).to(device),
    )
    assert isinstance(result, Buffer)
    local = indices - _VOCAB_START
    in_range = (local >= 0) & (local < _ROWS)
    expected = np.where(
        in_range[..., None], weight[np.where(in_range, local, 0)], np.float16(0)
    )
    actual = result.to_numpy()
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(
        actual.view(np.uint16), expected.view(np.uint16)
    )


def test_lookup_rejects_a_row_off_the_vector_width(
    models: tuple[Accelerator, Model, Model],
) -> None:
    """The dragonfly kernel rejects a row that is not whole HVX vectors wide.

    A gather and a mask would accept the same row, so the error shows the
    dragonfly kernel ran.
    """
    device, _, model = models
    with pytest.raises(Exception, match="hidden must be a multiple"):
        model.execute(
            Buffer.from_numpy(_weight(_ODD_HIDDEN)).to(device),
            Buffer.from_numpy(np.arange(300, 304, dtype=np.int64)).to(device),
        )
