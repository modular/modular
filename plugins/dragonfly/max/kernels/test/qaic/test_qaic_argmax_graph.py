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
"""Graph `ops.argmax` through the dragonfly `mo.reduce.arg_max` on one SoC.

The headline cases are the speculative decoder's:
target logits as `[batch, steps + 1, vocab]`,
and the short int64 rows of its first rejected position.
"""

from __future__ import annotations

import functools

import numpy as np
import numpy.typing as npt
import pytest
from _kernel_launches import launches_for_one_execute
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops

_VOCAB = 262144


@functools.cache
def _session() -> tuple[InferenceSession, Accelerator]:
    accelerator = Accelerator(0)
    return InferenceSession(devices=[accelerator]), accelerator


def _reference(x: npt.NDArray[np.generic], axis: int) -> npt.NDArray[np.intp]:
    if np.issubdtype(x.dtype, np.floating):
        x = np.where(np.isnan(x), -np.inf, x)
    return np.expand_dims(np.argmax(x, axis=axis), axis)


def _check(
    name: str,
    x: npt.NDArray[np.generic],
    graph_shape: list[int | str],
    axis: int,
    out_dtype: DType = DType.int64,
    expected: npt.NDArray[np.generic] | None = None,
    dtype: DType | None = None,
) -> None:
    """Checks `x`, converted from float32 to `dtype` when it is given."""
    if dtype == DType.bfloat16:
        # NumPy has no bfloat16, so the device gets the top half of each float32.
        bits = (x.view(np.uint32) >> 16).astype(np.uint16)
        x = (bits.astype(np.uint32) << 16).view(np.float32)
        buffer = Buffer.from_numpy(bits).view(DType.bfloat16)
    else:
        if dtype is not None:
            x = x.astype(dtype.to_numpy())
        dtype = DType.from_numpy(x.dtype)
        buffer = Buffer.from_numpy(x)
    session, accelerator = _session()
    dev = DeviceRef.from_device(accelerator)
    with Graph(
        f"qaic_argmax_{name}",
        input_types=[TensorType(dtype, graph_shape, dev)],
    ) as graph:
        graph.output(
            ops.argmax(graph.inputs[0].tensor, axis=axis, out_dtype=out_dtype)
        )
    model = session.load(graph)
    (result,) = model.execute(buffer.to(accelerator))
    got = result.to_numpy()
    if expected is None:
        expected = _reference(x, axis)
    assert got.dtype == out_dtype.to_numpy()
    np.testing.assert_array_equal(got, expected.astype(got.dtype))


@pytest.mark.parametrize(
    "dtype", [DType.float32, DType.float16, DType.bfloat16]
)
def test_target_logits(dtype: DType) -> None:
    """Rows long enough to split across every core, with a tie per row."""
    rng = np.random.default_rng(801)
    x = rng.standard_normal((1, 4, _VOCAB)).astype(np.float32)
    for step, (lo, hi) in enumerate([(5, 9), (65535, 196608), (0, 1), (7, 8)]):
        x[0, step, lo] = x[0, step, hi] = 20.0
    _check(
        f"target_{dtype.name}", x, ["batch", 4, "vocab_size"], -1, dtype=dtype
    )


def test_long_int_rows() -> None:
    """Integer keys in split rows, with a tie between the first and last."""
    n = _VOCAB + 5
    x = np.full((2, n), np.iinfo(np.int32).min, np.int32)
    x[0, -1] = 7
    x[1, 0] = x[1, -1] = 7
    _check("long_int_rows", x, ["rows", n], -1)


def test_last_column_wins() -> None:
    """The max in the last column, past the vector part of every slice."""
    rng = np.random.default_rng(802)
    x = rng.standard_normal((3, _VOCAB + 5)).astype(np.float32)
    x[:, -1] = 30.0
    _check("last_column", x, ["rows", _VOCAB + 5], -1)


def test_tie_across_scan_paths() -> None:
    """An fp16 tie between one thread's scalar tail
    and the next core's vector loop goes to the lower index, in the tail."""
    n = _VOCAB + 5
    x = np.zeros((2, n), np.float16)
    # `DRAGONFLY_NUM_CORES` and `_NUM_COMPUTE_THREADS` on ai100, then on ai200.
    for row, (cores, threads) in enumerate([(16, 4), (4, 8)]):
        cols = -(-n // cores)
        begin = cols * (threads - 1) // threads
        assert (cols - begin) % 32, "core 0's last thread needs a scalar tail"
        x[row, cols - 1] = x[row, cols] = 30.0
    _check("cross_path_tie", x, ["rows", n], -1)


def test_ties_across_tiles() -> None:
    """Rows whose slice on each core spans several VTCM tiles."""
    # A tile holds 32768 fp16 columns, so each core's 65537 on ai100 take 3.
    n = 16 * 65536 + 16
    rng = np.random.default_rng(807)
    x = rng.standard_normal((4, n)).astype(np.float16)
    # Thread 0 of tiles 0 and 1 on ai100 and ai200.
    x[0, 5] = x[0, 32768 + 5] = 30.0
    x[1, 65536] = x[1, 65537] = 30.0
    x[2, 3] = 29.0
    x[2, 40000] = 30.0
    # Adjacent cores on ai100 and ai200.
    x[3, 262147] = x[3, 262148] = 30.0
    _check("ties_across_tiles", x, ["rows", n], -1)


@pytest.mark.parametrize(
    "dtype", [DType.float32, DType.float16, DType.bfloat16]
)
def test_nan_and_neg_inf(dtype: DType) -> None:
    """A NaN never wins, a row of `-inf` or NaN gets index 0,
    and `-0.0` ties with `+0.0`."""
    x = np.full((5, 8192), -np.inf, dtype=np.float32)
    x[1, 0] = np.nan
    x[1, 4000] = -1.0
    x[2, :] = np.nan
    x[3, 1] = np.nan
    x[3, 9:] = -2.0
    x[4, 3] = -0.0
    x[4, 5] = 0.0
    _check(f"nan_neg_inf_{dtype.name}", x, [5, 8192], -1, dtype=dtype)


def test_first_rejected_rows() -> None:
    """Short int64 rows, scanned whole, with int32 indices."""
    x = np.array([[0, 0, 3, 2, 1], [5, 4, 3, 2, 1], [0, 0, 0, 0, 1]], np.int64)
    _check("first_rejected", x, ["rows", 5], -1, out_dtype=DType.int32)


def test_many_short_rows() -> None:
    """More rows than threads, so threads take several rows each."""
    rng = np.random.default_rng(803)
    x = rng.integers(-50, 50, size=(300, 37)).astype(np.int32)
    _check("many_rows", x, [300, 37], -1)


def test_many_float_rows() -> None:
    """More float rows than threads, each scanned whole by one thread."""
    rng = np.random.default_rng(806)
    x = rng.standard_normal((70, 1001)).astype(np.float32)
    x[0, :] = -np.inf
    x[1, 5] = np.nan
    x[2, -1] = 30.0
    x[3, 100] = x[3, 999] = 30.0
    _check("many_float_rows", x, ["rows", 1001], -1)


def test_empty_axis() -> None:
    """An empty reduced axis gives index 0, the identity of the stock rule."""
    x = np.zeros((2, 0), np.float32)
    _check("empty_axis", x, [2, "n"], -1, expected=np.zeros((2, 1), np.int64))


@pytest.mark.parametrize("axis", [0, 1])
def test_non_last_axis(axis: int) -> None:
    rng = np.random.default_rng(804 + axis)
    x = rng.standard_normal((8, 16, 100)).astype(np.float16)
    _check(f"axis{axis}", x, [8, 16, 100], axis)


@pytest.mark.parametrize("same_shape", [False, True])
@pytest.mark.parametrize("shape", [(1, 4, _VOCAB), (300, 37)])
def test_graph_blob(
    shape: tuple[int, ...], same_shape: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The argmax launches in one graph blob with the elementwise ops around it,
    for split rows and for rows scanned whole.

    A per-row scale broadcasts.
    The accept path of a speculative decoder keeps the shapes:
    an `abs`, the argmax, its cast to int64, and a compare with draft tokens.
    """
    rng = np.random.default_rng(808)
    x = rng.standard_normal(shape).astype(np.float16)
    other_shape = (*shape[:-1], 1)
    if same_shape:
        reference = _reference(np.abs(x), -1)
        # Every other row holds the argmax, so a wrong index flips a verdict.
        other = reference + np.arange(reference.size).reshape(other_shape) % 2
        expected = other != reference
    else:
        other = rng.uniform(0.5, 2.0, other_shape).astype(np.float16)
        expected = _reference(x * other, -1)
    _, accelerator = _session()
    dev = DeviceRef.from_device(accelerator)
    with Graph(
        f"qaic_argmax_blob_{len(shape)}d_{same_shape}",
        input_types=[
            TensorType(DType.float16, shape, dev),
            TensorType(DType.from_numpy(other.dtype), other_shape, dev),
        ],
    ) as graph:
        x_in, other_in = (v.tensor for v in graph.inputs)
        if same_shape:
            out = ops.not_equal(other_in, ops.argmax(ops.abs(x_in), axis=-1))
        else:
            out = ops.argmax(x_in * other_in, axis=-1, out_dtype=DType.int32)
        graph.output(out)
    inputs = [Buffer.from_numpy(a).to(accelerator) for a in (x, other)]
    launches: dict[bool, int] = {}
    for blobs in (False, True):
        if blobs:
            monkeypatch.setenv("MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS", "8")
        model = InferenceSession(devices=[accelerator]).load(graph)
        (result,) = model.execute(*inputs)
        np.testing.assert_array_equal(result.to_numpy(), expected)
        launches[blobs] = launches_for_one_execute(
            model.execute, inputs, [accelerator]
        )
    assert launches[False] > 1, launches
    assert launches[True] == 1, launches


def test_graph_blob_sliced_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """The slices of the argmax tokens launch in the argmax's graph blob.

    The accept path of a speculative decoder compares all but the last token
    with the draft tokens, and returns the last one as the bonus token.
    """
    rng = np.random.default_rng(809)
    batch, steps = 3, 4
    x = rng.standard_normal((batch, steps + 1, 4096)).astype(np.float16)
    tokens = np.argmax(x, -1)
    draft = tokens[:, :-1].copy()
    draft[1, 2] += 1
    _, accelerator = _session()
    dev = DeviceRef.from_device(accelerator)
    with Graph(
        "qaic_argmax_blob_sliced_tokens",
        input_types=[
            TensorType(DType.float16, ["batch", "total", 4096], dev),
            TensorType(DType.int64, ["batch", "steps"], dev),
        ],
    ) as graph:
        x_in, draft_in = (v.tensor for v in graph.inputs)
        all_tokens = ops.squeeze(ops.argmax(x_in, axis=-1), axis=-1)
        target = ops.rebind(all_tokens[:, :-1], ["batch", "steps"])
        graph.output(ops.not_equal(draft_in, target), all_tokens[:, -1:])
    inputs = [Buffer.from_numpy(a).to(accelerator) for a in (x, draft)]
    launches: dict[bool, int] = {}
    for blobs in (False, True):
        monkeypatch.setenv(
            "MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS", "8" if blobs else "0"
        )
        model = InferenceSession(devices=[accelerator]).load(graph)
        rejected, bonus = model.execute(*inputs)
        np.testing.assert_array_equal(
            rejected.to_numpy(), draft != tokens[:, :-1]
        )
        np.testing.assert_array_equal(bonus.to_numpy(), tokens[:, -1:])
        launches[blobs] = launches_for_one_execute(
            model.execute, inputs, [accelerator]
        )
    assert launches[False] > 1, launches
    assert launches[True] == 1, launches
