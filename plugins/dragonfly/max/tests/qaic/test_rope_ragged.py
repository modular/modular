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
"""Dragonfly graph coverage for `mo.composite.rope.ragged`.

The graphs build the op through `rope_ragged`, as the Gemma 4 assistant does,
so the graph compiler picks the kernel by its stock name. Only the Dragonfly
registration rejects a non-interleaved partial rotation, and only a
`rope_first` that reaches the device body rotates the leading channels, so
these tests also show which kernel ran.
"""

import numpy as np
import pytest
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType, ops
from max.nn._graph_ops import rope_ragged


def _rope_model(
    dev: Accelerator,
    name: str,
    x_shape: tuple[int, int, int],
    batch_size: int,
    freqs_shape: tuple[int, int],
    *,
    interleaved: bool,
    rope_first: bool,
) -> Model:
    dev_ref = DeviceRef.from_device(dev)
    types = [
        TensorType(DType.float16, x_shape, device=dev_ref),
        TensorType(DType.uint32, (batch_size + 1,), device=dev_ref),
        TensorType(DType.uint32, (batch_size,), device=dev_ref),
        TensorType(DType.float16, freqs_shape, device=dev_ref),
    ]
    with Graph(name, input_types=types) as graph:
        x, row_offsets, start_pos, freqs = (v.tensor for v in graph.inputs)
        graph.output(
            rope_ragged(
                x,
                row_offsets,
                start_pos,
                freqs,
                interleaved=interleaved,
                rope_first=rope_first,
            )
        )
    return InferenceSession(devices=[dev]).load(graph)


def _inputs(
    seq_lens: list[int],
    start_pos: list[int],
    num_heads: int,
    head_dim: int,
    rope_dim: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns `x`, the row offsets, the start positions and a table of real
    rotations at distinct angles."""
    rng = np.random.default_rng(seed)
    total = sum(seq_lens)
    x = rng.uniform(-1, 1, (total, num_heads, head_dim)).astype(np.float16)
    row_offsets = np.concatenate([[0], np.cumsum(seq_lens)]).astype(np.uint32)
    starts = np.array(start_pos, dtype=np.uint32)
    max_pos = max(s + n for s, n in zip(start_pos, seq_lens, strict=True))
    angles = np.outer(
        np.arange(max_pos, dtype=np.float32),
        np.arange(1, rope_dim // 2 + 1, dtype=np.float32) * 0.037,
    )
    freqs = np.empty((max_pos, rope_dim), dtype=np.float16)
    freqs[:, 0::2] = np.cos(angles)
    freqs[:, 1::2] = np.sin(angles)
    return x, row_offsets, starts, freqs


def _reference(
    x: np.ndarray,
    row_offsets: np.ndarray,
    start_pos: np.ndarray,
    freqs: np.ndarray,
    *,
    interleaved: bool,
    rope_first: bool,
) -> np.ndarray:
    """Returns the rotation `nn.rope.rope_ragged` computes, in fp32."""
    head_dim = x.shape[2]
    rope_dim = freqs.shape[1]
    half = rope_dim // 2
    col = 0 if rope_first else head_dim - rope_dim
    out = x.astype(np.float32)
    for b in range(len(start_pos)):
        for t in range(int(row_offsets[b]), int(row_offsets[b + 1])):
            row = freqs[int(start_pos[b]) + t - int(row_offsets[b])]
            c = row[0::2].astype(np.float32)
            s = row[1::2].astype(np.float32)
            region = out[t, :, col : col + rope_dim]
            if interleaved:
                re, im = region[:, 0::2].copy(), region[:, 1::2].copy()
                region[:, 0::2] = re * c - im * s
                region[:, 1::2] = re * s + im * c
            else:
                re, im = region[:, :half].copy(), region[:, half:].copy()
                region[:, :half] = re * c - im * s
                region[:, half:] = re * s + im * c
    return out


def _execute(model: Model, *arrays: np.ndarray) -> np.ndarray:
    (result,) = model.execute(
        *(
            Buffer.from_numpy(array).to(device)
            for array, device in zip(arrays, model.input_devices, strict=True)
        )
    )
    assert isinstance(result, Buffer)
    return result.to_numpy()


@pytest.mark.parametrize("head_dim", [256, 512])
def test_rope_ragged_assistant_layout(head_dim: int) -> None:
    """Rotates the Gemma 4 assistant's layout: non-interleaved, full width,
    decode and prefill sequences in one batch, one of them empty."""
    dev = Accelerator(0)
    seq_lens, start_pos = [1, 3, 0, 2], [10, 0, 7, 5]
    x, row_offsets, starts, freqs = _inputs(
        seq_lens, start_pos, 4, head_dim, head_dim, seed=head_dim
    )
    model = _rope_model(
        dev,
        f"qaic_rope_ragged_d{head_dim}",
        x.shape,
        len(seq_lens),
        freqs.shape,
        interleaved=False,
        rope_first=False,
    )
    actual = _execute(model, x, row_offsets, starts, freqs)
    expected = _reference(
        x, row_offsets, starts, freqs, interleaved=False, rope_first=False
    )
    assert not np.isnan(actual).any()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-3)


@pytest.mark.parametrize("rope_first", [False, True])
def test_rope_ragged_interleaved_partial(rope_first: bool) -> None:
    """Rotates the trailing or, with `rope_first`, the leading 64 of 128
    channels and leaves the others bit-identical."""
    dev = Accelerator(0)
    head_dim, rope_dim = 128, 64
    seq_lens, start_pos = [3, 2], [2, 0]
    x, row_offsets, starts, freqs = _inputs(
        seq_lens, start_pos, 2, head_dim, rope_dim, seed=29
    )
    model = _rope_model(
        dev,
        f"qaic_rope_ragged_partial_{rope_first}",
        x.shape,
        len(seq_lens),
        freqs.shape,
        interleaved=True,
        rope_first=rope_first,
    )
    actual = _execute(model, x, row_offsets, starts, freqs)
    expected = _reference(
        x,
        row_offsets,
        starts,
        freqs,
        interleaved=True,
        rope_first=rope_first,
    )
    kept = (
        np.s_[..., rope_dim:]
        if rope_first
        else np.s_[..., : head_dim - rope_dim]
    )
    np.testing.assert_array_equal(actual[kept], x[kept])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-3)


def test_rope_ragged_full_width_rope_first() -> None:
    """Runs a full-width, non-interleaved rotation with `rope_first`, which
    the stock op accepts and computes as without it."""
    dev = Accelerator(0)
    head_dim = 128
    seq_lens, start_pos = [2, 3], [6, 0]
    x, row_offsets, starts, freqs = _inputs(
        seq_lens, start_pos, 2, head_dim, head_dim, seed=47
    )
    model = _rope_model(
        dev,
        "qaic_rope_ragged_full_width_rope_first",
        x.shape,
        len(seq_lens),
        freqs.shape,
        interleaved=False,
        rope_first=True,
    )
    actual = _execute(model, x, row_offsets, starts, freqs)
    expected = _reference(
        x, row_offsets, starts, freqs, interleaved=False, rope_first=False
    )
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-3)


def test_rope_ragged_strided_views() -> None:
    """Rotates heads sliced out of a wider tensor with a table sliced out of
    wider rows, so neither operand is packed."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    head_dim = 128
    seq_lens, start_pos = [2, 3], [4, 0]
    x, row_offsets, starts, freqs = _inputs(
        seq_lens, start_pos, 2, head_dim, head_dim, seed=41
    )
    rng = np.random.default_rng(43)
    # Heads 1 and 2 of 4, and the first `head_dim` columns of wider rows.
    x_wide = rng.uniform(-1, 1, (x.shape[0], 4, head_dim)).astype(np.float16)
    x_wide[:, 1:3] = x
    freqs_wide = np.zeros((freqs.shape[0], head_dim + 32), dtype=np.float16)
    freqs_wide[:, :head_dim] = freqs
    types = [
        TensorType(DType.float16, x_wide.shape, device=dev_ref),
        TensorType(DType.uint32, row_offsets.shape, device=dev_ref),
        TensorType(DType.uint32, starts.shape, device=dev_ref),
        TensorType(DType.float16, freqs_wide.shape, device=dev_ref),
    ]
    with Graph("qaic_rope_ragged_strided", input_types=types) as graph:
        x_in, offsets_in, start_in, freqs_in = (v.tensor for v in graph.inputs)
        graph.output(
            rope_ragged(
                x_in[:, 1:3, :],
                offsets_in,
                start_in,
                freqs_in[:, :head_dim],
                interleaved=False,
            )
        )
    model = InferenceSession(devices=[dev]).load(graph)
    actual = _execute(model, x_wide, row_offsets, starts, freqs_wide)
    expected = _reference(
        x, row_offsets, starts, freqs, interleaved=False, rope_first=False
    )
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-3)


def test_rope_ragged_host_gathered_rows() -> None:
    """Rotates each token by its own position, from table rows gathered on
    the host, with several tokens per sequence: the Gemma 4 draft's pattern.

    Starting each sequence at its first token's offset makes the kernel read
    row `t` of the gathered rows for token `t`.
    """
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    head_dim = 256
    seq_lens = [2, 3]
    positions = np.array([7, 3, 0, 9, 4], dtype=np.int32)
    x, row_offsets, _, _ = _inputs(seq_lens, [0, 0], 2, head_dim, head_dim, 59)
    angles = np.outer(
        np.arange(16, dtype=np.float32),
        np.arange(1, head_dim // 2 + 1, dtype=np.float32) * 0.037,
    )
    table = np.empty((16, head_dim), dtype=np.float32)
    table[:, 0::2] = np.cos(angles)
    table[:, 1::2] = np.sin(angles)
    types = [
        TensorType(DType.float16, x.shape, device=dev_ref),
        TensorType(DType.uint32, row_offsets.shape, device=dev_ref),
        TensorType(DType.int32, positions.shape, device=DeviceRef.CPU()),
        TensorType(DType.float32, table.shape, device=DeviceRef.CPU()),
    ]
    with Graph("qaic_rope_ragged_gathered_rows", input_types=types) as graph:
        x_in, offsets_in, positions_in, table_in = (
            v.tensor for v in graph.inputs
        )
        rows = ops.gather(table_in, positions_in, axis=0).cast(DType.float16)
        graph.output(
            rope_ragged(
                x_in, offsets_in, offsets_in[:-1], rows, interleaved=False
            )
        )
    model = InferenceSession(devices=[dev]).load(graph)
    actual = _execute(model, x, row_offsets, positions, table)
    rows_np = table[positions].astype(np.float16)
    expected = _reference(
        x,
        row_offsets,
        row_offsets[:-1],
        rows_np,
        interleaved=False,
        rope_first=False,
    )
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-3)


def test_rope_ragged_rejects_mismatched_start_pos() -> None:
    """Rejects a `start_pos` that doesn't hold one entry per sequence, which
    would read past its end."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    x, row_offsets, _, freqs = _inputs([1, 2], [0, 0], 1, 128, 128, 61)
    starts = np.zeros(len(row_offsets), dtype=np.uint32)
    types = [
        TensorType(DType.float16, x.shape, device=dev_ref),
        TensorType(DType.uint32, row_offsets.shape, device=dev_ref),
        TensorType(DType.uint32, starts.shape, device=dev_ref),
        TensorType(DType.float16, freqs.shape, device=dev_ref),
    ]
    with Graph("qaic_rope_ragged_bad_start_pos", input_types=types) as graph:
        graph.output(
            rope_ragged(*(v.tensor for v in graph.inputs), interleaved=False)
        )
    with pytest.raises(Exception, match="start_pos needs one entry per"):
        model = InferenceSession(devices=[dev]).load(graph)
        _execute(model, x, row_offsets, starts, freqs)


def test_rope_ragged_rejects_non_interleaved_partial() -> None:
    """Rejects a partial rotation in the non-interleaved layout, which the
    built-in kernel would run."""
    dev = Accelerator(0)
    seq_lens, start_pos = [2], [0]
    x, row_offsets, starts, freqs = _inputs(seq_lens, start_pos, 1, 128, 64, 3)
    with pytest.raises(
        Exception, match="partial rotation needs the interleaved layout"
    ):
        model = _rope_model(
            dev,
            "qaic_rope_ragged_bad_layout",
            x.shape,
            len(seq_lens),
            freqs.shape,
            interleaved=False,
            rope_first=False,
        )
        _execute(model, x, row_offsets, starts, freqs)
