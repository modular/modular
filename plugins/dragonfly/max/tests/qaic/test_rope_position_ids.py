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

"""Dragonfly graph coverage for FLUX.2's explicit-ID RoPE custom operation."""

import numpy as np
import pytest
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType, ops
from max.pipelines.architectures.flux2.layers.flux2_attention import (
    _apply_flux2_qk_rope,
)

_ROPE_OP = "rope.ragged.with_position_id"


def _assert_qaic_rope_extension_loaded(graph: Graph) -> None:
    """Checks that Graph precompiled and loaded the QAIC RoPE package."""
    library_paths = graph.kernel_libraries_paths
    assert len(library_paths) == 1
    assert library_paths[0].suffix == ".mojoc"
    assert _ROPE_OP in graph._kernel_library


def _reference(
    x: np.ndarray,
    freqs: np.ndarray,
    ids: np.ndarray,
    *,
    interleaved: bool = True,
) -> np.ndarray:
    """Rotates the leading `freqs.shape[1]` channels of each head."""
    rotary = freqs.shape[1]
    half = rotary // 2
    result = x.copy()
    for token, position in enumerate(ids):
        c = freqs[position, 0::2].astype(np.float32)
        s = freqs[position, 1::2].astype(np.float32)
        for head in range(x.shape[1]):
            rotated = x[token, head, :rotary].astype(np.float32)
            if interleaved:
                a, b = rotated[0::2], rotated[1::2]
            else:
                a, b = rotated[:half], rotated[half:]
            real = (a * c - b * s).astype(np.float16)
            imag = (a * s + b * c).astype(np.float16)
            if interleaved:
                result[token, head, 0:rotary:2] = real
                result[token, head, 1:rotary:2] = imag
            else:
                result[token, head, :half] = real
                result[token, head, half:rotary] = imag
    return result


def _rope_model(
    dev: Accelerator,
    name: str,
    input_shape: tuple[int, int, int],
    *,
    interleaved: bool,
) -> Model:
    """Loads the five-input ABI with a symbolic-width frequency table."""
    dev_ref = DeviceRef.from_device(dev)
    types = [
        TensorType(DType.float16, input_shape, device=dev_ref),
        TensorType(DType.uint32, (2,), device=dev_ref),
        TensorType(DType.uint32, (1,), device=dev_ref),
        TensorType(DType.float32, ("positions", "rotary_dim"), device=dev_ref),
        TensorType(DType.uint32, (1, input_shape[0]), device=dev_ref),
    ]
    with Graph(name, input_types=types) as graph:
        x_in, offsets, start_pos, freqs_in, ids_in = graph.inputs
        out = ops.custom(
            _ROPE_OP,
            device=dev_ref,
            values=[
                x_in.tensor,
                offsets.tensor,
                start_pos.tensor,
                freqs_in.tensor,
                ids_in.tensor,
            ],
            out_types=[TensorType(DType.float16, input_shape, device=dev_ref)],
            parameters={"interleaved": interleaved},
        )[0].tensor
        graph.output(out)
    _assert_qaic_rope_extension_loaded(graph)
    return InferenceSession(devices=[dev]).load(graph)


def _execute_rope(
    model: Model, x: np.ndarray, freqs: np.ndarray, ids: np.ndarray
) -> np.ndarray:
    inputs = (
        x,
        np.array([0, x.shape[0]], dtype=np.uint32),
        np.array([0], dtype=np.uint32),
        freqs,
        ids[None, :],
    )
    (result,) = model.execute(
        *(
            Buffer.from_numpy(value).to(device)
            for value, device in zip(inputs, model.input_devices, strict=True)
        )
    )
    assert isinstance(result, Buffer)
    return result.to_numpy()


def test_qaic_rope_position_ids_five_input_graph() -> None:
    """Executes the exact five-input ABI with FP32 frequencies on dragonfly."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    tokens, heads, dim = 6, 3, 128
    rng = np.random.default_rng(17)
    x = (rng.standard_normal((tokens, heads, dim)) * 0.2).astype(np.float16)
    angles = np.arange(tokens, dtype=np.float32)[:, None] * np.linspace(
        0.01, 0.5, dim // 2, dtype=np.float32
    )
    freqs = np.empty((tokens, dim), dtype=np.float32)
    freqs[:, 0::2] = np.cos(angles)
    freqs[:, 1::2] = np.sin(angles)
    ids = np.array([2, 0, 5, 1, 4, 3], dtype=np.uint32)
    expected = _reference(x, freqs, ids)
    ids_abi = ids[None, :]

    types = [
        TensorType(DType.float16, x.shape, device=dev_ref),
        TensorType(DType.uint32, (2,), device=dev_ref),
        TensorType(DType.uint32, (1,), device=dev_ref),
        TensorType(DType.float32, freqs.shape, device=dev_ref),
        TensorType(DType.uint32, ids_abi.shape, device=dev_ref),
    ]
    with Graph(
        "qaic_rope_position_ids",
        input_types=types,
    ) as graph:
        x_in, offsets, start_pos, freqs_in, ids_in = graph.inputs
        out = ops.custom(
            "rope.ragged.with_position_id",
            device=dev_ref,
            values=[
                x_in.tensor,
                offsets.tensor,
                start_pos.tensor,
                freqs_in.tensor,
                ids_in.tensor,
            ],
            out_types=[TensorType(DType.float16, x.shape, device=dev_ref)],
            parameters={"interleaved": True},
        )[0].tensor
        graph.output(out)
    _assert_qaic_rope_extension_loaded(graph)

    model = InferenceSession(devices=[dev]).load(graph)
    (result,) = model.execute(
        Buffer.from_numpy(x).to(model.input_devices[0]),
        Buffer.from_numpy(np.array([0, tokens], dtype=np.uint32)).to(
            model.input_devices[1]
        ),
        Buffer.from_numpy(np.array([999], dtype=np.uint32)).to(
            model.input_devices[2]
        ),
        Buffer.from_numpy(freqs).to(model.input_devices[3]),
        Buffer.from_numpy(ids_abi).to(model.input_devices[4]),
    )
    actual = result.to_numpy()
    assert not np.isnan(actual).any()
    np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("interleaved", [True, False])
def test_qaic_rope_position_ids_partial_rope(interleaved: bool) -> None:
    """Rotates the channels a narrower table covers and passes the rest."""
    dev = Accelerator(0)
    tokens, heads, dim = 5, 2, 128
    model = _rope_model(
        dev,
        f"qaic_rope_position_ids_partial_{interleaved}",
        (tokens, heads, dim),
        interleaved=interleaved,
    )
    rng = np.random.default_rng(29)
    x = (rng.standard_normal((tokens, heads, dim)) * 0.2).astype(np.float16)
    ids = np.array([4, 0, 3, 1, 2], dtype=np.uint32)
    # One compiled graph serves every width because the width is symbolic.
    for rotary in (64, 32, dim):
        angles = np.arange(tokens, dtype=np.float32)[:, None] * np.linspace(
            0.01, 0.5, rotary // 2, dtype=np.float32
        )
        freqs = np.empty((tokens, rotary), dtype=np.float32)
        freqs[:, 0::2] = np.cos(angles)
        freqs[:, 1::2] = np.sin(angles)
        actual = _execute_rope(model, x, freqs, ids)
        assert not np.isnan(actual).any()
        np.testing.assert_array_equal(actual[..., rotary:], x[..., rotary:])
        np.testing.assert_allclose(
            actual,
            _reference(x, freqs, ids, interleaved=interleaved),
            rtol=2e-3,
            atol=2e-3,
        )


def test_qaic_rope_position_ids_rejects_bad_width() -> None:
    """Rejects odd frequency tables and tables wider than the head."""
    dev = Accelerator(0)
    input_shape = (2, 1, 8)
    model = _rope_model(
        dev, "qaic_rope_position_ids_bad_width", input_shape, interleaved=True
    )
    x = np.zeros(input_shape, dtype=np.float16)
    ids = np.array([0, 1], dtype=np.uint32)
    for width in (5, 10):
        with pytest.raises(Exception, match="freqs_cis width must be"):
            _execute_rope(model, x, np.ones((2, width), dtype=np.float32), ids)


def test_flux2_qk_helper_uses_qaic_rope_for_both_operands() -> None:
    """Runs FLUX's actual Q/K helper with four-axis precomputed coefficients."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    batch, sequence, heads, dim = 2, 4, 2, 128
    rng = np.random.default_rng(23)
    query = rng.standard_normal((batch, sequence, heads, dim)).astype(
        np.float16
    )
    key = rng.standard_normal((batch, sequence, heads, dim)).astype(np.float16)

    # Each 32-column region is a separate FLUX coordinate axis.
    coords = np.array(
        [[0, 0, 0, 0], [1, 0, 0, 0], [1, 2, 0, 0], [1, 2, 3, 4]],
        dtype=np.float32,
    )
    cos_blocks = []
    sin_blocks = []
    for axis in range(4):
        inv = 2000.0 ** (-np.arange(0, 32, 2, dtype=np.float32) / 32)
        angles = coords[:, axis, None] * inv
        cos_blocks.append(np.repeat(np.cos(angles), 2, axis=1))
        sin_blocks.append(np.repeat(np.sin(angles), 2, axis=1))
    cos = np.concatenate(cos_blocks, axis=-1).astype(np.float32)
    sin = np.concatenate(sin_blocks, axis=-1).astype(np.float32)
    freqs = np.empty((sequence, dim), dtype=np.float32)
    freqs[:, 0::2] = cos[:, 0::2]
    freqs[:, 1::2] = sin[:, 0::2]
    ids = np.tile(np.arange(sequence, dtype=np.uint32), batch)
    query_expected = _reference(query.reshape(-1, heads, dim), freqs, ids)
    key_expected = _reference(key.reshape(-1, heads, dim), freqs, ids)

    with Graph(
        "qaic_flux2_qk_rope",
        input_types=[
            TensorType(DType.float16, query.shape, device=dev_ref),
            TensorType(DType.float16, key.shape, device=dev_ref),
            TensorType(DType.float32, cos.shape, device=dev_ref),
            TensorType(DType.float32, sin.shape, device=dev_ref),
        ],
    ) as graph:
        query_out, key_out = _apply_flux2_qk_rope(
            *(value.tensor for value in graph.inputs)
        )
        graph.output(query_out, key_out)
    _assert_qaic_rope_extension_loaded(graph)

    model = InferenceSession(devices=[dev]).load(graph)
    query_out, key_out = model.execute(
        *(
            Buffer.from_numpy(array).to(device)
            for array, device in zip(
                (query, key, cos, sin), model.input_devices, strict=True
            )
        )
    )
    np.testing.assert_allclose(
        query_out.to_numpy(),
        query_expected.reshape(query.shape),
        rtol=2e-3,
        atol=2e-3,
    )
    np.testing.assert_allclose(
        key_out.to_numpy(),
        key_expected.reshape(key.shape),
        rtol=2e-3,
        atol=2e-3,
    )


def test_flux2_four_axis_frequency_packing_changes_only_its_axis() -> None:
    """Checks the precomputed FLUX four-axis table consumed by Q and K."""
    axes = (32, 32, 32, 32)
    coords = np.array([[0, 0, 0, 0], [0, 0, 3, 0]], dtype=np.float32)
    blocks = []
    for axis, width in enumerate(axes):
        inv = 2000.0 ** (-np.arange(0, width, 2, dtype=np.float32) / width)
        angles = coords[:, axis, None] * inv
        block = np.empty((2, width), dtype=np.float32)
        block[:, 0::2] = np.cos(angles)
        block[:, 1::2] = np.sin(angles)
        blocks.append(block)
    table = np.concatenate(blocks, axis=-1).astype(np.float16)
    assert np.array_equal(table[0, :64], table[1, :64])
    assert not np.array_equal(table[0, 64:96], table[1, 64:96])
    assert np.array_equal(table[0, 96:], table[1, 96:])
