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
"""Executes conv_transpose on CPU, with and without a fused epilogue.

The graph compiler calls a separate `execute` overload of the CPU kernel when
the output has a fused epilogue, which accumulates in scratch and applies the
epilogue on its own pass.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from fusion_utils import check_fusion, execute, run_and_verify_fusion
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, Module, TensorType, ops


def test_conv_transpose_with_epilogue(session: InferenceSession) -> None:
    device = DeviceRef.CPU()
    with Graph(
        "conv_transpose_add_epilogue",
        input_types=[
            TensorType(DType.float32, [1, 2, 2, 1], device=device),
            TensorType(DType.float32, [2, 2, 1, 1], device=device),
        ],
    ) as graph:
        x, w = (v.tensor for v in graph.inputs)
        graph.output(ops.conv2d_transpose(x, w) + 1.0)

    x_np = np.arange(1, 5, dtype=np.float32).reshape(1, 2, 2, 1)
    w_np = np.arange(5, 9, dtype=np.float32).reshape(2, 2, 1, 1)
    (out,) = run_and_verify_fusion(
        session, graph, x_np, w_np, fused=r"mo\.conv_transpose.*mo\.add"
    )
    # NHWC input and RSCF filter to torch's NCHW input and (C_in, C_out, R, S)
    # weight. One channel each, so the output layouts agree up to a reshape.
    expected = F.conv_transpose2d(
        torch.from_numpy(x_np).permute(0, 3, 1, 2),
        torch.from_numpy(w_np).permute(3, 2, 0, 1),
    )
    np.testing.assert_allclose(
        out.reshape(3, 3), expected.numpy().reshape(3, 3) + 1.0, rtol=1e-6
    )


def _conv_transpose_reference(
    x: np.ndarray,
    w: np.ndarray,
    stride: tuple[int, int],
    dilation: tuple[int, int],
    padding: tuple[int, int, int, int],
    output_paddings: tuple[int, int],
) -> np.ndarray:
    """Scatters each NHWC input pixel through an RSCF filter, whose C axis is
    the output channel, cropping ``padding`` from the output's edges.

    Unlike torch, the crop may differ between the two edges of an axis.
    """
    _, height, width, _ = x.shape
    r, s, out_channels, _ = w.shape
    out_height = (
        stride[0] * (height - 1)
        + output_paddings[0]
        + (r - 1) * dilation[0]
        + 1
        - padding[0]
        - padding[1]
    )
    out_width = (
        stride[1] * (width - 1)
        + output_paddings[1]
        + (s - 1) * dilation[1]
        + 1
        - padding[2]
        - padding[3]
    )
    out = np.zeros((x.shape[0], out_height, out_width, out_channels), x.dtype)
    for h in range(height):
        for v in range(width):
            for kr in range(r):
                for ks in range(s):
                    oh = h * stride[0] - padding[0] + kr * dilation[0]
                    ow = v * stride[1] - padding[2] + ks * dilation[1]
                    if 0 <= oh < out_height and 0 <= ow < out_width:
                        out[:, oh, ow, :] += x[:, h, v, :] @ w[kr, ks].T
    return out


_MODULE = Module()

# Name: (dtype, input shape, filter shape, stride, dilation, padding,
# output paddings, fused add).
_CASES: dict[
    str,
    tuple[
        DType,
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, int],
        tuple[int, int],
        tuple[int, int, int, int],
        tuple[int, int],
        bool,
    ],
] = {
    "default_si64": (
        DType.int64,
        (1, 2, 2, 1),
        (2, 2, 1, 1),
        (1, 1),
        (1, 1),
        (0, 0, 0, 0),
        (0, 0),
        False,
    ),
    "asymmetric_padding_si64": (
        DType.int64,
        (1, 2, 2, 1),
        (2, 2, 1, 1),
        (1, 2),
        (1, 2),
        (1, 0, 0, 1),
        (0, 0),
        False,
    ),
    "multi_channel_si64": (
        DType.int64,
        (1, 1, 2, 2),
        (1, 2, 3, 2),
        (1, 1),
        (1, 1),
        (0, 0, 0, 0),
        (0, 0),
        False,
    ),
    "strided_dilated_output_padded_f32": (
        DType.float32,
        (2, 3, 4, 2),
        (2, 2, 3, 2),
        (2, 3),
        (3, 2),
        (1, 1, 0, 0),
        (1, 2),
        True,
    ),
}

_GRAPHS: dict[str, Graph] = {}
for _name, (_dtype, _x, _w, _st, _di, _pa, _op, _fused) in _CASES.items():
    with Graph(
        f"conv_transpose_{_name}",
        input_types=[
            TensorType(_dtype, _x, device=DeviceRef.CPU()),
            TensorType(_dtype, _w, device=DeviceRef.CPU()),
        ],
        module=_MODULE,
    ) as _graph:
        x, w = (v.tensor for v in _graph.inputs)
        out = ops.conv2d_transpose(x, w, _st, _di, _pa, _op)
        _graph.output(out + 1.0 if _fused else out)
    _GRAPHS[_name] = _graph


@pytest.fixture(scope="module")
def models(session: InferenceSession) -> dict[str, Model]:
    return session.load_all(_MODULE)


# The values the deleted `conv_transpose.mlir` lit test checked, for inputs
# and filters that count up from zero.
_LIT_RESULTS = {
    "default_si64": [0, 0, 1, 0, 4, 6, 4, 12, 9],
    "asymmetric_padding_si64": [0, 0, 4, 0, 4, 0, 12, 0],
    "multi_channel_si64": [1, 3, 5, 10, 22, 34, 33, 43, 53],
}


@pytest.mark.parametrize("name", list(_LIT_RESULTS))
def test_conv_transpose_integer(models: dict[str, Model], name: str) -> None:
    """An int64 conv_transpose with default and non-default strides,
    dilations, asymmetric padding and several output channels."""
    _, x_shape, w_shape, stride, dilation, padding, output_paddings, _ = _CASES[
        name
    ]
    x = np.arange(np.prod(x_shape), dtype=np.int64).reshape(x_shape)
    w = np.arange(np.prod(w_shape), dtype=np.int64).reshape(w_shape)
    (out,) = execute(models[_GRAPHS[name].name], x, w)
    np.testing.assert_array_equal(out.reshape(-1), _LIT_RESULTS[name])
    np.testing.assert_array_equal(
        out,
        _conv_transpose_reference(
            x, w, stride, dilation, padding, output_paddings
        ),
    )


def test_conv_transpose_output_padding_with_epilogue(
    models: dict[str, Model],
) -> None:
    """A conv_transpose with strides, dilations, padding, output padding and
    several channels runs with a fused add, matching torch."""
    name = "strided_dilated_output_padded_f32"
    _, x_shape, w_shape, stride, dilation, padding, output_paddings, _ = _CASES[
        name
    ]
    model = models[_GRAPHS[name].name]
    check_fusion(model, r"mo\.conv_transpose.*mo\.add")
    rng = np.random.default_rng(0)
    x = rng.standard_normal(x_shape, np.float32)
    w = rng.standard_normal(w_shape, np.float32)
    (out,) = execute(model, x, w)
    # Symmetric padding, so torch applies the same crop: NHWC to NCHW, and
    # the (R, S, C_out, C_in) filter to torch's (C_in, C_out, R, S).
    expected = F.conv_transpose2d(
        torch.from_numpy(x).permute(0, 3, 1, 2),
        torch.from_numpy(w).permute(3, 2, 0, 1),
        stride=stride,
        dilation=dilation,
        padding=(padding[0], padding[2]),
        output_padding=output_paddings,
    ).permute(0, 2, 3, 1)
    np.testing.assert_allclose(
        out, expected.numpy() + 1.0, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        out,
        _conv_transpose_reference(
            x, w, stride, dilation, padding, output_paddings
        )
        + 1.0,
        rtol=1e-5,
        atol=1e-5,
    )
