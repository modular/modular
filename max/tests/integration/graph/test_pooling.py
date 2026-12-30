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

import numpy as np
import pytest
import torch
from max._core.dialects import kgen, mo
from max.driver import Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, TensorValue, ops


@pytest.mark.parametrize(
    "input_shape, kernel_size, stride, ceil_mode",
    [
        ((1, 6, 15, 1), (3, 2), (3, 2), False),
        ((1, 6, 15, 1), (3, 2), (1, 1), False),
        ((1, 6, 15, 1), (3, 2), (3, 2), True),
    ],
)
def test_max_pool(
    session: InferenceSession,
    input_shape: tuple[int, ...],
    kernel_size: tuple[int, int],
    stride: tuple[int, int],
    ceil_mode: bool,
) -> None:
    device_ref = DeviceRef.from_device(session.devices[0])
    torch_device = "cpu"

    dilation = (1, 1)
    padding = (0, 0)

    torch.manual_seed(42)
    input_tensor = torch.randn(
        input_shape, device=torch_device, dtype=torch.float32
    )
    expected = torch.nn.functional.max_pool2d(
        input_tensor.permute(0, 3, 1, 2),  # NHWC -> NCHW
        kernel_size,
        stride,
        padding,
        dilation,
        ceil_mode=ceil_mode,
    )
    expected = expected.permute(0, 2, 3, 1)  # NCHW -> NHWC
    with Graph(
        "max_pool2d",
        input_types=(
            TensorType(
                DType.float32, ["batch", "x", "y", "channel"], device_ref
            ),
        ),
    ) as graph:
        output = ops.max_pool2d(
            graph.inputs[0].tensor,
            kernel_size,
            stride,
            dilation,
            padding,
            ceil_mode=ceil_mode,
        )
        graph.output(output)

    model = session.load(graph)
    max_input = Buffer.from_numpy(input_tensor.numpy()).to(session.devices[0])
    model_output = model(max_input)[0]
    assert isinstance(model_output, Buffer)
    actual = model_output.to_numpy()
    np.testing.assert_equal(actual, expected.numpy(force=True))


@pytest.mark.parametrize(
    "input_shape, kernel_size, stride, padding, ceil_mode, count_boundary",
    [
        ((1, 6, 15, 1), (3, 2), (3, 2), (0, 0), False, True),
        ((1, 6, 15, 1), (3, 2), (3, 2), (1, 1), False, True),
    ],
)
def test_avg_pool(
    session: InferenceSession,
    input_shape: tuple[int, ...],
    kernel_size: tuple[int, int],
    stride: tuple[int, int],
    padding: tuple[int, int],
    ceil_mode: bool,
    count_boundary: bool,
) -> None:
    device_ref = DeviceRef.from_device(session.devices[0])
    torch_device = "cpu"

    dilation = (1, 1)

    torch.manual_seed(42)
    input_tensor = torch.randn(
        input_shape, device=torch_device, dtype=torch.float32
    )
    expected = torch.nn.functional.avg_pool2d(
        input_tensor.permute(0, 3, 1, 2),  # NHWC -> NCHW
        kernel_size,
        stride,
        padding,
        ceil_mode=ceil_mode,
        count_include_pad=count_boundary,
    )
    expected = expected.permute(0, 2, 3, 1)  # NCHW -> NHWC
    with Graph(
        "avg_pool2d",
        input_types=(
            TensorType(
                DType.float32, ["batch", "x", "y", "channel"], device_ref
            ),
        ),
    ) as graph:
        output = ops.avg_pool2d(
            graph.inputs[0].tensor,
            kernel_size,
            stride,
            dilation,
            padding,
            ceil_mode=ceil_mode,
            count_boundary=count_boundary,
        )
        graph.output(output)

    model = session.load(graph)
    avg_input = Buffer.from_numpy(input_tensor.numpy()).to(session.devices[0])
    model_output = model(avg_input)[0]
    assert isinstance(model_output, Buffer)
    actual = model_output.to_numpy()
    np.testing.assert_almost_equal(actual, expected.numpy(force=True))


def test_pool_cpu(session: InferenceSession) -> None:
    """Max and average pooling on CPU after an elementwise prologue, with
    strides, dilation, padding, ``count_boundary`` on and off, and
    ``ceil_mode``.
    """
    device = DeviceRef.CPU()
    with Graph(
        "pool_cpu",
        input_types=[
            TensorType(DType.float32, [1, 5, 5, 1], device),
            TensorType(DType.float32, [1, 4, 4, 1], device),
        ],
    ) as graph:
        zeros5, zeros4 = (v.tensor for v in graph.inputs)
        x5 = zeros5 + ops.constant(
            np.arange(25, dtype=np.float32).reshape(1, 5, 5, 1),
            DType.float32,
            device,
        )
        x4 = zeros4 + ops.constant(
            np.arange(16, dtype=np.float32).reshape(1, 4, 4, 1),
            DType.float32,
            device,
        )
        graph.output(
            ops.max_pool2d(x5, (3, 3)),
            ops.max_pool2d(x5, (3, 3), dilation=2),
            ops.avg_pool2d(x5, (3, 3), stride=2, count_boundary=False),
            ops.avg_pool2d(
                x5, (3, 3), stride=2, padding=1, count_boundary=False
            ),
            ops.avg_pool2d(
                x5, (3, 3), stride=2, padding=1, count_boundary=True
            ),
            ops.avg_pool2d(
                x4, (3, 3), stride=2, ceil_mode=True, count_boundary=False
            ),
            ops.avg_pool2d(
                x4, (3, 3), stride=2, ceil_mode=True, count_boundary=True
            ),
        )
    model = session.load(graph)

    results = model.execute(
        Buffer.from_numpy(np.zeros([1, 5, 5, 1], np.float32)),
        Buffer.from_numpy(np.zeros([1, 4, 4, 1], np.float32)),
    )
    # With ``count_boundary``, a window cut short by the padding or by
    # ``ceil_mode`` still divides by the full 3x3 window size.
    expected = [
        np.array([12, 13, 14, 17, 18, 19, 22, 23, 24]),
        np.array([24]),
        np.array([6, 8, 16, 18]),
        np.array([3, 4.5, 6, 10.5, 12, 13.5, 18, 19.5, 21]),
        np.array([12, 27, 24, 63, 108, 81, 72, 117, 84]) / 9,
        np.array([5, 6.5, 11, 12.5]),
        np.array([45, 39, 66, 50]) / 9,
    ]
    for result, values in zip(results, expected, strict=True):
        assert isinstance(result, Buffer)
        side = int(np.sqrt(values.size))
        np.testing.assert_allclose(
            result.to_numpy(),
            values.astype(np.float32).reshape(1, side, side, 1),
            rtol=1e-6,
        )


def _roi_align_cpu(x: TensorValue, output_size: int) -> TensorValue:
    """Pools the box from (0, 0) to (2, 2) of batch 0 to a square output."""
    rois = ops.constant(
        np.array([[0, 0, 0, 2, 2]], np.float32), DType.float32, DeviceRef.CPU()
    )
    return ops.roi_align(
        x,
        rois,
        output_size,
        output_size,
        spatial_scale=1.0,
        sampling_ratio=2.0,
        aligned=False,
        mode="AVG",
    )


_ROI_ALIGN_INPUT = np.arange(1, 26, dtype=np.float32).reshape(1, 5, 5, 1)


def test_roi_align_cpu(session: InferenceSession) -> None:
    """``roi_align`` on CPU averages bilinear samples of a box whose input
    comes from an elementwise prologue.
    """
    device = DeviceRef.CPU()
    with Graph(
        "roi_align_cpu",
        input_types=[TensorType(DType.float32, [1, 5, 5, 1], device)],
    ) as graph:
        x = graph.inputs[0].tensor * ops.constant(
            _ROI_ALIGN_INPUT, DType.float32, device
        )
        graph.output(_roi_align_cpu(x, 2), _roi_align_cpu(x, 1))
    model = session.load(graph)

    pooled_2x2, pooled_1x1 = model.execute(
        Buffer.from_numpy(np.ones([1, 5, 5, 1], np.float32))
    )
    assert isinstance(pooled_2x2, Buffer)
    assert isinstance(pooled_1x1, Buffer)
    np.testing.assert_allclose(
        pooled_2x2.to_numpy(),
        np.array([4, 5, 9, 10], np.float32).reshape(1, 2, 2, 1),
    )
    np.testing.assert_allclose(
        pooled_1x1.to_numpy(), np.full([1, 1, 1, 1], 7, np.float32)
    )


def test_roi_align_symbolic_input_cpu(session: InferenceSession) -> None:
    """``roi_align`` on CPU over an input whose dims are all symbolic reads
    the input extents at run time.

    An all-ones input pools to ones, which fails if the kernel skips its
    sampling loops and leaves the output unwritten.
    """
    device = DeviceRef.CPU()
    with Graph(
        "roi_align_symbolic_input_cpu",
        input_types=[TensorType(DType.float32, ["n", "h", "w", "c"], device)],
    ) as graph:
        x = graph.inputs[0].tensor
        graph.output(_roi_align_cpu(x, 2), _roi_align_cpu(x, 1))
    model = session.load(graph)

    for x_np, expected_2x2, expected_1x1 in [
        (np.ones([1, 5, 5, 1], np.float32), [1, 1, 1, 1], 1),
        (_ROI_ALIGN_INPUT, [4, 5, 9, 10], 7),
    ]:
        pooled_2x2, pooled_1x1 = model.execute(Buffer.from_numpy(x_np))
        assert isinstance(pooled_2x2, Buffer)
        assert isinstance(pooled_1x1, Buffer)
        np.testing.assert_allclose(
            pooled_2x2.to_numpy(),
            np.array(expected_2x2, np.float32).reshape(1, 2, 2, 1),
        )
        np.testing.assert_allclose(
            pooled_1x1.to_numpy(),
            np.full([1, 1, 1, 1], expected_1x1, np.float32),
        )


def test_roi_align_runtime_output_size_cpu(session: InferenceSession) -> None:
    """``roi_align`` on CPU reads its output height and width from run-time
    scalars, so its output dims come from the shape function at run time.

    ``ops.roi_align`` takes only int sizes, so the graph builds
    ``mo.roi_align`` directly to feed it graph inputs. The shape function
    must receive all six operands (GEX-4020).
    """
    device = DeviceRef.CPU()
    scalar = TensorType(DType.int64, [], device)
    with Graph(
        "roi_align_runtime_output_size_cpu",
        input_types=[
            TensorType(DType.float32, [1, 5, 5, 1], device),
            scalar,
            scalar,
        ],
    ) as graph:
        ones, output_height, output_width = (v.tensor for v in graph.inputs)
        x = ones * ops.constant(_ROI_ALIGN_INPUT, DType.float32, device)
        rois = ops.constant(
            np.array([[0, 0, 0, 2, 2]], np.float32), DType.float32, device
        )
        graph.output(
            Graph.current._add_op_generated(
                mo.RoiAlignOp,
                TensorType(DType.float32, [1, "out_h", "out_w", 1], device),
                x,
                rois,
                output_height,
                output_width,
                ops.constant(1.0, DType.float32, device),
                ops.constant(2.0, DType.float32, device),
                False,
                "AVG",
                kgen.ParamDeclArrayAttr([]),
            )[0].tensor
        )
    model = session.load(graph)

    # The input holds 1 + 5 * y + x at (y, x), which bilinear sampling
    # reproduces exactly, so each bin averages to that value at its center.
    for height, width, expected in [
        (1, 1, [7]),
        (2, 2, [4, 5, 9, 10]),
        (1, 2, [6.5, 7.5]),
    ]:
        (pooled,) = model.execute(
            Buffer.from_numpy(np.ones([1, 5, 5, 1], np.float32)),
            Buffer.from_numpy(np.array(height, np.int64)),
            Buffer.from_numpy(np.array(width, np.int64)),
        )
        assert isinstance(pooled, Buffer)
        np.testing.assert_allclose(
            pooled.to_numpy(),
            np.array(expected, np.float32).reshape(1, height, width, 1),
        )
