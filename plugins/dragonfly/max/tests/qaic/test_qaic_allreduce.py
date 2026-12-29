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
"""End-to-end test: ops.allreduce.sum's qshmem-backed dispatch path.

Kept in its own file/target (like `test_collective_completion.py`) rather
than as a case in `test_ops.py`: an `InferenceSession` that dispatches a
qshmem-backed collective claims the device's one JIT functional stream for
that process, and a later, independent session in the same process that
dispatches a qccl_all_reduce/qccl_all_gather collective can then time out
waiting on its own collective stream -- a pre-existing QAIC runtime
stream-scoping fragility (a hardware-level one-functional-stream-per-device
constraint cached at per-session, not per-device, scope), not something
this file's own test exercises incorrectly. Isolating this test into its
own bazel target keeps it out of the same process as `test_ops.py`'s other,
qccl-backed collective tests.
"""

import os

import numpy as np
import pytest
from max._core.dialects import mo
from max._core.dialects.builtin import IntegerAttr, IntegerType
from max.driver import Accelerator, Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops
from max.graph.type import _ChainType


def _run_allreduce(
    shape: tuple[int, int], varying: bool, symbolic_rows: bool = False
) -> None:
    """Runs graph ops.allreduce.sum across n devices and checks every output.

    Device i contributes (i + 1), plus `element % 7` when `varying`, so the
    all-reduced sum is exact in fp16 at every supported rank count. Constant
    inputs cannot show a partition or chunk landing at the wrong offset;
    seven divides no partition or chunk size. With `symbolic_rows`, the graph
    learns the row count only at execute time.
    """
    num_devices = int(os.environ.get("QAIC_DEVICE_COUNT", "2"))
    if accelerator_count() < num_devices:
        pytest.skip(f"requires >={num_devices} QAIC devices")

    devs = [Accelerator(i) for i in range(num_devices)]
    dev_refs = [DeviceRef.from_device(d) for d in devs]

    pattern = (
        (np.arange(int(np.prod(shape))) % 7).reshape(shape)
        if varying
        else np.zeros(shape)
    )
    inputs_np = [
        (pattern + i + 1).astype(np.float16) for i in range(num_devices)
    ]
    expected = sum(x.astype(np.float32) for x in inputs_np).astype(np.float16)

    sig_bytes = 1024
    graph_shape = ["rows", shape[1]] if symbolic_rows else list(shape)
    input_types = [
        TensorType(dtype=DType.float16, shape=graph_shape, device=dev_refs[i])
        for i in range(num_devices)
    ]
    signal_types = [
        BufferType(dtype=DType.uint8, shape=(sig_bytes,), device=dev_refs[i])
        for i in range(num_devices)
    ]

    with Graph(
        "qaic_allreduce",
        input_types=[*input_types, *signal_types],
    ) as graph:
        tensor_inputs = [graph.inputs[i].tensor for i in range(num_devices)]
        signal_buffers = [
            graph.inputs[num_devices + i].buffer for i in range(num_devices)
        ]
        outputs = ops.allreduce.sum(tensor_inputs, signal_buffers)
        graph.output(*outputs)

    session = InferenceSession(devices=devs)
    model = session.load(graph)

    in_bufs = [
        Buffer.from_numpy(inputs_np[i]).to(devs[i]) for i in range(num_devices)
    ]
    sig_bufs = [
        Buffer.zeros((sig_bytes,), dtype=DType.uint8).to(devs[i])
        for i in range(num_devices)
    ]
    for d in devs:
        d.synchronize()

    results = model.execute(*in_bufs, *sig_bufs)

    assert len(results) == num_devices
    for result in results:
        assert isinstance(result, Buffer)
        np.testing.assert_allclose(
            result.to_numpy(), expected, rtol=1e-2, atol=1e-2
        )


@pytest.mark.parametrize("shape", [(64, 128), (64, 2048)])
def test_qaic_allreduce_sum(shape: tuple[int, int]) -> None:
    """Graph ops.allreduce.sum across n devices, through the qaic
    mo.distributed.allreduce.sum overlay (see `allreduce.mojo`). The small
    shape (8192 elements) takes qshmem_allreduce_1stage; the large one
    (131072 elements, past the 1-stage cap) takes qshmem_allreduce_2stage,
    whose partitions are uneven when the rank count does not divide the
    payload.

    Device i contributes a tensor full of (i + 1), so the all-reduced sum is
    n(n + 1)/2 everywhere, exact in fp16 at every supported rank count.
    The rank count is the target's `QAIC_DEVICE_COUNT`, so one file covers
    every rank-count target.
    """
    _run_allreduce(shape, varying=False)


@pytest.mark.parametrize(
    "symbolic_rows", [False, True], ids=["static", "symbolic"]
)
def test_qaic_allreduce_sum_empty(symbolic_rows: bool) -> None:
    """The allreduce of a tensor with no rows, which a model gives it when a
    step holds no tokens for this rank. It must return empty outputs rather
    than fail."""
    _run_allreduce((0, 128), varying=False, symbolic_rows=symbolic_rows)


@pytest.mark.parametrize(
    "shape",
    [
        # Odd count past the 1-stage cap: partitions that end mid-word.
        (101, 1001),
        # One slot (2097152 elements) plus a 17-element tail chunk, which at
        # two ranks per group leaves the second partition empty.
        (1, 2097169),
        # Three equal odd chunks.
        (3, 800001),
    ],
)
def test_qaic_allreduce_sum_varying(shape: tuple[int, int]) -> None:
    """The allreduce over inputs that vary per element, at sizes whose
    partitions are uneven, whose tails are short or empty, and that a single
    2-stage slot cannot hold. Under the two-level target these take its
    reduce-scatter route, chunked where the payload exceeds a slot."""
    _run_allreduce(shape, varying=True)


@pytest.mark.parametrize(
    ("shape", "axis"),
    [
        # Whole pieces stacked: one contiguous block per rank.
        ((64, 128), 0),
        # Rows interleaved, each 200 bytes, so off any vector boundary.
        ((4, 100), -1),
        # One row larger than a qshmem allgather slot, gathered in column
        # ranges.
        ((2, 70000), -1),
        # Two rows per call, in calls of 2, 2 and 1 rows, each row off a
        # vector boundary.
        ((5, 30000), -1),
    ],
)
def test_qaic_allgather(shape: tuple[int, int], axis: int) -> None:
    """Graph ops.allgather across n devices, along `axis`.

    `ops.allgather` stages `mo.distributed.allgather.concat`, so every device
    receives one concatenated tensor. Each element carries its rank and
    position, so any piece landing in the wrong place fails the compare. The
    rank count is the target's `QAIC_DEVICE_COUNT`, like the allreduce case
    above.
    """
    num_devices = int(os.environ.get("QAIC_DEVICE_COUNT", "2"))
    if accelerator_count() < num_devices:
        pytest.skip(f"requires >={num_devices} QAIC devices")

    devs = [Accelerator(i) for i in range(num_devices)]
    dev_refs = [DeviceRef.from_device(d) for d in devs]

    # Integers below 2048 are exact in fp16. The rank picks the element's
    # 256-wide band and shifts its position pattern, so a piece that lands in
    # another rank's columns differs from the expected value at any rank
    # count.
    pos = np.arange(int(np.prod(shape)))
    inputs_np = [
        (((pos + 7 * i) % 256) + 256 * (i % 8))
        .reshape(shape)
        .astype(np.float16)
        for i in range(num_devices)
    ]
    expected = np.concatenate(inputs_np, axis=axis)

    sig_bytes = 1024
    input_types = [
        TensorType(dtype=DType.float16, shape=shape, device=dev_refs[i])
        for i in range(num_devices)
    ]
    signal_types = [
        BufferType(dtype=DType.uint8, shape=(sig_bytes,), device=dev_refs[i])
        for i in range(num_devices)
    ]

    with Graph(
        "qaic_allgather",
        input_types=[*input_types, *signal_types],
    ) as graph:
        tensor_inputs = [graph.inputs[i].tensor for i in range(num_devices)]
        signal_buffers = [
            graph.inputs[num_devices + i].buffer for i in range(num_devices)
        ]
        graph.output(*ops.allgather(tensor_inputs, signal_buffers, axis=axis))

    session = InferenceSession(devices=devs)
    model = session.load(graph)

    in_bufs = [
        Buffer.from_numpy(inputs_np[i]).to(devs[i]) for i in range(num_devices)
    ]
    sig_bufs = [
        Buffer.zeros((sig_bytes,), dtype=DType.uint8).to(devs[i])
        for i in range(num_devices)
    ]
    for d in devs:
        d.synchronize()

    results = model.execute(*in_bufs, *sig_bufs)

    assert len(results) == num_devices
    for result in results:
        assert isinstance(result, Buffer)
        np.testing.assert_array_equal(result.to_numpy(), expected)


def _uneven_rows(case: str, num_devices: int) -> list[int]:
    if case == "all_empty":
        return [0] * num_devices
    if case == "last_empty":
        return [2] * (num_devices - 1) + [0]
    if case == "only_first":
        return [1] + [0] * (num_devices - 1)
    # The split a reduce-scatter of three rows gives.
    return [len(a) for a in np.array_split(np.arange(3), num_devices)]


@pytest.mark.parametrize(
    "static_rows", [True, False], ids=["static", "symbolic"]
)
@pytest.mark.parametrize(
    ("case", "hidden"),
    [
        ("all_empty", 128),
        ("last_empty", 128),
        ("only_first", 128),
        ("three_rows", 128),
        # A piece larger than a qshmem allgather slot.
        ("last_empty", 70000),
    ],
)
def test_qaic_allgather_uneven(
    case: str, hidden: int, static_rows: bool
) -> None:
    """Graph ops.allgather along axis 0 of inputs with different row counts,
    some of them zero, as a reduce-scatter's outputs have when there are
    fewer rows than ranks. Every device must receive the concatenation."""
    num_devices = int(os.environ.get("QAIC_DEVICE_COUNT", "2"))
    if accelerator_count() < num_devices:
        pytest.skip(f"requires >={num_devices} QAIC devices")

    devs = [Accelerator(i) for i in range(num_devices)]
    dev_refs = [DeviceRef.from_device(d) for d in devs]
    rows = _uneven_rows(case, num_devices)

    # Integers below 2048 are exact in fp16. The rank picks the 256-wide band
    # and shifts the position pattern, so every rank's values differ at up to
    # 32 ranks, past the 8 that share a band.
    inputs_np = [
        (((np.arange(r * hidden) + 7 * i) % 256) + 256 * (i % 8))
        .reshape(r, hidden)
        .astype(np.float16)
        for i, r in enumerate(rows)
    ]
    expected = np.concatenate(inputs_np, axis=0)

    sig_bytes = 1024
    input_types = [
        TensorType(
            dtype=DType.float16,
            shape=[r if static_rows else f"rows{i}", hidden],
            device=dev_refs[i],
        )
        for i, r in enumerate(rows)
    ]
    signal_types = [
        BufferType(dtype=DType.uint8, shape=(sig_bytes,), device=dev_refs[i])
        for i in range(num_devices)
    ]

    with Graph(
        "qaic_allgather_uneven",
        input_types=[*input_types, *signal_types],
    ) as graph:
        tensor_inputs = [graph.inputs[i].tensor for i in range(num_devices)]
        signal_buffers = [
            graph.inputs[num_devices + i].buffer for i in range(num_devices)
        ]
        graph.output(*ops.allgather(tensor_inputs, signal_buffers, axis=0))

    session = InferenceSession(devices=devs)
    model = session.load(graph)

    in_bufs = [
        Buffer.from_numpy(inputs_np[i]).to(devs[i]) for i in range(num_devices)
    ]
    sig_bufs = [
        Buffer.zeros((sig_bytes,), dtype=DType.uint8).to(devs[i])
        for i in range(num_devices)
    ]
    for d in devs:
        d.synchronize()

    results = model.execute(*in_bufs, *sig_bufs)

    assert len(results) == num_devices
    for result in results:
        assert isinstance(result, Buffer)
        np.testing.assert_array_equal(result.to_numpy(), expected)


def test_qaic_allgather_per_rank_uneven() -> None:
    """`mo.distributed.allgather`, the form that returns each rank's piece
    separately, on inputs with different element counts. Its collectives move
    one count from every rank, so it must raise rather than return wrong
    data. `ops.allgather` stages the concat form on QAIC, so the graph stages
    this op directly."""
    num_devices = int(os.environ.get("QAIC_DEVICE_COUNT", "2"))
    if accelerator_count() < num_devices:
        pytest.skip(f"requires >={num_devices} QAIC devices")

    devs = [Accelerator(i) for i in range(num_devices)]
    dev_refs = [DeviceRef.from_device(d) for d in devs]
    hidden = 128
    rows = [4] * (num_devices - 1) + [3]

    sig_bytes = 1024
    input_types = [
        TensorType(dtype=DType.float16, shape=[r, hidden], device=dev_refs[i])
        for i, r in enumerate(rows)
    ]
    signal_types = [
        BufferType(dtype=DType.uint8, shape=(sig_bytes,), device=dev_refs[i])
        for i in range(num_devices)
    ]
    output_types = [
        TensorType(dtype=DType.float16, shape=[r, hidden], device=dev_refs[d])
        for d in range(num_devices)
        for r in rows
    ]

    with Graph(
        "qaic_allgather_per_rank_uneven",
        input_types=[*input_types, *signal_types],
    ) as graph:
        tensor_inputs = [graph.inputs[i].tensor for i in range(num_devices)]
        signal_buffers = [
            graph.inputs[num_devices + i].buffer for i in range(num_devices)
        ]
        in_chain = graph.device_chains.merge_for(dev_refs)
        *results, out_chain = graph._add_op_generated(
            mo.DistributedAllgatherOp,
            output_types,
            _ChainType(),
            tensor_inputs,
            signal_buffers,
            in_chain,
            IntegerAttr(IntegerType(64), num_devices),
        )
        graph._update_chain(out_chain)
        graph.output(*(res.tensor for res in results))

    session = InferenceSession(devices=devs)
    model = session.load(graph)

    in_bufs = [
        Buffer.zeros((r, hidden), dtype=DType.float16).to(devs[i])
        for i, r in enumerate(rows)
    ]
    sig_bufs = [
        Buffer.zeros((sig_bytes,), dtype=DType.uint8).to(devs[i])
        for i in range(num_devices)
    ]
    for d in devs:
        d.synchronize()

    with pytest.raises(Exception, match="the same number of elements"):
        model.execute(*in_bufs, *sig_bufs)


@pytest.mark.parametrize(
    ("axis", "group_size", "match"),
    [
        (1, None, "only along axis 0"),
        (0, 2, "every input of a group must have the same shape"),
    ],
    ids=["axis1", "grouped"],
)
def test_qaic_allgather_uneven_raises(
    axis: int, group_size: int | None, match: str
) -> None:
    """Graph ops.allgather of inputs with different lengths where only equal
    ones are supported: along an axis other than 0, and within a group. It
    must raise rather than gather wrong data."""
    num_devices = int(os.environ.get("QAIC_DEVICE_COUNT", "2"))
    if accelerator_count() < num_devices:
        pytest.skip(f"requires >={num_devices} QAIC devices")
    if group_size and (num_devices <= group_size or num_devices % group_size):
        pytest.skip(f"{num_devices} devices don't split into groups")

    devs = [Accelerator(i) for i in range(num_devices)]
    dev_refs = [DeviceRef.from_device(d) for d in devs]
    shapes = [[4, 128] for _ in range(num_devices)]
    shapes[-1][axis] -= 1

    sig_bytes = 1024
    with Graph(
        "qaic_allgather_uneven_raises",
        input_types=[
            *(
                TensorType(DType.float16, shape, d)
                for shape, d in zip(shapes, dev_refs, strict=True)
            ),
            *(BufferType(DType.uint8, (sig_bytes,), d) for d in dev_refs),
        ],
    ) as graph:
        tensors = [value.tensor for value in graph.inputs[:num_devices]]
        signal_buffers = [value.buffer for value in graph.inputs[num_devices:]]
        graph.output(
            *ops.allgather(
                tensors, signal_buffers, axis=axis, group_size=group_size
            )
        )

    session = InferenceSession(devices=devs)
    model = session.load(graph)

    in_bufs = [
        Buffer.zeros(tuple(shape), dtype=DType.float16).to(d)
        for shape, d in zip(shapes, devs, strict=True)
    ]
    sig_bufs = [
        Buffer.zeros((sig_bytes,), dtype=DType.uint8).to(d) for d in devs
    ]
    for d in devs:
        d.synchronize()

    with pytest.raises(Exception, match=match):
        model.execute(*in_bufs, *sig_bufs)
