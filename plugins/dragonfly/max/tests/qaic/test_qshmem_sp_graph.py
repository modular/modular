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
"""``distributed.dragonfly.collectives.setup``,
``distributed.dragonfly.sp.split``, ``distributed.dragonfly.sp.allgather`` and
``distributed.dragonfly.sp.reduce_scatter`` in compiled graphs on four devices.

The setup runs from a graph of its own first, as a model's one-off init graph
will, because it has to build the process's qshmem set before any collective.
A second graph splits a symbolic-length ``[S, H]`` input on every device and
allgathers it back, so the allgather's ``[S, H]`` output gets ``S`` from the
graph input alone and one compiled graph serves every ``S``. The reassembled
``[S, H]``, scaled by ``2**rank`` on each rank so that the ranks' shares
differ, then goes through a reduce-scatter and a second allgather, which must
give every rank the sum over the ranks. Each collective takes the previous
one's output, which fixes their order on every device.

Needs the qshmem runtime (``QAIC_ENABLE_QSHMEM`` and the vendor library).
"""

import numpy as np
import pytest
from dragonfly_collectives import EpRegions, collectives_setup_graph
from max.driver import Accelerator, Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, TensorValue, ops

_NUM_DEVICES = 4
_HIDDEN = 2816
_MAX_TOKENS_PER_RANK = 512


def _to_host(value: TensorValue) -> TensorValue:
    # Results reach the host inside the graph, as in test_gemma4_mxfp6.py.
    return value.to(DeviceRef.CPU())


def _roundtrip_graph(devices: list[DeviceRef]) -> Graph:
    input_types = [
        TensorType(DType.float16, ["S", _HIDDEN], device=device)
        for device in devices
    ]
    with Graph(
        "dragonfly_sp_roundtrip",
        input_types=input_types,
    ) as graph:
        outputs = []
        for rank, (value, device) in enumerate(
            zip(graph.inputs, devices, strict=True)
        ):
            x = value.tensor
            total_rows = x.shape[0]
            rows_per_rank = (total_rows + _NUM_DEVICES - 1) // _NUM_DEVICES
            params = {"rank_id": rank, "num_ranks": _NUM_DEVICES}
            x_sp, valid_rows = ops.custom(
                "distributed.dragonfly.sp.split",
                device=device,
                values=[x],
                out_types=[
                    TensorType(
                        DType.float16, [rows_per_rank, _HIDDEN], device=device
                    ),
                    TensorType(DType.uint32, [1], device=device),
                ],
                parameters=params,
            )
            (gathered,) = ops.custom(
                "distributed.dragonfly.sp.allgather",
                device=device,
                values=[x_sp.tensor],
                out_types=[
                    TensorType(
                        DType.float16, [total_rows, _HIDDEN], device=device
                    )
                ],
                parameters=params,
            )
            (summed_sp,) = ops.custom(
                "distributed.dragonfly.sp.reduce_scatter",
                device=device,
                values=[gathered.tensor * float(2**rank)],
                out_types=[
                    TensorType(
                        DType.float16, [rows_per_rank, _HIDDEN], device=device
                    )
                ],
                parameters=params,
            )
            (summed,) = ops.custom(
                "distributed.dragonfly.sp.allgather",
                device=device,
                values=[summed_sp.tensor],
                out_types=[
                    TensorType(
                        DType.float16, [total_rows, _HIDDEN], device=device
                    )
                ],
                parameters=params,
            )
            outputs += [
                _to_host(gathered.tensor),
                _to_host(valid_rows.tensor),
                _to_host(summed_sp.tensor),
                _to_host(summed.tensor),
            ]
        graph.output(*outputs)
    return graph


def _pattern(total_rows: int) -> np.ndarray:
    """The row index split over columns 0 and 1, a period-7 ramp elsewhere.

    Every value is at most 128, so the reduce-scatter's sums of up to
    ``15 * x`` are integers below 2048 and exact in fp16: the expected sum
    does not depend on how the reduction orders or rounds.
    """
    t = np.arange(total_rows)
    h = np.arange(_HIDDEN)[None, :]
    x = ((t[:, None] + h) % 7 + 1).astype(np.float16)
    x[:, 0] = t % 128 + 1
    x[:, 1] = t // 128 + 1
    return x


def test_sp_split_allgather_graph() -> None:
    if accelerator_count() < _NUM_DEVICES:
        pytest.fail(f"requires {_NUM_DEVICES} QAIC devices", pytrace=False)

    devices = [DeviceRef.GPU(id=i) for i in range(_NUM_DEVICES)]
    accels = [Accelerator(id=i) for i in range(_NUM_DEVICES)]
    session = InferenceSession(devices=accels)
    init_model = session.compile(
        collectives_setup_graph(
            devices, EpRegions(_HIDDEN, 8, 128, _MAX_TOKENS_PER_RANK)
        )
    )
    roundtrip_model = session.compile(_roundtrip_graph(devices))
    print("both graphs compiled")

    placement = [
        Buffer.from_numpy(np.full(1, -1, dtype=np.int32)).to(accel)
        for accel in accels
    ]
    ranks = session.init(init_model).execute(*placement)
    assert [int(rank.to_numpy()[0]) for rank in ranks] == list(
        range(_NUM_DEVICES)
    )

    roundtrip = session.init(roundtrip_model)
    for total_rows in (1, 5, _NUM_DEVICES * _MAX_TOKENS_PER_RANK):
        x = _pattern(total_rows)
        inputs = [Buffer.from_numpy(x).to(accel) for accel in accels]
        for accel in accels:
            accel.synchronize()
        results = roundtrip.execute(*inputs)
        rows_per_rank = -(-total_rows // _NUM_DEVICES)
        # Rank r contributes x * 2**r.
        total = x * np.float16(2**_NUM_DEVICES - 1)
        for rank in range(_NUM_DEVICES):
            gathered, valid_rows, summed_sp, summed = (
                result.to_numpy() for result in results[4 * rank : 4 * rank + 4]
            )
            np.testing.assert_array_equal(gathered, x)
            valid = int(valid_rows[0])
            expected = min(
                rows_per_rank, max(0, total_rows - rank * rows_per_rank)
            )
            assert valid == expected, (total_rows, rank, valid)
            want_sp = np.zeros((rows_per_rank, _HIDDEN), dtype=np.float16)
            start = rank * rows_per_rank
            want_sp[:valid] = total[start : start + valid]
            np.testing.assert_array_equal(summed_sp, want_sp)
            np.testing.assert_array_equal(summed, total)
        print(
            f"S={total_rows}: every rank reassembled [S, H] and its sum"
            " bit-exactly"
        )
