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
"""``distributed.dragonfly.ep.dispatch`` and ``distributed.dragonfly.ep.combine`` in a compiled graph on
four devices.

``distributed.dragonfly.collectives.setup`` runs from a graph of its own first,
as a model's one-off init graph will. A second graph runs, on every device,
dispatch, a stand-in for the experts that adds each received row's global
expert id, combine, and the existing ``moe.combine`` with router weights. Its
inputs, which ``moe.create.indices``, a gather and
``distributed.dragonfly.sp.split`` produce in a model, come from numpy, so the
ops' operands, parameters and output shapes are checked against a host
reference. The token count is symbolic, so one compiled graph serves every
``S``.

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
_TOP_K = 8
_N_EXPERTS = 128
_LOCAL = _N_EXPERTS // _NUM_DEVICES
_MAX_TOKENS_PER_RANK = 512
_ROWS_PER_TOKEN = _NUM_DEVICES * min(_TOP_K, _LOCAL)
"""Rows of ``tokens`` per token of a rank: ``N * min(top_k, L)``."""


def _to_host(value: TensorValue) -> TensorValue:
    # Results reach the host inside the graph, as in test_gemma4_mxfp6.py.
    return value.to(DeviceRef.CPU())


def _moe_graph(devices: list[DeviceRef]) -> Graph:
    input_types = []
    for device in devices:
        input_types += [
            TensorType(DType.float16, ["P", _TOP_K, _HIDDEN], device=device),
            TensorType(DType.uint32, ["P", _TOP_K], device=device),
            TensorType(DType.uint32, [_N_EXPERTS + 1], device=device),
            TensorType(DType.uint32, [1], device=device),
            TensorType(DType.float16, ["P", _ROWS_PER_TOKEN], device=device),
            TensorType(DType.float16, ["P", _TOP_K], device=device),
        ]
    with Graph(
        "dragonfly_ep_moe",
        input_types=input_types,
    ) as graph:
        outputs = []
        for rank, device in enumerate(devices):
            perm, order, starts, valid, row_expert, weights = (
                value.tensor for value in graph.inputs[6 * rank : 6 * rank + 6]
            )
            rows = perm.shape[0]
            params = {
                "rank_id": rank,
                "num_ranks": _NUM_DEVICES,
                "top_k": _TOP_K,
                "n_experts": _N_EXPERTS,
                "max_tokens_per_rank": _MAX_TOKENS_PER_RANK,
            }
            slot_order = ops.reshape(order, [rows * _TOP_K])
            tokens, starts_local, _ = ops.custom(
                "distributed.dragonfly.ep.dispatch",
                device=device,
                values=[
                    ops.reshape(perm, [rows * _TOP_K, _HIDDEN]),
                    slot_order,
                    starts,
                    valid,
                ],
                out_types=[
                    TensorType(
                        DType.float16,
                        [rows * _ROWS_PER_TOKEN, _HIDDEN],
                        device=device,
                    ),
                    TensorType(DType.uint32, [_LOCAL + 1], device=device),
                    TensorType(DType.int32, [_LOCAL], device=device),
                ],
                parameters=params,
            )
            expert_out = tokens.tensor + ops.reshape(
                row_expert, [rows * _ROWS_PER_TOKEN, 1]
            )
            (slots_out,) = ops.custom(
                "distributed.dragonfly.ep.combine",
                device=device,
                values=[expert_out, slot_order],
                out_types=[
                    TensorType(
                        DType.float16, [rows, _TOP_K, _HIDDEN], device=device
                    )
                ],
                parameters=params,
            )
            (combined,) = ops.custom(
                "moe.combine",
                device=device,
                values=[slots_out.tensor, weights],
                out_types=[
                    TensorType(DType.float16, [rows, _HIDDEN], device=device)
                ],
            )
            outputs += [
                _to_host(tokens.tensor),
                _to_host(starts_local.tensor),
                _to_host(slots_out.tensor),
                _to_host(combined.tensor),
            ]
        graph.output(*outputs)
    return graph


class _Rank:
    """One rank's routed rows and the host copies the checks need."""

    def __init__(
        self, rank: int, total_rows: int, rng: np.random.Generator
    ) -> None:
        rows = -(-total_rows // _NUM_DEVICES)
        self.rows = rows
        self.valid = min(rows, max(0, total_rows - rank * rows))
        self.ids = np.concatenate(
            [rng.choice(_N_EXPERTS, _TOP_K, replace=False) for _ in range(rows)]
        )
        self.order = np.argsort(self.ids, kind="stable").astype(np.uint32)
        self.starts = np.zeros(_N_EXPERTS + 1, dtype=np.uint32)
        self.starts[1:] = np.cumsum(np.bincount(self.ids, minlength=_N_EXPERTS))
        t = np.arange(rows)[:, None]
        x = ((t + np.arange(_HIDDEN)[None, :]) % 7 + 1).astype(np.float16)
        x[:, 0] = np.arange(rows) + 1
        x[:, 1] = rank + 1
        x[self.valid :] = 0
        self.x = x
        self.perm = x[self.order // _TOP_K]
        self.weights = rng.uniform(0.1, 1.0, size=(rows, _TOP_K)).astype(
            np.float16
        )


def _received(rank: int, ranks: list[_Rank]) -> tuple[np.ndarray, np.ndarray]:
    """The rows routed to ``rank``'s experts, grouped by local expert, then
    source rank, in slot order; and their exclusive prefix per expert."""
    rows = []
    starts_local = [0]
    for e in range(_LOCAL):
        g = rank * _LOCAL + e
        for src in ranks:
            span = slice(int(src.starts[g]), int(src.starts[g + 1]))
            rows.append(src.perm[span][src.order[span] < src.valid * _TOP_K])
        starts_local.append(sum(len(r) for r in rows))
    return np.concatenate(rows), np.array(starts_local, dtype=np.uint32)


def _row_experts(rank: int, starts_local: np.ndarray, rows: int) -> np.ndarray:
    """Each ``tokens`` row's global expert id, zero past the received rows."""
    column = np.zeros(rows * _ROWS_PER_TOKEN, dtype=np.float16)
    for e in range(_LOCAL):
        column[starts_local[e] : starts_local[e + 1]] = rank * _LOCAL + e
    return column.reshape(rows, _ROWS_PER_TOKEN)


def test_ep_dispatch_combine_graph() -> None:
    if accelerator_count() < _NUM_DEVICES:
        pytest.fail(f"requires {_NUM_DEVICES} QAIC devices", pytrace=False)

    devices = [DeviceRef.GPU(id=i) for i in range(_NUM_DEVICES)]
    accels = [Accelerator(id=i) for i in range(_NUM_DEVICES)]
    session = InferenceSession(devices=accels)
    init_model = session.compile(
        collectives_setup_graph(
            devices,
            EpRegions(_HIDDEN, _TOP_K, _N_EXPERTS, _MAX_TOKENS_PER_RANK),
        )
    )
    moe_model = session.compile(_moe_graph(devices))
    print("both graphs compiled")

    placement = [
        Buffer.from_numpy(np.full(1, -1, dtype=np.int32)).to(accel)
        for accel in accels
    ]
    ranks = session.init(init_model).execute(*placement)
    assert [int(rank.to_numpy()[0]) for rank in ranks] == list(
        range(_NUM_DEVICES)
    )

    moe = session.init(moe_model)
    rng = np.random.default_rng(0)
    for total_rows in (1, 5, _NUM_DEVICES * _MAX_TOKENS_PER_RANK):
        data = [_Rank(rank, total_rows, rng) for rank in range(_NUM_DEVICES)]
        rows = data[0].rows
        buffers = []
        expected = []
        for rank, (d, accel) in enumerate(zip(data, accels, strict=True)):
            want_rows, want_starts = _received(rank, data)
            expected.append((want_rows, want_starts))
            for array in (
                d.perm.reshape(rows, _TOP_K, _HIDDEN),
                d.order.reshape(rows, _TOP_K),
                d.starts,
                np.array([d.valid], dtype=np.uint32),
                _row_experts(rank, want_starts, rows),
                d.weights,
            ):
                buffers.append(Buffer.from_numpy(np.ascontiguousarray(array)))
                buffers[-1] = buffers[-1].to(accel)
        for accel in accels:
            accel.synchronize()
        results = moe.execute(*buffers)

        for rank, d in enumerate(data):
            tokens, starts_local, slots_out, combined = (
                result.to_numpy() for result in results[4 * rank : 4 * rank + 4]
            )
            want_rows, want_starts = expected[rank]
            np.testing.assert_array_equal(starts_local, want_starts)
            np.testing.assert_array_equal(tokens[: len(want_rows)], want_rows)

            want_slots = d.x[:, None, :] + d.ids.reshape(rows, _TOP_K)[
                :, :, None
            ].astype(np.float16)
            want_slots[d.valid :] = 0
            np.testing.assert_array_equal(slots_out, want_slots)

            want_combined = np.einsum(
                "tk,tkh->th",
                d.weights.astype(np.float32),
                want_slots.astype(np.float32),
            ).astype(np.float16)
            np.testing.assert_allclose(
                combined.astype(np.float32),
                want_combined.astype(np.float32),
                rtol=2e-3,
                atol=1e-2,
            )
        print(
            f"S={total_rows}: every rank's dispatch, combine and weighted sum"
            " match the host"
        )
