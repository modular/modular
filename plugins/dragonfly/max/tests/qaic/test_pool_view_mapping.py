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
"""A pool view must map its own bytes, not the pool tail after it.

DynamicMemoryPlanningPass merges an execute's device intermediates into one
pool and hands every tensor a view at an offset. A view's descriptor extent
used to run from its offset to the pool's end, so the per-dispatch mapping
budget charged every argument the surviving pool tail, which capped prefill
chunk sizes for every dragonfly model.

The graph mirrors that shape: a concat along axis 1 of four matmul outputs
of distinct widths (dense custom-op outputs cannot be placed into strided
column bands, so the concat materializes as a real dispatch), with a large
matmul intermediate planned after the concat in the same pool, consuming
the concat's output so dataflow orders its region behind the concat's
views. The mapped extent of a view is pool geometry, not lifetime: the
concat's input and output views sit at the pool's low offsets and each one's
tail runs across the large tensor's region, so the sum of the tails exceeds
the per-core address window while the dispatch's real working set is a few
MiB.

At the default size the base runtime rejects the concat with the
``buildPerCoreDescriptors ... address window`` error; once views map at
their exact extent the values must match numpy.
"""

import os

import numpy as np
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops

_SMALL_ROWS = 1024
# Distinct band widths so no producer can write its output in place into
# the concat's column bands; every row width is a 128-byte multiple for the
# concat DMA.
_BAND_WIDTHS = (64, 128, 192, 256)
_CONCAT_WIDTH = sum(_BAND_WIDTHS)
# Byte size of the large intermediate whose pool region sits behind the
# concat's views. 1024 MiB over-subscribes the window at the concat (five
# ~1 GiB tails); a smaller value (e.g. 256) keeps the same graph below the
# budget for smoke runs.
_BIG_MIB = int(os.environ.get("DRAGONFLY_POOLVIEW_BIG_MIB", "1024"))
_BIG_COLS = _BIG_MIB * 512


def test_pool_view_maps_exact_extent() -> None:
    """A dispatch whose args share a pool must fit its real working set."""
    dev = Accelerator(0)
    device_ref = DeviceRef.from_device(dev)

    band_in_type = TensorType(
        dtype=DType.float16,
        shape=(_SMALL_ROWS, _BAND_WIDTHS[0]),
        device=device_ref,
    )
    w_big_type = TensorType(
        dtype=DType.float16,
        shape=(_CONCAT_WIDTH, _BIG_COLS),
        device=device_ref,
    )
    w_left_type = TensorType(
        dtype=DType.float16, shape=(64, _SMALL_ROWS), device=device_ref
    )

    rng = np.random.default_rng(0)
    w_big_np = (0.1 * rng.standard_normal((_CONCAT_WIDTH, _BIG_COLS))).astype(
        np.float16
    )
    w_left_np = (0.1 * rng.standard_normal((64, _SMALL_ROWS))).astype(
        np.float16
    )
    xs_np = [
        rng.standard_normal((_SMALL_ROWS, _BAND_WIDTHS[0])).astype(np.float16)
        for _ in _BAND_WIDTHS
    ]
    # Scale the weights so the matmul outputs stay O(1) in fp16.
    ws_np = [
        (0.1 * rng.standard_normal((_BAND_WIDTHS[0], w))).astype(np.float16)
        for w in _BAND_WIDTHS
    ]

    input_types = [w_big_type, w_left_type]
    input_types += [band_in_type] * len(_BAND_WIDTHS)
    input_types += [
        TensorType(
            dtype=DType.float16, shape=(_BAND_WIDTHS[0], w), device=device_ref
        )
        for w in _BAND_WIDTHS
    ]
    with Graph(
        "pool_view_mapping",
        input_types=input_types,
    ) as graph:
        w_big, w_left = graph.inputs[:2]
        xs = graph.inputs[2 : 2 + len(_BAND_WIDTHS)]
        ws = graph.inputs[2 + len(_BAND_WIDTHS) :]
        # The concat's inputs come first so the planner gives them the
        # pool's low offsets; distinct inputs and weights keep CSE apart.
        smalls = [ops.matmul(x_i, w_i) for x_i, w_i in zip(xs, ws, strict=True)]
        # A concat along axis 1: no producer can write its dense output
        # into a strided column band, so the concat is a real dispatch
        # over five pool-resident views. Its output is also a graph
        # output so the fuser cannot fold the concat into its consumer.
        concat_out = ops.concat(smalls, axis=1)
        # The large intermediate consumes the concat's output, so dataflow
        # orders it behind the concat and its inputs in any topological
        # order; its bytes then sit inside every one of the concat's mapped
        # extents, which run to the pool's end.
        big = ops.matmul(concat_out, w_big)
        out = ops.matmul(w_left, big)
        graph.output(out, concat_out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    arrays = [w_big_np, w_left_np, *xs_np, *ws_np]
    bufs = [Buffer.from_numpy(a).to(dev) for a in arrays]
    (result, concat_result) = model.execute(*bufs)

    # The matmuls accumulate in fp32 on device; compare against the float32
    # reference at fp16 output precision.
    parts_np = [
        (x_i.astype(np.float32) @ w.astype(np.float32)).astype(np.float16)
        for x_i, w in zip(xs_np, ws_np, strict=True)
    ]
    concat_np = np.concatenate(parts_np, axis=1)
    big_np = (
        concat_np.astype(np.float32) @ w_big_np.astype(np.float32)
    ).astype(np.float16)
    expected = (
        w_left_np.astype(np.float32) @ big_np.astype(np.float32)
    ).astype(np.float16)
    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=1e-2, atol=1e-2
    )
    np.testing.assert_allclose(
        concat_result.to_numpy(), concat_np, rtol=1e-2, atol=1e-2
    )
