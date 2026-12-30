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
"""Experimental-sharding collectives on a *simulated* QAIC mesh.

A simulated mesh repeats one physical ``Accelerator(0)`` across every mesh
slot (``DeviceMesh.is_simulated``), so the distributed-tensor realization
takes the device-agnostic graph-op path (``add`` / ``concat`` / ``split`` /
``slice`` / ``transfer_to``) instead of hardware collectives. This is the
``max.tensor.sharding`` analogue of the monorepo ``tests_simulated_gpu``
suite, exercising the v3 models-API sharding stack on QAIC with no
multi-device requirement.

fp32 is used throughout: the generic elementwise/data-movement ops these
collectives lower to run in fp32 on QAIC (see ``test_graph_e2e_basic.py``);
the fp16/bf16-only restriction is specific to the QCCL collectives and HMX
matmul, which the simulated path does not touch.

Primitive coverage on the NPU (see ``test_sharding_primitives_dragonfly.py``):

  - ``add`` / ``slice_tensor`` / ``transfer`` — work; so **allreduce** and
    **Replicated scatter** work, which is the dominant tensor-parallel path.
  - ``concat`` — fails to compile, so **allgather** (Sharded -> Replicated) is
    blocked. The root cause is integration, not the kernel: the eager
    realization builds its graphs without the dragonfly custom-kernel library, so
    ``ops.concat`` resolves to the generic GPU kernel (unsupported on the NPU)
    rather than the registered dragonfly ``mo.concat``. Verified independent of
    dtype (fp16 and fp32 both fail) in the primitives probe.
  - ``split`` — a dragonfly ``mo.split`` overlay now exists and runs on the NPU
    (verified in ``test_ops.py::test_qaic_split``), but like ``mo.concat`` it is
    only reached via ``custom_extensions``; the eager realization does not load
    it, so ``ops.split`` still resolves to the generic GPU kernel and hangs the
    NPU at submit (``QS_ERROR``); blocks **scatter-to-Sharded** and
    **reduce_scatter**. ``slice_tensor`` lowers and runs, but the static-dim
    path in ``_even_split_along_axis`` uses ``ops.split`` and cannot be
    device-gated from the monorepo (QAIC reports as a ``gpu`` DeviceKind).

The blocked cases are kept as skipped tests so they double as ready-made
regression coverage once the eager realization loads the dragonfly kernel library
(the dragonfly ``mo.concat`` and ``mo.split`` overlays both already exist).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from max.driver import Accelerator
from max.functional import (
    allgather,
    allreduce_sum,
    reduce_scatter,
    transfer_to,
)
from max.tensor import Tensor
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    Partial,
    Placement,
    Replicated,
    Sharded,
)

_DEV = Accelerator(0)

MESH_1D = DeviceMesh(devices=(_DEV,) * 4, mesh_shape=(4,), axis_names=("tp",))
MESH_2D = DeviceMesh(
    devices=(_DEV,) * 4, mesh_shape=(2, 2), axis_names=("dp", "tp")
)

# The eager realization builds its internal graphs (Graph("main")) without the
# dragonfly custom-kernel library, so the data-movement ops these collectives lower
# to resolve against the generic GPU kernels instead of the registered dragonfly
# ``mo.*`` overlays. Both the dragonfly ``mo.concat`` and ``mo.split`` overlays exist
# but are never reached: ``ops.concat`` falls to the generic kernel (fails to
# compile for the NPU) and ``ops.split`` falls to the generic kernel (hangs the
# NPU at submit, QS_ERROR). ``slice_tensor`` is the one data-movement op that
# lowers and runs. See realization_context.py (no custom_extensions on
# Graph("main")).
_SPLIT_HANGS = "dragonfly mo.split overlay exists (see test_ops.py::test_qaic_split) but the eager realization does not load the kernel library (HWB-308), so ops.split resolves to the generic GPU kernel and hangs the NPU at submit (QS_ERROR)"
_CONCAT_NOT_WIRED = "eager realization does not load the qaic kernel library, so ops.concat hits the generic GPU kernel (unsupported on NPU); dragonfly mo.concat exists but is unreached"


def _make_partial(
    data: np.ndarray[Any, Any],
    mesh: DeviceMesh,
    placements: tuple[Placement, ...],
) -> Tensor:
    """Builds a Partial tensor without split/concat: replicate, then relabel."""
    replicated = DeviceMapping(mesh, tuple(Replicated() for _ in placements))
    t = transfer_to(Tensor(data), replicated)
    return Tensor._from_shards(
        tuple(s.driver_tensor for s in t.local_shards),
        mesh,
        placements,
        data.shape,
    )


def _assert_all_shards(result: Tensor, expected: np.ndarray) -> None:
    """Every shard of a Replicated/Partial-resolved tensor equals expected."""
    actuals = [
        result.local_shards[i].to_numpy()
        for i in range(result.mesh.num_devices)
    ]
    for actual in actuals:
        np.testing.assert_allclose(actual, expected, rtol=1e-5)


# ── Replicated scatter (transfer only; no split/concat) ───────────────────


def test_scatter_replicated_1d() -> None:
    a = np.ones((2, 4), dtype=np.float32)
    result = transfer_to(Tensor(a), DeviceMapping(MESH_1D, (Replicated(),)))
    placements = result.placements
    assert placements == (Replicated(),)
    _assert_all_shards(result, a)


def test_scatter_replicated_2d() -> None:
    a = np.arange(8, dtype=np.float32).reshape(2, 4)
    result = transfer_to(
        Tensor(a), DeviceMapping(MESH_2D, (Replicated(), Replicated()))
    )
    placements = result.placements
    assert placements == (Replicated(), Replicated())
    _assert_all_shards(result, a)


# ── allreduce (Partial -> Replicated; add + transfer) ─────────────────────


def test_allreduce_1d() -> None:
    a = np.ones((4, 4), dtype=np.float32)
    t = _make_partial(a, MESH_1D, (Partial(),))
    result = allreduce_sum(t, mesh_axis=0)
    placements = result.placements
    assert placements == (Replicated(),)
    _assert_all_shards(result, a * 4)


def test_allreduce_2d_tp_axis() -> None:
    a = np.ones((2, 4), dtype=np.float32)
    t = _make_partial(a, MESH_2D, (Replicated(), Partial()))
    result = allreduce_sum(t, mesh_axis=1)
    placements = result.placements
    assert placements == (Replicated(), Replicated())
    _assert_all_shards(result, a * 2)


def test_allreduce_2d_dp_axis() -> None:
    a = np.ones((2, 4), dtype=np.float32)
    t = _make_partial(a, MESH_2D, (Partial(), Replicated()))
    result = allreduce_sum(t, mesh_axis=0)
    placements = result.placements
    assert placements == (Replicated(), Replicated())
    _assert_all_shards(result, a * 2)


def test_allreduce_2d_both_axes() -> None:
    a = np.ones((2, 4), dtype=np.float32)
    t = _make_partial(a, MESH_2D, (Partial(), Partial()))
    t = allreduce_sum(t, mesh_axis=0)
    t = allreduce_sum(t, mesh_axis=1)
    placements = t.placements
    assert placements == (Replicated(), Replicated())
    _assert_all_shards(t, a * 4)


def test_materialize_partial() -> None:
    """Partial -> single tensor: allreduce then read back (no split/concat)."""
    a = np.ones((4, 4), dtype=np.float32)
    t = _make_partial(a, MESH_1D, (Partial(),))
    result = t.materialize()
    assert not result.is_distributed
    np.testing.assert_allclose(result.to_numpy(), a * 4, rtol=1e-5)


# ── Blocked on NPU primitive gaps — kept as regression coverage ───────────


@pytest.mark.skip(reason=_SPLIT_HANGS)
def test_scatter_sharded_1d() -> None:
    a = np.arange(32, dtype=np.float32).reshape(8, 4)
    result = transfer_to(Tensor(a), DeviceMapping(MESH_1D, (Sharded(0),)))
    assert result.placements == (Sharded(0),)
    for i in range(4):
        np.testing.assert_allclose(
            result.local_shards[i].to_numpy(), a[i * 2 : i * 2 + 2], rtol=1e-5
        )


@pytest.mark.skip(reason=_CONCAT_NOT_WIRED)
def test_allgather_1d() -> None:
    a = np.arange(32, dtype=np.float32).reshape(8, 4)
    sharded = transfer_to(Tensor(a), DeviceMapping(MESH_1D, (Sharded(0),)))
    result = allgather(sharded, tensor_axis=0, mesh_axis=0)
    assert result.placements == (Replicated(),)
    _assert_all_shards(result, a)


@pytest.mark.skip(reason=_SPLIT_HANGS)
def test_reduce_scatter_1d() -> None:
    a = np.ones((8, 4), dtype=np.float32)
    t = _make_partial(a, MESH_1D, (Partial(),))
    result = reduce_scatter(t, scatter_axis=0, mesh_axis=0)
    assert result.placements == (Sharded(0),)
    for i in range(4):
        np.testing.assert_allclose(
            result.local_shards[i].to_numpy(),
            np.full((2, 4), 4.0, dtype=np.float32),
            rtol=1e-5,
        )


@pytest.mark.skip(reason=_SPLIT_HANGS)
def test_redistribute_replicated_to_sharded() -> None:
    a = np.arange(32, dtype=np.float32).reshape(8, 4)
    replicated = transfer_to(Tensor(a), DeviceMapping(MESH_1D, (Replicated(),)))
    result = transfer_to(replicated, DeviceMapping(MESH_1D, (Sharded(0),)))
    assert result.placements == (Sharded(0),)


@pytest.mark.skip(reason=_SPLIT_HANGS)
def test_redistribute_replicated_to_sharded_2d() -> None:
    """Replicated -> Sharded on both mesh axes: split along two tensor axes.

    MESH_2D is (dp=2, tp=2); (Sharded(0), Sharded(1)) shards tensor axis 0 over
    dp and tensor axis 1 over tp, so the (8, 4) input splits into four (4, 2)
    shards ordered row-major over the mesh.
    """
    a = np.arange(32, dtype=np.float32).reshape(8, 4)
    replicated = transfer_to(
        Tensor(a), DeviceMapping(MESH_2D, (Replicated(), Replicated()))
    )
    result = transfer_to(
        replicated, DeviceMapping(MESH_2D, (Sharded(0), Sharded(1)))
    )
    assert result.placements == (Sharded(0), Sharded(1))
    expected = [a[0:4, 0:2], a[0:4, 2:4], a[4:8, 0:2], a[4:8, 2:4]]
    for i, want in enumerate(expected):
        np.testing.assert_allclose(
            result.local_shards[i].to_numpy(), want, rtol=1e-5
        )
