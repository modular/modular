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
"""Byte parity of the TP-sharded context projection against the replicated one.

``tensor_parallel_k3_dspark`` shards ``context_proj`` on its output and
:meth:`K3DSpark.project_context` all-gathers the slices back to whole rows.
No output element is reduced across devices, so the change is byte-exact
against the replicated path if and only if the GEMM a rank runs at
``hidden / tp`` output columns rounds every element the way the full-width
GEMM does -- a kernel-selection question, so it is checked at both the
production width (the GEMM alone, one device) and through the real module
on a two-device mesh.
"""

from __future__ import annotations

import numpy as np
import pytest
from _dspark_test_utils import set_dspark_weight, tiny_dspark_config
from max.driver import Accelerator
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache import MLAKVCacheParams
from max.pipelines.architectures.kimi_k3_modulev3.dspark.dspark import (
    K3DSpark,
    tensor_parallel_k3_dspark,
)
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.sharding import DeviceMesh, Sharded

# The production drafter's widths: 5 target taps into a 7168 hidden, and the
# TP8 slice of the context stream one rank computes.
_HIDDEN = 7168
_TAPS = 5
_TP = 8


def _bf16(draws: np.ndarray) -> Tensor:
    """Random fp32 draws rounded to bf16, as the module's weights sit."""
    bits = np.ascontiguousarray(draws, dtype=np.float32).view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + lsb
    rounded = (rounded & np.uint32(0xFFFF0000)).view(np.float32)
    return Tensor(rounded).cast(DType.bfloat16)


def _assert_byte_equal(got: np.ndarray, want: np.ndarray) -> None:
    """Fails with the measured drift when the two are not byte-identical."""
    if got.shape != want.shape:
        pytest.fail(f"shape drift: {got.shape} vs {want.shape}")
    if got.tobytes() == want.tobytes():
        return
    drift = np.abs(got.astype(np.float64) - want.astype(np.float64))
    pytest.fail(
        f"not byte-exact: max abs diff {drift.max()}, "
        f"{np.count_nonzero(drift)} of {drift.size} elements moved"
    )


@pytest.mark.compile_on_gpu(
    "the production-width matmul is outside the eager warm store's sweep"
)
@pytest.mark.parametrize("rows", [1, 4], ids=["b1", "b4"])
def test_context_proj_gemm_slice_parity(rows: int) -> None:
    """The production-width GEMM rounds its columns identically at both N.

    The full-width GEMM every rank runs on the replicated path against
    the ``hidden / tp`` one a rank runs sharded, compared over that
    slice's columns: the K reduction is the same, so any difference is
    the kernel picker changing the accumulation order between the two
    widths.
    """
    rng = np.random.default_rng(0)
    device = Accelerator(0)
    weight = _bf16(
        rng.standard_normal((_HIDDEN, _TAPS * _HIDDEN))
        / np.sqrt(_TAPS * _HIDDEN)
    ).to(device)
    taps = _bf16(
        rng.standard_normal((rows, _TAPS * _HIDDEN)) / np.sqrt(_TAPS * _HIDDEN)
    ).to(device)
    # bf16 widens to f32 exactly, so the f32 bytes carry the bf16 bytes.
    full = (taps @ weight.T).cast(DType.float32).to_numpy()
    shard = (taps @ weight[: _HIDDEN // _TP].T).cast(DType.float32).to_numpy()
    _assert_byte_equal(shard, full[:, : _HIDDEN // _TP])


@pytest.mark.compile_on_gpu(
    "the two-device allgather is outside the eager warm store's sweep"
)
def test_project_context_sharded_matches_replicated_tp2() -> None:
    """The real module's sharded projection gathers back the same bytes.

    Runs :meth:`K3DSpark.project_context` on a two-device mesh twice from
    one module -- the weight output-sharded (the sharded path) and the same
    weight left replicated (the replicated path) -- over the same
    taps, and requires byte-identical context streams.
    """
    config = tiny_dspark_config()
    devices = [Accelerator(i) for i in range(2)]
    mesh = DeviceMesh(tuple(devices), (2,), ("tp",))
    kv_params = MLAKVCacheParams(
        dtype=DType.bfloat16,
        head_dim=config.kv_lora_rank + config.qk_rope_head_dim,
        num_layers=config.num_hidden_layers,
        devices=[DeviceRef.from_device(device) for device in devices],
        page_size=128,
        num_q_heads=config.num_attention_heads,
    )
    rng = np.random.default_rng(1)
    width = config.num_context_features * config.hidden_size
    with default_device(mesh), default_dtype(DType.bfloat16):
        draft = K3DSpark(
            config,
            kv_params,
            # Only the rope table reads the length; the projection does
            # not, so any bound past the tiny fixture's rows serves.
            max_seq_len=64,
            mla_buffer_size=128,
        )
        set_dspark_weight(
            draft,
            "context_proj.weight",
            _bf16(rng.standard_normal((config.hidden_size, width)) * 0.02),
        )
        set_dspark_weight(
            draft,
            "context_norm.weight",
            _bf16(np.ones(config.hidden_size) * 0.5),
        )
        taps = _bf16(rng.standard_normal((3, width)) * 0.5).to(mesh)
        # The weight as the replicated path kept it: whole, on the mesh.
        replicated_weight = draft.context_proj.weight.to(mesh)

        tensor_parallel_k3_dspark(draft, mesh)
        # The byte compare below cannot tell the arms apart if the sharding
        # is missing (both would run the replicated GEMM), so pin the
        # sharding itself: the weight is output-sharded and each rank holds
        # half the rows of the whole weight.
        placements = draft.context_proj.weight.placements
        assert any(
            isinstance(placement, Sharded) and placement.axis == 0
            for placement in placements
        ), f"context_proj.weight is not output-sharded: {placements}"
        assert tuple(
            int(dim) for dim in draft.context_proj.weight.local_shards[0].shape
        ) == (config.hidden_size // 2, width)
        assert not any(
            isinstance(placement, Sharded)
            for placement in replicated_weight.placements
        ), "the reference arm's weight must be replicated"
        sharded = draft.project_context(taps).cast(DType.float32).to_numpy()

        draft.context_proj.weight = replicated_weight
        replicated = draft.project_context(taps).cast(DType.float32).to_numpy()

    _assert_byte_equal(sharded, replicated)
