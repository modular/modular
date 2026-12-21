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
"""Tests the in-forward checkpoint declaration of the Qwen3.5 state leaves."""

from __future__ import annotations

import pytest
from max.dtype import DType
from max.graph import Graph
from max.nn._graph_ops.state_space import kimi_delta
from max.nn.kv_cache import (
    CheckpointNone,
    CheckpointWritten,
    RecurrentStateRegion,
)
from max.pipelines.architectures.qwen3_5_modulev3 import state_cache
from max.pipelines.architectures.qwen3_5_modulev3.state_cache import (
    gated_delta_in_forward_checkpoints,
    linear_state_regions,
)


def _regions(
    in_forward: bool, ring_len: int = 0
) -> tuple[RecurrentStateRegion, ...]:
    return linear_state_regions(
        num_linear_layers=24,
        key_head_dim=128,
        num_key_heads=16,
        value_head_dim=128,
        num_value_heads=32,
        conv_kernel_dim=4,
        dtype=DType.bfloat16,
        num_devices=1,
        ring_len=ring_len,
        in_forward_checkpoints=in_forward,
    )


def test_the_state_is_written_at_a_chunk_and_the_conv_anywhere() -> None:
    conv, recurrent = _regions(True)
    assert conv.checkpoint == CheckpointWritten(granularity=1)
    # The engine stamps the state's rungs at multiples of the declared
    # granularity, so each must be a chunk end the bt16 chain writes.
    assert isinstance(recurrent.checkpoint, CheckpointWritten)
    assert (
        recurrent.checkpoint.granularity
        % kimi_delta.KDA_BT16_CHECKPOINT_GRANULARITY
        == 0
    )


def test_without_in_forward_checkpoints_the_leaves_keep_the_cut() -> None:
    for region in _regions(False):
        assert region.checkpoint == CheckpointNone()


def test_a_cache_with_a_verify_ring_writes_its_live_leaves() -> None:
    conv, recurrent, ring = _regions(True, ring_len=4)
    assert conv.checkpoint == CheckpointWritten(granularity=1)
    assert isinstance(recurrent.checkpoint, CheckpointWritten)
    assert ring.scratch


def _patch_sm100(
    monkeypatch: pytest.MonkeyPatch, sm100: bool, built: bool = True
) -> None:
    """Makes the gate and the kda predicates see an SM100 part or not, and
    a build that registers ``kda_chunk`` or not."""
    api = "cuda" if sm100 else "hip"
    for module in (state_cache, kimi_delta):
        monkeypatch.setattr(module, "accelerator_api", lambda: api)
        monkeypatch.setattr(module, "has_blackwell_tcgen05", lambda: sm100)
    monkeypatch.setattr(
        state_cache, "kda_chunk_supports_head_dims", lambda *_: sm100
    )
    monkeypatch.setattr(state_cache, "kda_chunk_is_built", lambda: built)


@pytest.mark.parametrize(
    (
        "chunked",
        "bt16",
        "speculative",
        "per_row_verify",
        "staged",
        "page_size",
        "want",
    ),
    [
        # SM100 with the chunk op: only the bt16 chain's bf16 pool writes,
        # and a verify's prompt rows take the same chain.
        (True, True, False, False, False, 256, True),
        (True, True, True, False, False, 256, True),
        (True, True, True, True, False, 256, False),
        (True, False, False, False, False, 256, False),
        # The token-serial recurrence writes at any pool dtype; its verify
        # rings write none.
        (False, False, False, False, False, 256, True),
        (False, False, True, False, False, 256, False),
        (False, False, False, False, True, 256, False),
        (False, False, False, False, False, 136, False),
    ],
)
def test_the_gate_follows_the_prompt_paths(
    monkeypatch: pytest.MonkeyPatch,
    chunked: bool,
    bt16: bool,
    speculative: bool,
    per_row_verify: bool,
    staged: bool,
    page_size: int,
    want: bool,
) -> None:
    _patch_sm100(monkeypatch, chunked)
    monkeypatch.setattr(
        state_cache, "kda_bt16_checkpoints_servable", lambda *_: bt16
    )
    got = gated_delta_in_forward_checkpoints(
        key_head_dim=128,
        value_head_dim=128,
        state_dtype=DType.bfloat16,
        page_size=page_size,
        staged=staged,
        speculative=speculative,
        per_row_verify=per_row_verify,
    )
    assert got is want


@pytest.mark.parametrize(
    ("state_dtype", "want"),
    [(DType.bfloat16, True), (DType.float32, False)],
)
def test_the_sm100_chunk_path_writes_only_a_bf16_pool(
    monkeypatch: pytest.MonkeyPatch, state_dtype: DType, want: bool
) -> None:
    _patch_sm100(monkeypatch, True)
    got = gated_delta_in_forward_checkpoints(
        key_head_dim=128,
        value_head_dim=128,
        state_dtype=state_dtype,
        page_size=256,
        staged=False,
        speculative=False,
    )
    assert got is want


@pytest.mark.parametrize(
    ("speculative", "want"), [(False, True), (True, False)]
)
def test_without_the_chunk_op_a_verify_keeps_the_cut(
    monkeypatch: pytest.MonkeyPatch, speculative: bool, want: bool
) -> None:
    """On SM100 in a build without the closed-source kernels the layer runs
    the token-serial recurrence, which writes a prefill's checkpoints but
    not a verify's."""
    _patch_sm100(monkeypatch, True, built=False)
    got = gated_delta_in_forward_checkpoints(
        key_head_dim=128,
        value_head_dim=128,
        state_dtype=DType.bfloat16,
        page_size=256,
        staged=False,
        speculative=speculative,
    )
    assert got is want


def test_the_build_check_agrees_with_a_graphs() -> None:
    """The cache asks before any graph exists and the layer asks its graph;
    the two must agree, or the cache declares checkpoints the layer can't
    write. Holds with or without the closed-source kernels."""
    built = kimi_delta.kda_chunk_is_built()
    with Graph("g"):
        assert kimi_delta.kda_chunk_is_registered() == built
