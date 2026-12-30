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
"""``MAX_DSV41_FUSED_EP_COMBINE`` selects the fused W4A8 combine send.

The flag is off by default: the routed experts keep the unfused chain (both
grouped matmuls, then ``ep.combine``). With ``1`` the layer's own predicate
still has to accept the geometry, and only then does
:meth:`RoutedExperts.ep_forward` hand the FFN and the combine's send to one
launch (``mega_ffn.w4a8_ep_combine_send``) and follow it with
``combine_finish`` alone.

This is a branch-selection test, not a numerical one: it pins which entry
point ``ep_forward`` reaches, and runs the real weight stacking the fused
launch reads (the sigma-permuted gate/up pair, the interleaved scale tiles,
the down projection's stacked weights) so that a missing import or a wrong
shard layout fails here instead of at serve time. The fused kernel's own
numbers are the 4-rank GPU gate's, in
``Kernels/test/gpu/linalg/test_mega_ffn_dsv41_ep_send.mojo``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn.ep import EPBuffers, Grouped, Route
from max.nn.ep_config import EPConfig
from max.pipelines.architectures.deepseekV41.layers.moe import (
    RoutedExperts,
    fused_ep_combine_enabled,
)
from max.pipelines.architectures.deepseekV41.model_config import (
    RoutedExpertFormat,
)
from max.tensor import Tensor, default_device
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    Replicated,
    Sharded,
)

_MOE = "max.pipelines.architectures.deepseekV41.layers.moe"

_DEVICES = 4
"""EP4: the width the 4-GPU gate runs at."""

_HIDDEN = 5120
_MOE_DIM = 2304
"""The DSV4.1 Flash expert geometry the fused launch is built for."""

_EXPERTS = 4
_TOPK = 6
_TOKENS = 12
"""Rows a rank, so the batch is 4 * 12 rows over the 4-rank mesh."""


def _mesh() -> DeviceMesh:
    return DeviceMesh((CPU(),) * _DEVICES, (_DEVICES,), ("ep",))


def _ep_config(**overrides: object) -> EPConfig:
    """The EP config the pipeline builds for MXFP4 (W4A8) DSV4.1 experts."""
    fields: dict[str, object] = dict(
        dispatch_dtype=RoutedExpertFormat.MXFP4.dispatch_dtype,
        dispatch_quant_config=RoutedExpertFormat.MXFP4.dispatch_quant_config(1),
        combine_dtype=DType.bfloat16,
        hidden_size=_HIDDEN,
        top_k=_TOPK,
        n_experts=_EXPERTS,
        max_tokens_per_rank=4096,
        n_gpus_per_node=_DEVICES,
        n_nodes=1,
        moe_dim=_MOE_DIM,
        fused_shared_expert=False,
        use_allreduce=False,
    )
    fields.update(overrides)
    return EPConfig(**fields)  # type: ignore[arg-type]


def _experts(
    mesh: DeviceMesh,
    config: EPConfig,
    *,
    format: RoutedExpertFormat = RoutedExpertFormat.MXFP4,
    hidden_dim: int = _HIDDEN,
    moe_dim: int = _MOE_DIM,
    swiglu_limit: float | None = 10.0,
) -> RoutedExperts:
    return RoutedExperts(
        hidden_dim,
        moe_dim,
        _EXPERTS,
        mesh=mesh,
        swiglu_limit=swiglu_limit,
        ep_config=config,
        expert_format=format,
    )


@contextmanager
def _flag(value: str | None) -> Iterator[None]:
    """Sets ``MAX_DSV41_FUSED_EP_COMBINE`` for one test, then restores it."""
    name = "MAX_DSV41_FUSED_EP_COMBINE"
    saved = os.environ.pop(name, None)
    if value is not None:
        os.environ[name] = value
    try:
        yield
    finally:
        os.environ.pop(name, None)
        if saved is not None:
            os.environ[name] = saved


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, False), ("0", False), ("", False), ("true", False), ("1", True)],
)
def test_flag_reads_only_one(value: str | None, expected: bool) -> None:
    """Only ``1`` asks for the fusion; unset and every other value keep it."""
    with _flag(value):
        assert fused_ep_combine_enabled() is expected


def test_the_predicate_accepts_the_dsv41_w4a8_form() -> None:
    """The W4A8 Flash geometry with a plain point-to-point exchange fuses."""
    mesh = _mesh()
    config = _ep_config()
    with F.lazy(), default_device(mesh):
        experts = _experts(mesh, config)
    assert experts._fuses_ep_combine(config)


@pytest.mark.parametrize(
    ("kwargs", "config_overrides"),
    [
        ({"format": RoutedExpertFormat.NVFP4}, {}),
        ({"hidden_dim": 4096}, {}),
        ({"moe_dim": 2048}, {}),
        ({"swiglu_limit": None}, {}),
        ({"swiglu_limit": 7.0}, {}),
        ({}, {"use_allreduce": True}),
        ({}, {"fused_shared_expert": True}),
    ],
)
def test_the_predicate_refuses_every_other_form(
    kwargs: dict[str, object], config_overrides: dict[str, object]
) -> None:
    """Anything but the exact fused form keeps the unfused chain.

    Each case is one axis of the predicate: the expert format (the launch is
    W4A8 only), the two expert widths (the only geometry ``mega_ffn_dsv41``
    is built for), the SwiGLU clamp the kernel fuses, and the two exchange
    modes that put another op where the send would go.
    """
    mesh = _mesh()
    config = _ep_config(**config_overrides)
    with F.lazy(), default_device(mesh):
        experts = _experts(mesh, config, **kwargs)  # type: ignore[arg-type]
    assert not experts._fuses_ep_combine(config)


def test_fused_weights_stack_per_rank() -> None:
    """The stacking the fused launch reads: four shards, the kernel layouts.

    Gate/up is the sigma-permuted pair with its scale tile interleaved, down
    is the checkpoint's stack, and each is sharded by expert over the mesh --
    one shard a rank, in the shape one expert's weights contribute.
    """
    mesh = _mesh()
    config = _ep_config()
    with F.lazy(), default_device(mesh):
        experts = _experts(mesh, config)
        gate_up, gate_up_scales, down, down_scales = (
            experts._fused_expert_weights()
        )

    per_rank = _EXPERTS // _DEVICES
    for stacked in (gate_up, gate_up_scales, down, down_scales):
        shards = list(stacked.local_shards)
        assert len(shards) == _DEVICES
        # Each shard holds its own rank's experts, so the leading dim is
        # ``per_rank`` and the width the kernel reads follows it.
        assert int(shards[0].shape[0]) == per_rank
    # Packed E2M1 weights: two values a byte, so the hidden width halves.
    assert gate_up.dtype == DType.uint8
    assert int(list(gate_up.local_shards)[0].shape[-1]) == _HIDDEN // 2
    assert down.dtype == DType.uint8
    assert int(list(down.local_shards)[0].shape[-1]) == _MOE_DIM // 2


def _ep_buffers(config: EPConfig, mesh: DeviceMesh) -> EPBuffers:
    """A shape-correct exchange, enough for a call that never reads through it.

    The fused branch the tests here reach only forwards these into the two
    entry points they patch; the staging they would need (NVSHMEM tables,
    a real ``ep_init``) is the GPU gate's.
    """
    counters = Tensor.from_shard_values(
        [
            Tensor.zeros(
                [config.num_moe_layers + 64], dtype=DType.int32, device=d
            )
            for d in mesh.devices
        ],
        DeviceMapping(mesh, (Sharded(axis=0),)),
    )
    table = Tensor.zeros([_DEVICES], dtype=DType.uint64, device=CPU())
    tables = MagicMock()
    tables.send = tables.recv = tables.count = table
    return EPBuffers(counters=counters, dispatch=tables, combine=tables)


def _grouped(mesh: DeviceMesh) -> Grouped:
    """A dispatch's results, in the layouts ``ep_forward`` reads.

    ``ep_forward`` shards the per-rank results over ``grouped.tokens``'
    mapping, so these are sharded on rows like a real dispatch's.
    """
    rows = _DEVICES * _TOKENS
    sharded = DeviceMapping(mesh, (Sharded(axis=0),))

    def zeros(shape: list[int], dtype: DType) -> Tensor:
        return Tensor.zeros(shape, dtype=dtype, device=sharded)

    return Grouped(
        tokens=zeros([rows, _HIDDEN], DType.float8_e4m3fn),
        expert_start=zeros([_DEVICES, _EXPERTS], DType.uint32),
        expert_ids=zeros([_DEVICES, _EXPERTS], DType.int32),
        # The grouped matmul bounds are the one field every device reads
        # whole, so a dispatch replicates it.
        bounds=Tensor.zeros(
            [_DEVICES, 2],
            dtype=DType.uint32,
            device=DeviceMapping(mesh, (Replicated(),)),
        ),
        scales=zeros([rows, _HIDDEN // 32], DType.float8_e4m3fn),
        scales_offset=zeros([_DEVICES, _EXPERTS], DType.uint32),
    )


def _forward_inputs(
    config: EPConfig, mesh: DeviceMesh
) -> tuple[Tensor, Tensor, Tensor, Tensor, EPBuffers, Grouped]:
    """Returns ``ep_forward``'s arguments and the dispatch result it reads."""
    rows = _DEVICES * _TOKENS
    x = Tensor.zeros([rows, _HIDDEN], dtype=DType.bfloat16, device=mesh)
    ids = Tensor.zeros([rows, _TOPK], dtype=DType.int32, device=mesh)
    weights = Tensor.zeros([rows, _TOPK], dtype=DType.float32, device=mesh)
    total_rows = Tensor(72, dtype=DType.int64, device=CPU())
    ep = _ep_buffers(config, mesh)
    return x, ids, weights, total_rows, ep, _grouped(mesh)


def test_flag_on_fuses_the_send_and_only_waits_after() -> None:
    """``=1`` on the W4A8 form: one FFN launch, then ``combine_finish``.

    ``ep.combine`` must not run at all -- the fused launch is the only writer
    of the combine's receive buffers, so a combine that ran would send every
    row twice.
    """
    mesh = _mesh()
    config = _ep_config()
    with F.lazy(), default_device(mesh):
        experts = _experts(mesh, config)
        x, ids, weights, total_rows, ep, grouped = _forward_inputs(config, mesh)

        with (
            _flag("1"),
            patch(
                f"{_MOE}.dispatch",
                return_value=(grouped, Route(src_info=grouped.expert_ids)),
            ),
            patch(
                f"{_MOE}.EPDispatchPayload.from_grouped",
                return_value=MagicMock(),
            ),
            patch(
                f"{_MOE}.combine",
                side_effect=AssertionError("the fused path must not combine"),
            ),
            patch(
                f"{_MOE}.combine_finish",
                return_value=x,
            ) as finish,
            patch(f"{_MOE}.mega_ffn_w4a8_combine_send") as send,
        ):
            experts.ep_forward(x, ids, weights, ep, total_rows)

    send.assert_called_once()
    sent = send.call_args
    assert sent.args[0] is config
    assert sent.kwargs["rows"] is grouped.tokens
    assert sent.kwargs["a_scales"] is grouped.scales
    assert sent.kwargs["a_scale_offsets"] is grouped.scales_offset
    assert sent.kwargs["expert_start"] is grouped.expert_start
    assert sent.kwargs["expert_ids"] is grouped.expert_ids
    # The launch variant's numerator is a uint32 scalar the host computes
    # from 72 total rows at top-k 6 over 4 ranks.
    assert sent.kwargs["estimated_total_m"].dtype == DType.uint32
    assert sent.kwargs["num_active_experts"].dtype == DType.uint32
    assert sent.kwargs["activation"].limit == 10.0
    finish.assert_called_once()


def test_flag_off_keeps_the_grouped_matmuls_and_the_combine() -> None:
    """Unset: ``ep_forward`` never reaches the fused entry point."""
    mesh = _mesh()
    config = _ep_config()
    with F.lazy(), default_device(mesh):
        experts = _experts(mesh, config)
        x, ids, weights, total_rows, ep, grouped = _forward_inputs(config, mesh)
        payload = MagicMock()
        payload.expert_start = [grouped.expert_start] * _DEVICES
        payload.expert_ids = [grouped.expert_ids] * _DEVICES
        payload.scales_offset = [grouped.scales_offset] * _DEVICES
        payload.usage_stats = None

        with (
            _flag(None),
            patch(
                f"{_MOE}.dispatch",
                return_value=(grouped, Route(src_info=grouped.expert_ids)),
            ),
            patch(
                f"{_MOE}.EPDispatchPayload.from_grouped",
                return_value=payload,
            ),
            patch.object(
                RoutedExperts,
                "dispatched",
                return_value=Tensor.zeros(
                    [_TOKENS, _HIDDEN], dtype=DType.bfloat16, device=CPU()
                ),
            ) as dispatched,
            patch(
                f"{_MOE}.combine",
                return_value=x,
            ) as combined,
            patch(
                f"{_MOE}.combine_finish",
                side_effect=AssertionError(
                    "the unfused path runs combine, not combine_finish"
                ),
            ),
            patch(
                f"{_MOE}.mega_ffn_w4a8_combine_send",
                side_effect=AssertionError(
                    "the flag is off: nothing may reach the fused launch"
                ),
            ),
        ):
            experts.ep_forward(x, ids, weights, ep, total_rows)

    # One grouped-matmul chain a rank, then the sending combine.
    assert dispatched.call_count == _DEVICES
    assert [call.args[0] for call in dispatched.call_args_list] == list(
        range(_DEVICES)
    )
    combined.assert_called_once()


def test_flag_on_but_other_form_stays_unfused() -> None:
    """``=1`` alone is not enough: a form the kernel cannot serve keeps the chain.

    The fused launch is the only writer of its output, so serving a geometry
    it was not built for would not be a slower launch but a wrong one.
    """
    mesh = _mesh()
    config = _ep_config()
    with F.lazy(), default_device(mesh):
        experts = _experts(mesh, config, moe_dim=2048)
        x, ids, weights, total_rows, ep, grouped = _forward_inputs(config, mesh)
        payload = MagicMock()
        payload.expert_start = [grouped.expert_start] * _DEVICES
        payload.expert_ids = [grouped.expert_ids] * _DEVICES
        payload.scales_offset = [grouped.scales_offset] * _DEVICES
        payload.usage_stats = None

        with (
            _flag("1"),
            patch(
                f"{_MOE}.dispatch",
                return_value=(grouped, Route(src_info=grouped.expert_ids)),
            ),
            patch(
                f"{_MOE}.EPDispatchPayload.from_grouped",
                return_value=payload,
            ),
            patch.object(
                RoutedExperts,
                "dispatched",
                return_value=Tensor.zeros(
                    [_TOKENS, _HIDDEN], dtype=DType.bfloat16, device=CPU()
                ),
            ),
            patch(
                f"{_MOE}.combine",
                return_value=x,
            ) as combined,
            patch(
                f"{_MOE}.mega_ffn_w4a8_combine_send",
                side_effect=AssertionError("this geometry must not fuse"),
            ),
        ):
            experts.ep_forward(x, ids, weights, ep, total_rows)

    combined.assert_called_once()
