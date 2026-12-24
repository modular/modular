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
"""A per-row verify reads each request's own prefix and folds only its rows.

Fixture A is a narrowed step the driver produces: four live rows at a
scheduled width of two, with merged draft counts ``[3, 2, 2, 1]`` and
accepted counts ``[2, 0, 1, 1]``. Fixture B is a full-width step in which
one row accepted nothing: counts ``[7, 7]`` and accepted ``[4, 0]``. ``K``
is seven throughout.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import max.driver as md
import numpy as np
import torch
from _tiny_config import TINY, model_config
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import BufferType, DeviceRef, Dim, TensorType
from max.nn import Module
from max.nn.kv_cache import (
    RecurrentLeafInputs,
    RecurrentStateInputsPerDevice,
    RecurrentStateParams,
)
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.architectures.nemotron_h_modulev3.model_config import (
    STATE_CACHE_KEY,
    NemotronHConfig,
)
from max.pipelines.architectures.nemotron_h_modulev3.nemotron_h import (
    NemotronH,
)
from max.pipelines.architectures.nemotron_h_modulev3.spec_adapters import (
    NemotronHBlockTarget,
)
from max.pipelines.architectures.nemotron_h_modulev3.state_rollback import (
    replay_plan,
    verify_window,
)
from max.pipelines.lib.output_tail import TapRecorder
from max.pipelines.speculative.draft_prefix import verify_rows
from max.tensor import Tensor, default_dtype
from max.tensor.compilation import CompiledCallable

_CPU = DeviceRef.CPU()
_K = 7
"""The draft bound, ``block_size - 1``."""
_LAYERS = ["mamba", "mlp", "mamba"]
"""A tiny stack with real conv and serial scan and no attention cache."""
_DIMS = TINY | dict(ssm_state_size=16)
"""The scan's smallest supported state width (16, 64, 128 or 256)."""

_A_LENGTHS = np.array([4, 3, 3, 2], dtype=np.uint32)
_A_DRAFTS = np.array([3, 2, 2, 1], dtype=np.int32)
_A_ACCEPTED = np.array([2, 0, 1, 1], dtype=np.uint32)
_B_LENGTHS = np.array([8, 8], dtype=np.uint32)
_B_DRAFTS = np.array([7, 7], dtype=np.int32)
_B_ACCEPTED = np.array([4, 0], dtype=np.uint32)


def _offsets(lengths: np.ndarray) -> np.ndarray:
    return np.cumsum([0, *lengths]).astype(np.uint32)


def _window_rows(offsets: np.ndarray, drafts: np.ndarray | None) -> np.ndarray:
    """The ``[batch * (K + 1)]`` rows each request's window reads.

    A per-row window fills its ``K + 1`` slot from the request's own prefix
    start, repeating its last row; the fixed window reads the last ``K + 1``
    rows and runs off a short request.
    """
    ends = offsets[1:].astype(np.int64)
    slots = np.arange(_K + 1)
    if drafts is None:
        rows = ends[:, None] - (_K + 1) + slots[None, :]
    else:
        starts = ends - drafts - 1
        rows = starts[:, None] + np.minimum(slots[None, :], drafts[:, None])
    assert rows.shape == (len(offsets) - 1, _K + 1)
    return rows.reshape(-1)


def _host_tail_rows(offsets: np.ndarray) -> np.ndarray:
    """The rows the flag-off ``VERIFY`` frame reads without per-row lengths.

    The last ``K + 1`` rows of each request, with no clamp: the merge appends
    ``K`` drafts to every request, so each has at least ``K + 1`` rows.
    """
    ends = offsets[1:].astype(np.int64)
    rows = ends[:, None] - (_K + 1) + np.arange(_K + 1)[None, :]
    return rows.reshape(-1)


def _config() -> NemotronHConfig:
    config = model_config(_LAYERS, _DIMS)
    config.taps = (TapSpec((-1,), rows=LogitRows.LAST),)
    return config


def _model(config: NemotronHConfig) -> NemotronH:
    with F.lazy(), default_dtype(DType.bfloat16):
        model = NemotronH(config)
        model.to(CPU())
    return model


def _regions(config: NemotronHConfig) -> tuple[Any, Any]:
    params = config.kv_params.child(STATE_CACHE_KEY, RecurrentStateParams)
    conv, ssm = params.regions
    assert conv.dtype == DType.bfloat16 and ssm.dtype == DType.float32
    return conv, ssm


def _state(
    conv_pool: Tensor, ssm_pool: Tensor, live_row_ids: Tensor
) -> RecurrentStateInputsPerDevice[Tensor, Tensor]:
    """One device's leaves: the conv pool, then the SSM pool."""
    return RecurrentStateInputsPerDevice(
        leaves=(
            RecurrentLeafInputs(pool=conv_pool, live_row_ids=live_row_ids),
            RecurrentLeafInputs(pool=ssm_pool, live_row_ids=live_row_ids),
        )
    )


def _bf16(array: np.ndarray) -> Tensor:
    return Tensor.from_dlpack(torch.from_numpy(array).to(torch.bfloat16))


def _state_arrays(
    config: NemotronHConfig, slots: int, batch: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seeded pools and one slot per (layer, request)."""
    conv, ssm = _regions(config)
    rng = np.random.default_rng(seed)
    rows = np.arange(slots, dtype=np.uint32).reshape(
        _LAYERS.count("mamba"), batch
    )
    return (
        rng.standard_normal((slots, *conv.row_shape)).astype(np.float32),
        rng.standard_normal((slots, *ssm.row_shape)).astype(np.float32),
        rows,
    )


def _state_input_types(
    config: NemotronHConfig, slots: int, batch: int
) -> tuple[BufferType, BufferType, TensorType]:
    conv, ssm = _regions(config)
    return (
        BufferType(conv.dtype, [slots, *conv.row_shape], _CPU),
        BufferType(ssm.dtype, [slots, *ssm.row_shape], _CPU),
        TensorType(DType.uint32, [_LAYERS.count("mamba"), batch], _CPU),
    )


class _Plan(Module[..., tuple[Tensor, Tensor, Tensor]]):
    """``verify_window`` and ``replay_plan`` over graph inputs."""

    def __init__(self, per_row: bool) -> None:
        self.per_row = per_row

    def forward(
        self,
        merged_offsets: Tensor,
        num_accepted: Tensor,
        verify_lengths: Tensor,
        verify_width: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        offsets = merged_offsets.__tensorvalue__()
        lengths = verify_lengths.__tensorvalue__()
        rows, window_offsets = verify_window(
            offsets, Dim(_K), _CPU, lengths if self.per_row else None
        )
        bounds = replay_plan(
            window_offsets,
            num_accepted.__tensorvalue__(),
            Dim(_K),
            _CPU,
            merged_offsets=offsets if self.per_row else None,
            verify_lengths=lengths if self.per_row else None,
            verify_width=verify_width.__tensorvalue__()
            if self.per_row
            else None,
        )
        return (
            Tensor.from_graph_value(rows),
            Tensor.from_graph_value(window_offsets),
            Tensor.from_graph_value(bounds),
        )


_PlanRun = CompiledCallable[
    [Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]
]


def _plan_run(per_row: bool, width: int) -> _PlanRun:
    """One compiled plan per signature; the per-row cases share it."""
    return _Plan(per_row).compile(
        TensorType(DType.uint32, ["merged_offsets_len"], _CPU),
        TensorType(DType.uint32, ["batch_size"], _CPU),
        TensorType(DType.int32, ["batch_size"], _CPU),
        TensorType(DType.int64, [width], _CPU),
    )


def _run_plan(
    run: _PlanRun,
    merged_offsets: np.ndarray,
    drafts: np.ndarray | None,
    accepted: np.ndarray,
    verify_width: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lengths = (
        np.zeros(len(accepted), dtype=np.int32)
        if drafts is None
        else drafts.astype(np.int32)
    )
    rows, offsets, bounds = run(
        Tensor.from_dlpack(merged_offsets),
        Tensor.from_dlpack(accepted),
        Tensor.from_dlpack(lengths),
        Tensor.from_dlpack(verify_width),
    )
    return (
        np.from_dlpack(rows),
        np.from_dlpack(offsets),
        np.from_dlpack(bounds).reshape(-1, 2),
    )


def test_per_row_replay_plan() -> None:
    """Each row keeps its own window and folds its accepted prefix.

    Guards per-row window rows and fold counts diverging from each row's
    own length and accepted count: every shape check passes while it is
    present, and neither operation has an op-level test.
    """
    per_row_run = _plan_run(per_row=True, width=_K)
    # Fixture A: one row is longer than the scheduled width and the rows'
    # lengths differ, so neither the bound nor the width is the row's own.
    a_offsets = _offsets(_A_LENGTHS)
    rows, window, bounds = _run_plan(
        per_row_run,
        a_offsets,
        _A_DRAFTS,
        _A_ACCEPTED,
        np.arange(_K, dtype=np.int64),
    )
    np.testing.assert_array_equal(rows, _window_rows(a_offsets, _A_DRAFTS))
    np.testing.assert_array_equal(
        window, np.arange(0, (_K + 1) * (len(_A_DRAFTS) + 1), _K + 1)
    )
    np.testing.assert_array_equal(bounds[:, 1] - bounds[:, 0], [3, 1, 2, 2])

    # Fixture B: the zero-accept row folds its anchor only, and no count
    # wraps past the slot.
    b_offsets = _offsets(_B_LENGTHS)
    rows, window, bounds = _run_plan(
        per_row_run,
        b_offsets,
        _B_DRAFTS,
        _B_ACCEPTED,
        np.arange(_K, dtype=np.int64),
    )
    np.testing.assert_array_equal(rows, _window_rows(b_offsets, _B_DRAFTS))
    np.testing.assert_array_equal(bounds[:, 1] - bounds[:, 0], [5, 1])

    # A per-row context step: the slot stays K + 1 and the fold is empty.
    merged = np.array([0, 5, 9, 10], dtype=np.uint32)
    rows, window, bounds = _run_plan(
        _plan_run(per_row=True, width=0),
        merged,
        None,
        np.zeros(3, dtype=np.uint32),
        np.zeros(0, dtype=np.int64),
    )
    np.testing.assert_array_equal(
        rows, _window_rows(merged, np.zeros(3, dtype=np.int32))
    )
    np.testing.assert_array_equal(
        window, np.arange(0, (_K + 1) * 4, _K + 1, dtype=np.int64)
    )
    np.testing.assert_array_equal(bounds[:, 1] - bounds[:, 0], 0)

    # The off arm: the fixed tail window runs off a short row, and the
    # counts keep today's uniform-K rule.
    rows, window, bounds = _run_plan(
        _plan_run(per_row=False, width=_K),
        a_offsets,
        None,
        _A_ACCEPTED,
        np.arange(_K, dtype=np.int64),
    )
    np.testing.assert_array_equal(rows, _window_rows(a_offsets, None))
    np.testing.assert_array_equal(bounds[:, 1] - bounds[:, 0], [3, 1, 2, 2])


def _float(t: Tensor) -> np.ndarray:
    """A run output or input as float32 numpy, for bf16 leaves too."""
    return torch.from_dlpack(t).float().numpy()


class _VerifyMode(Module[..., tuple[Tensor, Tensor]]):
    """The model's verify over the given batch, plus its all-row logits."""

    def __init__(self, model: NemotronH, per_row: bool) -> None:
        self.model = model
        self.per_row = per_row

    def forward(
        self,
        tokens: Tensor,
        return_n_logits: Tensor,
        input_row_offsets: Tensor,
        conv_pool: Tensor,
        ssm_pool: Tensor,
        live_row_ids: Tensor,
        capture_rows: Tensor,
        update_state: Tensor,
        verify_width: Tensor,
        verify_lengths: Tensor,
    ) -> tuple[Tensor, Tensor]:
        outputs, _, _ = self.model.verify(
            tokens=tokens,
            logit_rows=verify_rows(
                input_row_offsets,
                return_n_logits,
                lengths=verify_lengths if self.per_row else None,
            ),
            input_row_offsets=input_row_offsets,
            kv_collection=cast(Any, None),
            state=_state(conv_pool, ssm_pool, live_row_ids),
            capture_rows=capture_rows,
            update_state=update_state,
            verify_width=verify_width,
        )
        h, _ = self.model.backbone(
            tokens,
            cast(Any, None),
            _state(conv_pool, ssm_pool, live_row_ids),
            input_row_offsets,
            TapRecorder(()),
            None,
            update_state,
        )
        assert outputs.logits is not None
        return outputs.logits, self.model.logits_head()(h)


def _verify_types(config: NemotronHConfig, slots: int, batch: int) -> list[Any]:
    conv, ssm, rows = _state_input_types(config, slots, batch)
    return [
        TensorType(DType.int64, ["merged_seq_len"], _CPU),
        TensorType(DType.int64, [1], _CPU),
        TensorType(DType.uint32, ["batch_plus_one"], _CPU),
        conv,
        ssm,
        rows,
        TensorType(DType.int64, ["captured"], _CPU),
        TensorType(DType.bool, ["batch_size"], _CPU),
        TensorType(DType.int64, [_K], _CPU),
        TensorType(DType.int32, ["batch_size"], _CPU),
    ]


def _run_verify(
    lengths: np.ndarray, drafts: np.ndarray, per_row: bool
) -> tuple[np.ndarray, np.ndarray]:
    """The tiny model's verify and its logits at every merged row."""
    config = _config()
    batch = len(drafts)
    total = int(lengths.sum())
    slots = _LAYERS.count("mamba") * batch
    conv, ssm, rows = _state_arrays(config, slots, batch, seed=7)
    run = _VerifyMode(_model(config), per_row).compile(
        *_verify_types(config, slots, batch)
    )
    verify_logits, all_logits = run(
        Tensor.from_dlpack(np.arange(total, dtype=np.int64)),
        Tensor.from_dlpack(np.array([_K + 1], dtype=np.int64)),
        Tensor.from_dlpack(_offsets(lengths)),
        _bf16(conv),
        Tensor.from_dlpack(ssm),
        Tensor.from_dlpack(rows),
        Tensor.from_dlpack(np.arange(total, dtype=np.int64)),
        Tensor.from_dlpack(np.zeros(batch, dtype=np.bool_)),
        Tensor.from_dlpack(np.arange(_K, dtype=np.int64)),
        Tensor.from_dlpack(drafts),
    )
    return _float(verify_logits), _float(all_logits)


def test_per_row_verify_logits_read_each_rows_prefix() -> None:
    """Each slot reads the model's logits at that request's own position.

    Guards the per-row gather reading the fixed ``K + 1`` tail instead of
    each row's own prefix: the gather op's own coverage and every shape
    check pass, and only the value equality catches it.

    Fixture A's rows are uneven and one is longer than the scheduled width,
    so the fixed window of the last ``K + 1`` rows would read the next
    request's rows.
    """
    offsets = _offsets(_A_LENGTHS)
    verify_logits, all_logits = _run_verify(_A_LENGTHS, _A_DRAFTS, True)
    np.testing.assert_array_equal(
        verify_logits, all_logits[_window_rows(offsets, _A_DRAFTS)]
    )

    # The off arm: without ``verify_lengths`` the gather reads the trailing
    # ``K + 1`` rows of each request with no clamp, which fixture B's rows
    # (each exactly ``K + 1`` long) satisfy.
    offsets = _offsets(_B_LENGTHS)
    fixed_logits, all_logits = _run_verify(_B_LENGTHS, _B_DRAFTS, False)
    np.testing.assert_array_equal(
        fixed_logits, all_logits[_host_tail_rows(offsets)]
    )


class _ContextStep(Module[..., tuple[Tensor, Tensor, Tensor, Tensor]]):
    """A per-row context step's operands and its plain prefill's pools."""

    def __init__(self, model: NemotronH) -> None:
        self.model = model
        self.target = NemotronHBlockTarget(model)

    def forward(
        self,
        tokens: Tensor,
        return_n_logits: Tensor,
        input_row_offsets: Tensor,
        conv_a: Tensor,
        ssm_a: Tensor,
        conv_b: Tensor,
        ssm_b: Tensor,
        live_row_ids: Tensor,
        capture_rows: Tensor,
        verify_lengths: Tensor,
        prefill_flags: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        # The batch's own leaves, as the target reads them off the batch.
        raw = [
            RecurrentStateInputsPerDevice(
                leaves=(
                    RecurrentLeafInputs(
                        pool=conv_a.__buffervalue__(),
                        live_row_ids=live_row_ids.__tensorvalue__(),
                    ),
                    RecurrentLeafInputs(
                        pool=ssm_a.__buffervalue__(),
                        live_row_ids=live_row_ids.__tensorvalue__(),
                    ),
                )
            )
        ]
        stub = cast(Any, SimpleNamespace(verify_width=Dim(0)))
        update_state, operand = self.target._operands(stub, raw)
        state_a = _state(conv_a, ssm_a, live_row_ids)
        outputs, _, _ = self.model.verify(
            tokens=tokens,
            logit_rows=verify_rows(
                input_row_offsets, return_n_logits, lengths=verify_lengths
            ),
            input_row_offsets=input_row_offsets,
            kv_collection=cast(Any, None),
            state=state_a,
            capture_rows=capture_rows,
            update_state=update_state.local_shards[0],
            verify_width=Tensor.from_graph_value(operand),
        )
        ref_h, _ = self.model.backbone(
            tokens,
            cast(Any, None),
            _state(conv_b, ssm_b, live_row_ids),
            input_row_offsets,
            TapRecorder(()),
            None,
            prefill_flags,
        )
        assert outputs.logits is not None
        # The prefill arm's result is read, so the arm is not pruned.
        return (
            outputs.logits,
            update_state.local_shards[0],
            self.model.logits_head()(ref_h),
            Tensor.from_graph_value(operand),
        )


def test_per_row_context_step_commits_at_width_zero() -> None:
    """The operand method reads the verify width, so a context step commits.

    Guards a width-0 context step failing to commit its rows to the conv
    and SSM pools: an operand method reading the draft bound instead
    leaves the step uncommitted while every shape check passes.

    Two prompts and one 1-token decode row, with no filler slots: the
    target's operands are a zero-length width and ``update_state`` all true,
    exactly a plain prefill of the same rows.
    """
    config = _config()
    lengths = np.array([3, 2, 1], dtype=np.uint32)
    batch = len(lengths)
    total = int(lengths.sum())
    slots = _LAYERS.count("mamba") * batch
    conv, ssm, rows = _state_arrays(config, slots, batch, seed=11)
    verify_conv = md.Buffer.from_dlpack(
        torch.from_numpy(conv).to(torch.bfloat16)
    ).to(CPU())
    ref_conv = md.Buffer.from_dlpack(
        torch.from_numpy(conv).to(torch.bfloat16)
    ).to(CPU())
    verify_ssm = md.Buffer.from_numpy(ssm.copy()).to(CPU())
    ref_ssm = md.Buffer.from_numpy(ssm.copy()).to(CPU())
    conv_type, ssm_type, rows_type = _state_input_types(config, slots, batch)
    run = _ContextStep(_model(config)).compile(
        TensorType(DType.int64, ["merged_seq_len"], _CPU),
        TensorType(DType.int64, [1], _CPU),
        TensorType(DType.uint32, ["batch_plus_one"], _CPU),
        conv_type,
        ssm_type,
        conv_type,
        ssm_type,
        rows_type,
        TensorType(DType.int64, ["captured"], _CPU),
        TensorType(DType.int32, ["batch_size"], _CPU),
        TensorType(DType.bool, ["batch_size"], _CPU),
    )
    _, flags, _, operand = run(
        Tensor.from_dlpack(np.arange(total, dtype=np.int64)),
        Tensor.from_dlpack(np.array([_K + 1], dtype=np.int64)),
        Tensor.from_dlpack(_offsets(lengths)),
        verify_conv,
        verify_ssm,
        ref_conv,
        ref_ssm,
        Tensor.from_dlpack(rows),
        Tensor.from_dlpack(np.arange(total, dtype=np.int64)),
        Tensor.from_dlpack(np.zeros(batch, dtype=np.int32)),
        Tensor.from_dlpack(np.ones(batch, dtype=np.bool_)),
    )
    assert np.from_dlpack(flags).all()
    # The operand method's width operand is empty at width zero.
    assert operand.shape[0] == 0
    np.testing.assert_array_equal(
        torch.from_dlpack(verify_conv).float().numpy(),
        torch.from_dlpack(ref_conv).float().numpy(),
    )
    np.testing.assert_array_equal(
        torch.from_dlpack(verify_ssm).float().numpy(),
        torch.from_dlpack(ref_ssm).float().numpy(),
    )
    # Both arms committed the rows, as a prefill does.
    assert not np.array_equal(
        torch.from_dlpack(verify_ssm).float().numpy(), ssm
    )
    seed_conv = torch.from_numpy(conv).to(torch.bfloat16).float().numpy()
    assert not np.array_equal(
        torch.from_dlpack(verify_conv).float().numpy(), seed_conv
    )
