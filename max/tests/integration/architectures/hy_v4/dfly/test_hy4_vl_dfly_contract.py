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
"""The Hy4 VL DFly2 contract, over the shared cases.

The fixture stages the pairing's fused graph on a virtual SM100 device,
the served form, at two devices, and runs the real serial head with the
real Hy4 correction and the real acceptance sampler on CPU over one
synthetic block, so the cases read what the moved code drafts and
accepts. The shared cases live in ``dfly_contract_cases.py``. Hy4
refuses data parallelism by name, so its ``dp2`` case is the refusal,
not the shared served check.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache, partial
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from dfly_contract_cases import (
    CONTRACT_CASES,
    PER_ROW_CASES,
    DFlyContractFixture,
    peaked_acceptance,
)
from dfly_test_helpers import RecordingSampler, virtual_sm100_devices
from hy4_dfly_fixtures import (
    BLOCK,
    HIDDEN,
    NUM_DRAFTS,
    TARGET_ARCH,
    VOCAB,
    dfly_hf_config,
    tiny_config,
)
from max import functional as F
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, TensorValue, ops
from max.nn.kv_cache import MultiKVCacheParams
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.architectures import register_all_models
from max.pipelines.architectures.hy_v4.decoder import HYV4VLDecoder
from max.pipelines.architectures.hy_v4.dfly import (
    HYV4DFlyDrafter,
    HYV4DFlyHiddenCorrection,
    draft_config,
)
from max.pipelines.architectures.hy_v4.hy_v4 import HYV4TextModel
from max.pipelines.architectures.hy_v4.model_config import (
    HYV4VLConfig,
    check_parallelism,
)
from max.pipelines.architectures.hy_v4.vl_spec_adapters import (
    POSITION_IDS,
    HYV4DFlyProposer,
    _trunk_positions,
)
from max.pipelines.lib import PipelineConfig
from max.pipelines.lib.module_registration import device_mesh
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    _driver_call,
    _SpecDecodeModule,
)
from max.pipelines.speculative import SpeculativeConfig
from max.pipelines.speculative.block_driver import (
    Accepted,
    ArgmaxDraftSampler,
    BlockBatch,
)
from max.pipelines.speculative.spec_adapters import merged_rows_marker
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.realization_context import GraphRealizationContext
from max.tensor.tensor import realization_context

_CORRECTION_HIDDEN = 64
_CORRECTION_VOCAB = 128
_CORRECTION_BATCH = 2
_CPU = DeviceRef.CPU()
_ADAPTER_ARCH = f"{TARGET_ARCH}_ModuleV3"
"""The adapter name the ModuleV3 build resolves to."""


def _pipeline_config(
    *,
    sampled: bool = False,
    per_row: bool = False,
) -> PipelineConfig:
    """What the pairing reads of a served config that prefers ModuleV3."""
    text_config = SimpleNamespace(vocab_size=VOCAB, hidden_size=HIDDEN)
    return cast(
        "PipelineConfig",
        SimpleNamespace(
            models=SimpleNamespace(main_architecture_name=TARGET_ARCH),
            draft_model=None,
            speculative=SpeculativeConfig(
                speculative_method="dfly",
                num_speculative_tokens=NUM_DRAFTS,
                draft_proposal="sampled" if sampled else "argmax",
                per_row_verify=per_row,
            ),
            needs_bitmask_constraints=False,
            artifact_export=False,
            runtime=SimpleNamespace(
                reasoning_parser=None, prefer_module_v3=True
            ),
            model=SimpleNamespace(
                data_parallel_degree=1,
                pipeline_stage=None,
                huggingface_config=SimpleNamespace(
                    get_text_config=lambda: text_config
                ),
            ),
        ),
    )


def _staged_module(
    devices: int,
    *,
    sampled: bool = False,
    per_row: bool = False,
) -> _SpecDecodeModule:
    """The fused module the pairing compiles, on ``devices`` virtual GPUs."""
    register_all_models()
    mesh = device_mesh([Accelerator(rank) for rank in range(devices)], 1)
    device_refs = [DeviceRef.GPU(rank) for rank in range(devices)]
    target_config = tiny_config(device_refs)
    draft_cfg = draft_config(target_config, NUM_DRAFTS, dfly_hf_config())
    with F.lazy(), default_dtype(DType.bfloat16), default_device(mesh):
        target = HYV4VLDecoder(target_config)
        draft = HYV4DFlyDrafter(draft_cfg)
    return _SpecDecodeModule(
        target,
        draft,
        partial(
            _driver_call,
            _pipeline_config(sampled=sampled, per_row=per_row),
            MultiKVCacheParams.from_params({"target": target_config.kv_params}),
            device_refs,
            include_signal_buffers=True,
            target=target,
            target_config=target_config,
            draft=draft,
            draft_config=draft_cfg,
            tap=TapSpec(
                (-1,), final_norm=True, rows=LogitRows.ALL, per_device=True
            ),
        ),
    )


@cache
def _stage(devices: int, *, sampled: bool = False) -> str:
    """Stages the fused graph on the virtual devices; returns its IR."""
    with virtual_sm100_devices(devices):
        module = _staged_module(devices, sampled=sampled)
        call = module.driver_call()
        staged = module.trace(
            *call.input_types,
            name=f"hy4_vl_dfly_contract_{devices}{'_sampled' if sampled else ''}",
        )
    return str(staged)


_LAYOUT_DEVICES = {"tp2": 2, "dp2": 2, "ep2": 2}
"""The devices each layout case stages the pairing at."""


def _layout_pipeline(dp_degree: int, ep_size: int) -> PipelineConfig:
    return cast(
        "PipelineConfig",
        SimpleNamespace(
            model=SimpleNamespace(data_parallel_degree=dp_degree),
            runtime=SimpleNamespace(ep_size=ep_size),
        ),
    )


class _StubEmbedding:
    """Gathers rows of a token table, as the target's embedding does."""

    def __init__(self, table: Tensor) -> None:
        self.weight = table

    def __call__(self, ids: Tensor) -> Tensor:
        return F.gather(
            self.weight, ids.cast(DType.int64).reshape([-1]), axis=0
        )


def _correction_config() -> HYV4VLConfig:
    return cast(
        "HYV4VLConfig",
        SimpleNamespace(
            hidden_size=_CORRECTION_HIDDEN,
            projection_quant_config=None,
            rms_norm_eps=1e-6,
        ),
    )


def _weights(rng: np.random.Generator) -> dict[str, np.ndarray]:
    with F.lazy(), default_dtype(DType.float32):
        probe = HYV4DFlyHiddenCorrection(_correction_config())
    return {
        name: rng.standard_normal(
            tuple(int(d) for d in getattr(probe, name).weight.shape)
        ).astype(np.float32)
        for name in ("gate_proj", "up_proj", "down_proj")
    }


class _Hy4DFlyFixture:
    """The Hy4 pairing's answers to the shared cases.

    The layout cases stage the fused graph, the served form, at two
    devices and ask the model's own layout rule. The capture case runs
    the proposer's serial head with the real Hy4
    correction and the real acceptance sampler on CPU. The sampled case
    stages the sampled-draft pairing, whose draw is GPU-only.
    """

    num_drafts = NUM_DRAFTS

    merged_rows_marker = merged_rows_marker(_ADAPTER_ARCH, "dfly")
    """The per-row arm pins the merged extent through ``merged_rows``."""

    def pairing_signature(
        self, layout: str, *, per_row: bool
    ) -> tuple[Sequence[str], Sequence[str]]:
        """The layout's pairing's declared input and output leaf paths."""
        devices = _LAYOUT_DEVICES[layout]
        with virtual_sm100_devices(devices):
            module = _staged_module(devices, per_row=per_row)
            call = module.driver_call()
            assert call.input_tree is not None, "Hy4's signature is named"
            staged = module.trace(
                call.input_tree,
                name=(
                    "hy4_vl_dfly_pairing"
                    f"_{layout}{'_per_row' if per_row else ''}"
                ),
            )
        return staged.in_tree.leaf_paths, staged.out_tree.leaf_paths

    def layout_error(self, layout: str) -> str | None:
        devices = _LAYOUT_DEVICES[layout]
        dp_degree, ep_size = {
            "tp2": (1, 1),
            "dp2": (2, 1),
            "ep2": (1, 2),
        }[layout]
        try:
            check_parallelism(_layout_pipeline(dp_degree, ep_size), devices)
        except ValueError as error:
            return str(error)
        _stage(devices)
        return None

    def sampled_pairing_error(self) -> str | None:
        _stage(1, sampled=True)
        return None

    def capture_record(self) -> dict[str, object]:
        return self._step()

    def _step(self) -> dict[str, object]:
        """One block step on CPU: the real head, the real acceptance."""
        rng = np.random.default_rng(5)
        block_hs_np = rng.standard_normal(
            (_CORRECTION_BATCH * BLOCK, _CORRECTION_HIDDEN)
        ).astype(np.float32)
        next_tokens_np = np.zeros(_CORRECTION_BATCH, np.int64)
        with (
            default_device(_CPU.to_device()),
            default_dtype(DType.float32),
            Graph(
                "hy4_vl_dfly_contract_step",
                input_types=[
                    TensorType(
                        DType.float32,
                        [_CORRECTION_BATCH * BLOCK, _CORRECTION_HIDDEN],
                        _CPU,
                    ),
                    TensorType(DType.int64, [_CORRECTION_BATCH], _CPU),
                ],
            ) as graph,
        ):
            ctx = GraphRealizationContext(graph)
            with realization_context(ctx), ctx:
                correction = HYV4DFlyHiddenCorrection(_correction_config())
                for name, drawn in _weights(rng).items():
                    getattr(correction, name).weight = Tensor(
                        drawn, dtype=DType.float32
                    )
                table = ops.constant(
                    np.eye(
                        _CORRECTION_VOCAB,
                        _CORRECTION_HIDDEN,
                        dtype=np.float32,
                    ),
                    DType.float32,
                    _CPU,
                )
                head = ops.constant(
                    rng.standard_normal(
                        (_CORRECTION_HIDDEN, _CORRECTION_VOCAB)
                    ).astype(np.float32),
                    DType.float32,
                    _CPU,
                )
                target = SimpleNamespace(
                    embed_tokens=_StubEmbedding(Tensor.from_graph_value(table)),
                    logits=lambda h: h @ Tensor.from_graph_value(head),
                )
                draft = SimpleNamespace(
                    width=BLOCK,
                    mask_token_id=_CORRECTION_VOCAB - 1,
                    hidden_correction=correction,
                )
                proposer = HYV4DFlyProposer(
                    cast("HYV4DFlyDrafter", draft),
                    cast("HYV4TextModel", target),
                )
                block_in, tokens_in = (v.tensor for v in graph.inputs)
                accepted = Accepted(
                    num_accepted=tokens_in,
                    next_tokens=tokens_in,
                    commit_lengths=tokens_in,
                    is_prefill=tokens_in,
                )
                drafts = proposer.head(
                    cast("BlockBatch", None),
                    Tensor.from_graph_value(block_in),
                    accepted,
                    ArgmaxDraftSampler(),
                    state=None,
                )
                assert not isinstance(drafts, tuple), (
                    "the flag-off head scores nothing"
                )
                graph.output(drafts)
        compiled = InferenceSession(devices=[CPU()]).load(graph)
        (out,) = compiled.execute(
            Buffer.from_numpy(block_hs_np),
            Buffer.from_numpy(next_tokens_np),
        )
        assert isinstance(out, Buffer)
        drafted = out.to_numpy()
        assert drafted.shape == (_CORRECTION_BATCH, NUM_DRAFTS)

        # The target peaks at each drafted token, so the step accepts
        # every draft.
        accepted_count = peaked_acceptance(
            drafted,
            num_drafts=NUM_DRAFTS,
            vocab=_CORRECTION_VOCAB,
            block=NUM_DRAFTS + 1,
            batch=_CORRECTION_BATCH,
        )
        assert accepted_count == NUM_DRAFTS
        return {
            "drafts": [int(token) for token in drafted[0]],
            "accepted": accepted_count,
        }


_SHARED_CASES = tuple(
    (name, case) for name, case in CONTRACT_CASES if name != "dp2"
)
"""The shared cases Hy4 serves; ``dp2`` is refused by name below."""


@pytest.mark.parametrize("name,case", _SHARED_CASES)
def test_the_shared_dfly_contract(
    name: str, case: Callable[[DFlyContractFixture], None]
) -> None:
    """Each shared case passes on the Hy4 pairing."""
    del name
    case(_Hy4DFlyFixture())


def test_dp2_is_refused_by_name() -> None:
    """Hy4 runs tensor-parallel attention, so data parallelism is refused."""
    error = _Hy4DFlyFixture().layout_error("dp2")
    assert error is not None
    assert "data_parallel_degree" in error


def test_the_trunk_positions_re_lay_only_a_per_row_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A per-row step moves the staged window onto each row's merged span;
    a flag-off step keeps the staged window.

    The re-lay is the shared ``per_row_merged_positions``, whose values
    ``test_per_row_merged_positions.py`` pins. This pins the branch that
    calls it, which a value test of the shared op cannot see.
    """
    layered: list[TensorValue] = []

    def lay(
        staged: TensorValue,
        prompt_offsets: TensorValue,
        merged_offsets: TensorValue,
    ) -> TensorValue:
        layered.append(staged)
        return staged

    monkeypatch.setattr(
        "max.pipelines.architectures.hy_v4.vl_spec_adapters.per_row_merged_positions",
        lay,
    )
    with Graph(
        "hy4_vl_trunk_positions",
        input_types=[
            TensorType(DType.int64, [3, "merged_len"], _CPU),
            TensorType(DType.uint32, [4], _CPU),
            TensorType(DType.uint32, [4], _CPU),
            TensorType(DType.int32, [3], _CPU),
            TensorType(DType.uint8, ["merged_len"], _CPU),
        ],
    ) as graph:
        ctx = GraphRealizationContext(graph)
        with realization_context(ctx), ctx:
            positions, prompt_offsets, merged_offsets, lengths, merged = (
                v.tensor for v in graph.inputs
            )
            fields = {
                "extra": {POSITION_IDS: positions},
                "input_row_offsets": prompt_offsets,
                "merged_offsets": merged_offsets,
                "merged_tokens": merged,
            }
            _trunk_positions(
                cast(
                    "BlockBatch",
                    SimpleNamespace(**fields, verify_lengths=lengths),
                ),
                device_mesh([CPU()], 1),
            )
            assert len(layered) == 1, "a per-row step re-lays the positions"
            _trunk_positions(
                cast(
                    "BlockBatch", SimpleNamespace(**fields, verify_lengths=None)
                ),
                device_mesh([CPU()], 1),
            )
            assert len(layered) == 1, "flag-off keeps the staged window"


_PER_ROW_CASES = tuple(
    (name, case) for name, case in PER_ROW_CASES if name != "per_row_dp2"
)
"""The opt-in per-row cases Hy4 serves; ``dp2`` is refused by name."""


@pytest.mark.parametrize("name,case", _PER_ROW_CASES)
def test_the_shared_per_row_contract(
    name: str, case: Callable[[DFlyContractFixture], None]
) -> None:
    """Each per-row case passes on the Hy4 pairing."""
    del name
    case(_Hy4DFlyFixture())


def test_the_head_scores_the_logits_it_draws_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-row: each drafted slot's score reads the very logits the sampler
    read for that slot.

    A score reading the uncorrected slot, or the previous slot's logits,
    passes every shape and dtype check, so this pins the operand.
    """
    rng = np.random.default_rng(5)
    scored: list[TensorValue] = []

    def score(logits: TensorValue) -> TensorValue:
        scored.append(logits)
        return ops.constant(
            np.zeros(_CORRECTION_BATCH, np.float32), DType.float32, _CPU
        )

    monkeypatch.setattr(
        "max.pipelines.architectures.hy_v4.vl_spec_adapters.head_free_score",
        score,
    )
    with (
        default_device(_CPU.to_device()),
        default_dtype(DType.float32),
        Graph(
            "hy4_vl_dfly_contract_scores",
            input_types=[
                TensorType(
                    DType.float32,
                    [_CORRECTION_BATCH * BLOCK, _CORRECTION_HIDDEN],
                    _CPU,
                ),
                TensorType(DType.int64, [_CORRECTION_BATCH], _CPU),
            ],
        ) as graph,
    ):
        ctx = GraphRealizationContext(graph)
        with realization_context(ctx), ctx:
            correction = HYV4DFlyHiddenCorrection(_correction_config())
            for name, weight_value in _weights(rng).items():
                getattr(correction, name).weight = Tensor(
                    weight_value, dtype=DType.float32
                )
            table = ops.constant(
                np.eye(_CORRECTION_VOCAB, _CORRECTION_HIDDEN, dtype=np.float32),
                DType.float32,
                _CPU,
            )
            head = ops.constant(
                rng.standard_normal(
                    (_CORRECTION_HIDDEN, _CORRECTION_VOCAB)
                ).astype(np.float32),
                DType.float32,
                _CPU,
            )

            def logits(h: Tensor) -> Tensor:
                return h @ Tensor.from_graph_value(head)

            target = SimpleNamespace(
                embed_tokens=_StubEmbedding(Tensor.from_graph_value(table)),
                logits=logits,
            )
            draft = SimpleNamespace(
                width=BLOCK,
                mask_token_id=_CORRECTION_VOCAB - 1,
                hidden_correction=correction,
            )
            proposer = HYV4DFlyProposer(
                cast("HYV4DFlyDrafter", draft),
                cast("HYV4TextModel", target),
            )
            proposer.confidence_outputs = True
            block_in, tokens_in = (v.tensor for v in graph.inputs)
            accepted = Accepted(
                num_accepted=tokens_in,
                next_tokens=tokens_in,
                commit_lengths=tokens_in,
                is_prefill=tokens_in,
            )
            sampler = RecordingSampler(_CORRECTION_BATCH)
            headed = proposer.head(
                cast("BlockBatch", None),
                Tensor.from_graph_value(block_in),
                accepted,
                sampler,
                state=None,
            )
            assert isinstance(headed, tuple)
            drafts, scores = headed
            graph.output()
    assert len(scored) == len(sampler.read) == NUM_DRAFTS
    assert all(
        scored_value is read_value
        for scored_value, read_value in zip(scored, sampler.read, strict=True)
    )
    assert [int(dim) for dim in drafts.shape] == [_CORRECTION_BATCH, NUM_DRAFTS]
    assert scores.dtype == DType.float32
    assert [int(dim) for dim in scores.shape] == [_CORRECTION_BATCH, NUM_DRAFTS]
