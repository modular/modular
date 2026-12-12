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
"""Checks the proposer: shared-slot binding, block packing, factory
constraints, the registration path, block selection and the drafted head."""

# The head_case import below registers a pytest fixture; the test parameters
# that consume it shadow the name, which ruff reads as unused/redefined.
# ruff: noqa: F401, F811

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from block_proposal_fixtures import HeadCase, head_case
from fixture import EPS, H, L, R, T, V, bf16, config, golden, state_dict
from max import functional as F
from max.driver import CPU, Accelerator, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, TensorType
from max.nn import Linear, Module
from max.nn.common_layers.linear import col_parallel
from max.nn.common_layers.quant_linear import QuantizedLinear
from max.nn.quant_config import QuantConfig
from max.pipelines import PIPELINE_REGISTRY
from max.pipelines.architectures.dflash2_qwen3_5_modulev3.layers import (
    DFlash2CandidateSelector,
)
from max.pipelines.architectures.dspine_modulev3.dspine import (
    DSpineBridge,
    DSpineDraft,
)
from max.pipelines.architectures.dspine_modulev3.proposer import (
    DSpineProposer,
    SharedSlotsTarget,
    dspine_proposer,
)
from max.pipelines.architectures.dspine_modulev3.selection import (
    candidate_ids,
    head_rows,
    refined_scores,
)
from max.pipelines.lib import SupportedArchitecture
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    _proposer as select_proposer,
)
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    spec_decode_architecture,
)
from max.pipelines.speculative.block_driver import (
    Accepted,
    ArgmaxDraftSampler,
    BlockBatch,
)
from max.pipelines.speculative.config import SpeculativeConfig
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.sharding import DeviceMesh
from module_fixture import bridge_module, draft_module, module_config
from transformers import AutoConfig, PretrainedConfig


@pytest.fixture
def draft() -> DSpineDraft:
    g = torch.Generator().manual_seed(2)
    weights = state_dict(g)
    weights["embed_tokens.weight"] = torch.randn(V, H, generator=g).bfloat16()
    weights["lm_head.weight"] = torch.randn(V, H, generator=g).bfloat16()
    return draft_module(weights)


def _proposer(
    draft: DSpineDraft,
    width: int,
    *,
    text_fields: dict[str, object] | None = None,
    top_level_fields: dict[str, object] | None = None,
    per_row_verify: bool = False,
) -> DSpineProposer:
    fields = text_fields if text_fields is not None else {}
    proposer = dspine_proposer(
        draft,
        draft.config,
        speculative=SpeculativeConfig(
            speculative_method="dspine",
            num_speculative_tokens=width,
            per_row_verify=per_row_verify,
        ),
        takes_distributed_inputs=False,
        target_text_config=Mock(spec=AutoConfig, **fields),
        huggingface_config=Mock(
            spec=AutoConfig,
            **(top_level_fields if top_level_fields is not None else {}),
        ),
    )
    assert isinstance(proposer, DSpineProposer)
    return proposer


class _Embed(Module[[Tensor], list[Tensor]]):
    def __init__(self, draft: DSpineDraft) -> None:
        self.draft = draft

    def forward(self, ids: Tensor) -> list[Tensor]:
        return _proposer(self.draft, T - 1).embed_block(
            Mock(spec=BlockBatch), ids
        )


def test_embed_block_packs_anchors_then_rows(draft: DSpineDraft) -> None:
    run = _Embed(draft).compile(
        TensorType(DType.int64, ["block_rows"], DeviceRef.CPU())
    )
    ids = torch.arange(2 * T).reshape(2, T)
    anchors, rows = run(Tensor.from_dlpack(ids.flatten()))
    torch.testing.assert_close(torch.from_dlpack(anchors), ids[:, 0])
    ids[:, 1:] = draft.config.mask_token_id
    weights = torch.from_dlpack(draft.embed_tokens.weight.local_shards[0])
    torch.testing.assert_close(
        torch.from_dlpack(rows), weights[ids.flatten()], rtol=0, atol=0
    )


def test_the_factory_reads_the_finalized_config(draft: DSpineDraft) -> None:
    proposer = _proposer(draft, T - 2)
    assert proposer.drafter is draft
    assert proposer.block_size == T
    assert proposer.num_drafts == T - 2
    assert proposer.mask_token_id == draft.config.mask_token_id
    assert proposer.hidden_size == H


def test_the_proposer_declares_scores_only_for_a_per_row_verify(
    draft: DSpineDraft,
) -> None:
    """The scores are head-free, so the proposer declares them exactly
    when the export asks for a per-row verify."""
    assert not _proposer(draft, T - 2).confidence_outputs
    assert _proposer(draft, T - 2, per_row_verify=True).confidence_outputs


def test_the_factory_refuses_a_width_past_the_block(draft: DSpineDraft) -> None:
    with pytest.raises(ValueError, match="exceeds"):
        _proposer(draft, T)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("embedding_multiplier", 2.0),
        ("logits_scaling", 3.0),
        ("final_logit_softcapping", 30.0),
    ],
)
def test_the_factory_refuses_target_head_scales(
    draft: DSpineDraft, field: str, value: float
) -> None:
    # The scale sits on the text config only; a guard reading the
    # top-level config instead must miss it and let the build pass.
    with pytest.raises(ValueError, match=field):
        _proposer(draft, T - 1, text_fields={field: value})


def test_the_factory_refuses_a_tied_target_head(
    draft: DSpineDraft,
) -> None:
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        _proposer(draft, T - 1, top_level_fields={"tie_word_embeddings": True})


def _select(
    draft: DSpineDraft, hf_config: PretrainedConfig
) -> tuple[SupportedArchitecture, object]:
    """Selects the proposer as the served route does, on ``hf_config``."""
    fused = spec_decode_architecture(
        "Qwen3_5ForConditionalGeneration",
        "dspine",
        "DSpineDraftModel_ModuleV3",
        prefer_module_v3=True,
    )
    assert fused is not None
    drafter = PIPELINE_REGISTRY.retrieve_architecture(
        "DSpineDraftModel_ModuleV3", prefer_module_v3=True
    )
    assert drafter is not None
    proposer = select_proposer(
        fused.name.removesuffix("+dspine"),
        drafter,
        SimpleNamespace(takes_distributed_inputs=False),
        draft,
        draft.config,
        SpeculativeConfig(
            speculative_method="dspine", num_speculative_tokens=T - 1
        ),
        hf_config,
    )
    return fused, proposer


def test_the_factory_refuses_a_top_level_tied_target(
    draft: DSpineDraft,
) -> None:
    # The head follows the top-level flag, not the text sub-object's.
    hf_config = PretrainedConfig(
        tie_word_embeddings=True,
        text_config=PretrainedConfig(tie_word_embeddings=False),
    )
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        _select(draft, hf_config)


def test_the_registered_pair_builds_a_top_level_untied_nested_tied_target(
    draft: DSpineDraft,
) -> None:
    # A nested text config tied on its own must not refuse the pair; the
    # fused name records the resolved route.
    hf_config = PretrainedConfig(
        tie_word_embeddings=False,
        text_config=PretrainedConfig(tie_word_embeddings=True),
    )
    fused, proposer = _select(draft, hf_config)
    assert fused.name == "Qwen3_5ForConditionalGeneration_ModuleV3+dspine"
    assert isinstance(proposer, DSpineProposer)


def test_shared_slots_target_reads_the_slot_at_call_time(
    draft: DSpineDraft,
) -> None:
    target = SharedSlotsTarget(draft)
    weights = state_dict(torch.Generator().manual_seed(9))
    weights["lm_head.weight"] = torch.ones(V, H, dtype=torch.bfloat16)
    replacement = draft_module(weights)
    draft.embed_tokens = replacement.embed_tokens
    draft.lm_head = replacement.lm_head
    assert target.embed_tokens is replacement.embed_tokens
    assert target.mesh == replacement.embed_tokens.weight.mesh
    assert target.head_weight is replacement.lm_head.weight
    row = torch.zeros(1, H, dtype=torch.bfloat16)
    row[:, 0] = 1
    logits = target.head(Tensor.from_dlpack(row).to(target.mesh))
    torch.testing.assert_close(
        torch.from_dlpack(logits), weights["lm_head.weight"][:, :1].T
    )


def test_the_factory_refuses_a_quantized_target_head(
    draft: DSpineDraft,
) -> None:
    # The factory runs after slot binding, so a packed head must refuse
    # before any graph traces the projection.
    with F.lazy(), default_device(CPU()):
        head = QuantizedLinear(
            H,
            V,
            bias=False,
            quant_config=QuantConfig.nvfp4(
                mlp_quantized_layers={0}, attn_quantized_layers={0}
            ),
        )
    draft.lm_head = head  # type: ignore[assignment]
    with pytest.raises(
        ValueError, match=r"NVFP4Tensor.*dense bfloat16 target head"
    ):
        _proposer(draft, T - 1)


def test_the_factory_refuses_a_float32_target_head(draft: DSpineDraft) -> None:
    # The shared head weight must be bfloat16, so a dense head of another
    # dtype refuses at construction rather than in the traced graph.
    with F.lazy(), default_device(CPU()), default_dtype(DType.float32):
        head = Linear(H, V, bias=False)
    draft.lm_head = head
    with pytest.raises(
        ValueError, match=r"float32.*dense bfloat16 target head"
    ):
        _proposer(draft, T - 1)


N = T - 1
BLOCKS = 4
K = config().head_topk
RTOL = 1e-4
ATOL = 1e-4


class _Selection(Module[..., tuple[Tensor, Tensor, Tensor]]):
    def __init__(self, bridge: DSpineBridge) -> None:
        self.bridge = bridge

    def forward(
        self, u: Tensor, anchors: Tensor, norm: Tensor, head: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        h, packed, rms = self.bridge.write(u, anchors, L - 1)
        blocks = anchors.shape[0]
        h = h.reshape([blocks, T, H])[:, 1:, :]
        f = h.reshape([blocks * N, H]).cast(DType.float32)
        normed = (
            f * F.rsqrt(F.mean(f * f, axis=-1) + EPS) * norm.cast(DType.float32)
        )
        logits = F.matmul(
            normed.cast(DType.bfloat16), head.T, out_dtype=DType.float32
        ).cast(DType.bfloat16)
        ids = candidate_ids(logits.cast(DType.float32), K).reshape(
            [blocks, N, K]
        )
        raw = F.rebind(u, [blocks * T, H]).reshape([blocks, T, H])
        scores = refined_scores(
            self.bridge,
            raw[:, 1:, :],
            rms.reshape([blocks, T, 1])[:, 1:, :],
            packed.reshape([blocks, T, 3 * R])[:, 1:, :],
            anchors,
            ids,
            norm,
            EPS,
            head_rows(head, ids),
        )
        chain = DFlash2CandidateSelector.select_path(
            scores,
            ids,
            F.functional(ArgmaxDraftSampler().sample_next),
        )
        return ids, scores, chain


def test_selection_matches_the_captured_reference() -> None:
    sd = state_dict(torch.Generator().manual_seed(3))
    cpu = DeviceRef.CPU()
    run = _Selection(bridge_module(sd)).compile(
        TensorType(DType.bfloat16, ["rows", H], cpu),
        TensorType(DType.int64, ["blocks"], cpu),
        TensorType(DType.bfloat16, [H], cpu),
        TensorType(DType.bfloat16, [V, H], cpu),
    )
    u = torch.from_numpy(
        bf16(np.random.default_rng(4), BLOCKS * T, H, scale=1.0)
    ).view(torch.bfloat16)
    anchors = np.random.default_rng(5).permutation(V)[:BLOCKS].astype(np.int64)
    norm = torch.from_numpy(bf16(np.random.default_rng(6), H, scale=1.0)).view(
        torch.bfloat16
    )
    head = torch.from_numpy(
        bf16(np.random.default_rng(7), V, H, scale=1.0)
    ).view(torch.bfloat16)
    ids, scores, chain = run(
        Tensor.from_dlpack(u),
        Tensor.from_dlpack(anchors),
        Tensor.from_dlpack(norm),
        Tensor.from_dlpack(head),
    )
    ids_max = torch.from_dlpack(ids)
    scores_max = torch.from_dlpack(scores)
    chain_max = torch.from_dlpack(chain)
    for b in range(BLOCKS):
        case = golden(f"selection/{b}")
        torch.testing.assert_close(ids_max[b], case["ids"], rtol=0, atol=0)
        torch.testing.assert_close(
            scores_max[b], case["table"], rtol=RTOL, atol=ATOL
        )
        torch.testing.assert_close(chain_max[b], case["chain"], rtol=0, atol=0)


def test_head_rows_refuses_a_quantized_weight() -> None:
    weight = Tensor.from_dlpack(torch.zeros((2, 4), dtype=torch.int8))
    ids = Tensor.from_dlpack(torch.tensor([0]))
    with pytest.raises(ValueError, match="bfloat16"):
        head_rows(weight, ids)


def test_candidate_ids_orders_a_tied_pair_by_id() -> None:
    logits = Tensor.from_dlpack(torch.tensor([[0.0, 2.0, 5.0, 2.0]]))
    ids = torch.from_dlpack(candidate_ids(logits, 2))
    torch.testing.assert_close(ids, torch.tensor([[1, 2]]), rtol=0, atol=0)


class _Head(Module[[Tensor, Tensor], Tensor | tuple[Tensor, Tensor]]):
    def __init__(self, draft: DSpineDraft, width: int) -> None:
        self.draft = draft
        self.width = width

    def forward(
        self, raw: Tensor, anchors: Tensor
    ) -> Tensor | tuple[Tensor, Tensor]:
        draft = self.draft
        hidden, packed, rms = draft.selected_prefix_bridge.write(
            raw, anchors, L - 1
        )
        proposer = DSpineProposer(
            draft,
            SharedSlotsTarget(draft),
            block_size=T,
            num_drafts=self.width,
            mask_token_id=draft.config.mask_token_id,
            hidden_size=H,
        )
        return proposer.head(
            Mock(spec=BlockBatch, num_draft_seqs=anchors.shape[0]),
            [draft.norm(hidden), raw, rms, packed],
            Mock(spec=Accepted, next_tokens=anchors),
            ArgmaxDraftSampler(),
        )


def _run_head(
    draft: DSpineDraft, u: np.ndarray, anchors: np.ndarray, width: int
) -> np.ndarray:
    run = _Head(draft, width).compile(
        TensorType(DType.bfloat16, ["rows", H], DeviceRef.CPU()),
        TensorType(DType.int64, ["batch_size"], DeviceRef.CPU()),
    )
    tokens = run(
        Tensor.from_dlpack(torch.from_numpy(u).view(torch.bfloat16)),
        Tensor.from_dlpack(anchors),
    )
    assert isinstance(tokens, Tensor)
    return np.from_dlpack(tokens)


def test_head_matches_the_captured_chain(head_case: HeadCase) -> None:
    tokens = _run_head(head_case.draft, head_case.u, head_case.anchors, N)
    np.testing.assert_array_equal(tokens, head_case.chain(N))


def test_head_drafts_one_row(head_case: HeadCase) -> None:
    """Drafts only the first row of the block."""
    tokens = _run_head(head_case.draft, head_case.u, head_case.anchors, 1)
    np.testing.assert_array_equal(tokens, head_case.chain(1))


@pytest.mark.skipif(accelerator_count() == 0, reason="needs a GPU")
def test_head_stages_at_one_gpu(head_case: HeadCase) -> None:
    """The head stages with a one-device column-parallel head, as served."""
    device = Accelerator()
    device_ref = DeviceRef.from_device(device)
    cfg = module_config(device=device_ref)
    mesh = DeviceMesh((device,), (1,), ("tp",))
    with F.lazy(), default_dtype(DType.bfloat16), default_device(mesh):
        draft = DSpineDraft(cfg)
        # The served pair binds the target's sharded head into the slot.
        draft.lm_head = col_parallel(Linear(H, V, bias=False))
    run = _Head(draft, N).compile(
        TensorType(DType.bfloat16, ["rows", H], device_ref),
        TensorType(DType.int64, ["batch_size"], device_ref),
        weights={
            f"draft.{name}": value for name, value in head_case.draft.parameters
        },
        session=InferenceSession(devices=[device]),
    )
    tokens = run(
        Tensor.from_dlpack(
            torch.from_numpy(head_case.u).view(torch.bfloat16)
        ).to(device),
        Tensor.from_dlpack(head_case.anchors).to(device),
    )
    assert isinstance(tokens, Tensor)
    np.testing.assert_array_equal(
        np.from_dlpack(tokens.to(CPU())), head_case.chain(N)
    )
