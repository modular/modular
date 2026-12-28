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
"""Checks registered-draft construction and the registered-only method
set, on the shared EAGLE3 draft."""

from __future__ import annotations

import pickle
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.graph.weights import WeightData
from max.nn import Linear
from max.nn import Module as ModuleV3
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kv_cache import MHAKVCacheParams
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.architectures.eagle3_modulev3 import (
    Eagle3Draft,
    Eagle3DraftConfig,
    eagle3_draft_arch,
)
from max.pipelines.architectures.eagle3_modulev3.model_config import (
    eagle3_draft_weight_rules,
)
from max.pipelines.lib import GraphRole
from max.pipelines.lib.module_registration import construct_module, device_mesh
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    _Modules,
    _proposer,
    _share_target_slots,
)
from max.pipelines.lib.registration_draft import (
    RegisteredDraftBuilder,
    TargetHiddenStates,
)
from max.pipelines.lib.weight_transform import WeightTransform
from max.pipelines.speculative import proposers, spec_adapters
from max.pipelines.speculative.config import SpeculativeConfig
from max.tensor import Tensor, defaults
from max.tensor.sharding import BufferLayout


def test_draft_role_requires_its_registration() -> None:
    with pytest.raises(ValueError, match="declared together"):
        replace(eagle3_draft_arch, draft=None)
    with pytest.raises(ValueError, match="declared together"):
        replace(eagle3_draft_arch, modules={})


def test_draft_role_takes_either_module_api() -> None:
    assert replace(
        eagle3_draft_arch, modules={GraphRole.DRAFT: _ModuleV3Draft}
    ).modules == {GraphRole.DRAFT: _ModuleV3Draft}
    not_a_module: Any = object
    with pytest.raises(TypeError, match="module class"):
        replace(eagle3_draft_arch, modules={GraphRole.DRAFT: not_a_module})


def test_registered_draft_reads_the_target_layers_its_config_names() -> None:
    assert eagle3_draft_arch.draft is not None
    hidden_states = eagle3_draft_arch.draft.target_hidden_states
    speculative = SpeculativeConfig(
        speculative_method="eagle", num_speculative_tokens=2
    )
    assert hidden_states(speculative, SimpleNamespace()) == TargetHiddenStates(
        TapSpec((-1,), final_norm=True, rows=LogitRows.ALL, per_device=True)
    )
    assert hidden_states(
        speculative, SimpleNamespace(target_layer_ids=[1, 3])
    ) == TargetHiddenStates(
        TapSpec((1, 3), rows=LogitRows.ALL, per_device=True)
    )


def test_registered_draft_survives_worker_serialization() -> None:
    restored = pickle.loads(pickle.dumps(eagle3_draft_arch))
    assert restored.modules == eagle3_draft_arch.modules
    assert restored.draft == eagle3_draft_arch.draft
    assert restored.draft is not None
    assert restored.draft.strict_weights is True
    assert restored.pipeline_model is None


def test_builder_rejects_the_wrong_method_before_loading() -> None:
    context: Any = SimpleNamespace(
        pipeline_config=SimpleNamespace(
            speculative=SimpleNamespace(speculative_method="mtp")
        )
    )
    with pytest.raises(ValueError, match="requires speculative method 'eagle'"):
        RegisteredDraftBuilder(eagle3_draft_arch).build_module(context)


class _ModuleV3Draft(ModuleV3[[Tensor], Tensor]):
    """A ModuleV3 draft that records the mesh it was constructed on."""

    def __init__(self, config: object) -> None:
        super().__init__()
        del config
        self.mesh = defaults()[1]
        self.proj = Linear(4, 4)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


def _registered(arch: Any, **changes: Any) -> Any:
    assert arch.draft is not None
    return replace(arch, draft=replace(arch.draft, **changes))


@pytest.mark.parametrize("strict_weights", [None, False, True])
def test_registered_modulev3_draft_compiles_with_its_owned_weights(
    monkeypatch: pytest.MonkeyPatch,
    strict_weights: bool | None,
) -> None:
    config = object()
    arch = _registered(
        replace(eagle3_draft_arch, modules={GraphRole.DRAFT: _ModuleV3Draft}),
        configure=lambda context, weights: config,
        shared_modules=("embed_tokens",),
        optional_weights=frozenset({"proj.bias"}),
    )
    if strict_weights is not None:
        arch = _registered(arch, strict_weights=strict_weights)
    weight = np.zeros((4, 4), dtype=np.float32)
    state: Any = {"proj.weight": weight, "embed_tokens.weight": weight}
    monkeypatch.setattr(
        "max.pipelines.lib.registration_draft.parse_state_dict_from_weights",
        lambda *args, **kwargs: state,
    )
    context: Any = SimpleNamespace(
        pipeline_config=SimpleNamespace(
            speculative=SimpleNamespace(speculative_method="eagle"),
            draft_model=SimpleNamespace(huggingface_config=object()),
            model=SimpleNamespace(data_parallel_degree=1),
        ),
        weights=object(),
        adapter=None,
        kv_params=SimpleNamespace(devices=[DeviceRef.CPU()]),
    )
    builder = RegisteredDraftBuilder(arch)
    module, returned = builder.build_module(context)
    assert isinstance(module, _ModuleV3Draft)
    assert returned is config
    assert module.mesh.axis_names == ("tp",)
    assert module.mesh.devices == (CPU(),)
    assert builder.checkpoint_weights(context, config) == {
        "proj.weight": weight
    }
    state["unexpected.weight"] = object()
    if strict_weights is not False:
        with pytest.raises(
            ValueError, match=r"unexpected weights.*unexpected\.weight"
        ):
            RegisteredDraftBuilder(arch).build_module(context)
    else:
        RegisteredDraftBuilder(arch).build_module(context)
    del state["unexpected.weight"]
    del state["proj.weight"]
    with pytest.raises(ValueError, match=r"proj\.weight"):
        RegisteredDraftBuilder(arch).build_module(context)


def test_a_draft_whose_checkpoint_ships_none_of_its_weights_loads_zeros(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A draft whose checkpoint ships none of its weights loads zeros for
    its own weights and none for the modules it shares with the target. It
    names no checkpoint weights, and an export refuses it."""

    class _SharingDraft(_ModuleV3Draft):
        def __init__(self, config: object) -> None:
            super().__init__(config)
            self.embed_tokens = Linear(4, 4)

    config = object()
    arch = _registered(
        replace(eagle3_draft_arch, modules={GraphRole.DRAFT: _SharingDraft}),
        configure=lambda context, weights: config,
        shared_modules=("embed_tokens",),
        zeros_without_weights=True,
    )
    shared = np.zeros((4, 4), dtype=np.float32)
    monkeypatch.setattr(
        "max.pipelines.lib.registration_draft.parse_state_dict_from_weights",
        lambda *args, **kwargs: {"embed_tokens.weight": shared},
    )

    def context(*, export: bool) -> Any:
        return SimpleNamespace(
            pipeline_config=SimpleNamespace(
                speculative=SimpleNamespace(speculative_method="eagle"),
                draft_model=SimpleNamespace(huggingface_config=object()),
                model=SimpleNamespace(data_parallel_degree=1),
                artifact_export=export,
            ),
            weights=object(),
            adapter=WeightTransform([]),
            kv_params=SimpleNamespace(devices=[DeviceRef.CPU()]),
        )

    builder = RegisteredDraftBuilder(arch)
    module, _ = builder.build_module(context(export=False))
    assert isinstance(module, _SharingDraft)
    assert builder.weight_entries(context(export=False), config) == []
    weights = builder.checkpoint_weights(context(export=False), config)
    assert {
        name: (data.dtype, tuple(data.shape)) for name, data in weights.items()
    } == {
        name: (parameter.dtype, tuple(int(d) for d in parameter.shape))
        for name, parameter in module.parameters
        if not name.startswith("embed_tokens.")
    }
    assert all(not data.data.to_numpy().any() for data in weights.values())
    with pytest.raises(ValueError, match="ships its weights"):
        RegisteredDraftBuilder(arch).build_module(context(export=True))


def test_the_modulev3_eagle3_draft_reads_an_eagle3_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shared EAGLE3 draft declares what an EAGLE3 checkpoint ships, as
    its rules name it. Each target layer the checkpoint names, or vLLM's
    defaults for its target's depth, is the input of a layer whose
    predecessor's output the target captures."""
    hidden, heads, head_dim, ffn, vocab, captures = 16, 2, 8, 32, 64, 3
    q_dim = heads * head_dim
    shapes = {
        "fc.weight": (hidden, captures * hidden),
        **{f"fc_norm.{i}.weight": (hidden,) for i in range(captures)},
        "midlayer.hidden_norm.weight": (hidden,),
        "midlayer.input_layernorm.weight": (hidden,),
        "midlayer.post_attention_layernorm.weight": (hidden,),
        "midlayer.self_attn.q_proj.weight": (q_dim, 2 * hidden),
        "midlayer.self_attn.k_proj.weight": (q_dim, 2 * hidden),
        "midlayer.self_attn.v_proj.weight": (q_dim, 2 * hidden),
        "midlayer.self_attn.o_proj.weight": (hidden, q_dim),
        "midlayer.mlp.gate_proj.weight": (ffn, hidden),
        "midlayer.mlp.up_proj.weight": (ffn, hidden),
        "midlayer.mlp.down_proj.weight": (hidden, ffn),
        "model.norm.weight": (hidden,),
        "lm_head.weight": (vocab, hidden),
        "embed_tokens.weight": (vocab, hidden),
        # A full-vocabulary export may still ship its identity id maps.
        "d2t": (vocab,),
        "t2d": (vocab,),
    }
    draft_hf = SimpleNamespace(
        hidden_size=hidden,
        num_attention_heads=heads,
        num_key_value_heads=heads,
        head_dim=head_dim,
        intermediate_size=ffn,
        vocab_size=vocab,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        fc_norm=True,
        norm_output=True,
    )
    state = WeightTransform(eagle3_draft_weight_rules(draft_hf)).apply_data(
        {
            name: WeightData.from_numpy(np.zeros(shape, np.float32), name)
            for name, shape in shapes.items()
        }
    )
    monkeypatch.setattr(
        "max.pipelines.lib.registration_draft.parse_state_dict_from_weights",
        lambda *args, **kwargs: state,
    )
    target = SimpleNamespace(num_hidden_layers=8, vocab_size=vocab)
    context: Any = SimpleNamespace(
        pipeline_config=SimpleNamespace(
            speculative=SimpleNamespace(speculative_method="eagle"),
            draft_model=SimpleNamespace(
                huggingface_config=draft_hf, sliding_window=None
            ),
            model=SimpleNamespace(
                data_parallel_degree=1,
                huggingface_config=SimpleNamespace(
                    get_text_config=lambda: target
                ),
            ),
        ),
        weights=object(),
        adapter=None,
        max_seq_len=64,
        kv_params=MHAKVCacheParams(
            dtype=DType.bfloat16,
            n_kv_heads=heads,
            head_dim=head_dim,
            num_layers=1,
            devices=[DeviceRef.CPU()],
        ),
    )
    module, config = RegisteredDraftBuilder(eagle3_draft_arch).build_module(
        context
    )
    assert isinstance(module, Eagle3Draft)
    assert isinstance(config, Eagle3DraftConfig)
    assert {name for name, _ in module.parameters} == set(state)
    assert "embed_tokens.weight" not in state
    # vLLM's defaults for 8 layers name the inputs of layers 2, 4 and 5.
    assert config.target_layer_ids == (1, 3, 4)

    # A checkpoint without a head scores with its target's, which the
    # pairing shares into the draft's slot.
    head = state.pop("lm_head.weight")
    headless, _ = RegisteredDraftBuilder(eagle3_draft_arch).build_module(
        context
    )
    assert isinstance(headless, Eagle3Draft)
    assert not headless.has_own_lm_head
    with F.lazy():
        target_head = Linear(hidden, vocab, bias=False)
    weights = {"target.lm_head.weight": head}
    _share_target_slots(
        _Modules(
            target=SimpleNamespace(lm_head=target_head),
            target_config=None,
            draft=headless,
            draft_config=None,
            tap=TapSpec((1,), rows=LogitRows.ALL, per_device=True),
            weights=weights,
        )
    )
    assert headless.lm_head is target_head
    assert weights["draft.lm_head.weight"] is head

    def declared(ids: list[int]) -> tuple[int, ...]:
        draft_hf.eagle_config = {"eagle_aux_hidden_state_layer_ids": ids}
        _, config = RegisteredDraftBuilder(eagle3_draft_arch).build_module(
            context
        )
        assert isinstance(config, Eagle3DraftConfig)
        return config.target_layer_ids

    assert declared([2, 5, 7]) == (1, 4, 6)
    with pytest.raises(ValueError, match="joins 3 hidden states"):
        declared([2, 5])
    with pytest.raises(ValueError, match="names the embeddings"):
        declared([0, 5, 7])

    # The draft applies plain RoPE over the target's whole vocabulary, so it
    # refuses a scaled, partial or pruned checkpoint.
    draft_hf.eagle_config = None
    draft_hf.rope_scaling = {"rope_type": "llama3", "factor": 8.0}
    with pytest.raises(ValueError, match="scales it"):
        RegisteredDraftBuilder(eagle3_draft_arch).build_module(context)
    draft_hf.rope_scaling = None
    draft_hf.partial_rotary_factor = 0.5
    with pytest.raises(ValueError, match="rotates every head dimension"):
        RegisteredDraftBuilder(eagle3_draft_arch).build_module(context)
    draft_hf.partial_rotary_factor = None
    draft_hf.draft_vocab_size = vocab // 2
    with pytest.raises(ValueError, match="draft_vocab_size is 32"):
        RegisteredDraftBuilder(eagle3_draft_arch).build_module(context)
    draft_hf.draft_vocab_size = None
    target.vocab_size = 2 * vocab
    with pytest.raises(ValueError, match="vocab_size is 64"):
        RegisteredDraftBuilder(eagle3_draft_arch).build_module(context)


class _Eagle3Step(ModuleV3[..., Tensor]):
    """Joins three captured layers, runs the shared EAGLE3 draft's layer over
    them on one device's cache, and returns the rows its head scores."""

    def __init__(self, draft: Eagle3Draft) -> None:
        super().__init__()
        self.draft = draft

    def forward(
        self,
        embedded: Tensor,
        first: Tensor,
        middle: Tensor,
        last: Tensor,
        offsets: Tensor,
        kv_blocks: Tensor,
        cache_lengths: Tensor,
        lookup_table: Tensor,
        max_prompt_length: Tensor,
        max_cache_length: Tensor,
        page_stride: Tensor,
        dispatch_metadata: Tensor,
        mixed_step_split: Tensor,
    ) -> Tensor:
        kv = PagedCacheValues(
            kv_blocks=kv_blocks,
            cache_lengths=cache_lengths,
            lookup_table=lookup_table,
            max_prompt_length=max_prompt_length,
            max_cache_length=max_cache_length,
            page_stride=page_stride,
            attention_dispatch_metadata=dispatch_metadata,
            mixed_step_split=mixed_step_split,
        )
        joined = self.draft.join([first, middle, last])
        return self.draft.scored(self.draft(embedded, joined, kv, offsets))


def test_the_modulev3_eagle3_draft_traces_one_step() -> None:
    """The shared EAGLE3 draft's join, layer and scoring trace on one
    device's cache, without compiling, and return one bfloat16 row per
    token at the draft's width. ``fc_norm`` normalizes each capture, and
    without ``norm_output`` the scoring applies the final norm."""
    hidden, heads, head_dim, ffn, vocab, page = 16, 2, 8, 32, 64, 128
    cpu = DeviceRef.CPU()
    kv_params = MHAKVCacheParams(
        dtype=DType.bfloat16,
        n_kv_heads=heads,
        head_dim=head_dim,
        num_layers=1,
        devices=[cpu],
        page_size=page,
    )
    config = Eagle3DraftConfig(
        hidden_size=hidden,
        num_attention_heads=heads,
        num_key_value_heads=heads,
        head_dim=head_dim,
        intermediate_size=ffn,
        vocab_size=vocab,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_seq_len=page,
        kv_params=kv_params,
        target_layer_ids=(1, 3, 4),
        fc_norm=True,
    )
    with F.lazy():
        draft = construct_module(Eagle3Draft, config, device_mesh([CPU()], 1))
    assert isinstance(draft, Eagle3Draft)
    rows = TensorType(DType.bfloat16, ["rows", hidden], cpu)
    staged = _Eagle3Step(draft).trace(
        rows,
        rows,
        rows,
        rows,
        TensorType(DType.uint32, ["offsets"], cpu),
        BufferLayout(
            DType.bfloat16, ["pages", 2, 1, page, heads, head_dim], cpu
        ),
        TensorType(DType.uint32, ["requests"], cpu),
        TensorType(DType.uint32, ["requests", "max_pages"], cpu),
        TensorType(DType.uint32, [1], cpu),
        TensorType(DType.uint32, [1], cpu),
        TensorType(DType.int64, [1], cpu),
        TensorType(DType.int64, [4], cpu),
        TensorType(DType.uint32, [7], cpu),
    )
    (scored,) = staged.graph.output_types
    assert scored == rows


def test_proposers_rank_target_then_registration_then_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from_adapter, from_draft, from_method = object(), object(), object()
    calls: list[dict[str, object]] = []

    def propose(
        module: object,
        config: object,
        *,
        speculative: SpeculativeConfig,
        takes_distributed_inputs: bool,
        target_text_config: object,
    ) -> object:
        calls.append(
            {
                "speculative": speculative,
                "takes_distributed_inputs": takes_distributed_inputs,
                "target_text_config": target_text_config,
            }
        )
        return from_draft

    class FalseyFactory:
        __call__ = staticmethod(propose)

        def __bool__(self) -> bool:
            return False

    adapter: list[object | None] = [None]
    monkeypatch.setattr(
        spec_adapters, "block_proposer", lambda *args: adapter[0]
    )
    monkeypatch.setattr(
        proposers, "block_proposer", lambda *args, **kwargs: from_method
    )
    arch = _registered(
        eagle3_draft_arch, method="dspark", create_proposer=propose
    )
    speculative = SpeculativeConfig(
        speculative_method="dspark", num_speculative_tokens=3
    )
    text_config = object()
    hf_config: Any = SimpleNamespace(get_text_config=lambda: text_config)
    verify = SimpleNamespace(takes_distributed_inputs=True)

    def select(draft_arch: Any) -> object:
        return _proposer(
            "Target", draft_arch, verify, None, None, speculative, hf_config
        )

    assert select(arch) is from_draft
    assert calls == [
        {
            "speculative": speculative,
            "takes_distributed_inputs": True,
            "target_text_config": text_config,
        }
    ]
    falsey_arch = _registered(arch, create_proposer=FalseyFactory())
    assert select(falsey_arch) is from_draft
    assert select(_registered(arch, create_proposer=None)) is from_method
    adapter[0] = from_adapter
    assert select(arch) is from_adapter


class _FalseyConfigAwareFactory:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.proposer = object()

    def __bool__(self) -> bool:
        return False

    def __call__(
        self,
        module: object,
        config: object,
        *,
        speculative: SpeculativeConfig,
        takes_distributed_inputs: bool,
        target_text_config: object,
        huggingface_config: object,
    ) -> object:
        self.calls.append(
            {
                "speculative": speculative,
                "takes_distributed_inputs": takes_distributed_inputs,
                "target_text_config": target_text_config,
                "huggingface_config": huggingface_config,
            }
        )
        return self.proposer


def test_a_config_aware_factory_receives_the_top_level_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = _FalseyConfigAwareFactory()
    monkeypatch.setattr(spec_adapters, "block_proposer", lambda *args: None)
    arch = _registered(
        eagle3_draft_arch,
        method="dspark",
        create_proposer=None,
        create_config_aware_proposer=factory,
    )
    speculative = SpeculativeConfig(
        speculative_method="dspark", num_speculative_tokens=3
    )
    text_config = object()
    hf_config: SimpleNamespace = SimpleNamespace(
        get_text_config=lambda: text_config
    )
    verify = SimpleNamespace(takes_distributed_inputs=True)

    assert (
        _proposer("Target", arch, verify, None, None, speculative, hf_config)
        is factory.proposer
    )
    assert factory.calls == [
        {
            "speculative": speculative,
            "takes_distributed_inputs": True,
            "target_text_config": text_config,
            "huggingface_config": hf_config,
        }
    ]


def test_a_registration_refuses_both_factories() -> None:
    with pytest.raises(ValueError, match="at most one"):
        _registered(
            eagle3_draft_arch,
            method="dspark",
            create_proposer=lambda *args, **kwargs: object(),
            create_config_aware_proposer=_FalseyConfigAwareFactory(),
        )
