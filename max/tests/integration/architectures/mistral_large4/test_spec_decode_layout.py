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
"""The fused Mistral Large 4 DSpark graph's named inputs, without a GPU.

A serving engine binds the fused graph's inputs by the groups of its named
tree, so these checks read that tree: the KV tree's leaves, the target's
expert-parallel payload as an ``ep_payload`` group, and no data-parallel
groups.

The tree is built through the same objects the pipeline builds: the target's
KV tree from the real ``config.json``, the pairing's ``_kv_tree`` (which adds
the drafter's own leaf), the ``BlockDriver`` that declares the canonical spec
signature, and the target adapter's declarations, whose EP config is the
production builder's. No module is traced and no device is touched.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from max import tree as max_tree
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.ep_config import EPConfig
from max.nn.kv_cache import KVCacheParams, MultiKVCacheParams
from max.nn.legacy.graph_groups import EPPayload
from max.pipelines.architectures.dspark_mistral_large4_modulev3.arch import (
    dspark_mistral_large4_modulev3_draft_arch,
)
from max.pipelines.architectures.mistral_large4_modulev3.arch import (
    mistral_large4_modulev3_arch,
)
from max.pipelines.architectures.mistral_large4_modulev3.config import (
    INDEXER_GROUP,
    NOPE_MLA_GROUP,
    ROPE_MLA_GROUP,
    MistralLarge4Config,
)
from max.pipelines.architectures.mistral_large4_modulev3.modules import (
    MistralLarge4Decoder,
)
from max.pipelines.lib import KVCacheConfig
from max.pipelines.lib.arch_lookup import ARCH_LOOKUP
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    _input_type_spec,
    _kv_tree,
    _Pairing,
    spec_decode_architecture,
)
from max.pipelines.lib.registration_runtime import ModuleRuntime
from max.pipelines.speculative import SpeculativeConfig, spec_adapters
from max.pipelines.speculative.block_driver import BlockDriver
from max.pipelines.speculative.spec_input_types import (
    SpecDecodeInputTypeSpec,
)
from max.tensor.sharding import DeviceMesh

TESTDATA = Path("max/tests/integration/architectures/mistral_large4/testdata")
"""Where the checkpoint's generated config snapshots live, relative to runfiles."""

DEVICES = 8
"""The deployment's rank count: TP8 attention, one attention replica."""

PAGE_SIZE = 128

ARCH = "MistralLarge4ForConditionalGeneration_ModuleV3"
"""The target adapter's architecture, the pairing's ``adapter_arch``."""


def _hf_config() -> Any:
    """The checkpoint's generated ``config.json``, as MAX reads it.

    Its nested objects are namespaces too: the generated file keeps the text
    model's fields under ``text_config``, which every reader here reaches by
    attribute.
    """

    def namespace(value: Any) -> Any:
        if isinstance(value, dict):
            return SimpleNamespace(
                **{key: namespace(item) for key, item in value.items()}
            )
        return value

    return namespace(
        json.loads((TESTDATA / "ml4_nvfp4_hf_config.json").read_text())
    )


def _devices() -> list[DeviceRef]:
    return [DeviceRef.GPU(i) for i in range(DEVICES)]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A stand-in checkpoint directory holding the real ``params.json``.

    The drafter's taps, depth and window are read from ``params.json``, so the
    snapshot beside the generated ``config.json`` is copied under the name a
    served checkpoint uses.
    """
    directory = tmp_path_factory.mktemp("ml4-checkpoint")
    (directory / "params.json").write_text(
        (TESTDATA / "ml4_nvfp4_params.json").read_text()
    )
    return directory


def _pipeline_config(checkpoint: Path, *, export: bool = False) -> Any:
    """What the pairing reads of a served config that prefers ModuleV3, or of
    an export when ``export`` is set.

    ``checkpoint`` stands in for the served model directory: the drafter's
    geometry comes from the checkpoint's ``params.json``, so the fixture copies
    the testdata snapshot there under that name.
    """
    return cast(
        Any,
        SimpleNamespace(
            models=SimpleNamespace(
                main_architecture_name="MistralLarge4ForConditionalGeneration"
            ),
            # No draft model: the drafter ships inside the target checkpoint,
            # so the target's ``checkpoint_drafts`` names it.
            draft_model=None,
            speculative=SpeculativeConfig(
                speculative_method="dspark", num_speculative_tokens=3
            ),
            artifact_export=export,
            needs_bitmask_constraints=True,
            runtime=SimpleNamespace(
                # EP8 beside TP8 attention: no data-parallel axis, but every
                # rank holds a share of the routed experts.
                reasoning_parser=None,
                prefer_module_v3=True,
                ep_size=DEVICES,
                ep_fuse_ffn_combine_send=False,
                ep_use_allreduce=True,
                max_batch_input_tokens=1024,
            ),
            model=SimpleNamespace(
                data_parallel_degree=1,
                pipeline_stage=None,
                huggingface_config=_hf_config(),
                kv_cache=KVCacheConfig(kv_cache_page_size=PAGE_SIZE),
                model_path=str(checkpoint),
                weight_path=[],
                # The drafter's geometry is read from the checkpoint's
                # ``params.json``, which the tap resolution locates through the
                # weight repo handle -- one a served config always carries, and
                # this stand-in is the local directory it names.
                huggingface_weight_repo=SimpleNamespace(
                    repo_type="local",
                    repo_id=str(checkpoint),
                    revision="main",
                    subfolder=None,
                    local_path=str(checkpoint),
                ),
            ),
        ),
    )


def _pairing() -> _Pairing:
    return _Pairing(
        "MistralLarge4ForConditionalGeneration",
        mistral_large4_modulev3_arch,
        dspark_mistral_large4_modulev3_draft_arch,
    )


def _tree(checkpoint: Path, *, export: bool = False) -> MultiKVCacheParams:
    """The KV tree the fused graph declares, as the pipeline builds it."""
    config = _pipeline_config(checkpoint, export=export)
    target = MistralLarge4Config.construct_kv_params(
        config.model.huggingface_config,
        config,
        _devices(),
        config.model.kv_cache,
        DType.float8_e4m3fn,
    )
    return _kv_tree(config, _pairing(), target)


def _ep_model_config() -> Any:
    """The target's config, as the EP builder reads it.

    The checkpoint's numbers: 128 routed experts four per token on a 6144-wide
    residual, and the mixed NVFP4-routed / FP8-shared quantization whose shared
    expert cannot be stacked with the packed routed ones.
    """
    return SimpleNamespace(
        dtype=DType.bfloat16,
        hidden_size=6144,
        num_experts_per_tok=4,
        n_routed_experts=128,
        n_shared_experts=1,
        quant_config=SimpleNamespace(
            is_nvfp4=True,
            shared_experts_use_quant=lambda dtype: False,
        ),
    )


def _ep_config(
    pipeline_config: Any,
    ep_size: int,
    n_devices: int,
    model_config: Any,
) -> EPConfig:
    """Runs the config's own expert-parallel table on the fixture's stand-in.

    The fused build asks ``MistralLarge4Config.expert_parallel_config``, so
    this reaches the same method through a stand-in config: the tail
    arithmetic below is checked against the production decision table rather
    than against a copy of it.
    """
    return MistralLarge4Config.expert_parallel_config(
        model_config,
        ModuleRuntime(
            # The table reads the mesh's device count alone, so it is sized
            # with host devices: this target touches no accelerator.
            mesh=DeviceMesh(
                tuple(CPU() for _ in range(n_devices)),
                (n_devices,),
                ("tp",),
            ),
            data_parallel_degree=pipeline_config.model.data_parallel_degree,
            max_batch_input_tokens=(
                pipeline_config.runtime.max_batch_input_tokens
            ),
            max_batch_total_tokens=None,
            ep_size=ep_size,
            ep_use_allreduce=pipeline_config.runtime.ep_use_allreduce,
        ),
    )


def _deployment_ep_config(checkpoint: Path) -> EPConfig:
    """The expert-parallel config the deployment's build creates.

    It is the production builder's, not a restatement of it: the arm
    ``gen_mef --ep-size 8 --ep-use-allreduce`` exports, every rank a
    participant, 128 routed experts, four per token.
    """
    return _ep_config(
        _pipeline_config(checkpoint), DEVICES, DEVICES, _ep_model_config()
    )


def _target(ep_config: EPConfig | None) -> Any:
    """A built target as the adapter reads it: only its decoder's EP config.

    Building the real decoder would add nothing these checks read, so a
    stand-in of its class carries the one attribute the adapter reads. It is
    untyped, as ``_driver_call``'s target is: the adapters' facade types a
    target as a graph-API module.
    """
    target = MagicMock(spec=MistralLarge4Decoder)
    target.model = SimpleNamespace(ep_config=ep_config)
    return target


def _input_spec(checkpoint: Path, target: Any) -> SpecDecodeInputTypeSpec:
    """The spec the fused graph's signature is declared from.

    Built through the production helper ``_driver_call`` uses, so a variation
    point it stops passing fails here instead of only in a served boot.
    """
    config = _pipeline_config(checkpoint)
    thinking = (
        config.runtime.reasoning_parser is not None
        and spec_adapters.relaxed_thinking_acceptance(ARCH)
    )
    return _input_type_spec(
        config,
        _devices(),
        ARCH,
        target,
        distributed=False,
        include_signal_buffers=True,
        trace_owns_signal_buffers=True,
        signal_buffer_index=spec_adapters.signal_buffer_index(ARCH),
        thinking=thinking,
        vision=False,
        ep_tail_arity=len(spec_adapters.ep_input_types(ARCH, target)),
    )


def _named_inputs(checkpoint: Path, *, ep: bool = True) -> Any:
    """The fused graph's inputs, named by group as the export records them.

    Args:
        checkpoint: The stand-in checkpoint directory.
        ep: Whether the build runs expert parallelism.
    """
    config = _pipeline_config(checkpoint)
    target = _target(_deployment_ep_config(checkpoint) if ep else None)
    kv = _tree(checkpoint)
    # A proposer's declarations are all the driver's signature reads of it, and
    # its stub verify is never called: only the inputs are asked for.
    proposer = SimpleNamespace(
        block_size=3,
        mask_token_id=0,
        samples_from_anchor=True,
        supports_zero_draft_rows=False,
    )
    driver = BlockDriver(
        cast(Any, lambda batch: None),
        cast(Any, proposer),
        target_model=cast(Any, SimpleNamespace()),
        draft_model=cast(Any, SimpleNamespace()),
        input_spec=_input_spec(checkpoint, target),
        speculative_config=config.speculative,
        enable_structured_output=config.needs_bitmask_constraints,
        ep_input_types=spec_adapters.ep_input_types(ARCH, target),
    )
    named = driver.input_tree(kv, ep=spec_adapters.ep_input_tree(ARCH, target))
    assert named is not None, "every input of the fused graph is named"
    # The signature is the tree's leaves, in order.
    assert [str(t) for t in max_tree.leaves(named)] == [
        str(t) for t in driver.input_types(kv)
    ]
    return named


def test_an_export_keeps_only_the_drafters_window(checkpoint: Path) -> None:
    """In an artifact the drafter's cache is the window its checkpoint's
    ``mtp.ragged_attention`` declares, replayed; MAX Serve keeps the whole
    cache."""
    for export, window in [(True, 2048), (False, None)]:
        draft = _tree(checkpoint, export=export).children["draft"]
        assert isinstance(draft, KVCacheParams)
        assert (draft.window_size, draft.replayed_window) == (window, export)


def test_the_named_inputs_hold_the_kv_tree_and_the_ep_payload(
    checkpoint: Path,
) -> None:
    """The ``kv`` group holds the target's leaves, then the drafter's.

    An EP build adds the target's collectives as one ``ep_payload`` group
    beside the KV tree, and EP8 at one attention replica adds none of the
    data-parallel groups. A build without EP names no payload.
    """
    target = _target(_deployment_ep_config(checkpoint))
    named = _named_inputs(checkpoint)
    kv = named["kv"]
    assert list(kv) == ["target", "draft"]
    assert list(kv["target"]) == [ROPE_MLA_GROUP, NOPE_MLA_GROUP, INDEXER_GROUP]
    assert kv["draft"][0].kv_blocks.dtype == DType.bfloat16

    payload = named["ep"]
    assert isinstance(payload, EPPayload)
    assert [str(t) for t in max_tree.leaves(payload)] == [
        str(t)
        for t in max_tree.leaves(spec_adapters.ep_input_tree(ARCH, target))
    ]
    assert _input_spec(checkpoint, target).ep_tail, "beside the KV tree"
    for group in (
        "host_input_row_offsets",
        "data_parallel_splits",
        "batch_context_lengths",
    ):
        assert group not in named, group

    assert "ep" not in _named_inputs(checkpoint, ep=False)
    assert not _input_spec(checkpoint, _target(None)).ep_tail


def test_the_adapter_declares_the_block_abi() -> None:
    """The declarations the named inputs above depend on.

    The rope layers' latent is the driver's primary leaf, the acceptance never
    relaxes into a reasoning phase, and a sampled draft proposal is refused
    rather than silently served greedily.
    """
    arch = _pairing().adapter_arch
    assert arch == ARCH
    assert spec_adapters.primary_kv(arch, "dspark") == ROPE_MLA_GROUP
    assert spec_adapters.verify_takes_prefill_rows(arch, "dspark", None)
    assert not spec_adapters.relaxed_thinking_acceptance(arch)
    assert not spec_adapters.prepares_every_batch(arch)
    spec_adapters.check(
        arch,
        SpeculativeConfig(
            speculative_method="dspark", num_speculative_tokens=3
        ),
        True,
    )
    with pytest.raises(ValueError, match="argmax"):
        spec_adapters.check(
            arch,
            SpeculativeConfig(
                speculative_method="dspark",
                num_speculative_tokens=3,
                draft_proposal="sampled",
            ),
            True,
        )


def test_the_draft_architecture_resolves_from_the_targets_checkpoint() -> None:
    """``checkpoint_drafts`` names a draft arch that builds its own module.

    Spec decoding finds the in-checkpoint drafter only through the target's
    mapping, and pairs it only if that arch builds a module itself (no pipeline
    model, a ``build_module`` of its own).
    """
    assert dict(mistral_large4_modulev3_arch.checkpoint_drafts) == {
        "dspark": "DSparkMistralLarge4DraftModel"
    }
    arch = spec_decode_architecture(
        "MistralLarge4ForConditionalGeneration",
        "dspark",
        None,
        prefer_module_v3=True,
    )
    assert arch is not None
    assert arch.name == "MistralLarge4ForConditionalGeneration_ModuleV3+dspark"
    assert arch.spec_decode_graph_names["dspark"] == (
        "UnifiedDSparkMistralLarge4Module"
    )
    # Only the ``_ModuleV3`` spelling is registered: a draft lookup that does
    # not prefer it resolves through the registry's single-variant fallback, so
    # ``checkpoint_drafts``' bare name still finds the arch.
    draft = ARCH_LOOKUP.find("DSparkMistralLarge4DraftModel")
    assert draft is not None
    assert draft.name == "DSparkMistralLarge4DraftModel_ModuleV3"
    resolved = ARCH_LOOKUP.find(draft.name)
    assert resolved is not None and resolved.name == draft.name


def test_the_fused_graph_takes_no_image_rows() -> None:
    """The DSpark pairing declares images, but its graph takes no image rows.

    The target encodes images for a pairing, so the fused architecture keeps
    its modalities, as every such pairing does. The adapter keeps the image
    rows out of the fused graph, because the verify scores text only. Only
    Mach serves the pairing, from an export that holds no vision graph.
    """
    fused = spec_decode_architecture(
        "MistralLarge4ForConditionalGeneration",
        "dspark",
        None,
        prefer_module_v3=True,
    )
    assert fused is not None
    assert (
        fused.input_modalities == mistral_large4_modulev3_arch.input_modalities
    )
    assert fused.mach_only
    assert not spec_adapters.takes_vision_inputs(ARCH, "dspark", None)


def test_the_target_pins_the_dspark_block_width() -> None:
    """The checkpoint's block width is the draft width, and nothing else is.

    The target's latent leaf and the drafter's reserve the same number of draft
    slots per step, and a cache tree refuses two leaves that disagree
    (``_agreed_pool``: ``cache_params.py``). An unset
    ``--num-speculative-tokens`` therefore has to resolve to the block's width
    through this hook rather than stay unset -- a target leaf at zero against a
    drafter at three is the refusal -- and a narrower step has to be refused
    here, where the message can say why.
    """
    width = mistral_large4_modulev3_arch.checkpoint_draft_width
    assert width is not None
    unset = SpeculativeConfig(speculative_method="dspark")
    assert unset.num_speculative_tokens is None
    assert width(unset, None, None) == 3
    named = SpeculativeConfig(
        speculative_method="dspark", num_speculative_tokens=3
    )
    assert width(named, None, None) == 3
    with pytest.raises(ValueError, match="drafts exactly"):
        width(
            SpeculativeConfig(
                speculative_method="dspark", num_speculative_tokens=1
            ),
            None,
            None,
        )
    # The fused architecture is the base's, renamed, so the pairing the pipeline
    # actually builds carries the hook too.
    fused = spec_decode_architecture(
        "MistralLarge4ForConditionalGeneration",
        "dspark",
        None,
        prefer_module_v3=True,
    )
    assert fused is not None
    assert fused.checkpoint_draft_width is width
