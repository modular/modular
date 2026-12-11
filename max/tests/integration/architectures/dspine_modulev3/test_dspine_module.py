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
"""Checks draft registration, checkpoint compatibility, and cache geometry."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from unittest.mock import NonCallableMock, patch

import numpy as np
import pytest
import torch
from block_proposal_fixtures import (
    CHECKED_TENSORS,
    CONFIG_8B,
    CONFIG_27B,
    STORED_TENSORS,
    raw_checkpoint,
)
from max import functional as F
from max._artifact.export import pipeline_speculative_config
from max.driver import CPU, get_virtual_device_count, set_virtual_device_count
from max.dtype import DType
from max.graph import DeviceRef
from max.graph.weights import SafetensorWeights, WeightData, WeightsFormat
from max.nn.kv_cache import MHAKVCacheParams
from max.nn.outputs import ReturnHiddenStates, ReturnLogits
from max.pipelines.architectures.dspine_modulev3 import (
    DSpineDraft,
    DSpineDraftArchConfig,
    dspine_draft_width,
    dspine_modulev3_draft_arch,
    parse_dspine_config,
)
from max.pipelines.architectures.dspine_modulev3.model import (
    _drafter_export,
    configure_dspine_draft,
)
from max.pipelines.lib import KVCacheConfig, SpeculativeConfig
from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext
from max.pipelines.lib.memory_plan import MemoryPlan
from max.pipelines.lib.module_registration import construct_module, device_mesh
from max.pipelines.lib.weight_transform import WeightTransform
from module_fixture import module_config
from safetensors.torch import save_file
from transformers import AutoConfig

_HF_8B = AutoConfig.for_model(**json.loads(CONFIG_8B.read_text()))


def test_the_module_declares_the_checkpoints_tensors() -> None:
    dspine = parse_dspine_config(_HF_8B)
    with F.lazy():
        module = construct_module(
            DSpineDraft, module_config(dspine), device_mesh([CPU()], 1)
        )
        declared = {
            name: (weight.dtype, tuple(int(dim) for dim in weight.shape))
            for name, weight in module.parameters
        }
    stored = {
        name: spec
        for name, spec in STORED_TENSORS.items()
        if name not in CHECKED_TENSORS
    }
    for slot in ("embed_tokens.weight", "lm_head.weight"):
        assert declared.pop(slot) == (
            DType.bfloat16,
            (dspine.vocab_size, dspine.hidden_size),
        )
    assert declared == stored


def test_the_rules_drop_exactly_the_checked_tensors() -> None:
    transform = dspine_modulev3_draft_arch.weight_adapters[
        WeightsFormat.safetensors
    ]
    assert isinstance(transform, WeightTransform)
    placeholder = np.zeros((), dtype=np.float32)
    adapted = transform.apply_data(
        {
            name: WeightData.from_numpy(placeholder, name)
            for name in STORED_TENSORS
        }
    )
    assert set(adapted) == set(STORED_TENSORS) - set(CHECKED_TENSORS)


def _pipeline_config() -> NonCallableMock:
    """The pipeline config a drafter load reads, stubbed to the fixture."""
    pipeline_config = NonCallableMock()
    pipeline_config.artifact_export = False
    pipeline_config.draft_model.huggingface_config = _HF_8B
    pipeline_config.draft_model.max_length = 2048
    return pipeline_config


def _load_context(
    path: Path,
    raw: dict[str, torch.Tensor],
    *,
    device_count: int = 1,
    header_only: bool = False,
    pipeline_config: NonCallableMock | None = None,
) -> ModelLoadContext:
    checkpoint = path / "draft.safetensors"
    save_file(raw, checkpoint)
    if pipeline_config is None:
        pipeline_config = _pipeline_config()
    pipeline_config.draft_model.header_only_weights = header_only
    return ModelLoadContext(
        pipeline_config=pipeline_config,
        weights=SafetensorWeights([checkpoint]),
        adapter=None,
        memory_plan=MemoryPlan(
            planned_max_batch_size=1,
            footprint=0,
            planned_max_length=40960,
        ),
        return_logits=ReturnLogits.LAST_TOKEN,
        return_hidden_states=ReturnHiddenStates.NONE,
        kv_params=MHAKVCacheParams(
            dtype=DType.bfloat16,
            n_kv_heads=8,
            head_dim=128,
            num_layers=5,
            devices=[DeviceRef.CPU(i) for i in range(device_count)],
        ),
    )


@pytest.mark.parametrize("value", [0, 2])
@pytest.mark.parametrize("name", CHECKED_TENSORS[:-1])
def test_configure_refuses_a_wrong_version_scalar(
    tmp_path: Path, name: str, value: int
) -> None:
    raw = raw_checkpoint()
    raw[name].fill_(value)
    context = _load_context(tmp_path, raw)
    with pytest.raises(ValueError, match="Unsupported DSpine"):
        configure_dspine_draft(context, {})


def test_configure_refuses_a_nonzero_terminal(tmp_path: Path) -> None:
    raw = raw_checkpoint()
    raw[CHECKED_TENSORS[-1]].fill_(1)
    context = _load_context(tmp_path, raw)
    with pytest.raises(ValueError, match="Unsupported DSpine"):
        configure_dspine_draft(context, {})


@pytest.mark.parametrize("name", CHECKED_TENSORS)
def test_configure_refuses_a_missing_checked_tensor(
    tmp_path: Path, name: str
) -> None:
    raw = raw_checkpoint()
    del raw[name]
    context = _load_context(tmp_path, raw)
    with pytest.raises(ValueError, match="missing"):
        configure_dspine_draft(context, {})


def test_configure_accepts_the_8b_config_checkpoint(tmp_path: Path) -> None:
    context = _load_context(tmp_path, raw_checkpoint())
    config = configure_dspine_draft(context, {})
    assert config.dspine == parse_dspine_config(_HF_8B)
    assert config.kv_params.devices == [DeviceRef.CPU()]
    assert config.dtype is DType.bfloat16
    assert config.max_seq_len == 2048


def test_the_export_hook_records_the_drafts_contract(
    tmp_path: Path,
) -> None:
    """The record carries the checkpoint's width, taps and block, and the
    export's engine config carries the method and query length."""
    pipeline = _pipeline_config()
    pipeline.draft_model.resolved_weight_paths.return_value = [
        tmp_path / "draft.safetensors"
    ]
    requested = SpeculativeConfig(speculative_method="dspine")
    pipeline.speculative = SpeculativeConfig(
        speculative_method="dspine",
        num_speculative_tokens=dspine_draft_width(requested, _HF_8B, _HF_8B),
    )
    context = _load_context(
        tmp_path, raw_checkpoint(), pipeline_config=pipeline
    )
    config = configure_dspine_draft(context, {})

    export = _drafter_export(context, config)
    engine = pipeline_speculative_config(pipeline, max_batch_size=1)

    assert export.directory == tmp_path
    assert export.target_layer_ids == list(config.target_layer_ids)
    assert export.num_speculative_tokens == 15
    assert export.spec_block_size == 16
    assert engine is not None
    assert engine.speculative_method == "dspine"
    assert engine.draft_query_len == 15


def test_header_only_skips_the_marker_value_checks(tmp_path: Path) -> None:
    raw = raw_checkpoint()
    for name in CHECKED_TENSORS[:-1]:
        raw[name].fill_(0)
    raw[CHECKED_TENSORS[-1]].fill_(1)
    context = _load_context(tmp_path, raw, header_only=True)
    assert configure_dspine_draft(context, {}).max_seq_len == 2048


def test_header_only_still_requires_every_marker(tmp_path: Path) -> None:
    raw = raw_checkpoint()
    del raw[CHECKED_TENSORS[0]]
    context = _load_context(tmp_path, raw, header_only=True)
    with pytest.raises(ValueError, match="missing"):
        configure_dspine_draft(context, {})


@pytest.fixture
def virtual_device_mode() -> Iterator[None]:
    previous = get_virtual_device_count()
    set_virtual_device_count(1)
    try:
        yield
    finally:
        set_virtual_device_count(previous)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        (None, None),
        (CHECKED_TENSORS[0], 0),
        (CHECKED_TENSORS[-1], 1),
        (CHECKED_TENSORS[0], None),
        (CHECKED_TENSORS[-1], None),
    ],
    ids=[
        "valid",
        "wrong_version",
        "nonzero_projection",
        "missing_version",
        "missing_projection",
    ],
)
def test_virtual_device_skips_weight_conversion(
    tmp_path: Path,
    virtual_device_mode: None,
    name: str | None,
    value: int | None,
) -> None:
    raw = raw_checkpoint()
    if name is not None:
        if value is None:
            del raw[name]
        else:
            raw[name].fill_(value)
    context = _load_context(tmp_path, raw)
    with patch.object(
        WeightData, "astype", side_effect=AssertionError("read virtual weight")
    ):
        if name is None:
            assert configure_dspine_draft(context, {}).max_seq_len == 2048
        else:
            reason = "missing" if value is None else "Unsupported DSpine"
            with pytest.raises(ValueError, match=reason) as error:
                configure_dspine_draft(context, {})
            assert name in str(error.value)


def test_configure_refuses_multiple_devices(tmp_path: Path) -> None:
    context = _load_context(tmp_path, raw_checkpoint(), device_count=2)
    with pytest.raises(ValueError, match="exactly one device"):
        configure_dspine_draft(context, {})


@pytest.mark.parametrize(
    ("checkpoint", "window"), [(CONFIG_8B, None), (CONFIG_27B, 8192)]
)
def test_cache_and_rope_cover_the_full_block(
    checkpoint: Path, window: int | None
) -> None:
    hf = AutoConfig.for_model(**json.loads(checkpoint.read_text()))
    pipeline = NonCallableMock()
    pipeline.model.data_parallel_degree = 1
    pipeline.artifact_export = False
    pipeline.speculative.speculative_method = "dspine"
    leaf = DSpineDraftArchConfig.construct_kv_params(
        hf, pipeline, [DeviceRef.CPU()], KVCacheConfig(), DType.float32
    )
    assert leaf.dtype is DType.bfloat16
    assert leaf.window_size == window
    assert leaf.speculative_method is None
    assert leaf.num_draft_tokens == hf.block_size

    config = replace(
        module_config(parse_dspine_config(hf)), kv_params=leaf, max_seq_len=8
    )
    with F.lazy():
        draft = construct_module(DSpineDraft, config, device_mesh([CPU()], 1))
        assert isinstance(draft, DSpineDraft)
        tail = draft.rope.freqs_cis[config.max_seq_len :]
        assert int(tail.shape[0]) >= config.block_size


def test_explicit_block_method_reserves_all_drafts_per_step() -> None:
    cfg = module_config()
    leaf = replace(
        cfg.kv_params,
        speculative_method="dspine",
        num_draft_tokens=cfg.block_size,
    )
    assert leaf.num_draft_tokens_per_step == cfg.block_size
