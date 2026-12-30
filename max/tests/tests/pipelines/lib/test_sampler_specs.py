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
"""The sampler graphs group only where the group will actually form.

Grouping skips the session's MEF store, so it has to be off wherever an
artifact would be reused or recorded, and the bitmask sampler's name follows
the group rather than the request for one. Every sampler graph also takes the
model's ``deterministic`` option.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef
from max.pipelines.lib.graph_specs import GraphRole, compile_roles_separately
from max.pipelines.lib.pipeline_variants.text_generation import sampler_specs
from max.pipelines.sampling.sampling_config import SamplingConfig


def _config(
    *,
    precompiled_mefs: Any = None,
    export_mefs: Any = None,
    needs_bitmask: bool = True,
    deterministic: bool = True,
    model_path: str = "org/model",
    artifact_export: bool = False,
) -> Any:
    """A stand-in carrying only the fields `sampler_specs` reads."""
    return SimpleNamespace(
        model=SimpleNamespace(
            deterministic=deterministic,
            model_path=model_path,
            huggingface_model_revision="main",
        ),
        sampling=SamplingConfig(),
        needs_bitmask_constraints=needs_bitmask,
        artifact_export=artifact_export,
        runtime=SimpleNamespace(
            precompiled_mefs=precompiled_mefs, export_mefs=export_mefs
        ),
    )


def _specs(config: Any) -> dict[str, Any]:
    return sampler_specs(
        config, DeviceRef.CPU(), vocab_size=128, logits_dtype=DType.bfloat16
    )


def test_groups_when_no_artifact_is_reused_or_recorded() -> None:
    specs = _specs(_config())
    assert {spec.group for spec in specs.values()} == {"sampler"}
    names = {role: spec.name for role, spec in specs.items()}
    assert names[GraphRole.SAMPLER] != names[GraphRole.SAMPLER_BITMASK]


@pytest.mark.parametrize(
    "overrides",
    [
        {"precompiled_mefs": Path("/tmp/mefs")},
        {"export_mefs": Path("/tmp/mefs")},
    ],
    ids=["precompiled_mefs", "export_mefs"],
)
def test_a_mef_path_turns_grouping_off(overrides: dict[str, Any]) -> None:
    specs = _specs(_config(**overrides))
    assert {spec.group for spec in specs.values()} == {None}
    # The name a store recorded an artifact under must not move.
    assert {spec.name for spec in specs.values()} == {"top_k_sampler"}


def test_a_default_store_turns_grouping_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        InferenceSession, "default_mef_store", object(), raising=False
    )
    specs = _specs(_config())
    assert {spec.group for spec in specs.values()} == {None}
    assert {spec.name for spec in specs.values()} == {"top_k_sampler"}


def test_compiling_roles_separately_turns_grouping_off() -> None:
    """`max export` ignores groups, so naming for one would rename nothing."""
    with compile_roles_separately():
        specs = _specs(_config())
    assert {spec.group for spec in specs.values()} == {None}
    assert {spec.name for spec in specs.values()} == {"top_k_sampler"}


def test_one_variant_still_takes_the_plain_name() -> None:
    specs = _specs(_config(needs_bitmask=False))
    assert list(specs) == [GraphRole.SAMPLER]
    assert specs[GraphRole.SAMPLER].name == "top_k_sampler"


@pytest.mark.parametrize("deterministic", [True, False])
def test_every_sampler_takes_the_deterministic_option(
    deterministic: bool,
) -> None:
    """Only an opt-out names the op's parameter; a default graph names none."""
    specs = _specs(_config(deterministic=deterministic))
    assert len(specs) == 2
    for spec in specs.values():
        (op,) = [
            line
            for line in str(spec.trace()).splitlines()
            if '"sampler.fused_token_sampling"' in line
        ]
        if deterministic:
            assert "deterministic" not in op, op
        else:
            assert "deterministic = false" in op, op


def test_an_exported_decider_samples_with_the_label_gather_graph(
    tmp_path: Path,
) -> None:
    """Its sampler role scores labels, with no bitmask variant beside it.

    MAX Serve keeps the token samplers for a decider and scores its labels
    beside them.
    """
    (tmp_path / "decider_config.json").write_text("{}")
    specs = _specs(_config(model_path=str(tmp_path), artifact_export=True))
    assert list(specs) == [GraphRole.SAMPLER]
    assert specs[GraphRole.SAMPLER].name == "label_scoring"
    served = _specs(_config(model_path=str(tmp_path)))
    assert set(served) == {GraphRole.SAMPLER, GraphRole.SAMPLER_BITMASK}
