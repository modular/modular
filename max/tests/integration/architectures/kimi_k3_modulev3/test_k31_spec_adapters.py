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
"""What the K3.1 speculative adapter records, without building a graph."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from max.dtype import DType
from max.nn._graph_ops.state_space import kimi_delta
from max.pipelines.speculative import spec_adapters

_TARGET = "KimiK31ForConditionalGeneration_ModuleV3"
_METHOD = "dspark"


def test_k31_prepares_every_batch_and_records_mixed_verify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch preparation and both mixed-verify records are on, on gfx950.

    The tower's own batch processor packs a batch for the fused graph, so the
    adapter prepares every batch: a K3.1 pair built on one device would
    otherwise fall back to the plain ragged inputs, which cannot carry its
    drafts. Both mixed-verify records are on too: the fused KDA verify ops
    commit prompt rows at their last real token on the gfx950 chunk pipeline
    while keeping uniform decode-only verify steps on the single-launch kernel.
    """
    assert spec_adapters.prepares_every_batch(_TARGET)

    monkeypatch.setattr(kimi_delta, "accelerator_api", lambda: "hip")
    monkeypatch.setattr(
        kimi_delta, "accelerator_architecture_name", lambda: "gfx950"
    )
    target_config = SimpleNamespace(
        model=SimpleNamespace(kda_head_dim=128, kda_gate_lower_bound=-5.0),
        recurrent_state_dtype=DType.float32,
    )
    assert spec_adapters.verify_takes_prefill_rows(
        _TARGET, _METHOD, target_config
    )
    assert spec_adapters.verify_commits_long_rows(_TARGET, _METHOD)
