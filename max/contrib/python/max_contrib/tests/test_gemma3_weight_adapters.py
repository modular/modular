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

"""CPU-only regression tests for Gemma 3 multimodal language weight name remaps."""

from __future__ import annotations

from unittest.mock import NonCallableMock

from max_contrib.architectures.gemma3.weight_adapters import (
    convert_safetensor_language_state_dict,
)


def _weight_stub() -> NonCallableMock:
    w = NonCallableMock()
    w.data.return_value = "stub_weight_data"
    return w


def test_multimodal_language_preserves_hf_qkv_proj_names() -> None:
    """The adapter strips ``language_model.model.`` to ``language_model.``.

    HF checkpoints use ``self_attn.{q,k,v}_proj``, and the adapter passes those
    names through unchanged.
    """
    state_dict = {
        "language_model.model.layers.0.self_attn.q_proj.weight": _weight_stub(),
        "language_model.model.layers.0.self_attn.v_proj.weight": _weight_stub(),
    }

    out = convert_safetensor_language_state_dict(state_dict)  # type: ignore[arg-type]

    assert "language_model.layers.0.self_attn.q_proj.weight" in out
    assert "language_model.layers.0.self_attn.v_proj.weight" in out
