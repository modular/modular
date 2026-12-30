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
"""A request's response format reaches the model worker's context unchanged.

The scheduler compiles the grammar from ``json_schema`` and the enforcement
state, so these two values are what make constrained decoding happen.
"""

from __future__ import annotations

import json

from max.experimental.cascade.interfaces.gen_ai import TextGenOptions
from max.experimental.cascade.workers.max_model_worker import _structured_output


def test_schema_and_enforcement_state_reach_the_context() -> None:
    options = TextGenOptions(
        response_format={
            "type": "json_schema",
            "json_schema": {
                "type": "object",
                "properties": {"a": {"type": "integer"}},
            },
        }
    )
    schema, state = _structured_output(options)
    assert schema is not None
    assert json.loads(schema) == {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
    }
    assert state.grammar_enforced is True
    assert state.has_json_schema is True
    assert state.requires_structured_output_flag is True


def test_no_response_format_has_no_constraint() -> None:
    schema, state = _structured_output(TextGenOptions())
    assert schema is None
    assert state.grammar_enforced is False
    assert state.has_json_schema is False
