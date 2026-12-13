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
"""Tests when the overlap pipeline runs without overlap."""

import pytest
from max.pipelines.lib.pipeline_variants.overlap_text_generation import (
    overlap_disabled,
)
from max.pipelines.lib.shape_dispatch import StepLimits

_LIMITS = StepLimits(one_row_tokens=128, rows_by_row_tokens={1: 4})


@pytest.mark.parametrize(
    ("disable_overlap", "step_limits", "expected"),
    [
        (False, None, False),
        (True, None, True),
        (False, _LIMITS, True),
        (True, _LIMITS, True),
    ],
)
def test_overlap_is_off_when_asked_or_when_the_graph_declares_step_limits(
    disable_overlap: bool, step_limits: StepLimits | None, expected: bool
) -> None:
    assert overlap_disabled(disable_overlap, step_limits) is expected
