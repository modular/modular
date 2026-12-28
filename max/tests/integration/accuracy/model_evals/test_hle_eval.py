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
"""Tests for hle_eval's summary."""

from pathlib import Path

import eval_common
import hle_eval
import pytest

ROWS = [
    {
        "prompt_index": 0,
        "correct": True,
        "finish_reason": "stop",
        "attempts": 1,
    },
    {
        "prompt_index": 1,
        "correct": True,
        "finish_reason": "stop",
        "attempts": 2,
    },
    {"prompt_index": 2, "correct": False, "error": "HTTP 500", "attempts": 4},
]


def test_score_reports_errors_and_retried() -> None:
    summary = hle_eval.score(ROWS, total=3)
    assert summary["errors"] == 1
    assert summary["retried"] == 2
    assert summary["correct"] == 2


def test_a_remaining_error_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(eval_common, "MAX_ERROR_RATE", 0.0)
    with pytest.raises(SystemExit):
        eval_common.dump_score(str(tmp_path), hle_eval.score(ROWS, total=3))
    eval_common.dump_score(str(tmp_path), hle_eval.score(ROWS[:2], total=2))
