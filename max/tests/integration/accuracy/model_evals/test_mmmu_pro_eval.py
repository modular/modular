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
"""Tests for mmmu_pro_eval's config loop."""

from pathlib import Path
from typing import Any

import mmmu_pro_eval
import pytest
from click.testing import CliRunner


def test_a_failed_config_still_runs_the_next_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []

    def fake_run_config(*args: Any, **kwargs: Any) -> dict[str, Any]:
        hf_config = args[2]
        ran.append(hf_config)
        if hf_config != "vision":
            # What dump_score does when a config is over its error budget.
            raise SystemExit(1)
        return {
            "accuracy": 1.0,
            "output_tokens": [1],
            "stop_ratio": 1.0,
            "non_error_count": 1,
        }

    monkeypatch.setattr(mmmu_pro_eval, "run_config", fake_run_config)
    result = CliRunner().invoke(
        mmmu_pro_eval.main,
        [
            "--base-url=http://localhost:8000",
            "--model=m",
            "--run-standard",
            "--run-vision",
            f"--out-dir={tmp_path}",
        ],
    )

    assert ran == ["standard (10 options)", "vision"]
    assert result.exit_code == 1
