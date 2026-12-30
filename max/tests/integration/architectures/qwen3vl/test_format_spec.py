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

"""Tests for the FormatSpec the Qwen3-VL architectures name per checkpoint."""

from __future__ import annotations

from pathlib import Path

import pytest
from max.pipelines.architectures.qwen3vl_moe import arch
from max.pipelines.architectures.qwen3vl_moe.arch import qwen3vl_format_spec
from max.pipelines.weights.hf_utils import HuggingFaceRepo

QWEN3_VL = Path(arch.__file__).parent / "formatspec.json"


# The document describes the Instruct checkpoints' JSON-in-tags tool calls and
# declares no reasoning markers, so the Thinking checkpoints take the Python
# reasoning parser instead.
@pytest.mark.parametrize(
    ("checkpoint", "expected"),
    [
        ("Qwen/Qwen3-VL-4B-Instruct-FP8", QWEN3_VL),
        ("Qwen/Qwen3-VL-30B-A3B-Instruct-FP8", QWEN3_VL),
        ("Qwen/Qwen3-VL-32B-Thinking", None),
        ("Qwen/Qwen3-VL-235B-A22B-Thinking", None),
        # The final path component decides a local checkpoint: a directory
        # named Thinking above it, or an unofficial copy under another name,
        # leaves the answer alone.
        ("thinking/Qwen3-VL-4B-Instruct-FP8", QWEN3_VL),
        ("my-org/Qwen3-VL-4B-Instruct", QWEN3_VL),
        ("instruct/Qwen3-VL-32B-Thinking", None),
        # A trailing slash is still the same final component.
        ("models/Qwen3-VL-4B-Instruct/", QWEN3_VL),
    ],
)
def test_the_spec_covers_the_instruct_checkpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checkpoint: str,
    expected: Path | None,
) -> None:
    (tmp_path / checkpoint).mkdir(parents=True)
    # The callable reads the repo id its caller passes, and the pytest tmp
    # directory is named after this test, so a chdir keeps that name out of
    # the id; only the checkpoint's own components are under test.
    monkeypatch.chdir(tmp_path)
    document = qwen3vl_format_spec(HuggingFaceRepo(checkpoint))
    assert document == expected
    assert document is None or document.is_file()


def test_both_architectures_name_the_spec() -> None:
    # The dense architecture inherits its fields through dataclasses.replace,
    # so it can drop the callable without any other test noticing.
    assert arch.qwen3vl_arch.format_spec is qwen3vl_format_spec
    assert arch.qwen3vl_moe_arch.format_spec is qwen3vl_format_spec
