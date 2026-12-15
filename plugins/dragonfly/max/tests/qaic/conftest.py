# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Pytest config for the qaic GPT-2 tests. Two opt-in flags, scoped to
``test_gpt2.py`` only:

- ``--ci``: run the long-prompt test only as ``(xl, 336)``, not the full
  model-size x prompt-size product. And the unfused and tiny-block tests.
  Deselects the device-graph test, which fails in the device-graph
  collective runtime since #99449.
- ``--bench``: deselect the correctness-only unfused and tiny-block tests so
  a benchmark run executes only the long-prompt perf test.
"""

from __future__ import annotations

import pytest

# The hooks below only touch this file (safe if the whole dir is collected).
_OWNED_TEST_FILE = "test_gpt2.py"
# The single (model_size, size) the ``--ci`` matrix runs.
_CI_COMBO = ("xl", 336)
# Tests deselected under each flag (by function name).
_EXCLUDED = {
    "--ci": frozenset({"test_gpt2_dragonfly_long_prompt_device_graph"}),
    "--bench": frozenset(
        {
            "test_gpt2_dragonfly_float16_bin_unfused",
            "test_gpt2_tiny_block_unfused_attention",
        }
    ),
}


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--ci",
        action="store_true",
        help="Long-prompt test: run only (xl, 336).",
    )
    parser.addoption(
        "--bench",
        action="store_true",
        help="Deselect correctness-only tests (benchmark runs).",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Deselect the tests excluded by each flag that is set."""
    excluded_names = frozenset().union(
        *(names for flag, names in _EXCLUDED.items() if config.getoption(flag))
    )
    if not excluded_names:
        return
    kept, dropped = [], []
    for it in items:
        excluded = (
            it.path.name == _OWNED_TEST_FILE
            and it.originalname in excluded_names
        )
        (dropped if excluded else kept).append(it)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrize the long-prompt test over ``(model_size, size)``."""
    if metafunc.definition.path.name != _OWNED_TEST_FILE:
        return
    if not {"model_size", "size"} <= set(metafunc.fixturenames):
        return
    mod = metafunc.module
    combos = (
        [_CI_COMBO]
        if metafunc.config.getoption("--ci")
        else [(m, s) for m in mod._GPT2_MODELS for s in mod._LONG_PROMPT_SIZES]
    )
    metafunc.parametrize(
        "model_size, size", combos, ids=[f"{m}-{s}" for m, s in combos]
    )
