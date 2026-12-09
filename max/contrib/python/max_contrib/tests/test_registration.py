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

"""Checks that ``max[contrib]`` registers its architectures with MAX.

``max_contrib`` is a dependency of this test rather than of MAX itself, which
is what an installed ``max-contrib`` distribution does at runtime: MAX imports
the module by name while it builds its registry, and this test's import of
:mod:`max.pipelines` runs that discovery.
"""

from __future__ import annotations

import subprocess
import sys

import max_contrib
import pytest
from max.pipelines import PIPELINE_REGISTRY, SupportedArchitecture
from max.pipelines.lib.arch_lookup import ArchLookup
from max.pipelines.modeling.types import PipelineTask
from max_contrib.architectures import ARCHITECTURES
from max_contrib.architectures.gemma3 import gemma3_arch
from max_contrib.architectures.qwen3 import qwen3_arch, qwen3_moe_arch

_TEXT = PipelineTask.TEXT_GENERATION
_EMBEDDINGS = PipelineTask.EMBEDDINGS_GENERATION

_COMMUNITY = [
    ("Gemma3ForCausalLM", gemma3_arch),
    ("Qwen3ForCausalLM", qwen3_arch),
    ("Qwen3MoeForCausalLM", qwen3_moe_arch),
]


def _preferred(
    name: str, task: PipelineTask = _TEXT
) -> SupportedArchitecture | None:
    """Resolves a name the way ``max serve`` does by default."""
    return PIPELINE_REGISTRY.retrieve_architecture(
        name, prefer_module_v3=True, task=task
    )


@pytest.mark.parametrize(
    ("name", "arch"), _COMMUNITY, ids=[name for name, _ in _COMMUNITY]
)
def test_registry_resolves_community_architecture(
    name: str, arch: SupportedArchitecture
) -> None:
    """The community declaration is the one the registry holds."""
    assert PIPELINE_REGISTRY.retrieve_architecture(name, task=_TEXT) is arch


def test_default_serving_resolves_community_text_architectures() -> None:
    """A no-flag ``max serve`` resolves the community architecture.

    MAX asks for the newer architecture name first. Qwen3 text has one
    implementation, under the base name, so its text lookup falls back to the
    base name, where the task sets it apart from the built-in embeddings
    architecture of the same name. Gemma 3's newer
    implementation stays in the built-in tree, so default serving selects it
    and the community declaration answers the base name.
    """
    assert _preferred("Qwen3ForCausalLM") is qwen3_arch
    assert _preferred("Qwen3MoeForCausalLM") is qwen3_moe_arch
    preferred_gemma3 = _preferred("Gemma3ForCausalLM")
    assert preferred_gemma3 is not None
    assert preferred_gemma3.task is _TEXT
    assert (
        PIPELINE_REGISTRY.retrieve_architecture("Gemma3ForCausalLM", task=_TEXT)
        is gemma3_arch
    )


def test_auto_detected_task_is_text_generation() -> None:
    """The serve path's task detection still lands on text generation."""
    assert PIPELINE_REGISTRY.retrieve_pipeline_task("Qwen3ForCausalLM") is _TEXT


def test_qwen3_embeddings_lookup_is_preserved() -> None:
    """A community text registration must not take over the embeddings route."""
    arch = _preferred("Qwen3ForCausalLM", _EMBEDDINGS)
    assert arch is not None
    assert arch.task is _EMBEDDINGS


def test_custom_architectures_loader_registers_the_package() -> None:
    """``--custom-architectures max_contrib`` accepts the same package."""
    expected = [gemma3_arch, qwen3_arch, qwen3_moe_arch]
    # ``ARCHITECTURES`` resolves through the module's ``__getattr__``.
    assert getattr(max_contrib, "ARCHITECTURES") == expected  # noqa: B009
    assert ARCHITECTURES == expected

    # Auto-discovery already registered this package in the global table, so
    # the loader's effect is only visible in a table that starts empty.
    lookup = ArchLookup()
    assert not lookup.architectures
    lookup.import_custom_architectures(["max_contrib"])
    assert lookup.resolve("Qwen3ForCausalLM", _TEXT) is qwen3_arch
    assert lookup.resolve("Qwen3MoeForCausalLM", _TEXT) is qwen3_moe_arch
    assert lookup.resolve("Gemma3ForCausalLM", _TEXT) is gemma3_arch


def test_importing_max_loads_one_family_at_a_time() -> None:
    """MAX discovers the package and loads one family at a time.

    Resolving a Qwen3 architecture must not import Gemma 3, whose own import
    can fail independently.
    """
    script = (
        "import sys\n"
        "from max.pipelines import PIPELINE_REGISTRY\n"
        "from max.pipelines.modeling.types import PipelineTask\n"
        "assert 'max_contrib' in sys.modules, 'max_contrib not discovered'\n"
        "families = [\n"
        "    m for m in sys.modules\n"
        "    if m.startswith('max_contrib.architectures.')\n"
        "]\n"
        "assert not families, families\n"
        "PIPELINE_REGISTRY.retrieve_architecture(\n"
        "    'Qwen3ForCausalLM', task=PipelineTask.TEXT_GENERATION\n"
        ")\n"
        "assert 'max_contrib.architectures.qwen3' in sys.modules\n"
        "assert 'max_contrib.architectures.gemma3' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)
