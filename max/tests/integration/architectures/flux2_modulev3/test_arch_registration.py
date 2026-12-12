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
"""CPU tests for the FLUX.2 ModuleV3 architecture registrations."""

from __future__ import annotations

from max.pipelines.architectures import register_all_models
from max.pipelines.lib.arch_lookup import ARCH_LOOKUP
from max.pipelines.modeling.types import PipelineTask

register_all_models()


def test_klein_prefers_module_v3() -> None:
    """``prefer_module_v3=True`` resolves the Klein ModuleV3 arch."""
    arch = ARCH_LOOKUP.find(
        "Flux2KleinPipeline",
        prefer_module_v3=True,
        task=PipelineTask.PIXEL_GENERATION,
    )
    assert arch is not None
    assert arch.name == "Flux2KleinPipeline_ModuleV3"


def test_klein_no_prefer_resolves_v2() -> None:
    """``prefer_module_v3=False`` keeps the V2 Klein arch."""
    arch = ARCH_LOOKUP.find(
        "Flux2KleinPipeline",
        prefer_module_v3=False,
        task=PipelineTask.PIXEL_GENERATION,
    )
    assert arch is not None
    assert arch.name == "Flux2KleinPipeline"


def test_dev_prefers_module_v3() -> None:
    """``prefer_module_v3=True`` resolves the dev ModuleV3 arch."""
    arch = ARCH_LOOKUP.find(
        "Flux2Pipeline",
        prefer_module_v3=True,
        task=PipelineTask.PIXEL_GENERATION,
    )
    assert arch is not None
    assert arch.name == "Flux2Pipeline_ModuleV3"


def test_dev_no_prefer_resolves_v2() -> None:
    """``prefer_module_v3=False`` keeps the V2 dev arch."""
    arch = ARCH_LOOKUP.find(
        "Flux2Pipeline",
        prefer_module_v3=False,
        task=PipelineTask.PIXEL_GENERATION,
    )
    assert arch is not None
    assert arch.name == "Flux2Pipeline"


def test_klein_v3_pipeline_model_is_executor() -> None:
    """The Klein V3 arch's pipeline_model is the component-graph executor."""
    arch = ARCH_LOOKUP.find(
        "Flux2KleinPipeline",
        prefer_module_v3=True,
        task=PipelineTask.PIXEL_GENERATION,
    )
    assert arch is not None
    assert arch.pipeline_model is not None
    assert arch.pipeline_model.__name__ == "Flux2KleinExecutor"
    # Registry reads this for the tokenizer default; the tokenizer
    # overrides it to 4 for distilled klein checkpoints.
    assert (
        getattr(arch.pipeline_model, "default_num_inference_steps", None) == 28
    )
