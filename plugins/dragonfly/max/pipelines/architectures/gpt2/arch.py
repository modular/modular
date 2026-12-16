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

"""GPT-2 architecture registration for the Dragonfly serving path.

Registered out-of-tree via the ``ARCHITECTURES`` list, which the pipeline
registry imports through ``--custom-architectures``. The architecture name
matches HuggingFace's ``config.json`` ``architectures[0]`` for
``openai-community/gpt2`` (``GPT2LMHeadModel``), so model resolution works
without any monorepo registry edit.
"""

from __future__ import annotations

from max.graph.weights import WeightsFormat
from max.pipelines.context import TextContext
from max.pipelines.lib import SupportedArchitecture, TextTokenizer
from max.pipelines.modeling.types import PipelineTask

from . import weight_adapters
from .model import GPT2PipelineModel
from .model_config import GPT2Config

gpt2_arch = SupportedArchitecture(
    name="GPT2LMHeadModel",
    example_repo_ids=["openai-community/gpt2"],
    default_encoding=GPT2Config.DEFAULT_ENCODING,
    # Dragonfly matmul/MHA kernels are fp16-only; bf16 fails graph compile.
    supported_encodings=GPT2Config.SUPPORTED_ENCODINGS,
    pipeline_model=GPT2PipelineModel,
    tokenizer=TextTokenizer,
    context_type=TextContext,
    default_weights_format=WeightsFormat.safetensors,
    multi_gpu_supported=False,
    weight_adapters={
        WeightsFormat.safetensors: weight_adapters.convert_safetensor_state_dict,
    },
    task=PipelineTask.TEXT_GENERATION,
    config=GPT2Config,
)

ARCHITECTURES = [gpt2_arch]
