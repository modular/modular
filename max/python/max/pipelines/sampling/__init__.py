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

"""Token sampling for MAX pipelines.

It holds the samplers, the logits processors, and the acceptance runners used in
speculative decoding.
"""

from .label_scoring import LabelScorer, LabelScoringGraph
from .logits_processor import apply_logits_processors
from .sampling import (
    RejectionRunner,
    SyntheticRunner,
    TokenSampler,
    TopKSampler,
    build_greedy_acceptance_sampler_graph,
    build_stochastic_acceptance_sampler_graph,
    build_synthetic_acceptance_sampler_graph,
    rejection_runner_registry,
    rejection_sampler,
    rejection_sampler_with_residuals,
    token_sampler,
)
from .sampling_config import (
    DEFAULT_STRUCTURED_OUTPUT_ANY_WHITESPACE,
    DEFAULT_STRUCTURED_OUTPUT_BACKEND,
    SamplingConfig,
    ToolCallPolicy,
)
from .sampling_logits_processor import (
    FrequencyData,
    FusedSamplingProcessor,
    PenaltyInputs,
    SamplerInputs,
    batch_max_k,
    greedy_argmax_suffices,
    top_k_sampling_suffices,
)
from .seeds import request_row_seed

__all__ = [
    "DEFAULT_STRUCTURED_OUTPUT_ANY_WHITESPACE",
    "DEFAULT_STRUCTURED_OUTPUT_BACKEND",
    "FrequencyData",
    "FusedSamplingProcessor",
    "LabelScorer",
    "LabelScoringGraph",
    "PenaltyInputs",
    "RejectionRunner",
    "SamplerInputs",
    "SamplingConfig",
    "SyntheticRunner",
    "TokenSampler",
    "ToolCallPolicy",
    "TopKSampler",
    "apply_logits_processors",
    "batch_max_k",
    "build_greedy_acceptance_sampler_graph",
    "build_stochastic_acceptance_sampler_graph",
    "build_synthetic_acceptance_sampler_graph",
    "greedy_argmax_suffices",
    "rejection_runner_registry",
    "rejection_sampler",
    "rejection_sampler_with_residuals",
    "request_row_seed",
    "token_sampler",
    "top_k_sampling_suffices",
]
