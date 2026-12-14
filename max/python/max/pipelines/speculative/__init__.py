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
"""Speculative decoding pipelines and configuration for MAX."""

from .config import (
    MAGIC_DRAFT_TOKEN_ID,
    SpeculativeConfig,
    SpeculativeMethod,
    VerifyWidthRange,
    artifact_draft_window,
)
from .draft_weights import (
    NO_ALIASES,
    DraftAliases,
    validate_draft_state_dict,
)
from .drafter_export import DrafterExport, sampleable_vocab_size
from .ragged_token_merger import RaggedTokenMerger, ragged_token_merger
from .spec_input_types import (
    SpecDecodeGraphInputs,
    SpecDecodeInputTypeSpec,
    build_spec_decode_input_types,
    decode_spec_decode_input_values,
)

__all__ = [
    "MAGIC_DRAFT_TOKEN_ID",
    "NO_ALIASES",
    "DraftAliases",
    "DrafterExport",
    "RaggedTokenMerger",
    "SpecDecodeGraphInputs",
    "SpecDecodeInputTypeSpec",
    "SpeculativeConfig",
    "SpeculativeMethod",
    "VerifyWidthRange",
    "artifact_draft_window",
    "build_spec_decode_input_types",
    "decode_spec_decode_input_values",
    "ragged_token_merger",
    "sampleable_vocab_size",
    "validate_draft_state_dict",
]
