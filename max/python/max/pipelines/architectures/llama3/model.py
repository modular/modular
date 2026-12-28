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
# The shared graph-API Llama3-family base moved to ``llama3_common``; this
# module re-exports it so the ``llama3`` package's own modules and its tests
# keep importing from ``llama3.model``.
"""The Llama3 pipeline model."""

from ..llama3_common.model import Llama3CommonInputs, LlamaModelBase

# Re-exported so existing import paths keep resolving.
Llama3Inputs = Llama3CommonInputs

__all__ = ["Llama3Inputs", "LlamaModelBase"]
