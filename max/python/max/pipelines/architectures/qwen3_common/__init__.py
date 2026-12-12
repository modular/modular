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
"""Qwen3 building blocks shared by built-in and community architectures.

The Qwen3 text architectures live in ``max[contrib]``. Their config, layers,
and text encoder stay in the built-in tree because built-in architectures
import them: InternVL reads :class:`Qwen3Config`, FLUX.2 uses the text encoder,
and the layer benchmarks use the attention and MoE layers. Core never imports
``max_contrib``.
"""

from .model_config import Qwen3Config

__all__ = ["Qwen3Config"]
