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
"""Gemma 3 building blocks shared by built-in and community architectures.

The Gemma 3 text architecture lives in ``max[contrib]``. Its config and layers
stay in the built-in tree because built-in architectures import them: Gemma 4,
Gemma 4 Assistant, and Gemma 3 multimodal read :class:`Gemma3Config` and the
Gemma 3 layers. Core never imports ``max_contrib``.
"""

from .model_config import Gemma3Config

__all__ = ["Gemma3Config"]
