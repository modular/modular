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
"""The Ricursive architecture.

A hybrid decoder interleaving sliding-window and full attention layers.
"""

from .arch import ricursiveforcausallm_arch
from .model_config import RicursiveConfig

__all__ = ["RicursiveConfig", "ricursiveforcausallm_arch"]

# The registry contract for custom architectures.
ARCHITECTURES = [ricursiveforcausallm_arch]
