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
"""Provides the FLUX.2 VAE (``AutoencoderKLFlux2``) for diffusion pipelines.

The :class:`Vae` Module owns the encoder and the decoder. The FLUX.2
ModuleV3 pipeline imports it from this package.

The package sits outside any architecture package, so a pipeline can use it
without importing another model's package.

The package also defines the layers the encoder and the decoder are built
from, and the config class that reads the HuggingFace VAE config. Those
names are not part of the public API: import :class:`Vae` and nothing else
from this package.
"""

from .vae import Vae

__all__ = ["Vae"]
