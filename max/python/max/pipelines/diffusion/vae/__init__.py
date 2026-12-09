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
"""FLUX.2 VAE (``AutoencoderKLFlux2``) for diffusion pipelines.

The :class:`Vae` Module owns both encoder and decoder plus the shared
per-channel batch-norm statistics, and exposes the two halves as
:meth:`Vae.encode` / :meth:`Vae.decode` rather than a single ``forward``.
See :doc:`/max/docs/internal/ModuleBestPractices` for why the
two halves live on one Module (MXF-460).

The package sits outside any architecture package, so a pipeline can use it
without importing another model's package. The FLUX.2 ModuleV3 pipeline
uses it.

The package is self-contained: the supporting building blocks
(``Encoder``, ``Decoder``, ``DownEncoderBlock2D`` and so on), the per-layer
modules (``Downsample2D``, ``ResnetBlock2D``, ...), and the config class
live alongside ``Vae``.
"""

from .vae import Vae

__all__ = ["Vae"]
