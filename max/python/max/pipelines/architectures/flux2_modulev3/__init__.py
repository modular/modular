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
"""FLUX.2 diffusion architecture.

Dev (``Flux2Pipeline_ModuleV3``) runs through :class:`Flux2Executor`,
which compiles the stages of one ``Module`` tree (:class:`FLUXModule`) as
separate graphs and runs the denoising loop on the host. Klein
(``Flux2KleinPipeline_ModuleV3``) is a host-driven component-graph
executor (:class:`Flux2KleinExecutor`) with one standalone ``Module`` per
component graph.
"""

from .arch import flux2_klein_modulev3_arch, flux2_modulev3_arch
from .flux2_executor import Flux2Executor, FLUXModule
from .flux2_inputs import Flux2ModelInputs
from .flux2_klein_executor import Flux2KleinExecutor

__all__ = [
    "FLUXModule",
    "Flux2Executor",
    "Flux2KleinExecutor",
    "Flux2ModelInputs",
    "flux2_klein_modulev3_arch",
    "flux2_modulev3_arch",
]
