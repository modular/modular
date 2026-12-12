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
"""Output struct for the FLUX.2 executors."""

from __future__ import annotations

from dataclasses import dataclass

from max.driver import Buffer
from max.pipelines.modeling.base import TensorStruct


@dataclass(frozen=True)
class Flux2ExecutorOutputs(TensorStruct):
    """Structured outputs from Flux2 execution."""

    images: Buffer
    """Decoded images, shape ``(B, H, W, C)`` uint8.

    Buffer may be device-resident on return -- the caller is responsible
    for host transfer via ``.to(cpu)`` when needed.
    """
