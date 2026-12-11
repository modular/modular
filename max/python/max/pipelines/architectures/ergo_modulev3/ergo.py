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
"""Implements the Ergo model on ModuleV3."""

from __future__ import annotations

from max.nn import Module
from max.pipelines.lib.role_contracts import DecoderInputs, DecoderOutputs

from .model_config import ErgoConfig


class Ergo(Module[[DecoderInputs], DecoderOutputs]):
    """A placeholder for the Ergo text model."""

    def __init__(self, config: ErgoConfig) -> None:
        """Raises, because the text model is not built yet."""
        super().__init__()
        del config
        raise NotImplementedError("The Ergo text model is not built yet.")

    def forward(self, inputs: DecoderInputs) -> DecoderOutputs:
        """Raises, because the text model is not built yet."""
        raise NotImplementedError("The Ergo text model is not built yet.")
