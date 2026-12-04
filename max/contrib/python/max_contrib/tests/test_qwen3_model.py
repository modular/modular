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

"""Checks the Qwen3 MoE pipeline model narrows to its own inputs."""

from __future__ import annotations

from unittest.mock import Mock

from max.driver import Buffer
from max.dtype import DType
from max_contrib.architectures.qwen3 import Qwen3Model
from max_contrib.architectures.qwen3.inputs import Qwen3Inputs


def test_prepare_initial_token_inputs_returns_qwen3_inputs() -> None:
    """A Qwen3 batch must come back as ``Qwen3Inputs``.

    ``Qwen3Model`` inherits ``LlamaModelBase``, whose narrowing asserts
    ``Llama3Inputs``, while ``Qwen3BatchProcessor`` returns ``Qwen3Inputs`` for
    every ``Qwen3MoeForCausalLM`` request. The model must narrow to its own
    inputs instead.
    """
    inputs = Qwen3Inputs(
        tokens=Buffer.zeros((1,), dtype=DType.int64),
        input_row_offsets=Buffer.zeros((2,), dtype=DType.int64),
        signal_buffers=[],
        return_n_logits=Buffer.zeros((1,), dtype=DType.int64),
    )
    processor = Mock()
    processor.prepare_initial_token_inputs.return_value = inputs

    # __init__ compiles the model, which needs weights and devices; the
    # preparation path only reads the wired batch processor.
    model = object.__new__(Qwen3Model)
    model._batch_processor = processor

    assert model.prepare_initial_token_inputs([]) is inputs
