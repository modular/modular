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

"""Provides functions for applying logits processors to model output batches before sampling."""

from __future__ import annotations

from max.driver import Buffer
from max.pipelines.context import TextGenerationContextType
from max.pipelines.context.logit_processors_type import (
    BatchLogitsProcessor,
    BatchProcessorInputs,
    ProcessorInputs,
)


def apply_logits_processors(
    context_batch: list[TextGenerationContextType],
    batch_logits: Buffer,
    batch_processors: list[BatchLogitsProcessor] | None = None,
) -> None:
    """Applies logits processors to a batch of logits.

    Args:
        context_batch: The batch of contexts containing the inputs to the model.
        batch_logits: The model logits, a tensor with shape
            `(N_batch, vocab_size)` in the dtype the model returns.
        logits_processors: List of logits processors to apply to the logits for
            each context in the batch. The length of this list must match the
            number of contexts in the batch.
        batch_processors: List of batch processors to apply to the batch logits.
            These are applied in order after the individual context-level
            processors.
    """
    for i, context in enumerate(context_batch):
        processors = context.sampling_params.logits_processors
        if processors is None:
            continue

        logits = batch_logits[i : i + 1, :]
        assert isinstance(logits, Buffer)
        for processor in processors:
            processor(ProcessorInputs(logits=logits, context=context))

    if batch_processors is not None:
        for batch_processor in batch_processors:
            batch_processor(
                BatchProcessorInputs(
                    logits=batch_logits,
                    context_batch=context_batch,
                )
            )
