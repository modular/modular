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
"""Call contract shared by the cascade model workers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TypeAlias

import numpy as np
import numpy.typing as npt
from max.experimental.cascade.core import MaybeAsync, ResultIter, Worker
from max.experimental.cascade.interfaces.gen_ai import (
    GenAIStreamMetadata,
    TextGenOptions,
)
from pydantic import InstanceOf

__all__ = ["Int32Array", "ModelWorker", "TokenStreamItem"]

Int32Array = npt.NDArray[np.int32]

# pydantic has no schema for a numpy array, so a batch validates by
# isinstance. That lets a ResultIter rebuild the metadata packet from a dict.
# The class is the bare ``np.ndarray`` because pydantic_core 2.50 rejects a
# parameterized alias such as ``NDArray[np.int32]`` as an isinstance target.
TokenStreamItem: TypeAlias = InstanceOf[np.ndarray] | GenAIStreamMetadata
"""One item of a model worker's stream: a batch of generated token ids, or
the request's :class:`GenAIStreamMetadata`."""


class ModelWorker(Worker, ABC):
    """Base class and call contract shared by the model workers.

    The common text-generation pipeline constructs a subclass as
    ``cls(config)`` with the :class:`~max.pipelines.lib.PipelineConfig`.
    """

    @abstractmethod
    async def decode(
        self,
        options: MaybeAsync[TextGenOptions],
        tokens: MaybeAsync[Int32Array],
        /,
    ) -> ResultIter[TokenStreamItem]:
        """Streams the token ids generated for a tokenized prompt, in order.

        A worker that measures facts about the request, such as the prompt
        tokens the prefix cache served, sends them in one
        :class:`GenAIStreamMetadata` ahead of its tokens, so a consumer that
        stops early still gets them. The token ids end with the first of
        *options*' ``stop_token_ids``, kept, unless ``ignore_eos`` is set.
        """
        ...
