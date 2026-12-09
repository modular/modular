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
"""Inputs for Qwen3 pipeline models."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from max import tree
from max.driver import Buffer
from max.pipelines.architectures.llama3.model import Llama3Inputs


@dataclass
class Qwen3Inputs(Llama3Inputs):
    """The inputs for one Qwen3 step.

    Qwen3 extends Llama 3's inputs: its data-parallel expert-parallel graph
    additionally takes the host row offsets and the EP buffers.
    """

    host_input_row_offsets: Buffer | None = None
    """The row offsets on the host, which the data-parallel graph reads."""

    ep_inputs: tuple[Buffer, ...] = field(default_factory=tuple)
    """The expert-parallel communication buffers, empty without EP."""

    @property
    def buffers(self) -> tuple[Buffer, ...]:
        """The step's buffers, in the graph's input order."""
        base = [self.tokens, self.input_row_offsets, self.return_n_logits]
        if (
            self.host_input_row_offsets is not None
            and self.data_parallel_splits is not None
        ):
            if isinstance(self.data_parallel_splits, Buffer):
                splits_tensor = self.data_parallel_splits
            else:
                splits_array = np.concatenate(
                    [
                        np.array(split, dtype=np.int64)
                        for split in self.data_parallel_splits
                    ]
                )
                splits_tensor = Buffer.from_numpy(splits_array).to(
                    self.tokens.device
                )
            base.extend([self.host_input_row_offsets, splits_tensor])
        return (
            *base,
            *self.signal_buffers,
            *(
                tree.leaves(self.kv_cache_inputs)
                if self.kv_cache_inputs
                else ()
            ),
            *self.ep_inputs,
        )
