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
"""Model inputs for the DeepseekV3 ModuleV3 pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

from max import tree
from max.driver import Buffer
from max.pipelines.lib.output_tail import rows_arguments

from ..deepseekV2_modulev3.inputs import DeepseekV2Inputs


@dataclass
class DeepseekV3Inputs(DeepseekV2Inputs):
    """Inputs the DeepSeek-V3 pipeline feeds its model."""

    batch_context_lengths: list[Buffer] = field(kw_only=True)
    """Host (CPU) page-aligned KV context length, one per DP replica.

    Substituted for the planner's device-resident ``buffer_lengths`` so the
    per-layer ``.to(CPU())`` stays host-to-host and the graph is capturable.
    """

    data_parallel_splits: Buffer | None = field(default=None, kw_only=True)
    input_row_offsets_i64: Buffer | None = field(default=None, kw_only=True)
    ep_inputs: tuple[Buffer, ...] = field(default=(), kw_only=True)

    @property
    def buffers(self) -> tuple[Buffer, ...]:
        """Flat graph inputs in compile ABI order.

        A vision-capable model's graph declares the image-embedding and
        scatter-index inputs after the EP buffers, and the pipeline's vision
        seam finalizes those two fields on every prepared batch -- so they
        ride the ABI tail here whenever they are set. A text-only
        architecture never sets them, and its ABI is unchanged.
        """
        dp_inputs: tuple[Buffer, ...] = ()
        if self.data_parallel_splits is not None:
            assert self.input_row_offsets_i64 is not None
            dp_inputs = (self.data_parallel_splits, self.input_row_offsets_i64)
        vision_inputs: tuple[Buffer, ...] = ()
        if self.vision_embeddings:
            assert self.vision_scatter_indices
            # The graph declares the merge inputs on device 0 and broadcasts
            # them in-graph; every device's copy holds the same rows.
            vision_inputs = (
                self.vision_embeddings[0],
                self.vision_scatter_indices[0],
            )
        return (
            self.tokens,
            *rows_arguments(self.logit_rows),
            self.input_row_offsets,
            *self.batch_context_lengths,
            *dp_inputs,
            *(
                tree.leaves(self.kv_cache_inputs)
                if self.kv_cache_inputs
                else ()
            ),
            *self.ep_inputs,
            *vision_inputs,
        )
