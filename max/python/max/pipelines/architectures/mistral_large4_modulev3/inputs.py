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
"""Model inputs for the Mistral Large 4 ModuleV3 pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

from max import tree
from max.driver import Buffer
from max.pipelines.lib import ModelInputs


@dataclass
class MistralLarge4Inputs(ModelInputs):
    """Inputs the Mistral Large 4 pipeline feeds its model."""

    tokens: Buffer
    input_row_offsets: Buffer

    return_n_logits: Buffer = field(kw_only=True)

    batch_context_lengths: list[Buffer] = field(kw_only=True)
    """Host (CPU) page-aligned KV context length of the batch.

    Substituted for the planner's device-resident ``buffer_lengths`` so the
    per-layer ``.to(CPU())`` stays host-to-host and the graph is capturable.
    """

    ep_inputs: tuple[Buffer, ...] = field(default=(), kw_only=True)

    @property
    def buffers(self) -> tuple[Buffer, ...]:
        """Flat graph inputs in compile ABI order.

        The decoder declares the image-embedding and scatter-index inputs
        after the EP buffers, and the pipeline's vision seam finalizes those
        two fields on every prepared batch -- so they ride the ABI tail here
        whenever they are set.
        """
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
            self.return_n_logits,
            self.input_row_offsets,
            *self.batch_context_lengths,
            *(
                tree.leaves(self.kv_cache_inputs)
                if self.kv_cache_inputs
                else ()
            ),
            *self.ep_inputs,
            *vision_inputs,
        )
