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
"""Kimi K3's output head (ModuleV3), single-device or tensor-parallel.

Under TP each device holds ``vocab / n`` rows of ``lm_head``, and an
allgather joins the logits. At TP=1 the weight is not sharded and the
allgather is skipped.

Three details, easy to get wrong by reaching for a framework default:

* ``lm_head`` is NOT tied to ``embed_tokens`` on this checkpoint
  (``config.tie_word_embeddings`` is False) even though the official
  reference lists it in ``_tied_weights_keys`` -- the tie must be decided
  from config, never assumed from the name list.
* the final norm is ``kimi_rms_norm`` (cast-then-multiply), not
  :class:`~max.nn.norm.RMSNorm`'s Gemma-style default -- and it is applied by
  the model-level residual mixture (``kimi_k3_attn_res_mix_norm``), whose
  output is this layer's input: the head itself receives an ALREADY-NORMED
  hidden state and only projects.
* the head projects only the rows the host asks for, so the projection
  cost tracks the request, not the batch.
"""

# Scope cut, explicit: hidden-state taps are not implemented here -- the
# model-level forward owns them, and this layer only projects.

from __future__ import annotations

from max.nn.common_layers.mesh_axis import TP
from max.tensor import Tensor
from max.tensor.sharding import DeviceMesh, NamedMapping


def tensor_parallel_lm_head_weight(
    lm_head_weight: Tensor, mesh: DeviceMesh
) -> Tensor:
    """Shards ``lm_head_weight`` ``[vocab, hidden]`` on the vocabulary axis.

    :func:`~max.pipelines.lib.output_tail.gather_vocabulary` gathers the logits
    when the weight is sharded.
    """
    if mesh.axis_size(TP) == 1:
        return lm_head_weight
    return lm_head_weight.to(NamedMapping(mesh, (TP, None)))
