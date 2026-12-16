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
"""Kimi K3.1's call beside the DSpark drafter: Kimi K3's, over gated DSA.

K3.1 is K3 post-trained, so the verify, the proposer and the fused graph are
Kimi K3's and this module restates none of them: it takes the K3 adapter and
changes how the batch is packed. Both K3 and K3.1 inherit mixed-verify support
from the K3 adapter: on a served graph with symbolic extents, the fused KDA
verify ops (``kda_verify_ring_conv_packed`` and
``kda_verify_ring_conv_packed_gate_up``) run the 1-launch fused kernel on
uniform decode-only verify steps and delegate mixed steps at run time to the
mixed conv, ring and gfx950 chunk pipeline, committing prompt rows at their
last real token while folding decode rows from the verify ring. An export
declares prompt rows only where that pipeline runs: gfx950, the bounded gate
and a float32 state pool.

The gate is this module's registration in
:mod:`max.pipelines.speculative.spec_adapters`: the architecture's fused graph
is K3's, so only the K3.1 target name resolves here.
"""

from __future__ import annotations

from dataclasses import replace

from .spec_adapters import ADAPTER as _K3_ADAPTER

ADAPTER = replace(
    _K3_ADAPTER,
    # The tower's own batch processor is what packs a batch for the fused
    # graph: the target is prepared first, and its per-device cache tree and
    # host extent pair are then carried into the driver's inputs. A K3.1 pair
    # built on one device -- the tiny pair the CPU tests decode through --
    # would otherwise fall back to the plain ragged inputs, which cannot carry
    # the drafts there; a distributed build prepares them either way.
    prepares_every_batch=True,
)
