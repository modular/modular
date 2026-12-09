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
changes how the batch is packed. Kimi K3 keeps main's adapter, as
``max/mach/docs/models/kimi-k3.md`` records: its verify takes one token and its
drafts.

Neither pairing records a mixed verify, and K3.1 cannot: on a served graph
the verify's token and offset extents are symbolic, which selects the fused
verify op (``layers.kda_attention._fused_verify_eligible``), and that op
holds every row to one token and its drafts -- it refuses a mixed step at
graph build (``kda_verify_ring_conv_packed``). So a mixed step would fail
rather than serve, and the export records no capability an engine may turn
on. The layer's unfused arm does run a mixed verify, and the rollback grades
it (``test_spec_kda_rollback.py``), but a served K3.1 graph never reaches
that arm.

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
