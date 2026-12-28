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
"""Python wrappers for the ``state_space`` Mojo kernel package.

The module layout mirrors ``max/kernels/src/state_space/``. All ops here are
registered as graph-compiler builtins, so no ``custom_extensions`` plumbing
is needed. The legacy Mamba-1 eager wrappers intentionally stay in the Mamba
architecture (their sole consumer) to keep ``max.nn.legacy`` from depending on
``max.functional``.
"""

from .gated_delta import (
    GatedDeltaReplayInputs,
    gated_delta_conv1d_fwd,
    gated_delta_conv1d_verify_fwd,
    gated_delta_recurrence_fwd,
    gated_delta_recurrence_verify_ring_fwd,
    gated_delta_state_fold,
    verify_width_operand,
)
from .gated_group_rmsnorm import gated_group_rmsnorm
from .kimi_delta import (
    has_blackwell_tcgen05,
    kda_chunk,
    kda_chunk_conv,
    kda_chunk_is_registered,
    kda_chunk_rows,
    kda_chunk_rows_servable,
    kda_chunk_supports_head_dims,
    kda_decode,
    kda_gate_up,
    kda_gate_up_servable,
    kda_mixed_conv,
    kda_ring_record_elements,
    kda_state_fold,
    kda_verify_ring,
    kda_verify_ring_conv,
    kda_verify_ring_conv_packed,
    kda_verify_ring_conv_packed_gate_up,
    kda_verify_ring_kgroup_conv,
    kda_verify_ring_kgroup_conv_servable,
    kda_verify_ring_mixed,
)
from .mamba2_replay_fold import mamba2_replay_fold
from .mamba2_ssd_scan import (
    mamba2_ssd_chunk_scan_varlen_fwd_inplace,
    mamba2_ssd_chunk_scan_varlen_fwd_inplace_rows,
)
from .short_conv_ring import ring_checkpoint_operands, short_conv_ring
from .state_rows import read_state_rows, write_state_rows
from .varlen_causal_conv1d import (
    causal_conv1d_varlen_fwd,
    causal_conv1d_varlen_fwd_rows,
)

__all__ = [
    "GatedDeltaReplayInputs",
    "causal_conv1d_varlen_fwd",
    "causal_conv1d_varlen_fwd_rows",
    "gated_delta_conv1d_fwd",
    "gated_delta_conv1d_verify_fwd",
    "gated_delta_recurrence_fwd",
    "gated_delta_recurrence_verify_ring_fwd",
    "gated_delta_state_fold",
    "gated_group_rmsnorm",
    "has_blackwell_tcgen05",
    "kda_chunk",
    "kda_chunk_conv",
    "kda_chunk_is_registered",
    "kda_chunk_rows",
    "kda_chunk_rows_servable",
    "kda_chunk_supports_head_dims",
    "kda_decode",
    "kda_gate_up",
    "kda_gate_up_servable",
    "kda_mixed_conv",
    "kda_ring_record_elements",
    "kda_state_fold",
    "kda_verify_ring",
    "kda_verify_ring_conv",
    "kda_verify_ring_conv_packed",
    "kda_verify_ring_conv_packed_gate_up",
    "kda_verify_ring_kgroup_conv",
    "kda_verify_ring_kgroup_conv_servable",
    "kda_verify_ring_mixed",
    "mamba2_replay_fold",
    "mamba2_ssd_chunk_scan_varlen_fwd_inplace",
    "mamba2_ssd_chunk_scan_varlen_fwd_inplace_rows",
    "read_state_rows",
    "ring_checkpoint_operands",
    "short_conv_ring",
    "verify_width_operand",
    "write_state_rows",
]
