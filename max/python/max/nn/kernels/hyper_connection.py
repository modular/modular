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

"""Hyper-connection kernels as ``Tensor`` ops, with their sharding rules."""

from max import functional as F
from max.nn._graph_ops import hyper_connection_gates as _hyper_connection_gates
from max.nn._graph_ops import ihc_pre as _ihc_pre
from max.nn._graph_ops import ihc_pre_fused as _ihc_pre_fused
from max.nn._graph_ops import ihc_pre_write_back as _ihc_pre_write_back
from max.nn._graph_ops import mega_mhc as _mega_mhc
from max.nn._graph_ops import mega_mhc_shifted as _mega_mhc_shifted
from max.nn._graph_ops import mhc_post as _mhc_post
from max.nn._graph_ops import mhc_post_pre as _mhc_post_pre
from max.nn._graph_ops import mhc_pre as _mhc_pre
from max.tensor.sharding import (
    Sharded,
    match_operand_placement,
    replicated_rows,
    row_sharded_rows,
)
from max.tensor.sharding.action import AxisAssignment
from max.tensor.sharding.types import TensorLayout

hyper_connection_gates = F.functional(_hyper_connection_gates)


def _mhc_post_rule(
    streams: TensorLayout,
    y: TensorLayout,
    post: TensorLayout,
    comb: TensorLayout,
) -> list[AxisAssignment]:
    # The mHC streams are replicated on every device, as a single residual is,
    # so the write-back runs on replicated inputs; under data parallelism each
    # device holds its own rows of all four, and the write-back is per row.
    if any(p == Sharded(0) for p in streams.placements):
        return row_sharded_rows(streams, y, post, comb)
    return replicated_rows(streams, y, post, comb)


mhc_post = F.functional(_mhc_post, rule=_mhc_post_rule)


mhc_pre = F.functional(_mhc_pre)


# Every device runs the step on its own copy of the streams, so the results
# take the streams' placement.
mhc_post_pre = F.functional(
    _mhc_post_pre,
    rule=match_operand_placement(_mhc_post_pre, "streams", output_count=5),
)


# Every device runs the step on its own copy of the streams, so the results
# take the streams' placement.
mega_mhc = F.functional(
    _mega_mhc,
    rule=match_operand_placement(_mega_mhc, "residual", output_count=4),
)


# The shifted step's five results all follow the streams' placement.
mega_mhc_shifted = F.functional(
    _mega_mhc_shifted,
    rule=match_operand_placement(_mega_mhc_shifted, "residual", output_count=5),
)

ihc_pre = F.functional(_ihc_pre)
ihc_pre_fused = F.functional(_ihc_pre_fused)
ihc_pre_write_back = F.functional(_ihc_pre_write_back)


__all__ = [
    "hyper_connection_gates",
    "ihc_pre",
    "ihc_pre_fused",
    "ihc_pre_write_back",
    "mega_mhc",
    "mega_mhc_shifted",
    "mhc_post",
    "mhc_post_pre",
    "mhc_pre",
]
