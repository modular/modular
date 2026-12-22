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
"""What a KDA layer's verify keeps for the rollback to place its conv."""

from __future__ import annotations

from typing import NamedTuple

from max.tensor import Tensor

__all__ = ["KdaReplayInputs"]


class KdaReplayInputs(NamedTuple):
    """What one KDA layer's verify keeps for the rollback.

    Speculative decoding runs the verify pass over K+1 positions and then has
    to land the pools on the accepted prefix instead. The verify records each
    token's recurrent state into the ring, so the rollback needs only the
    conv input of the rows the verify window holds to place each conv window
    at its accepted length.
    """

    qkv_window: Tensor
    """``[batch_size * (K + 1), conv_dim]`` copy of each row the verify
    window holds, one slot per row, that the kernel running a verify's conv
    writes. The rollback's fold places each conv window from it."""
