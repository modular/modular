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

"""Parallelism strategies for the decoder blocks of MoE models."""

import enum

__all__ = ["ParallelismMode"]


class ParallelismMode(enum.Enum):
    """Parallelism strategy for the decoder block of a MoE model.

    Each mode names how attention and the MoE are sharded across devices,
    which decides the attention and MoE implementations a block uses and the
    collectives that run after attention and after the MoE. Each architecture
    selects one mode from its device count, ``data_parallel_degree`` and
    ``ep_config``, and need not support all three.
    """

    TP_TP = "tp_tp"
    """TP attention + TP MoE. An allreduce follows attention and the MoE."""

    TP_EP = "tp_ep"
    """TP attention + EP MoE. Usually a reduce-scatter after attention puts
    hidden states in sequence-parallel ``[S/P, H]`` form so EP dispatch sees
    each token once, and an allgather after the MoE restores ``[S, H]``. With
    the allreduce EP backend the collectives match ``TP_TP``."""

    DP_EP = "dp_ep"
    """DP attention + EP MoE. Each replica attends its own rows and dispatches
    them to the global expert set, so no collective runs in the residual
    path."""
