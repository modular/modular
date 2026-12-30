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
"""Barrier abstractions for SM100 structured matmul kernels.

This module provides type-safe wrappers around low-level barrier primitives,
improving code readability and reducing error potential.
"""

from max.gpu.sync import named_barrier, named_barrier_arrive


struct WarpGroupBarrier[num_threads: Int, barrier_id: Int = 0](
    TrivialRegisterPassable
):
    """Named barrier for warp group synchronization.

    Wraps `named_barrier` and `named_barrier_arrive` with compile-time
    thread count and barrier ID for type-safe synchronization.

    Parameters:
        num_threads: Number of threads participating in the barrier.
        barrier_id: Hardware named-barrier ID to use (defaults to 0).
    """

    @staticmethod
    @inline(.always)
    def arrive():
        """Signal arrival without blocking (non-blocking arrive)."""
        named_barrier_arrive[Int32(Self.num_threads)](Int32(Self.barrier_id))

    @staticmethod
    @inline(.always)
    def wait():
        """Block until all threads have arrived."""
        named_barrier[Int32(Self.num_threads)](Int32(Self.barrier_id))

    @staticmethod
    @inline(.always)
    def sync():
        """Full barrier: arrive and wait for all threads."""
        named_barrier[Int32(Self.num_threads)](Int32(Self.barrier_id))
