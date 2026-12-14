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
"""The async engines' ids, one row each: an atom catalog's kinds name these
through their engine's `comptime ID`, so a row, the engine and the op that
uses it read one table. Ordered by when each was introduced; never renumber
an existing row."""

comptime ENGINE_SYNCHRONOUS = 0
"""No engine: the atom completes before it returns."""

comptime ENGINE_CP_ASYNC = 1
"""`cp.async`: a thread's copies complete as a group or on an mbarrier."""

comptime ENGINE_TMA = 2
"""The Tensor Memory Accelerator's bulk copies, as transaction bytes."""

comptime ENGINE_UMMA = 3
"""The tensor core, sealed onto an mbarrier by `tcgen05.commit`."""

comptime ENGINE_TCGEN05_LD = 4
"""`tcgen05.ld`, waited by `tcgen05.wait::ld`."""

comptime ENGINE_TCGEN05_ST = 5
"""`tcgen05.st`, waited by `tcgen05.wait::st`."""

comptime ENGINE_BULK_STORE = 6
"""Bulk stores, whose reads complete in `cp.async.bulk` groups."""

comptime ENGINE_CLC = 7
"""Cluster launch control, whose response lands as transaction bytes."""

comptime ENGINE_VMEM = 8
"""AMD vector memory, counted on `vmcnt`."""

comptime ENGINE_LGKM = 9
"""AMD LDS and scalar memory, counted on `lgkmcnt`."""
