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

"""Figure 18.12: Frontier-based BFS with CSR graph.

This implementation uses explicit frontier queues to track vertices to be
processed. Only vertices in the previous frontier are processed, and new
vertices are added to the current frontier.

Note: This uses a simpler approach than the CUDA version's atomic CAS,
as Mojo's atomic API differs. The level array stores if visited; races
on unvisited vertices are harmless as they all write the same level.
"""

from max.gpu import block_idx, thread_idx, block_dim, grid_dim
from max.gpu.host import DeviceContext
from std.atomic import Atomic
from std.collections import List
from std.math import ceildiv

from graph_utils import (
    UNVISITED,
    generate_random_graph,
    cpu_bfs,
    verify_levels,
)

comptime BLOCK_SIZE = 256


def bfs_kernel(
    src_ptrs: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    dst: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    level: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
    prev_frontier: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    curr_frontier: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
    num_prev_frontier_dev: Int32,
    num_curr_frontier: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
    curr_level: UInt32,
):
    """BFS kernel: frontier-based traversal with atomic operations."""
    # `Int` is not device-passable; widen the fixed-width arg.
    var num_prev_frontier = Int(num_prev_frontier_dev)
    var i = block_idx.x * block_dim.x + thread_idx.x

    if i < num_prev_frontier:
        var vertex = Int(prev_frontier.unsafe_offset(i)[])

        var edge_start = Int(src_ptrs.unsafe_offset(vertex)[])
        var edge_end = Int(src_ptrs.unsafe_offset(vertex + 1)[])

        for edge in range(edge_start, edge_end):
            var neighbor = Int(dst.unsafe_offset(edge)[])
            # Check if unvisited - simple read first (race is okay)
            if level.unsafe_offset(neighbor)[] == UNVISITED:
                # Mark as visited at current level
                level.unsafe_offset(neighbor)[] = curr_level
                # Add to frontier (may add duplicates, but that's okay for correctness)
                var idx = Int(Atomic.fetch_add(num_curr_frontier, UInt32(1)))
                curr_frontier.unsafe_offset(idx)[] = UInt32(neighbor)


def main() raises:
    print("Figure 18.12: Frontier-Based BFS")
    var ctx = DeviceContext()

    comptime NUM_VERTICES = 1000

    print("Generating random graph with", NUM_VERTICES, "vertices...")
    var src_ptrs = List[UInt32]()
    var dst = List[UInt32]()
    generate_random_graph(NUM_VERTICES, 4, src_ptrs, dst)
    var num_edges = len(dst)
    print("Graph has", num_edges, "edges")

    var h_level = List(length=NUM_VERTICES, fill=UNVISITED)

    var start_vertex = 0
    h_level[start_vertex] = 0

    var d_src_ptrs = ctx.enqueue_create_buffer[.uint32](NUM_VERTICES + 1)
    var d_dst = ctx.enqueue_create_buffer[.uint32](num_edges)
    var d_level = ctx.enqueue_create_buffer[.uint32](NUM_VERTICES)
    # Allocate larger frontier buffers to handle potential duplicates
    var d_prev_frontier = ctx.enqueue_create_buffer[.uint32](NUM_VERTICES * 2)
    var d_curr_frontier = ctx.enqueue_create_buffer[.uint32](NUM_VERTICES * 2)
    var d_num_curr_frontier = ctx.enqueue_create_buffer[.uint32](1)

    var h_src_ptrs = List[UInt32](
        length=NUM_VERTICES + 1,
        fill_with=lambda i: src_ptrs[i],
    )
    var h_dst = List[UInt32](length=num_edges, fill_with=lambda i: dst[i])

    ctx.enqueue_copy(d_src_ptrs, h_src_ptrs)
    ctx.enqueue_copy(d_dst, h_dst)
    ctx.enqueue_copy(d_level, h_level)

    var h_frontier = List(length=NUM_VERTICES * 2, fill=UInt32(0))
    h_frontier[0] = UInt32(start_vertex)
    ctx.enqueue_copy(d_prev_frontier, h_frontier)

    var num_prev_frontier = 1
    var curr_level: UInt32 = 1

    print("Running BFS...")
    while num_prev_frontier > 0:
        var h_zero = List(length=1, fill=UInt32(0))
        ctx.enqueue_copy(d_num_curr_frontier, h_zero)

        var grid_size = ceildiv(num_prev_frontier, BLOCK_SIZE)
        if grid_size == 0:
            grid_size = 1

        ctx.enqueue_function[bfs_kernel](
            d_src_ptrs,
            d_dst,
            d_level,
            d_prev_frontier,
            d_curr_frontier,
            Int32(num_prev_frontier),
            d_num_curr_frontier,
            curr_level,
            grid_dim=(grid_size, 1, 1),
            block_dim=(BLOCK_SIZE, 1, 1),
        )
        ctx.synchronize()
        # Keep `h_zero` alive until its async copy completes.
        _ = h_zero^

        var h_num = List(length=1, fill=UInt32(0))
        ctx.enqueue_copy(h_num, d_num_curr_frontier)
        ctx.synchronize()
        num_prev_frontier = Int(h_num[0])

        var temp = d_prev_frontier
        d_prev_frontier = d_curr_frontier
        d_curr_frontier = temp

        curr_level += 1

    print("BFS completed at level", curr_level - 1)

    ctx.enqueue_copy(h_level, d_level)
    ctx.synchronize()

    print("Verifying results...")
    var expected_level = List[UInt32]()
    cpu_bfs(NUM_VERTICES, src_ptrs, dst, start_vertex, expected_level)

    if verify_levels(NUM_VERTICES, expected_level, h_level.unsafe_ptr()):
        print("Figure 18.12 BFS Passed!")
    else:
        print("Figure 18.12 BFS Failed!")

    _ = h_src_ptrs^
    _ = h_dst^
    _ = h_frontier^
