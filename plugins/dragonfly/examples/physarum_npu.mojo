# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""
NPU (QAIC) version of the physarum slime mold simulation.

This demonstrates how the same Mojo code can target both GPU and NPU with
minimal changes. The core simulation logic is identical - kernels use clean
Pointer signatures and compile_function handles QAIC boilerplate.

Key differences from GPU version (physarum.mojo):
- Kernel wrapping: compile_function auto-wraps user kernels for QAIC
- Work distribution: Uses npu_work_range()/npu_work_range_2d() instead of global_idx
- Kernel dispatch: Uses enqueue_function with num_cores/thread_mask parameters
- Buffer initialization: NPU requires explicit zeroing of trail_map buffers
- Delta time: Uses fixed timestep (0.02) via buffer instead of scalar argument
  Fixed timestep gives consistent simulation behavior regardless of execution speed.

Similarities with GPU version:
- Core simulation logic is identical (Agent.sense, movement, trail processing)
- Kernel signatures are clean Pointer parameters (no QAIC boilerplate)
- Uses same math functions (cos, sin, clamp)
- DeviceContext API for buffer management (enqueue_create_buffer, enqueue_copy)
- Same kernel dispatch pattern (enqueue_function mirrors enqueue_function)
- Same random number generation approach (Random with step_uniform)
- Same sensor sampling (51x51 pixels per sense call)

The logic below is adapted from this video by Sebastian Lague:
https://www.youtube.com/watch?v=X-iSQQgOd1A
"""

from std.math import clamp, cos, pi, sin
from std.random import random_float64, Random
from std.sys import argv
from std.sys.info import size_of
from std.time import perf_counter

from max.gpu.host import Dim

from qaic_max import DeviceContext  # extend DeviceContext

from qaic_max.target import (
    npu_work_range,
    npu_work_range_2d,
)

# Simulation parameters - scaled for NPU
comptime width = 2560
comptime height = 1440
comptime N_STEPS = 50
comptime NUM_CORES = 16
comptime THREAD_MASK = 0x1F  # 5 HVX threads per core

comptime N_AGENTS = 500000
comptime move_speed = 800
comptime evaporate_speed = 8
comptime diffuse_speed = 45

comptime sensor_size = 25
comptime sensor_angle_spacing = 35 * (180 / pi)
comptime sensor_offset_dst = 50
comptime turn_speed = 100


# ===----------------------------------------------------------------------=== #
# Shared types and functions (identical to GPU version)
# ===----------------------------------------------------------------------=== #


@inline(.always)
def lerp(x: Float32, y: Float32, a: Float32) -> Float32:
    return x * (1 - a) + y * a


@fieldwise_init
struct Agent(TrivialRegisterPassable):
    var position_x: Float32
    var position_y: Float32
    var angle: Float32

    def sense(
        self,
        sensor_angle_offset: Float32,
        trail_map: Pointer[Float32, MutUnsafeAnyOrigin],
    ) -> Float32:
        var sensor_angle = self.angle + sensor_angle_offset
        var sensor_dir_x = cos(sensor_angle)
        var sensor_dir_y = sin(sensor_angle)
        var sensor_center_x = self.position_x + sensor_dir_x * sensor_offset_dst
        var sensor_center_y = self.position_y + sensor_dir_y * sensor_offset_dst
        var sum = Float32(0)
        for offset_x in range(-sensor_size, sensor_size + 1):
            for offset_y in range(-sensor_size, sensor_size + 1):
                var pos_x = Int(sensor_center_x + Float32(offset_x))
                var pos_y = Int(sensor_center_y + Float32(offset_y))
                if 0 <= pos_x < width and 0 <= pos_y < height:
                    sum += trail_map.unsafe_offset(pos_x * height + pos_y)[]
        return sum


# ===----------------------------------------------------------------------=== #
# NPU Kernels (clean signatures, wrapped with make_npu_wrapper)
# ===----------------------------------------------------------------------=== #


def process_trail_map_kernel(
    trail_map: Pointer[Float32, MutUnsafeAnyOrigin],
    processed_trail_map: Pointer[Float32, MutUnsafeAnyOrigin],
    delta_time_ptr: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Processes trail map: 3x3 blur + evaporation.

    NPU equivalent of the GPU process_trail_map kernel. Uses the same
    blur and evaporation logic, just with NPU-style work distribution.
    """
    var delta_time = delta_time_ptr[]

    # Partition pixels across workers using npu_work_range_2d
    var (start_idx, end_idx) = npu_work_range_2d(width, height)

    for idx in range(start_idx, end_idx):
        var i, j = divmod(idx, height)

        # 3x3 blur - identical to GPU version
        var original_value = trail_map.unsafe_offset(idx)[]
        var sum = Float32(0)
        for offset_x in range(-1, 2):
            for offset_y in range(-1, 2):
                var sample_x = i + offset_x
                var sample_y = j + offset_y
                if 0 <= sample_x < width and 0 <= sample_y < height:
                    sum += trail_map.unsafe_offset(
                        sample_x * height + sample_y
                    )[]
        var blur_result = sum / 9

        var diffused_value = lerp(
            original_value, blur_result, diffuse_speed * delta_time
        )
        var diffuse_and_evaporated_value = max(
            Float32(0), diffused_value - evaporate_speed * delta_time
        )
        processed_trail_map.unsafe_offset(idx)[] = diffuse_and_evaporated_value


def render_kernel(
    trail_map: Pointer[Float32, MutUnsafeAnyOrigin],
    agents: Pointer[Agent, MutUnsafeAnyOrigin],
    delta_time_ptr: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Agent sensing, steering, and movement.

    Uses same Random RNG as GPU version (physarum.mojo).
    """
    var delta_time = delta_time_ptr[]

    # Partition agents across workers using npu_work_range
    var (start, end) = npu_work_range(N_AGENTS)

    for i in range(start, end):
        var agent = agents.unsafe_offset(i)[]

        # Same RNG as GPU version (physarum.mojo)
        var rng = Random(
            seed=UInt64(
                Int(agent.position_y) * Int(width + agent.position_x) + Int(i)
            )
        )
        var random_steer_strength = rng.step_uniform()[0]

        # Sensing - same as GPU version
        var weight_forward = agent.sense(0, trail_map)
        var weight_left = agent.sense(sensor_angle_spacing, trail_map)
        var weight_right = agent.sense(-sensor_angle_spacing, trail_map)

        # Steering logic - identical to GPU version
        if weight_forward > weight_left and weight_forward > weight_right:
            agents.unsafe_offset(i)[].angle += 0
        elif weight_forward < weight_left and weight_forward < weight_right:
            agents.unsafe_offset(i)[].angle += (
                (random_steer_strength - 0.5) * 2 * turn_speed * delta_time
            )
        elif weight_right > weight_left:
            agents.unsafe_offset(i)[].angle -= (
                random_steer_strength * turn_speed * delta_time
            )
        elif weight_left > weight_right:
            agents.unsafe_offset(i)[].angle += (
                random_steer_strength * turn_speed * delta_time
            )

        # Movement - identical to GPU version
        var direction_x = cos(agent.angle)
        var direction_y = sin(agent.angle)
        var new_pos_x = agent.position_x + direction_x * move_speed * delta_time
        var new_pos_y = agent.position_y + direction_y * move_speed * delta_time

        # Boundary handling - same as GPU version
        if (
            new_pos_x < 0
            or new_pos_x >= width
            or new_pos_y < 0
            or new_pos_y >= height
        ):
            new_pos_x = clamp(new_pos_x, 0, Float32(width) - 0.1)
            new_pos_y = clamp(new_pos_y, 0, Float32(height) - 0.1)
            agents.unsafe_offset(i)[].angle = rng.step_uniform()[0] * 2 * pi

        agents.unsafe_offset(i)[].position_x = new_pos_x
        agents.unsafe_offset(i)[].position_y = new_pos_y
        trail_map.unsafe_offset(Int(new_pos_x) * height + Int(new_pos_y))[] = 1


# ===----------------------------------------------------------------------=== #
# Main
# ===----------------------------------------------------------------------=== #


def main() raises:
    var args = argv()
    var out_file = args[1] if len(args) >= 2 else "output.ppm"
    print("writing to output file:", out_file)

    # Create QAIC DeviceContext - same API as GPU
    var ctx = DeviceContext.qaic(device_id=0)

    # Allocate device buffers - same API as GPU
    var trail_map_device = ctx.enqueue_create_buffer[.float32](width * height)
    var trail_map_processed_device = ctx.enqueue_create_buffer[.float32](
        width * height
    )
    var agents_device = ctx.enqueue_create_buffer[.uint8](
        N_AGENTS * size_of[Agent]()
    )
    var delta_time_device = ctx.enqueue_create_buffer[.float32](1)

    # Zero out trail map buffers (GPU version does this, NPU needs it too)
    var trail_map_zeros = List(length=width * height, fill=Float32(0))
    ctx.enqueue_copy(trail_map_device, trail_map_zeros)
    ctx.enqueue_copy(trail_map_processed_device, trail_map_zeros)
    ctx.synchronize()  # Ensure buffers are zeroed before simulation starts
    # This list's last use is an async copy; keep it alive past the sync.
    _ = trail_map_zeros^

    # Initialize agents on host
    var agents_host = List(length=N_AGENTS, fill=Agent(0, 0, 0))
    for i in range(N_AGENTS):
        var x = Float32(random_float64() * width)
        var y = Float32(random_float64() * height)
        agents_host[i] = Agent(x, y, Float32(random_float64(0, 2.0 * pi)))

    ctx.enqueue_copy(
        agents_device, agents_host.unsafe_ptr().unsafe_bitcast[UInt8]()
    )

    # Pre-compile NPU kernels (done once, reused each frame)
    # compile_function auto-wraps user kernels with make_npu_wrapper for NPU
    var render_func = ctx.compile_function[render_kernel]()
    var process_trail_map_func = ctx.compile_function[
        process_trail_map_kernel
    ]()

    # Use fixed timestep for simulation (common in game engines)
    # This gives consistent simulation behavior regardless of actual frame time
    var delta_time_host: List[Float32] = [
        Float32(0.02)
    ]  # Fixed 50 FPS timestep
    ctx.enqueue_copy(delta_time_device, delta_time_host)
    ctx.synchronize()

    var total_render_time = Float64(0.0)
    var total_process_time = Float64(0.0)

    for _ in range(N_STEPS):
        # Render: agent movement
        var render_start = perf_counter()
        ctx.enqueue_function(
            render_func,
            trail_map_device,
            agents_device,
            delta_time_device,
            grid_dim=Dim(NUM_CORES),
            block_dim=Dim(THREAD_MASK),
        )
        ctx.synchronize()
        var render_end = perf_counter()
        total_render_time += render_end - render_start

        # Process trail map: blur + evaporate
        var process_start = perf_counter()
        ctx.enqueue_function(
            process_trail_map_func,
            trail_map_device,
            trail_map_processed_device,
            delta_time_device,
            grid_dim=Dim(NUM_CORES),
            block_dim=Dim(THREAD_MASK),
        )

        # Swap buffers
        trail_map_processed_device, trail_map_device = (
            trail_map_device,
            trail_map_processed_device,
        )
        ctx.synchronize()
        var process_end = perf_counter()
        total_process_time += process_end - process_start

    print("Total render time:", total_render_time, "s")
    print("Total process_trail_map time:", total_process_time, "s")
    print("Avg render time per frame:", total_render_time / N_STEPS, "s")
    print("Avg process time per frame:", total_process_time / N_STEPS, "s")

    # This list's last use is an async copy; keep it alive past the sync.
    _ = delta_time_host^

    # Copy results back - same API as GPU
    var out_host = List(length=width * height, fill=Float32(0))
    ctx.enqueue_copy(out_host, trail_map_processed_device)

    # Output framebuffer as PPM image
    with open(out_file, "w") as f:
        f.write("P3\n")
        f.write(width, " ", height, "\n")
        f.write("255\n")
        for j in range(height - 1, -1, -1):
            for i in range(width):
                var col = out_host[i * height + j]
                var r = UInt8(255 * col)
                var g = UInt8(255 * col)
                var b = UInt8(255 * col)
                f.write(r, " ", g, " ", b, "\n")

    # This list's last use is an async copy; keep it alive past the sync.
    _ = agents_host^
