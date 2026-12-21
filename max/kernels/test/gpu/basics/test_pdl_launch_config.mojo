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
"""Tests `pdl_launch_config()`, which vendor-generic kernels launch with.

Runs on every GPU: PDL is requested only where the target supports it.
"""

from std.testing import assert_equal, assert_true

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext, GridBlockLaunchConfig, LaunchAttributeID
from max.gpu.host.info import H100, get_gpu_target
from max.gpu.host.nvidia import GridBlockAttributeLaunchConfig
from max.gpu.primitives.grid_controls import (
    PDLLaunchConfig,
    PDLLevel,
    launch_dependent_grids,
    pdl_launch_attributes,
    pdl_launch_config,
    wait_on_dependent_grids,
)

comptime NUM_BLOCKS = 4
comptime BLOCK_SIZE = 128
comptime N = NUM_BLOCKS * BLOCK_SIZE


def produce(dst: MutPointer[Int32, MutUnsafeUntrackedOrigin], value: Int32):
    # The previous iteration's `consume` reads `dst`, so wait for it.
    wait_on_dependent_grids()
    var i = block_idx.x * BLOCK_SIZE + thread_idx.x
    dst[i] = value + Int32(i)
    launch_dependent_grids()


def consume(
    dst: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    src: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
):
    wait_on_dependent_grids()
    var i = block_idx.x * BLOCK_SIZE + thread_idx.x
    dst[i] = 2 * src[i]
    launch_dependent_grids()


# Read from the target's GPU info rather than from the plugin, so a plugin
# that reports PDL wrongly fails the test.
comptime _HAS_PDL = (
    DeviceContext[].target.is_nvidia_gpu()
    and DeviceContext[].default_device_info.compute >= H100.gpu_info().compute
)


def test_config_type() raises:
    comptime if _HAS_PDL:
        comptime assert (
            PDLLaunchConfig[] == GridBlockAttributeLaunchConfig
        ), "a target with PDL must carry launch attributes"
    else:
        comptime assert (
            PDLLaunchConfig[] == GridBlockLaunchConfig
        ), "a target without PDL must use the portable configuration"


def check_attributes[pdl_level: PDLLevel](expect_pdl: Bool) raises:
    # `PDLLaunchConfig` is a conditional alias: without the rebind to the
    # concrete type, `get_launch_attributes` does not resolve.
    var config = rebind_var[GridBlockAttributeLaunchConfig](
        pdl_launch_config(
            grid_dim=NUM_BLOCKS, block_dim=BLOCK_SIZE, pdl_level=pdl_level
        )
    )
    var attributes = config.get_launch_attributes()
    if not expect_pdl:
        assert_equal(len(attributes), 0)
        return
    assert_equal(len(attributes), 1)
    assert_true(
        attributes[0].id == LaunchAttributeID.PROGRAMMATIC_STREAM_SERIALIZATION
    )


def test_config_dims() raises:
    var config = pdl_launch_config(
        grid_dim=NUM_BLOCKS,
        block_dim=BLOCK_SIZE,
        shared_mem_bytes=1024,
        pdl_level=PDLLevel.ON,
    )
    assert_equal(config.get_grid_dim().x(), NUM_BLOCKS)
    assert_equal(config.get_block_dim().x(), BLOCK_SIZE)
    assert_equal(config.get_near_compute_scratchpad_usage(), 1024)


def test_config_attributes() raises:
    # The chain's result is the same with or without PDL, so check the
    # attribute on the host.
    comptime if _HAS_PDL:
        check_attributes[PDLLevel.OFF](expect_pdl=False)
        check_attributes[PDLLevel.ON](expect_pdl=True)


def test_other_target() raises:
    # A target other than the default accelerator gets the configuration and
    # the PDL decision of its own MAX plugin, not the default's.
    comptime if DeviceContext[].target.is_nvidia_gpu():
        comptime other = get_gpu_target["gfx950"]()
        comptime assert (
            PDLLaunchConfig[other] == GridBlockLaunchConfig
        ), "an AMD target must use the portable configuration"
        var config = pdl_launch_config[other](
            grid_dim=NUM_BLOCKS, block_dim=BLOCK_SIZE, pdl_level=PDLLevel.ON
        )
        assert_equal(config.get_grid_dim().x(), NUM_BLOCKS)
        assert_equal(len(pdl_launch_attributes[other](PDLLevel.ON)), 0)
        # An NVIDIA target older than sm_90 has no PDL either.
        comptime sm_80 = get_gpu_target["sm_80"]()
        comptime assert (
            PDLLaunchConfig[sm_80] == GridBlockLaunchConfig
        ), "sm_80 must use the portable configuration"
        assert_equal(len(pdl_launch_attributes[sm_80](PDLLevel.ON)), 0)
    elif DeviceContext[].target.is_amd_gpu():
        comptime other = get_gpu_target["sm_100a"]()
        comptime assert (
            PDLLaunchConfig[other] == GridBlockAttributeLaunchConfig
        ), "an NVIDIA target must carry launch attributes"
        var config = rebind_var[GridBlockAttributeLaunchConfig](
            pdl_launch_config[other](
                grid_dim=NUM_BLOCKS, block_dim=BLOCK_SIZE, pdl_level=PDLLevel.ON
            )
        )
        var attributes = config.get_launch_attributes()
        assert_equal(len(attributes), 1)
        assert_true(
            attributes[0].id
            == LaunchAttributeID.PROGRAMMATIC_STREAM_SERIALIZATION
        )


def run_chain[pdl_level: PDLLevel](ctx: DeviceContext) raises:
    comptime iterations = 8
    var a = ctx.enqueue_create_buffer[.int32](N)
    var b = ctx.enqueue_create_buffer[.int32](N)
    a.enqueue_fill(0)
    b.enqueue_fill(0)

    for k in range(iterations):
        ctx.enqueue_function[produce](
            a,
            Int32(k),
            execution_config=pdl_launch_config(
                grid_dim=NUM_BLOCKS, block_dim=BLOCK_SIZE, pdl_level=pdl_level
            ),
        )
        ctx.enqueue_function[consume](
            b,
            a,
            execution_config=pdl_launch_config(
                grid_dim=NUM_BLOCKS, block_dim=BLOCK_SIZE, pdl_level=pdl_level
            ),
        )

    with b.map_to_host() as host:
        for i in range(N):
            assert_equal(host[i], 2 * Int32(iterations - 1 + i))


def test_pdl_chain(ctx: DeviceContext) raises:
    run_chain[PDLLevel.OFF](ctx)
    run_chain[PDLLevel.ON](ctx)


def main() raises:
    test_config_type()
    test_config_dims()
    test_config_attributes()
    test_other_target()
    with DeviceContext() as ctx:
        test_pdl_chain(ctx)
