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
"""Cross-NSP barriers that depend on the target, moved from `qaic_std.sync`."""

from qaic_std import qshim
from qaic_std.sync import (
    _sync_threads,
    sync_hmx_and_dma_threads,
    sync_hvx_and_dma_threads,
    sync_hvx_and_hmx_threads,
    sync_hvx_threads,
)
from qaic_std.target import dma_thread_id, hmx_thread_id, npu_num_cores
from std.sys.info import _accelerator_arch

from .target import nsp_mask, thread_mask


@inline(.always)
def sync_threads[
    target_arch: StaticString = _accelerator_arch(),
    //,
    mask: Int = thread_mask[target_arch](),
    long_pause: Bool = True,
    *,
    name: StaticString = String(mask) + "_sync_all_syncpoint",
](thread_id: UInt32):
    """Barrier over the threads set in the `mask`.

    With no parameters, synchronizes every thread the launch dispatches per
    core. Pass an explicit `name` and `mask` to synchronize a distinct subset;
    the name identifies a syncpoint and must be unique per participant set, or
    barriers over different masks under one name will deadlock.

    Parameters:
        target_arch: Accelerator arch string; defaults to the compile target.
        mask: The exact set of threads calling this barrier.
        long_pause: Use the longer Hexagon `pause` while spinning.
        name: Syncpoint symbol name.

    Args:
        thread_id: The calling thread's id.
    """
    _sync_threads[name, mask, long_pause](thread_id)


@inline(.always)
def sync_threads_across_nsps[
    target_arch: StaticString = _accelerator_arch(),
    //,
    mask: Int = thread_mask[target_arch](),
    long_pause: Bool = True,
    *,
    name: StaticString = String(mask) + "_sync_nsps_syncpoint",
](thread_id: UInt32, cores: Int = npu_num_cores()):
    """All-thread barrier across the participating NSP cores.

    Every thread the launch dispatches must call this.

    Parameters:
        target_arch: Accelerator arch string; defaults to the compile target.
        mask: The exact set of threads calling this barrier.
        long_pause: Use the longer Hexagon `pause` while spinning.
        name: Syncpoint symbol name.

    Args:
        thread_id: The calling thread's id.
        cores: Number of participating NSP cores; defaults to this dispatch's
            core count.
    """
    var _nsp_mask = nsp_mask(cores)

    sync_threads[mask, long_pause, name=name](thread_id)
    if thread_id == UInt32(dma_thread_id[target_arch]()):
        _ = qshim.qshim_sync_nsps(UInt32(_nsp_mask))
    sync_threads[mask, long_pause, name=name](thread_id)


@inline(.always)
def sync_hvx_threads_across_nsps[
    target_arch: StaticString = _accelerator_arch(),
](thread_id: UInt32, cores: Int = npu_num_cores()):
    """HVX-only barrier across the participating NSP cores.

    Parameters:
        target_arch: Accelerator arch string; defaults to the compile target.

    Args:
        thread_id: The calling thread's id.
        cores: Number of participating NSP cores; defaults to this dispatch's
            core count.
    """
    var mask = nsp_mask(cores)

    sync_hvx_threads[target_arch](thread_id)
    if thread_id == 0:
        _ = qshim.qshim_sync_nsps(UInt32(mask))
    sync_hvx_threads[target_arch](thread_id)


@inline(.always)
def sync_hvx_and_hmx_threads_across_nsps[
    target_arch: StaticString = _accelerator_arch(),
](thread_id: UInt32, cores: Int = npu_num_cores()):
    """HVX + HMX barrier across the participating NSP cores.

    The HMX thread is the delegate: it owns the transfers this barrier fences.

    Parameters:
        target_arch: Accelerator arch string; defaults to the compile target.

    Args:
        thread_id: The calling thread's id.
        cores: Number of participating NSP cores; defaults to this dispatch's
            core count.
    """
    var mask = nsp_mask(cores)

    sync_hvx_and_hmx_threads[target_arch](thread_id)
    if thread_id == UInt32(hmx_thread_id[target_arch]()):
        _ = qshim.qshim_sync_nsps(UInt32(mask))
    sync_hvx_and_hmx_threads[target_arch](thread_id)


@inline(.always)
def sync_hvx_and_dma_threads_across_nsps[
    target_arch: StaticString = _accelerator_arch(),
](thread_id: UInt32, cores: Int = npu_num_cores()):
    """HVX + DMA barrier across the participating NSP cores.

    The DMA thread is the delegate: it owns the transfers this barrier fences.

    Parameters:
        target_arch: Accelerator arch string; defaults to the compile target.

    Args:
        thread_id: The calling thread's id.
        cores: Number of participating NSP cores; defaults to this dispatch's
            core count.
    """
    var mask = nsp_mask(cores)

    sync_hvx_and_dma_threads[target_arch](thread_id)
    if thread_id == UInt32(dma_thread_id[target_arch]()):
        _ = qshim.qshim_sync_nsps(UInt32(mask))
    sync_hvx_and_dma_threads[target_arch](thread_id)


@inline(.always)
def sync_hmx_and_dma_threads_across_nsps[
    target_arch: StaticString = _accelerator_arch(),
](thread_id: UInt32, cores: Int = npu_num_cores()):
    """HMX + DMA barrier across the participating NSP cores.

    Parameters:
        target_arch: Accelerator arch string; defaults to the compile target.

    Args:
        thread_id: The calling thread's id.
        cores: Number of participating NSP cores; defaults to this dispatch's
            core count.
    """
    var mask = nsp_mask(cores)

    sync_hmx_and_dma_threads[target_arch](thread_id)
    if thread_id == UInt32(hmx_thread_id[target_arch]()):
        _ = qshim.qshim_sync_nsps(UInt32(mask))
    sync_hmx_and_dma_threads[target_arch](thread_id)
