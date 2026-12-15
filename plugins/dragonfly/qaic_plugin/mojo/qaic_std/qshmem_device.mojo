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
"""QAIC qshmem device runtime bindings for Mojo.

This module provides Mojo bindings for the QAIC qshmem (collective
shared-memory) device API. Every function here is NSP0-only: calling from
any other NSP returns `QSHMEM_ERROR_INVALID_PARAM`. Host-side setup
(communicator creation, collective allocation) lives in
`qaic_max.host.qshmem`; a kernel must run on memory returned by that
module's `qshmem_malloc` before any of these calls are meaningful.

Fence, quiet, and barrier are exported by the SDK but documented as always
returning `QSHMEM_ERROR_UNSUPPORTED` today. They are still bound here for
ABI completeness/parity with the header, not because they currently do
anything.

IMPORTANT: These functions are only callable from device code compiled for
the QAIC target (hexagon-unknown-linux-musl). They will not work in host code.

Reference: /opt/qti-aic/dev/inc/jit/jit_qshmem_api.h
"""

from qaic_sdk.device.jit_qshmem_api import (
    QSHMEM_CMP_EQ,
    QSHMEM_CMP_GE,
    QSHMEM_CMP_GT,
    QSHMEM_CMP_LE,
    QSHMEM_CMP_LT,
    QSHMEM_CMP_NE,
    QSHMEM_ERROR_AGAIN,
    QSHMEM_ERROR_INVALID_PARAM,
    QSHMEM_ERROR_UNSUPPORTED,
    QSHMEM_SIGNAL_SET,
    QSHMEM_SUCCESS,
    QSHMEM_TRANSFER_GET,
    QSHMEM_TRANSFER_PUT,
    QshmemTimingSample,
    qshim_qshmem_get_last_timing,
    qshmem_barrier_all,
    qshmem_enqueue,
    qshmem_enqueue_finish,
    qshmem_fence,
    qshmem_float_get,
    qshmem_get_mem,
    qshmem_get_mem_nbi,
    qshmem_int_get,
    qshmem_my_pe,
    qshmem_n_pes,
    qshmem_put_mem,
    qshmem_put_mem_nbi,
    qshmem_quiet,
    qshmem_run,
    qshmem_signal_op,
    qshmem_uint_get,
    qshmem_wait_until,
)

# A semaphore-gated block: `qshmem_enqueue` appends one GET or PUT descriptor
# to the open block, `qshmem_enqueue_finish` appends the last one and closes
# it, and `qshmem_run` releases one closed block and waits for it. Direct
# get/put calls return `QSHMEM_ERROR_AGAIN` while a block is open or closed but
# not released.
#
# `dest` and `source` are plain `void *` in the SDK, not the 64-bit `AicJitPtr`
# the qshim uDMA submits take (see `_to_aic_jit_ptr` in `qshim.mojo`), so the
# bindings pass `Pointer` values through unchanged. This path is not yet tested
# on hardware.
#
# `qshim_qshmem_get_last_timing` fills `QshmemTimingSample` only in SDK builds
# with `QSHMEM_DEBUG_TIMING`.
