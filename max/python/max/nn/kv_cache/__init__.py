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

"""Key-value cache types for MAX layers.

Defines cache parameters, host-side buffers, and the input values that
attention layers consume, for paged and recurrent caches alike.
"""

from .cache_params import (
    PACKED_PAGE_STRIDE,
    BatchCharacteristics,
    CacheLeafKind,
    CacheLeafParamInterface,
    HostStagingAlloc,
    KVCacheAssignments,
    KVCacheBuffer,
    KVCacheBufferInterface,
    KVCacheContextParallel,
    KVCacheGroupId,
    KVCacheMemory,
    KVCacheParamInterface,
    KVCacheParams,
    KVCacheQuantizationConfig,
    KVConnectorConfigInterface,
    KVConnectorType,
    KVHashAlgo,
    KVLeafRegion,
    MHAKVCacheParams,
    MLAKVCacheParams,
    MSAIndexKVCacheParams,
    MSAKVCacheParams,
    MultiKVCacheBuffer,
    MultiKVCacheParams,
    NullKVConnectorConfig,
    PagedKVLeafRegion,
    RecurrentKVLeafRegion,
    RecurrentStateBuffer,
    RecurrentStateParams,
    RecurrentStateRegion,
    ScratchRecurrentKVLeafRegion,
    StaticKVPages,
    compute_max_seq_len_fitting_in_cache,
    compute_num_device_blocks,
    estimated_memory_size,
    max_pages_per_request,
    packed_page_stride,
    recurrent_leaf,
    recurrent_leaves,
    spec_decode_cache_slack,
)
from .input_types import (
    MIXED_STEP_SPLIT_SIZE,
    KVCacheInputs,
    KVCacheInputsPerDevice,
    PagedCacheValues,
    RecurrentLeafInputs,
    RecurrentStateInputsPerDevice,
    SplitKVHeadDims,
)
from .metrics import KVCacheMetrics
from .utils import (
    AttnKey,
    AttnKeyInterface,
    MHAAttnKey,
    MLAAttnKey,
    MSAAttnKey,
    MSAIndexAttnKey,
    build_max_lengths_tensors,
    padded_lut_cols,
)

__all__ = [
    "MIXED_STEP_SPLIT_SIZE",
    "PACKED_PAGE_STRIDE",
    "AttnKey",
    "AttnKeyInterface",
    "BatchCharacteristics",
    "CacheLeafKind",
    "CacheLeafParamInterface",
    "HostStagingAlloc",
    "KVCacheAssignments",
    "KVCacheBuffer",
    "KVCacheBufferInterface",
    "KVCacheContextParallel",
    "KVCacheGroupId",
    "KVCacheInputs",
    "KVCacheInputsPerDevice",
    "KVCacheMemory",
    "KVCacheMetrics",
    "KVCacheParamInterface",
    "KVCacheParams",
    "KVCacheQuantizationConfig",
    "KVConnectorConfigInterface",
    "KVConnectorType",
    "KVHashAlgo",
    "KVLeafRegion",
    "MHAAttnKey",
    "MHAKVCacheParams",
    "MLAAttnKey",
    "MLAKVCacheParams",
    "MSAAttnKey",
    "MSAIndexAttnKey",
    "MSAIndexKVCacheParams",
    "MSAKVCacheParams",
    "MultiKVCacheBuffer",
    "MultiKVCacheParams",
    "NullKVConnectorConfig",
    "PagedCacheValues",
    "PagedKVLeafRegion",
    "RecurrentKVLeafRegion",
    "RecurrentLeafInputs",
    "RecurrentStateBuffer",
    "RecurrentStateInputsPerDevice",
    "RecurrentStateParams",
    "RecurrentStateRegion",
    "ScratchRecurrentKVLeafRegion",
    "SplitKVHeadDims",
    "StaticKVPages",
    "build_max_lengths_tensors",
    "compute_max_seq_len_fitting_in_cache",
    "compute_num_device_blocks",
    "estimated_memory_size",
    "max_pages_per_request",
    "packed_page_stride",
    "padded_lut_cols",
    "recurrent_leaf",
    "recurrent_leaves",
    "spec_decode_cache_slack",
]
