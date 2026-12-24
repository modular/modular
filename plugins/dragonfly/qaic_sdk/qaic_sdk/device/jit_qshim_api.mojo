# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# All rights reserved.
# Confidential and Proprietary - Qualcomm Technologies, Inc.
#
# -----------------------------------------------------------------------------
#
# Declarations reproduced from the Qualcomm Cloud AI SDK header jit_qshim_api.h.
# This file is not covered by the MAX License. See plugins/dragonfly/packaging/NOTICE.

from std.collections import OptionalReg


comptime INVALID_UDMA_HANDLE: UInt32 = 0xFFFFFFFF

comptime LOG_MASK_NONE: UInt32 = 0x0
comptime LOG_MASK_FATAL: UInt32 = 0x1
comptime LOG_MASK_ERROR: UInt32 = 0x2
comptime LOG_MASK_WARN: UInt32 = 0x4
comptime LOG_MASK_INFO: UInt32 = 0x8
comptime LOG_MASK_DEBUG: UInt32 = 0x10
comptime LOG_MASK_INVALID: UInt32 = 0x7F

comptime ECC_MEM_VTCM: UInt32 = 0

comptime MCSP_0: UInt32 = 0
comptime MCSP_1: UInt32 = 1
comptime MCSP_2: UInt32 = 2
comptime MCSP_3: UInt32 = 3
comptime MCSP_4: UInt32 = 4
comptime MCSP_5: UInt32 = 5
comptime MCSP_6: UInt32 = 6
comptime MCSP_7: UInt32 = 7
comptime MCSP_8: UInt32 = 8
comptime MCSP_9: UInt32 = 9
comptime MCSP_10: UInt32 = 10
comptime MCSP_11: UInt32 = 11
comptime MCSP_12: UInt32 = 12
comptime MCSP_13: UInt32 = 13
comptime MCSP_14: UInt32 = 14
comptime MCSP_15: UInt32 = 15

comptime QSHIM_QUERY_THREAD_ID: UInt32 = 0
comptime QSHIM_QUERY_NUM_THREADS: UInt32 = 1
comptime QSHIM_QUERY_CORE_ID: UInt32 = 2
comptime QSHIM_QUERY_NUM_CORES: UInt32 = 3
comptime QSHIM_QUERY_VTCM_SIZE: UInt32 = 4
comptime QSHIM_QUERY_NUM_HVX_UNITS: UInt32 = 5
comptime QSHIM_QUERY_HMX_THREAD_ID: UInt32 = 6

comptime AIC_JIT_UDMA_DESC_TYPE_2D: UInt32 = 0
comptime AIC_JIT_UDMA_DESC_TYPE_2D_EXT_VA: UInt32 = 2
comptime AIC_JIT_UDMA_DESC_TYPE_CONST_FILL: UInt32 = 8
comptime AIC_JIT_UDMA_DESC_TYPE_2D_WIDE: UInt32 = 9
comptime AIC_JIT_UDMA_DESC_TYPE_2D_WIDE_EXT_VA: UInt32 = 10


@fieldwise_init
struct QShimUdmaDescCommonAttrs(TrivialRegisterPassable):
    """Mirrors `QShimUdmaDescCommonAttrs`."""

    var order_and_reserved: UInt32


@fieldwise_init
struct QShim2DUdmaDescAttrs[
    common_origin: MutOrigin = MutUnsafeUntrackedOrigin
](TrivialRegisterPassable):
    """Mirrors `QShim2DUdmaDescAttrs`.

    Parameters:
        common_origin: The origin of the attributes `common_attrs` points to.
    """

    var desc_type_reserved: UInt32
    var height_width: UInt32
    var dest_stride_src_stride: UInt32
    var reserved: UInt32

    var common_attrs: OptionalReg[
        MutPointer[QShimUdmaDescCommonAttrs, Self.common_origin]
    ]


@fieldwise_init
struct AicJit2DUdmaDescParams[
    common_origin: MutOrigin = MutUnsafeUntrackedOrigin
](TrivialRegisterPassable):
    """Mirrors `AicJit2DUdmaDescParams`.

    Parameters:
        common_origin: The origin of the attributes `common_attrs` points to.
    """

    var desc_type: UInt32
    var height: UInt32
    var width: UInt32
    var dest_stride: UInt32
    var src_stride: UInt32
    var fill_value: UInt32

    var common_attrs: OptionalReg[
        MutPointer[QShimUdmaDescCommonAttrs, Self.common_origin]
    ]


@fieldwise_init
struct QShimThreadSyncStruct(TrivialRegisterPassable):
    """Mirrors `QShimThreadSyncStruct`."""

    var thread_mask: Int32
    var data: Int32
