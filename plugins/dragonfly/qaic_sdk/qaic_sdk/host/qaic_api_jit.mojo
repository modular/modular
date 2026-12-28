# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries. All rights reserved.
# Confidential and Proprietary - Qualcomm Technologies, Inc. and/or its subsidiaries.
#
# -----------------------------------------------------------------------------
#
# Declarations reproduced from the Qualcomm Cloud AI SDK header QAicApiJit.h.
# This file is not covered by the MAX License. See plugins/dragonfly/packaging/NOTICE.

from .qaic_runtime_types import QAicBuf


@fieldwise_init
struct QAicJitScalarArg(TrivialRegisterPassable):
    """Mirrors `JitScalarArg`."""

    var data: UInt64
    var size: UInt32


# QAicDevBufferResidency
comptime QAIC_DEV_BUF_RESIDENT_CMD: UInt32 = 0
comptime QAIC_DEV_BUF_RESIDENT_CMD_BUF: UInt32 = 1
comptime QAIC_DEV_BUF_RESIDENT_KEEP: UInt32 = 2

# QAicDevBufferMapRule
comptime QAIC_DEV_BUF_AUTO_MAP: UInt32 = 0
comptime QAIC_DEV_BUF_DEFERRED_MAP: UInt32 = 1

# QAicDevBufferAddrMode
comptime QAIC_DEV_BUF_ADDR_MODE_HSV32: UInt32 = 0
comptime QAIC_DEV_BUF_ADDR_MODE_HSV39: UInt32 = 1


@fieldwise_init
struct QAicBufferDescriptor(TrivialRegisterPassable):
    """Mirrors `QAicBufferDescriptor_t`."""

    var buffer: QAicBuf
    var offset: UInt64
    var length: UInt64
    var residency: UInt32
    var map_rule: UInt32
    var addr_mode: UInt32
