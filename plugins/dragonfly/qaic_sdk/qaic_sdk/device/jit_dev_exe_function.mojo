# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# All rights reserved.
# Confidential and Proprietary - Qualcomm Technologies, Inc.
#
# -----------------------------------------------------------------------------
#
# Declarations reproduced from the Qualcomm Cloud AI SDK header jit_dev_exe_function.h.
# This file is not covered by the MAX License. See plugins/dragonfly/packaging/NOTICE.


@fieldwise_init
struct AicJitEntryPointConfig(TrivialRegisterPassable):
    """Mirrors `AicJitEntryPointConfig`."""

    var core_id: UInt32
    var num_cores: UInt32
    var thread_id: UInt32
    var num_threads: UInt32


struct AicJitPointerArray(TrivialRegisterPassable):
    """Mirrors `AicJitPointerArray`.

    `pointers` is the first element of the trailing flexible array of 64-bit
    `AicJitPtr` words.
    """

    var num_pointers: UInt32
    var reserved: UInt32
    var pointers: UInt64
