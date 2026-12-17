# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# All rights reserved.
# Confidential and Proprietary - Qualcomm Technologies, Inc.
#
# -----------------------------------------------------------------------------
#
# Declarations reproduced from the Qualcomm Cloud AI SDK header QAicHexagonHMX.h.
# This file is not covered by the MAX License. See plugins/dragonfly/packaging/NOTICE.


@fieldwise_init
struct QAicHMXDims(TrivialRegisterPassable):
    """Mirrors the memory layout of the `QAicHMXDims<Layout>` class."""

    var n_dim: Int32
    var x_dim: Int32
    var y_dim: Int32
    var d_dim: Int32
    var elem_size: Int32
