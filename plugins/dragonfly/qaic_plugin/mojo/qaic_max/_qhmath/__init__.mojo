# ===----------------------------------------------------------------------=== #
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
#
# Derived from QHLHub (https://github.com/qualcomm/QHLHub, commit c918d6f),
# qhl/vector/inc/internal/qhmath_hvx_vector.h: the `c*_coeffs_tanh_vhf`
# tables and `qhmath_hvx_tanh_vhf`. Modular reimplemented the evaluation
# (IEEE arithmetic, a different vlut sequence), clamps the index with an
# exact scale, and adds an |x| < 0.03 branch. The full license text is in
# LICENSE in this directory.
# This file is not covered by the MAX License.
# ===----------------------------------------------------------------------=== #
"""QHLHub-derived HVX math."""
