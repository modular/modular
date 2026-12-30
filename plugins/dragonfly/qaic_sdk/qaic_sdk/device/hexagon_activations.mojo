# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries. All rights reserved.
# Confidential and Proprietary - Qualcomm Technologies, Inc. and/or its subsidiaries.
#
# -----------------------------------------------------------------------------
#
# Code derived from the Qualcomm Cloud AI SDK header QAicHexagonActivations.h.
# This file is not covered by the MAX License. See plugins/dragonfly/packaging/NOTICE.


@inline(.always)
def exp_approx_fp16[W: SIMDLength](x: SIMD[.float16, W]) -> type_of(x):
    # Range reduction: exp(x) = 2^z with z = x / ln(2).
    comptime inv_ln2 = SIMD[.float16, W](1.442695040)
    var z = x * inv_ln2

    var vi = z.cast[.int16]()
    var zRoundHF = vi.cast[.float16]()
    var r = z - zRoundHF

    # Polynomial approximation of 2^r.
    comptime c0 = SIMD[.float16, W](from_bits=UInt16(0x3C00))
    comptime c1 = SIMD[.float16, W](from_bits=UInt16(0x3998))
    comptime c2 = SIMD[.float16, W](from_bits=UInt16(0x33BF))

    var p = c1 + c2 * r
    p = c0 + p * r

    # Scale by 2^vi through the fp16 exponent field.
    var clamped = vi.clamp(SIMD[.int16, W](-14), SIMD[.int16, W](15))
    var scale_bits = (clamped + SIMD[.int16, W](15)) << SIMD[.int16, W](10)
    var scale = SIMD[.float16, W](from_bits=scale_bits.cast[.uint16]())
    p *= scale

    # 2^vi for vi < -14 is below the fp16 normal range; flush to zero.
    var underflow = SIMD[.bool, W](vi.lt(SIMD[.int16, W](-14)))
    p = underflow.select(SIMD[.float16, W](0), p)

    return p
