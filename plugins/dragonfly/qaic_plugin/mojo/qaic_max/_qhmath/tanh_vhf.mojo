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
"""Piecewise polynomial `tanh` for float16 HVX vectors."""

from std.memory import bitcast

from .._hvx_lut import lookup_f32


# Degree 4 polynomials in x for tanh on 16 segments of [-4, 4]:
# QHLHub `c0_coeffs_tanh_vhf` .. `c4_coeffs_tanh_vhf`, entries 16 to 31.
comptime _TANH_C0 = SIMD[.float32, 16](
    -0.7345475568120874,
    -0.5546634274947786,
    -0.30910780976401864,
    -0.03278632152275207,
    0.1451431871609979,
    0.10766217429485533,
    0.00868195702352681,
    -1.7514519177197485e-06,
    8.292502804402302e-06,
    -0.010083668774086577,
    -0.11160466734648895,
    -0.1423492306273432,
    0.03791699296918527,
    0.3108887084130798,
    0.5568707173016321,
    0.7351867835097498,
)
comptime _TANH_C1 = SIMD[.float32, 16](
    0.23781742408639406,
    0.44509672718558563,
    0.7751567819158192,
    1.2199672730840527,
    1.5735557090323564,
    1.4559804828809917,
    1.0544128734574438,
    0.999606617628598,
    0.9994000347080412,
    1.0622444462007428,
    1.4687812706016867,
    1.567101502683713,
    1.210914489892121,
    0.7725397578509926,
    0.4423809161815425,
    0.23714001854743097,
)
comptime _TANH_C2 = SIMD[.float32, 16](
    0.08144078486916961,
    0.17110220387799052,
    0.3377054448836596,
    0.6067882186508622,
    0.8710696625833367,
    0.7345206542995165,
    0.11581799000544123,
    -0.007520214044069634,
    0.009243812060476073,
    -0.13197942905812982,
    -0.7500264757233861,
    -0.8654927560645292,
    -0.6008088538722232,
    -0.3362648607271686,
    -0.16985008941642982,
    -0.08117175178897969,
)
comptime _TANH_C3 = SIMD[.float32, 16](
    0.01259477976101088,
    0.029850008787884196,
    0.06727817506142127,
    0.13977522109163484,
    0.22783343445816834,
    0.1580474139580918,
    -0.2709405374639698,
    -0.38175545343565576,
    -0.386990904558361,
    -0.25633433312502546,
    0.16635275531069293,
    0.22569714036915725,
    0.13802300125524244,
    0.06692611557939782,
    0.029593631074237056,
    0.01254732129361526,
)
comptime _TANH_C4 = SIMD[.float32, 16](
    0.000740239521641662,
    0.001986780527810875,
    0.005144262527834039,
    0.012483887160861117,
    0.023520628015600863,
    0.010251174828734264,
    -0.1026295908183462,
    -0.1302874253678156,
    0.13551707922046544,
    0.09774867864572642,
    -0.011911047031281314,
    -0.02321452612417025,
    -0.01229166335433884,
    -0.00511203312936808,
    -0.001967109660154271,
    -0.0007371019869240934,
)


@inline(.always)
def _tanh_lut(x: SIMD) -> type_of(x):
    """Computes `tanh(x)` for float16 x 64, derived from QHLHub
    `qhmath_hvx_tanh_vhf`.

    Uses `x` for |x| < 0.03, a degree 4 polynomial per segment of width 0.5
    on [-4, 4] computed in float32, a line on 4 < |x| <= 5, and 1 beyond.
    """
    comptime assert x.dtype == .float16 and x.length == 64
    comptime F = type_of(x)

    # t in [16, 32), so the top 4 mantissa bits are the segment index.
    var t = (x.clamp(-4, 3.99) + F(4)) * F(2) + F(16)
    comptime U = SIMD[.uint16, x.length]
    var idx = ((bitcast[.uint16](t) >> U(6)) & U(0xF)) | U(0xF000)

    var xf = x.cast[.float32]()
    var p = lookup_f32[_TANH_C4](idx)
    p = p * xf + lookup_f32[_TANH_C3](idx)
    p = p * xf + lookup_f32[_TANH_C2](idx)
    p = p * xf + lookup_f32[_TANH_C1](idx)
    p = p * xf + lookup_f32[_TANH_C0](idx)
    var poly = p.cast[x.dtype]()

    # Line from (4, tanh(4)) to (5, tanh(5)), capped at 1, with the sign of x.
    comptime slope = 1 - 0.9993296
    var a = abs(x)
    var line = min(F(1 - 5 * slope) + F(slope) * a, F(1))
    line = bitcast[x.dtype](
        bitcast[.uint16](line) | (bitcast[.uint16](x) & U(0x8000))
    )
    # The segment fits are not exact at 0, so use tanh(x) ~= x there. The
    # error x^3 / 3 is below half an ulp.
    var r = a.gt(F(4)).select(line, poly)
    return a.lt(F(0.03)).select(x, r)
