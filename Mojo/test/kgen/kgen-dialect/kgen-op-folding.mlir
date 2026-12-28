// RUN: kgen-opt -canonicalize -mlir-print-debuginfo %s | FileCheck %s

// CHECK-LABEL: @int_literal_to_float_literal
kgen.func @int_literal_to_float_literal() ->
  (!pop.float_literal, !pop.float_literal) {
  %il1 = kgen.param.constant: !pop.float_literal = <#pop<int_to_float_literal<5>>>
  // sugar_alias wraps IntLiteralAttr{42} (sugared) over IntLiteralAttr{5} (expanded).
  %il2 = kgen.param.constant: !pop.float_literal = <#pop<int_to_float_literal<sugar_alias(42, 5)>>>
  // CHECK: #pop.float_literal<5|1>
  hlcf.return %il1, %il2 : !pop.float_literal, !pop.float_literal
}


// CHECK-LABEL: @float_literal_isa
kgen.func @float_literal_isa() -> (
  i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
) {
  // CHECK-DAG: [[FALSE:%.*]] = kgen.param.constant: i1 = <0>
  // CHECK-DAG: [[TRUE:%.*]] = kgen.param.constant: i1 = <1>
  // CHECK: hlcf.return

  // CHECK-SAME: [[TRUE]]
  %b1 = kgen.param.constant: i1 = <#pop<float_literal_isa<normal #pop.float_literal<0|1>>>>
  // CHECK-SAME: [[FALSE]]
  %b2 = kgen.param.constant: i1 = <#pop<float_literal_isa<neg_zero #pop.float_literal<0|1>>>>

  // CHECK-SAME: [[TRUE]]
  %b3 = kgen.param.constant: i1 = <#pop<float_literal_isa<neg_zero #pop.float_literal<neg_zero>>>>
  // CHECK-SAME: [[FALSE]]
  %b4 = kgen.param.constant: i1 = <#pop<float_literal_isa<normal #pop.float_literal<neg_zero>>>>

  // CHECK-SAME: [[TRUE]]
  %b5 = kgen.param.constant: i1 = <#pop<float_literal_isa<inf #pop.float_literal<inf>>>>
  // CHECK-SAME: [[FALSE]]
  %b6 = kgen.param.constant: i1 = <#pop<float_literal_isa<normal #pop.float_literal<inf>>>>

  // CHECK-SAME: [[TRUE]]
  %b7 = kgen.param.constant: i1 = <#pop<float_literal_isa<neg_inf #pop.float_literal<neg_inf>>>>
  // CHECK-SAME: [[FALSE]]
  %b8 = kgen.param.constant: i1 = <#pop<float_literal_isa<normal #pop.float_literal<neg_inf>>>>

  // CHECK-SAME: [[TRUE]]
  %b9 = kgen.param.constant: i1 = <#pop<float_literal_isa<nan #pop.float_literal<nan>>>>
  // CHECK-SAME: [[FALSE]]
  %b10 = kgen.param.constant: i1 = <#pop<float_literal_isa<normal #pop.float_literal<nan>>>>
  // sugar_alias wraps FloatLiteralAttr{42} (sugared) over FloatLiteralAttr{0/1} (expanded).
  // float_literal_isa<normal> of a normal zero value returns true.
  // CHECK-SAME: [[TRUE]]
  %b11 = kgen.param.constant: i1 = <#pop<float_literal_isa<normal sugar_alias(#pop.float_literal<42|1>, #pop.float_literal<0|1>)>>>

  hlcf.return %b1, %b2, %b3, %b4, %b5, %b6, %b7, %b8, %b9, %b10, %b11
    : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
}

// CHECK-LABEL: @float_literal_cmp_normal_diff
kgen.func @float_literal_cmp_normal_diff() -> (i1, i1, i1, i1, i1, i1, i1) {
  // CHECK-DAG: [[FALSE:%.*]] = kgen.param.constant: i1 = <0>
  // CHECK-DAG: [[TRUE:%.*]] = kgen.param.constant: i1 = <1>
  // CHECK: hlcf.return

  // Test normal cases with different normal numbers
  // CHECK-SAME: [[FALSE]]
  %b1 = kgen.param.constant: i1 = <#pop<float_literal_cmp<eq #pop.float_literal<5|3>, #pop.float_literal<8|3>>>>
  // CHECK-SAME: [[TRUE]]
  %b2 = kgen.param.constant: i1 = <#pop<float_literal_cmp<ne #pop.float_literal<5|3>, #pop.float_literal<8|3>>>>
  // CHECK-SAME: [[TRUE]]
  %b3 = kgen.param.constant: i1 = <#pop<float_literal_cmp<lt #pop.float_literal<5|3>, #pop.float_literal<8|3>>>>
  // CHECK-SAME: [[TRUE]]
  %b4 = kgen.param.constant: i1 = <#pop<float_literal_cmp<le #pop.float_literal<5|3>, #pop.float_literal<8|3>>>>
  // CHECK-SAME: [[FALSE]]
  %b5 = kgen.param.constant: i1 = <#pop<float_literal_cmp<gt #pop.float_literal<5|3>, #pop.float_literal<8|3>>>>
  // CHECK-SAME: [[FALSE]]
  %b6 = kgen.param.constant: i1 = <#pop<float_literal_cmp<ge #pop.float_literal<5|3>, #pop.float_literal<8|3>>>>
  // sugar_alias wraps FloatLiteralAttr{42} (sugared) over FloatLiteralAttr{5/3} and {8/3} (expanded).
  // 5/3 < 8/3 is true.
  // CHECK-SAME: [[TRUE]]
  %b7 = kgen.param.constant: i1 = <#pop<float_literal_cmp<lt sugar_alias(#pop.float_literal<42|1>, #pop.float_literal<5|3>), sugar_alias(#pop.float_literal<42|1>, #pop.float_literal<8|3>)>>>

  hlcf.return %b1, %b2, %b3, %b4, %b5, %b6, %b7 : i1, i1, i1, i1, i1, i1,
    i1
}

// CHECK-LABEL: @float_literal_cmp_normal_same
kgen.func @float_literal_cmp_normal_same() -> (i1, i1, i1, i1, i1, i1) {
  // CHECK-DAG: [[TRUE:%.*]] = kgen.param.constant: i1 = <1>
  // CHECK-DAG: [[FALSE:%.*]] = kgen.param.constant: i1 = <0>
  // CHECK: hlcf.return

  // Test normal cases with the same normal number
  // CHECK-SAME: [[TRUE]]
  %b1 = kgen.param.constant: i1 = <#pop<float_literal_cmp<eq #pop.float_literal<5|3>, #pop.float_literal<5|3>>>>
  // CHECK-SAME: [[FALSE]]
  %b2 = kgen.param.constant: i1 = <#pop<float_literal_cmp<ne #pop.float_literal<5|3>, #pop.float_literal<5|3>>>>
  // CHECK-SAME: [[FALSE]]
  %b3 = kgen.param.constant: i1 = <#pop<float_literal_cmp<lt #pop.float_literal<5|3>, #pop.float_literal<5|3>>>>
  // CHECK-SAME: [[TRUE]]
  %b4 = kgen.param.constant: i1 = <#pop<float_literal_cmp<le #pop.float_literal<5|3>, #pop.float_literal<5|3>>>>
  // CHECK-SAME: [[FALSE]]
  %b5 = kgen.param.constant: i1 = <#pop<float_literal_cmp<gt #pop.float_literal<5|3>, #pop.float_literal<5|3>>>>
  // CHECK-SAME: [[TRUE]]
  %b6 = kgen.param.constant: i1 = <#pop<float_literal_cmp<ge #pop.float_literal<5|3>, #pop.float_literal<5|3>>>>

  hlcf.return %b1, %b2, %b3, %b4, %b5, %b6: i1, i1, i1, i1, i1, i1
}

// CHECK-LABEL: @float_literal_cmp_neg_zero
kgen.func @float_literal_cmp_neg_zero() -> (i1, i1, i1, i1, i1, i1, i1, i1, i1) {
  // CHECK-DAG: [[TRUE:%.*]] = kgen.param.constant: i1 = <1>
  // CHECK-DAG: [[FALSE:%.*]] = kgen.param.constant: i1 = <0>
  // CHECK: hlcf.return

  // Test negative zero cases
  // Note that in Python, -0 = 0
  // CHECK-SAME: [[TRUE]]
  %b1 = kgen.param.constant: i1 = <#pop<float_literal_cmp<eq #pop.float_literal<neg_zero>, #pop.float_literal<0|1>>>>
  // CHECK-SAME: [[TRUE]]
  %b2 = kgen.param.constant: i1 = <#pop<float_literal_cmp<eq #pop.float_literal<neg_zero>, #pop.float_literal<neg_zero>>>>
  // CHECK-SAME: [[FALSE]]
  %b3 = kgen.param.constant: i1 = <#pop<float_literal_cmp<ne #pop.float_literal<neg_zero>, #pop.float_literal<0|1>>>>
  // CHECK-SAME: [[FALSE]]
  %b4 = kgen.param.constant: i1 = <#pop<float_literal_cmp<lt #pop.float_literal<neg_zero>, #pop.float_literal<0|1>>>>
  // CHECK-SAME: [[TRUE]]
  %b5 = kgen.param.constant: i1 = <#pop<float_literal_cmp<le #pop.float_literal<neg_zero>, #pop.float_literal<0|1>>>>
  // CHECK-SAME: [[FALSE]]
  %b6 = kgen.param.constant: i1 = <#pop<float_literal_cmp<gt #pop.float_literal<0|1>, #pop.float_literal<neg_zero>>>>
  // CHECK-SAME: [[TRUE]]
  %b7 = kgen.param.constant: i1 = <#pop<float_literal_cmp<ge #pop.float_literal<0|1>, #pop.float_literal<neg_zero>>>>
  // CHECK-SAME: [[TRUE]]
  %b8 = kgen.param.constant: i1 = <#pop<float_literal_cmp<gt #pop.float_literal<5|3>, #pop.float_literal<neg_zero>>>>
  // CHECK-SAME: [[TRUE]]
  %b9 = kgen.param.constant: i1 = <#pop<float_literal_cmp<lt #pop.float_literal<-5|3>, #pop.float_literal<neg_zero>>>>

  hlcf.return %b1, %b2, %b3, %b4, %b5, %b6, %b7, %b8, %b9:
    i1, i1, i1, i1, i1, i1, i1, i1, i1
}

// CHECK-LABEL: @float_literal_cmp_inf
kgen.func @float_literal_cmp_inf() -> (i1, i1, i1, i1, i1, i1, i1, i1) {
  // CHECK-DAG: [[TRUE:%.*]] = kgen.param.constant: i1 = <1>
  // CHECK-DAG: [[FALSE:%.*]] = kgen.param.constant: i1 = <0>

  // CHECK: hlcf.return
  // Some infinity cases
  // CHECK-SAME: [[TRUE]]
  %b1 = kgen.param.constant: i1 = <#pop<float_literal_cmp<eq #pop.float_literal<inf>, #pop.float_literal<inf>>>>
  // CHECK-SAME: [[TRUE]]
  %b2 = kgen.param.constant: i1 = <#pop<float_literal_cmp<eq #pop.float_literal<neg_inf>, #pop.float_literal<neg_inf>>>>
  // CHECK-SAME: [[TRUE]]
  %b3 = kgen.param.constant: i1 = <#pop<float_literal_cmp<lt #pop.float_literal<neg_inf>, #pop.float_literal<5|3>>>>
  // CHECK-SAME: [[TRUE]]
  %b4= kgen.param.constant: i1 = <#pop<float_literal_cmp<gt #pop.float_literal<inf>, #pop.float_literal<5|3>>>>
  // CHECK-SAME: [[FALSE]]
  %b5= kgen.param.constant: i1 = <#pop<float_literal_cmp<gt #pop.float_literal<5|3>, #pop.float_literal<inf>>>>
  // CHECK-SAME: [[TRUE]]
  %b6= kgen.param.constant: i1 = <#pop<float_literal_cmp<gt #pop.float_literal<inf>, #pop.float_literal<0|1>>>>
  // CHECK-SAME: [[TRUE]]
  %b7= kgen.param.constant: i1 = <#pop<float_literal_cmp<gt #pop.float_literal<inf>, #pop.float_literal<neg_zero>>>>
  // CHECK-SAME: [[FALSE]]
  %b8= kgen.param.constant: i1 = <#pop<float_literal_cmp<gt #pop.float_literal<inf>, #pop.float_literal<nan>>>>

  hlcf.return %b1, %b2, %b3, %b4, %b5, %b6, %b7, %b8:
    i1, i1, i1, i1, i1, i1, i1, i1
}

// CHECK-LABEL: @float_literal_cmp_nan
kgen.func @float_literal_cmp_nan() -> (i1, i1, i1, i1, i1, i1) {
  // CHECK-DAG: [[FALSE:%.*]] = kgen.param.constant: i1 = <0>
  // CHECK-DAG: [[TRUE:%.*]] = kgen.param.constant: i1 = <1>
  // CHECK: hlcf.return

  // Some NAN cases
  // CHECK-SAME: [[FALSE]]
  %b1 = kgen.param.constant: i1 = <#pop<float_literal_cmp<eq #pop.float_literal<nan>, #pop.float_literal<nan>>>>
  // CHECK-SAME: [[TRUE]]
  %b2 = kgen.param.constant: i1 = <#pop<float_literal_cmp<ne #pop.float_literal<nan>, #pop.float_literal<nan>>>>
  // CHECK-SAME: [[FALSE]]
  %b3 = kgen.param.constant: i1 = <#pop<float_literal_cmp<lt #pop.float_literal<nan>, #pop.float_literal<nan>>>>
  // CHECK-SAME: [[FALSE]]
  %b4 = kgen.param.constant: i1 = <#pop<float_literal_cmp<le #pop.float_literal<nan>, #pop.float_literal<nan>>>>
  // CHECK-SAME: [[FALSE]]
  %b5 = kgen.param.constant: i1 = <#pop<float_literal_cmp<gt #pop.float_literal<nan>, #pop.float_literal<nan>>>>
  // CHECK-SAME: [[FALSE]]
  %b6 = kgen.param.constant: i1 = <#pop<float_literal_cmp<ge #pop.float_literal<nan>, #pop.float_literal<nan>>>>

  hlcf.return %b1, %b2, %b3, %b4, %b5, %b6: i1, i1, i1, i1, i1, i1
}

// CHECK-LABEL: @float_literal_binop_nan
kgen.func @float_literal_binop_nan() -> (
  !pop.float_literal, !pop.float_literal, !pop.float_literal,
  !pop.float_literal, !pop.float_literal, !pop.float_literal,
  !pop.float_literal, !pop.float_literal, !pop.float_literal,
  !pop.float_literal
  ) {
  // CHECK: [[NAN:%.*]] = kgen.param.constant: !pop.float_literal = <#pop.float_literal<nan>>
  // CHECK: hlcf.return

  // Nan always results in Nan
  // CHECK-SAME: [[NAN]]
  %r1 = kgen.param.constant: !pop.float_literal = <#pop<float_literal_bin<add #pop.float_literal<nan>, #pop.float_literal<5|3>>>>
  // CHECK-SAME: [[NAN]]
  %r2 = kgen.param.constant: !pop.float_literal = <#pop<float_literal_bin<sub #pop.float_literal<nan>, #pop.float_literal<5|3>>>>
  // CHECK-SAME: [[NAN]]
  %r3 = kgen.param.constant: !pop.float_literal = <#pop<float_literal_bin<mul #pop.float_literal<nan>, #pop.float_literal<5|3>>>>
  // CHECK-SAME: [[NAN]]
  %r4 = kgen.param.constant: !pop.float_literal = <#pop<float_literal_bin<truediv #pop.float_literal<nan>, #pop.float_literal<5|3>>>>
  // CHECK-SAME: [[NAN]]
  %r5 = kgen.param.constant: !pop.float_literal = <#pop<float_literal_bin<add #pop.float_literal<nan>, #pop.float_literal<5|3>>>>
  // CHECK-SAME: [[NAN]]
  %r6 = kgen.param.constant: !pop.float_literal = <#pop<float_literal_bin<add #pop.float_literal<5|3>, #pop.float_literal<nan>>>>
  // CHECK-SAME: [[NAN]]
  %r7 = kgen.param.constant: !pop.float_literal = <#pop<float_literal_bin<sub #pop.float_literal<5|3>, #pop.float_literal<nan>>>>
  // CHECK-SAME: [[NAN]]
  %r8 = kgen.param.constant: !pop.float_literal = <#pop<float_literal_bin<mul #pop.float_literal<5|3>, #pop.float_literal<nan>>>>
  // CHECK-SAME: [[NAN]]
  %r9 = kgen.param.constant: !pop.float_literal = <#pop<float_literal_bin<truediv #pop.float_literal<5|3>, #pop.float_literal<nan>>>>
  // CHECK-SAME: [[NAN]]
  %r10 = kgen.param.constant: !pop.float_literal = <#pop<float_literal_bin<add #pop.float_literal<5|3>, #pop.float_literal<nan>>>>

  hlcf.return %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9, %r10
  :
  !pop.float_literal, !pop.float_literal, !pop.float_literal,
  !pop.float_literal, !pop.float_literal, !pop.float_literal,
  !pop.float_literal, !pop.float_literal, !pop.float_literal,
  !pop.float_literal
}

// CHECK-LABEL: @float_literal_binop_uniques
kgen.func @float_literal_binop_uniques() ->
  (!pop.float_literal, !pop.float_literal, !pop.float_literal,
  !pop.float_literal, !pop.float_literal) {

  // CHECK: <0|1>
  %r1 = kgen.param.constant: !pop.float_literal = <#pop<float_literal_bin<add #pop.float_literal<5|3>, #pop.float_literal<-5|3>>>>
  // CHECK: <-25|9>
  %r2 = kgen.param.constant: !pop.float_literal = <#pop<float_literal_bin<mul #pop.float_literal<5|3>, #pop.float_literal<-5|3>>>>
  // CHECK: <-1|1>
  %r3 = kgen.param.constant: !pop.float_literal = <#pop<float_literal_bin<truediv #pop.float_literal<5|3>, #pop.float_literal<-5|3>>>>
  // CHECK: <10|3>
  %r4 = kgen.param.constant: !pop.float_literal = <#pop<float_literal_bin<sub #pop.float_literal<5|3>, #pop.float_literal<-5|3>>>>
  // sugar_alias wraps FloatLiteralAttr{42} (sugared) over FloatLiteralAttr{5/3} and {8/3} (expanded).
  // 5/3 + 8/3 = 13/3
  // CHECK: <13|3>
  %r5 = kgen.param.constant: !pop.float_literal = <#pop<float_literal_bin<add sugar_alias(#pop.float_literal<42|1>, #pop.float_literal<5|3>), sugar_alias(#pop.float_literal<42|1>, #pop.float_literal<8|3>)>>>

  hlcf.return %r1, %r2, %r3, %r4, %r5 :
    !pop.float_literal, !pop.float_literal, !pop.float_literal,
    !pop.float_literal, !pop.float_literal
}

// CHECK-LABEL: @float_literal_convert
kgen.func @float_literal_convert()
  -> (!kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>) {
  // CHECK: kgen.param.constant: scalar<f64> = <"1.666666{{.*}}">
  %r1 = kgen.param.constant: scalar<f64> = <#pop<float_literal_convert<#pop.float_literal<5|3>>>>
  // CHECK: kgen.param.constant: scalar<f64> = <"-1.666666{{.*}}">
  %r2 = kgen.param.constant: scalar<f64> = <#pop<float_literal_convert<#pop.float_literal<-5|3>>>>
  // CHECK: kgen.param.constant: scalar<f64> = <"0">
  %r3 = kgen.param.constant: scalar<f64> = <#pop<float_literal_convert<#pop.float_literal<0|1>>>>
  // CHECK: kgen.param.constant: scalar<f64> = <"-0">
  %r4 = kgen.param.constant: scalar<f64> = <#pop<float_literal_convert<#pop.float_literal<neg_zero>>>>
  // CHECK: kgen.param.constant: scalar<f64> = <"+Inf">
  %r5 = kgen.param.constant: scalar<f64> = <#pop<float_literal_convert<#pop.float_literal<inf>>>>
  // CHECK: kgen.param.constant: scalar<f64> = <"-Inf">
  %r6 = kgen.param.constant: scalar<f64> = <#pop<float_literal_convert<#pop.float_literal<neg_inf>>>>
  // CHECK: kgen.param.constant: scalar<f64> = <"NaN">
  %r7 = kgen.param.constant: !kgen.scalar<f64> = <#pop<float_literal_convert<#pop.float_literal<nan>>>>
  // sugar_alias wraps a dummy float literal over 5/3; convert should use the expanded literal.
  %r8 = kgen.param.constant: !kgen.scalar<f64> = <#pop<float_literal_convert<sugar_alias(#pop.float_literal<99|1>, #pop.float_literal<5|3>)>>>
  hlcf.return %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8
    : !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>
}

// CHECK-LABEL: @float_literal_convert_subnormal
kgen.func @float_literal_convert_subnormal()
  -> (!kgen.scalar<f64>, !kgen.scalar<f32>, !kgen.scalar<f32>, !kgen.scalar<f32>, !kgen.scalar<f16>, !kgen.scalar<bf16>, !kgen.scalar<f8e4m3fn>, !kgen.scalar<f8e4m3fn>) {
  // Literals above half the smallest subnormal round up to it.
  // CHECK: kgen.param.constant: scalar<f64> = <"4.9406564584124654E-324">
  %r1 = kgen.param.constant: scalar<f64> = <#pop<float_literal_convert<#pop.float_literal<49|10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000>>>>
  // CHECK: kgen.param.constant: scalar<f32> = <"1.40129846E-45">
  %r2 = kgen.param.constant: scalar<f32> = <#pop<float_literal_convert<#pop.float_literal<1|1000000000000000000000000000000000000000000000>>>>
  // CHECK: kgen.param.constant: scalar<f32> = <"-1.40129846E-45">
  %r3 = kgen.param.constant: scalar<f32> = <#pop<float_literal_convert<#pop.float_literal<-1|1000000000000000000000000000000000000000000000>>>>
  // Exactly half the smallest subnormal is a tie and rounds to zero.
  // CHECK: kgen.param.constant: scalar<f32> = <"0">
  %r4 = kgen.param.constant: scalar<f32> = <#pop<float_literal_convert<#pop.float_literal<1|1427247692705959881058285969449495136382746624>>>>
  // CHECK: kgen.param.constant: scalar<f16> = <"5.9605E-8">
  %r5 = kgen.param.constant: scalar<f16> = <#pop<float_literal_convert<#pop.float_literal<59|1000000000>>>>
  // CHECK: kgen.param.constant: scalar<bf16> = <"9.184E-41">
  %r6 = kgen.param.constant: scalar<bf16> = <#pop<float_literal_convert<#pop.float_literal<18367|200000000000000000000000000000000000000000000>>>>
  // CHECK: kgen.param.constant: scalar<f8e4m3fn> = <"0.00195">
  %r7 = kgen.param.constant: scalar<f8e4m3fn> = <#pop<float_literal_convert<#pop.float_literal<3|2000>>>>
  // CHECK: kgen.param.constant: scalar<f8e4m3fn> = <"-0.00195">
  %r8 = kgen.param.constant: scalar<f8e4m3fn> = <#pop<float_literal_convert<#pop.float_literal<-3|2000>>>>
  hlcf.return %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8
    : !kgen.scalar<f64>, !kgen.scalar<f32>, !kgen.scalar<f32>, !kgen.scalar<f32>, !kgen.scalar<f16>, !kgen.scalar<bf16>, !kgen.scalar<f8e4m3fn>, !kgen.scalar<f8e4m3fn>
}

// CHECK-LABEL: @float_literal_convert_e8m0
kgen.func @float_literal_convert_e8m0()
  -> (!kgen.scalar<f8e8m0fnu>, !kgen.scalar<f8e8m0fnu>, !kgen.scalar<f8e8m0fnu>,
      !kgen.scalar<f8e8m0fnu>, !kgen.scalar<f8e8m0fnu>, !kgen.scalar<f8e8m0fnu>,
      !kgen.scalar<f8e8m0fnu>, !kgen.scalar<f8e8m0fnu>, !kgen.scalar<f8e8m0fnu>,
      !kgen.scalar<f8e8m0fnu>, !kgen.scalar<f8e8m0fnu>) {
  // `f8e8m0fnu` is all exponent: no sign bit, no mantissa bit, no zero, bias
  // 127. Equal results fold to one constant, so the return line maps them.
  // CHECK-DAG: [[ONE:%.*]] = kgen.param.constant: scalar<f8e8m0fnu> = <"1">
  // CHECK-DAG: [[FOUR:%.*]] = kgen.param.constant: scalar<f8e8m0fnu> = <"4">
  // CHECK-DAG: [[HALF:%.*]] = kgen.param.constant: scalar<f8e8m0fnu> = <"0.5">
  // CHECK-DAG: [[SMALLEST:%.*]] = kgen.param.constant: scalar<f8e8m0fnu> = <"5.9E-39">
  // CHECK-DAG: [[LARGEST:%.*]] = kgen.param.constant: scalar<f8e8m0fnu> = <"1.7E+38">
  // CHECK: hlcf.return

  // 2**0, 2**2, 2**-1.
  // CHECK-SAME: [[ONE]]
  %r1 = kgen.param.constant: scalar<f8e8m0fnu> = <#pop<float_literal_convert<#pop.float_literal<1|1>>>>
  // CHECK-SAME: [[FOUR]]
  %r2 = kgen.param.constant: scalar<f8e8m0fnu> = <#pop<float_literal_convert<#pop.float_literal<4|1>>>>
  // CHECK-SAME: [[HALF]]
  %r3 = kgen.param.constant: scalar<f8e8m0fnu> = <#pop<float_literal_convert<#pop.float_literal<1|2>>>>

  // The magnitude, as the cast gives (kgen-elaborate/interpret-cast.mlir).
  // CHECK-SAME: [[ONE]]
  %r4 = kgen.param.constant: scalar<f8e8m0fnu> = <#pop<float_literal_convert<#pop.float_literal<-1|1>>>>

  // 3 is a tie between 2**1 and 2**2, and rounds up.
  // CHECK-SAME: [[FOUR]]
  %r5 = kgen.param.constant: scalar<f8e8m0fnu> = <#pop<float_literal_convert<#pop.float_literal<3|1>>>>

  // 2**-127 is the smallest value. With no zero below it, so is everything
  // smaller.
  // CHECK-SAME: [[SMALLEST]]
  %r6 = kgen.param.constant: scalar<f8e8m0fnu> = <#pop<float_literal_convert<#pop.float_literal<1|170141183460469231731687303715884105728>>>>
  // CHECK-SAME: [[SMALLEST]]
  %r7 = kgen.param.constant: scalar<f8e8m0fnu> = <#pop<float_literal_convert<#pop.float_literal<1|100000000000000000000000000000000000000000000000000>>>>

  // A literal zero is 2**-127 too: the type has no zero. The cast agrees.
  // CHECK-SAME: [[SMALLEST]]
  %r8 = kgen.param.constant: scalar<f8e8m0fnu> = <#pop<float_literal_convert<#pop.float_literal<0|1>>>>

  // 2**127 is the largest value, and everything above it saturates to it, as
  // the cast does. The encoding above 2**127 is NaN.
  // CHECK-SAME: [[LARGEST]]
  %r9 = kgen.param.constant: scalar<f8e8m0fnu> = <#pop<float_literal_convert<#pop.float_literal<170141183460469231731687303715884105728|1>>>>
  // 1.5 * 2**127 is a tie that rounds up to 2**128.
  // CHECK-SAME: [[LARGEST]]
  %r10 = kgen.param.constant: scalar<f8e8m0fnu> = <#pop<float_literal_convert<#pop.float_literal<255211775190703847597530955573826158592|1>>>>
  // 2**200.
  // CHECK-SAME: [[LARGEST]]
  %r11 = kgen.param.constant: scalar<f8e8m0fnu> = <#pop<float_literal_convert<#pop.float_literal<1606938044258990275541962092341162602522202993782792835301376|1>>>>

  hlcf.return %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9, %r10, %r11
    : !kgen.scalar<f8e8m0fnu>, !kgen.scalar<f8e8m0fnu>, !kgen.scalar<f8e8m0fnu>, !kgen.scalar<f8e8m0fnu>, !kgen.scalar<f8e8m0fnu>, !kgen.scalar<f8e8m0fnu>, !kgen.scalar<f8e8m0fnu>, !kgen.scalar<f8e8m0fnu>, !kgen.scalar<f8e8m0fnu>, !kgen.scalar<f8e8m0fnu>, !kgen.scalar<f8e8m0fnu>
}

// CHECK-LABEL: @float_literal_convert_overflow
kgen.func @float_literal_convert_overflow()
  -> (!kgen.scalar<f32>, !kgen.scalar<f32>, !kgen.scalar<f16>,
      !kgen.scalar<f8e4m3fn>, !kgen.scalar<f8e4m3fn>, !kgen.scalar<f8e4m3fn>,
      !kgen.scalar<f8e4m3fn>, !kgen.scalar<f8e4m3fn>) {
  // A literal past the top of the range reaches an infinity, and in a format
  // with no infinity it saturates to the largest finite value, as a cast
  // does. Equal results fold to one constant, so the return line maps them.
  // CHECK-DAG: [[PINF32:%.*]] = kgen.param.constant: scalar<f32> = <"+Inf">
  // CHECK-DAG: [[NINF32:%.*]] = kgen.param.constant: scalar<f32> = <"-Inf">
  // CHECK-DAG: [[PINF16:%.*]] = kgen.param.constant: scalar<f16> = <"+Inf">
  // CHECK-DAG: [[LARGEST:%.*]] = kgen.param.constant: scalar<f8e4m3fn> = <"448">
  // CHECK-DAG: [[NLARGEST:%.*]] = kgen.param.constant: scalar<f8e4m3fn> = <"-448">
  // CHECK: hlcf.return

  // 1.5 * 2**128 sits one binade above the largest finite value. Its biased
  // exponent is the all-ones field, and the old bound let it encode as a NaN.
  // CHECK-SAME: [[PINF32]]
  %r1 = kgen.param.constant: scalar<f32> = <#pop<float_literal_convert<#pop.float_literal<510423550381407695195061911147652317184|1>>>>
  // CHECK-SAME: [[NINF32]]
  %r2 = kgen.param.constant: scalar<f32> = <#pop<float_literal_convert<#pop.float_literal<-510423550381407695195061911147652317184|1>>>>
  // CHECK-SAME: [[PINF16]]
  %r3 = kgen.param.constant: scalar<f16> = <#pop<float_literal_convert<#pop.float_literal<100000|1>>>>
  // CHECK-SAME: [[LARGEST]]
  %r4 = kgen.param.constant: scalar<f8e4m3fn> = <#pop<float_literal_convert<#pop.float_literal<1000|1>>>>
  // CHECK-SAME: [[NLARGEST]]
  %r5 = kgen.param.constant: scalar<f8e4m3fn> = <#pop<float_literal_convert<#pop.float_literal<-1000|1>>>>

  // 448 is the largest finite value and 1.111 * 2**8 is the only NaN, so a
  // literal between them rounds into the NaN and saturates instead.
  // CHECK-SAME: [[LARGEST]]
  %r6 = kgen.param.constant: scalar<f8e4m3fn> = <#pop<float_literal_convert<#pop.float_literal<470|1>>>>
  // CHECK-SAME: [[LARGEST]]
  %r7 = kgen.param.constant: scalar<f8e4m3fn> = <#pop<float_literal_convert<#pop.float_literal<480|1>>>>
  // 464 is a tie between 448 and the NaN, and rounds down to 448.
  // CHECK-SAME: [[LARGEST]]
  %r8 = kgen.param.constant: scalar<f8e4m3fn> = <#pop<float_literal_convert<#pop.float_literal<464|1>>>>

  hlcf.return %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8
    : !kgen.scalar<f32>, !kgen.scalar<f32>, !kgen.scalar<f16>, !kgen.scalar<f8e4m3fn>, !kgen.scalar<f8e4m3fn>, !kgen.scalar<f8e4m3fn>, !kgen.scalar<f8e4m3fn>, !kgen.scalar<f8e4m3fn>
}

// CHECK-LABEL: @float_literal_convert_fnuz
kgen.func @float_literal_convert_fnuz()
  -> (!kgen.scalar<f8e4m3fnuz>, !kgen.scalar<f8e4m3fnuz>, !kgen.scalar<f8e4m3fnuz>,
      !kgen.scalar<f8e4m3fnuz>, !kgen.scalar<f8e4m3fnuz>, !kgen.scalar<f8e5m2fnuz>,
      !kgen.scalar<f8e5m2fnuz>, !kgen.scalar<f8e4m3fn>) {
  // The fnuz formats have no negative zero: 0x80 is their NaN. A negative
  // literal that rounds away to zero gives +0.0. Equal results fold to one
  // constant, so the return line maps them.
  // CHECK-DAG: [[ZERO:%.*]] = kgen.param.constant: scalar<f8e4m3fnuz> = <"0">
  // CHECK-DAG: [[MINUSS:%.*]] = kgen.param.constant: scalar<f8e4m3fnuz> = <"-9.76E-4">
  // CHECK-DAG: [[ZERO2:%.*]] = kgen.param.constant: scalar<f8e5m2fnuz> = <"0">
  // CHECK-DAG: [[NEGZERO:%.*]] = kgen.param.constant: scalar<f8e4m3fn> = <"-0">
  // CHECK: hlcf.return

  // f8e4m3fnuz's smallest subnormal s is 2**-10. Below s/2, and the positive
  // twin.
  // CHECK-SAME: [[ZERO]]
  %r1 = kgen.param.constant: scalar<f8e4m3fnuz> = <#pop<float_literal_convert<#pop.float_literal<-1|10000000000>>>>
  // CHECK-SAME: [[ZERO]]
  %r2 = kgen.param.constant: scalar<f8e4m3fnuz> = <#pop<float_literal_convert<#pop.float_literal<1|10000000000>>>>

  // Exactly -s/2 is a tie that rounds to zero.
  // CHECK-SAME: [[ZERO]]
  %r3 = kgen.param.constant: scalar<f8e4m3fnuz> = <#pop<float_literal_convert<#pop.float_literal<-1|2048>>>>

  // Between s/2 and s, and -s itself: both give -s.
  // CHECK-SAME: [[MINUSS]]
  %r4 = kgen.param.constant: scalar<f8e4m3fnuz> = <#pop<float_literal_convert<#pop.float_literal<-3|4096>>>>
  // CHECK-SAME: [[MINUSS]]
  %r5 = kgen.param.constant: scalar<f8e4m3fnuz> = <#pop<float_literal_convert<#pop.float_literal<-1|1024>>>>

  // f8e5m2fnuz, whose s is 2**-17: below s/2, and exactly -s/2.
  // CHECK-SAME: [[ZERO2]]
  %r6 = kgen.param.constant: scalar<f8e5m2fnuz> = <#pop<float_literal_convert<#pop.float_literal<-1|10000000000>>>>
  // CHECK-SAME: [[ZERO2]]
  %r7 = kgen.param.constant: scalar<f8e5m2fnuz> = <#pop<float_literal_convert<#pop.float_literal<-1|262144>>>>

  // A format that does have a negative zero keeps it.
  // CHECK-SAME: [[NEGZERO]]
  %r8 = kgen.param.constant: scalar<f8e4m3fn> = <#pop<float_literal_convert<#pop.float_literal<-1|10000000000>>>>

  hlcf.return %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8
    : !kgen.scalar<f8e4m3fnuz>, !kgen.scalar<f8e4m3fnuz>, !kgen.scalar<f8e4m3fnuz>, !kgen.scalar<f8e4m3fnuz>, !kgen.scalar<f8e4m3fnuz>, !kgen.scalar<f8e5m2fnuz>, !kgen.scalar<f8e5m2fnuz>, !kgen.scalar<f8e4m3fn>
}

// CHECK-LABEL: @float_e4m3_literal_convert
kgen.func @float_e4m3_literal_convert()
  -> (!kgen.scalar<f8e4m3fn>, !kgen.scalar<f8e4m3fn>, !kgen.scalar<f8e4m3fn>) {
  // CHECK: kgen.param.constant: scalar<f8e4m3fn> = <"0.75">
  %r1 = kgen.param.constant: scalar<f8e4m3fn> = <#pop<float_literal_convert<#pop.float_literal<3|4>>>>
  // CHECK: kgen.param.constant: scalar<f8e4m3fn> = <"1">
  %r2 = kgen.param.constant: scalar<f8e4m3fn> = <#pop<float_literal_convert<#pop.float_literal<1|1>>>>
  // CHECK: kgen.param.constant: scalar<f8e4m3fn> = <"0.00195">
  %r3 = kgen.param.constant: scalar<f8e4m3fn> = <#pop<float_literal_convert<#pop.float_literal<1|512>>>>
  hlcf.return %r1, %r2, %r3
    : !kgen.scalar<f8e4m3fn>, !kgen.scalar<f8e4m3fn>, !kgen.scalar<f8e4m3fn>
}

// CHECK-LABEL: @float_literal_to_int_literal
kgen.func @float_literal_to_int_literal() ->
  (!pop.int_literal, !pop.int_literal, !pop.int_literal, !pop.int_literal,
   !pop.int_literal, !pop.int_literal) {
  // CHECK: kgen.param.constant: !pop.int_literal = <1>
  %r1 = kgen.param.constant: !pop.int_literal = <#pop<float_to_int_literal<#pop.float_literal<5|3>>>>
  // CHECK: kgen.param.constant: !pop.int_literal = <2>
  %r2 = kgen.param.constant: !pop.int_literal = <#pop<float_to_int_literal<#pop.float_literal<8|3>>>>
  // CHECK: kgen.param.constant: !pop.int_literal = <-1>
  %r3 = kgen.param.constant: !pop.int_literal = <#pop<float_to_int_literal<#pop.float_literal<-5|3>>>>
  // CHECK: kgen.param.constant: !pop.int_literal = <-2>
  %r4 = kgen.param.constant: !pop.int_literal = <#pop<float_to_int_literal<#pop.float_literal<-8|3>>>>
  // CHECK: kgen.param.constant: !pop.int_literal = <0>
  %r5 = kgen.param.constant: !pop.int_literal = <#pop<float_to_int_literal<#pop.float_literal<neg_zero>>>>
  // sugar_alias wraps FloatLiteralAttr{42} (sugared) over FloatLiteralAttr{5/3} (expanded).
  %r6 = kgen.param.constant: !pop.int_literal = <#pop<float_to_int_literal<sugar_alias(#pop.float_literal<42|1>, #pop.float_literal<5|3>)>>>
  hlcf.return %r1, %r2, %r3, %r4, %r5, %r6 : !pop.int_literal,
    !pop.int_literal, !pop.int_literal, !pop.int_literal, !pop.int_literal,
    !pop.int_literal
}

// CHECK-LABEL: @int_literal_bin_sugar
kgen.func @int_literal_bin_sugar() -> !pop.int_literal {
  // SugarAttr wrapping IntLiteralAttr{42} (sugared) over IntLiteralAttr{3} and {5} (expanded).
  // 3 + 5 = 8
  %r = kgen.param.constant: !pop.int_literal = <#pop<int_literal_bin<add #kgen<sugar alias, !pop.int_literal, 42, 3>, #kgen<sugar alias, !pop.int_literal, 42, 5>>>>
  // CHECK: kgen.param.constant: !pop.int_literal = <8>
  hlcf.return %r : !pop.int_literal
}

// CHECK-LABEL: @int_literal_cmp_sugar
kgen.func @int_literal_cmp_sugar() -> i1 {
  // sugar_alias wraps IntLiteralAttr{42} (sugared) over IntLiteralAttr{3} and {5} (expanded).
  // 3 < 5 is true.
  %r = kgen.param.constant: i1 = <#pop<int_literal_cmp<lt sugar_alias(42, 3), sugar_alias(42, 5)>>>
  // CHECK: kgen.param.constant: i1 = <1>
  hlcf.return %r : i1
}

// CHECK-LABEL: @cast_to_builtin_sugar_identity
kgen.func @cast_to_builtin_sugar_identity() -> f32 {
  // sugarDynCastIfPresent peels SugarAttr so cast_to_builtin folds through cast_from_builtin.
  // Use #kgen<sugar ...> (not sugar_alias(...)) so parsing stays valid inside cast_to_builtin<...>.
  %r = kgen.param.constant: f32 = <#kgen.cast_to_builtin<#kgen<sugar alias, !kgen.scalar<f32>, *?, #kgen.cast_from_builtin<2.5 : f32>>>>
  // CHECK: kgen.param.constant: f32 = <2.500000e+00>
  hlcf.return %r : f32
}

// CHECK-LABEL: @cast_from_builtin_sugar_identity
kgen.generator @cast_from_builtin_sugar_identity<simd_param: !kgen.scalar<si32>>() -> !kgen.scalar<si32> {
  %r = kgen.param.constant: !kgen.scalar<si32> = <#kgen.cast_from_builtin<#kgen<sugar alias, si32, *?, #kgen.cast_to_builtin< #kgen.param.decl.ref<"simd_param"> : !kgen.scalar<si32> >>>>
  // CHECK: kgen.param.constant: scalar<si32> = <sugar_preserved(from_builtin(:si32 *?), simd_param)>
  hlcf.return %r : !kgen.scalar<si32>
}

// CHECK-LABEL: @simd_cast_sugar_fold
kgen.func @simd_cast_sugar_fold() -> !kgen.scalar<ui32> {
  // sugarDynCastIfPresent sees the inner scalar SIMD for #pop.cast folding.
  %r = kgen.param.constant: !kgen.scalar<ui32> = <#pop.cast<#kgen<sugar alias, !kgen.scalar<si32>, *?, #kgen<simd 1>>>>
  // CHECK: kgen.param.constant: scalar<ui32> = <1>
  hlcf.return %r : !kgen.scalar<ui32>
}

// CHECK-LABEL: @simd_splat_sugar_fold
kgen.func @simd_splat_sugar_fold() -> !kgen.simd<3, f16> {
  %r = kgen.param.constant: !kgen.simd<3, f16> = <#kgen.simd_splat<#kgen<sugar alias, !kgen.scalar<f16>, *?, #kgen<simd "1.0">>>>
  // CHECK: kgen.param.constant: simd<3, f16> = <"1">
  hlcf.return %r : !kgen.simd<3, f16>
}
