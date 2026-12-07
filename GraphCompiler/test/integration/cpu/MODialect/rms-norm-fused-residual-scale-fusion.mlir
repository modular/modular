// RUN: mo-opt %s --gc-pipeline=constant-fold=false| FileCheck %s --check-prefix=CHECK-IR
// RUN: mt --execute --result-output-style=full %s | FileCheck %s --check-prefix=CHECK-MT

// The layer boundary of a model that scales the residual stream between the
// two norms: rms_norm((rms_norm(x) + r) * s).
mo.graph @rms_norm_fused_residual_scale() -> !mo.tensor<[3, 2], f32> {
  %input = mo.constant <#M.dense_array<1.0, 2.0, 3.0, 4.0, 5.0, 6.0> : tensor<3x2xf32>> : !mo.tensor<[3, 2], f32>
  %gamma1 = mo.constant <#M.dense_array<1.1, 2.1> : tensor<2xf32>> : !mo.tensor<[2], f32>
  %gamma2 = mo.constant <#M.dense_array<0.9, 1.9> : tensor<2xf32>> : !mo.tensor<[2], f32>
  %scale = mo.constant <#M.dense_array<1.5> : tensor<1xf32>> : !mo.tensor<[1], f32>

  %rnorm1 = mo.composite.reduce.rms_norm(%input, %gamma1) {epsilon = #M.dense_array<0.00001> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = true} : (!mo.tensor<[3, 2], f32>, !mo.tensor<[2], f32>) -> !mo.tensor<[3, 2], f32>
  %residual_add = mo.add(%rnorm1, %input) : !mo.tensor<[3, 2], f32>
  %scale_b = mo.static.broadcast_to(%scale) : !mo.tensor<[1], f32> -> !mo.tensor<[3, 2], f32>
  %scaled = mo.mul(%residual_add, %scale_b) : !mo.tensor<[3, 2], f32>
  %rnorm2 = mo.composite.reduce.rms_norm(%scaled, %gamma2) {epsilon = #M.dense_array<0.00002> : tensor<f32>, weight_offset = #M.dense_array<0.1> : tensor<f32>, multiply_before_cast = true} : (!mo.tensor<[3, 2], f32>, !mo.tensor<[2], f32>) -> !mo.tensor<[3, 2], f32>
  %downstream_residual_add = mo.add(%rnorm2, %scaled) : !mo.tensor<[3, 2], f32>
  mo.output %downstream_residual_add : !mo.tensor<[3, 2], f32>
}

// CHECK-MT: 'rms_norm_fused_residual_scale' returned tensor<3x2xf32> [3.0274{{[0-9]*}}e+00, 9.6421{{[0-9]*}}e+00, 6.6425{{[0-9]*}}e+00, 1.1971{{[0-9]*}}e+01, 9.8231{{[0-9]*}}e+00, 1.4713{{[0-9]*}}e+01]
// The scale joins the cached sum (`mo.add, mo.mul`), so the whole boundary is
// one generated rowwise kernel.
// CHECK-IR-NOT: dSummary = "Rowwise(
// CHECK-IR-NOT: dSummary = "Elementwise(
// CHECK-IR: "mgp.generic.execute"{{.*}}dSummary = "Rowwise({{.*}}mo.reduce.add{{.*}}mo.add, mo.mul){{.*}}mo.reduce.add{{.*}}"
// CHECK-IR-NOT: dSummary = "Rowwise(
// CHECK-IR-NOT: dSummary = "Elementwise(
