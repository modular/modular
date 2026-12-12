// RUN: mo-opt %s --split-input-file --verify-diagnostics

// COM: These tests are specific to ops, but verify properties that apply to all reduction ops.

mo.graph @input_res_rank_mismatch(%input: !mo.tensor<[?, ?, 5], f32>) -> !mo.tensor<[?, ?], f32> {
  // expected-error @below {{input and output must either both have dynamic ranks or both have the same size static ranks}}
  %output = mo.reduce.add(%input) : (!mo.tensor<[?, ?, 5], f32>) -> !mo.tensor<[?, ?], f32>
  mo.output %output : !mo.tensor<[?, ?], f32>
}

// -----

mo.graph @axis_too_big(%input: !mo.tensor<[?, ?, 5], f32>) -> !mo.tensor<[?, ?, ?], si64> {
  // expected-error @below {{'mo.reduce.arg_min' op axis must be between [-3, 2] found 3}}
  %output = mo.reduce.arg_min(%input) [axis = 3] : (!mo.tensor<[?, ?, 5], f32>) -> !mo.tensor<[?, ?, ?], si64>
  mo.output %output : !mo.tensor<[?, ?, ?], si64>
}

// -----

mo.graph @axis_too_small(%input: !mo.tensor<[?, ?, 5], f32>) -> !mo.tensor<[?, ?, ?], si64> {
  // expected-error @below {{'mo.reduce.arg_max' op axis must be between [-3, 2] found -4}}
  %output = mo.reduce.arg_max(%input) [axis = -4] : (!mo.tensor<[?, ?, 5], f32>) -> !mo.tensor<[?, ?, ?], si64>
  mo.output %output : !mo.tensor<[?, ?, ?], si64>
}

// -----

mo.graph @reduced_dim_not_one(%input: !mo.tensor<[?, ?, 5], f32>) -> !mo.tensor<[?, ?, 2], f32> {
  // expected-error @below {{'mo.reduce.add' op must turn exactly one input dimension into 1}}
  %output = mo.reduce.add(%input) : (!mo.tensor<[?, ?, 5], f32>) -> !mo.tensor<[?, ?, 2], f32>
  mo.output %output : !mo.tensor<[?, ?, 2], f32>
}

// -----

mo.graph @reduced_dim_dynamic(%input: !mo.tensor<[?, ?, 5], f32>) -> !mo.tensor<[?, ?, ?], f32> {
  // expected-error @below {{'mo.reduce.max' op must turn exactly one input dimension into 1}}
  %output = mo.reduce.max(%input) : (!mo.tensor<[?, ?, 5], f32>) -> !mo.tensor<[?, ?, ?], f32>
  mo.output %output : !mo.tensor<[?, ?, ?], f32>
}

// -----

mo.graph @two_reduced_dims(%input: !mo.tensor<[4, 3, 5], f32>) -> !mo.tensor<[4, 1, 1], f32> {
  // expected-error @below {{'mo.reduce.min' op must turn exactly one input dimension into 1}}
  %output = mo.reduce.min(%input) : (!mo.tensor<[4, 3, 5], f32>) -> !mo.tensor<[4, 1, 1], f32>
  mo.output %output : !mo.tensor<[4, 1, 1], f32>
}

// -----

mo.graph @mixed_dtypes_float_to_int(%input: !mo.tensor<[?, ?, 5], f32>) -> !mo.tensor<[?, ?, 1], si32> {
  // expected-error @below {{'mo.reduce.add' op failed to verify that all of {input, result} have same dtype}}
  %output = mo.reduce.add(%input) : (!mo.tensor<[?, ?, 5], f32>) -> !mo.tensor<[?, ?, 1], si32>
  mo.output %output : !mo.tensor<[?, ?, 1], si32>
}

// -----

mo.graph @mixed_dtypes_float_to_float(%input: !mo.tensor<[?, ?, 5], f32>) -> !mo.tensor<[?, ?, 1], f16> {
  // expected-error @below {{'mo.reduce.max' op failed to verify that all of {input, result} have same dtype}}
  %output = mo.reduce.max(%input) : (!mo.tensor<[?, ?, 5], f32>) -> !mo.tensor<[?, ?, 1], f16>
  mo.output %output : !mo.tensor<[?, ?, 1], f16>
}

// -----

mo.graph @rms_norm_weight_rank(%x: !mo.tensor<[8, 128], f32>, %w: !mo.tensor<[1, 128], f32>) -> !mo.tensor<[8, 128], f32> {
  // expected-error @below {{'mo.composite.reduce.rms_norm' op weight must be rank 1}}
  %y = mo.composite.reduce.rms_norm(%x, %w) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = false} : (!mo.tensor<[8, 128], f32>, !mo.tensor<[1, 128], f32>) -> !mo.tensor<[8, 128], f32>
  mo.output %y : !mo.tensor<[8, 128], f32>
}

// -----

// COM: A mean_var over no axis isn't folded away as an identity.
mo.graph @mean_var_no_reduced_dim(%input: !mo.tensor<[4, 1], f32>) -> (!mo.tensor<[4, 1], f32>, !mo.tensor<[4, 1], f32>, !mo.tensor<[4, 1], f32>) {
  // expected-error @below {{'mo.reduce.mean_var' op must turn exactly one input dimension into 1}}
  %count, %mean, %m2 = mo.reduce.mean_var(%input) : (!mo.tensor<[4, 1], f32>) -> (!mo.tensor<[4, 1], f32>, !mo.tensor<[4, 1], f32>, !mo.tensor<[4, 1], f32>)
  mo.output %count, %mean, %m2 : !mo.tensor<[4, 1], f32>, !mo.tensor<[4, 1], f32>, !mo.tensor<[4, 1], f32>
}

// -----

// COM: `count` is exact only in f32 or f64.
mo.graph @mean_var_bf16(%input: !mo.tensor<[4, 8], bf16>) -> (!mo.tensor<[4, 1], bf16>, !mo.tensor<[4, 1], bf16>, !mo.tensor<[4, 1], bf16>) {
  // expected-error @below {{'mo.reduce.mean_var' op results must be f32 or f64}}
  %count, %mean, %m2 = mo.reduce.mean_var(%input) : (!mo.tensor<[4, 8], bf16>) -> (!mo.tensor<[4, 1], bf16>, !mo.tensor<[4, 1], bf16>, !mo.tensor<[4, 1], bf16>)
  mo.output %count, %mean, %m2 : !mo.tensor<[4, 1], bf16>, !mo.tensor<[4, 1], bf16>, !mo.tensor<[4, 1], bf16>
}

// -----

mo.graph @layer_norm_gamma_rank(%x: !mo.tensor<[4, 8], f32>, %g: !mo.tensor<[1, 8], f32>, %b: !mo.tensor<[8], f32>, %eps: !mo.tensor<[], f32>) -> !mo.tensor<[4, 8], f32> {
  // expected-error @below {{'mo.composite.reduce.layer_norm' op gamma must be rank 1}}
  %y = mo.composite.reduce.layer_norm(%x, %g, %b, %eps) : (!mo.tensor<[4, 8], f32>, !mo.tensor<[1, 8], f32>, !mo.tensor<[8], f32>, !mo.tensor<[], f32>) -> !mo.tensor<[4, 8], f32>
  mo.output %y : !mo.tensor<[4, 8], f32>
}

// -----

mo.graph @layer_norm_beta_rank(%x: !mo.tensor<[4, 8], f32>, %g: !mo.tensor<[8], f32>, %b: !mo.tensor<[], f32>, %eps: !mo.tensor<[], f32>) -> !mo.tensor<[4, 8], f32> {
  // expected-error @below {{'mo.composite.reduce.layer_norm' op beta must be rank 1}}
  %y = mo.composite.reduce.layer_norm(%x, %g, %b, %eps) : (!mo.tensor<[4, 8], f32>, !mo.tensor<[8], f32>, !mo.tensor<[], f32>, !mo.tensor<[], f32>) -> !mo.tensor<[4, 8], f32>
  mo.output %y : !mo.tensor<[4, 8], f32>
}

// -----

mo.graph @layer_norm_result_shape(%x: !mo.tensor<[4, 8], f32>, %g: !mo.tensor<[8], f32>, %b: !mo.tensor<[8], f32>, %eps: !mo.tensor<[], f32>) -> !mo.tensor<[8, 4], f32> {
  // expected-error @below {{'mo.composite.reduce.layer_norm' op failed to verify that all of {input, result} have same shape}}
  %y = mo.composite.reduce.layer_norm(%x, %g, %b, %eps) : (!mo.tensor<[4, 8], f32>, !mo.tensor<[8], f32>, !mo.tensor<[8], f32>, !mo.tensor<[], f32>) -> !mo.tensor<[8, 4], f32>
  mo.output %y : !mo.tensor<[8, 4], f32>
}

// -----

mo.graph @layer_norm_scalar(%x: !mo.tensor<[], f32>, %g: !mo.tensor<[1], f32>, %b: !mo.tensor<[1], f32>, %eps: !mo.tensor<[], f32>) -> !mo.tensor<[], f32> {
  // expected-error @below {{'mo.composite.reduce.layer_norm' op input must have a row to normalize}}
  %y = mo.composite.reduce.layer_norm(%x, %g, %b, %eps) : (!mo.tensor<[], f32>, !mo.tensor<[1], f32>, !mo.tensor<[1], f32>, !mo.tensor<[], f32>) -> !mo.tensor<[], f32>
  mo.output %y : !mo.tensor<[], f32>
}

// -----

mo.graph @layer_norm_int(%x: !mo.tensor<[4, 8], si32>, %g: !mo.tensor<[8], si32>, %b: !mo.tensor<[8], si32>, %eps: !mo.tensor<[], f32>) -> !mo.tensor<[4, 8], si32> {
  // expected-error @below {{'mo.composite.reduce.layer_norm' op input must be a float tensor}}
  %y = mo.composite.reduce.layer_norm(%x, %g, %b, %eps) : (!mo.tensor<[4, 8], si32>, !mo.tensor<[8], si32>, !mo.tensor<[8], si32>, !mo.tensor<[], f32>) -> !mo.tensor<[4, 8], si32>
  mo.output %y : !mo.tensor<[4, 8], si32>
}

// -----

mo.graph @layer_norm_gamma_width<M, N, C>(%x: !mo.tensor<[M, N], f32>, %g: !mo.tensor<[C], f32>, %b: !mo.tensor<[N], f32>, %eps: !mo.tensor<[], f32>) -> !mo.tensor<[M, N], f32> {
  // expected-error @below {{'mo.composite.reduce.layer_norm' op gamma must have the input's last dimension}}
  %y = mo.composite.reduce.layer_norm(%x, %g, %b, %eps) : (!mo.tensor<[M, N], f32>, !mo.tensor<[C], f32>, !mo.tensor<[N], f32>, !mo.tensor<[], f32>) -> !mo.tensor<[M, N], f32>
  mo.output %y : !mo.tensor<[M, N], f32>
}
