// RUN: mo-opt --split-input-file --mo-decompose-composites %s | FileCheck %s

// With no kernel registered for it, rms_norm becomes the ops it is made of,
// computed as the hand-written kernel computes it: a bf16 input accumulates in
// f32, and `multiply_before_cast` multiplies by the weight before casting back.
// CHECK-LABEL: mo.graph @bf16MultiplyBeforeCast
// CHECK-NOT:     mo.composite.reduce.rms_norm
// CHECK:         %[[XA:.*]] = mo.cast(%arg0) : (!mo.tensor<[8, 128], bf16>) -> !mo.tensor<[8, 128], f32>
// CHECK:         %[[SQ:.*]] = mo.mul(%[[XA]], %[[XA]])
// CHECK:         %[[SUM:.*]] = mo.reduce.add(%[[SQ]]) : (!mo.tensor<[8, 128], f32>) -> !mo.tensor<[8, 1], f32>
// CHECK:         %[[MS:.*]] = mo.div(%[[SUM]], %{{.*}}) : !mo.tensor<[8, 1], f32>
// CHECK:         %[[V:.*]] = mo.add(%[[MS]], %{{.*}}) : !mo.tensor<[8, 1], f32>
// CHECK:         %[[INV:.*]] = mo.rsqrt(%[[V]]) : !mo.tensor<[8, 1], f32>
// CHECK:         %[[INVB:.*]] = mo.static.broadcast_to(%[[INV]]) : !mo.tensor<[8, 1], f32> -> !mo.tensor<[8, 128], f32>
// CHECK:         %[[NORMED:.*]] = mo.mul(%[[XA]], %[[INVB]]) : !mo.tensor<[8, 128], f32>
// CHECK:         %[[W:.*]] = mo.cast(%arg1) : (!mo.tensor<[128], bf16>) -> !mo.tensor<[128], f32>
// CHECK:         %[[G:.*]] = mo.add(%[[W]], %{{.*}}) : !mo.tensor<[128], f32>
// CHECK:         %[[GB:.*]] = mo.static.broadcast_to(%[[G]]) : !mo.tensor<[128], f32> -> !mo.tensor<[8, 128], f32>
// CHECK:         %[[Y:.*]] = mo.mul(%[[NORMED]], %[[GB]]) : !mo.tensor<[8, 128], f32>
// CHECK:         %[[OUT:.*]] = mo.cast(%[[Y]]) : (!mo.tensor<[8, 128], f32>) -> !mo.tensor<[8, 128], bf16>
// CHECK:         mo.output %[[OUT]]
mo.graph @bf16MultiplyBeforeCast(%x: !mo.tensor<[8, 128], bf16>, %w: !mo.tensor<[128], bf16>) -> !mo.tensor<[8, 128], bf16> {
  %y = mo.composite.reduce.rms_norm(%x, %w) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<1.0> : tensor<f32>, multiply_before_cast = true} : (!mo.tensor<[8, 128], bf16>, !mo.tensor<[128], bf16>) -> !mo.tensor<[8, 128], bf16>
  mo.output %y : !mo.tensor<[8, 128], bf16>
}

// -----

// Without `multiply_before_cast`, the normalized value is cast back first and
// multiplied by the weight in the input dtype, offset cast to it too.
// CHECK-LABEL: mo.graph @bf16CastBeforeMultiply
// CHECK:         mo.rsqrt
// CHECK:         %[[NORMED:.*]] = mo.mul(%{{.*}}, %{{.*}}) : !mo.tensor<[8, 128], f32>
// CHECK:         %[[OFF:.*]] = mo.cast(%{{.*}}) : (!mo.tensor<[], f32>) -> !mo.tensor<[], bf16>
// CHECK:         %[[OFFB:.*]] = mo.static.broadcast_to(%[[OFF]]) : !mo.tensor<[], bf16> -> !mo.tensor<[128], bf16>
// CHECK:         %[[G:.*]] = mo.add(%arg1, %[[OFFB]]) : !mo.tensor<[128], bf16>
// CHECK:         %[[GB:.*]] = mo.static.broadcast_to(%[[G]])
// CHECK:         %[[N16:.*]] = mo.cast(%[[NORMED]]) : (!mo.tensor<[8, 128], f32>) -> !mo.tensor<[8, 128], bf16>
// CHECK:         %[[Y:.*]] = mo.mul(%[[N16]], %[[GB]]) : !mo.tensor<[8, 128], bf16>
// CHECK:         mo.output %[[Y]]
mo.graph @bf16CastBeforeMultiply(%x: !mo.tensor<[8, 128], bf16>, %w: !mo.tensor<[128], bf16>) -> !mo.tensor<[8, 128], bf16> {
  %y = mo.composite.reduce.rms_norm(%x, %w) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = false} : (!mo.tensor<[8, 128], bf16>, !mo.tensor<[128], bf16>) -> !mo.tensor<[8, 128], bf16>
  mo.output %y : !mo.tensor<[8, 128], bf16>
}

// -----

// A weight in another dtype is cast to the one it multiplies in.
// CHECK-LABEL: mo.graph @f32Weight
// CHECK:         mo.rsqrt
// CHECK:         %[[W:.*]] = mo.cast(%arg1) : (!mo.tensor<[128], f32>) -> !mo.tensor<[128], bf16>
// CHECK:         mo.add(%[[W]], %{{.*}}) : !mo.tensor<[128], bf16>
mo.graph @f32Weight(%x: !mo.tensor<[8, 128], bf16>, %w: !mo.tensor<[128], f32>) -> !mo.tensor<[8, 128], bf16> {
  %y = mo.composite.reduce.rms_norm(%x, %w) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = false} : (!mo.tensor<[8, 128], bf16>, !mo.tensor<[128], f32>) -> !mo.tensor<[8, 128], bf16>
  mo.output %y : !mo.tensor<[8, 128], bf16>
}

// -----

// An f32 input accumulates in f32: no cast. A symbolic axis length comes from
// the shape; a static one is a constant.
// CHECK-LABEL: mo.graph @f32Dynamic
// CHECK-NOT:     mo.cast(%arg0)
// CHECK:         %[[SQ:.*]] = mo.mul(%arg0, %arg0) : !mo.tensor<[M, N], f32>
// CHECK:         %[[SUM:.*]] = mo.reduce.add(%[[SQ]]) : (!mo.tensor<[M, N], f32>) -> !mo.tensor<[M, 1], f32>
// CHECK:         %[[D:.*]] = mosh.param.to_value = <N>
// CHECK:         %[[DT:.*]] = mo.index.to_tensor(%[[D]])
// CHECK:         %[[DF:.*]] = mo.cast(%[[DT]]) : {{.*}} -> !mo.tensor<[], f32>
// CHECK:         %[[DB:.*]] = mo.static.broadcast_to(%[[DF]]) : !mo.tensor<[], f32> -> !mo.tensor<[M, 1], f32>
// CHECK:         mo.div(%[[SUM]], %[[DB]]) : !mo.tensor<[M, 1], f32>
mo.graph @f32Dynamic<M, N>(%x: !mo.tensor<[M, N], f32>, %w: !mo.tensor<[N], f32>) -> !mo.tensor<[M, N], f32> {
  %y = mo.composite.reduce.rms_norm(%x, %w) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = false} : (!mo.tensor<[M, N], f32>, !mo.tensor<[N], f32>) -> !mo.tensor<[M, N], f32>
  mo.output %y : !mo.tensor<[M, N], f32>
}

// -----

// On a GPU, a symbolic axis length is read on the host and copied over.
// CHECK-LABEL: mo.graph @gpuDynamic
// CHECK:         %[[D:.*]] = mosh.param.to_value = <N>
// CHECK:         %[[DT:.*]] = mo.index.to_tensor(%[[D]]) -> !mo.tensor<[], ui64>
// CHECK:         %[[C:.*]] = mo.chain.create()
// CHECK:         %[[DG:.*]], %{{.*}} = mo.transfer[%[[C]]] %[[DT]] : !mo.tensor<[], ui64> to <"gpu", 0>
// CHECK:         %[[DF:.*]] = mo.cast(%[[DG]]) : (!mo.tensor<[], ui64, gpu:0>) -> !mo.tensor<[], f32, gpu:0>
// CHECK:         mo.static.broadcast_to(%[[DF]]) : !mo.tensor<[], f32, gpu:0> -> !mo.tensor<[M, 1], f32, gpu:0>
mo.graph @gpuDynamic<M, N>(%x: !mo.tensor<[M, N], f32, gpu:0>, %w: !mo.tensor<[N], f32, gpu:0>) -> !mo.tensor<[M, N], f32, gpu:0> {
  %y = mo.composite.reduce.rms_norm(%x, %w) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = false} : (!mo.tensor<[M, N], f32, gpu:0>, !mo.tensor<[N], f32, gpu:0>) -> !mo.tensor<[M, N], f32, gpu:0>
  mo.output %y : !mo.tensor<[M, N], f32, gpu:0>
}

// -----

// A kernel registered only for another device doesn't keep it on this one.
!pred = !kgen.generator<!lit.generator<<"label": string, "api": string, "arch": string, "model": string>scalar<bool>>>
#kf = #mogg.kernel_function<!lit.generator<() -> i1>, [], [], []>
mogg.kernel.decl @tpu_rms_norm registration = "mo.composite.reduce.rms_norm" platform_predicate = #kgen.gen<identical(:string *(0,0), "tpu")> : !pred execute = #kf struct_params = [] is_user_defined = false

// CHECK-LABEL: mo.graph @otherDevice
// CHECK-NOT:     mo.composite.reduce.rms_norm
// CHECK:         mo.reduce.add
mo.graph @otherDevice(%x: !mo.tensor<[8, 128], f32>, %w: !mo.tensor<[128], f32>) -> !mo.tensor<[8, 128], f32> {
  %y = mo.composite.reduce.rms_norm(%x, %w) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = false} : (!mo.tensor<[8, 128], f32>, !mo.tensor<[128], f32>) -> !mo.tensor<[8, 128], f32>
  mo.output %y : !mo.tensor<[8, 128], f32>
}

// -----

// A target that registers a kernel for rms_norm keeps running it.
#kf = #mogg.kernel_function<!lit.generator<() -> i1>, [], [], []>
mogg.kernel.decl @plugin_rms_norm registration = "mo.composite.reduce.rms_norm" execute = #kf struct_params = [] is_user_defined = false

// CHECK-LABEL: mo.graph @implemented
// CHECK:         mo.composite.reduce.rms_norm
// CHECK-NOT:     mo.reduce.add
mo.graph @implemented(%x: !mo.tensor<[8, 128], f32>, %w: !mo.tensor<[128], f32>) -> !mo.tensor<[8, 128], f32> {
  %y = mo.composite.reduce.rms_norm(%x, %w) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = false} : (!mo.tensor<[8, 128], f32>, !mo.tensor<[128], f32>) -> !mo.tensor<[8, 128], f32>
  mo.output %y : !mo.tensor<[8, 128], f32>
}

// -----

// With no kernel registered for it, softmax becomes the ops it is made of, as
// the hand-written kernel computes it: a bf16 input accumulates in f32, and
// the row's sum is inverted once and multiplied in.
// CHECK-LABEL: mo.graph @softmaxBf16
// CHECK-NOT:     mo.composite.reduce.softmax
// CHECK:         %[[XA:.*]] = mo.cast(%arg0) : (!mo.tensor<[8, 128], bf16>) -> !mo.tensor<[8, 128], f32>
// CHECK:         %[[MAX:.*]] = mo.reduce.max(%[[XA]]) : (!mo.tensor<[8, 128], f32>) -> !mo.tensor<[8, 1], f32>
// CHECK:         %[[MAXB:.*]] = mo.static.broadcast_to(%[[MAX]]) : !mo.tensor<[8, 1], f32> -> !mo.tensor<[8, 128], f32>
// CHECK:         %[[D:.*]] = mo.sub(%[[XA]], %[[MAXB]]) : !mo.tensor<[8, 128], f32>
// CHECK:         %[[E:.*]] = mo.exp(%[[D]]) : !mo.tensor<[8, 128], f32>
// CHECK:         %[[SUM:.*]] = mo.reduce.add(%[[E]]) : (!mo.tensor<[8, 128], f32>) -> !mo.tensor<[8, 1], f32>
// CHECK:         %[[ONEB:.*]] = mo.static.broadcast_to(%{{.*}}) : !mo.tensor<[], f32> -> !mo.tensor<[8, 1], f32>
// CHECK:         %[[R:.*]] = mo.div(%[[ONEB]], %[[SUM]]) : !mo.tensor<[8, 1], f32>
// CHECK:         %[[RB:.*]] = mo.static.broadcast_to(%[[R]]) : !mo.tensor<[8, 1], f32> -> !mo.tensor<[8, 128], f32>
// CHECK:         %[[Y:.*]] = mo.mul(%[[E]], %[[RB]]) : !mo.tensor<[8, 128], f32>
// CHECK:         %[[OUT:.*]] = mo.cast(%[[Y]]) : (!mo.tensor<[8, 128], f32>) -> !mo.tensor<[8, 128], bf16>
// CHECK:         mo.output %[[OUT]]
mo.graph @softmaxBf16(%x: !mo.tensor<[8, 128], bf16>) -> !mo.tensor<[8, 128], bf16> {
  %y = mo.composite.reduce.softmax(%x) [axis = 1] : (!mo.tensor<[8, 128], bf16>) -> !mo.tensor<[8, 128], bf16>
  mo.output %y : !mo.tensor<[8, 128], bf16>
}

// -----

// An f32 input accumulates in f32, along any axis.
// CHECK-LABEL: mo.graph @softmaxF32Axis0
// CHECK-NOT:     mo.cast(%arg0)
// CHECK:         mo.reduce.max(%arg0) : (!mo.tensor<[8, 128], f32>) -> !mo.tensor<[1, 128], f32>
// CHECK:         mo.reduce.add(%{{.*}}) : (!mo.tensor<[8, 128], f32>) -> !mo.tensor<[1, 128], f32>
// CHECK-NOT:     mo.cast
// CHECK:         mo.output
mo.graph @softmaxF32Axis0(%x: !mo.tensor<[8, 128], f32>) -> !mo.tensor<[8, 128], f32> {
  %y = mo.composite.reduce.softmax(%x) [axis = 0] : (!mo.tensor<[8, 128], f32>) -> !mo.tensor<[8, 128], f32>
  mo.output %y : !mo.tensor<[8, 128], f32>
}

// -----

// A target that registers a kernel for softmax keeps running it.
// CHECK-LABEL: mo.graph @softmaxImplemented
// CHECK:         mo.composite.reduce.softmax
// CHECK-NOT:     mo.reduce.max
#kf = #mogg.kernel_function<!lit.generator<() -> i1>, [], [], []>
mogg.kernel.decl @plugin_softmax registration = "mo.composite.reduce.softmax" execute = #kf struct_params = [] is_user_defined = false

mo.graph @softmaxImplemented(%x: !mo.tensor<[8, 128], f32>) -> !mo.tensor<[8, 128], f32> {
  %y = mo.composite.reduce.softmax(%x) [axis = 1] : (!mo.tensor<[8, 128], f32>) -> !mo.tensor<[8, 128], f32>
  mo.output %y : !mo.tensor<[8, 128], f32>
}

// -----

// rms_norm followed by a per-token quantize becomes the ops they are made of,
// as the hand-written fused kernel computes them: the normalized row stays in
// f32 into the quantize, which takes the row's max-abs, a scale in the scales
// dtype, a reciprocal that is zero where it isn't finite, and a clamp before
// the cast. A host constant `scale_ub` is built again on the device.
// CHECK-LABEL: mo.graph @rmsNormQuantize
// CHECK-NOT:     mo.composite.rms_norm_fused_quantize_dynamic_scaled_fp8
// CHECK:         %[[XA:.*]] = mo.cast(%arg0) : (!mo.tensor<[8, 128], bf16, gpu:0>) -> !mo.tensor<[8, 128], f32, gpu:0>
// CHECK:         mo.rsqrt
// CHECK:         %[[NORMED:.*]] = mo.mul(%{{.*}}, %{{.*}}) : !mo.tensor<[8, 128], f32, gpu:0>
// CHECK:         %[[W:.*]] = mo.cast(%arg1) : (!mo.tensor<[128], bf16, gpu:0>) -> !mo.tensor<[128], f32, gpu:0>
// CHECK:         %[[GB:.*]] = mo.static.broadcast_to(%{{.*}}) : !mo.tensor<[128], f32, gpu:0> -> !mo.tensor<[8, 128], f32, gpu:0>
// CHECK:         %[[N:.*]] = mo.mul(%[[NORMED]], %[[GB]]) : !mo.tensor<[8, 128], f32, gpu:0>
// CHECK-NOT:     mo.cast(%[[N]])
// CHECK:         %[[ABS:.*]] = mo.abs(%[[N]])
// CHECK:         %[[MAX:.*]] = mo.reduce.max(%[[ABS]]) : (!mo.tensor<[8, 128], f32, gpu:0>) -> !mo.tensor<[8, 1], f32, gpu:0>
// CHECK:         %[[UB:.*]] = mo.constant <#M.dense_array<1.200000e+03> : tensor<f32>> : !mo.tensor<[], f32, gpu:0>
// CHECK:         %[[UB16:.*]] = mo.cast(%[[UB]]) : (!mo.tensor<[], f32, gpu:0>) -> !mo.tensor<[], bf16, gpu:0>
// CHECK:         %[[MAX16:.*]] = mo.cast(%[[MAX]]) : (!mo.tensor<[8, 1], f32, gpu:0>) -> !mo.tensor<[8, 1], bf16, gpu:0>
// CHECK:         %[[UBB:.*]] = mo.static.broadcast_to(%[[UB16]])
// CHECK:         %[[CAPPED:.*]] = mo.min(%[[MAX16]], %[[UBB]]) : !mo.tensor<[8, 1], bf16, gpu:0>
// CHECK:         %[[FP8MAX:.*]] = mo.constant <#M.dense_array<4.480000e+02> : {{.*}}> : !mo.tensor<[], f32, gpu:0>
// CHECK:         %[[FP8MAX16:.*]] = mo.cast(%[[FP8MAX]])
// CHECK:         %[[FP8MAXB:.*]] = mo.static.broadcast_to(%[[FP8MAX16]])
// CHECK:         %[[SCALE:.*]] = mo.div(%[[CAPPED]], %[[FP8MAXB]]) : !mo.tensor<[8, 1], bf16, gpu:0>
// CHECK:         %[[SCALEA:.*]] = mo.cast(%[[SCALE]]) : (!mo.tensor<[8, 1], bf16, gpu:0>) -> !mo.tensor<[8, 1], f32, gpu:0>
// CHECK:         %[[INV:.*]] = mo.div(%{{.*}}, %[[SCALEA]]) : !mo.tensor<[8, 1], f32, gpu:0>
// CHECK:         %[[INF:.*]] = mo.is_inf(%[[INV]])
// CHECK:         %[[NAN:.*]] = mo.is_nan(%[[INV]])
// CHECK:         %[[BAD:.*]] = mo.or(%[[INF]], %[[NAN]])
// CHECK:         %[[SAFE:.*]] = mo.select(%[[BAD]], %{{.*}}, %[[INV]])
// CHECK:         %[[SAFEB:.*]] = mo.static.broadcast_to(%[[SAFE]]) : !mo.tensor<[8, 1], f32, gpu:0> -> !mo.tensor<[8, 128], f32, gpu:0>
// CHECK:         %[[SCALED:.*]] = mo.mul(%[[N]], %[[SAFEB]])
// CHECK:         %[[LO:.*]] = mo.max(%[[SCALED]], %{{.*}}) : !mo.tensor<[8, 128], f32, gpu:0>
// CHECK:         %[[HI:.*]] = mo.min(%[[LO]], %{{.*}}) : !mo.tensor<[8, 128], f32, gpu:0>
// CHECK:         %[[Q:.*]] = mo.cast(%[[HI]]) : (!mo.tensor<[8, 128], f32, gpu:0>) -> !mo.tensor<[8, 128], f8e4m3fn, gpu:0>
// CHECK:         %[[SCALES:.*]] = mo.static.reshape(%[[SCALE]]) : !mo.tensor<[8, 1], bf16, gpu:0> -> !mo.tensor<[1, 8], bf16, gpu:0>
// CHECK:         mo.output %[[Q]], %[[SCALES]]
mo.graph @rmsNormQuantize(%x: !mo.tensor<[8, 128], bf16, gpu:0>, %w: !mo.tensor<[128], bf16, gpu:0>) -> (!mo.tensor<[8, 128], f8e4m3fn, gpu:0>, !mo.tensor<[1, 8], bf16, gpu:0>) {
  %ub = mo.constant <#M.dense_array<1.200000e+03> : tensor<f32>> : !mo.tensor<[], f32, cpu:0>
  %q:2 = mo.composite.rms_norm_fused_quantize_dynamic_scaled_fp8(%x, %w, %ub) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>} : (!mo.tensor<[8, 128], bf16, gpu:0>, !mo.tensor<[128], bf16, gpu:0>, !mo.tensor<[], f32, cpu:0>) -> (!mo.tensor<[8, 128], f8e4m3fn, gpu:0>, !mo.tensor<[1, 8], bf16, gpu:0>)
  mo.output %q#0, %q#1 : !mo.tensor<[8, 128], f8e4m3fn, gpu:0>, !mo.tensor<[1, 8], bf16, gpu:0>
}

// -----

// The scale divides by the output dtype's largest value, f32 scales need no
// cast, and a `scale_ub` computed on the host is copied over.
// CHECK-LABEL: mo.graph @rmsNormQuantizeFnuz
// CHECK:         %[[MAX:.*]] = mo.reduce.max
// CHECK:         %[[UB:.*]], %{{.*}} = mo.transfer[%{{.*}}] %arg2 : !mo.tensor<[], f32> to <"gpu", 0>
// CHECK:         %[[UBB:.*]] = mo.static.broadcast_to(%[[UB]])
// CHECK:         mo.min(%[[MAX]], %[[UBB]]) : !mo.tensor<[8, 1], f32, gpu:0>
// CHECK:         mo.constant <#M.dense_array<2.400000e+02> : {{.*}}> : !mo.tensor<[], f32, gpu:0>
// CHECK:         mo.cast(%{{.*}}) : (!mo.tensor<[8, 128], f32, gpu:0>) -> !mo.tensor<[8, 128], f8e4m3fnuz, gpu:0>
// CHECK:         mo.static.reshape(%{{.*}}) : !mo.tensor<[8, 1], f32, gpu:0> -> !mo.tensor<[1, 8], f32, gpu:0>
mo.graph @rmsNormQuantizeFnuz(%x: !mo.tensor<[8, 128], bf16, gpu:0>, %w: !mo.tensor<[128], bf16, gpu:0>, %ub: !mo.tensor<[], f32, cpu:0>) -> (!mo.tensor<[8, 128], f8e4m3fnuz, gpu:0>, !mo.tensor<[1, 8], f32, gpu:0>) {
  %q:2 = mo.composite.rms_norm_fused_quantize_dynamic_scaled_fp8(%x, %w, %ub) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<1.0> : tensor<f32>} : (!mo.tensor<[8, 128], bf16, gpu:0>, !mo.tensor<[128], bf16, gpu:0>, !mo.tensor<[], f32, cpu:0>) -> (!mo.tensor<[8, 128], f8e4m3fnuz, gpu:0>, !mo.tensor<[1, 8], f32, gpu:0>)
  mo.output %q#0, %q#1 : !mo.tensor<[8, 128], f8e4m3fnuz, gpu:0>, !mo.tensor<[1, 8], f32, gpu:0>
}

// -----

// A target that registers a kernel for the fused op keeps running it.
// CHECK-LABEL: mo.graph @rmsNormQuantizeImplemented
// CHECK:         mo.composite.rms_norm_fused_quantize_dynamic_scaled_fp8
// CHECK-NOT:     mo.reduce.max
#kf = #mogg.kernel_function<!lit.generator<() -> i1>, [], [], []>
mogg.kernel.decl @plugin_rms_norm_quantize registration = "mo.composite.rms_norm_fused_quantize_dynamic_scaled_fp8" execute = #kf struct_params = [] is_user_defined = false

mo.graph @rmsNormQuantizeImplemented(%x: !mo.tensor<[8, 128], bf16, gpu:0>, %w: !mo.tensor<[128], bf16, gpu:0>, %ub: !mo.tensor<[], f32, cpu:0>) -> (!mo.tensor<[8, 128], f8e4m3fn, gpu:0>, !mo.tensor<[1, 8], f32, gpu:0>) {
  %q:2 = mo.composite.rms_norm_fused_quantize_dynamic_scaled_fp8(%x, %w, %ub) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>} : (!mo.tensor<[8, 128], bf16, gpu:0>, !mo.tensor<[128], bf16, gpu:0>, !mo.tensor<[], f32, cpu:0>) -> (!mo.tensor<[8, 128], f8e4m3fn, gpu:0>, !mo.tensor<[1, 8], f32, gpu:0>)
  mo.output %q#0, %q#1 : !mo.tensor<[8, 128], f8e4m3fn, gpu:0>, !mo.tensor<[1, 8], f32, gpu:0>
}

// -----

// With no kernel registered for it, layer_norm becomes the ops it is made of,
// as the hand-written kernel computes it: a bf16 input accumulates in f32,
// Welford's statistics give the variance, epsilon is rounded to the input
// dtype first, and the inverse deviation is taken once per row.
// CHECK-LABEL: mo.graph @layerNormBf16
// CHECK-NOT:     mo.composite.reduce.layer_norm
// CHECK:         %[[XA:.*]] = mo.cast(%arg0) : (!mo.tensor<[8, 128], bf16>) -> !mo.tensor<[8, 128], f32>
// CHECK:         %[[N:.*]], %[[MEAN:.*]], %[[M2:.*]] = mo.reduce.mean_var(%[[XA]]) : (!mo.tensor<[8, 128], f32>) -> (!mo.tensor<[8, 1], f32>, !mo.tensor<[8, 1], f32>, !mo.tensor<[8, 1], f32>)
// CHECK:         %[[E16:.*]] = mo.cast(%arg3) : (!mo.tensor<[], f32>) -> !mo.tensor<[], bf16>
// CHECK:         %[[E:.*]] = mo.cast(%[[E16]]) : (!mo.tensor<[], bf16>) -> !mo.tensor<[], f32>
// CHECK:         %[[VAR:.*]] = mo.div(%[[M2]], %[[N]]) : !mo.tensor<[8, 1], f32>
// CHECK:         %[[EB:.*]] = mo.static.broadcast_to(%[[E]]) : !mo.tensor<[], f32> -> !mo.tensor<[8, 1], f32>
// CHECK:         %[[V:.*]] = mo.add(%[[VAR]], %[[EB]]) : !mo.tensor<[8, 1], f32>
// CHECK:         %[[INV:.*]] = mo.rsqrt(%[[V]]) : !mo.tensor<[8, 1], f32>
// CHECK:         %[[MEANB:.*]] = mo.static.broadcast_to(%[[MEAN]]) : !mo.tensor<[8, 1], f32> -> !mo.tensor<[8, 128], f32>
// CHECK:         %[[C:.*]] = mo.sub(%[[XA]], %[[MEANB]]) : !mo.tensor<[8, 128], f32>
// CHECK:         %[[INVB:.*]] = mo.static.broadcast_to(%[[INV]]) : !mo.tensor<[8, 1], f32> -> !mo.tensor<[8, 128], f32>
// CHECK:         %[[CI:.*]] = mo.mul(%[[C]], %[[INVB]]) : !mo.tensor<[8, 128], f32>
// CHECK:         %[[G:.*]] = mo.cast(%arg1) : (!mo.tensor<[128], bf16>) -> !mo.tensor<[128], f32>
// CHECK:         %[[GB:.*]] = mo.static.broadcast_to(%[[G]]) : !mo.tensor<[128], f32> -> !mo.tensor<[8, 128], f32>
// CHECK:         %[[S:.*]] = mo.mul(%[[CI]], %[[GB]]) : !mo.tensor<[8, 128], f32>
// CHECK:         %[[B:.*]] = mo.cast(%arg2) : (!mo.tensor<[128], bf16>) -> !mo.tensor<[128], f32>
// CHECK:         %[[BB:.*]] = mo.static.broadcast_to(%[[B]]) : !mo.tensor<[128], f32> -> !mo.tensor<[8, 128], f32>
// CHECK:         %[[Y:.*]] = mo.add(%[[S]], %[[BB]]) : !mo.tensor<[8, 128], f32>
// CHECK:         %[[OUT:.*]] = mo.cast(%[[Y]]) : (!mo.tensor<[8, 128], f32>) -> !mo.tensor<[8, 128], bf16>
// CHECK:         mo.output %[[OUT]]
mo.graph @layerNormBf16(%x: !mo.tensor<[8, 128], bf16>, %g: !mo.tensor<[128], bf16>, %b: !mo.tensor<[128], bf16>, %eps: !mo.tensor<[], f32>) -> !mo.tensor<[8, 128], bf16> {
  %y = mo.composite.reduce.layer_norm(%x, %g, %b, %eps) : (!mo.tensor<[8, 128], bf16>, !mo.tensor<[128], bf16>, !mo.tensor<[128], bf16>, !mo.tensor<[], f32>) -> !mo.tensor<[8, 128], bf16>
  mo.output %y : !mo.tensor<[8, 128], bf16>
}

// -----

// On a GPU, the host epsilon is copied to the device.
// CHECK-LABEL: mo.graph @layerNormGpu
// CHECK:         mo.reduce.mean_var
// CHECK:         mo.transfer[{{.*}}] %arg3
// CHECK:         mo.rsqrt
mo.graph @layerNormGpu<M, N>(%x: !mo.tensor<[M, N], f32, gpu:0>, %g: !mo.tensor<[N], f32, gpu:0>, %b: !mo.tensor<[N], f32, gpu:0>, %eps: !mo.tensor<[], f32, cpu:0>) -> !mo.tensor<[M, N], f32, gpu:0> {
  %y = mo.composite.reduce.layer_norm(%x, %g, %b, %eps) : (!mo.tensor<[M, N], f32, gpu:0>, !mo.tensor<[N], f32, gpu:0>, !mo.tensor<[N], f32, gpu:0>, !mo.tensor<[], f32, cpu:0>) -> !mo.tensor<[M, N], f32, gpu:0>
  mo.output %y : !mo.tensor<[M, N], f32, gpu:0>
}

// -----

// A row of one element is its own mean, with no deviation: no reduction.
// CHECK-LABEL: mo.graph @layerNormUnitRow
// CHECK-NOT:     mo.reduce.mean_var
// CHECK:         %[[M2:.*]] = mo.sub(%arg0, %arg0) : !mo.tensor<[8, 1], f32>
// CHECK:         mo.div(%[[M2]], %{{.*}}) : !mo.tensor<[8, 1], f32>
// CHECK:         mo.sub(%arg0, %arg0) : !mo.tensor<[8, 1], f32>
mo.graph @layerNormUnitRow(%x: !mo.tensor<[8, 1], f32>, %g: !mo.tensor<[1], f32>, %b: !mo.tensor<[1], f32>, %eps: !mo.tensor<[], f32>) -> !mo.tensor<[8, 1], f32> {
  %y = mo.composite.reduce.layer_norm(%x, %g, %b, %eps) : (!mo.tensor<[8, 1], f32>, !mo.tensor<[1], f32>, !mo.tensor<[1], f32>, !mo.tensor<[], f32>) -> !mo.tensor<[8, 1], f32>
  mo.output %y : !mo.tensor<[8, 1], f32>
}

// -----

// A target that registers a kernel for layer_norm keeps running it.
// CHECK-LABEL: mo.graph @layerNormImplemented
// CHECK:         mo.composite.reduce.layer_norm
// CHECK-NOT:     mo.reduce.mean_var
#kf = #mogg.kernel_function<!lit.generator<() -> i1>, [], [], []>
mogg.kernel.decl @plugin_layer_norm registration = "mo.composite.reduce.layer_norm" execute = #kf struct_params = [] is_user_defined = false

mo.graph @layerNormImplemented(%x: !mo.tensor<[8, 128], f32>, %g: !mo.tensor<[128], f32>, %b: !mo.tensor<[128], f32>, %eps: !mo.tensor<[], f32>) -> !mo.tensor<[8, 128], f32> {
  %y = mo.composite.reduce.layer_norm(%x, %g, %b, %eps) : (!mo.tensor<[8, 128], f32>, !mo.tensor<[128], f32>, !mo.tensor<[128], f32>, !mo.tensor<[], f32>) -> !mo.tensor<[8, 128], f32>
  mo.output %y : !mo.tensor<[8, 128], f32>
}
