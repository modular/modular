// RUN: mo-opt %s --split-input-file --verify-diagnostics

// An opaque kernel writes only the outputs it declares, one per epilogue, so
// an epilogue stores exactly once.

mogg.kernel.decl @kernels.relu registration = "kernels.relu" struct_params = [] is_user_defined = false
func.func @f(%X: !mo.tensor<[8, 16], f32>, %Y: !mo.tensor<[8, 16], f32>) -> !mo.tensor<[8, 16], f32> {
  %y = map.iter.opaque inputs (%X : !mo.tensor<[8, 16], f32>, %Y : !mo.tensor<[8, 16], f32>) outputs (%full : !mo.tensor<[8, 16], f32>) {
    // expected-error @below{{must store exactly once, found 2}}
    %epi = map.iter.epilogue (%val : f32, %idx : !map.index<2>) capturing {%capf = %full : !mo.tensor<[8, 16], f32>, %capy = %Y : !mo.tensor<[8, 16], f32>} {
      map.store %capf[%idx] = %val : !mo.tensor<[8, 16], f32>
      map.store %capy[%idx] = %val : !mo.tensor<[8, 16], f32>
    } : !mo.tensor<[8, 16], f32>
    map.call.opaque @kernels.relu[] inputs (%X) outputs (%epi) kernelName = "kernels.relu" : (!mo.tensor<[8, 16], f32>) -> (!mo.tensor<[8, 16], f32>)
    map.yield %full : !mo.tensor<[8, 16], f32>
  } {device = #M.device_ref<"cpu", 0>}
  return %y : !mo.tensor<[8, 16], f32>
}

// -----

mogg.kernel.decl @kernels.relu registration = "kernels.relu" struct_params = [] is_user_defined = false
func.func @f(%X: !mo.tensor<[8, 16], f32>) -> !mo.tensor<[8, 16], f32> {
  %y = map.iter.opaque inputs (%X : !mo.tensor<[8, 16], f32>) outputs (%full : !mo.tensor<[8, 16], f32>) {
    // expected-error @below{{must store exactly once, found 0}}
    %epi = map.iter.epilogue (%val : f32, %idx : !map.index<2>) capturing {%capf = %full : !mo.tensor<[8, 16], f32>} {
    } : !mo.tensor<[8, 16], f32>
    map.call.opaque @kernels.relu[] inputs (%X) outputs (%epi) kernelName = "kernels.relu" : (!mo.tensor<[8, 16], f32>) -> (!mo.tensor<[8, 16], f32>)
    map.yield %full : !mo.tensor<[8, 16], f32>
  } {device = #M.device_ref<"cpu", 0>}
  return %y : !mo.tensor<[8, 16], f32>
}
