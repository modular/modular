// RUN: mo-opt --gc-pipeline="default-device-label=gpu" %s | FileCheck %s

// `mo.matmul` has a GPU kernel only for a GPU whose API is known.
module attributes {mo.device_info_mapping = {gpu = #M.device_info<"gpu", "cuda", "sm_90a", "">}} {

mo.graph @matmul<D>(%arg1: !mo.tensor<[D, D], f32, gpu:0>, %arg2: !mo.tensor<[D, D], f32, gpu:0>) -> !mo.tensor<[D, D], f32, gpu:0> {
  %1 = mo.matmul(%arg2, %arg1) : (!mo.tensor<[D, D], f32, gpu:0>, !mo.tensor<[D, D], f32, gpu:0>) -> !mo.tensor<[D, D], f32, gpu:0>
  mo.output %1: !mo.tensor<[D,D], f32, gpu:0>
}

}
// CHECK: mef.callable @matmul$exec({{.*}}: !mgp.tensor<?x?xf32, <"gpu", 0>>, {{.*}}: !mgp.tensor<?x?xf32, <"gpu", 0>>) -> ({{.*}}!mgp.tensor<?x?xf32, <"gpu", 0>>)
