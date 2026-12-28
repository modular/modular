// RUN: mo-opt --mlir-print-local-scope %s --map-fuse-mutable-loads | FileCheck %s

!DType = !lit.struct<@std::@builtin::@dtype::@DType>
!SIMDLength = !lit.struct<@std::@builtin::@simd_length::@SIMDLength>
#SIMD = #lit<symbol@std::@builtin::@simd::@SIMD>
!Int = !lit.struct<#SIMD <:!DType {:dtype index}, :!SIMDLength {1}>>

module {

mogg.kernel.decl @builtin_kernels.monoids.ReduceSum registration = "mo.reduce.add" reduction = <<"dtype": !DType, "W": !Int>, "W", [#mogg.kernel_reduction_output<"acc", #kgen.param.decl.ref<"dtype"> : !DType>]> struct_params = [#kgen<param.decl dtype : !DType>, #kgen<param.decl W : !Int>] is_user_defined = false

// A rowwise kernel that already has a chain takes the load in place.
// CHECK-LABEL: mo.graph @load_into_chained_rowwise(
// CHECK-SAME:  %[[BUF:[^:]+]]: !mo.buffer<[2, 3], f32>
// CHECK-NOT:   mo.mutable.load(
// CHECK:       map.iter.rowwise<[2, 3], axis = 0>
// CHECK-NEXT:  inputs (%[[BUF]]: !mo.buffer<[2, 3], f32>)
// CHECK:         map.load %[[BUF]][%{{.*}}] : !mo.buffer<[2, 3], f32>
// CHECK:       fusionInfo = #mogg.fusion<#mogg.fusion_mutable_load<
mo.graph @load_into_chained_rowwise(%buf: !mo.buffer<[2, 3], f32>) -> (!mo.tensor<[1, 3], f32>, !mo.chain) {
  %ch0 = mo.chain.create()
  %t, %ch1 = mo.mutable.load(%buf, %ch0) : (!mo.buffer<[2, 3], f32>, !mo.chain) -> (!mo.tensor<[2, 3], f32>, !mo.chain)
  %r:2 = map.iter.rowwise<[2, 3], axis = 0>
      inputs  (%t as %a: !mo.tensor<[2, 3], f32>)
      outputs (%out: !mo.tensor<[1, 3], f32>)
      row     (%row: !map.index<2>) chain(%ch0) -> (!mo.tensor<[1, 3], f32>, !mo.chain) {
    %acc = map.iter.reduce @builtin_kernels.monoids.ReduceSum
        index (%i: !map.index<2>) -> f32 {
      %v = map.load %a[%i] : !mo.tensor<[2, 3], f32>
      map.yield %v : f32
    }
    map.store %out[%row] = %acc : !mo.tensor<[1, 3], f32>
  }
  %ch2 = mo.chain.create(%ch1, %r#1) : !mo.chain, !mo.chain
  mo.output %r#0, %ch2 : !mo.tensor<[1, 3], f32>, !mo.chain
}

// A rowwise kernel that also writes the loaded buffer keeps the load: it
// could write an element before a later phase reads it.
// CHECK-LABEL: mo.graph @no_load_into_rowwise_writing_buffer(
// CHECK:       mo.mutable.load(
// CHECK:       map.iter.rowwise
mo.graph @no_load_into_rowwise_writing_buffer(%buf: !mo.buffer<[2, 3], f32>) -> (!mo.tensor<[1, 3], f32>, !mo.chain) {
  %ch0 = mo.chain.create()
  %t, %ch1 = mo.mutable.load(%buf, %ch0) : (!mo.buffer<[2, 3], f32>, !mo.chain) -> (!mo.tensor<[2, 3], f32>, !mo.chain)
  %r:2 = map.iter.rowwise<[2, 3], axis = 0>
      inputs  (%t as %a: !mo.tensor<[2, 3], f32>, %buf as %b: !mo.buffer<[2, 3], f32>)
      outputs (%out: !mo.tensor<[1, 3], f32>)
      row     (%row: !map.index<2>) chain(%ch0) -> (!mo.tensor<[1, 3], f32>, !mo.chain) {
    %acc = map.iter.reduce @builtin_kernels.monoids.ReduceSum
        index (%i: !map.index<2>) -> f32 {
      %v = map.load %a[%i] : !mo.tensor<[2, 3], f32>
      map.yield %v : f32
    }
    map.store %out[%row] = %acc : !mo.tensor<[1, 3], f32>
    map.iter.map index (%j: !map.index<2>) {
      map.store %b[%j] = %acc : !mo.buffer<[2, 3], f32>
    }
  } {hasWriteEffect = true}
  %ch2 = mo.chain.create(%ch1, %r#1) : !mo.chain, !mo.chain
  mo.output %r#0, %ch2 : !mo.tensor<[1, 3], f32>, !mo.chain
}

}
