// RUN: mo-opt --mlir-print-local-scope %s --map-fuse-prologue | FileCheck %s

// A producer that loads at its own index fuses into a prologue that reads it
// through a reshape adding a unit dim; a reshape that regroups coordinates
// stays a barrier.

!DType = !lit.struct<@std::@builtin::@dtype::@DType>
!SIMDLength = !lit.struct<@std::@builtin::@simd_length::@SIMDLength>
#SIMD = #lit<symbol@std::@builtin::@simd::@SIMD>

module {

mogg.kernel.decl @builtin_kernels.elementwise.Add registration = "mo.add" elementwise = <<!lit.generator<<"dtype": !DType, "width": !SIMDLength>("lhs": !lit.struct<#SIMD <:!DType *(0,0), :!SIMDLength *(0,1)>>, "rhs": !lit.struct<#SIMD <:!DType *(0,0), :!SIMDLength *(0,1)>>) -> !lit.struct<#SIMD <:!DType *(0,0), :!SIMDLength *(0,1)>>>>, [#kgen<param.decl dtype : !DType>, #kgen<param.decl width : !SIMDLength>], [{dtype = #kgen.param.decl.ref<"dtype"> : !DType, size = #kgen.param.decl.ref<"width"> : !SIMDLength}, {dtype = #kgen.param.decl.ref<"dtype"> : !DType, size = #kgen.param.decl.ref<"width"> : !SIMDLength}], [{dtype = #kgen.param.decl.ref<"dtype"> : !DType, size = #kgen.param.decl.ref<"width"> : !SIMDLength}]> struct_params = [] is_user_defined = false
mogg.kernel.decl @kernels.consumer registration = "kernels.consumer" struct_params = [] is_user_defined = false

// CHECK-LABEL: mo.graph @fuseThroughUnitDimReshape
// CHECK-NOT:   map.iter.elementwise
// CHECK:       map.iter.prologue
// CHECK:         map.index.reshape<
// CHECK:         map.call.elementwise @{{.*}}.Add
// CHECK:       map.call.opaque @kernels.consumer
mo.graph @fuseThroughUnitDimReshape(%x: !mo.tensor<[8], f32>) -> !mo.tensor<[8, 1], f32> {
  %z = map.iter.elementwise<[8]>
      inputs  (%x: !mo.tensor<[8], f32>)
      outputs (%zout: !mo.tensor<[8], f32>)
      index   (%i: !map.index<1>)
      -> !mo.tensor<[8], f32>
  {
    %xv = map.load %x[%i] : !mo.tensor<[8], f32>
    %zv = map.call.elementwise @builtin_kernels.elementwise.Add(%i, %xv, %xv) : !map.index<1>, f32, f32 -> f32
    map.store %zout[%i] = %zv : !mo.tensor<[8], f32>
  }
  %res = map.iter.opaque inputs (%z : !mo.tensor<[8], f32>) outputs (%o : !mo.tensor<[8, 1], f32>) {
    %pro = map.iter.prologue (%pi : !map.index<2>) capturing {%pc = %z : !mo.tensor<[8], f32>} {
      %ri = map.index.reshape<#map.index.reshape.spec<[8] -> [8, 1]>> (%pi) : !map.index<2> -> !map.index<1>
      %pv = map.load %pc[%ri] : !mo.tensor<[8], f32>
      map.yield %pv : f32
    } : !mo.tensor<[8, 1], f32>
    map.call.opaque @kernels.consumer[] inputs (%pro) outputs (%o) kernelName = "kernels.consumer" : (!mo.tensor<[8, 1], f32>) -> (!mo.tensor<[8, 1], f32>)
  } {device = #M.device_ref<"cpu", 0>}
  mo.output %res : !mo.tensor<[8, 1], f32>
}

// CHECK-LABEL: mo.graph @noFuseThroughRegroupingReshape
// CHECK:       map.iter.elementwise<[8]>
// CHECK:       map.call.elementwise @{{.*}}.Add
// CHECK:       map.iter.prologue
// CHECK-NOT:     map.call.elementwise
// CHECK:       map.call.opaque @kernels.consumer
mo.graph @noFuseThroughRegroupingReshape(%x: !mo.tensor<[8], f32>) -> !mo.tensor<[2, 4], f32> {
  %z = map.iter.elementwise<[8]>
      inputs  (%x: !mo.tensor<[8], f32>)
      outputs (%zout: !mo.tensor<[8], f32>)
      index   (%i: !map.index<1>)
      -> !mo.tensor<[8], f32>
  {
    %xv = map.load %x[%i] : !mo.tensor<[8], f32>
    %zv = map.call.elementwise @builtin_kernels.elementwise.Add(%i, %xv, %xv) : !map.index<1>, f32, f32 -> f32
    map.store %zout[%i] = %zv : !mo.tensor<[8], f32>
  }
  %res = map.iter.opaque inputs (%z : !mo.tensor<[8], f32>) outputs (%o : !mo.tensor<[2, 4], f32>) {
    %pro = map.iter.prologue (%pi : !map.index<2>) capturing {%pc = %z : !mo.tensor<[8], f32>} {
      %ri = map.index.reshape<#map.index.reshape.spec<[8] -> [2, 4]>> (%pi) : !map.index<2> -> !map.index<1>
      %pv = map.load %pc[%ri] : !mo.tensor<[8], f32>
      map.yield %pv : f32
    } : !mo.tensor<[2, 4], f32>
    map.call.opaque @kernels.consumer[] inputs (%pro) outputs (%o) kernelName = "kernels.consumer" : (!mo.tensor<[2, 4], f32>) -> (!mo.tensor<[2, 4], f32>)
  } {device = #M.device_ref<"cpu", 0>}
  mo.output %res : !mo.tensor<[2, 4], f32>
}

}
