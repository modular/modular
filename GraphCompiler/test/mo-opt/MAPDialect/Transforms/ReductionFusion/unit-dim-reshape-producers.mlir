// RUN: mo-opt %s --map-fuse-reductions | FileCheck %s

// Through a unit-dim reshape, a producer fuses into a rowwise kernel unless the
// kernel reads it through a broadcast, or it stacks a view of its own on the
// reshape:
//   load %y[broadcast(reshape(%j))]
// `LoopInvariantViewMotion` can't hoist that reshape (a reshape needs a
// contiguous source), and a rowwise kernel's first fold must read at its own
// element index.

!DType = !lit.struct<@std::@builtin::@dtype::@DType>
!SIMDLength = !lit.struct<@std::@builtin::@simd_length::@SIMDLength>
#SIMD = #lit<symbol@std::@builtin::@simd::@SIMD>
!Int = !lit.struct<#SIMD <:!DType {:dtype index}, :!SIMDLength {1}>>

module {

mogg.kernel.decl @builtin_kernels.monoids.ReduceSum registration = "mo.reduce.add" reduction = <<"dtype": !DType, "W": !Int>, "W", [#mogg.kernel_reduction_output<"acc", #kgen.param.decl.ref<"dtype"> : !DType>]> struct_params = [#kgen<param.decl dtype : !DType>, #kgen<param.decl W : !Int>] is_user_defined = false
mogg.kernel.decl @builtin_kernels.elementwise.Add registration = "mo.add" elementwise = <<!lit.generator<<"dtype": !DType, "width": !SIMDLength>("lhs": !lit.struct<#SIMD <:!DType *(0,0), :!SIMDLength *(0,1)>>, "rhs": !lit.struct<#SIMD <:!DType *(0,0), :!SIMDLength *(0,1)>>) -> !lit.struct<#SIMD <:!DType *(0,0), :!SIMDLength *(0,1)>>>>, [#kgen<param.decl dtype : !DType>, #kgen<param.decl width : !SIMDLength>], [{dtype = #kgen.param.decl.ref<"dtype"> : !DType, size = #kgen.param.decl.ref<"width"> : !SIMDLength}, {dtype = #kgen.param.decl.ref<"dtype"> : !DType, size = #kgen.param.decl.ref<"width"> : !SIMDLength}], [{dtype = #kgen.param.decl.ref<"dtype"> : !DType, size = #kgen.param.decl.ref<"width"> : !SIMDLength}]> struct_params = [] is_user_defined = false

// CHECK-LABEL: mo.graph @viewOnReshapeStaysOut
// CHECK:       %[[N:.*]] = map.iter.elementwise<[1, 4, 8]>
// CHECK:       map.iter.rowwise<[1, 4, 8], axis = 2>
// CHECK-NEXT:    inputs (%[[N]]
mo.graph @viewOnReshapeStaysOut(%x: !mo.tensor<[4, 8], f32>, %y: !mo.tensor<[1, 8], f32>) -> !mo.tensor<[1, 4, 1], f32> {
  %n = map.iter.elementwise<[1, 4, 8]>
      inputs (%x: !mo.tensor<[4, 8], f32>, %y: !mo.tensor<[1, 8], f32>)
      outputs (%o: !mo.tensor<[1, 4, 8], f32>)
      index (%i: !map.index<3>) -> !mo.tensor<[1, 4, 8], f32> {
    %r = map.index.reshape<#map.index.reshape.spec<[4, 8] -> [1, 4, 8]>> (%i) : !map.index<3> -> !map.index<2>
    %a = map.load %x[%r] : !mo.tensor<[4, 8], f32>
    %b = map.index.broadcast<#map.index.broadcast.spec<[1, 8] -> [4, 8]>> (%r) : !map.index<2> -> !map.index<2>
    %c = map.load %y[%b] : !mo.tensor<[1, 8], f32>
    %s = map.call.elementwise @builtin_kernels.elementwise.Add(%r, %a, %c) : !map.index<2>, f32, f32 -> f32
    map.store %o[%i] = %s : !mo.tensor<[1, 4, 8], f32>
  }
  %sum = map.iter.rowwise<[1, 4, 8], axis = 2>
      inputs (%n: !mo.tensor<[1, 4, 8], f32>)
      outputs (%so: !mo.tensor<[1, 4, 1], f32>)
      row (%row: !map.index<3>) -> !mo.tensor<[1, 4, 1], f32> {
    %acc = map.iter.reduce @builtin_kernels.monoids.ReduceSum index (%j: !map.index<3>) -> f32 {
      %v = map.load %n[%j] : !mo.tensor<[1, 4, 8], f32>
      map.yield %v : f32
    }
    map.store %so[%row] = %acc : !mo.tensor<[1, 4, 1], f32>
  }
  mo.output %sum : !mo.tensor<[1, 4, 1], f32>
}

// With the reshape as its only view, the producer fuses into the fold.

// CHECK-LABEL: mo.graph @reshapeOnlyFuses
// CHECK-NOT:   map.iter.elementwise
// CHECK:       map.iter.rowwise<[1, 4, 8], axis = 2>
// CHECK:         map.index.reshape<
// CHECK:         map.call.elementwise @{{.*}}.Add
mo.graph @reshapeOnlyFuses(%x: !mo.tensor<[4, 8], f32>) -> !mo.tensor<[1, 4, 1], f32> {
  %n = map.iter.elementwise<[1, 4, 8]>
      inputs (%x: !mo.tensor<[4, 8], f32>)
      outputs (%o: !mo.tensor<[1, 4, 8], f32>)
      index (%i: !map.index<3>) -> !mo.tensor<[1, 4, 8], f32> {
    %r = map.index.reshape<#map.index.reshape.spec<[4, 8] -> [1, 4, 8]>> (%i) : !map.index<3> -> !map.index<2>
    %a = map.load %x[%r] : !mo.tensor<[4, 8], f32>
    %m = map.call.elementwise @builtin_kernels.elementwise.Add(%i, %a, %a) : !map.index<3>, f32, f32 -> f32
    map.store %o[%i] = %m : !mo.tensor<[1, 4, 8], f32>
  }
  %sum = map.iter.rowwise<[1, 4, 8], axis = 2>
      inputs (%n: !mo.tensor<[1, 4, 8], f32>)
      outputs (%so: !mo.tensor<[1, 4, 1], f32>)
      row (%row: !map.index<3>) -> !mo.tensor<[1, 4, 1], f32> {
    %acc = map.iter.reduce @builtin_kernels.monoids.ReduceSum index (%j: !map.index<3>) -> f32 {
      %v = map.load %n[%j] : !mo.tensor<[1, 4, 8], f32>
      map.yield %v : f32
    }
    map.store %so[%row] = %acc : !mo.tensor<[1, 4, 1], f32>
  }
  mo.output %sum : !mo.tensor<[1, 4, 1], f32>
}

// A producer that loads at its own index fuses into the fold through a reshape
// that only adds a unit dim.

// CHECK-LABEL: mo.graph @fuseThroughUnitDimReshape
// CHECK-NOT:   map.iter.elementwise
// CHECK:       map.iter.rowwise<[1, 4, 8], axis = 2>
// CHECK:         map.index.reshape<
// CHECK:         map.call.elementwise @{{.*}}.Add
mo.graph @fuseThroughUnitDimReshape(%x: !mo.tensor<[4, 8], f32>) -> !mo.tensor<[1, 4, 1], f32> {
  %p = map.iter.elementwise<[4, 8]>
      inputs (%x: !mo.tensor<[4, 8], f32>)
      outputs (%o: !mo.tensor<[4, 8], f32>)
      index (%i: !map.index<2>) -> !mo.tensor<[4, 8], f32> {
    %a = map.load %x[%i] : !mo.tensor<[4, 8], f32>
    %s = map.call.elementwise @builtin_kernels.elementwise.Add(%i, %a, %a) : !map.index<2>, f32, f32 -> f32
    map.store %o[%i] = %s : !mo.tensor<[4, 8], f32>
  }
  %sum = map.iter.rowwise<[1, 4, 8], axis = 2>
      inputs (%p: !mo.tensor<[4, 8], f32>)
      outputs (%so: !mo.tensor<[1, 4, 1], f32>)
      row (%row: !map.index<3>) -> !mo.tensor<[1, 4, 1], f32> {
    %acc = map.iter.reduce @builtin_kernels.monoids.ReduceSum index (%j: !map.index<3>) -> f32 {
      %r = map.index.reshape<#map.index.reshape.spec<[4, 8] -> [1, 4, 8]>> (%j) : !map.index<3> -> !map.index<2>
      %v = map.load %p[%r] : !mo.tensor<[4, 8], f32>
      map.yield %v : f32
    }
    map.store %so[%row] = %acc : !mo.tensor<[1, 4, 1], f32>
  }
  mo.output %sum : !mo.tensor<[1, 4, 1], f32>
}

// A producer read through a broadcast of a unit-dim reshape stays out: it
// would run once per row.

// CHECK-LABEL: mo.graph @noFuseThroughBroadcastOfUnitDimReshape
// CHECK:       %[[P:.*]] = map.iter.elementwise<[8]>
// CHECK:       map.iter.rowwise<[4, 8], axis = 1>
// CHECK-NEXT:    inputs (%[[P]]
mo.graph @noFuseThroughBroadcastOfUnitDimReshape(%x: !mo.tensor<[8], f32>) -> !mo.tensor<[4, 1], f32> {
  %p = map.iter.elementwise<[8]>
      inputs (%x: !mo.tensor<[8], f32>)
      outputs (%o: !mo.tensor<[8], f32>)
      index (%i: !map.index<1>) -> !mo.tensor<[8], f32> {
    %a = map.load %x[%i] : !mo.tensor<[8], f32>
    %s = map.call.elementwise @builtin_kernels.elementwise.Add(%i, %a, %a) : !map.index<1>, f32, f32 -> f32
    map.store %o[%i] = %s : !mo.tensor<[8], f32>
  }
  %sum = map.iter.rowwise<[4, 8], axis = 1>
      inputs (%p: !mo.tensor<[8], f32>)
      outputs (%so: !mo.tensor<[4, 1], f32>)
      row (%row: !map.index<2>) -> !mo.tensor<[4, 1], f32> {
    %acc = map.iter.reduce @builtin_kernels.monoids.ReduceSum index (%j: !map.index<2>) -> f32 {
      %b = map.index.broadcast<#map.index.broadcast.spec<[1, 8] -> [4, 8]>> (%j) : !map.index<2> -> !map.index<2>
      %r = map.index.reshape<#map.index.reshape.spec<[8] -> [1, 8]>> (%b) : !map.index<2> -> !map.index<1>
      %v = map.load %p[%r] : !mo.tensor<[8], f32>
      map.yield %v : f32
    }
    map.store %so[%row] = %acc : !mo.tensor<[4, 1], f32>
  }
  mo.output %sum : !mo.tensor<[4, 1], f32>
}

}
