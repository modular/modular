// RUN: mo-opt %s --canonicalize | FileCheck %s

!DType = !lit.struct<@std::@builtin::@dtype::@DType>
!SIMDLength = !lit.struct<@std::@builtin::@simd_length::@SIMDLength>
#SIMD = #lit<symbol@std::@builtin::@simd::@SIMD>
!Int = !lit.struct<#SIMD <:!DType {:dtype index}, :!SIMDLength {1}>>

module {

mogg.kernel.decl @builtin_kernels.monoids.ReduceSum registration = "mo.reduce.add" reduction = <<"dtype": !DType, "W": !Int>, "W", [#mogg.kernel_reduction_output<"acc", #kgen.param.decl.ref<"dtype"> : !DType>]> struct_params = [#kgen<param.decl dtype : !DType>, #kgen<param.decl W : !Int>] is_user_defined = false
mogg.kernel.decl @builtin_kernels.elementwise.Mul registration = "mo.mul" elementwise = <<!lit.generator<<"dtype": !DType, "width": !SIMDLength>("lhs": !lit.struct<#SIMD <:!DType *(0,0), :!SIMDLength *(0,1)>>, "rhs": !lit.struct<#SIMD <:!DType *(0,0), :!SIMDLength *(0,1)>>) -> !lit.struct<#SIMD <:!DType *(0,0), :!SIMDLength *(0,1)>>>>, [#kgen<param.decl dtype : !DType>, #kgen<param.decl width : !SIMDLength>], [{dtype = #kgen.param.decl.ref<"dtype"> : !DType, size = #kgen.param.decl.ref<"width"> : !SIMDLength}, {dtype = #kgen.param.decl.ref<"dtype"> : !DType, size = #kgen.param.decl.ref<"width"> : !SIMDLength}], [{dtype = #kgen.param.decl.ref<"dtype"> : !DType, size = #kgen.param.decl.ref<"width"> : !SIMDLength}]> struct_params = [] is_user_defined = false

// A kernel output nothing outside the kernel reads goes, with its stores.

// The second output is never read: its store goes, and the first stays.
// CHECK-LABEL: mo.graph @elementwiseDropsUnreadOutput
// CHECK:       %[[Y:.*]] = map.iter.elementwise<[4]>
// CHECK-NEXT:  inputs ({{.*}})
// CHECK-NEXT:  outputs (%[[OUT:[^:]+]]: !mo.tensor<[4], f32>)
// CHECK:         map.store %[[OUT]]
// CHECK-NOT:     map.store
// CHECK:       mo.output %[[Y]]
mo.graph @elementwiseDropsUnreadOutput(%x: !mo.tensor<[4], f32>) -> !mo.tensor<[4], f32> {
  %y:2 = map.iter.elementwise<[4]>
      inputs  (%x as %a: !mo.tensor<[4], f32>)
      outputs (%out: !mo.tensor<[4], f32>, %sq: !mo.tensor<[4], f32>)
      index   (%i: !map.index<1>) -> (!mo.tensor<[4], f32>, !mo.tensor<[4], f32>) {
    %av = map.load %a[%i] : !mo.tensor<[4], f32>
    %aa = map.call.elementwise @builtin_kernels.elementwise.Mul(%i, %av, %av)
              : !map.index<1>, f32, f32 -> f32
    map.store %out[%i] = %av : !mo.tensor<[4], f32>
    map.store %sq[%i] = %aa : !mo.tensor<[4], f32>
  }
  mo.output %y#0 : !mo.tensor<[4], f32>
}

// Only the per-element output is read: the per-row sum's output goes.
// CHECK-LABEL: mo.graph @rowwiseDropsPerRowOutput
// CHECK:       map.iter.rowwise<[8, 128], axis = 1>
// CHECK-NEXT:  inputs ({{.*}})
// CHECK-NEXT:  outputs (%[[H:[^:]+]]: !mo.tensor<[8, 128], f32>)
// CHECK-NOT:   map.store %{{.*}}[%{{.*}}] = %{{.*}} : !mo.tensor<[8, 1], f32>
// CHECK:         map.iter.map
// CHECK:           map.store %[[H]]
mo.graph @rowwiseDropsPerRowOutput(%x: !mo.tensor<[8, 128], f32>) -> !mo.tensor<[8, 128], f32> {
  %r:2 = map.iter.rowwise<[8, 128], axis = 1>
      inputs  (%x as %a: !mo.tensor<[8, 128], f32>)
      outputs (%s: !mo.tensor<[8, 1], f32>, %h: !mo.tensor<[8, 128], f32>)
      row     (%row: !map.index<2>) -> (!mo.tensor<[8, 1], f32>, !mo.tensor<[8, 128], f32>) {
    %acc = map.iter.reduce @builtin_kernels.monoids.ReduceSum
        index (%i: !map.index<2>) -> f32 {
      %av = map.load %a[%i] : !mo.tensor<[8, 128], f32>
      map.yield %av : f32
    }
    map.store %s[%row] = %acc : !mo.tensor<[8, 1], f32>
    map.iter.map index (%j: !map.index<2>) {
      %xv = map.load %a[%j] : !mo.tensor<[8, 128], f32>
      %y = map.call.elementwise @builtin_kernels.elementwise.Mul(%j, %xv, %acc)
               : !map.index<2>, f32, f32 -> f32
      map.store %h[%j] = %y : !mo.tensor<[8, 128], f32>
    }
  }
  mo.output %r#1 : !mo.tensor<[8, 128], f32>
}

// Only the per-row sum is read: the map phase's output goes.
// CHECK-LABEL: mo.graph @rowwiseDropsPerElementOutput
// CHECK:       map.iter.rowwise<[8, 128], axis = 1>
// CHECK-NEXT:  inputs ({{.*}})
// CHECK-NEXT:  outputs (%[[S:[^:]+]]: !mo.tensor<[8, 1], f32>)
// CHECK:         map.store %[[S]]
// CHECK-NOT:     map.store
// CHECK:       mo.output
mo.graph @rowwiseDropsPerElementOutput(%x: !mo.tensor<[8, 128], f32>) -> !mo.tensor<[8, 1], f32> {
  %r:2 = map.iter.rowwise<[8, 128], axis = 1>
      inputs  (%x as %a: !mo.tensor<[8, 128], f32>)
      outputs (%s: !mo.tensor<[8, 1], f32>, %h: !mo.tensor<[8, 128], f32>)
      row     (%row: !map.index<2>) -> (!mo.tensor<[8, 1], f32>, !mo.tensor<[8, 128], f32>) {
    %acc = map.iter.reduce @builtin_kernels.monoids.ReduceSum
        index (%i: !map.index<2>) -> f32 {
      %av = map.load %a[%i] : !mo.tensor<[8, 128], f32>
      map.yield %av : f32
    }
    map.store %s[%row] = %acc : !mo.tensor<[8, 1], f32>
    map.iter.map index (%j: !map.index<2>) {
      %xv = map.load %a[%j] : !mo.tensor<[8, 128], f32>
      %y = map.call.elementwise @builtin_kernels.elementwise.Mul(%j, %xv, %acc)
               : !map.index<2>, f32, f32 -> f32
      map.store %h[%j] = %y : !mo.tensor<[8, 128], f32>
    }
  }
  mo.output %r#0 : !mo.tensor<[8, 1], f32>
}

// An output the kernel reads back stays, though nothing outside reads it.
// CHECK-LABEL: mo.graph @keepsOutputReadBack
// CHECK:       map.iter.elementwise<[4]>
// CHECK-NEXT:  inputs ({{.*}})
// CHECK-NEXT:  outputs (%[[OUT:[^:]+]]: !mo.tensor<[4], f32>, %[[COPY:[^:]+]]: !mo.tensor<[4], f32>)
// CHECK:         map.store %[[OUT]]
// CHECK:         map.load %[[OUT]]
// CHECK:         map.store %[[COPY]]
mo.graph @keepsOutputReadBack(%x: !mo.tensor<[4], f32>) -> !mo.tensor<[4], f32> {
  %y:2 = map.iter.elementwise<[4]>
      inputs  (%x as %a: !mo.tensor<[4], f32>)
      outputs (%out: !mo.tensor<[4], f32>, %copy: !mo.tensor<[4], f32>)
      index   (%i: !map.index<1>) -> (!mo.tensor<[4], f32>, !mo.tensor<[4], f32>) {
    %av = map.load %a[%i] : !mo.tensor<[4], f32>
    map.store %out[%i] = %av : !mo.tensor<[4], f32>
    %back = map.load %out[%i] : !mo.tensor<[4], f32>
    map.store %copy[%i] = %back : !mo.tensor<[4], f32>
  }
  mo.output %y#1 : !mo.tensor<[4], f32>
}

// A kernel that writes a buffer keeps its chain and its buffer store, and
// loses the output nothing reads.
// CHECK-LABEL: mo.graph @keepsChain
// CHECK:       map.iter.elementwise<[4]>
// CHECK-NEXT:  inputs ({{.*}}, %[[BUF:[^:]+]]: !mo.buffer<[4], f32>)
// CHECK-NEXT:  outputs ()
// CHECK:         map.store %[[BUF]]
// CHECK-NOT:     map.store
// CHECK:       mo.output
mo.graph @keepsChain(%x: !mo.tensor<[4], f32>, %buf: !mo.buffer<[4], f32>) {
  %c = mo.chain.create()
  %y, %oc = map.iter.elementwise<[4]>
      inputs  (%x as %a: !mo.tensor<[4], f32>, %buf as %b: !mo.buffer<[4], f32>)
      outputs (%out: !mo.tensor<[4], f32>)
      index   (%i: !map.index<1>)
      chain   (%c)
      -> (!mo.tensor<[4], f32>, !mo.chain) {
    %av = map.load %a[%i] : !mo.tensor<[4], f32>
    map.store %b[%i] = %av : !mo.buffer<[4], f32>
    map.store %out[%i] = %av : !mo.tensor<[4], f32>
  } {hasWriteEffect = true}
  mo.output
}

}
