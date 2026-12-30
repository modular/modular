// RUN: mo-opt %s --canonicalize | FileCheck %s

!DType = !lit.struct<@std::@builtin::@dtype::@DType>
!SIMDLength = !lit.struct<@std::@builtin::@simd_length::@SIMDLength>
#SIMD = #lit<symbol@std::@builtin::@simd::@SIMD>
!Int = !lit.struct<#SIMD <:!DType {:dtype index}, :!SIMDLength {1}>>

module {

mogg.kernel.decl @builtin_kernels.monoids.ReduceSum registration = "mo.reduce.add" reduction = <<"dtype": !DType, "W": !Int>, "W", [#mogg.kernel_reduction_output<"acc", #kgen.param.decl.ref<"dtype"> : !DType>]> struct_params = [#kgen<param.decl dtype : !DType>, #kgen<param.decl W : !Int>] is_user_defined = false

// A rebind of an elementwise kernel's result moves to the kernel's inputs, and
// the kernel computes the rebound shape, body included.
// CHECK-LABEL: mo.graph @rebinds_inputs
// CHECK-SAME:  (%[[X:[^:]+]]: !mo.tensor<[B, 4], f32>
// CHECK:       %[[R:.*]] = mo.rebind(%[[X]]) : !mo.tensor<[B, 4], f32> -> !mo.tensor<[C, 4], f32>
// CHECK:       %[[Y:.*]] = map.iter.elementwise<[C, 4]>
// CHECK-NEXT:  inputs (%[[R]]: !mo.tensor<[C, 4], f32>)
// CHECK-NEXT:  outputs (%{{.*}}: !mo.tensor<[C, 4], f32>)
// CHECK:         map.load %[[R]][%{{.*}}] : !mo.tensor<[C, 4], f32>
// CHECK:         map.store %{{.*}} : !mo.tensor<[C, 4], f32>
// CHECK-NOT:   mo.rebind
// CHECK:       map.iter.elementwise<[C, 4]>
// CHECK-NEXT:  inputs (%[[Y]]: !mo.tensor<[C, 4], f32>
mo.graph @rebinds_inputs<B, C>(
  %x: !mo.tensor<[B, 4], f32>,
  %c: !mo.tensor<[C, 4], f32>
) -> !mo.tensor<[C, 4], f32> {
  %y = map.iter.elementwise<[B, 4]>
      inputs  (%x as %a0: !mo.tensor<[B, 4], f32>)
      outputs (%out: !mo.tensor<[B, 4], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[B, 4], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[B, 4], f32>
    map.store %out[%i] = %v : !mo.tensor<[B, 4], f32>
  }
  %r = mo.rebind(%y) : !mo.tensor<[B, 4], f32> -> !mo.tensor<[C, 4], f32>
  %z = map.iter.elementwise<[C, 4]>
      inputs  (%r as %a0: !mo.tensor<[C, 4], f32>,
               %c as %a1: !mo.tensor<[C, 4], f32>)
      outputs (%out: !mo.tensor<[C, 4], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[C, 4], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[C, 4], f32>
    map.store %out[%i] = %v : !mo.tensor<[C, 4], f32>
  }
  mo.output %z : !mo.tensor<[C, 4], f32>
}

// Only an input whose type names a renamed dim gets a rebind.
// CHECK-LABEL: mo.graph @rebinds_only_renamed_inputs
// CHECK-SAME:  (%[[X:[^:]+]]: !mo.tensor<[B, 4], f32>, %[[W:[^:]+]]: !mo.tensor<[D, 4], f32>
// CHECK:       %[[R:.*]] = mo.rebind(%[[X]])
// CHECK-NOT:   mo.rebind
// CHECK:       map.iter.elementwise<[C, 4]>
// CHECK-NEXT:  inputs (%[[R]]: !mo.tensor<[C, 4], f32>, %[[W]]: !mo.tensor<[D, 4], f32>)
mo.graph @rebinds_only_renamed_inputs<B, C, D>(
  %x: !mo.tensor<[B, 4], f32>,
  %w: !mo.tensor<[D, 4], f32>,
  %c: !mo.tensor<[C, 4], f32>
) -> !mo.tensor<[C, 4], f32> {
  %y = map.iter.elementwise<[B, 4]>
      inputs  (%x as %a0: !mo.tensor<[B, 4], f32>,
               %w as %a1: !mo.tensor<[D, 4], f32>)
      outputs (%out: !mo.tensor<[B, 4], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[B, 4], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[B, 4], f32>
    map.store %out[%i] = %v : !mo.tensor<[B, 4], f32>
  }
  %r = mo.rebind(%y) : !mo.tensor<[B, 4], f32> -> !mo.tensor<[C, 4], f32>
  %z = map.iter.elementwise<[C, 4]>
      inputs  (%r as %a0: !mo.tensor<[C, 4], f32>,
               %c as %a1: !mo.tensor<[C, 4], f32>)
      outputs (%out: !mo.tensor<[C, 4], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[C, 4], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[C, 4], f32>
    map.store %out[%i] = %v : !mo.tensor<[C, 4], f32>
  }
  mo.output %z : !mo.tensor<[C, 4], f32>
}

// The rebind moves up a chain of elementwise kernels to the graph input.
// CHECK-LABEL: mo.graph @rebinds_through_chain
// CHECK-SAME:  (%[[X:[^:]+]]: !mo.tensor<[B, 4], f32>
// CHECK:       %[[R:.*]] = mo.rebind(%[[X]]) : !mo.tensor<[B, 4], f32> -> !mo.tensor<[C, 4], f32>
// CHECK-NOT:   mo.rebind
// CHECK:       map.iter.elementwise<[C, 4]>
// CHECK-NEXT:  inputs (%[[R]]: !mo.tensor<[C, 4], f32>)
// CHECK:       map.iter.elementwise<[C, 4]>
// CHECK:       map.iter.elementwise<[C, 4]>
mo.graph @rebinds_through_chain<B, C>(
  %x: !mo.tensor<[B, 4], f32>,
  %c: !mo.tensor<[C, 4], f32>
) -> !mo.tensor<[C, 4], f32> {
  %p = map.iter.elementwise<[B, 4]>
      inputs  (%x as %a0: !mo.tensor<[B, 4], f32>)
      outputs (%out: !mo.tensor<[B, 4], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[B, 4], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[B, 4], f32>
    map.store %out[%i] = %v : !mo.tensor<[B, 4], f32>
  }
  %y = map.iter.elementwise<[B, 4]>
      inputs  (%p as %a0: !mo.tensor<[B, 4], f32>)
      outputs (%out: !mo.tensor<[B, 4], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[B, 4], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[B, 4], f32>
    map.store %out[%i] = %v : !mo.tensor<[B, 4], f32>
  }
  %r = mo.rebind(%y) : !mo.tensor<[B, 4], f32> -> !mo.tensor<[C, 4], f32>
  %z = map.iter.elementwise<[C, 4]>
      inputs  (%r as %a0: !mo.tensor<[C, 4], f32>,
               %c as %a1: !mo.tensor<[C, 4], f32>)
      outputs (%out: !mo.tensor<[C, 4], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[C, 4], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[C, 4], f32>
    map.store %out[%i] = %v : !mo.tensor<[C, 4], f32>
  }
  mo.output %z : !mo.tensor<[C, 4], f32>
}

// A rebind that feeds no kernel stays, as moving it fuses nothing.
// CHECK-LABEL: mo.graph @keeps_rebind_feeding_output
// CHECK:       map.iter.elementwise<[B, 4]>
// CHECK:       mo.rebind
mo.graph @keeps_rebind_feeding_output<B, C>(
  %x: !mo.tensor<[B, 4], f32>,
  %c: !mo.tensor<[C, 4], f32>
) -> !mo.tensor<[C, 4], f32> {
  %y = map.iter.elementwise<[B, 4]>
      inputs  (%x as %a0: !mo.tensor<[B, 4], f32>)
      outputs (%out: !mo.tensor<[B, 4], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[B, 4], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[B, 4], f32>
    map.store %out[%i] = %v : !mo.tensor<[B, 4], f32>
  }
  %r = mo.rebind(%y) : !mo.tensor<[B, 4], f32> -> !mo.tensor<[C, 4], f32>
  mo.output %r : !mo.tensor<[C, 4], f32>
}

// A rebind stays when moving it would leave a rebind on a kernel's result,
// here a kernel with two users: the rebind would block fusing that kernel.
// CHECK-LABEL: mo.graph @keeps_rebind_below_shared_kernel
// CHECK:       map.iter.elementwise<[B, 4]>
// CHECK:       map.iter.elementwise<[B, 4]>
// CHECK:       mo.rebind
mo.graph @keeps_rebind_below_shared_kernel<B, C>(
  %x: !mo.tensor<[B, 4], f32>,
  %c: !mo.tensor<[C, 4], f32>
) -> (!mo.tensor<[C, 4], f32>, !mo.tensor<[B, 4], f32>) {
  %p = map.iter.elementwise<[B, 4]>
      inputs  (%x as %a0: !mo.tensor<[B, 4], f32>)
      outputs (%out: !mo.tensor<[B, 4], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[B, 4], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[B, 4], f32>
    map.store %out[%i] = %v : !mo.tensor<[B, 4], f32>
  }
  %y = map.iter.elementwise<[B, 4]>
      inputs  (%p as %a0: !mo.tensor<[B, 4], f32>)
      outputs (%out: !mo.tensor<[B, 4], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[B, 4], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[B, 4], f32>
    map.store %out[%i] = %v : !mo.tensor<[B, 4], f32>
  }
  %r = mo.rebind(%y) : !mo.tensor<[B, 4], f32> -> !mo.tensor<[C, 4], f32>
  %z = map.iter.elementwise<[C, 4]>
      inputs  (%r as %a0: !mo.tensor<[C, 4], f32>,
               %c as %a1: !mo.tensor<[C, 4], f32>)
      outputs (%out: !mo.tensor<[C, 4], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[C, 4], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[C, 4], f32>
    map.store %out[%i] = %v : !mo.tensor<[C, 4], f32>
  }
  mo.output %z, %p : !mo.tensor<[C, 4], f32>, !mo.tensor<[B, 4], f32>
}

// A rebind stays when moving it would leave a rebind on a rowwise kernel's
// result.
// CHECK-LABEL: mo.graph @keeps_rebind_below_rowwise_kernel
// CHECK:       map.iter.rowwise<[B, 128], axis = 1>
// CHECK:       map.iter.elementwise<[B, 1]>
// CHECK:       mo.rebind
mo.graph @keeps_rebind_below_rowwise_kernel<B, C>(
  %x: !mo.tensor<[B, 128], f32>,
  %c: !mo.tensor<[C, 1], f32>
) -> !mo.tensor<[C, 1], f32> {
  %s = map.iter.rowwise<[B, 128], axis = 1>
      inputs  (%x as %a: !mo.tensor<[B, 128], f32>)
      outputs (%out: !mo.tensor<[B, 1], f32>)
      row     (%row: !map.index<2>) -> !mo.tensor<[B, 1], f32> {
    %acc = map.iter.reduce @builtin_kernels.monoids.ReduceSum
        index (%i: !map.index<2>) -> f32 {
      %v = map.load %a[%i] : !mo.tensor<[B, 128], f32>
      map.yield %v : f32
    }
    map.store %out[%row] = %acc : !mo.tensor<[B, 1], f32>
  }
  %y = map.iter.elementwise<[B, 1]>
      inputs  (%s as %a0: !mo.tensor<[B, 1], f32>)
      outputs (%out: !mo.tensor<[B, 1], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[B, 1], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[B, 1], f32>
    map.store %out[%i] = %v : !mo.tensor<[B, 1], f32>
  }
  %r = mo.rebind(%y) : !mo.tensor<[B, 1], f32> -> !mo.tensor<[C, 1], f32>
  %z = map.iter.elementwise<[C, 1]>
      inputs  (%r as %a0: !mo.tensor<[C, 1], f32>,
               %c as %a1: !mo.tensor<[C, 1], f32>)
      outputs (%out: !mo.tensor<[C, 1], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[C, 1], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[C, 1], f32>
    map.store %out[%i] = %v : !mo.tensor<[C, 1], f32>
  }
  mo.output %z : !mo.tensor<[C, 1], f32>
}

// A kernel whose result has another user stays, as moving the rebind would
// change that user's type.
// CHECK-LABEL: mo.graph @keeps_shared_result
// CHECK:       map.iter.elementwise<[B, 4]>
// CHECK:       mo.rebind
mo.graph @keeps_shared_result<B, C>(
  %x: !mo.tensor<[B, 4], f32>,
  %c: !mo.tensor<[C, 4], f32>
) -> (!mo.tensor<[C, 4], f32>, !mo.tensor<[B, 4], f32>) {
  %y = map.iter.elementwise<[B, 4]>
      inputs  (%x as %a0: !mo.tensor<[B, 4], f32>)
      outputs (%out: !mo.tensor<[B, 4], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[B, 4], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[B, 4], f32>
    map.store %out[%i] = %v : !mo.tensor<[B, 4], f32>
  }
  %r = mo.rebind(%y) : !mo.tensor<[B, 4], f32> -> !mo.tensor<[C, 4], f32>
  %z = map.iter.elementwise<[C, 4]>
      inputs  (%r as %a0: !mo.tensor<[C, 4], f32>,
               %c as %a1: !mo.tensor<[C, 4], f32>)
      outputs (%out: !mo.tensor<[C, 4], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[C, 4], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[C, 4], f32>
    map.store %out[%i] = %v : !mo.tensor<[C, 4], f32>
  }
  mo.output %z, %y : !mo.tensor<[C, 4], f32>, !mo.tensor<[B, 4], f32>
}

// A rebind that maps one dim to two names stays.
// CHECK-LABEL: mo.graph @keeps_conflicting_rename
// CHECK:       map.iter.elementwise<[B, B]>
// CHECK:       mo.rebind
mo.graph @keeps_conflicting_rename<B, C, D>(
  %x: !mo.tensor<[B, B], f32>,
  %c: !mo.tensor<[C, D], f32>
) -> !mo.tensor<[C, D], f32> {
  %y = map.iter.elementwise<[B, B]>
      inputs  (%x as %a0: !mo.tensor<[B, B], f32>)
      outputs (%out: !mo.tensor<[B, B], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[B, B], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[B, B], f32>
    map.store %out[%i] = %v : !mo.tensor<[B, B], f32>
  }
  %r = mo.rebind(%y) : !mo.tensor<[B, B], f32> -> !mo.tensor<[C, D], f32>
  %z = map.iter.elementwise<[C, D]>
      inputs  (%r as %a0: !mo.tensor<[C, D], f32>,
               %c as %a1: !mo.tensor<[C, D], f32>)
      outputs (%out: !mo.tensor<[C, D], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[C, D], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[C, D], f32>
    map.store %out[%i] = %v : !mo.tensor<[C, D], f32>
  }
  mo.output %z : !mo.tensor<[C, D], f32>
}

// A rebind to a static dim stays.
// CHECK-LABEL: mo.graph @keeps_rebind_to_static_dim
// CHECK:       map.iter.elementwise<[B, 4]>
// CHECK:       mo.rebind
mo.graph @keeps_rebind_to_static_dim<B>(
  %x: !mo.tensor<[B, 4], f32>,
  %c: !mo.tensor<[8, 4], f32>
) -> !mo.tensor<[8, 4], f32> {
  %y = map.iter.elementwise<[B, 4]>
      inputs  (%x as %a0: !mo.tensor<[B, 4], f32>)
      outputs (%out: !mo.tensor<[B, 4], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[B, 4], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[B, 4], f32>
    map.store %out[%i] = %v : !mo.tensor<[B, 4], f32>
  }
  %r = mo.rebind(%y) : !mo.tensor<[B, 4], f32> -> !mo.tensor<[8, 4], f32>
  %z = map.iter.elementwise<[8, 4]>
      inputs  (%r as %a0: !mo.tensor<[8, 4], f32>,
               %c as %a1: !mo.tensor<[8, 4], f32>)
      outputs (%out: !mo.tensor<[8, 4], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[8, 4], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[8, 4], f32>
    map.store %out[%i] = %v : !mo.tensor<[8, 4], f32>
  }
  mo.output %z : !mo.tensor<[8, 4], f32>
}

// A rebind from an expression dim stays: renaming it in place would break the
// relation a concat checks between its shapes.
// CHECK-LABEL: mo.graph @keeps_rebind_from_expression
// CHECK:       map.iter.elementwise<[add(B, D), 4]>
// CHECK:       mo.rebind
mo.graph @keeps_rebind_from_expression<B, C, D>(
  %b: !mo.tensor<[B, 4], f32>,
  %c: !mo.tensor<[C, 4], f32>,
  %d: !mo.tensor<[D, 4], f32>
) -> !mo.tensor<[C, 4], f32> {
  %x = mo.rebind(%b) : !mo.tensor<[B, 4], f32> -> !mo.tensor<[add(B, D), 4], f32>
  %y = map.iter.elementwise<[add(B, D), 4]>
      inputs  (%x as %a0: !mo.tensor<[add(B, D), 4], f32>)
      outputs (%out: !mo.tensor<[add(B, D), 4], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[add(B, D), 4], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[add(B, D), 4], f32>
    map.store %out[%i] = %v : !mo.tensor<[add(B, D), 4], f32>
  }
  %r = mo.rebind(%y) : !mo.tensor<[add(B, D), 4], f32> -> !mo.tensor<[C, 4], f32>
  %z = map.iter.elementwise<[C, 4]>
      inputs  (%r as %a0: !mo.tensor<[C, 4], f32>,
               %c as %a1: !mo.tensor<[C, 4], f32>)
      outputs (%out: !mo.tensor<[C, 4], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[C, 4], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[C, 4], f32>
    map.store %out[%i] = %v : !mo.tensor<[C, 4], f32>
  }
  mo.output %z : !mo.tensor<[C, 4], f32>
}

// A rebind that changes more than the shape, here the layout, stays.
// CHECK-LABEL: mo.graph @keeps_rebind_changing_layout
// CHECK:       map.iter.elementwise<[B, 4]>
// CHECK:       mo.rebind
mo.graph @keeps_rebind_changing_layout<B, C>(
  %x: !mo.tensor<[B, 4], f32>,
  %c: !mo.tensor<[C, 4], f32, {layout = #mo.layout<NK>}>
) -> !mo.tensor<[C, 4], f32> {
  %y = map.iter.elementwise<[B, 4]>
      inputs  (%x as %a0: !mo.tensor<[B, 4], f32>)
      outputs (%out: !mo.tensor<[B, 4], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[B, 4], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[B, 4], f32>
    map.store %out[%i] = %v : !mo.tensor<[B, 4], f32>
  }
  %r = mo.rebind(%y) : !mo.tensor<[B, 4], f32> -> !mo.tensor<[C, 4], f32, {layout = #mo.layout<NK>}>
  %z = map.iter.elementwise<[C, 4]>
      inputs  (%r as %a0: !mo.tensor<[C, 4], f32, {layout = #mo.layout<NK>}>,
               %c as %a1: !mo.tensor<[C, 4], f32, {layout = #mo.layout<NK>}>)
      outputs (%out: !mo.tensor<[C, 4], f32>)
      index   (%i: !map.index<2>)
      -> !mo.tensor<[C, 4], f32>
  {
    %v = map.load %a0[%i] : !mo.tensor<[C, 4], f32, {layout = #mo.layout<NK>}>
    map.store %out[%i] = %v : !mo.tensor<[C, 4], f32>
  }
  mo.output %z : !mo.tensor<[C, 4], f32>
}

}
