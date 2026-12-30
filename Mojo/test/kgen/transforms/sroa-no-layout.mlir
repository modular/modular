// Nothing supplies a data layout when the pass runs on a detached function:
// `compileIfNecessary` optimizes a `func.clone()` at -O0, and a clone has no
// module to carry the attribute. Decomposition must still happen there, since
// only comparing two types' widths needs a layout. No module attribute here
// supplies one.
//
// RUN: kgen-opt -sroa %s | FileCheck %s

// CHECK-LABEL: @no_layout_still_decomposes
// CHECK-COUNT-2: pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation 1 x struct
kgen.func @no_layout_still_decomposes() -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(index, index)>>
  %v = pop.load %g0 : !kgen.pointer<index>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  %w = pop.load %g1 : !kgen.pointer<index>
  hlcf.return %v : index
}

// A bitcast between two different types is the one rebind whose question --
// does the view still fit the element -- a layout answers, so without one the
// aggregate stays whole.
// CHECK-LABEL: @no_layout_keeps_a_retyped_field
// CHECK: pop.stack_allocation 1 x struct<(index, index)>
// CHECK-NOT: pop.stack_allocation 1 x
kgen.func @no_layout_keeps_a_retyped_field() -> !kgen.scalar<si32> {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(index, index)>>
  %b = pop.pointer.bitcast %g0 : !kgen.pointer<index> to !kgen.pointer<scalar<si32>>
  %v = pop.load %b : !kgen.pointer<scalar<si32>>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  %w = pop.load %g1 : !kgen.pointer<index>
  hlcf.return %v : !kgen.scalar<si32>
}
