// Decomposition hands each element its own allocation, so the properties the
// aggregate allocation carried have to travel with them -- or, where they
// cannot, stop the decomposition.
//
// RUN: kgen-opt -sroa -allow-unregistered-dialect %s | FileCheck %s

module attributes {M.target_info = #M.target<triple = "x86_64-unknown-linux-gnu", arch = "", features = "", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width = 128>} {

// A scalar allocation in the default address space names different memory
// from the one it replaces.
// CHECK-LABEL: @struct_keeps_address_space
// CHECK-COUNT-2: pop.stack_allocation 1 x index address_space 5
// CHECK-NOT: pop.stack_allocation
kgen.func @struct_keeps_address_space(%v: !kgen.struct<(index, index)>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)> address_space 5
  pop.store %v, %a : !kgen.pointer<struct<(index, index)>, 5>
  %g = kgen.struct.gep %a[1] : <struct<(index, index)>, 5>
  %l = pop.load %g : !kgen.pointer<index, 5>
  hlcf.return %l : index
}

// CHECK-LABEL: @array_keeps_address_space
// CHECK-COUNT-2: pop.stack_allocation 1 x index address_space 5
// CHECK-NOT: pop.stack_allocation
kgen.func @array_keeps_address_space(%v: !pop.array<2, index>) -> index {
  %c1 = kgen.param.constant: scalar<index> = <1>
  %a = pop.stack_allocation 1 x !pop.array<2, index> address_space 5
  pop.store %v, %a : !kgen.pointer<array<2, index>, 5>
  %g = pop.array.gep %a[%c1] : <array<2, index>, 5>
  %l = pop.load %g : !kgen.pointer<index, 5>
  hlcf.return %l : index
}

// A volatile access names the whole aggregate once, which one access per
// element is not.
// CHECK-LABEL: @volatile_store_keeps_struct
// CHECK: pop.stack_allocation 1 x struct<(index, index)>
// CHECK: pop.store volatile
kgen.func @volatile_store_keeps_struct(%v: !kgen.struct<(index, index)>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  pop.store volatile %v, %a : !kgen.pointer<struct<(index, index)>>
  %g = kgen.struct.gep %a[1] : <struct<(index, index)>>
  %l = pop.load %g : !kgen.pointer<index>
  hlcf.return %l : index
}

// CHECK-LABEL: @volatile_load_keeps_array
// CHECK: pop.stack_allocation 1 x array<2, index>
// CHECK: pop.load volatile
kgen.func @volatile_load_keeps_array(%v: !pop.array<2, index>) -> !pop.array<2, index> {
  %c1 = kgen.param.constant: scalar<index> = <1>
  %a = pop.stack_allocation 1 x !pop.array<2, index>
  pop.store %v, %a : !kgen.pointer<array<2, index>>
  %g = pop.array.gep %a[%c1] : <array<2, index>>
  %w = pop.load %g : !kgen.pointer<index>
  %l = pop.load volatile %a : !kgen.pointer<array<2, index>>
  hlcf.return %l : !pop.array<2, index>
}

// The same holds for the stack of N the replacer treats as the aggregate.
// CHECK-LABEL: @volatile_store_keeps_stack
// CHECK: pop.stack_allocation 2 x index
// CHECK-NOT: pop.stack_allocation
kgen.func @volatile_store_keeps_stack(%v: index) -> index {
  %c1 = kgen.param.constant: scalar<index> = <1>
  %a = pop.stack_allocation 2 x index
  pop.store volatile %v, %a : !kgen.pointer<index>
  %o = pop.offset %a[%c1] : !kgen.pointer<index>
  %l = pop.load %o : !kgen.pointer<index>
  hlcf.return %l : index
}

// The control: nothing about this one is volatile, so it still decomposes.
// CHECK-LABEL: @plain_store_decomposes
// CHECK-COUNT-2: pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation
kgen.func @plain_store_decomposes(%v: !kgen.struct<(index, index)>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  pop.store %v, %a : !kgen.pointer<struct<(index, index)>>
  %g = kgen.struct.gep %a[1] : <struct<(index, index)>>
  %l = pop.load %g : !kgen.pointer<index>
  hlcf.return %l : index
}

}
