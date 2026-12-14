// RUN: kgen-opt -sroa -split-input-file -allow-unregistered-dialect \
// RUN:   --mlir-very-unsafe-disable-verifier-on-parsing --verify-each=false %s \
// RUN:   | FileCheck %s

// SROA must not assume a store operand matches the pointer's element type.
// `replaceAllUsesWith` does not type-check, so a pass can leave the two
// disagreeing for a later pass to observe. IR of that shape does not parse
// normally, hence the unsafe flags.

// CHECK: sym_name = "sroa_mismatched_struct_store"
// CHECK: "pop.stack_allocation"() <{count = 1 : index}> : () -> !kgen.pointer<struct<(struct<()>, struct<()>)>>
// CHECK-NOT: kgen.struct.extract
// CHECK: "pop.store"
kgen.func @sroa_mismatched_struct_store() {
  %v = kgen.param.constant: struct<()> = <{  }>
  %a = pop.stack_allocation 1 x !kgen.struct<(struct<()>, struct<()>)>
  "pop.store"(%v, %a) <{isVolatile = false, ordering = #pop.atomic_ordering<not_atomic>}> : (!kgen.struct<()>, !kgen.pointer<struct<(struct<()>, struct<()>)>>) -> ()
  hlcf.return
}

// -----

// CHECK: sym_name = "sroa_mismatched_array_store"
// CHECK: "pop.stack_allocation"() <{count = 1 : index}> : () -> !kgen.pointer<array<2, index>>
// CHECK-NOT: pop.array.get
// CHECK: "pop.store"
kgen.func @sroa_mismatched_array_store() {
  %v = kgen.param.constant: struct<()> = <{  }>
  %a = pop.stack_allocation 1 x !pop.array<2, index>
  "pop.store"(%v, %a) <{isVolatile = false, ordering = #pop.atomic_ordering<not_atomic>}> : (!kgen.struct<()>, !kgen.pointer<array<2, index>>) -> ()
  hlcf.return
}

// -----

// The same disagreement reached through a pointer SROA would rebind. An
// access names as many bytes as its own value's type, so one wider than the
// element runs past the one-element allocation the pointer is rebound onto
// and the stack stays whole.

// CHECK: sym_name = "sroa_widening_store_through_offset"
// CHECK: "pop.stack_allocation"() <{count = 2 : index}> : () -> !kgen.pointer<si32>
// CHECK-NOT: <{count = 1 : index}>
kgen.func @sroa_widening_store_through_offset() {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %v = kgen.param.constant: simd<4, si32> = <0>
  %a = pop.stack_allocation 2 x si32
  %g = pop.offset %a[%c0] : !kgen.pointer<si32>
  "pop.store"(%v, %g) <{isVolatile = false, ordering = #pop.atomic_ordering<not_atomic>}> : (!kgen.simd<4, si32>, !kgen.pointer<si32>) -> ()
  hlcf.return
}

// -----

// The same disagreement on the slot itself. An access there names the first
// element, which decomposition gives an allocation holding nothing else, so
// one wider than the element runs past it and the stack stays whole.

// CHECK: sym_name = "sroa_widening_store_on_the_slot"
// CHECK: "pop.stack_allocation"() <{count = 2 : index}> : () -> !kgen.pointer<si32>
// CHECK-NOT: <{count = 1 : index}>
kgen.func @sroa_widening_store_on_the_slot() {
  %v = kgen.param.constant: simd<4, si32> = <0>
  %a = pop.stack_allocation 2 x si32
  "pop.store"(%v, %a) <{isVolatile = false, ordering = #pop.atomic_ordering<not_atomic>}> : (!kgen.simd<4, si32>, !kgen.pointer<si32>) -> ()
  hlcf.return
}

// -----

// CHECK: sym_name = "sroa_widening_load_on_the_slot"
// CHECK: "pop.stack_allocation"() <{count = 2 : index}> : () -> !kgen.pointer<si32>
// CHECK-NOT: <{count = 1 : index}>
kgen.func @sroa_widening_load_on_the_slot() -> !kgen.simd<4, si32> {
  %a = pop.stack_allocation 2 x si32
  %v = "pop.load"(%a) <{isVolatile = false, ordering = #pop.atomic_ordering<not_atomic>}> : (!kgen.pointer<si32>) -> !kgen.simd<4, si32>
  hlcf.return %v : !kgen.simd<4, si32>
}

// -----

// CHECK: sym_name = "sroa_widening_load_through_offset"
// CHECK: "pop.stack_allocation"() <{count = 2 : index}> : () -> !kgen.pointer<si32>
// CHECK-NOT: <{count = 1 : index}>
kgen.func @sroa_widening_load_through_offset() -> !kgen.simd<4, si32> {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %a = pop.stack_allocation 2 x si32
  %g = pop.offset %a[%c0] : !kgen.pointer<si32>
  %v = "pop.load"(%g) <{isVolatile = false, ordering = #pop.atomic_ordering<not_atomic>}> : (!kgen.pointer<si32>) -> !kgen.simd<4, si32>
  hlcf.return %v : !kgen.simd<4, si32>
}
