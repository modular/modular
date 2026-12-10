// RUN: kgen-opt -elaborate-generators="use-parametric-interpret=false" --kgen-print-inline-type-values %s | FileCheck %s
// RUN: kgen-opt -elaborate-generators="use-parametric-interpret=true" --kgen-print-inline-type-values %s | FileCheck %s

!padded = !kgen.struct<(si24, si8)>

// The si24 field stores three bytes and occupies four in the ABI layout.
kgen.generator @store_struct_load_field(%value: !padded) -> si8 {
  %storage = pop.stack_allocation 1 x !padded
  pop.store %value, %storage : !kgen.pointer<!padded>
  %field = kgen.struct.gep %storage[1] : <!padded>
  %result = pop.load %field : !kgen.pointer<si8>
  hlcf.return %result : si8
}

kgen.generator @store_field_load_struct(%initial: !padded, %value: si8) -> !padded {
  %storage = pop.stack_allocation 1 x !padded
  pop.store %initial, %storage : !kgen.pointer<!padded>
  %field = kgen.struct.gep %storage[1] : <!padded>
  pop.store %value, %field : !kgen.pointer<si8>
  %result = pop.load %storage : !kgen.pointer<!padded>
  hlcf.return %result : !padded
}

// CHECK-LABEL: kgen.func export @test
kgen.generator export @test() {
  // CHECK-NEXT: kgen.param.constant: si8 = <2>
  kgen.param.constant: si8 = <apply(:(!padded) -> si8 @store_struct_load_field, { 1, 2 })>
  // CHECK-NEXT: kgen.param.constant: {{.*}} = <{ 1, 2 }>
  kgen.param.constant: !padded = <apply(:(!padded, si8) -> !padded @store_field_load_struct, { 1, 3 }, 2)>
  hlcf.return
}
