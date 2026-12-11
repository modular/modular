// RUN: kgen-opt %s -lower-lit -allow-unregistered-dialect | FileCheck %s

//===----------------------------------------------------------------------===//
// Struct index chains
//===----------------------------------------------------------------------===//
// A nested field access reaches its element with one kgen.struct.gep when
// every level the parent walks is a concrete struct. The parent is left for
// DCE rather than erased here.

lit.struct.decl @Inner {
  lit.struct.field a : si32
  lit.struct.field b : ui32
}

lit.struct.decl @Outer {
  lit.struct.field first : si32
  lit.struct.field inner : !lit.struct<@Inner>
}

// CHECK-LABEL: kgen.generator @nested_fields
// CHECK: kgen.struct.gep %arg0[1][0] : <struct<(si32, struct<(si32, ui32) memoryOnly>) memoryOnly>>
lit.fn @nested_fields<l: !lit.origin<true>>
    (%ptr: !lit.ref<@Outer, mut l>) -> si32 {
  %0 = lit.ref.struct.ger %ptr[inner] : <@Outer, mut l> -> !lit.struct<@Inner>
  %1 = lit.ref.struct.ger %0[a] : <@Inner, mut l->inner> -> si32
  %v = lit.ref.load %1 : !lit.ref<si32, mut l->inner->a>
  hlcf.return %v : si32
}

// A parametric index extends a concrete parent's chain.
// CHECK-LABEL: kgen.generator @field_then_index
// CHECK: kgen.struct.gep %arg0[1][I] : <struct<(si32, struct<(si32, ui32) memoryOnly>) memoryOnly>> -> <si32>
lit.fn @field_then_index<l: !lit.origin<true>, I: index>
    (%ptr: !lit.ref<@Outer, mut l>) -> si32 {
  %0 = lit.ref.struct.ger %ptr[inner] : <@Outer, mut l> -> !lit.struct<@Inner>
  %1 = lit.ref.struct.ger %0[idx I] : <@Inner, mut l->inner> -> <si32, mut l->inner>
  %v = lit.ref.load %1 : !lit.ref<si32, mut l->inner>
  hlcf.return %v : si32
}

// A parent reaching a type elaboration has yet to resolve may specialize to
// something with no field to walk into, so the child starts a new gep.
// CHECK-LABEL: kgen.generator @index_then_field
// CHECK: %[[PARENT:.*]] = kgen.struct.gep %arg0[I] : <struct<(si32, struct<(si32, ui32) memoryOnly>) memoryOnly>> -> <struct<(si32, ui32) memoryOnly>>
// CHECK: kgen.struct.gep %[[PARENT]][0] : <struct<(si32, ui32) memoryOnly>>
lit.fn @index_then_field<l: !lit.origin<true>, I: index>
    (%ptr: !lit.ref<@Outer, mut l>) -> si32 {
  %0 = lit.ref.struct.ger %ptr[idx I] : <@Outer, mut l> -> <!lit.struct<@Inner>, mut l>
  %1 = lit.ref.struct.ger %0[a] : <@Inner, mut l> -> si32
  %v = lit.ref.load %1 : !lit.ref<si32, mut l->a>
  hlcf.return %v : si32
}
