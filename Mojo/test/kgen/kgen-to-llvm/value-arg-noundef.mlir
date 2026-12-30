// RUN: kgen-opt %s -lower-kgen-to-llvm | kgen-translate -mlir-to-llvmir | FileCheck %s
//
// An argument passed by value gets noundef only if each bit of its LLVM value
// is defined. Union storage has undefined bits outside the active member. The
// padding fields that the struct conversion adds are never written. LLVM's
// own padding between struct fields is not part of the value.

module attributes {M.target_info = #M.target<triple="", arch="", features="", data_layout="e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {

// CHECK-LABEL: @scalar(i64 noundef %0)
kgen.func @scalar(%arg0: !kgen.scalar<si64> owned) {
  hlcf.return
}

// CHECK-LABEL: @struct_llvm_padding({ i32, i64 } noundef %0)
kgen.func @struct_llvm_padding(%arg0: !kgen.struct<(scalar<si32>, scalar<si64>)> imm) {
  hlcf.return
}

// CHECK-LABEL: @array([2 x i64] noundef %0)
kgen.func @array(%arg0: !pop.array<2, scalar<si64>> owned) {
  hlcf.return
}

// CHECK-LABEL: @struct_align_padding({ i32, [4 x i8] } %0)
kgen.func @struct_align_padding(%arg0: !kgen.struct<(i32) align(8)> owned) {
  hlcf.return
}

// CHECK-LABEL: @nested_align_padding({ i64, { i32, [4 x i8] } } %0)
kgen.func @nested_align_padding(%arg0: !kgen.struct<(i64, !kgen.struct<(i32) align(8)>)> owned) {
  hlcf.return
}

// CHECK-LABEL: @union({ i64 } %0)
kgen.func @union(%arg0: !pop.union<scalar<f64>, scalar<si32>> owned) {
  hlcf.return
}

// This is the struct that a `!kgen.variant` lowers to.
// CHECK-LABEL: @struct_with_union({ { i64 }, i8 } %0)
kgen.func @struct_with_union(%arg0: !kgen.struct<(!pop.union<scalar<si64>, struct<()>>, scalar<ui8>)> imm) {
  hlcf.return
}

// CHECK-LABEL: @array_of_unions([1 x { i64 }] %0)
kgen.func @array_of_unions(%arg0: !pop.array<1, !pop.union<scalar<si64>>> owned) {
  hlcf.return
}

// CHECK-LABEL: @untagged_union({ i64 } %0)
kgen.func @untagged_union(%arg0: !kgen.untagged_union<i8, i64> owned) {
  hlcf.return
}

}
