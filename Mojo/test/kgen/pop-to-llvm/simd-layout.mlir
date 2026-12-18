// RUN: kgen-opt -split-input-file %s -pass-pipeline='builtin.module(lower-kgen-to-llvm,llvm.func(lower-pop-to-llvm,canonicalize))' | FileCheck %s

module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {

// CHECK-LABEL: @struct_simd_i8
// CHECK-SAME: !llvm.struct<(vector<4xf32>, i8)>
kgen.func @struct_simd_i8(%arg0: !kgen.struct<(simd<4, f32>, i8)>) {
  hlcf.return
}

// CHECK-LABEL: @struct_i8_simd
// CHECK-SAME: !llvm.struct<(i8, vector<4xf32>)>
kgen.func @struct_i8_simd(%arg0: !kgen.struct<(i8, simd<4, f32>)>) {
  hlcf.return
}

// CHECK-LABEL: @struct_simd_union_i8
// CHECK-SAME: !llvm.struct<(struct<(vector<4xf32>)>, i8)>
kgen.func @struct_simd_union_i8(%arg0: !kgen.struct<(!pop.union<struct<()>, simd<4, f32>>, i8)>) {
  hlcf.return
}

// CHECK-LABEL: @load_store_simd
// CHECK: llvm.load %{{.*}} <alignment = 16> : !llvm.ptr -> vector<4xf32>
// CHECK: llvm.store %{{.*}}, %{{.*}} <alignment = 16> : vector<4xf32>, !llvm.ptr
kgen.func @load_store_simd(%src: !kgen.pointer<simd<4, f32>>, %dst: !kgen.pointer<simd<4, f32>>) {
  %0 = pop.load %src : !kgen.pointer<simd<4, f32>>
  pop.store %0, %dst : !kgen.pointer<simd<4, f32>>
  hlcf.return
}

}

// -----

// A data layout entry for 128-bit vectors sets their alignment to 8 bytes. KGEN
// aligns the vector to 16 bytes, so the struct has explicit padding before it.
module attributes {M.target_info = #M.target<triple="", arch="", features="", data_layout="e-v128:64:128", simd_bit_width=128>} {

// CHECK-LABEL: @struct_i32_simd_v128_entry
// CHECK-SAME: !llvm.struct<(i32, array<12 x i8>, vector<4xf32>)>
kgen.func @struct_i32_simd_v128_entry(%arg0: !kgen.struct<(i32, simd<4, f32>)>) {
  hlcf.return
}

// CHECK-LABEL: @load_store_simd_v128_entry
// CHECK: llvm.load %{{.*}} <alignment = 16> : !llvm.ptr -> vector<4xf32>
// CHECK: llvm.store %{{.*}}, %{{.*}} <alignment = 16> : vector<4xf32>, !llvm.ptr
kgen.func @load_store_simd_v128_entry(%src: !kgen.pointer<simd<4, f32>>, %dst: !kgen.pointer<simd<4, f32>>) {
  %0 = pop.load %src : !kgen.pointer<simd<4, f32>>
  pop.store %0, %dst : !kgen.pointer<simd<4, f32>>
  hlcf.return
}

}
