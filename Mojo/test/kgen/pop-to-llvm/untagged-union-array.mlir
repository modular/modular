// Check union elements in SSA array create, repeat, get and replace operations.
// An element has the union's own LLVM type, which fills its 64 bytes.
// RUN: kgen-opt %s -pass-pipeline='builtin.module(kgen-verifier,lower-kgen-to-llvm,lower-global-pop-to-llvm,llvm.func(lower-pop-to-llvm,lower-control-flow,reconcile-unrealized-casts))' | kgen-translate -mlir-to-llvmir | FileCheck %s

// CHECK-LABEL: define internal { <4 x i64>, i64, [3 x i64] } @array_ssa(
// CHECK-SAME: { <4 x i64>, i64, [3 x i64] } %[[X:.*]], { <4 x i64>, i64, [3 x i64] } %[[Y:.*]])
// CHECK: %[[A0:.*]] = insertvalue [2 x { <4 x i64>, i64, [3 x i64] }] undef, { <4 x i64>, i64, [3 x i64] } %[[X]], 0
// CHECK-NEXT: %[[A:.*]] = insertvalue [2 x { <4 x i64>, i64, [3 x i64] }] %[[A0]], { <4 x i64>, i64, [3 x i64] } %[[Y]], 1
// CHECK-NEXT: %[[B0:.*]] = insertvalue [2 x { <4 x i64>, i64, [3 x i64] }] undef, { <4 x i64>, i64, [3 x i64] } %[[Y]], 0
// CHECK-NEXT: %[[B:.*]] = insertvalue [2 x { <4 x i64>, i64, [3 x i64] }] %[[B0]], { <4 x i64>, i64, [3 x i64] } %[[Y]], 1
// CHECK-NEXT: %[[C:.*]] = extractvalue [2 x { <4 x i64>, i64, [3 x i64] }] %[[A]], 1
// CHECK-NEXT: %[[D:.*]] = insertvalue [2 x { <4 x i64>, i64, [3 x i64] }] %[[B]], { <4 x i64>, i64, [3 x i64] } %[[C]], 0
// CHECK-NEXT: %[[E:.*]] = extractvalue [2 x { <4 x i64>, i64, [3 x i64] }] %[[D]], 0
// CHECK-NEXT: ret { <4 x i64>, i64, [3 x i64] } %[[E]]

module attributes {M.target_info = #M.target<triple="arm64-apple-darwin25.6.0", arch="", features="", data_layout="e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32", simd_bit_width=128>} {
kgen.func @array_ssa(%x: !kgen.untagged_union<simd<4, si64>, struct<(i64, i64, i64, i64, i64)>>, %y: !kgen.untagged_union<simd<4, si64>, struct<(i64, i64, i64, i64, i64)>>) -> !kgen.untagged_union<simd<4, si64>, struct<(i64, i64, i64, i64, i64)>> {
 %a = pop.array.create [%x, %y] : !pop.array<2, !kgen.untagged_union<simd<4, si64>, struct<(i64, i64, i64, i64, i64)>>>
 %b = pop.array.repeat [%y] : !pop.array<2, !kgen.untagged_union<simd<4, si64>, struct<(i64, i64, i64, i64, i64)>>>
 %c = pop.array.get %a[1] : !pop.array<2, !kgen.untagged_union<simd<4, si64>, struct<(i64, i64, i64, i64, i64)>>>
 %d = pop.array.replace %c, %b[0] : !pop.array<2, !kgen.untagged_union<simd<4, si64>, struct<(i64, i64, i64, i64, i64)>>>
 %e = pop.array.get %d[0] : !pop.array<2, !kgen.untagged_union<simd<4, si64>, struct<(i64, i64, i64, i64, i64)>>>
 hlcf.return %e : !kgen.untagged_union<simd<4, si64>, struct<(i64, i64, i64, i64, i64)>>
}
}
