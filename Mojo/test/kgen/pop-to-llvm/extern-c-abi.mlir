// RUN: kgen-opt -split-input-file -lower-global-pop-to-llvm %s | FileCheck %s

// C ABI lowering with an empty target triple, which selects DefaultCABIInfo.
// DefaultCABIInfo does not coerce arguments or results, so structs pass
// through unchanged.

// A struct argument stays one LLVM struct value. It is not split into its
// fields.
module attributes {M.target_info = #M.target<triple="", arch="", features="", data_layout="", simd_bit_width=128>} {

// CHECK-LABEL: @extern_c_struct
kgen.func @extern_c_struct() {
  %s = kgen.param.constant: struct<(scalar<si8>, scalar<si8>, scalar<si8>, scalar<si8>)> = <{ 0, 1, 2, 3 }>

  // CHECK: llvm.call @c_func(%{{.*}}) : (!llvm.struct<(i8, i8, i8, i8)>) -> ()
  pop.external_call @c_func(%s)
    : (!kgen.struct<(scalar<si8>, scalar<si8>, scalar<si8>, scalar<si8>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_func(!llvm.struct<(i8, i8, i8, i8)>)
}

// -----

// A struct result is the direct result of the call, with no coercion and no
// sret.
module attributes {M.target_info = #M.target<triple="", arch="", features="", data_layout="", simd_bit_width=128>} {
// CHECK-LABEL: @ret_struct_identity
kgen.func @ret_struct_identity() {
  // CHECK: llvm.call @c_ret() : () -> !llvm.struct<(i32, i32)>
  %0 = pop.external_call @c_ret() : () -> !kgen.struct<(scalar<si32>, scalar<si32>)>
  hlcf.return
}
// CHECK: llvm.func @c_ret() -> !llvm.struct<(i32, i32)>
}
