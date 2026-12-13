// RUN: kgen-opt %s -elaborate-generators="use-parametric-interpret=false" -lower-kgen-to-llvm | FileCheck %s
// RUN: kgen-opt %s -elaborate-generators="use-parametric-interpret=true" -lower-kgen-to-llvm | FileCheck %s

// Address constants for the same bytes share storage whether evaluated
// directly or through an interpreted generator.
kgen.generator @string_address<astr: string>() -> !kgen.pointer<scalar<si8>> {
  %0 = kgen.param.constant: !kgen.pointer<scalar<si8>> = <string_address(astr)>
  hlcf.return %0 : !kgen.pointer<scalar<si8>>
}

// CHECK-LABEL: llvm.func @check_string_table
kgen.generator export @check_string_table() -> !kgen.pointer<scalar<si8>> {
  // CHECK: llvm.mlir.addressof @[[STATIC_STRING:.*]] :
  %0 = kgen.param.constant: !kgen.pointer<scalar<si8>> = <string_address("hello")>
  hlcf.return %0 : !kgen.pointer<scalar<si8>>
}

// CHECK-LABEL: llvm.func @check_string_table_interpreted
kgen.generator export @check_string_table_interpreted() -> !kgen.pointer<scalar<si8>> {
  // CHECK: llvm.mlir.addressof @[[STATIC_STRING]] :
  %0 = kgen.param.constant: !kgen.pointer<scalar<si8>> = <apply(
    :() -> !kgen.pointer<scalar<si8>> @string_address<:string "hello">)>
  hlcf.return %0 : !kgen.pointer<scalar<si8>>
}

// CHECK: llvm.mlir.global internal constant @[[STATIC_STRING]]("hello\00")
// CHECK-NOT: llvm.mlir.global
