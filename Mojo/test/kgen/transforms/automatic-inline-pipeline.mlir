// RUN: kgen-opt %s -automatic-inline='func-pipeline=canonicalizer' | FileCheck %s

// CHECK-DAG: #[[LOC_FILE_1:memory_handle[0-9]*]] = #interp.memory_handle<{{[0-9]+}}, "other_file.mojo\00" string>
// CHECK-DAG: #[[LOC_FILE_2:memory_handle[0-9]*]] = #interp.memory_handle<{{[0-9]+}}, "some_file.mojo\00" string>
// CHECK-DAG: #[[LOC_FILE_3:memory_handle[0-9]*]] = #interp.memory_handle<{{[0-9]+}}, "another_file.mojo\00" string>
// CHECK-LABEL: kgen.func @caller
kgen.func @caller() {
  // CHECK-NEXT: return
  kgen.call @callee() :()->()
  hlcf.return
}

// CHECK-NOT: kgen.func @callee
kgen.func @callee() {
  %unused = kgen.param.constant = <1>
  hlcf.return
}

// CHECK-LABEL: kgen.func @no_callers
kgen.func @no_callers() {
  // CHECK-NEXT: return
  %unused = kgen.param.constant = <1>
  hlcf.return
}

// -----

kgen.func @wrap_source_loc_0() -> !kgen.pointer<scalar<si8>> always_inline {
  %line, %col, %fileName, %fileSize1 = kgen.source_loc[0]
  hlcf.return %fileName : !kgen.pointer<scalar<si8>>
}

kgen.func @wrap_source_loc_1() -> !kgen.pointer<scalar<si8>> always_inline {
  %line, %col, %fileName, %fileSize2 = kgen.source_loc[1]
  hlcf.return %fileName : !kgen.pointer<scalar<si8>>
}

kgen.func @test_wrap_source_loc_0() -> !kgen.pointer<scalar<si8>> always_inline {
  %0 = kgen.call @wrap_source_loc_0() : () -> !kgen.pointer<scalar<si8>> loc("some_file.mojo":4:6)
  hlcf.return %0 : !kgen.pointer<scalar<si8>>
}

kgen.func @call_wrapped_source_loc_1() -> !kgen.pointer<scalar<si8>> always_inline {
  %0 = kgen.call @wrap_source_loc_1() : () -> !kgen.pointer<scalar<si8>>
  hlcf.return %0 : !kgen.pointer<scalar<si8>>
}

// CHECK-LABEL: kgen.func @test_wrapped_source_loc_1
kgen.func @test_wrapped_source_loc_1() -> !kgen.pointer<scalar<si8>> {
  // CHECK-DAG: kgen.param.constant: pointer<scalar<si8>> = <#interp.memref<{{.*}}#[[LOC_FILE_1]], const_global
  // CHECK-NOT: kgen.call
  %0 = kgen.call @call_wrapped_source_loc_1() : () -> !kgen.pointer<scalar<si8>> loc("other_file.mojo":10:12)
  hlcf.return %0 : !kgen.pointer<scalar<si8>>
}

kgen.func @test_wrapped_source_loc_1_inlined() -> !kgen.pointer<scalar<si8>> always_inline {
  %0 = kgen.call @call_wrapped_source_loc_1() : () -> !kgen.pointer<scalar<si8>> loc("another_file.mojo":42:13)
  hlcf.return %0 : !kgen.pointer<scalar<si8>>
}

// CHECK-LABEL: kgen.func @test_source_loc
kgen.func @test_source_loc() -> (!kgen.pointer<scalar<si8>>, !kgen.pointer<scalar<si8>>) {
  // CHECK-DAG: kgen.param.constant: pointer<scalar<si8>> = <#interp.memref<{{.*}}#[[LOC_FILE_2]], const_global
  %0 = kgen.call @test_wrap_source_loc_0() : () -> !kgen.pointer<scalar<si8>>

  // CHECK-DAG: kgen.param.constant: pointer<scalar<si8>> = <#interp.memref<{{.*}}#[[LOC_FILE_3]], const_global
  %1 = kgen.call @test_wrapped_source_loc_1_inlined() : () -> !kgen.pointer<scalar<si8>>

  hlcf.return %0, %1 : !kgen.pointer<scalar<si8>>, !kgen.pointer<scalar<si8>>
}
