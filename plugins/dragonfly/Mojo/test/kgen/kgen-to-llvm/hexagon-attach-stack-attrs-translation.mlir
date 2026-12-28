// RUN: env MODULAR_HEXAGON_NOINLINE=1 kgen-opt %s -lower-to-llvm \
// RUN:   | kgen-translate -mlir-to-llvmir | FileCheck %s

//===----------------------------------------------------------------------===//
// HexagonAttachStackAttrs lives at the MLIR layer specifically so that the
// attributes are present *before* mlir::translateModuleToLLVMIR runs and get
// forwarded into the LLVM IR. This test exercises that round-trip end to end:
// the input is LLVM-dialect MLIR, the pipeline is "run our pass, then
// translate to LLVM IR", and the CHECK directives verify the resulting LLVM
// IR carries both `noinline` and `align 128` on the function.
//
// Mismatch between this test and hexagon_attach_stack_attrs.mlir (the
// MLIR-only test) would point to a translation regression rather than a
// pass-logic regression -- the MLIR attribute was set correctly but the
// translator stopped forwarding it. Worth keeping both.
//===----------------------------------------------------------------------===//

module attributes {M.target_info = #M.target<triple = "hexagon-unknown-unknown-elf", arch = "hexagonv68", features = "", data_layout = "", simd_bit_width = 1024, index_bit_width = 32>} {
  // CHECK-LABEL: define void @plain
  // CHECK-SAME:  #[[ATTRS:[0-9]+]]
  // CHECK-SAME:  align 128
  llvm.func @plain() {
    llvm.return
  }

  // Function originally marked always_inline must end up with noinline and
  // no alwaysinline (the LLVM verifier rejects both at once -- if our pass
  // had failed to drop alwaysinline, kgen-translate would error out here
  // before FileCheck even ran).
  // CHECK-LABEL: define void @was_always_inline
  // CHECK-SAME:  #[[ATTRS]]
  // CHECK-SAME:  align 128
  llvm.func @was_always_inline() attributes {always_inline} {
    llvm.return
  }
}

// CHECK: attributes #[[ATTRS]] = {{{.*}}noinline{{.*}}}
