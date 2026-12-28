// Hexagon stack attributes no-op test: on a non-Hexagon target, the pass
// self-gates via lookupTargetInfo and leaves every llvm.func untouched.
// Run through the full `-lower-to-llvm` pipeline because the pass is
// plugin-contributed (see README_HexagonAttachStackAttrs.md).
// RUN: kgen-opt %s -lower-to-llvm | FileCheck %s

module attributes {M.target_info = #M.target<triple = "x86_64-unknown-linux-gnu", arch = "", features = "", data_layout = "", simd_bit_width = 128>} {
  // CHECK-LABEL: llvm.func @not_hexagon
  // CHECK-NOT:   alignment = 128
  // CHECK-NOT:   no_inline
  llvm.func @not_hexagon() {
    llvm.return
  }
}
