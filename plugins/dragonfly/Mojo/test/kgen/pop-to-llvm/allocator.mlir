// RUN: kgen-opt %s -split-input-file -lower-to-llvm | kgen-translate -split-input-file -mlir-to-llvmir | FileCheck %s

// With the plugin loaded (via MODULAR_COMPILER_PLUGINS), a Hexagon-triple
// module lowers to LLVM and translates to LLVM IR.

// CHECK: define void @empty
module attributes {M.target_info = #M.target<triple = "hexagon", arch = "", index_bit_width = 32>} {
  llvm.func @empty() {
    llvm.return
  }
}
