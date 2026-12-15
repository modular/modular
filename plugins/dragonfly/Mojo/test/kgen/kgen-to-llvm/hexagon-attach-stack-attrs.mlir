// Hexagon stack attributes test.
// Covers both branches of HexagonAttachStackAttrs from one MLIR source:
//   - CHECK-DEFAULT (no env var): pass applies ONLY 128-byte function
//     alignment; existing always_inline survives; no no_inline added.
//   - CHECK-OPTIN (MODULAR_HEXAGON_NOINLINE=1): pass additionally
//     strips always_inline and sets no_inline.
//
// The non-Hexagon no-op case is covered by hexagon-attach-stack-attrs-noop.mlir.
//
// The pass is contributed by the dragonfly plugin via
// `M_KGEN_addPostLowerToLLVMPasses` and therefore only fires when invoked
// through the `-lower-to-llvm` pipeline. See
// `plugins/dragonfly/Mojo/docs/passes/README_HexagonAttachStackAttrs.md`
// for why there is no standalone `-hexagon-attach-stack-attrs` CLI flag
// and why the noinline behavior is opt-in.

// RUN: kgen-opt %s -lower-to-llvm \
// RUN:   | FileCheck %s --check-prefix=CHECK-DEFAULT
// RUN: env MODULAR_HEXAGON_NOINLINE=1 kgen-opt %s -lower-to-llvm \
// RUN:   | FileCheck %s --check-prefix=CHECK-OPTIN \
// RUN:     --implicit-check-not=always_inline

module attributes {M.target_info = #M.target<triple = "hexagon-unknown-unknown-elf", arch = "hexagonv68", features = "", data_layout = "", simd_bit_width = 1024, index_bit_width = 32>} {

  // Plain function: both branches add 128-byte alignment. Only the
  // opt-in branch also adds no_inline.
  // CHECK-DEFAULT-LABEL: llvm.func @plain
  // CHECK-DEFAULT-SAME:  alignment = 128
  // CHECK-OPTIN-LABEL:   llvm.func @plain
  // CHECK-OPTIN-SAME:    alignment = 128
  // CHECK-OPTIN-SAME:    no_inline
  llvm.func @plain() {
    llvm.return
  }

  // Function originally marked always_inline:
  //   default: always_inline is preserved, alignment added.
  //   opt-in:  always_inline stripped (asserted globally via
  //            --implicit-check-not=always_inline on the OPTIN RUN line),
  //            no_inline added, alignment added.
  // CHECK-DEFAULT-LABEL: llvm.func @was_always_inline
  // CHECK-DEFAULT-SAME:  alignment = 128
  // CHECK-DEFAULT-SAME:  always_inline
  // CHECK-OPTIN-LABEL:   llvm.func @was_always_inline
  // CHECK-OPTIN-SAME:    alignment = 128
  // CHECK-OPTIN-SAME:    no_inline
  llvm.func @was_always_inline() attributes {always_inline} {
    llvm.return
  }

  // External declaration: no body — the pass skips it in both branches.
  // CHECK-DEFAULT-LABEL: llvm.func @external_decl()
  // CHECK-DEFAULT-NOT:   alignment = 128
  // CHECK-DEFAULT-NOT:   no_inline
  // CHECK-OPTIN-LABEL:   llvm.func @external_decl()
  // CHECK-OPTIN-NOT:     alignment = 128
  // CHECK-OPTIN-NOT:     no_inline
  llvm.func @external_decl()
}
