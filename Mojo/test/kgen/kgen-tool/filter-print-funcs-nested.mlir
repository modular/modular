// The --kgen-filter-print-funcs flag is only registered in !MODULAR_PRODUCTION
// builds (see Mojo/include/Mojo/ToolCommon/KGENPassCLOptions.h).
// UNSUPPORTED: production

// A symbol nested in a match prints only inside the dump of that match.
// RUN: kgen-opt -canonicalize -mlir-print-ir-after-all \
// RUN:   -kgen-filter-print-funcs='^nest' %s 2>&1 \
// RUN:   | FileCheck %s \
// RUN:     --implicit-check-not='operation: @nest_inner'

// CHECK: IR Dump After CanonicalizerPass{{.*}}('builtin.module' operation: @nest_outer)
// CHECK: kgen.func @nest_inner

module @nest_outer {
  kgen.func @nest_inner() -> i1 {
    %b = kgen.param.constant: i1 = <0>
    hlcf.return %b : i1
  }
}
