// The --kgen-filter-print-funcs flag is only registered in !MODULAR_PRODUCTION
// builds (see Mojo/include/Mojo/ToolCommon/KGENPassCLOptions.h).
// UNSUPPORTED: production

// RUN: kgen-opt -canonicalize -mlir-print-ir-after-all \
// RUN:   -kgen-filter-print-funcs='^foo' %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=AFTER \
// RUN:     --implicit-check-not='operation: @bar_two'
// RUN: kgen-opt -canonicalize -mlir-print-ir-before-all \
// RUN:   -kgen-filter-print-funcs='^foo' %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BEFORE \
// RUN:     --implicit-check-not='operation: @bar_two'
// RUN: kgen-opt -canonicalize -mlir-print-ir-before-all \
// RUN:   -mlir-print-ir-after-change -kgen-filter-print-funcs='^foo' %s \
// RUN:   2>&1 | FileCheck %s --check-prefix=BEFORE \
// RUN:     --implicit-check-not='operation: @bar_two' \
// RUN:     --implicit-check-not='IR Dump After'
// RUN: kgen-opt -canonicalize -mlir-print-ir-after-all \
// RUN:   -mlir-print-ir-after-change -kgen-filter-print-funcs='_' %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHANGE \
// RUN:     --implicit-check-not='operation: @bar_two'
// RUN: not kgen-opt -pass-pipeline='builtin.module(test-always-fail)' \
// RUN:   -mlir-print-ir-after-failure -kgen-filter-print-funcs='^foo' %s \
// RUN:   2>&1 | FileCheck %s --check-prefix=FAILURE
// RUN: kgen-opt -canonicalize -mlir-print-ir-after-all \
// RUN:   -kgen-filter-print-funcs='^nope' %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NOMATCH --implicit-check-not='IR Dump'
// RUN: kgen-opt -pass-pipeline='builtin.module(kgen.func(canonicalize))' \
// RUN:   -mlir-print-ir-after-all -mlir-print-ir-module-scope \
// RUN:   -mlir-disable-threading -kgen-filter-print-funcs='^foo' %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SCOPE
// RUN: not kgen-opt -pass-pipeline='builtin.module(kgen.func(canonicalize))' \
// RUN:   -mlir-print-ir-after-all -mlir-print-ir-module-scope \
// RUN:   -kgen-filter-print-funcs='^foo' %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=THREADS
// RUN: not kgen-opt -canonicalize -mlir-print-ir-after=canonicalize \
// RUN:   -kgen-filter-print-funcs='^foo' %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BADOPT
// RUN: not kgen-opt -canonicalize -mlir-print-ir-after-all \
// RUN:   -kgen-filter-print-funcs='(' %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BADREGEX
// RUN: kgen --emit=llvm -mllvm --mlir-print-ir-before-all \
// RUN:   -mllvm --kgen-filter-print-funcs='^foo' %s -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=KGEN \
// RUN:     --implicit-check-not='operation: @bar_two'

// AFTER: IR Dump After CanonicalizerPass{{.*}}('kgen.func' operation: @foo_one)
// AFTER-NEXT: kgen.func export @foo_one
// AFTER-NOT: <0>
// AFTER: hlcf.return

// BEFORE: IR Dump Before CanonicalizerPass{{.*}}('kgen.func' operation: @foo_one)
// BEFORE-NEXT: kgen.func export @foo_one
// BEFORE: kgen.param.constant: i1 = <0>

// The pass changes @foo_one only, so @bar_two is not printed although it
// matches.
// CHANGE: IR Dump After CanonicalizerPass{{.*}}('kgen.func' operation: @foo_one)

// FAILURE: IR Dump After {{.*}}TestAlwaysFailPass Failed: test-always-fail ('kgen.func' operation: @foo_one)

// The module itself still prints, so the printer ran.
// NOMATCH: kgen.func export @foo_one

// The pass runs once on each function, and module scope prints @foo_one both
// times.
// SCOPE-COUNT-2: IR Dump After CanonicalizerPass{{.*}}('kgen.func' operation: @foo_one)
// SCOPE-NOT: IR Dump

// THREADS: --mlir-print-ir-module-scope needs --mlir-disable-threading

// BADOPT: --kgen-filter-print-funcs does not work with --mlir-print-ir-after

// BADREGEX: --kgen-filter-print-funcs is not a regex:

// KGEN: IR Dump Before {{.*}}('kgen.func' operation: @foo_one)

kgen.func export @foo_one() -> i1 {
  %unused = kgen.param.constant: i1 = <0>
  %b = kgen.param.constant: i1 = <1>
  hlcf.return %b : i1
}

kgen.func export @bar_two() -> i1 {
  %b = kgen.param.constant: i1 = <0>
  hlcf.return %b : i1
}
