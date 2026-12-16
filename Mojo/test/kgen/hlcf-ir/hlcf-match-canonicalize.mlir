// RUN: kgen-opt %s -canonicalize -allow-unregistered-dialect | FileCheck %s

// The verifier requires one case, so the only case is kept.

// CHECK-LABEL: @keep_only_case
kgen.func @keep_only_case() {
  // CHECK-NEXT: hlcf.match {
  // CHECK-NEXT:   hlcf.match.next
  // CHECK-NEXT: } else {
  // CHECK-NEXT:   "test.else"() : () -> ()
  // CHECK-NEXT:   hlcf.yield
  // CHECK-NEXT: }
  hlcf.match {
    hlcf.match.next
  }
  else {
    "test.else"() : () -> ()
    hlcf.yield
  }
  hlcf.return
}

// A match whose cases all pass through and whose else region only yields is
// replaced by the yielded values.

// CHECK-LABEL: @erase_match
kgen.func @erase_match(%arg0: i32) -> i32 {
  // CHECK-NEXT: hlcf.return %arg0 : i32
  %0 = hlcf.match -> i32 {
    hlcf.match.next
  }
  else {
    hlcf.yield %arg0 : i32
  }
  hlcf.return %0 : i32
}

// Related to MOCO-5563
// CHECK-LABEL: @erase_redundant_case
kgen.func @erase_redundant_case(%arg0: !kgen.scalar<bool>,
                                %arg1: !kgen.scalar<bool>) {
  // CHECK-NEXT: hlcf.match {
  // CHECK-NEXT:   hlcf.if %arg0 {
  // CHECK-NEXT:     hlcf.yield
  // CHECK-NEXT:   } else {
  // CHECK-NEXT:     hlcf.match.next
  // CHECK-NEXT:   }
  // CHECK-NEXT:   "test.case_1"() : () -> ()
  // CHECK-NEXT:   hlcf.match.complete
  // CHECK-NEXT: }
  // CHECK-NEXT: case {
  // CHECK-NEXT:   hlcf.if %arg1 {
  // CHECK-NEXT:     hlcf.yield
  // CHECK-NEXT:   } else {
  // CHECK-NEXT:     hlcf.match.next
  // CHECK-NEXT:   }
  // CHECK-NEXT:   "test.case_3"() : () -> ()
  // CHECK-NEXT:   hlcf.match.complete
  // CHECK-NEXT: } else {
  // CHECK-NEXT:   hlcf.yield
  // CHECK-NEXT: }
  hlcf.match {
    hlcf.if %arg0 {
      hlcf.yield
    } else {
      hlcf.match.next
    }
    "test.case_1"() : () -> ()
    hlcf.match.complete
  }
  case {
    hlcf.match.next
  }
  case {
    hlcf.if %arg1 {
      hlcf.yield
    } else {
      hlcf.match.next
    }
    "test.case_3"() : () -> ()
    hlcf.match.complete
  }
  else {
    hlcf.yield
  }
  hlcf.return
}
