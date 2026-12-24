// RUN: kgen-opt %s -verify-parameters | kgen-opt | FileCheck %s

// CHECK-LABEL: lit.fn @access_scope
lit.fn @access_scope[mut a, mut b](%input: i32) -> i32 {
  // CHECK: %[[OUT:.*]] = lit.access.scope readonly [mut a, mut b] -> i32 {
  %out = lit.access.scope readonly [mut a, mut b] -> i32 {
    // CHECK: lit.access.scope readonly [mut b] {
    lit.access.scope readonly [mut b] {
      // CHECK-NEXT: lit.access.yield
      lit.access.yield
    }
    // CHECK: lit.access.yield %{{.*}} : i32
    lit.access.yield %input : i32
  }
  // CHECK: hlcf.return %[[OUT]] : i32
  hlcf.return %out : i32
}

// CHECK-LABEL: lit.fn @nonlocal_exit
lit.fn @nonlocal_exit[mut a](%input: i32) -> i32 {
  // CHECK: lit.access.scope readonly [mut a] {
  lit.access.scope readonly [mut a] {
    // CHECK-NEXT: hlcf.return %{{.*}} : i32
    hlcf.return %input : i32
  }
  // CHECK: hlcf.unreachable
  hlcf.unreachable
}
