// RUN: kgen-opt %s -lower-semantic-cf -verify-parameters -verify-diagnostics | FileCheck %s

// A return along one path does not erase the normal result of either scope.
// CHECK-LABEL: lit.fn @conditional_return
lit.fn @conditional_return[mut a, mut b](%cond: !kgen.scalar<bool>, %value: i32) -> i32 {
  // CHECK: %[[OUT:.*]] = lit.access.scope readonly [mut a] -> i32 {
  %out = lit.access.scope readonly [mut a] -> i32 {
    // CHECK: %[[INNER:.*]] = lit.access.scope readonly [mut b] -> i32 {
    %inner = lit.access.scope readonly [mut b] -> i32 {
      // CHECK: hlcf.if %cond {
      hlcf.if %cond {
        // CHECK-NEXT: hlcf.return %value : i32
        lit.return %value : i32
        hlcf.yield
      } else {
        hlcf.yield
      }
      // CHECK: lit.access.yield %value : i32
      lit.access.yield %value : i32
    }
    // CHECK: lit.access.yield %[[INNER]] : i32
    lit.access.yield %inner : i32
  }
  // CHECK: hlcf.return %[[OUT]] : i32
  lit.return %out : i32
  lit.end_fn
}

// CHECK-LABEL: lit.fn @unconditional_return
lit.fn @unconditional_return[mut a]() {
  // CHECK-NEXT: lit.access.scope readonly [mut a] {
  lit.access.scope readonly [mut a] {
    // CHECK-NEXT: hlcf.return
    lit.return
    lit.access.yield
  // CHECK-NEXT: }
  }
  // CHECK-NEXT: hlcf.unreachable
  lit.return // expected-warning {{unreachable code after access scope that does not fall through}}
  lit.end_fn
}

// A raise inside the scope still reaches the enclosing try's handler.
// CHECK-LABEL: lit.fn @raise_to_enclosing_try
lit.fn @raise_to_enclosing_try[mut a]() throws {
  // CHECK: lit.try "try0" {
  lit.try {
    // CHECK-NEXT: lit.access.scope readonly [mut a] {
    lit.access.scope readonly [mut a] {
      // CHECK-NEXT: lit.try.raise "try0" handler 0
      lit.raise
      lit.access.yield
    // CHECK-NEXT: }
    }
    // CHECK-NEXT: hlcf.unreachable
    lit.try.yield
  } except {
    // CHECK: hlcf.return
    lit.return
    lit.try.yield
  } else {
    // CHECK: hlcf.unreachable
    lit.try.yield
  } finally {
    lit.try.yield
  }
  hlcf.unreachable
}

// CHECK-LABEL: lit.fn @break_to_enclosing_loop
lit.fn @break_to_enclosing_loop[mut a]() {
  // CHECK: hlcf.loop "_loop_0" {
  lit.loop {
    // CHECK-NEXT: lit.access.scope readonly [mut a] {
    lit.access.scope readonly [mut a] {
      // CHECK-NEXT: hlcf.break "_loop_0"
      lit.break
      lit.access.yield
    // CHECK-NEXT: }
    }
    // CHECK-NEXT: hlcf.unreachable
    lit.loop.continue
  } else {
    lit.loop.yield
  }
  // CHECK: hlcf.return
  lit.return
  lit.end_fn
}
