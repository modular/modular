// RUN: kgen-opt %s -lower-semantic-cf -check-lifetimes -verify-parameters -verify-diagnostics -split-input-file | FileCheck %s
// RUN: kgen-opt %s -lower-semantic-cf -check-lifetimes -lower-lit -verify-parameters -verify-diagnostics -split-input-file | FileCheck %s --check-prefix=LOWERED --implicit-check-not=lit.access.

// Related to https://github.com/modular/modular/issues/7325.

// A return along one path does not erase the normal result of either scope.
// CHECK-LABEL: lit.fn @conditional_return
// LOWERED-LABEL: kgen.generator @conditional_return
// LOWERED-SAME: (%[[COND:.*]]: !kgen.scalar<bool>, %[[VALUE:.*]]: i32)
lit.fn @conditional_return[mut a, mut b](%cond: !kgen.scalar<bool>, %value: i32) -> i32 {
  // CHECK: %[[OUT:.*]] = lit.access.scope readonly [mut a] -> i32 {
  %out = lit.access.scope readonly [mut a] -> i32 {
    // CHECK: %[[INNER:.*]] = lit.access.scope readonly [mut b] -> i32 {
    %inner = lit.access.scope readonly [mut b] -> i32 {
      // CHECK: hlcf.if %cond {
      // LOWERED: hlcf.if %[[COND]] {
      hlcf.if %cond {
        // CHECK-NEXT: hlcf.return %value : i32
        // LOWERED-NEXT: hlcf.return %[[VALUE]] : i32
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
  // LOWERED: hlcf.return %[[VALUE]] : i32
  lit.return %out : i32
  lit.end_fn
}

// CHECK-LABEL: lit.fn @unconditional_return
// LOWERED-LABEL: kgen.generator @unconditional_return
// LOWERED-NEXT: hlcf.return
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
// LOWERED-LABEL: kgen.generator @raise_to_enclosing_try
lit.fn @raise_to_enclosing_try[mut a]() throws {
  // CHECK: lit.try "try0" {
  // LOWERED: lit.try "try0" {
  // LOWERED-NEXT: lit.try.raise "try0" handler 0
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
// LOWERED-LABEL: kgen.generator @break_to_enclosing_loop
lit.fn @break_to_enclosing_loop[mut a]() {
  // CHECK: hlcf.loop "_loop_0" {
  // LOWERED: hlcf.loop "_loop_0" {
  // LOWERED-NEXT: hlcf.break "_loop_0"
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

// -----

// CHECK-LABEL: lit.fn @ends_at_last_use
lit.fn @ends_at_last_use(%value: index) -> index {
  %subject = lit.var.decl "subject" synth : !lit.ref<index, mut *"subject">
  lit.ref.store %value, %subject : <index, mut *"subject">
  // CHECK: %[[RESULT:.*]] = lit.access.scope readonly
  %result = lit.access.scope readonly [mut *"subject"] -> index {
    // CHECK: lit.ref.load
    %read = lit.ref.load %subject : !lit.ref<index, mut *"subject">
    // CHECK-NEXT: lit.var.lifetime.end
    // CHECK-NEXT: %[[CONSTANT:.*]] = kgen.param.constant
    %constant = kgen.param.constant: index = <42>
    // CHECK-NEXT: lit.access.yield %[[CONSTANT]]
    lit.access.yield %constant : index
  }
  // CHECK: hlcf.return %[[RESULT]]
  hlcf.return %result : index
}

// -----

// CHECK-LABEL: lit.fn @origin_listing_is_not_a_read
// LOWERED-LABEL: kgen.generator @origin_listing_is_not_a_read
// LOWERED: hlcf.return
lit.fn @origin_listing_is_not_a_read() {
  %subject = lit.var.decl "subject" synth : !lit.ref<index, mut *"subject">
  lit.access.scope readonly [mut *"subject"] {
    lit.access.yield
  }
  // CHECK: hlcf.return
  hlcf.return
}

// -----

lit.struct.decl @Pair {
  lit.struct.field left : index
  lit.struct.field right : index
}

// CHECK-LABEL: lit.fn @disjoint_field
lit.fn @disjoint_field[mut pair](%pair: !lit.ref<@Pair, mut pair> mut) {
  lit.access.scope readonly [mut pair->left] {
    // The mut convention alone would clobber the whole pair.
    // CHECK: lit.call @update_right
    %right = lit.call @update_right[mut pair](%pair) : !lit.generator<
      [1](!lit.ref<@Pair, mut *[0,0]> mut) -> !kgen.none
      accesses[mut *[0,0]: [mut *[0,0]->right]]>
    lit.access.yield
  }
  // CHECK: lit.call @update_left
  %left = lit.call @update_left[mut pair](%pair) : !lit.generator<
    [1](!lit.ref<@Pair, mut *[0,0]> mut) -> !kgen.none
    accesses[mut *[0,0]: [mut *[0,0]->left]]>
  hlcf.return
}

lit.fn @update_right[mut pair](%pair: !lit.ref<@Pair, mut pair> mut) -> !kgen.none
    accesses[mut *[0,0]: [mut *[0,0]->right]] {
  %none = kgen.param.constant: none = <#kgen.none>
  hlcf.return %none : !kgen.none
}

lit.fn @update_left[mut pair](%pair: !lit.ref<@Pair, mut pair> mut) -> !kgen.none
    accesses[mut *[0,0]: [mut *[0,0]->left]] {
  %none = kgen.param.constant: none = <#kgen.none>
  hlcf.return %none : !kgen.none
}

// -----

lit.fn @mutates_alias[mut a](%a: !lit.ref<index, mut a> mut) {
  %other = lit.var.decl "other" synth : !lit.ref<index, mut *"other">
  %value = kgen.param.constant: index = <1>
  lit.ref.store %value, %other : <index, mut *"other">
  %alias = lit.ref.upcast %a : !lit.ref<index, mut a>
    -> !lit.ref<index, mut #lit.origin.subtree<#kgen.param.decl.ref<"a"> : !lit.origin<true>>>
  // expected-note @+2 {{is read-only here}}
  // expected-note @+1 {{is read-only here}}
  lit.access.scope readonly [mut a] {
    lit.access.scope readonly [mut *"other"] {
      // expected-error @below {{cannot mutate or consume origin}}
      %inside = lit.call @mutate[mut #lit.origin.subtree<#kgen.param.decl.ref<"a"> : !lit.origin<true>>](%alias)
        : !lit.generator<[1](!lit.ref<index, mut *[0,0]> mut) -> !kgen.none>
      lit.access.yield
    }
    lit.ref.store %value, %other : <index, mut *"other">
    // expected-error @below {{cannot mutate or consume origin}}
    lit.ref.store %value, %a : <index, mut a>
    lit.access.yield
  }
  %outside = lit.call @mutate[mut a](%a) : !lit.generator<[1](!lit.ref<index, mut *[0,0]> mut) -> !kgen.none>
  hlcf.return
}

lit.fn @mutate[mut a](%a: !lit.ref<index, mut a> mut) -> !kgen.none {
  %none = kgen.param.constant: none = <#kgen.none>
  hlcf.return %none : !kgen.none
}

// -----

lit.fn @store_and_consume(%value: index) {
  %a = lit.var.decl "a" synth : !lit.ref<index, mut *"a">
  lit.ref.store %value, %a : <index, mut *"a">
  // expected-note @+2 {{is read-only here}}
  // expected-note @+1 {{is read-only here}}
  lit.access.scope readonly [mut *"a"] {
    // expected-error @below {{cannot mutate or consume origin}}
    lit.ref.store %value, %a : <index, mut *"a">
    // expected-error @below {{cannot mutate or consume origin}}
    lit.ownership.mark_consumed %a : !lit.ref<index, mut *"a">
    lit.access.yield
  }
  hlcf.return
}

// -----

lit.fn @read_only_union(%unknown: !lit.ref<index, mut #lit.any.origin> mut,
                        %value: index) {
  %a = lit.var.decl "a" synth : !lit.ref<index, mut *"a">
  %b = lit.var.decl "b" synth : !lit.ref<index, mut *"b">
  %c = lit.var.decl "c" synth : !lit.ref<index, mut *"c">
  // expected-note @below {{is read-only here}}
  lit.access.scope readonly [mut {*"a", *"b"}] {
    lit.ref.store %value, %unknown : <index, mut #lit.any.origin>
    lit.ref.store %value, %c : <index, mut *"c">
    // expected-error @below {{cannot mutate or consume origin}}
    lit.ref.store %value, %b : <index, mut *"b">
    lit.access.yield
  }
  hlcf.return
}

// -----

lit.fn @mutating_capture[mut a](
    %a: !lit.ref<index, mut a> mut,
    %f: !lit.generator<:{mut a}:() -> !kgen.none>) {
  // expected-note @below {{is read-only here}}
  lit.access.scope readonly [mut a] {
    // expected-error @below {{cannot mutate or consume origin}}
    %result = lit.call_indirect %f() : !lit.generator<:{mut a}:() -> !kgen.none>
    lit.access.yield
  }
  hlcf.return
}

// -----

lit.struct.decl @Error {}

lit.fn @throwing_mutation[mut a](
    %a: !lit.ref<index, mut a> mut,
    %f: !lit.generator<[3](!lit.ref<index, mut *[0,0]> mut,
                          !lit.ref<@Error, mut *[0,1]> byref_error,
                          !lit.ref<none, mut *[0,2]> byref_result) throws -> !kgen.scalar<bool>>) {
  %err = lit.var.decl "err" synth : !lit.ref<@Error, mut *"err">
  %result = lit.var.decl "result" synth : !lit.ref<none, mut *"result">
  lit.try {
    // expected-note @below {{is read-only here}}
    lit.access.scope readonly [mut a] {
      // expected-error @below {{cannot mutate or consume origin}}
      %failed = lit.call_indirect %f[mut a, mut *"err", mut *"result"](%a, %err, %result) : !lit.generator<
        [3](!lit.ref<index, mut *[0,0]> mut,
            !lit.ref<@Error, mut *[0,1]> byref_error,
            !lit.ref<none, mut *[0,2]> byref_result) throws -> !kgen.scalar<bool>>
      hlcf.if %failed {
        lit.ownership.mark_consumed %result : !lit.ref<none, mut *"result">
        lit.ownership.mark_consumed %err : !lit.ref<@Error, mut *"err">
        lit.raise
        hlcf.yield
      } else {
        lit.ownership.mark_consumed %err : !lit.ref<@Error, mut *"err">
        hlcf.yield
      }
      lit.access.yield
    }
    lit.try.yield
  } except {
    lit.try.yield
  } else {
    lit.try.yield
  } finally {
    lit.try.yield
  }
  hlcf.return
}
