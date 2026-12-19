// RUN: kgen-opt -allow-unregistered-dialect %s | kgen-opt -allow-unregistered-dialect -verify-parameters | FileCheck %s
// RUN: kgen-opt -emit-bytecode -allow-unregistered-dialect %s | kgen-opt -allow-unregistered-dialect | FileCheck %s

// COM: Ordered chains must survive text and bytecode round trips. See
// COM: kgen-cond-prop-chain.mlir for folding from `cond`.

// COM: Sugar prints as aliases ahead of the module; see @prop_chain_sugar.
// CHECK-DAG: #[[SUGAR_FALSE:alias_x[0-9]*]] = #kgen<sugar alias, !kgen.scalar<bool>, x, false>
// CHECK-DAG: #[[SUGAR_TRUE:alias_x[0-9]*]] = #kgen<sugar alias, !kgen.scalar<bool>, x, true>
// CHECK-DAG: #[[SUGAR_OR:alias_x[0-9]*]] = #kgen<sugar alias, !kgen.scalar<bool>, x, #kgen.prop_chain<or, [b, c]>>

// CHECK-LABEL: @prop_chain_round_trip
kgen.generator @prop_chain_round_trip<a: scalar<bool>, b: scalar<bool>, c: scalar<bool>, n: scalar<index>>() {
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [a, b, c]>>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [a, b, c]>>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [a, b]>>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [a, b]>>

  // COM: Operands may be any scalar-bool expression.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [not(a), lt(:scalar<index> n, 4)]>>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [xor(a, true), lt(:scalar<index> n, 4)]>>

  // COM: A chain is a scalar bool, so it nests inside other expressions.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <not(#kgen.prop_chain<and, [a, b]>)>
  kgen.param.constant: scalar<bool> = <xor(#kgen.prop_chain<and, [a, b]>, true)>
  hlcf.return
}

// COM: Operands are never sorted: the order is the evaluation order, and a
// COM: later operand may assume the earlier ones.
// CHECK-LABEL: @prop_chain_not_sorted
kgen.generator @prop_chain_not_sorted<a: scalar<bool>, b: scalar<bool>>() {
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [b, a]>>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [b, a]>>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [b, a]>>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [b, a]>>
  hlcf.return
}

// CHECK-LABEL: @prop_chain_flatten
kgen.generator @prop_chain_flatten<a: scalar<bool>, b: scalar<bool>, c: scalar<bool>, d: scalar<bool>>() {
  // COM: A nested chain of the same kind splices in at its position.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [a, b, c]>>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [#kgen.prop_chain<and, [a, b]>, c]>>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [a, b, c, d]>>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [a, #kgen.prop_chain<or, [b, c]>, d]>>

  // COM: A nested chain of the other kind stays nested.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [#kgen.prop_chain<and, [a, b]>, c]>>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [#kgen.prop_chain<and, [a, b]>, c]>>
  hlcf.return
}

// CHECK-LABEL: @prop_chain_constants
kgen.generator @prop_chain_constants<a: scalar<bool>, b: scalar<bool>>() {
  // COM: Constants that do not decide are dropped.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [a, b]>>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [a, true, b]>>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [a, b]>>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [a, false, b]>>

  // COM: A deciding constant decides the whole chain, wherever it appears.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <false>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [a, false, b]>>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <true>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [a, b, true]>>

  // COM: With no operand left, the result is the identity of the kind.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <true>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [true, true]>>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <false>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [false, false]>>

  // COM: With one operand left, the result is that operand.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <a>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [true, a]>>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <b>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [b, false]>>

  // COM: A nested chain folds first, so its deciding constant decides the
  // COM: outer chain.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <false>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [a, #kgen.prop_chain<and, [b, false]>]>>
  hlcf.return
}

// CHECK-LABEL: @prop_chain_duplicates
kgen.generator @prop_chain_duplicates<a: scalar<bool>, b: scalar<bool>, c: scalar<bool>>() {
  // COM: A later operand equal to an earlier one is dropped; the first stays
  // COM: where it was.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [b, a, c]>>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [b, a, b, c, a]>>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <a>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [a, a]>>

  // COM: Duplicates across a flattened chain are dropped too.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [a, b]>>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [a, #kgen.prop_chain<and, [b, a]>]>>
  hlcf.return
}

// COM: Sugar never blocks folding.
// CHECK-LABEL: @prop_chain_sugar
kgen.generator @prop_chain_sugar<a: scalar<bool>, b: scalar<bool>, c: scalar<bool>, x: scalar<bool>>() {
  // COM: A sugared deciding constant decides the chain and keeps its sugar.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#[[SUGAR_FALSE]]>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [a, sugar_alias(x, false), b]>>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#[[SUGAR_TRUE]]>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [a, sugar_alias(x, true), b]>>

  // COM: A sugared constant that does not decide is dropped.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [a, b]>>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [a, sugar_alias(x, true), b]>>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [a, b]>>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [a, sugar_alias(x, false), b]>>

  // COM: A sugared chain of the same kind flattens through the sugar.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [a, b, c]>>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [a, sugar_alias(x, #kgen.prop_chain<and, [b, c]>)]>>

  // COM: A sugared chain of the other kind stays nested, sugar and all.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [a, #[[SUGAR_OR]]]>>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [a, sugar_alias(x, #kgen.prop_chain<or, [b, c]>)]>>

  // COM: Operands spliced in through sugar are deduplicated like any others.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [b, c]>>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [b, sugar_alias(x, #kgen.prop_chain<and, [b, c]>)]>>
  hlcf.return
}

// COM: The kind takes part in the canonical order, so commutative `and`/`or`
// COM: over an `and`-chain and an `or`-chain with the same operands unique to
// COM: one attribute whichever order they are given in, and the two chains stay
// COM: distinct.
// CHECK-LABEL: @prop_chain_kind_order
kgen.generator @prop_chain_kind_order<a: scalar<bool>, b: scalar<bool>>() {
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <and(#kgen.prop_chain<and, [a, b]>, #kgen.prop_chain<or, [a, b]>)>
  kgen.param.constant: scalar<bool> = <and(#kgen.prop_chain<and, [a, b]>, #kgen.prop_chain<or, [a, b]>)>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <and(#kgen.prop_chain<and, [a, b]>, #kgen.prop_chain<or, [a, b]>)>
  kgen.param.constant: scalar<bool> = <and(#kgen.prop_chain<or, [a, b]>, #kgen.prop_chain<and, [a, b]>)>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <or(#kgen.prop_chain<and, [a, b]>, #kgen.prop_chain<or, [a, b]>)>
  kgen.param.constant: scalar<bool> = <or(#kgen.prop_chain<or, [a, b]>, #kgen.prop_chain<and, [a, b]>)>
  hlcf.return
}

// COM: A value-level `and` treats each chain or `cond` as a single operand to
// COM: preserve short-circuit order.
// CHECK-LABEL: @prop_chain_value_operand
kgen.generator @prop_chain_value_operand<a: scalar<bool>, b: scalar<bool>, c: scalar<bool>, t: scalar<bool>, e: scalar<bool>, x: scalar<bool>>() {
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <and(x, #kgen.prop_chain<and, [b, a]>)>
  kgen.param.constant: scalar<bool> = <and(x, #kgen.prop_chain<and, [b, a]>)>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <and(cond(c, t, e), x)>
  kgen.param.constant: scalar<bool> = <and(x, cond(c, t, e))>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <and(not(#kgen.prop_chain<and, [b, a]>), x)>
  kgen.param.constant: scalar<bool> = <and(x, not(#kgen.prop_chain<and, [b, a]>))>
  // COM: The outer `c` must not eliminate `c` inside the negated chain.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <and(not(#kgen.prop_chain<and, [c, b, a]>), c)>
  kgen.param.constant: scalar<bool> = <and(not(#kgen.prop_chain<and, [c, b, a]>), c)>
  hlcf.return
}
