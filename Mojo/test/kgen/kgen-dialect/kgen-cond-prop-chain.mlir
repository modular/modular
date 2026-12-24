// RUN: kgen-opt -allow-unregistered-dialect %s | kgen-opt -allow-unregistered-dialect -verify-parameters | FileCheck %s
// RUN: kgen-opt -emit-bytecode -allow-unregistered-dialect %s | kgen-opt -allow-unregistered-dialect | FileCheck %s

// COM: Folding a short-circuit `cond` must keep the guard first.

// CHECK-LABEL: @cond_to_and
kgen.generator @cond_to_and<c: scalar<bool>, t: scalar<bool>>() {
  // COM: `c and t`.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [c, t]>>
  kgen.param.constant: scalar<bool> = <cond(c, t, c)>
  // COM: `t if c else False`.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [c, t]>>
  kgen.param.constant: scalar<bool> = <cond(c, t, false)>
  // COM: `t if not c else False`.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [not(c), t]>>
  kgen.param.constant: scalar<bool> = <cond(c, false, t)>
  hlcf.return
}

// CHECK-LABEL: @cond_to_or
kgen.generator @cond_to_or<c: scalar<bool>, e: scalar<bool>>() {
  // COM: `c or e`.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [c, e]>>
  kgen.param.constant: scalar<bool> = <cond(c, c, e)>
  // COM: `True if c else e`.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [c, e]>>
  kgen.param.constant: scalar<bool> = <cond(c, true, e)>
  // COM: `e if c else True`.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [not(c), e]>>
  kgen.param.constant: scalar<bool> = <cond(c, e, true)>
  hlcf.return
}

// COM: Flatten only chains of the same kind to preserve grouping.
// CHECK-LABEL: @cond_nested
kgen.generator @cond_nested<a: scalar<bool>, b: scalar<bool>, c: scalar<bool>>() {
  // COM: `(a and b) and c`.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [a, b, c]>>
  kgen.param.constant: scalar<bool> = <cond(cond(a, b, a), c, cond(a, b, a))>
  // COM: `(a or b) and c` keeps the inner `or` nested.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [#kgen.prop_chain<or, [a, b]>, c]>>
  kgen.param.constant: scalar<bool> = <cond(cond(a, a, b), c, cond(a, a, b))>
  hlcf.return
}

// COM: Sugar on the guard or either arm must not block folding.
// CHECK-LABEL: @cond_sugar
kgen.generator @cond_sugar<c: scalar<bool>, t: scalar<bool>, x: scalar<bool>>() {
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [c, t]>>
  kgen.param.constant: scalar<bool> = <cond(c, t, sugar_alias(x, c))>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [#{{.*}}, t]>>
  kgen.param.constant: scalar<bool> = <cond(sugar_alias(x, c), c, t)>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [c, t]>>
  kgen.param.constant: scalar<bool> = <cond(c, t, sugar_alias(x, false))>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [not(c), t]>>
  kgen.param.constant: scalar<bool> = <cond(c, t, sugar_alias(x, true))>
  // COM: A nested chain still flattens through sugar.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [c, t, x]>>
  kgen.param.constant: scalar<bool> = <cond(c, sugar_alias(x, cond(t, x, false)), false)>
  hlcf.return
}

// CHECK-LABEL: @cond_stays
kgen.generator @cond_stays<c: scalar<bool>, t: scalar<bool>, e: scalar<bool>, n: index, m: index>() {
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <cond(c, t, e)>
  kgen.param.constant: scalar<bool> = <cond(c, t, e)>
  // CHECK-NEXT: = kgen.param.constant = <cond(c, n, m)>
  kgen.param.constant = <cond(c, n, m)>
  // COM: Simplify constants before constructing a chain.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <false>
  kgen.param.constant: scalar<bool> = <cond(c, false, c)>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <t>
  kgen.param.constant: scalar<bool> = <cond(true, t, c)>
  hlcf.return
}

// COM: The cast to scalar bool exposes the short-circuit pattern in the arms. A
// COM: round trip through `i1` must recover the same chain.
// CHECK-LABEL: @cond_casts
kgen.generator @cond_casts<c: scalar<bool>, t: i1>() {
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [c, from_builtin(:i1 t)]>>
  kgen.param.constant: scalar<bool> = <#kgen.cast_from_builtin<#kgen.param.expr<cond, #kgen.param.decl.ref<"c"> : !kgen.scalar<bool>, #kgen.param.decl.ref<"t"> : i1, false> : i1>>
  // CHECK-NEXT: = kgen.param.constant: i1 = <to_builtin(:scalar<bool> #kgen.prop_chain<and, [c, from_builtin(:i1 t)]>)>
  kgen.param.constant: i1 = <#kgen.cast_to_builtin<#kgen.cast_from_builtin<#kgen.param.expr<cond, #kgen.param.decl.ref<"c"> : !kgen.scalar<bool>, #kgen.param.decl.ref<"t"> : i1, false> : i1> : !kgen.scalar<bool>>>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [c, from_builtin(:i1 t)]>>
  kgen.param.constant: scalar<bool> = <#kgen.cast_from_builtin<#kgen.cast_to_builtin<#kgen.cast_from_builtin<#kgen.param.expr<cond, #kgen.param.decl.ref<"c"> : !kgen.scalar<bool>, #kgen.param.decl.ref<"t"> : i1, false> : i1> : !kgen.scalar<bool>> : i1>>
  hlcf.return
}
