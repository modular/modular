// RUN: kgen-opt -verify-parameters -lift-and-fold-apply %s | FileCheck %s

kgen.generator @pass(%arg0: index) -> index {
  hlcf.return %arg0 : index
}

// The lifted signature no longer rebuilds the self-contained one, so that is
// printed too.
// CHECK-LABEL: kgen.generator @take_and_pass
// CHECK-SAME: !pop.array<*[[L0:"[^"]*"]], index>
// CHECK-SAME: signature !kgen.generator<<index>() -> !pop.array<apply(:(index) -> index @pass, *(0,0)), index>>
kgen.generator @take_and_pass<N>() -> !pop.array<apply(:(index) -> index @pass, N), index> {
  // CHECK-NEXT: apply *[[L0]] = [(index) -> index: @pass](N)
  hlcf.unreachable
}

// CHECK-LABEL: kgen.generator @lift_apply
kgen.generator @lift_apply() {
  kgen.param.declare p0 = <1>
  kgen.param.declare p1 = <add(p0, 1)>
  // CHECK: apply *[[L0:.*]] = [(index) -> index: @pass](p0)
  // CHECK: apply *[[L1:.*]] = [(index) -> index: @pass](*[[L0]])
  // CHECK: apply *[[L2:.*]] = [(index) -> index: @pass](p1)
  // CHECK: apply *[[L3:.*]] = [(index) -> index: @pass](*[[L2]])
  // CHECK: constant = <*[[L1]]>
  kgen.param.constant = <apply(:(index) -> index @pass, apply(:(index) -> index @pass, p0))>
  // CHECK: constant = <*[[L1]]>
  kgen.param.constant = <apply(:(index) -> index @pass, apply(:(index) -> index @pass, p0))>
  // CHECK: constant = <*[[L0]]>
  kgen.param.constant = <apply(:(index) -> index @pass, p0)>
  // CHECK: call @take_and_pass<*[[L2]]>() : () -> !pop.array<*[[L3]], index>
  %0 = kgen.call @take_and_pass<apply(:(index) -> index @pass, p1)>() : ()
    -> !pop.array<apply(:(index) -> index @pass, apply(:(index) -> index @pass, p1)), index>

  hlcf.return
}

kgen.generator @consume<N>(%arg0: !pop.array<N, index>) {
  hlcf.return
}

// CHECK-LABEL: kgen.generator @apply_value_crosses
kgen.generator @apply_value_crosses(%arg0: !pop.array<apply(:(index) -> index @pass, 1), index>) {
  // CHECK-NEXT: apply *[[L0:.*]] = [(index) -> index: @pass](1)
  // CHECK: hlcf.comptime.if
  hlcf.comptime.if false {
    // CHECK-NEXT: apply *[[L1:.*]] = [(index) -> index: @pass](2)
    // CHECK: constant = <*[[L1]]>
    kgen.param.constant = <apply(:(index) -> index @pass, 2)>
    // CHECK-NEXT: call @consume<*[[L0]]>(%arg0) : (!pop.array<*[[L0]], index>)
    kgen.call @consume<apply(:(index) -> index @pass, 1)>(%arg0)
      : (!pop.array<apply(:(index) -> index @pass, 1), index>) -> ()
    hlcf.return
  } else {
    hlcf.comptime.yield
  }
  hlcf.return
}


// CHECK-LABEL: kgen.generator @lift_from_bind_params
kgen.generator @lift_from_bind_params<
    dispatch: <() -> !pop.array<apply(:(index) -> index @pass, 1), index>>() -> ()>() {
  // CHECK-NEXT: apply *[[L0:.*]] = [(index) -> index: @pass](1)
  // CHECK-NEXT: bind_params({{.*}} dispatch, :() -> !pop.array<apply(:(index) -> index @pass, 1), index> rebind(:() -> !pop.array<*[[L0]], index> @take_and_pass<1>))
  kgen.param.declare fn: () -> () = <bind_params(
    :<() -> !pop.array<apply(:(index) -> index @pass, 1), index>>() -> () dispatch,
    :() -> !pop.array<apply(:(index) -> index @pass, 1), index> @take_and_pass<1>)>
  hlcf.return
}

// CHECK-LABEL: kgen.generator @preserve_gen_attr
kgen.generator @preserve_gen_attr() {
  // COM: Make sure that the `apply` inside the generator attr is not lifted, otherwise the index reference will be invalid.
  // CHECK-NEXT: <#kgen.gen<apply(:(index) -> index @pass, *(0,0))>
  kgen.param.constant: !kgen.generator<<index>index> = <
     #kgen.gen<apply(:(index) -> index @pass, *(0,0))>
  >
  hlcf.return
}

kgen.generator @bad() -> index {
  hlcf.unreachable
}

// CHECK-LABEL: kgen.generator @nohoist_cond
kgen.generator @nohoist_cond() {
  kgen.param.declare cond: !kgen.scalar<bool> = <false>
  // CHECK-NOT: kgen.param.apply
  kgen.param.declare value = <cond(cond, apply(:() -> index @bad), 1)>
  hlcf.return
}

kgen.generator @first_cond() -> !kgen.scalar<bool> {
  hlcf.unreachable
}

kgen.generator @later_cond() -> !kgen.scalar<bool> {
  hlcf.unreachable
}

// CHECK-LABEL: kgen.generator @comptime_if_lifts_only_first_cond
kgen.generator @comptime_if_lifts_only_first_cond() {
  // COM: A later comptime.if condition is only evaluated when the earlier
  // COM: ones are false, so hoisting it would evaluate it unconditionally.
  // CHECK-NEXT: apply *[[L0:.*]] = [{{.*}}@first_cond]()
  // CHECK-NOT: kgen.param.apply
  // CHECK: hlcf.comptime.if *[[L0]] {
  // CHECK: } elif apply({{.*}}@later_cond) {
  hlcf.comptime.if apply(:() -> !kgen.scalar<bool> @first_cond) {
    hlcf.comptime.yield
  } elif apply(:() -> !kgen.scalar<bool> @later_cond) {
    hlcf.comptime.yield
  } else {
    hlcf.comptime.yield
  }
  hlcf.return
}

// CHECK-LABEL: kgen.generator @hlcf_if_apply
kgen.generator @hlcf_if_apply(%cond: !kgen.scalar<bool>) {
  // COM: make sure that the apply is being lifted to the beginning
  // COM: of the generator since hlcf.if regions don't create
  // COM: new parameter decl scopes.

  kgen.param.declare p0 = <1>
  // CHECK: apply *[[L0:.*]] = [(index) -> index: @pass](p0)
  // CHECK: apply *[[L1:.*]] = [(index) -> index: @pass](*[[L0]])
  // CHECK: hlcf.if
  hlcf.if %cond  {
    // CHECK: constant = <*[[L1]]>
    kgen.param.constant = <apply(:(index) -> index @pass, p0)>
    kgen.param.constant = <apply(:(index) -> index @pass, apply(:(index) -> index @pass, p0))>
    hlcf.yield
  } else {
    // CHECK: constant = <*[[L1]]>
    kgen.param.constant = <apply(:(index) -> index @pass, apply(:(index) -> index @pass, p0))>
    hlcf.yield
  }

  hlcf.return
}

// CHECK-LABEL: kgen.generator @hlcf_if_in_param_if_apply
kgen.generator @hlcf_if_in_param_if_apply(%cond0: !kgen.scalar<bool>, %cond1: !kgen.scalar<bool>) {
  // COM: make sure that the apply is being lifted to the beginning
  // COM: of the paramDecl region since hlcf.if regions don't create
  // COME: new parameter decl scopes.

  kgen.param.declare p0 = <1>
  // CHECK: hlcf.comptime.if
  hlcf.comptime.if false {
    // CHECK: apply *[[L0:.*]] = [(index) -> index: @pass](p0)
    // CHECK: apply *[[L1:.*]] = [(index) -> index: @pass](*[[L0]])
    // CHECK: hlcf.if
    hlcf.if %cond0  {
      // CHECK: constant = <*[[L0]]>
      // CHECK: constant = <*[[L1]]>
      kgen.param.constant = <apply(:(index) -> index @pass, p0)>
      kgen.param.constant = <apply(:(index) -> index @pass, apply(:(index) -> index @pass, p0))>
      hlcf.yield
    } else {
      // CHECK: constant = <*[[L1]]>
      kgen.param.constant = <apply(:(index) -> index @pass, apply(:(index) -> index @pass, p0))>
      hlcf.yield
    }

    hlcf.if %cond1  {
      // CHECK: constant = <*[[L0]]>
      // CHECK: constant = <*[[L1]]>
      kgen.param.constant = <apply(:(index) -> index @pass, p0)>
      kgen.param.constant = <apply(:(index) -> index @pass, apply(:(index) -> index @pass, p0))>
      hlcf.yield
    } else {
      // CHECK: constant = <*[[L1]]>
      kgen.param.constant = <apply(:(index) -> index @pass, apply(:(index) -> index @pass, p0))>
      hlcf.yield
    }

    hlcf.comptime.yield
  } else {
    hlcf.comptime.yield
  }
  hlcf.return
}


kgen.generator @later_operand() -> !kgen.scalar<bool> {
  hlcf.unreachable
}

// CHECK-LABEL: kgen.generator @nohoist_prop_chain
kgen.generator @nohoist_prop_chain<a: scalar<bool>, x: scalar<bool>>() {
  // COM: A later chain operand runs only when the earlier ones do not decide
  // COM: the chain, so its `apply` stays inside it.
  // CHECK-NOT: apply *
  // CHECK: constant: scalar<bool> = <#kgen.prop_chain<and, [a, apply(:() -> !kgen.scalar<bool> @later_operand)]>>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [a, apply(:() -> !kgen.scalar<bool> @later_operand)]>>
  // CHECK-NOT: apply *
  // CHECK: constant: scalar<bool> = <#kgen.prop_chain<or, [a, apply(:() -> !kgen.scalar<bool> @later_operand)]>>
  kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [a, apply(:() -> !kgen.scalar<bool> @later_operand)]>>
  // COM: Nor when the chain is an operand of a value-level `and`.
  // CHECK-NOT: apply *
  // CHECK: constant: scalar<bool> = <and(x, #kgen.prop_chain<and, [a, apply(:() -> !kgen.scalar<bool> @later_operand)]>)>
  kgen.param.constant: scalar<bool> = <and(x, #kgen.prop_chain<and, [a, apply(:() -> !kgen.scalar<bool> @later_operand)]>)>
  hlcf.return
}
