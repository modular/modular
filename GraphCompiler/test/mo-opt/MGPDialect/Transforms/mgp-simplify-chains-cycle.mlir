// RUN: mo-opt %s --allow-unregistered-dialect --mgp-simplify-chains --verify-diagnostics

mgp.model @gating_cycle devices [#M.device_ref<"cpu", 0>] init (%weights: !mgp.opaque<"weights_registry">, %cpu: !mgp.device_context<<"cpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 0
  mef.output %0, %1, %weights, %cpu : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>
} execute (%ch0: !mef.chain, %arg1: !mgp.context, %weights: !mgp.opaque<"weights_registry">, %cpu: !mgp.device_context<<"cpu", 0>>) -> !mef.chain {
  // expected-note @below {{cycle continues here}}
  %a = "some.op"(%b) : (!mef.chain) -> !mef.chain
  // expected-error @below {{dataflow cycle in gating operands}}
  %b = "some.op"(%a) : (!mef.chain) -> !mef.chain
  %c = grt.chain.create (%a, %ch0)
  mef.output %c : !mef.chain
}
