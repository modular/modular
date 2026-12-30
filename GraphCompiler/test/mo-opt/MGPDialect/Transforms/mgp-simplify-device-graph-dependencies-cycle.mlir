// RUN: mo-opt %s --allow-unregistered-dialect --mgp-simplify-device-graph-dependencies --verify-diagnostics

// The execute region is a graph region, so a dependency edge may precede its
// definition and form a cycle. No topological order exists, so the pass reports
// the cycle instead of eliminating edges.
mgp.model @dependency_cycle devices [#M.device_ref<"cpu", 0>] init (%weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 0
  mef.output %0, %1, %weights, %cpu : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"cpu", 0>>
} execute (%ch0: !mef.chain, %arg1: !mgp.context, %weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) -> !mef.chain {
  %b = "test.builder"() : () -> !mgp.device_graph.builder
  // expected-error @below {{dataflow cycle in device graph dependencies}}
  %na = mgp.device_graph.dependencies builder(%b) dependencies(%nb) {
  ^bb0(%builder: !mgp.device_graph.builder):
    "test.record"(%builder) : (!mgp.device_graph.builder) -> ()
    mgp.device_graph.dependencies.yield
  }
  // expected-note @below {{cycle continues here}}
  %nb = mgp.device_graph.dependencies builder(%b) dependencies(%na) {
  ^bb0(%builder: !mgp.device_graph.builder):
    "test.record"(%builder) : (!mgp.device_graph.builder) -> ()
    mgp.device_graph.dependencies.yield
  }
  "test.keep"(%na) : (!mgp.device_graph.node) -> ()
  mef.output %ch0 : !mef.chain
}
