// RUN: mo-opt %s --mgp-sink-cached-reads-into-control-flow --allow-unregistered-dialect --split-input-file | FileCheck %s

// A cached buffer that a branch uses is read in that branch, on the context
// and chain the if now takes, and the read before the if is erased.
// CHECK-LABEL: mgp.model @read_in_branch
mgp.model @read_in_branch devices [#M.device_ref<"gpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"gpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"gpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: i1) -> !mef.chain {
  %idx = index.constant 1
  %buf = mgp.buffer.get_cached %arg0, %arg1[%idx] : !mgp.buffer<<"gpu", 0>>
  // CHECK-NOT: mgp.buffer.get_cached
  // CHECK: grt.if %{{.*}} (%[[CHAIN:[^:]*]]: !mef.chain, %[[CTX:[^:]*]]: !mgp.context) -> !mef.chain {
  // CHECK-NEXT: %[[IDX:.*]] = index.constant 1
  // CHECK-NEXT: %[[BUF:.*]] = mgp.buffer.get_cached %[[CHAIN]], %[[CTX]][%[[IDX]]]
  // CHECK-NEXT: "use"(%[[CHAIN]], %[[BUF]])
  // CHECK: } else {
  // CHECK-NOT: mgp.buffer.get_cached
  // CHECK: mef.output
  %r = grt.if %arg4 (%arg0: !mef.chain, %buf: !mgp.buffer<<"gpu", 0>>) -> (!mef.chain) {
    %c = "use"(%arg0, %buf) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
    mef.output %c : !mef.chain
  } else {
    mef.output %arg0 : !mef.chain
  }
  mef.output %r : !mef.chain
}

// -----

// A read that is also used after the if stays there as well.
// CHECK-LABEL: mgp.model @read_also_used_after_if
mgp.model @read_also_used_after_if devices [#M.device_ref<"gpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"gpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"gpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: i1) -> !mef.chain {
  %idx = index.constant 1
  // CHECK: %[[OUTER:.*]] = mgp.buffer.get_cached
  // CHECK: grt.if
  // CHECK: mgp.buffer.get_cached
  // CHECK: } else {
  // CHECK: "use"(%{{.*}}, %[[OUTER]])
  %buf = mgp.buffer.get_cached %arg0, %arg1[%idx] : !mgp.buffer<<"gpu", 0>>
  %r = grt.if %arg4 (%arg0: !mef.chain, %buf: !mgp.buffer<<"gpu", 0>>) -> (!mef.chain) {
    %c = "use"(%arg0, %buf) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
    mef.output %c : !mef.chain
  } else {
    mef.output %arg0 : !mef.chain
  }
  %d = "use"(%r, %buf) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
  mef.output %d : !mef.chain
}

// -----

// A read moves into a branch, then into the if nested in that branch.
// CHECK-LABEL: mgp.model @read_in_nested_branch
mgp.model @read_in_nested_branch devices [#M.device_ref<"gpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"gpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"gpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: i1) -> !mef.chain {
  %idx = index.constant 1
  %buf = mgp.buffer.get_cached %arg0, %arg1[%idx] : !mgp.buffer<<"gpu", 0>>
  // CHECK-NOT: mgp.buffer.get_cached
  // CHECK: grt.if
  // CHECK-NOT: mgp.buffer.get_cached
  // CHECK: grt.if %{{.*}} (%[[CHAIN:[^:]*]]: !mef.chain, %[[CTX:[^:]*]]: !mgp.context) -> !mef.chain {
  // CHECK-NEXT: %[[IDX:.*]] = index.constant 1
  // CHECK-NEXT: mgp.buffer.get_cached %[[CHAIN]], %[[CTX]][%[[IDX]]]
  %r = grt.if %arg4 (%arg0: !mef.chain, %arg4: i1, %buf: !mgp.buffer<<"gpu", 0>>) -> (!mef.chain) {
    %inner = grt.if %arg4 (%arg0: !mef.chain, %buf: !mgp.buffer<<"gpu", 0>>) -> (!mef.chain) {
      %c = "use"(%arg0, %buf) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
      mef.output %c : !mef.chain
    } else {
      mef.output %arg0 : !mef.chain
    }
    mef.output %inner : !mef.chain
  } else {
    mef.output %arg0 : !mef.chain
  }
  mef.output %r : !mef.chain
}
