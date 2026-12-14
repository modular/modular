// RUN: mo-opt %s --split-input-file --mgp-inline-mgp-calls | FileCheck %s

// Each case inlines a one-slot subgraph into a one-slot caller. Every op that
// addresses a context slot must land in the caller's slot 1. Ops that take the
// slot as an attribute are offset by the inliner. Ops that take it as an index
// operand add the subgraph index, which the call site passes as the trailing
// operand.

// CHECK-LABEL: mgp.model @module_load
// CHECK: %[[CTX:.*]] = mgp.context.create 2
// CHECK-DAG: mgp.runtime.create %{{.*}}, %[[CTX]][0]
// CHECK-DAG: mgp.runtime.create %{{.*}}, %[[CTX]][1]
// CHECK-DAG: mgp.module.load %{{.*}}, %[[CTX]][1] [0], #M<multiline["sub"]>
// CHECK: execute
// CHECK-NOT: mgp.call

mgp.model @sub subgraph devices [#M.device_ref<"cpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"cpu", 0>>) {
    %0 = grt.chain.create ()
    %1 = mgp.context.create 1
    %2 = mgp.runtime.create %0, %1[0]
    %3 = mgp.module.load %2, %1[0][0], #M<multiline["sub"]>, ["f"], [] device <"cpu", 0>
    mef.output %3, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"cpu", 0>>, %idx: index) -> !mef.chain {
    mef.output %arg0 : !mef.chain
}

mgp.model @module_load devices [#M.device_ref<"cpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"cpu", 0>>) {
    %0 = grt.chain.create ()
    %1 = mgp.context.create 1
    %2 = mgp.runtime.create %0, %1[0]
    mef.output %2, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"cpu", 0>>) -> !mef.chain {
    %off = index.constant 1
    %ch = mgp.call @sub(%arg0, %arg1, %arg2, %arg3, %off) isGlobalizedIndex = true : (!mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>, index) -> !mef.chain
    mef.output %ch : !mef.chain
}

// -----

// CHECK-LABEL: mgp.model @buffer_cache
// CHECK: %[[CTX:.*]] = mgp.context.create 2
// CHECK-DAG: mgp.runtime.create %{{.*}}, %[[CTX]][0]
// CHECK-DAG: mgp.buffer.cache %{{.*}}, %[[CTX]][1], %{{.*}}
// CHECK: execute
// CHECK-NOT: mgp.call

mgp.model @sub subgraph devices [#M.device_ref<"cpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"cpu", 0>>) {
    %0 = grt.chain.create ()
    %1 = mgp.context.create 1
    %size = index.constant 16
    %buf = mgp.buffer.alloc %0, %size, %arg1 : !mgp.buffer<<"cpu", 0>>, !mgp.device_context<<"cpu", 0>>
    %2 = mgp.buffer.cache %0, %1[0], %buf : (!mef.chain, !mgp.context, !mgp.buffer<<"cpu", 0>>) -> !mef.chain
    mef.output %2, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"cpu", 0>>, %idx: index) -> !mef.chain {
    mef.output %arg0 : !mef.chain
}

mgp.model @buffer_cache devices [#M.device_ref<"cpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"cpu", 0>>) {
    %0 = grt.chain.create ()
    %1 = mgp.context.create 1
    %2 = mgp.runtime.create %0, %1[0]
    mef.output %2, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"cpu", 0>>) -> !mef.chain {
    %off = index.constant 1
    %ch = mgp.call @sub(%arg0, %arg1, %arg2, %arg3, %off) isGlobalizedIndex = true : (!mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>, index) -> !mef.chain
    mef.output %ch : !mef.chain
}

// -----

// CHECK-LABEL: mgp.model @buffer_get_cached
// CHECK: mgp.context.create 2
// CHECK: execute
// CHECK-DAG: %[[LOCAL:.*]] = index.constant 0
// CHECK-DAG: %[[OFF:.*]] = index.constant 1
// CHECK: %[[SLOT:.*]] = index.add %[[LOCAL]], %[[OFF]]
// CHECK: mgp.buffer.get_cached %{{.*}}, %{{.*}}[%[[SLOT]]]
// CHECK-NOT: mgp.call

mgp.model @sub subgraph devices [#M.device_ref<"cpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"cpu", 0>>) {
    %0 = grt.chain.create ()
    %1 = mgp.context.create 1
    mef.output %0, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"cpu", 0>>, %idx: index) -> (!mef.chain, !mgp.buffer<<"cpu", 0>>) {
    %local = index.constant 0
    %slot = index.add %local, %idx
    %buf = mgp.buffer.get_cached %arg0, %arg1[%slot] : !mgp.buffer<<"cpu", 0>>
    mef.output %arg0, %buf : !mef.chain, !mgp.buffer<<"cpu", 0>>
}

mgp.model @buffer_get_cached devices [#M.device_ref<"cpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"cpu", 0>>) {
    %0 = grt.chain.create ()
    %1 = mgp.context.create 1
    %2 = mgp.runtime.create %0, %1[0]
    mef.output %2, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"cpu", 0>>) -> (!mef.chain, !mgp.buffer<<"cpu", 0>>) {
    %off = index.constant 1
    %ch, %buf = mgp.call @sub(%arg0, %arg1, %arg2, %arg3, %off) isGlobalizedIndex = true : (!mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>, index) -> (!mef.chain, !mgp.buffer<<"cpu", 0>>)
    mef.output %ch, %buf : !mef.chain, !mgp.buffer<<"cpu", 0>>
}

// -----

// CHECK-LABEL: mgp.model @int_cache
// CHECK: %[[CTX:.*]] = mgp.context.create 2
// CHECK-DAG: mgp.runtime.create %{{.*}}, %[[CTX]][0]
// CHECK-DAG: mgp.int.cache %{{.*}}, %[[CTX]][1], %{{.*}}
// CHECK: execute
// CHECK-NOT: mgp.call

mgp.model @sub subgraph devices [#M.device_ref<"cpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"cpu", 0>>) {
    %0 = grt.chain.create ()
    %1 = mgp.context.create 1
    %c42 = index.constant 42
    %2 = mgp.int.cache %0, %1[0], %c42
    mef.output %2, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"cpu", 0>>, %idx: index) -> !mef.chain {
    mef.output %arg0 : !mef.chain
}

mgp.model @int_cache devices [#M.device_ref<"cpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"cpu", 0>>) {
    %0 = grt.chain.create ()
    %1 = mgp.context.create 1
    %2 = mgp.runtime.create %0, %1[0]
    mef.output %2, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"cpu", 0>>) -> !mef.chain {
    %off = index.constant 1
    %ch = mgp.call @sub(%arg0, %arg1, %arg2, %arg3, %off) isGlobalizedIndex = true : (!mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>, index) -> !mef.chain
    mef.output %ch : !mef.chain
}

// -----

// CHECK-LABEL: mgp.model @int_get_cached
// CHECK: mgp.context.create 2
// CHECK: execute
// CHECK-DAG: %[[LOCAL:.*]] = index.constant 0
// CHECK-DAG: %[[OFF:.*]] = index.constant 1
// CHECK: %[[SLOT:.*]] = index.add %[[LOCAL]], %[[OFF]]
// CHECK: mgp.int.get_cached %{{.*}}, %{{.*}}[%[[SLOT]]]
// CHECK-NOT: mgp.call

mgp.model @sub subgraph devices [#M.device_ref<"cpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"cpu", 0>>) {
    %0 = grt.chain.create ()
    %1 = mgp.context.create 1
    mef.output %0, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"cpu", 0>>, %idx: index) -> (!mef.chain, index) {
    %local = index.constant 0
    %slot = index.add %local, %idx
    %val = mgp.int.get_cached %arg0, %arg1[%slot]
    mef.output %arg0, %val : !mef.chain, index
}

mgp.model @int_get_cached devices [#M.device_ref<"cpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"cpu", 0>>) {
    %0 = grt.chain.create ()
    %1 = mgp.context.create 1
    %2 = mgp.runtime.create %0, %1[0]
    mef.output %2, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"cpu", 0>>) -> (!mef.chain, index) {
    %off = index.constant 1
    %ch, %val = mgp.call @sub(%arg0, %arg1, %arg2, %arg3, %off) isGlobalizedIndex = true : (!mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>, index) -> (!mef.chain, index)
    mef.output %ch, %val : !mef.chain, index
}
