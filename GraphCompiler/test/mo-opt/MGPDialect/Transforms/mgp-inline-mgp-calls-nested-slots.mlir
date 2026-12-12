// RUN: mo-opt %s --mgp-inline-mgp-calls | FileCheck %s

// A caller's context must hold the slots of every model inlined into it,
// including the models its callees inlined first.

// CHECK-LABEL: mgp.model @outer
// CHECK: %[[CTX:.*]] = mgp.context.create 3
// CHECK-DAG: mgp.runtime.create %{{.*}}, %[[CTX]][0]
// CHECK-DAG: mgp.runtime.create %{{.*}}, %[[CTX]][1]
// CHECK-DAG: mgp.runtime.create %{{.*}}, %[[CTX]][2]
// CHECK: execute
// CHECK: aRuntimeSlot = 0 : ui64, {{.*}}dSummary = "outer_op"
// CHECK: aRuntimeSlot = 1 : ui64, {{.*}}dSummary = "middle_op"
// CHECK: aRuntimeSlot = 2 : ui64, {{.*}}dSummary = "inner_op"
// CHECK-NOT: mgp.call

module {
    mgp.model @inner subgraph devices [#M.device_ref<"cpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"cpu", 0>>) {
        %0 = grt.chain.create ()
        %1 = mgp.context.create 1
        %2 = mgp.runtime.create %0, %1[0]
        mef.output %2, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>
    } execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"cpu", 0>>, %input : !mgp.tensor<4xf32>, %idx: index) -> (!mef.chain, !mgp.tensor<4xf32>) {
        %out = "mgp.generic.execute"(%arg1, %arg0, %input) {aRuntimeSlot = 0 : ui64, bModuleIndex = 0 : ui64, cFunctionIndex = 0 : ui64, dSummary = "inner_op", eIsAsync = false, fConstantResource = []} : (!mgp.context, !mef.chain, !mgp.tensor<4xf32>) -> !mgp.tensor<4xf32>
        mef.output %arg0, %out : !mef.chain, !mgp.tensor<4xf32>
    }

    mgp.model @middle subgraph devices [#M.device_ref<"cpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"cpu", 0>>) {
        %0 = grt.chain.create ()
        %1 = mgp.context.create 1
        %2 = mgp.runtime.create %0, %1[0]
        mef.output %2, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>
    } execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"cpu", 0>>, %input : !mgp.tensor<4xf32>, %idx: index) -> (!mef.chain, !mgp.tensor<4xf32>) {
        %pre = "mgp.generic.execute"(%arg1, %arg0, %input) {aRuntimeSlot = 0 : ui64, bModuleIndex = 0 : ui64, cFunctionIndex = 0 : ui64, dSummary = "middle_op", eIsAsync = false, fConstantResource = []} : (!mgp.context, !mef.chain, !mgp.tensor<4xf32>) -> !mgp.tensor<4xf32>
        %ch, %res = mgp.call @inner(%arg0, %arg1, %arg2, %arg3, %pre) : (!mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>, !mgp.tensor<4xf32>) -> (!mef.chain, !mgp.tensor<4xf32>)
        mef.output %ch, %res : !mef.chain, !mgp.tensor<4xf32>
    }

    mgp.model @outer devices [#M.device_ref<"cpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"cpu", 0>>) {
        %0 = grt.chain.create ()
        %1 = mgp.context.create 1
        %2 = mgp.runtime.create %0, %1[0]
        mef.output %2, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>
    } execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"cpu", 0>>, %input : !mgp.tensor<4xf32>) -> (!mef.chain, !mgp.tensor<4xf32>) {
        %pre = "mgp.generic.execute"(%arg1, %arg0, %input) {aRuntimeSlot = 0 : ui64, bModuleIndex = 0 : ui64, cFunctionIndex = 0 : ui64, dSummary = "outer_op", eIsAsync = false, fConstantResource = []} : (!mgp.context, !mef.chain, !mgp.tensor<4xf32>) -> !mgp.tensor<4xf32>
        %ch, %res = mgp.call @middle(%arg0, %arg1, %arg2, %arg3, %pre) : (!mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>, !mgp.tensor<4xf32>) -> (!mef.chain, !mgp.tensor<4xf32>)
        mef.output %ch, %res : !mef.chain, !mgp.tensor<4xf32>
    }
}
