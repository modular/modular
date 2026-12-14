// RUN: mo-opt %s --mgp-dynamic-memory-planning --split-input-file --allow-unregistered-dialect | FileCheck %s

// Test basic memory planning with non-overlapping lifetimes
// CHECK-LABEL: mgp.model @basic_memory_planning
mgp.model @basic_memory_planning devices [#M.device_ref<"gpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"gpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"gpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index) -> !mef.chain {
  // CHECK: } execute (%[[CHAIN:.*]]: !mef.chain, %[[CTX:.*]]: !mgp.context, %[[WEIGHTS:.*]]: !mgp.opaque<"weights_registry">, %[[GPU_DEV:.*]]: !mgp.device_context<<"gpu", 0>>, %[[SIZE:.*]]: index) -> !mef.chain {

  // These allocations should be merged into a single pool
  // CHECK: %[[HIGH_WATER:.*]], %[[OFFSETS:.*]]:2 = mgp.buffer.plan
  // CHECK: %[[POOL:.*]] = mgp.buffer.alloc %[[CHAIN]], %[[HIGH_WATER]], %[[GPU_DEV]], align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  // CHECK: %[[SLICES:.*]]:2 = mgp.buffer.bulk_slice %[[POOL]], %[[GPU_DEV]] offsets(%[[OFFSETS]]#0, %[[OFFSETS]]#1) sizes(%[[SIZE]], %[[SIZE]]) : <<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  // CHECK-NOT: mgp.buffer.slice

  %alloc0 = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  %alloc1 = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>

  // Sequential use pattern
  %ch0 = "use"(%arg0, %alloc0) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
  %ch1 = "use"(%ch0, %alloc1) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain

  mef.output %ch1 : !mef.chain
}

// -----

// Test that CPU allocations are ignored
// CHECK-LABEL: mgp.model @cpu_allocations_ignored
mgp.model @cpu_allocations_ignored devices [#M.device_ref<"cpu", 0>, #M.device_ref<"gpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"cpu", 0>>, %arg2: !mgp.device_context<<"gpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1, %arg2 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>, !mgp.device_context<<"gpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"cpu", 0>>, %arg4: !mgp.device_context<<"gpu", 0>>, %arg5: index) -> !mef.chain {
  // CHECK: } execute (%[[CHAIN:.*]]: !mef.chain, %[[CTX:.*]]: !mgp.context, %[[WEIGHTS:.*]]: !mgp.opaque<"weights_registry">, %[[CPU_DEV:.*]]: !mgp.device_context<<"cpu", 0>>, %[[GPU_DEV:.*]]: !mgp.device_context<<"gpu", 0>>, %[[SIZE:.*]]: index) -> !mef.chain {
  // GPU allocations should be planned
  // CHECK: %[[GPU_HIGH_WATER:.*]], %[[GPU_OFFSETS:.*]]:2 = mgp.buffer.plan
  // CHECK: %[[GPU_POOL:.*]] = mgp.buffer.alloc %[[CHAIN]], %[[GPU_HIGH_WATER]], %[[GPU_DEV]], align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  // CHECK: %[[GPU_SLICES:.*]]:2 = mgp.buffer.bulk_slice %[[GPU_POOL]], %[[GPU_DEV]] offsets(%[[GPU_OFFSETS]]#0, %[[GPU_OFFSETS]]#1) sizes(%[[SIZE]], %[[SIZE]]) : <<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  %gpu_alloc0 = mgp.buffer.alloc %arg0, %arg5, %arg4, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  %gpu_alloc1 = mgp.buffer.alloc %arg0, %arg5, %arg4, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>

  // CPU allocations should remain untouched
  // CHECK: %[[CPU_ALLOC:.*]] = mgp.buffer.alloc %[[CHAIN]], %[[SIZE]], %[[CPU_DEV]], align 16 : !mgp.buffer, !mgp.device_context<<"cpu", 0>>
  %cpu_alloc = mgp.buffer.alloc %arg0, %arg5, %arg3, align 16 : !mgp.buffer, !mgp.device_context<<"cpu", 0>>

  %ch0 = "use"(%arg0, %cpu_alloc) : (!mef.chain, !mgp.buffer) -> !mef.chain
  %ch1 = "use"(%arg0, %gpu_alloc0) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
  %ch2 = "use"(%ch1, %gpu_alloc1) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
  %ch3 = grt.chain.create (%ch0, %ch2)

  mef.output %ch3 : !mef.chain
}

// -----

// Test single allocation is not planned
// CHECK-LABEL: mgp.model @single_allocation_not_planned
mgp.model @single_allocation_not_planned devices [#M.device_ref<"gpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"gpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"gpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index) -> !mef.chain {
  // CHECK: } execute (%[[CHAIN:.*]]: !mef.chain, %[[CTX:.*]]: !mgp.context, %[[WEIGHTS:.*]]: !mgp.opaque<"weights_registry">, %[[GPU_DEV:.*]]: !mgp.device_context<<"gpu", 0>>, %[[SIZE:.*]]: index) -> !mef.chain {
  // Single allocation should remain as-is
  // CHECK-NOT: mgp.buffer.plan
  // CHECK: %[[SINGLE_ALLOC:.*]] = mgp.buffer.alloc %[[CHAIN]], %[[SIZE]], %[[GPU_DEV]], align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  %alloc = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>

  %ch = "use"(%arg0, %alloc) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain

  mef.output %ch : !mef.chain
}

// -----

// Test different alignments
// CHECK-LABEL: mgp.model @different_alignments
mgp.model @different_alignments devices [#M.device_ref<"gpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"gpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"gpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index) -> !mef.chain {
  // CHECK: } execute (%[[CHAIN:.*]]: !mef.chain, %[[CTX:.*]]: !mgp.context, %[[WEIGHTS:.*]]: !mgp.opaque<"weights_registry">, %[[GPU_DEV:.*]]: !mgp.device_context<<"gpu", 0>>, %[[SIZE:.*]]: index) -> !mef.chain {
  // Pool should use LCM alignment (64)
  // CHECK: %[[ALIGN_HIGH_WATER:.*]], %[[ALIGN_OFFSETS:.*]]:3 = mgp.buffer.plan
  // CHECK-SAME: alignments = [16, 32, 64]
  // CHECK: %[[ALIGN_POOL:.*]] = mgp.buffer.alloc %[[CHAIN]], %[[ALIGN_HIGH_WATER]], %[[GPU_DEV]], align 64 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  // CHECK: %[[ALIGN_SLICES:.*]]:3 = mgp.buffer.bulk_slice %[[ALIGN_POOL]], %[[GPU_DEV]] offsets(%[[ALIGN_OFFSETS]]#0, %[[ALIGN_OFFSETS]]#1, %[[ALIGN_OFFSETS]]#2) sizes(%[[SIZE]], %[[SIZE]], %[[SIZE]]) : <<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  %alloc1 = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  %alloc2 = mgp.buffer.alloc %arg0, %arg4, %arg3, align 32 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  %alloc3 = mgp.buffer.alloc %arg0, %arg4, %arg3, align 64 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>

  %ch0 = "use"(%arg0, %alloc1) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
  %ch1 = "use"(%ch0, %alloc2) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
  %ch2 = "use"(%ch1, %alloc3) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain

  mef.output %ch2 : !mef.chain
}

// -----

// Test multiple devices are handled separately
// CHECK-LABEL: mgp.model @multiple_devices
mgp.model @multiple_devices devices [#M.device_ref<"gpu", 0>, #M.device_ref<"gpu", 1>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"gpu", 0>>, %arg2: !mgp.device_context<<"gpu", 1>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1, %arg2 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"gpu", 0>>, !mgp.device_context<<"gpu", 1>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: !mgp.device_context<<"gpu", 1>>, %arg5: index) -> !mef.chain {
  // CHECK: } execute (%[[CHAIN:.*]]: !mef.chain, %[[CTX:.*]]: !mgp.context, %[[WEIGHTS:.*]]: !mgp.opaque<"weights_registry">, %[[GPU0_DEV:.*]]: !mgp.device_context<<"gpu", 0>>, %[[GPU1_DEV:.*]]: !mgp.device_context<<"gpu", 1>>, %[[SIZE:.*]]: index) -> !mef.chain {
  // Each device should get its own memory pool
  // CHECK-DAG: %[[GPU0_HIGH_WATER:.*]], %[[GPU0_OFFSETS:.*]]:2 = mgp.buffer.plan
  // CHECK-DAG: %[[GPU0_POOL:.*]] = mgp.buffer.alloc %[[CHAIN]], %[[GPU0_HIGH_WATER]], %[[GPU0_DEV]], align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  // CHECK-DAG: %[[GPU1_HIGH_WATER:.*]], %[[GPU1_OFFSETS:.*]]:2 = mgp.buffer.plan
  // CHECK-DAG: %[[GPU1_POOL:.*]] = mgp.buffer.alloc %[[CHAIN]], %[[GPU1_HIGH_WATER]], %[[GPU1_DEV]], align 16 : !mgp.buffer<<"gpu", 1>>, !mgp.device_context<<"gpu", 1>>

  %alloc0_gpu0 = mgp.buffer.alloc %arg0, %arg5, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  %alloc1_gpu0 = mgp.buffer.alloc %arg0, %arg5, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>

  %alloc0_gpu1 = mgp.buffer.alloc %arg0, %arg5, %arg4, align 16 : !mgp.buffer<<"gpu", 1>>, !mgp.device_context<<"gpu", 1>>
  %alloc1_gpu1 = mgp.buffer.alloc %arg0, %arg5, %arg4, align 16 : !mgp.buffer<<"gpu", 1>>, !mgp.device_context<<"gpu", 1>>

  // CHECK-DAG: mgp.buffer.bulk_slice %[[GPU0_POOL]], %[[GPU0_DEV]] offsets(%[[GPU0_OFFSETS]]#0, %[[GPU0_OFFSETS]]#1) sizes(%[[SIZE]], %[[SIZE]]) : <<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  // CHECK-DAG: mgp.buffer.bulk_slice %[[GPU1_POOL]], %[[GPU1_DEV]] offsets(%[[GPU1_OFFSETS]]#0, %[[GPU1_OFFSETS]]#1) sizes(%[[SIZE]], %[[SIZE]]) : <<"gpu", 1>>, !mgp.device_context<<"gpu", 1>>

  %ch0 = "use"(%arg0, %alloc0_gpu0) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
  %ch1 = "use"(%ch0, %alloc1_gpu0) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
  %ch2 = "use"(%arg0, %alloc0_gpu1) : (!mef.chain, !mgp.buffer<<"gpu", 1>>) -> !mef.chain
  %ch3 = "use"(%ch2, %alloc1_gpu1) : (!mef.chain, !mgp.buffer<<"gpu", 1>>) -> !mef.chain
  %ch4 = grt.chain.create (%ch1, %ch3)

  mef.output %ch4 : !mef.chain
}

// -----

// A GPU buffer reached only through a tensor view (tensor.create ->
// tensor.extract.buffer) must stay live until the view's consumers, not just
// the view ops. Here %allocA is used before (%ch0) and after (%ch2) %allocB's
// use (%ch1), so their lifetimes overlap and the planner must not share their
// slot: canShare stays all-zero.
// CHECK-LABEL: mgp.model @tensor_view_extends_lifetime
mgp.model @tensor_view_extends_lifetime devices [#M.device_ref<"gpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"gpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"gpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index) -> !mef.chain {
  // CHECK: mgp.buffer.plan
  // CHECK-SAME: canShare = <"0000">
  %allocA = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  %spec = mgp.tensor_spec.create : !mgp.tensor_spec<4xsi64>
  %tA = mgp.tensor.create %arg0, %allocA, %spec : !mgp.tensor<4xsi64, <"gpu", 0>>
  %bA = mgp.tensor.extract.buffer %tA : <4xsi64, <"gpu", 0>>

  %ch0 = "use"(%arg0, %bA) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
  %allocB = mgp.buffer.alloc %ch0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  %ch1 = "use"(%ch0, %allocB) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
  %ch2 = "use"(%ch1, %bA) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain

  mef.output %ch2 : !mef.chain
}

// -----

// A grt.if branch's allocations share one pool, allocated on the branch's
// chain argument.
// CHECK-LABEL: mgp.model @plan_in_control_flow_region
mgp.model @plan_in_control_flow_region devices [#M.device_ref<"gpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"gpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"gpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index, %arg5: i1) -> !mef.chain {
  // CHECK: grt.if %{{.*}} (%[[CHAIN:[^:]*]]: !mef.chain, %[[GPU_DEV:[^:]*]]: !mgp.device_context<<"gpu", 0>>, %[[SIZE:[^:]*]]: index)
  // CHECK: %[[HIGH_WATER:.*]], %[[OFFSETS:.*]]:2 = mgp.buffer.plan
  // CHECK: %[[POOL:.*]] = mgp.buffer.alloc %[[CHAIN]], %[[HIGH_WATER]], %[[GPU_DEV]], align 16
  // CHECK: mgp.buffer.bulk_slice %[[POOL]], %[[GPU_DEV]] offsets(%[[OFFSETS]]#0, %[[OFFSETS]]#1) sizes(%[[SIZE]], %[[SIZE]])
  // CHECK-NOT: mgp.buffer.alloc
  // CHECK: } else {
  %ifchain = grt.if %arg5 (%arg0: !mef.chain, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index) -> (!mef.chain) {
    %alloc0 = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
    %alloc1 = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
    %ch0 = "use"(%arg0, %alloc0) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
    %ch1 = "use"(%ch0, %alloc1) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
    mef.output %ch1 : !mef.chain
  } else {
    mef.output %arg0 : !mef.chain
  }
  mef.output %ifchain : !mef.chain
}

// -----

// An if nested in a branch plans its own block: its pool is allocated on the
// inner branch's chain, and the outer branch's single allocation is left as is.
// CHECK-LABEL: mgp.model @plan_in_nested_control_flow_region
mgp.model @plan_in_nested_control_flow_region devices [#M.device_ref<"gpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"gpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"gpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index, %arg5: i1) -> !mef.chain {
  // CHECK: grt.if %{{.*}} (%[[OUTER_CHAIN:[^:]*]]: !mef.chain
  // CHECK-NOT: mgp.buffer.plan
  // CHECK: mgp.buffer.alloc %[[OUTER_CHAIN]]
  // CHECK: grt.if %{{.*}} (%[[INNER_CHAIN:[^:]*]]: !mef.chain, %[[GPU_DEV:[^:]*]]: !mgp.device_context<<"gpu", 0>>
  // CHECK: %[[HIGH_WATER:.*]], %{{.*}}:2 = mgp.buffer.plan
  // CHECK: mgp.buffer.alloc %[[INNER_CHAIN]], %[[HIGH_WATER]], %[[GPU_DEV]], align 16
  // CHECK: mgp.buffer.bulk_slice
  // CHECK-NOT: mgp.buffer.alloc
  // CHECK: } else {
  %ifchain = grt.if %arg5 (%arg0: !mef.chain, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index, %arg5: i1) -> (!mef.chain) {
    %solo = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
    %ch0 = "use"(%arg0, %solo) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
    %inner = grt.if %arg5 (%ch0: !mef.chain, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index) -> (!mef.chain) {
      %alloc0 = mgp.buffer.alloc %ch0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
      %alloc1 = mgp.buffer.alloc %ch0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
      %ch1 = "use"(%ch0, %alloc0) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
      %ch2 = "use"(%ch1, %alloc1) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
      mef.output %ch2 : !mef.chain
    } else {
      mef.output %ch0 : !mef.chain
    }
    mef.output %inner : !mef.chain
  } else {
    mef.output %arg0 : !mef.chain
  }
  mef.output %ifchain : !mef.chain
}

// -----

// A branch with allocations on two devices gets one pool per device, each on
// its device's context.
// CHECK-LABEL: mgp.model @plan_per_device_in_control_flow_region
mgp.model @plan_per_device_in_control_flow_region devices [#M.device_ref<"gpu", 0>, #M.device_ref<"gpu", 1>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"gpu", 0>>, %arg2: !mgp.device_context<<"gpu", 1>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1, %arg2 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"gpu", 0>>, !mgp.device_context<<"gpu", 1>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: !mgp.device_context<<"gpu", 1>>, %arg5: index, %arg6: i1) -> !mef.chain {
  // CHECK: grt.if %{{.*}} (%[[CHAIN:[^:]*]]: !mef.chain, %[[GPU0:[^:]*]]: !mgp.device_context<<"gpu", 0>>, %[[GPU1:[^:]*]]: !mgp.device_context<<"gpu", 1>>
  // CHECK-DAG: mgp.buffer.alloc %[[CHAIN]], %{{.*}}, %[[GPU0]], align 16
  // CHECK-DAG: mgp.buffer.alloc %[[CHAIN]], %{{.*}}, %[[GPU1]], align 16
  // CHECK-DAG: mgp.buffer.bulk_slice %{{.*}}, %[[GPU0]]
  // CHECK-DAG: mgp.buffer.bulk_slice %{{.*}}, %[[GPU1]]
  // CHECK: } else {
  %ifchain = grt.if %arg6 (%arg0: !mef.chain, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: !mgp.device_context<<"gpu", 1>>, %arg5: index) -> (!mef.chain) {
    %a0 = mgp.buffer.alloc %arg0, %arg5, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
    %a1 = mgp.buffer.alloc %arg0, %arg5, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
    %b0 = mgp.buffer.alloc %arg0, %arg5, %arg4, align 16 : !mgp.buffer<<"gpu", 1>>, !mgp.device_context<<"gpu", 1>>
    %b1 = mgp.buffer.alloc %arg0, %arg5, %arg4, align 16 : !mgp.buffer<<"gpu", 1>>, !mgp.device_context<<"gpu", 1>>
    %ch0 = "use"(%arg0, %a0, %b0) : (!mef.chain, !mgp.buffer<<"gpu", 0>>, !mgp.buffer<<"gpu", 1>>) -> !mef.chain
    %ch1 = "use"(%ch0, %a1, %b1) : (!mef.chain, !mgp.buffer<<"gpu", 0>>, !mgp.buffer<<"gpu", 1>>) -> !mef.chain
    mef.output %ch1 : !mef.chain
  } else {
    mef.output %arg0 : !mef.chain
  }
  mef.output %ifchain : !mef.chain
}

// -----

// A grt.while body is not planned: each of its allocations stays separate.
// CHECK-LABEL: mgp.model @skip_while_body
mgp.model @skip_while_body devices [#M.device_ref<"gpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"gpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"gpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index, %arg5: i1) -> !mef.chain {
  // CHECK: grt.while
  // CHECK: } do {
  // CHECK-NOT: mgp.buffer.plan
  // CHECK-COUNT-2: mgp.buffer.alloc
  // CHECK-NOT: mgp.buffer.plan
  // CHECK: mef.output
  %ch, %dev, %size, %flag = grt.while (%arg0: !mef.chain, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index, %arg5: i1) {
    mef.output %arg0, %arg3, %arg4, %arg5, %arg5 : !mef.chain, !mgp.device_context<<"gpu", 0>>, index, i1, i1
  } do {
    %alloc0 = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
    %alloc1 = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
    %ch0 = "use"(%arg0, %alloc0) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
    %ch1 = "use"(%ch0, %alloc1) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
    mef.output %ch1, %arg3, %arg4, %arg5 : !mef.chain, !mgp.device_context<<"gpu", 0>>, index, i1
  }
  mef.output %ch : !mef.chain
}

// -----

// A grt.if in a grt.while body is not planned either.
// CHECK-LABEL: mgp.model @skip_if_in_while_body
mgp.model @skip_if_in_while_body devices [#M.device_ref<"gpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"gpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"gpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index, %arg5: i1) -> !mef.chain {
  // CHECK: grt.while
  // CHECK: } do {
  // CHECK: grt.if
  // CHECK-NOT: mgp.buffer.plan
  // CHECK-COUNT-2: mgp.buffer.alloc
  // CHECK-NOT: mgp.buffer.plan
  // CHECK: } else {
  %ch, %dev, %size, %flag = grt.while (%arg0: !mef.chain, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index, %arg5: i1) {
    mef.output %arg0, %arg3, %arg4, %arg5, %arg5 : !mef.chain, !mgp.device_context<<"gpu", 0>>, index, i1, i1
  } do {
    %inner = grt.if %arg5 (%arg0: !mef.chain, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index) -> (!mef.chain) {
      %alloc0 = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
      %alloc1 = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
      %ch0 = "use"(%arg0, %alloc0) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
      %ch1 = "use"(%ch0, %alloc1) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
      mef.output %ch1 : !mef.chain
    } else {
      mef.output %arg0 : !mef.chain
    }
    mef.output %inner, %arg3, %arg4, %arg5 : !mef.chain, !mgp.device_context<<"gpu", 0>>, index, i1
  }
  mef.output %ch : !mef.chain
}

// -----

// A buffer that a grt.if branch returns stays its own allocation, out of the
// branch's pool, so the pool does not outlive the branch.
// CHECK-LABEL: mgp.model @keep_returned_buffer_out_of_pool
mgp.model @keep_returned_buffer_out_of_pool devices [#M.device_ref<"gpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"gpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"gpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index, %arg5: i1) -> !mef.chain {
  // CHECK: grt.if %{{.*}} (%[[CHAIN:[^:]*]]: !mef.chain, %[[GPU_DEV:[^:]*]]: !mgp.device_context<<"gpu", 0>>, %[[SIZE:[^:]*]]: index)
  // CHECK: %[[HIGH_WATER:.*]], %{{.*}}:2 = mgp.buffer.plan
  // CHECK: %[[RESULT:.*]] = mgp.buffer.alloc %[[CHAIN]], %[[SIZE]], %[[GPU_DEV]], align 16
  // CHECK: %[[POOL:.*]] = mgp.buffer.alloc %[[CHAIN]], %[[HIGH_WATER]], %[[GPU_DEV]], align 16
  // CHECK: mgp.buffer.bulk_slice %[[POOL]]
  // CHECK: mef.output %{{.*}}, %[[RESULT]]
  // CHECK: } else {
  %ifchain, %out = grt.if %arg5 (%arg0: !mef.chain, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index) -> (!mef.chain, !mgp.buffer<<"gpu", 0>>) {
    %scratch0 = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
    %scratch1 = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
    %result = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
    %ch0 = "use"(%arg0, %scratch0, %scratch1, %result) : (!mef.chain, !mgp.buffer<<"gpu", 0>>, !mgp.buffer<<"gpu", 0>>, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
    mef.output %ch0, %result : !mef.chain, !mgp.buffer<<"gpu", 0>>
  } else {
    %other = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
    mef.output %arg0, %other : !mef.chain, !mgp.buffer<<"gpu", 0>>
  }
  %ch1 = "use"(%ifchain, %out) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
  mef.output %ch1 : !mef.chain
}

// -----

// A branch starts before its inputs are ready, so its pool waits for the
// chains of the first op that uses it.
// CHECK-LABEL: mgp.model @defer_branch_pool_to_first_use
mgp.model @defer_branch_pool_to_first_use devices [#M.device_ref<"gpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"gpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"gpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index, %arg5: i1) -> !mef.chain {
  // CHECK: grt.if %{{.*}} (%[[CHAIN:[^:]*]]: !mef.chain, %[[GPU_DEV:[^:]*]]: !mgp.device_context<<"gpu", 0>>, %{{[^:]*}}: index)
  // CHECK: %[[HIGH_WATER:.*]], %{{.*}}:2 = mgp.buffer.plan
  // CHECK: %[[READY:.*]] = "produce"(%[[CHAIN]])
  // CHECK: %[[GATE:.*]] = grt.chain.create (%[[CHAIN]], %[[READY]])
  // CHECK: %[[POOL:.*]] = mgp.buffer.alloc %[[GATE]], %[[HIGH_WATER]], %[[GPU_DEV]], align 16
  // CHECK: mgp.buffer.bulk_slice %[[POOL]]
  // CHECK: "use"(%[[READY]]
  %ifchain = grt.if %arg5 (%arg0: !mef.chain, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index) -> (!mef.chain) {
    %ready = "produce"(%arg0) : (!mef.chain) -> !mef.chain
    %scratch0 = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
    %scratch1 = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
    %ch0 = "use"(%ready, %scratch0, %scratch1) : (!mef.chain, !mgp.buffer<<"gpu", 0>>, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
    mef.output %ch0 : !mef.chain
  } else {
    mef.output %arg0 : !mef.chain
  }
  mef.output %ifchain : !mef.chain
}

// -----

// A chain computed from a pool buffer does not gate the pool.
// CHECK-LABEL: mgp.model @branch_pool_ignores_chain_from_pool
mgp.model @branch_pool_ignores_chain_from_pool devices [#M.device_ref<"gpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"gpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"gpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index, %arg5: i1) -> !mef.chain {
  // CHECK: grt.if %{{.*}} (%[[CHAIN:[^:]*]]: !mef.chain, %[[GPU_DEV:[^:]*]]: !mgp.device_context<<"gpu", 0>>, %{{[^:]*}}: index)
  // CHECK: %[[HIGH_WATER:.*]], %[[OFFSETS:.*]]:2 = mgp.buffer.plan
  // CHECK: %[[POOL:.*]] = mgp.buffer.alloc %[[CHAIN]], %[[HIGH_WATER]], %[[GPU_DEV]], align 16
  // CHECK: %[[SLICES:.*]]:2 = mgp.buffer.bulk_slice %[[POOL]]
  // CHECK: %[[READ:.*]] = "read"(%[[SLICES]]#0)
  // CHECK: "use"(%[[READ]]
  %ifchain = grt.if %arg5 (%arg0: !mef.chain, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index) -> (!mef.chain) {
    %scratch0 = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
    %scratch1 = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
    %read = "read"(%scratch0) : (!mgp.buffer<<"gpu", 0>>) -> !mef.chain
    %ch0 = "use"(%read, %scratch0, %scratch1) : (!mef.chain, !mgp.buffer<<"gpu", 0>>, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
    mef.output %ch0 : !mef.chain
  } else {
    mef.output %arg0 : !mef.chain
  }
  mef.output %ifchain : !mef.chain
}

// -----

// Two devices that run the same ops get the same plan, even though the join
// lists GPU 0's uses in the opposite order from GPU 1's.
// CHECK-LABEL: mgp.model @devices_get_identical_plans
mgp.model @devices_get_identical_plans devices [#M.device_ref<"gpu", 0>, #M.device_ref<"gpu", 1>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"gpu", 0>>, %arg2: !mgp.device_context<<"gpu", 1>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1, %arg2 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"gpu", 0>>, !mgp.device_context<<"gpu", 1>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: !mgp.device_context<<"gpu", 1>>, %arg5: index, %arg6: index) -> !mef.chain {
  // CHECK: mgp.buffer.plan[[PLAN:\(.*]]
  // CHECK: mgp.buffer.plan[[PLAN]]
  %a0 = mgp.buffer.alloc %arg0, %arg5, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  %b0 = mgp.buffer.alloc %arg0, %arg6, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  %a1 = mgp.buffer.alloc %arg0, %arg5, %arg4, align 16 : !mgp.buffer<<"gpu", 1>>, !mgp.device_context<<"gpu", 1>>
  %b1 = mgp.buffer.alloc %arg0, %arg6, %arg4, align 16 : !mgp.buffer<<"gpu", 1>>, !mgp.device_context<<"gpu", 1>>

  %ca0 = "use"(%arg0, %a0) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
  %cb0 = "use"(%arg0, %b0) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
  %ca1 = "use"(%arg0, %a1) : (!mef.chain, !mgp.buffer<<"gpu", 1>>) -> !mef.chain
  %cb1 = "use"(%arg0, %b1) : (!mef.chain, !mgp.buffer<<"gpu", 1>>) -> !mef.chain
  %join = grt.chain.create (%cb0, %ca0, %ca1, %cb1)

  mef.output %join : !mef.chain
}

// -----

// A size computed by a routine from scalars alone is plannable: the routine
// body is isolated, so the size does not depend on any buffer's contents.
// CHECK-LABEL: mgp.model @routine_sized_alloc_planned
mgp.model @routine_sized_alloc_planned devices [#M.device_ref<"cpu", 0>, #M.device_ref<"gpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"cpu", 0>>, %arg2: !mgp.device_context<<"gpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1, %arg2 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>, !mgp.device_context<<"gpu", 0>>
} execute (
  %arg0: !mef.chain,
  %arg1: !mgp.context,
  %arg2: !mgp.opaque<"weights_registry">,
  %arg3: !mgp.device_context<<"cpu", 0>>,
  %arg4: !mgp.device_context<<"gpu", 0>>,
  %arg5: index
) -> !mef.chain {
  // CHECK: } execute (%[[CHAIN:.*]]: !mef.chain, %[[CTX:.*]]: !mgp.context, %[[WEIGHTS:.*]]: !mgp.opaque<"weights_registry">, %[[CPU_DEV:.*]]: !mgp.device_context<<"cpu", 0>>, %[[GPU_DEV:.*]]: !mgp.device_context<<"gpu", 0>>, %[[SIZE:.*]]: index) -> !mef.chain {
  // CHECK: %[[HIGH_WATER:.*]], %[[OFFSETS:.*]]:2 = mgp.buffer.plan
  // CHECK: %[[POOL:.*]] = mgp.buffer.alloc %[[CHAIN]], %[[HIGH_WATER]], %[[GPU_DEV]], align 16
  // CHECK: %[[SLICES:.*]]:2 = mgp.buffer.bulk_slice %[[POOL]], %[[GPU_DEV]] offsets(%[[OFFSETS]]#0, %[[OFFSETS]]#1) sizes(%[[SIZE]], %[[ROUTINE_SIZE:.*]]) : <<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  // CHECK: %[[ROUTINE:.*]]:2 = mogg.routine.async
  // CHECK: %[[ROUTINE_SIZE]] = index.casts
  // CHECK-NOT: mgp.buffer.alloc
  %dim = index.casts %arg5 : index to si64
  %scalar = pop.cast_from_builtin %dim : si64 to !kgen.scalar<si64>
  %routine:2 = mogg.routine.async dispatch(deferred) <workspace_size>(%arg0, %scalar, %arg3) : (%a: !mef.chain, %b: !kgen.scalar<si64>, %c: !mgp.device_context<<"cpu", 0>>) -> (!mef.chain, !kgen.scalar<si64>) {
    %u = mogg.async.unpack(%b) : !kgen.scalar<si64>
    %ready = mogg.async.ready
    %p = mogg.async.pack(%u) : !kgen.scalar<si64>
    mogg.output %ready, %p : !mef.chain, !mogg.async<!kgen.scalar<si64>>
  } inOutSignature = <"i.."> {device = #M.device_ref<"cpu", 0>}
  %size_i64 = pop.cast_to_builtin %routine#1 : !kgen.scalar<si64> to si64
  %size = index.casts %size_i64 : si64 to index

  %alloc0 = mgp.buffer.alloc %arg0, %arg5, %arg4, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  %alloc1 = mgp.buffer.alloc %routine#0, %size, %arg4, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>

  %ch0 = "use"(%arg0, %alloc0) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
  %ch1 = "use"(%ch0, %alloc1) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain

  mef.output %ch1 : !mef.chain
}

// -----

// A routine that takes a buffer or tensor may read it, so its result is
// data-dependent and the allocation it sizes stays out of the pool.
// CHECK-LABEL: mgp.model @routine_with_buffer_operand_not_planned
mgp.model @routine_with_buffer_operand_not_planned devices [#M.device_ref<"cpu", 0>, #M.device_ref<"gpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"cpu", 0>>, %arg2: !mgp.device_context<<"gpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1, %arg2 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>, !mgp.device_context<<"gpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"cpu", 0>>, %arg4: !mgp.device_context<<"gpu", 0>>, %arg5: index, %arg6: !mgp.buffer<<"gpu", 0>>) -> !mef.chain {
  // CHECK-NOT: mgp.buffer.plan
  %dim = index.casts %arg5 : index to si64
  %scalar = pop.cast_from_builtin %dim : si64 to !kgen.scalar<si64>
  %routine:2 = mogg.routine.async dispatch(deferred) <data_dependent_size>(%arg0, %scalar, %arg6) : (%a: !mef.chain, %b: !kgen.scalar<si64>, %c: !mgp.buffer<<"gpu", 0>>) -> (!mef.chain, !kgen.scalar<si64>) {
    %u = mogg.async.unpack(%b) : !kgen.scalar<si64>
    %ready = mogg.async.ready
    %p = mogg.async.pack(%u) : !kgen.scalar<si64>
    mogg.output %ready, %p : !mef.chain, !mogg.async<!kgen.scalar<si64>>
  } inOutSignature = <"i.."> {device = #M.device_ref<"cpu", 0>}
  %size_i64 = pop.cast_to_builtin %routine#1 : !kgen.scalar<si64> to si64
  %size = index.casts %size_i64 : si64 to index

  %alloc0 = mgp.buffer.alloc %arg0, %arg5, %arg4, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  %alloc1 = mgp.buffer.alloc %routine#0, %size, %arg4, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>

  %ch0 = "use"(%arg0, %alloc0) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
  %ch1 = "use"(%ch0, %alloc1) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain

  mef.output %ch1 : !mef.chain
}

// -----

// A routine whose result is a buffer or tensor does not count as trivial, so a
// size derived from what it returns stays out of the pool.
// CHECK-LABEL: mgp.model @routine_with_buffer_result_not_planned
mgp.model @routine_with_buffer_result_not_planned devices [#M.device_ref<"gpu", 0>] init (%arg0: !mgp.opaque<"weights_registry">, %arg1: !mgp.device_context<<"gpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"gpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.opaque<"weights_registry">, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index) -> !mef.chain {
  // CHECK-NOT: mgp.buffer.plan
  %dim = index.casts %arg4 : index to si64
  %scalar = pop.cast_from_builtin %dim : si64 to !kgen.scalar<si64>
  %routine:2 = mogg.routine.async dispatch(deferred) <tensor_result>(%arg0, %scalar, %arg3) : (%a: !mef.chain, %b: !kgen.scalar<si64>, %c: !mgp.device_context<<"gpu", 0>>) -> (!mef.chain, !mgp.tensor<2x3xf32, <"gpu", 0>>) {
    %u = mogg.async.unpack(%b) : !kgen.scalar<si64>
    %ready = mogg.async.ready
    %t = "test.tensor"(%u) : (!kgen.scalar<si64>) -> !mgp.tensor<2x3xf32, <"gpu", 0>>
    %p = mogg.async.pack(%t) : !mgp.tensor<2x3xf32, <"gpu", 0>>
    mogg.output %ready, %p : !mef.chain, !mogg.async<!mgp.tensor<2x3xf32, <"gpu", 0>>>
  } inOutSignature = <"i.."> {device = #M.device_ref<"gpu", 0>}
  %spec = mgp.tensor.extract.tensor_spec %routine#1 : <2x3xf32, <"gpu", 0>>
  %size = mgp.tensor_spec.get_dim[0] %spec : !mgp.tensor_spec<2x3xf32>

  %alloc0 = mgp.buffer.alloc %arg0, %arg4, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>
  %alloc1 = mgp.buffer.alloc %routine#0, %size, %arg3, align 16 : !mgp.buffer<<"gpu", 0>>, !mgp.device_context<<"gpu", 0>>

  %ch0 = "use"(%arg0, %alloc0) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain
  %ch1 = "use"(%ch0, %alloc1) : (!mef.chain, !mgp.buffer<<"gpu", 0>>) -> !mef.chain

  mef.output %ch1 : !mef.chain
}
