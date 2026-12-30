// RUN: mo-opt %s --split-input-file --allow-unregistered-dialect --canonicalize="test-convergence=true" | FileCheck %s

// The run fails when a pattern reports a change it did not make.

// CHECK-LABEL: mgp.model @chain_empty
mgp.model @chain_empty devices [#M.device_ref<"cpu", 0>] init (%weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 0
  mef.output %0, %1, %weights, %cpu : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"cpu", 0>>
// CHECK: execute (%[[ARG0:.*]]: !mef.chain,
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) -> !mef.chain {
  %ch1 = grt.chain.create ()
  %ch2 = grt.chain.create (%arg0)
  %ch3 = grt.chain.create (%ch1, %ch2)
  %ch4 = grt.chain.create (%ch3)
  // CHECK-NEXT: mef.output %[[ARG0]] : !mef.chain
  mef.output %ch3 : !mef.chain
}

// -----

// CHECK-LABEL: mgp.model @fold_true_assert
mgp.model @fold_true_assert devices [#M.device_ref<"cpu", 0>] init (%arg0: !mgp.weights_registry, %arg1: !mgp.device_context<<"cpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  %2 = mgp.runtime.create %0, %1[1]
  mef.output %2, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"cpu", 0>>
// CHECK: execute (%[[ARG0:.*]]: !mef.chain,
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.weights_registry, %arg3: !mgp.device_context<<"cpu", 0>>) -> (!mef.chain) {
  %true = index.bool.constant true
  %assert = mgp.assert %true, "Tensor type mismatch for argument 0: Expected shape: [2,4]"
  %chain = grt.chain.create (%arg0, %assert)
  // CHECK-NEXT: mef.output %[[ARG0]] : !mef.chain
  mef.output %chain : !mef.chain
}

// -----

// CHECK-LABEL: mgp.model @fold_buffer_get_size_constant
mgp.model @fold_buffer_get_size_constant devices [#M.device_ref<"cpu", 0>] init (%arg0: !mgp.weights_registry, %arg1: !mgp.device_context<<"cpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  %2 = mgp.runtime.create %0, %1[1]
  mef.output %2, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"cpu", 0>>
// CHECK: execute (%[[ARG0:.*]]: !mef.chain,
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.weights_registry, %arg3: !mgp.device_context<<"cpu", 0>>) -> (!mef.chain, index) {
  %buf0 = mgp.buffer.constant dense_resource<resource> : !M.aligned_bytes<4, align 128>
  // CHECK: %[[SIZE:.*]] = index.constant 4
  %size = mgp.buffer.get_size %arg0, %buf0 : !mgp.buffer
  // CHECK: mef.output %[[ARG0]], %[[SIZE]] : !mef.chain, index
  mef.output %arg0, %size : !mef.chain, index
}

// -----

// CHECK-LABEL: mgp.model @fold_buffer_get_size_alloc
mgp.model @fold_buffer_get_size_alloc devices [#M.device_ref<"cpu", 0>] init (%arg0: !mgp.weights_registry, %arg1: !mgp.device_context<<"cpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  %2 = mgp.runtime.create %0, %1[1]
  mef.output %2, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"cpu", 0>>
// CHECK: execute (%[[ARG0:.*]]: !mef.chain,
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.weights_registry, %arg3: !mgp.device_context<<"cpu", 0>>) -> (!mef.chain, index) {
  %alloc_size = index.constant 4
  %buf0 = mgp.buffer.alloc %arg0, %alloc_size, %arg3 : !mgp.buffer, !mgp.device_context<<"cpu", 0>>
  // CHECK: %[[SIZE:.*]] = index.constant 4
  %size = mgp.buffer.get_size %arg0, %buf0 : !mgp.buffer
  // CHECK: mef.output %[[ARG0]], %[[SIZE]] : !mef.chain, index
  mef.output %arg0, %size : !mef.chain, index
}

// -----

// Constant sizes move into staticOffsets: 0 and align(100, 16) = 112, using
// 312 bytes. Their offsets come first in the results, so the uses are
// remapped.

// CHECK-LABEL: mgp.model @buffer_plan_constant_and_dynamic
mgp.model @buffer_plan_constant_and_dynamic devices [#M.device_ref<"cpu", 0>] init (%weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) {
  %ch0 = grt.chain.create ()
  %ctx = mgp.context.create 0
  mef.output %ch0, %ctx, %weights, %cpu : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"cpu", 0>>
} execute (%ch0: !mef.chain, %ctx: !mgp.context, %weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>, %dynamic_size: index) -> (!mef.chain, index, index, index, index) {
  %c100 = index.constant 100
  %c200 = index.constant 200

  // CHECK: execute ({{.*}}%[[ARG:.*]]: index)
  // CHECK: %[[HWM:.*]], %[[OFF:.*]]:3 = mgp.buffer.plan(%[[ARG]])
  // CHECK-SAME: alignments = [16]
  // CHECK-SAME: canShare = <"0">
  // CHECK-SAME: staticOffsets = [0, 112]
  // CHECK-SAME: staticSize = 312
  // CHECK: mef.output {{.*}}, %[[HWM]], %[[OFF]]#0, %[[OFF]]#2, %[[OFF]]#1
  %hwm, %offsets:3 = mgp.buffer.plan(%c100, %dynamic_size, %c200) <
    alignments = [16, 16, 16],
    canShare = <"000000000">
  > : (index, index, index) -> (index, index, index, index)

  mef.output %ch0, %hwm, %offsets#0, %offsets#1, %offsets#2 : !mef.chain, index, index, index, index
}

// -----

// Sizes [200, dynamic, 100, dynamic]. Allocations 0 and 2 share, so the
// constant 100 reuses the 200-byte block at offset 0. Allocations 1 and 3
// share, which the remaining plan keeps. Allocation 0 may share with 1 in the
// input, but constant and dynamic allocations are planned apart.

// CHECK-LABEL: mgp.model @buffer_plan_constant_sharing
mgp.model @buffer_plan_constant_sharing devices [#M.device_ref<"cpu", 0>] init (%weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) {
  %ch0 = grt.chain.create ()
  %ctx = mgp.context.create 0
  mef.output %ch0, %ctx, %weights, %cpu : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"cpu", 0>>
} execute (%ch0: !mef.chain, %ctx: !mgp.context, %weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>, %size1: index, %size3: index) -> (!mef.chain, index, index, index, index, index) {
  %c200 = index.constant 200
  %c100 = index.constant 100

  // CHECK: execute ({{.*}}%[[ARG1:.*]]: index, %[[ARG3:.*]]: index)
  // CHECK: %[[HWM:.*]], %[[OFF:.*]]:4 = mgp.buffer.plan(%[[ARG1]], %[[ARG3]])
  // CHECK-SAME: canShare = <"0110">
  // CHECK-SAME: staticOffsets = [0, 0]
  // CHECK-SAME: staticSize = 200
  // CHECK: mef.output {{.*}}, %[[HWM]], %[[OFF]]#0, %[[OFF]]#2, %[[OFF]]#1, %[[OFF]]#3
  %hwm, %offsets:4 = mgp.buffer.plan(%c200, %size1, %c100, %size3) <
    alignments = [16, 16, 16, 16],
    canShare = <"0110100110000100">
  > : (index, index, index, index) -> (index, index, index, index, index)

  mef.output %ch0, %hwm, %offsets#0, %offsets#1, %offsets#2, %offsets#3 : !mef.chain, index, index, index, index, index
}

// -----

// A constant size on an op that already has static allocations is planned
// after them: align(100, 64) = 128, using 178 bytes in all.

// CHECK-LABEL: mgp.model @buffer_plan_appends_static
mgp.model @buffer_plan_appends_static devices [#M.device_ref<"cpu", 0>] init (%weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) {
  %ch0 = grt.chain.create ()
  %ctx = mgp.context.create 0
  mef.output %ch0, %ctx, %weights, %cpu : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"cpu", 0>>
} execute (%ch0: !mef.chain, %ctx: !mgp.context, %weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>, %dynamic_size: index) -> (!mef.chain, index, index, index, index) {
  %c50 = index.constant 50

  // CHECK: execute ({{.*}}%[[ARG:.*]]: index)
  // CHECK: %[[HWM:.*]], %[[OFF:.*]]:3 = mgp.buffer.plan(%[[ARG]])
  // CHECK-SAME: alignments = [16]
  // CHECK-SAME: staticOffsets = [0, 128]
  // CHECK-SAME: staticSize = 178
  // CHECK: mef.output {{.*}}, %[[HWM]], %[[OFF]]#0, %[[OFF]]#1, %[[OFF]]#2
  %hwm, %offsets:3 = mgp.buffer.plan(%c50, %dynamic_size) <
    alignments = [64, 16],
    canShare = <"0000">,
    staticOffsets = [0],
    staticSize = 100
  > : (index, index) -> (index, index, index, index)

  mef.output %ch0, %hwm, %offsets#0, %offsets#1, %offsets#2 : !mef.chain, index, index, index, index
}

// -----

// With every size constant, the op keeps no operands. New blocks are aligned
// to the largest alignment, 64: offsets 0, 128 and 384, using 684 bytes.

// CHECK-LABEL: mgp.model @buffer_plan_all_constants
mgp.model @buffer_plan_all_constants devices [#M.device_ref<"cpu", 0>] init (%weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) {
  %ch0 = grt.chain.create ()
  %ctx = mgp.context.create 0
  mef.output %ch0, %ctx, %weights, %cpu : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"cpu", 0>>
} execute (%ch0: !mef.chain, %ctx: !mgp.context, %weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) -> (!mef.chain, index, index, index, index) {
  %c100 = index.constant 100
  %c200 = index.constant 200
  %c300 = index.constant 300

  // CHECK: %[[HWM:.*]], %[[OFF:.*]]:3 = mgp.buffer.plan() <
  // CHECK-SAME: staticOffsets = [0, 128, 384]
  // CHECK-SAME: staticSize = 684
  // CHECK: mef.output {{.*}}, %[[HWM]], %[[OFF]]#0, %[[OFF]]#1, %[[OFF]]#2
  %hwm, %offsets:3 = mgp.buffer.plan(%c100, %c200, %c300) <
    alignments = [16, 32, 64],
    canShare = <"000000000">
  > : (index, index, index) -> (index, index, index, index)

  mef.output %ch0, %hwm, %offsets#0, %offsets#1, %offsets#2 : !mef.chain, index, index, index, index
}

// -----

// Allocation 2 can share with 0 but not with 1. Once 1 joins 0's block, the
// block can no longer take 2, which gets a new block at align(200, 16) = 208.

// CHECK-LABEL: mgp.model @buffer_plan_block_narrows
mgp.model @buffer_plan_block_narrows devices [#M.device_ref<"cpu", 0>] init (%weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) {
  %ch0 = grt.chain.create ()
  %ctx = mgp.context.create 0
  mef.output %ch0, %ctx, %weights, %cpu : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"cpu", 0>>
} execute (%ch0: !mef.chain, %ctx: !mgp.context, %weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) -> (!mef.chain, index, index, index, index) {
  %c200 = index.constant 200
  %c100 = index.constant 100
  %c50 = index.constant 50

  // CHECK: mgp.buffer.plan() <
  // CHECK-SAME: staticOffsets = [0, 0, 208]
  // CHECK-SAME: staticSize = 258
  %hwm, %offsets:3 = mgp.buffer.plan(%c200, %c100, %c50) <
    alignments = [16, 16, 16],
    canShare = <"011100100">
  > : (index, index, index) -> (index, index, index, index)

  mef.output %ch0, %hwm, %offsets#0, %offsets#1, %offsets#2 : !mef.chain, index, index, index, index
}

// -----

// Allocation 3 can share with each of the 300-, 100- and 200-byte blocks and
// takes the smallest that fits, at 304.

// CHECK-LABEL: mgp.model @buffer_plan_smallest_block
mgp.model @buffer_plan_smallest_block devices [#M.device_ref<"cpu", 0>] init (%weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) {
  %ch0 = grt.chain.create ()
  %ctx = mgp.context.create 0
  mef.output %ch0, %ctx, %weights, %cpu : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"cpu", 0>>
} execute (%ch0: !mef.chain, %ctx: !mgp.context, %weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) -> (!mef.chain, index, index, index, index, index) {
  %c300 = index.constant 300
  %c100 = index.constant 100
  %c200 = index.constant 200
  %c50 = index.constant 50

  // CHECK: mgp.buffer.plan() <
  // CHECK-SAME: staticOffsets = [0, 304, 416, 304]
  // CHECK-SAME: staticSize = 616
  %hwm, %offsets:4 = mgp.buffer.plan(%c300, %c100, %c200, %c50) <
    alignments = [16, 16, 16, 16],
    canShare = <"0001000100011110">
  > : (index, index, index, index) -> (index, index, index, index, index)

  mef.output %ch0, %hwm, %offsets#0, %offsets#1, %offsets#2, %offsets#3 : !mef.chain, index, index, index, index, index
}

// -----

// CHECK-LABEL: mgp.model @buffer_plan_no_constants
mgp.model @buffer_plan_no_constants devices [#M.device_ref<"cpu", 0>] init (%weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) {
  %ch0 = grt.chain.create ()
  %ctx = mgp.context.create 0
  mef.output %ch0, %ctx, %weights, %cpu : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"cpu", 0>>
} execute (%ch0: !mef.chain, %ctx: !mgp.context, %weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>, %size0: index, %size1: index) -> (!mef.chain, index, index, index) {
  // CHECK: execute ({{.*}}%[[ARG0:.*]]: index, %[[ARG1:.*]]: index)
  // CHECK: %[[HWM:.*]], %[[OFF:.*]]:2 = mgp.buffer.plan(%[[ARG0]], %[[ARG1]])
  // CHECK-NOT: staticOffsets
  // CHECK: mef.output {{.*}}, %[[HWM]], %[[OFF]]#0, %[[OFF]]#1
  %hwm, %offsets:2 = mgp.buffer.plan(%size0, %size1) <
    alignments = [16, 16],
    canShare = <"0000">
  > : (index, index) -> (index, index, index)

  mef.output %ch0, %hwm, %offsets#0, %offsets#1 : !mef.chain, index, index, index
}

// -----

// Test that a buffer.plan with a sharing matrix is already canonical.
// No canonicalization should fire.
//
// CHECK-LABEL: mgp.model @already_canonical_buffer_plan
mgp.model @already_canonical_buffer_plan devices [#M.device_ref<"gpu", 0>] init (%arg0: !mgp.weights_registry, %arg1: !mgp.device_context<<"gpu", 0>>) {
  %0 = grt.chain.create ()
  %1 = mgp.context.create 2
  mef.output %0, %1, %arg0, %arg1 : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"gpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %arg2: !mgp.weights_registry, %arg3: !mgp.device_context<<"gpu", 0>>, %arg4: index, %arg5: index) -> !mef.chain {
  // CHECK: mgp.buffer.plan
  // CHECK-SAME: alignments = [16, 16]
  // CHECK-SAME: canShare = <"0110">
  %hwm, %off0, %off1 = mgp.buffer.plan(%arg4, %arg5) <
    alignments = [16, 16],
    canShare = <"0110">
  > : (index, index) -> (index, index, index)
  %ch = "use"(%arg0, %off0, %off1) : (!mef.chain, index, index) -> !mef.chain
  mef.output %ch : !mef.chain
}

// -----

// CHECK-LABEL: @get_cached_no_storage_handle
func.func @get_cached_no_storage_handle(%ctx : !mgp.context, %ch0 : !mef.chain, %idx : index) -> !mgp.buffer<<"gpu", 3>> {
  // CHECK: mgp.buffer.get_cached %{{.*}}, %{{.*}}[%{{.*}}] : !mgp.buffer<<"gpu", 3>>{{$}}
  %buf = mgp.buffer.get_cached %ch0, %ctx[%idx] : !mgp.buffer<<"gpu", 3>>
  mef.output %buf : !mgp.buffer<<"gpu", 3>>
}

// -----

// CHECK-LABEL: @get_cached_unused_storage_handle
func.func @get_cached_unused_storage_handle(%ctx : !mgp.context, %ch0 : !mef.chain, %idx : index) -> !mgp.buffer<<"gpu", 3>> {
  // CHECK: mgp.buffer.get_cached %{{.*}}, %{{.*}}[%{{.*}}] : !mgp.buffer<<"gpu", 3>>{{$}}
  %buf, %handle = mgp.buffer.get_cached %ch0, %ctx[%idx] : !mgp.buffer<<"gpu", 3>>, !kgen.pointer<!kgen.pointer<none>>
  mef.output %buf : !mgp.buffer<<"gpu", 3>>
}
