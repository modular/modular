// RUN: mo-opt -allow-unregistered-dialect --canonicalize --mgp-lower-primitives %s | FileCheck %s
// RUN: mo-opt %s --canonicalize --mogg-import-packages --mgp-lower-primitives --mogg-sequence-fusion --mogg-outline-async-routines --mogg-add-try-except-blocks --canonicalize --mogg-emit-mojo --mogg-dump-mojo 2>&1 | FileCheck %s --check-prefix=EMIT

// Test that mgp.buffer.plan operation is properly lowered with emit-mojo enabled.
// The operation should be wrapped in mogg.routine.async with async pack/unpack.
// The sharing matrix is emitted as one string of '0'/'1' digits.

// CHECK-LABEL: mgp.model @buffer_plan_basic
mgp.model @buffer_plan_basic devices [#M.device_ref<"cpu", 0>] init (%weights: !mgp.opaque<"weights_registry">, %cpu: !mgp.device_context<<"cpu", 0>>) {
  %ch0 = grt.chain.create ()
  %ctx = mgp.context.create 2
  mef.output %ch0, %ctx, %weights, %cpu : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>
} execute (%ch0: !mef.chain, %ctx: !mgp.context, %weights: !mgp.opaque<"weights_registry">, %cpu: !mgp.device_context<<"cpu", 0>>, %size0: index, %size1: index, %size2: index) -> (!mef.chain, index, index, index, index) {
  // The operation is lowered to mogg.routine.async with async unpack/pack
  // CHECK: mogg.routine.async
  // CHECK: mogg.async.unpack
  // CHECK: mogg.async.unpack
  // CHECK: mogg.async.unpack
  // CHECK: mgp.buffer.plan
  // CHECK-SAME: alignments =
  // CHECK-SAME: canShare =
  // CHECK: mogg.async.pack
  // CHECK: mogg.async.pack
  // CHECK: mogg.output
  //
  // EMIT-DAG: var [[SIZES:var__[0-9]+]]: std.collections.Array[Int, 3] = [var__{{[0-9]+}}, var__{{[0-9]+}}, var__{{[0-9]+}}]
  // EMIT-DAG: mgp_buffer_plan[{{.*}}, "000000000", {{.*}}, 0]([[SIZES]])
  %high_watermark, %offset0, %offset1, %offset2 = mgp.buffer.plan(%size0, %size1, %size2) <
    alignments = [64, 128, 64],
    canShare = <"000000000">
  > : (index, index, index) -> (index, index, index, index)

  mef.output %ch0, %high_watermark, %offset0, %offset1, %offset2 : !mef.chain, index, index, index, index
}

// -----

// Test that a constant size is planned at compile time after the existing
// static allocations, that the static offsets and the bytes they use reach
// the Mojo call, and that only the dynamic size is unpacked.

// CHECK-LABEL: mgp.model @buffer_plan_static_offsets
mgp.model @buffer_plan_static_offsets devices [#M.device_ref<"cpu", 0>] init (%weights: !mgp.opaque<"weights_registry">, %cpu: !mgp.device_context<<"cpu", 0>>) {
  %ch0 = grt.chain.create ()
  %ctx = mgp.context.create 1
  mef.output %ch0, %ctx, %weights, %cpu : !mef.chain, !mgp.context, !mgp.opaque<"weights_registry">, !mgp.device_context<<"cpu", 0>>
} execute (%ch0: !mef.chain, %ctx: !mgp.context, %weights: !mgp.opaque<"weights_registry">, %cpu: !mgp.device_context<<"cpu", 0>>, %dynamic_size: index) -> (!mef.chain, index, index, index, index, index) {
  // CHECK: mogg.routine.async
  // CHECK: mogg.async.unpack
  // CHECK-NOT: mogg.async.unpack
  // CHECK: mgp.buffer.plan
  // CHECK-SAME: staticOffsets = [0, 256, 320]
  // CHECK-SAME: staticSize = 352
  // CHECK: mogg.async.pack
  // CHECK: mogg.output
  //
  // EMIT-DAG: comptime [[STATIC:param__[0-9]+]]: std.collections.Array[Int, 3] = [0, 256, 320]
  // EMIT-DAG: mgp_buffer_plan[{{.*}}, "0", [[STATIC]], 352](
  %c32 = index.constant 32
  %high_watermark, %offset0, %offset1, %offset2, %offset3 = mgp.buffer.plan(%c32, %dynamic_size) <
    alignments = [64, 64],
    canShare = <"0000">,
    staticOffsets = [0, 256],
    staticSize = 320
  > : (index, index) -> (index, index, index, index, index)

  mef.output %ch0, %high_watermark, %offset0, %offset1, %offset2, %offset3 : !mef.chain, index, index, index, index, index
}
