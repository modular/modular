// No pass produces `mogg.empty_buffer`, so this hand-written use is the only
// coverage of its emitter. The generated code must build the buffer through
// the `mgp_empty_buffer` primitive and not construct it inline.

// RUN: mo-opt %s --mogg-import-packages --mgp-lower-primitives --mogg-sequence-fusion --mogg-outline-async-routines --mogg-add-try-except-blocks --canonicalize --mogg-emit-mojo --mogg-dump-mojo 2>&1 | FileCheck %s

// CHECK: var [[BUF:var[_0-9]+]] = builtin_primitives.primitives.mgp_empty_buffer()
// CHECK-NEXT: builtin_primitives.primitives.mogg_async_pack_value([[BUF]]^)

mgp.model @mogg_empty_buffer_emit devices [#M.device_ref<"cpu", 0>] init (%weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) {
  %ch0 = grt.chain.create ()
  %ctx = mgp.context.create 2
  %ch2 = mgp.runtime.create %ch0, %ctx[1]
  mef.output %ch2, %ctx, %weights, %cpu : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"cpu", 0>>
} execute (%arg0: !mef.chain, %arg1: !mgp.context, %weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) -> (!mef.chain, !mgp.tensor<1x?xui8>) {
  %size = index.constant 0
  %buf = mogg.empty_buffer : !mgp.buffer
  %spec = mgp.tensor_spec.create %size : !mgp.tensor_spec<1x?xui8>
  %tensor = mgp.tensor.create %arg0, %buf, %spec : !mgp.tensor<1x?xui8>
  mef.output %arg0, %tensor : !mef.chain, !mgp.tensor<1x?xui8>
}
