// RUN: mo-opt --allow-unregistered-dialect %s | FileCheck %s

//
// mgp.string.create
//

// CHECK-LABEL: @string_create_basic
func.func @string_create_basic() -> !mgp.string {
  // CHECK: %{{.*}} = mgp.string.create "hello world" : !mgp.string
  %str = mgp.string.create "hello world" : !mgp.string
  mef.output %str : !mgp.string
}

// CHECK-LABEL: @string_create_empty
func.func @string_create_empty() -> !mgp.string {
  // CHECK: %{{.*}} = mgp.string.create "" : !mgp.string
  %str = mgp.string.create "" : !mgp.string
  mef.output %str : !mgp.string
}

// CHECK-LABEL: @string_create_special_chars
func.func @string_create_special_chars() -> !mgp.string {
  // CHECK: %{{.*}} = mgp.string.create "path/to/file.txt" : !mgp.string
  %str = mgp.string.create "path/to/file.txt" : !mgp.string
  mef.output %str : !mgp.string
}

// CHECK-LABEL: @string_create_in_model
mgp.model @string_create_in_model devices [#M.device_ref<"cpu", 0>] init (%weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) {
  %chain = grt.chain.create ()
  %ctx = mgp.context.create 1
  mef.output %chain, %ctx, %weights, %cpu : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"cpu", 0>>
} execute (%chain: !mef.chain, %ctx: !mgp.context, %weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) -> (!mef.chain, !mgp.string) {
  // CHECK: %{{.*}} = mgp.string.create "test_string" : !mgp.string
  %str = mgp.string.create "test_string" : !mgp.string
  mef.output %chain, %str : !mef.chain, !mgp.string
}

//
// mgp.string.concat
//

// CHECK-LABEL: @string_concat_basic
func.func @string_concat_basic() -> !mgp.string {
  // CHECK: %[[PREFIX:.*]] = mgp.string.create "hello " : !mgp.string
  %prefix = mgp.string.create "hello " : !mgp.string
  // CHECK: %[[END:.*]] = mgp.string.create "world" : !mgp.string
  %end = mgp.string.create "world" : !mgp.string
  // CHECK: %{{.*}} = mgp.string.concat %[[PREFIX]], %[[END]] : (!mgp.string, !mgp.string) -> !mgp.string
  %result = mgp.string.concat %prefix, %end : (!mgp.string, !mgp.string) -> !mgp.string
  mef.output %result : !mgp.string
}

// CHECK-LABEL: @string_concat_empty_prefix
func.func @string_concat_empty_prefix() -> !mgp.string {
  // CHECK: %[[PREFIX:.*]] = mgp.string.create "" : !mgp.string
  %prefix = mgp.string.create "" : !mgp.string
  // CHECK: %[[END:.*]] = mgp.string.create "world" : !mgp.string
  %end = mgp.string.create "world" : !mgp.string
  // CHECK: %{{.*}} = mgp.string.concat %[[PREFIX]], %[[END]] : (!mgp.string, !mgp.string) -> !mgp.string
  %result = mgp.string.concat %prefix, %end : (!mgp.string, !mgp.string) -> !mgp.string
  mef.output %result : !mgp.string
}

// CHECK-LABEL: @string_concat_empty_end
func.func @string_concat_empty_end() -> !mgp.string {
  // CHECK: %[[PREFIX:.*]] = mgp.string.create "hello" : !mgp.string
  %prefix = mgp.string.create "hello" : !mgp.string
  // CHECK: %[[END:.*]] = mgp.string.create "" : !mgp.string
  %end = mgp.string.create "" : !mgp.string
  // CHECK: %{{.*}} = mgp.string.concat %[[PREFIX]], %[[END]] : (!mgp.string, !mgp.string) -> !mgp.string
  %result = mgp.string.concat %prefix, %end : (!mgp.string, !mgp.string) -> !mgp.string
  mef.output %result : !mgp.string
}

// CHECK-LABEL: @string_concat_in_model
mgp.model @string_concat_in_model devices [#M.device_ref<"cpu", 0>] init (%weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) {
  %chain = grt.chain.create ()
  %ctx = mgp.context.create 1
  mef.output %chain, %ctx, %weights, %cpu : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"cpu", 0>>
} execute (%chain: !mef.chain, %ctx: !mgp.context, %weights: !mgp.weights_registry, %cpu: !mgp.device_context<<"cpu", 0>>) -> (!mef.chain, !mgp.string) {
  // CHECK: %[[PREFIX:.*]] = mgp.string.create "prefix_" : !mgp.string
  %prefix = mgp.string.create "prefix_" : !mgp.string
  // CHECK: %[[END:.*]] = mgp.string.create "suffix" : !mgp.string
  %end = mgp.string.create "suffix" : !mgp.string
  // CHECK: %{{.*}} = mgp.string.concat %[[PREFIX]], %[[END]] : (!mgp.string, !mgp.string) -> !mgp.string
  %result = mgp.string.concat %prefix, %end : (!mgp.string, !mgp.string) -> !mgp.string
  mef.output %chain, %result : !mef.chain, !mgp.string
}
