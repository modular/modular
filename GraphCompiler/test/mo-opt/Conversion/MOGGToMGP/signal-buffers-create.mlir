// RUN: mo-opt %s --mogg-to-mgp | FileCheck %s

// Init allocates each signal buffer, zeroes it, writes the Lamport sentinel
// and caches it once; execute retrieves it from its cache slot.
// CHECK-LABEL: mgp.model @signal_buffers
// CHECK-DAG:     %[[SIZE:.*]] = index.constant 294387728
// CHECK-DAG:     %[[LAMPORT_OFFSET:.*]] = index.constant 786448
// CHECK-DAG:     %[[LAMPORT_BYTES:.*]] = index.constant 25165824
// CHECK:         %[[BUF0:.*]] = mgp.buffer.alloc %[[INIT:.*]], %[[SIZE]], %[[GPU0:.*]], align
// CHECK-NEXT:    %[[ZERO0:.*]] = mgp.buffer.memset(%[[INIT]], %[[BUF0]], %[[GPU0]]) elemSize = 1, valueBits = 0
// CHECK-NEXT:    %[[REGION0:.*]] = mgp.buffer.slice %[[BUF0]], %[[LAMPORT_OFFSET]], %[[LAMPORT_BYTES]], %[[GPU0]]
// CHECK-NEXT:    %[[SENTINEL0:.*]] = mgp.buffer.memset(%[[ZERO0]], %[[REGION0]], %[[GPU0]]) elemSize = 4, valueBits = 2147483648
// CHECK-NEXT:    %[[CACHED0:.*]] = mgp.buffer.cache %[[SENTINEL0]], %{{.*}}[[[SLOT0:[0-9]+]]], %[[BUF0]]
// CHECK-NEXT:    %[[BUF1:.*]] = mgp.buffer.alloc %[[CACHED0]], %[[SIZE]], %[[GPU1:.*]], align
// CHECK-NEXT:    %[[ZERO1:.*]] = mgp.buffer.memset(%[[CACHED0]], %[[BUF1]], %[[GPU1]]) elemSize = 1, valueBits = 0
// CHECK-NEXT:    %[[REGION1:.*]] = mgp.buffer.slice %[[BUF1]], %[[LAMPORT_OFFSET]], %[[LAMPORT_BYTES]], %[[GPU1]]
// CHECK-NEXT:    %[[SENTINEL1:.*]] = mgp.buffer.memset(%[[ZERO1]], %[[REGION1]], %[[GPU1]]) elemSize = 4, valueBits = 2147483648
// CHECK-NEXT:    %[[CACHED1:.*]] = mgp.buffer.cache %[[SENTINEL1]], %{{.*}}[[[SLOT1:[0-9]+]]], %[[BUF1]]
// CHECK-NEXT:    mef.output %[[CACHED1]]
// CHECK:       } execute
// CHECK:         %[[IDX0:.*]] = index.constant [[SLOT0]]
// CHECK-NEXT:    mgp.buffer.get_cached %{{.*}}, %{{.*}}[%[[IDX0]]] : !mgp.buffer<<"gpu", 0>>
// CHECK:         %[[IDX1:.*]] = index.constant [[SLOT1]]
// CHECK-NEXT:    mgp.buffer.get_cached %{{.*}}, %{{.*}}[%[[IDX1]]] : !mgp.buffer<<"gpu", 1>>
mo.graph @signal_buffers() {
  %sig:2 = mo.signal_buffers.create : !mo.buffer<[294387728], ui8, gpu:0>, !mo.buffer<[294387728], ui8, gpu:1>
  mo.output
}
