// RUN: mo-opt %s --mogg-to-mgp | FileCheck %s

// Init enables peer access, then each signal buffer is allocated, zeroed,
// given the Lamport sentinel and cached once. Init then synchronizes every
// device, so no collective can launch before a peer's buffer is ready. Execute
// retrieves each buffer from its cache slot.
// CHECK-LABEL: mgp.model @signal_buffers
// CHECK-DAG:     %[[SIZE:.*]] = index.constant 294387728
// CHECK-DAG:     %[[LAMPORT_OFFSET:.*]] = index.constant 786448
// CHECK-DAG:     %[[LAMPORT_BYTES:.*]] = index.constant 25165824
// CHECK:         %[[PEER:.*]] = mgp.device.enable_peer_access %{{.*}}{{$}}
// CHECK:         %[[BUF0:.*]] = mgp.buffer.alloc %[[PEER]], %[[SIZE]], %[[GPU0:.*]], align
// CHECK-NEXT:    %[[ZERO0:.*]] = mgp.buffer.memset(%[[PEER]], %[[BUF0]], %[[GPU0]]) elemSize = 1, valueBits = 0
// CHECK-NEXT:    %[[REGION0:.*]] = mgp.buffer.slice %[[BUF0]], %[[LAMPORT_OFFSET]], %[[LAMPORT_BYTES]], %[[GPU0]]
// CHECK-NEXT:    %[[SENTINEL0:.*]] = mgp.buffer.memset(%[[ZERO0]], %[[REGION0]], %[[GPU0]]) elemSize = 4, valueBits = 2147483648
// CHECK-NEXT:    %[[CACHED0:.*]] = mgp.buffer.cache %[[SENTINEL0]], %{{.*}}[[[SLOT0:[0-9]+]]], %[[BUF0]]
// CHECK-NEXT:    %[[BUF1:.*]] = mgp.buffer.alloc %[[CACHED0]], %[[SIZE]], %[[GPU1:.*]], align
// CHECK-NEXT:    %[[ZERO1:.*]] = mgp.buffer.memset(%[[CACHED0]], %[[BUF1]], %[[GPU1]]) elemSize = 1, valueBits = 0
// CHECK-NEXT:    %[[REGION1:.*]] = mgp.buffer.slice %[[BUF1]], %[[LAMPORT_OFFSET]], %[[LAMPORT_BYTES]], %[[GPU1]]
// CHECK-NEXT:    %[[SENTINEL1:.*]] = mgp.buffer.memset(%[[ZERO1]], %[[REGION1]], %[[GPU1]]) elemSize = 4, valueBits = 2147483648
// CHECK-NEXT:    %[[CACHED1:.*]] = mgp.buffer.cache %[[SENTINEL1]], %{{.*}}[[[SLOT1:[0-9]+]]], %[[BUF1]]
// CHECK-NEXT:    %[[SYNC0:.*]] = mgp.sync(%[[CACHED1]], %{{.*}}, %[[GPU0]]) device <"gpu", 0>
// CHECK-NEXT:    %[[SYNC1:.*]] = mgp.sync(%[[SYNC0]], %{{.*}}, %[[GPU1]]) device <"gpu", 1>
// CHECK-NEXT:    mef.output %[[SYNC1]]
// CHECK:       } execute
// CHECK:         %[[IDX0:.*]] = index.constant [[SLOT0]]
// CHECK-NEXT:    mgp.buffer.get_cached %{{.*}}, %{{.*}}[%[[IDX0]]] : !mgp.buffer<<"gpu", 0>>
// CHECK:         %[[IDX1:.*]] = index.constant [[SLOT1]]
// CHECK-NEXT:    mgp.buffer.get_cached %{{.*}}, %{{.*}}[%[[IDX1]]] : !mgp.buffer<<"gpu", 1>>
mo.graph @signal_buffers() {
  %sig:2 = mo.signal_buffers.create : !mo.buffer<[294387728], ui8, gpu:0>, !mo.buffer<[294387728], ui8, gpu:1>
  mo.output
}
