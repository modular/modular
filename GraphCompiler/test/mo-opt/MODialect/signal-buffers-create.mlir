// RUN: mo-opt %s | mo-opt | FileCheck %s
// RUN: mo-opt %s --cse | FileCheck %s --check-prefix=CSE

// CHECK-LABEL: mo.graph @signal_buffers_create
// CHECK: mo.signal_buffers.create : !mo.buffer<[294387728], ui8, gpu:0>, !mo.buffer<[294387728], ui8, gpu:1>
mo.graph @signal_buffers_create() {
  %sig:2 = mo.signal_buffers.create : !mo.buffer<[294387728], ui8, gpu:0>, !mo.buffer<[294387728], ui8, gpu:1>
  mo.output
}

// Each create allocates its own buffers, so CSE must not merge two of them.
// CSE-LABEL: mo.graph @not_merged
// CSE-COUNT-2: mo.signal_buffers.create
mo.graph @not_merged() -> (!mo.buffer<[294387728], ui8, gpu:0>, !mo.buffer<[294387728], ui8, gpu:0>) {
  %a = mo.signal_buffers.create : !mo.buffer<[294387728], ui8, gpu:0>
  %b = mo.signal_buffers.create : !mo.buffer<[294387728], ui8, gpu:0>
  mo.output %a, %b : !mo.buffer<[294387728], ui8, gpu:0>, !mo.buffer<[294387728], ui8, gpu:0>
}
