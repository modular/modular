// RUN: mo-opt %s --verify-diagnostics --split-input-file --allow-unregistered-dialect

//
// mgp.buffer.constant
//

func.func @buffer_constant_invalid_elem_type(%ch: !mef.chain, %ctx : !mgp.context) {
  // expected-error@+1 {{'mgp.buffer.constant' op only supports attributes of uint8_t elements (have 'i16').}}
  %0 = "mgp.buffer.constant" () { value = #M.dense_array<1, 2, 3, 4> : !M.array<4xi16>, rawAlign = 32 : ui64 }
         : () -> !mgp.buffer
  mef.output %0 : !mgp.buffer
}

// -----

//
// mgp.buffer.plan
//

func.func @buffer_plan_static_offset_past_size(%size: index) {
  // expected-error@+1 {{'mgp.buffer.plan' op expected static offset 1 (256) to be in [0, staticSize = 128]}}
  %hw, %o0, %o1, %o2 = mgp.buffer.plan(%size) <
    alignments = [64],
    canShare = <"0">,
    staticOffsets = [0, 256],
    staticSize = 128
  > : (index) -> (index, index, index, index)
  return
}

// -----

func.func @buffer_plan_negative_static_offset(%size: index) {
  // expected-error@+1 {{'mgp.buffer.plan' op expected static offset 0 (-64) to be in [0, staticSize = 128]}}
  %hw, %o0, %o1 = mgp.buffer.plan(%size) <
    alignments = [64],
    canShare = <"0">,
    staticOffsets = [-64],
    staticSize = 128
  > : (index) -> (index, index, index)
  return
}

// -----

func.func @buffer_plan_negative_alignment(%size: index) {
  // expected-error@+1 {{'mgp.buffer.plan' op expected alignments to be non-negative}}
  %hw, %o0 = mgp.buffer.plan(%size) <
    alignments = [-64],
    canShare = <"0">
  > : (index) -> (index, index)
  return
}
