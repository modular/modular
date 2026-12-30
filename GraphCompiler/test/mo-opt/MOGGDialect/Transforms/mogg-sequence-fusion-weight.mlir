// RUN: mo-opt %s --mogg-sequence-fusion | FileCheck %s

// Sequence fusion fuses kernel routines up to a weight of 16. A routine weighs
// one, or one per call of the graph blobs it launches.

mogg.func @kernel private (%ctx: !mogg.context) attributes {abi = #mogg.abi<MOGG>, constantResources = [], device = "gpu", fusionInfo = #mogg.fusion<#mogg.fusion_leaf<"kernel">>} {
  mogg.output
}

mogg.func @blob8 private (%ctx: !mogg.context, %active: i32) attributes {abi = #mogg.abi<MOGG>, constantResources = [], device = "gpu", fusionInfo = #mogg.fusion<#mogg.fusion_leaf<"blob8">>} {
  %launch = mogg.graph_blob.launch_config context(%ctx)
  mogg.graph_blob.launch context(%ctx) config(%launch) args {%a = %active : i32, %c = %ctx : !mogg.context} {
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
  }
  mogg.output
}

mogg.func @blob20 private (%ctx: !mogg.context, %active: i32) attributes {abi = #mogg.abi<MOGG>, constantResources = [], device = "gpu", fusionInfo = #mogg.fusion<#mogg.fusion_leaf<"blob20">>} {
  %launch = mogg.graph_blob.launch_config context(%ctx)
  mogg.graph_blob.launch context(%ctx) config(%launch) args {%a = %active : i32, %c = %ctx : !mogg.context} {
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
    mogg.graph_blob.call active(%a) {
      mogg.call @kernel %c : !mogg.context
    }
  }
  mogg.output
}

// Three routines of weight one fuse into one.

// CHECK-LABEL: mgp.model @weight_one_each
// CHECK:       } execute (
// CHECK:         mogg.routine.async
// CHECK-COUNT-3:   mogg.call @kernel
// CHECK:           mogg.output
// CHECK-NOT:     mogg.routine.async
// CHECK:         mef.output
mgp.model @weight_one_each devices [#M.device_ref<"gpu", 0>] init (%weights: !mgp.weights_registry, %gpu: !mgp.device_context<<"gpu", 0>>) {
  %ch0 = grt.chain.create ()
  %ctx = mgp.context.create 1
  mef.output %ch0, %ctx, %weights, %gpu : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"gpu", 0>>
} execute (%ch0: !mef.chain, %ctx: !mgp.context, %weights: !mgp.weights_registry, %gpu: !mgp.device_context<<"gpu", 0>>) -> !mef.chain {
  %ch1 = mogg.routine.async (%ch0, %gpu) : (%a: !mef.chain, %d: !mgp.device_context<<"gpu", 0>>) -> !mef.chain {
    %u = mogg.async.unpack(%d) : !mgp.device_context<<"gpu", 0>>
    %c = mogg.rebind %u : !mgp.device_context<<"gpu", 0>> to !mogg.context
    mogg.call @kernel %c : !mogg.context
    %r = mogg.async.ready
    mogg.output %r : !mef.chain
  } canBeFusedInto = true canFuseIntoOther = true inOutSignature = <"i."> isStructured = true {device = #M.device_ref<"gpu", 0>}
  %ch2 = mogg.routine.async (%ch1, %gpu) : (%a: !mef.chain, %d: !mgp.device_context<<"gpu", 0>>) -> !mef.chain {
    %u = mogg.async.unpack(%d) : !mgp.device_context<<"gpu", 0>>
    %c = mogg.rebind %u : !mgp.device_context<<"gpu", 0>> to !mogg.context
    mogg.call @kernel %c : !mogg.context
    %r = mogg.async.ready
    mogg.output %r : !mef.chain
  } canBeFusedInto = true canFuseIntoOther = true inOutSignature = <"i."> isStructured = true {device = #M.device_ref<"gpu", 0>}
  %ch3 = mogg.routine.async (%ch2, %gpu) : (%a: !mef.chain, %d: !mgp.device_context<<"gpu", 0>>) -> !mef.chain {
    %u = mogg.async.unpack(%d) : !mgp.device_context<<"gpu", 0>>
    %c = mogg.rebind %u : !mgp.device_context<<"gpu", 0>> to !mogg.context
    mogg.call @kernel %c : !mogg.context
    %r = mogg.async.ready
    mogg.output %r : !mef.chain
  } canBeFusedInto = true canFuseIntoOther = true inOutSignature = <"i."> isStructured = true {device = #M.device_ref<"gpu", 0>}
  mef.output %ch3 : !mef.chain
}

// Routines that launch a graph blob of eight calls fill a fused routine two at
// a time.

// CHECK-LABEL: mgp.model @blobs_of_eight
// CHECK:       } execute (
// CHECK:         mogg.routine.async
// CHECK-COUNT-2:   mogg.call @blob8
// CHECK:           mogg.output
// CHECK:         mogg.routine.async
// CHECK:           mogg.call @blob8
// CHECK:           mogg.output
// CHECK-NOT:     mogg.routine.async
// CHECK:         mef.output
mgp.model @blobs_of_eight devices [#M.device_ref<"gpu", 0>] init (%weights: !mgp.weights_registry, %gpu: !mgp.device_context<<"gpu", 0>>) {
  %ch0 = grt.chain.create ()
  %ctx = mgp.context.create 1
  mef.output %ch0, %ctx, %weights, %gpu : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"gpu", 0>>
} execute (%ch0: !mef.chain, %ctx: !mgp.context, %weights: !mgp.weights_registry, %gpu: !mgp.device_context<<"gpu", 0>>) -> !mef.chain {
  %ch1 = mogg.routine.async (%ch0, %gpu) : (%a: !mef.chain, %d: !mgp.device_context<<"gpu", 0>>) -> !mef.chain {
    %u = mogg.async.unpack(%d) : !mgp.device_context<<"gpu", 0>>
    %c = mogg.rebind %u : !mgp.device_context<<"gpu", 0>> to !mogg.context
    %i = arith.constant 0 : i32
    mogg.call @blob8 %c, %i : !mogg.context, i32
    %r = mogg.async.ready
    mogg.output %r : !mef.chain
  } canBeFusedInto = true canFuseIntoOther = true inOutSignature = <"i."> isStructured = true {device = #M.device_ref<"gpu", 0>}
  %ch2 = mogg.routine.async (%ch1, %gpu) : (%a: !mef.chain, %d: !mgp.device_context<<"gpu", 0>>) -> !mef.chain {
    %u = mogg.async.unpack(%d) : !mgp.device_context<<"gpu", 0>>
    %c = mogg.rebind %u : !mgp.device_context<<"gpu", 0>> to !mogg.context
    %i = arith.constant 0 : i32
    mogg.call @blob8 %c, %i : !mogg.context, i32
    %r = mogg.async.ready
    mogg.output %r : !mef.chain
  } canBeFusedInto = true canFuseIntoOther = true inOutSignature = <"i."> isStructured = true {device = #M.device_ref<"gpu", 0>}
  %ch3 = mogg.routine.async (%ch2, %gpu) : (%a: !mef.chain, %d: !mgp.device_context<<"gpu", 0>>) -> !mef.chain {
    %u = mogg.async.unpack(%d) : !mgp.device_context<<"gpu", 0>>
    %c = mogg.rebind %u : !mgp.device_context<<"gpu", 0>> to !mogg.context
    %i = arith.constant 0 : i32
    mogg.call @blob8 %c, %i : !mogg.context, i32
    %r = mogg.async.ready
    mogg.output %r : !mef.chain
  } canBeFusedInto = true canFuseIntoOther = true inOutSignature = <"i."> isStructured = true {device = #M.device_ref<"gpu", 0>}
  mef.output %ch3 : !mef.chain
}

// A routine over the bound gets a fused routine of its own, and the routines
// after it fuse.

// CHECK-LABEL: mgp.model @over_the_bound
// CHECK:       } execute (
// CHECK:         mogg.routine.async
// CHECK:           mogg.call @blob20
// CHECK:           mogg.output
// CHECK:         mogg.routine.async
// CHECK-COUNT-2:   mogg.call @kernel
// CHECK:           mogg.output
// CHECK-NOT:     mogg.routine.async
// CHECK:         mef.output
mgp.model @over_the_bound devices [#M.device_ref<"gpu", 0>] init (%weights: !mgp.weights_registry, %gpu: !mgp.device_context<<"gpu", 0>>) {
  %ch0 = grt.chain.create ()
  %ctx = mgp.context.create 1
  mef.output %ch0, %ctx, %weights, %gpu : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"gpu", 0>>
} execute (%ch0: !mef.chain, %ctx: !mgp.context, %weights: !mgp.weights_registry, %gpu: !mgp.device_context<<"gpu", 0>>) -> !mef.chain {
  %ch1 = mogg.routine.async (%ch0, %gpu) : (%a: !mef.chain, %d: !mgp.device_context<<"gpu", 0>>) -> !mef.chain {
    %u = mogg.async.unpack(%d) : !mgp.device_context<<"gpu", 0>>
    %c = mogg.rebind %u : !mgp.device_context<<"gpu", 0>> to !mogg.context
    %i = arith.constant 0 : i32
    mogg.call @blob20 %c, %i : !mogg.context, i32
    %r = mogg.async.ready
    mogg.output %r : !mef.chain
  } canBeFusedInto = true canFuseIntoOther = true inOutSignature = <"i."> isStructured = true {device = #M.device_ref<"gpu", 0>}
  %ch2 = mogg.routine.async (%ch1, %gpu) : (%a: !mef.chain, %d: !mgp.device_context<<"gpu", 0>>) -> !mef.chain {
    %u = mogg.async.unpack(%d) : !mgp.device_context<<"gpu", 0>>
    %c = mogg.rebind %u : !mgp.device_context<<"gpu", 0>> to !mogg.context
    mogg.call @kernel %c : !mogg.context
    %r = mogg.async.ready
    mogg.output %r : !mef.chain
  } canBeFusedInto = true canFuseIntoOther = true inOutSignature = <"i."> isStructured = true {device = #M.device_ref<"gpu", 0>}
  %ch3 = mogg.routine.async (%ch2, %gpu) : (%a: !mef.chain, %d: !mgp.device_context<<"gpu", 0>>) -> !mef.chain {
    %u = mogg.async.unpack(%d) : !mgp.device_context<<"gpu", 0>>
    %c = mogg.rebind %u : !mgp.device_context<<"gpu", 0>> to !mogg.context
    mogg.call @kernel %c : !mogg.context
    %r = mogg.async.ready
    mogg.output %r : !mef.chain
  } canBeFusedInto = true canFuseIntoOther = true inOutSignature = <"i."> isStructured = true {device = #M.device_ref<"gpu", 0>}
  mef.output %ch3 : !mef.chain
}

// A routine that would take a fused routine past the bound starts the next
// one.

// CHECK-LABEL: mgp.model @past_the_bound
// CHECK:       } execute (
// CHECK:         mogg.routine.async
// CHECK:           mogg.call @blob8
// CHECK-COUNT-2:   mogg.call @kernel
// CHECK:           mogg.output
// CHECK:         mogg.routine.async
// CHECK:           mogg.call @blob8
// CHECK:           mogg.output
// CHECK-NOT:     mogg.routine.async
// CHECK:         mef.output
mgp.model @past_the_bound devices [#M.device_ref<"gpu", 0>] init (%weights: !mgp.weights_registry, %gpu: !mgp.device_context<<"gpu", 0>>) {
  %ch0 = grt.chain.create ()
  %ctx = mgp.context.create 1
  mef.output %ch0, %ctx, %weights, %gpu : !mef.chain, !mgp.context, !mgp.weights_registry, !mgp.device_context<<"gpu", 0>>
} execute (%ch0: !mef.chain, %ctx: !mgp.context, %weights: !mgp.weights_registry, %gpu: !mgp.device_context<<"gpu", 0>>) -> !mef.chain {
  %ch1 = mogg.routine.async (%ch0, %gpu) : (%a: !mef.chain, %d: !mgp.device_context<<"gpu", 0>>) -> !mef.chain {
    %u = mogg.async.unpack(%d) : !mgp.device_context<<"gpu", 0>>
    %c = mogg.rebind %u : !mgp.device_context<<"gpu", 0>> to !mogg.context
    %i = arith.constant 0 : i32
    mogg.call @blob8 %c, %i : !mogg.context, i32
    %r = mogg.async.ready
    mogg.output %r : !mef.chain
  } canBeFusedInto = true canFuseIntoOther = true inOutSignature = <"i."> isStructured = true {device = #M.device_ref<"gpu", 0>}
  %ch2 = mogg.routine.async (%ch1, %gpu) : (%a: !mef.chain, %d: !mgp.device_context<<"gpu", 0>>) -> !mef.chain {
    %u = mogg.async.unpack(%d) : !mgp.device_context<<"gpu", 0>>
    %c = mogg.rebind %u : !mgp.device_context<<"gpu", 0>> to !mogg.context
    mogg.call @kernel %c : !mogg.context
    %r = mogg.async.ready
    mogg.output %r : !mef.chain
  } canBeFusedInto = true canFuseIntoOther = true inOutSignature = <"i."> isStructured = true {device = #M.device_ref<"gpu", 0>}
  %ch3 = mogg.routine.async (%ch2, %gpu) : (%a: !mef.chain, %d: !mgp.device_context<<"gpu", 0>>) -> !mef.chain {
    %u = mogg.async.unpack(%d) : !mgp.device_context<<"gpu", 0>>
    %c = mogg.rebind %u : !mgp.device_context<<"gpu", 0>> to !mogg.context
    mogg.call @kernel %c : !mogg.context
    %r = mogg.async.ready
    mogg.output %r : !mef.chain
  } canBeFusedInto = true canFuseIntoOther = true inOutSignature = <"i."> isStructured = true {device = #M.device_ref<"gpu", 0>}
  %ch4 = mogg.routine.async (%ch3, %gpu) : (%a: !mef.chain, %d: !mgp.device_context<<"gpu", 0>>) -> !mef.chain {
    %u = mogg.async.unpack(%d) : !mgp.device_context<<"gpu", 0>>
    %c = mogg.rebind %u : !mgp.device_context<<"gpu", 0>> to !mogg.context
    %i = arith.constant 0 : i32
    mogg.call @blob8 %c, %i : !mogg.context, i32
    %r = mogg.async.ready
    mogg.output %r : !mef.chain
  } canBeFusedInto = true canFuseIntoOther = true inOutSignature = <"i."> isStructured = true {device = #M.device_ref<"gpu", 0>}
  mef.output %ch4 : !mef.chain
}
