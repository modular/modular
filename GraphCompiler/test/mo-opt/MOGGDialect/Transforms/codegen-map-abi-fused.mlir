// RUN: rm -rf %t && mkdir -p %t
// RUN: env MODULAR_DEBUG=ir-output-dir=%t mo-opt %s \
// RUN:   --mogg-import-packages="mojo-pkg-paths=%kernel_api_test_lib" \
// RUN:   --mo-to-map --map-fuse-kernels \
// RUN:   --map-outline-structured-kernel-bodies \
// RUN:   --canonicalize --cse --map-to-mogg \
// RUN:   --mogg-conform-call-operands \
// RUN:   --mogg-outline-routines --mogg-to-mgp --mogg-emit-mojo \
// RUN:   -verify-each=false
// RUN: cat %t/*.mojo | FileCheck %s
// RUN: cat %t/*.mojo | FileCheck %s --check-prefix=NOPARAM
// RUN: cat %t/*.mojo | FileCheck %s --check-prefix=COMPUTE

// End-to-end Mojo emission for MAP-ABI fused (store-epilogue) outputs
// (TensorCreateEpilogueOp::emitMojo plus the CallOpaqueOp fused branch). A
// `map.iter.epilogue` store lowers directly to a `mogg.tensor.create.epilogue`
// holding its own epilogue body (no separate lambda op); emission builds an
// explicit-capture `OutputStoreFunctor` conforming to `OutputStoreFusion` by
// recursively lowering the epilogue body's own ops (its `mogg.tensor.store`
// becomes the functor's own store statement), then wraps it in a
// `_MoggOutputStoreFusionTensor` over the store target's layout, which the
// kernel takes as its trait-bound fused output. The whole path is
// `@__parameter`-free (NOPARAM below). None of these graphs fuses anything
// INTO its epilogue, so the execute call reads `has_epilogue_fusion = False`:
// the wrapping happens regardless, because every fusible output is wrapped.
//
// The pipeline runs through `mogg-to-mgp` (so the region consumes the outlined
// stub), then emits; `mogg-emit-mojo` still erases the stub, so
// `-verify-each=false` tolerates the dangling `mogg.call`. `mogg-to-mgp`
// names the `ir-output-dir` dump after the graphs (not `graph.mojo`), so the
// checks read `%t/*.mojo`.

// One fused output: the functor captures the store target's tensor, and a
// `_MoggOutputStoreFusionTensor` wraps it. The wrapper is the DPS output of
// the execute call.
// CHECK: def __custom__map_lower_one_fused_output({{.*}}: std.memory.OpaquePointer[MutAnyOrigin], [[OUT0:[a-z_0-9]+]]: std.memory.OpaquePointer[MutAnyOrigin], {{.*}}DeviceContext) raises:
// CHECK: var [[CAP0:[a-z_0-9]+]] = builtin_primitives.primitives.mogg_tensor_init[DType.float32]([[OUT0]].unsafe_bitcast[NoneType](), {{.*}})
// CHECK: var [[F0:.*]] = OutputStoreFunctor{{[0-9_]*}}[{{.*}}]([[CAP0]])
// CHECK: var [[W0:.*]] = _MoggOutputStoreFusionTensor[{{.*}}]([[F0]], {{.*}})
// CHECK: {{.*}}.MapLowerOneFusedOutput.execute[has_epilogue_fusion = False]([[W0]], {{.*}})

mo.graph @one_fused(%a: !mo.tensor<[2, 2], f32>) -> !mo.tensor<[2, 2], f32> {
  %c = mo.custom [symbol = "map_lower_one_fused_output", device = #M.device_ref<"cpu", 0>](%a) : (!mo.tensor<[2, 2], f32>) -> !mo.tensor<[2, 2], f32>
  mo.output %c : !mo.tensor<[2, 2], f32>
}

// Two fused outputs: one functor + wrapper per output, both wrappers passed to
// a single fused execute call.
// CHECK-DAG: {{.*}}.MapLowerTwoFusedOutputs.execute[has_epilogue_fusion = False]
// CHECK-DAG: {{.*}}.MapLowerPartialFusedOutputs.execute[has_epilogue_fusion = False]

mo.graph @two_fused(%a: !mo.tensor<[2, 2], f32>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>) {
  %c:2 = mo.custom [symbol = "map_lower_two_fused_outputs", device = #M.device_ref<"cpu", 0>](%a) : (!mo.tensor<[2, 2], f32>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>)
  mo.output %c#0, %c#1 : !mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>
}

// Partial: res0 fused (store epilogue), res1 plain output. The plain output is a
// dense trait argument; only res0 is wrapped.
mo.graph @partial_fused(%a: !mo.tensor<[2, 2], f32>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>) {
  %c:2 = mo.custom [symbol = "map_lower_partial_fused_outputs", device = #M.device_ref<"cpu", 0>](%a) : (!mo.tensor<[2, 2], f32>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>)
  mo.output %c#0, %c#1 : !mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>
}

// Dynamic dim: the `!mogg.dim` handle arrives as a trailing `Int` argument
// (mirroring the plain-stub handling in codegen-map-abi-stub.mlir) and
// feeds a runtime `Scalar[DType.int]` Coord component instead of an
// all-compile-time `layout.Idx` Coord; the fused-output functor/bind/
// execute shape is otherwise identical to the static case above.
// CHECK: def {{__[A-Za-z0-9_]+}}({{.*}}: std.memory.OpaquePointer[MutAnyOrigin], [[OUTD:[a-z_0-9]+]]: std.memory.OpaquePointer[MutAnyOrigin], [[DIM:.*]]: Int, {{.*}}: {{.*}}DeviceContext) raises:
// CHECK:   var {{.*}} = layout.Coord(Scalar[DType.int]([[DIM]]), layout.Idx[2])
// CHECK:   var [[CAPD:[a-z_0-9]+]] = builtin_primitives.primitives.mogg_tensor_init[DType.float32]([[OUTD]].unsafe_bitcast[NoneType](), {{.*}})
// CHECK:   var [[FD:.*]] = OutputStoreFunctor{{[0-9_]*}}[{{.*}}]([[CAPD]])
// CHECK:   var [[WD:.*]] = _MoggOutputStoreFusionTensor[{{.*}}]([[FD]], {{.*}})
// CHECK:   {{.*}}.MapLowerOneFusedOutput.execute[has_epilogue_fusion = False]([[WD]], {{.*}})

mo.graph @one_fused_dynamic(%a: !mo.tensor<[batch, 2], f32>) -> !mo.tensor<[batch, 2], f32> {
  %c = mo.custom [symbol = "map_lower_one_fused_output", device = #M.device_ref<"cpu", 0>](%a) : (!mo.tensor<[batch, 2], f32>) -> !mo.tensor<[batch, 2], f32>
  mo.output %c : !mo.tensor<[batch, 2], f32>
}

// Real-body kernel (not a signature-only `map_lower_*` stub) with a real
// downstream op fused into its epilogue, dynamic shape. Confirms the fused
// elementwise add gets inlined into the functor's own `store` body (a
// second capture loaded and passed to `AddElementwise.elementwise`) exactly
// like the static case, and that a real (non-empty) kernel body reaches
// `execute` the same way `map_lower_one_fused_output` does above. Unlike the
// text-golden-only checks above, this exact scenario also has real
// end-to-end compile+run coverage: see
// add-fuse-output-epilogue-fusion-dynamic.mlir
// (GraphCompiler/test/integration/cpu/E2E/NewFusion/). All `def ..._mogg(...)`
// functions are emitted before any struct definitions, so this
// function-level check must run before the generic functor-struct-shape
// check below (which lands in the later struct section); its own struct-body
// check (the fused elementwise-add specific one) is placed after that check
// instead, further down.
// CHECK: def {{__[A-Za-z0-9_]+}}({{.*}}: std.memory.OpaquePointer[MutAnyOrigin], {{.*}}: std.memory.OpaquePointer[MutAnyOrigin], [[BIAS:[a-z_0-9]+]]: std.memory.OpaquePointer[MutAnyOrigin], [[OUTR:[a-z_0-9]+]]: std.memory.OpaquePointer[MutAnyOrigin], [[DIM2:.*]]: Int, {{.*}}: {{.*}}DeviceContext) raises:
// CHECK:   var {{.*}} = layout.Coord(Scalar[DType.int]([[DIM2]]), layout.Idx[2])
// CHECK-DAG: var [[CAPB:[a-z_0-9]+]] = builtin_primitives.primitives.mogg_tensor_init[DType.float32]([[BIAS]].unsafe_bitcast[NoneType](), {{.*}})
// CHECK-DAG: var [[CAPR:[a-z_0-9]+]] = builtin_primitives.primitives.mogg_tensor_init[DType.float32]([[OUTR]].unsafe_bitcast[NoneType](), {{.*}})
// CHECK:   var [[FR:.*]] = OutputStoreFunctor{{[0-9_]*}}[{{.*}}, {{.*}}]([[CAPR]], [[CAPB]])
// CHECK:   var [[WR:.*]] = _MoggOutputStoreFusionTensor[{{.*}}]([[FR]], {{.*}})
// CHECK:   {{.*}}.AddFuseOutput.execute([[WR]], {{.*}})

mo.graph @real_kernel_fused_dynamic(%a: !mo.tensor<[batch, 2], f32>, %b: !mo.tensor<[batch, 2], f32>, %bias: !mo.tensor<[batch, 2], f32>) -> !mo.tensor<[batch, 2], f32> {
  %sum = mo.custom [symbol = "imposter_add_fuse_output", device = #M.device_ref<"cpu", 0>](%a, %b) : (!mo.tensor<[batch, 2], f32>, !mo.tensor<[batch, 2], f32>) -> !mo.tensor<[batch, 2], f32>
  %out = mo.custom [symbol = "imposter_add_elementwise", device = #M.device_ref<"cpu", 0>](%sum, %bias) : (!mo.tensor<[batch, 2], f32>, !mo.tensor<[batch, 2], f32>) -> !mo.tensor<[batch, 2], f32>
  mo.output %out : !mo.tensor<[batch, 2], f32>
}

// The functor struct is built via the scoped `structDecl` overload, with the
// `__call__` body produced by recursively lowering the epilogue's own body ops
// (`TensorStoreOp::emitMojo`) instead of substituted into a fixed Mojo
// template. Each capture's `dtype` is a concrete literal read from its own
// defining `mogg.tensor.create` and baked directly into its field types; only
// its static spec is a struct param (one per capture). `OutputStoreFusion`'s
// `__call__` takes a `Coord` index, and `value` gets rebound to the literal
// dtype (not the method's own still-symbolic `dtype` param) so the store
// type-checks against a concrete type. NO `@__parameter`.
// CHECK:      struct OutputStoreFunctor{{[0-9_]*}}[[[SPEC:[a-zA-Z0-9_]+]]: {{.*}}StaticTensorSpec[DType.float32, _, ...]](OutputStoreFusion, ImplicitlyCopyable, RegisterPassable):
// CHECK-NEXT:     var [[TILEF:[a-zA-Z0-9_]+]]: layout.TileTensor[DType.float32, {{.*}}Layout[shape_types = Self.[[SPEC]].static_layout._shape_types, {{.*}}], MutUnsafeUntrackedOrigin]
// CHECK:          @inline(.always)
// CHECK-NEXT:     def __call__[dtype : DType, rank : Int, simd_width : Int, element_alignment : Int = 1](self, idx: layout.Coord, value: SIMD[dtype, simd_width]):
// CHECK-NEXT:         var [[REBOUND:.*]] = rebind[SIMD[DType.float32, simd_width]](value)
// CHECK-NEXT:         {{.*}}simd_store_into_tile[alignment = Self.[[SPEC]].alignment, element_alignment = element_alignment](self.[[TILEF]], {{.*}}, rebind[SIMD[{{.*}}, simd_width]]([[REBOUND]]))

// The advanced-fusion emit path must be entirely `@__parameter`-free.
// NOPARAM-NOT: @__parameter

// `real_kernel_fused_dynamic`'s own struct-body check, placed here (after the
// generic one-capture struct-shape check above) since struct definitions
// follow all `def ..._mogg(...)` functions in the emitted file. Its functor is
// the LAST of the six store functors emitted, and neither the struct header
// nor the `def __call__[...]` signature discriminates it on its own -- and
// FileCheck does not backtrack a `CHECK-NEXT` chain onto a later candidate.
// The generic check above already consumed the first functor, so walk past the
// four single-capture ones that follow it by count and anchor on the last,
// which is the only two-spec-param store functor.
// CHECK-COUNT-4: struct OutputStoreFunctor{{[0-9_]*}}[{{[a-zA-Z0-9_]+}}: {{.*}}StaticTensorSpec[DType.float32, _, ...]](OutputStoreFusion, ImplicitlyCopyable, RegisterPassable):
// CHECK:      struct OutputStoreFunctor{{[0-9_]*}}[[[SPEC0:[a-zA-Z0-9_]+]]: {{.*}}StaticTensorSpec[DType.float32, _, ...], [[SPEC1:[a-zA-Z0-9_]+]]: {{.*}}StaticTensorSpec[DType.float32, _, ...]](OutputStoreFusion, ImplicitlyCopyable, RegisterPassable):
// CHECK-NEXT:     var [[TILEF0:[a-zA-Z0-9_]+]]: layout.TileTensor[DType.float32, {{.*}}Layout[shape_types = Self.[[SPEC0]].static_layout._shape_types, {{.*}}], MutUnsafeUntrackedOrigin]
// CHECK-NEXT:     var [[TILEF1:[a-zA-Z0-9_]+]]: layout.TileTensor[DType.float32, {{.*}}Layout[shape_types = Self.[[SPEC1]].static_layout._shape_types, {{.*}}], MutUnsafeUntrackedOrigin]
// CHECK:          def __call__[dtype : DType, rank : Int, simd_width : Int, element_alignment : Int = 1](self, idx: layout.Coord, value: SIMD[dtype, simd_width]):
// CHECK-NEXT:         var [[REBOUND2:.*]] = rebind[SIMD[DType.float32, simd_width]](value)
// CHECK-NEXT:         var [[LOADED:.*]] = {{.*}}simd_load_from_tile[alignment = Self.[[SPEC1]].alignment, simd_width = simd_width, element_alignment = element_alignment](self.[[TILEF1]], {{.*}})
// CHECK-NEXT:         var [[SUM:.*]] = testing_kernels.testing_kernels.AddElementwise.elementwise[dtype = DType.float32]([[REBOUND2]], [[LOADED]])
// CHECK-NEXT:         {{.*}}simd_store_into_tile[alignment = Self.[[SPEC0]].alignment, element_alignment = element_alignment](self.[[TILEF0]], {{.*}}, rebind[SIMD[{{.*}}, simd_width]]([[SUM]]))

// A kernel declaring `_LegacyComputeOutput` gets a LEGACY COMPUTE functor: it
// conforms to `LegacyComputeFusion`, its `__call__` RETURNS the computed value
// rather than storing it, and a `_MoggLegacyComputeTensor` wraps it. The
// primary kernel performs the one store. All `def ..._mogg(...)` functions are
// emitted before any struct definitions, so these three land in different
// sections; match them order-independently.
// COMPUTE-DAG: _MoggLegacyComputeTensor[
// COMPUTE-DAG: struct LegacyComputeFunctor{{[0-9_]*}}[{{.*}}](LegacyComputeFusion, ImplicitlyCopyable, RegisterPassable):
// COMPUTE-DAG: def __call__[{{.*}}](self, idx: {{.*}}, value: SIMD[dtype, simd_width]) -> SIMD[dtype, simd_width]:

mo.graph @compute_lambda(%a: !mo.tensor<[2, 2], f32>, %b: !mo.tensor<[2, 2], f32>, %bias: !mo.tensor<[2, 2], f32>) -> !mo.tensor<[2, 2], f32> {
  %sum = mo.custom [symbol = "imposter_add_compute_fusion", device = #M.device_ref<"cpu", 0>](%a, %b) : (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>) -> !mo.tensor<[2, 2], f32>
  %out = mo.add(%sum, %bias) : !mo.tensor<[2, 2], f32>
  mo.output %out : !mo.tensor<[2, 2], f32>
}
