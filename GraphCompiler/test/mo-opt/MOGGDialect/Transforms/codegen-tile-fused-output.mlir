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
// RUN: cat %t/*.mojo | FileCheck %s --check-prefix=CALL
// RUN: cat %t/*.mojo | FileCheck %s --check-prefix=STORE
// RUN: cat %t/*.mojo | FileCheck %s --check-prefix=STORE-CALL
// RUN: cat %t/*.mojo | FileCheck %s --check-prefix=EW
// RUN: cat %t/*.mojo | FileCheck %s --check-prefix=EW-CALL
// RUN: cat %t/*.mojo | FileCheck %s --check-prefixes=EW-REUSE,EW-SCRATCH
// RUN: cat %t/*.mojo | FileCheck %s --check-prefix=EW-SCRATCH-CALL

// The sm_100a tile `mo.matmul` declares its output with
// `_LegacyTileComputeOutput`, so the fused add becomes a
// `ComputeOutputFusionTile` whose `compute` stages the residual through the
// kernel's copier and returns the summed tile. The kernel gets it wrapped in
// `_MoggLegacyTileTransformFusionTensor`.
// CHECK: struct FusionStruct_{{[0-9]+}}[spec_0: {{.*}}, spec_1: {{.*}}](managed_tensor_slice.ComputeOutputFusionTile):
// CHECK:   var tile_0: layout.TileTensor[DType.float32, {{.*}}]
// CHECK:   var tile_1: layout.TileTensor[DType.float32, {{.*}}]
// CHECK:   def compute[dtype : DType, rank : Int, LayoutType : layout.TensorLayout, Copier : layout.tile_io.TileCopier](self, tile_coords: std.utils.coord.DynamicCoord[DType.int, rank], copier: Copier, val: layout.TileTensor[dtype, LayoutType, MutAnyOrigin]) -> layout.TileTensor[dtype, LayoutType, MutAnyOrigin]:
// CHECK:     var [[STAGE:.*]] = layout.TileTensor({{.*}}, val.layout)
// CHECK:     var [[SRC:.*]] = self.tile_1.tile[{{.*}}](layout.Coord(Int(tile_coords[0]), Int(tile_coords[1])))
// CHECK:     copier.copy([[STAGE]], [[SRC]].unsafe_address_space_cast[Copier.src_address_space]())
// CHECK:     var [[RHS:.*]] = layout.TileTensor({{.*}}AddressSpace.generic{{.*}}, val.layout)
// CHECK:     var [[SUM:.*]] = builtin_kernels.elementwise.Add.elementwise(val, [[RHS]])
// CHECK:     return rebind[layout.TileTensor[dtype, LayoutType, MutAnyOrigin]]([[SUM]])
// CALL: var [[W:var__[0-9]+]] = _MoggLegacyTileTransformFusionTensor[DType.float32, {{.*}}](var__{{[0-9]+}}, var__{{[0-9]+}}, var__{{[0-9]+}})
// CALL: MatmulTileSM100.execute[{{.*}}has_epilogue_fusion = True{{.*}}]([[W]], {{.*}})
// CALL: struct _MoggLegacyTileTransformFusionTensor[

module attributes {mo.device_info_mapping = {gpu = #M.device_info<"gpu", "cuda", "sm_100a", "", tile_based_fusion = true>}} {
mo.graph @matmul_residual_add(%a: !mo.tensor<[256, 256], f32, gpu:0>, %b: !mo.tensor<[256, 256], f32, gpu:0>, %z: !mo.tensor<[256, 256], f32, gpu:0>) -> !mo.tensor<[256, 256], f32, gpu:0> {
  %0 = mo.matmul(%a, %b) : (!mo.tensor<[256, 256], f32, gpu:0>, !mo.tensor<[256, 256], f32, gpu:0>) -> !mo.tensor<[256, 256], f32, gpu:0>
  %1 = mo.add(%0, %z) : !mo.tensor<[256, 256], f32, gpu:0>
  mo.output %1 : !mo.tensor<[256, 256], f32, gpu:0>
}

// The `tile_rms_norm` test kernel declares its output with
// `_LegacyTileStoreAccess`, so the fused mul becomes an `OutputFusionTile`
// whose `store` writes the product into its output capture with the kernel's
// store copier. The kernel gets it wrapped in
// `_MoggLegacyTileStoreFusionTensor`.
// STORE: struct FusionStruct_{{[0-9]+}}[{{.*}}](managed_tensor_slice.OutputFusionTile):
// STORE:   def store[dtype : DType, rank : Int, LayoutType : layout.TensorLayout, Copier : layout.tile_io.TileCopier, StoreCopier : layout.tile_io.TileCopier](self, tile_coords: std.utils.coord.DynamicCoord[DType.int, rank], copier: Copier, store_copier: StoreCopier, val: layout.TileTensor[dtype, LayoutType, MutAnyOrigin]):
// STORE:     copier.copy(
// STORE:     var [[PROD:.*]] = builtin_kernels.elementwise.Mul.elementwise(val, {{.*}})
// STORE:     var [[OUT:.*]] = self.tile_0.tile[{{.*}}](layout.Coord(Int(tile_coords[0]), Int(tile_coords[1])))
// STORE:     store_copier.copy([[OUT]].unsafe_address_space_cast[StoreCopier.dst_address_space](), [[PROD]].unsafe_address_space_cast[StoreCopier.src_address_space]())
// STORE-CALL: var [[W:var__[0-9]+]] = _MoggLegacyTileStoreFusionTensor[DType.float32, {{.*}}](var__{{[0-9]+}}, var__{{[0-9]+}})
// STORE-CALL: TileRMSNormStub.execute([[W]], {{.*}})
// STORE-CALL: struct _MoggLegacyTileStoreFusionTensor[

mo.graph @rms_norm_mul(%x: !mo.tensor<[256, 256], f32, gpu:0>, %gamma: !mo.tensor<[256], f32, gpu:0>, %scale: !mo.tensor<[256, 256], f32, gpu:0>) -> !mo.tensor<[256, 256], f32, gpu:0> {
  %0 = mo.custom [symbol = "tile_rms_norm", device = #M.device_ref<"gpu", 0>](%x, %gamma) : (!mo.tensor<[256, 256], f32, gpu:0>, !mo.tensor<[256], f32, gpu:0>) -> !mo.tensor<[256, 256], f32, gpu:0>
  %1 = mo.mul(%0, %scale) : !mo.tensor<[256, 256], f32, gpu:0>
  mo.output %1 : !mo.tensor<[256, 256], f32, gpu:0>
}

// A standalone elementwise chain becomes a `TileCompute` function that works in
// slots (`tile0` is `dst`, then the staged operands). The function gets the
// staged operand tiles as one `Tuple`. Each tile op writes through its first
// operand, so
// `(a + b) * c` computes in `tile1`, and the loop stores `tile1`
// (`result_slot = 1`) with no copy into `dst`.
// EW: def tile_fusion_{{[0-9]+}}[out_dtype : DType, //, *StagedTypes : layout.tile_tensor._TileTensorLike](index: layout.Coord, dst: layout.TileTensor[mut=True, out_dtype, ...], operands: Tuple[*StagedTypes]):
// EW-NEXT:     comptime Tile = layout.TileTensor[DType.float32, type_of(dst)._LayoutType, MutAnyOrigin, Engine=type_of(dst)._Engine, address_space=type_of(dst).address_space]
// EW-NEXT:     var tile1 = rebind[Tile](operands[0])
// EW-NEXT:     var tile2 = rebind[Tile](operands[1])
// EW-NEXT:     var tile3 = rebind[Tile](operands[2])
// EW-NEXT:     _ = builtin_kernels.elementwise.Add.elementwise(tile1, tile2)
// EW-NEXT:     _ = builtin_kernels.elementwise.Mul.elementwise(tile1, tile3)
// EW-CALL: builtin_primitives.primitives.foreach_fusion_tile[tile_fusion_{{[0-9]+}}, result_slot = 1](var__{{[0-9]+}}, var__{{[0-9]+}}, var__{{[0-9]+}}, var__{{[0-9]+}}, ctx = {{.*}})

mo.graph @add_mul(%a: !mo.tensor<[256, 256], f32, gpu:0>, %b: !mo.tensor<[256, 256], f32, gpu:0>, %c: !mo.tensor<[256, 256], f32, gpu:0>) -> !mo.tensor<[256, 256], f32, gpu:0> {
  %0 = mo.add(%a, %b) : !mo.tensor<[256, 256], f32, gpu:0>
  %1 = mo.mul(%0, %c) : !mo.tensor<[256, 256], f32, gpu:0>
  mo.output %1 : !mo.tensor<[256, 256], f32, gpu:0>
}

// `(a + b) * a`: `a` has a later user, so the sum is computed in a copy of
// `a` in `dst`.
// EW-REUSE: _ = builtin_kernels.elementwise.Cast.elementwise(tile0, tile1)
// EW-REUSE-NEXT: _ = builtin_kernels.elementwise.Add.elementwise(tile0, tile2)
// EW-REUSE-NEXT: _ = builtin_kernels.elementwise.Mul.elementwise(tile0, tile1)

mo.graph @add_mul_reuse(%a: !mo.tensor<[256, 256], f32, gpu:0>, %b: !mo.tensor<[256, 256], f32, gpu:0>) -> !mo.tensor<[256, 256], f32, gpu:0> {
  %0 = mo.add(%a, %b) : !mo.tensor<[256, 256], f32, gpu:0>
  %1 = mo.mul(%0, %a) : !mo.tensor<[256, 256], f32, gpu:0>
  mo.output %1 : !mo.tensor<[256, 256], f32, gpu:0>
}

// `((a + b) + a * b) * a`: `a` is copied twice. The first copy goes in `dst`,
// which then holds the sum. At `a * b`, `dst`, `a` and `b` are all live, so
// the second copy takes a scratch tile. The body starts with the same two
// lines as the reuse body, so one FileCheck run checks both, in order.
// EW-SCRATCH-CALL: foreach_fusion_tile[tile_fusion_{{[0-9]+}}, scratch_dtypes = ParameterList.Of[DType.float32]()](
// EW-SCRATCH: _ = builtin_kernels.elementwise.Cast.elementwise(tile0, tile1)
// EW-SCRATCH-NEXT: _ = builtin_kernels.elementwise.Add.elementwise(tile0, tile2)
// EW-SCRATCH-NEXT: _ = builtin_kernels.elementwise.Cast.elementwise(tile3, tile1)
// EW-SCRATCH-NEXT: _ = builtin_kernels.elementwise.Mul.elementwise(tile3, tile2)
// EW-SCRATCH-NEXT: _ = builtin_kernels.elementwise.Add.elementwise(tile0, tile3)
// EW-SCRATCH-NEXT: _ = builtin_kernels.elementwise.Mul.elementwise(tile0, tile1)

mo.graph @add_mul_scratch(%a: !mo.tensor<[256, 256], f32, gpu:0>, %b: !mo.tensor<[256, 256], f32, gpu:0>) -> !mo.tensor<[256, 256], f32, gpu:0> {
  %0 = mo.add(%a, %b) : !mo.tensor<[256, 256], f32, gpu:0>
  %1 = mo.mul(%a, %b) : !mo.tensor<[256, 256], f32, gpu:0>
  %2 = mo.add(%0, %1) : !mo.tensor<[256, 256], f32, gpu:0>
  %3 = mo.mul(%2, %a) : !mo.tensor<[256, 256], f32, gpu:0>
  mo.output %3 : !mo.tensor<[256, 256], f32, gpu:0>
}
}
