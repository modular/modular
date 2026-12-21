// RUN: mo-opt %s --mlir-very-unsafe-disable-verifier-on-parsing --gc-pipeline-pre-jit="dump-mojo-text=true" -o /dev/null 2>&1 | FileCheck %s

// Rowwise kernels with a map phase, written as MAP IR: the pipeline imports
// the monoids and elementwise kernels they name, so the parser can't verify
// them first. Row-level ops run once per row at the fold's width, and a map
// phase prints as `row.elementwise`, reading row values as `.slice[w]()`.

// An rms_norm written as MAP IR: the row-level divide, add and rsqrt run once
// per row at the fold's width; the map phase reads the result as `.slice[w]()`
// and loads gamma at the context's element alignment, like the hand-written
// kernel.
// CHECK-LABEL: def __iter_opaque(
// CHECK:       var [[ROW4:.*]] = algorithm.rowwise.Row[params, DType.float32, DType.float32, 1, {{.*}}, keep_tile = True](row_coords, layout.Idx[128], row_ctx, [[LOAD4:load_+[0-9]+]])
// CHECK:       var [[ACC4:.*]] = [[ROW4]].reduce[builtin_kernels.monoids.ReduceSum[dtype = DType.float32, W = params.simd_width]]
// CHECK-NEXT:  var [[MS:.*]] = builtin_kernels.elementwise.Div.elementwise[dtype = DType.float32]([[ACC4]].acc, SIMD[DType.float32, params.simd_width](128.0))
// CHECK-NEXT:  var [[V:.*]] = builtin_kernels.elementwise.Add.elementwise[dtype = DType.float32]([[MS]], SIMD[DType.float32, params.simd_width](9.99999997E-7))
// CHECK-NEXT:  var [[INV:.*]] = builtin_kernels.elementwise.Rsqrt.elementwise[dtype = DType.float32]([[V]])
// CHECK-NEXT:  @__allow_legacy_any_origin_fields
// CHECK-NEXT:  @inline(.always)
// CHECK-NEXT:  def [[EW:elementwise_+[0-9]+]][w : Int](tile: SIMD[DType.float32, w], idx: {{.*}}) {var}:
// CHECK-NEXT:    comptime [[AL:.*]] = algorithm.rowwise_types.Context[params].element_alignment[DType.float32, w]()
// CHECK-NEXT:    var [[NX:.*]] = builtin_kernels.elementwise.Mul.elementwise[dtype = DType.float32](tile, [[INV]].slice[w]())
// CHECK-NEXT:    var [[G:.*]] = managed_tensor_slice.simd_load_from_tile[{{.*}}simd_width = w, element_alignment = [[AL]]]({{.*}}idx
// CHECK-NEXT:    var [[Y:.*]] = builtin_kernels.elementwise.Mul.elementwise[dtype = DType.float32]([[NX]], [[G]])
// CHECK-NEXT:    managed_tensor_slice.simd_store_into_tile[{{.*}}element_alignment = [[AL]]]({{.*}}idx{{.*}}[[Y]]))
// CHECK:       [[ROW4]].elementwise([[EW]], [[LOAD4]])
// CHECK:       {{.*}}._rowwise[builtin_kernels.monoids.ReduceSum[dtype = DType.float32, W = 1], DType.float32, DType.float32, axis = 1, num_phases = 2, computationally_expensive = True, dtype_size = 4]
mo.graph @rmsNorm(%x: !mo.tensor<[8, 128], f32>, %g: !mo.tensor<[128], f32>) -> !mo.tensor<[8, 128], f32> {
  %n = mo.constant <#M.dense_array<1.280000e+02> : tensor<f32>> : !mo.tensor<[], f32>
  %e = mo.constant <#M.dense_array<9.99999997E-7> : tensor<f32>> : !mo.tensor<[], f32>
  %r = map.iter.rowwise<[8, 128], axis = 1>
      inputs  (%x: !mo.tensor<[8, 128], f32>, %g: !mo.tensor<[128], f32>, %n: !mo.tensor<[], f32>, %e: !mo.tensor<[], f32>)
      outputs (%out: !mo.tensor<[8, 128], f32>)
      row     (%row: !map.index<2>) -> !mo.tensor<[8, 128], f32> {
    %acc = map.iter.reduce @builtin_kernels.monoids.ReduceSum index (%i: !map.index<2>) -> f32 {
      %v = map.load %x[%i] : !mo.tensor<[8, 128], f32>
      %sq = map.call.elementwise @builtin_kernels.elementwise.Mul(%v, %v) : f32, f32 -> f32
      map.yield %sq : f32
    }
    %si = map.index.broadcast<#map.index.broadcast.spec<[] -> [8, 1]>> (%row) : !map.index<2> -> !map.index<0>
    %nv = map.load %n[%si] : !mo.tensor<[], f32>
    %ms = map.call.elementwise @builtin_kernels.elementwise.Div(%acc, %nv) : f32, f32 -> f32
    %ev = map.load %e[%si] : !mo.tensor<[], f32>
    %vv = map.call.elementwise @builtin_kernels.elementwise.Add(%ms, %ev) : f32, f32 -> f32
    %inv = map.call.elementwise @builtin_kernels.elementwise.Rsqrt(%vv) : f32 -> f32
    map.iter.map index (%j: !map.index<2>) {
      %xv = map.load %x[%j] : !mo.tensor<[8, 128], f32>
      %nx = map.call.elementwise @builtin_kernels.elementwise.Mul(%xv, %inv) : f32, f32 -> f32
      %gi = map.index.broadcast<#map.index.broadcast.spec<[128] -> [8, 128]>> (%j) : !map.index<2> -> !map.index<1>
      %gv = map.load %g[%gi] : !mo.tensor<[128], f32>
      %y = map.call.elementwise @builtin_kernels.elementwise.Mul(%nx, %gv) : f32, f32 -> f32
      map.store %out[%j] = %y : !mo.tensor<[8, 128], f32>
    }
  }
  mo.output %r : !mo.tensor<[8, 128], f32>
}

// A map phase over a dynamic axis: the Row keeps the tile, the row-level rsqrt runs
// once per row, and the phase reads it as `.slice[w]()`.
// CHECK-LABEL: def __iter_opaque_0(
// CHECK:       var [[ROW3:.*]] = algorithm.rowwise.Row[params, DType.float32, DType.float32, 1, {{.*}}, keep_tile = True](row_coords, Int({{.*}}[1].value()), row_ctx, [[LOAD3:load_+[0-9]+]])
// CHECK:       var [[ACC3:.*]] = [[ROW3]].reduce[
// CHECK-NEXT:  var [[INV:.*]] = builtin_kernels.elementwise.Rsqrt.elementwise[{{.*}}]([[ACC3]].acc)
// CHECK-NEXT:  @__allow_legacy_any_origin_fields
// CHECK-NEXT:  @inline(.always)
// CHECK-NEXT:  def [[EW:elementwise_+[0-9]+]][w : Int](tile: SIMD[DType.float32, w], {{.*}}) {var}:
// CHECK-NEXT:    comptime [[AL:.*]] = algorithm.rowwise_types.Context[params].element_alignment[DType.float32, w]()
// CHECK-NEXT:    var [[N:.*]] = builtin_kernels.elementwise.Mul.elementwise[{{.*}}](tile, [[INV]].slice[w]())
// CHECK-NEXT:    managed_tensor_slice.simd_store_into_tile[{{.*}}element_alignment = [[AL]]]({{.*}}idx{{.*}}[[N]]))
// CHECK:       [[ROW3]].elementwise([[EW]], [[LOAD3]])
// CHECK:       _rowwise[{{.*}}num_phases = 2, computationally_expensive = True, dtype_size = 4]
mo.graph @normalize<M, N>(%x: !mo.tensor<[M, N], f32>) -> !mo.tensor<[M, N], f32> {
  %r = map.iter.rowwise<[M, N], axis = 1>
      inputs  (%x: !mo.tensor<[M, N], f32>)
      outputs (%out: !mo.tensor<[M, N], f32>)
      row     (%row: !map.index<2>) -> !mo.tensor<[M, N], f32> {
    %acc = map.iter.reduce @builtin_kernels.monoids.ReduceSum index (%i: !map.index<2>) -> f32 {
      %v = map.load %x[%i] : !mo.tensor<[M, N], f32>
      %sq = map.call.elementwise @builtin_kernels.elementwise.Mul(%v, %v) : f32, f32 -> f32
      map.yield %sq : f32
    }
    %inv = map.call.elementwise @builtin_kernels.elementwise.Rsqrt(%acc) : f32 -> f32
    map.iter.map index (%j: !map.index<2>) {
      %v = map.load %x[%j] : !mo.tensor<[M, N], f32>
      %y = map.call.elementwise @builtin_kernels.elementwise.Mul(%v, %inv) : f32, f32 -> f32
      map.store %out[%j] = %y : !mo.tensor<[M, N], f32>
    }
  }
  mo.output %r : !mo.tensor<[M, N], f32>
}

// A per-row input a map phase reads through a row value: it loads once per
// row, one lane per row, and spreads to the fold's width.
// CHECK-LABEL: def __iter_opaque_1(
// CHECK:       var [[ROW5:.*]] = algorithm.rowwise.Row[
// CHECK:       var [[ACC5:.*]] = [[ROW5]].reduce[
// CHECK-NEXT:  var [[S:.*]] = managed_tensor_slice.simd_load_from_tile[{{.*}}simd_width = params.emit_tile_width{{.*}}algorithm.rowwise_types.at_axis[1]([[ROW5]].row_coord, 0)
// CHECK-NEXT:  var [[SW:.*]] = {{.*}}._rowwise_splat_lane([[ROW5]], [[S]])
// CHECK-NEXT:  var [[INV:.*]] = builtin_kernels.elementwise.Mul.elementwise[{{.*}}]([[ACC5]].acc, [[SW]])
// CHECK-NEXT:  @__allow_legacy_any_origin_fields
// CHECK-NEXT:  @inline(.always)
// CHECK-NEXT:  def [[EW:elementwise_+[0-9]+]][w : Int](tile: SIMD[DType.float32, w], {{.*}}) {var}:
// CHECK:         builtin_kernels.elementwise.Mul.elementwise[{{.*}}](tile, [[INV]].slice[w]())
mo.graph @scaleByRow(%x: !mo.tensor<[8, 128], f32>, %s: !mo.tensor<[8, 1], f32>) -> !mo.tensor<[8, 128], f32> {
  %r = map.iter.rowwise<[8, 128], axis = 1>
      inputs  (%x: !mo.tensor<[8, 128], f32>, %s: !mo.tensor<[8, 1], f32>)
      outputs (%out: !mo.tensor<[8, 128], f32>)
      row     (%row: !map.index<2>) -> !mo.tensor<[8, 128], f32> {
    %acc = map.iter.reduce @builtin_kernels.monoids.ReduceSum index (%i: !map.index<2>) -> f32 {
      %v = map.load %x[%i] : !mo.tensor<[8, 128], f32>
      map.yield %v : f32
    }
    %sv = map.load %s[%row] : !mo.tensor<[8, 1], f32>
    %inv = map.call.elementwise @builtin_kernels.elementwise.Mul(%acc, %sv) : f32, f32 -> f32
    map.iter.map index (%j: !map.index<2>) {
      %v = map.load %x[%j] : !mo.tensor<[8, 128], f32>
      %y = map.call.elementwise @builtin_kernels.elementwise.Mul(%v, %inv) : f32, f32 -> f32
      map.store %out[%j] = %y : !mo.tensor<[8, 128], f32>
    }
  }
  mo.output %r : !mo.tensor<[8, 128], f32>
}

// A softmax written as MAP IR: the second fold and the map phase read the
// first fold's result as `.slice[w]()`, one phase per fold plus the map phase.
// CHECK-LABEL: def __iter_opaque_2(
// CHECK:       var [[ROW6:.*]] = algorithm.rowwise.Row[params, DType.float32, DType.float32, 1, {{.*}}, keep_tile = True](row_coords, layout.Idx[128], row_ctx, [[LOAD6:load_+[0-9]+]])
// CHECK:       var [[MAX6:.*]] = [[ROW6]].reduce[builtin_kernels.monoids.ReduceMax[dtype = DType.float32, W = params.simd_width]]
// CHECK-NEXT:  @__allow_legacy_any_origin_fields
// CHECK-NEXT:  @inline(.always)
// CHECK-NEXT:  def {{contribute_+[0-9]+}}[w : Int](tile: SIMD[DType.float32, w], {{.*}}) {var} -> SIMD[DType.float32, w]:
// CHECK-NEXT:    comptime {{.*}} = algorithm.rowwise_types.Context[params].element_alignment[{{.*}}, w]()
// CHECK-NEXT:    var [[D6:.*]] = builtin_kernels.elementwise.Sub.elementwise[dtype = DType.float32](tile, [[MAX6]].acc.slice[w]())
// CHECK-NEXT:    var [[E6:.*]] = builtin_kernels.elementwise.Exp.elementwise[dtype = DType.float32]([[D6]])
// CHECK-NEXT:    return [[E6]]
// CHECK:       var [[SUM6:.*]] = [[ROW6]].reduce[builtin_kernels.monoids.ReduceSum[dtype = DType.float32, W = params.simd_width]]
// CHECK:       def [[EW6:elementwise_+[0-9]+]][w : Int]
// CHECK:         builtin_kernels.elementwise.Div.elementwise[dtype = DType.float32]({{.*}}, [[SUM6]].acc.slice[w]())
// CHECK:       [[ROW6]].elementwise([[EW6]], [[LOAD6]])
// CHECK:       _rowwise[{{.*}}num_phases = 3, computationally_expensive = True, dtype_size = 4]
mo.graph @softmax(%x: !mo.tensor<[8, 128], f32>) -> !mo.tensor<[8, 128], f32> {
  %r = map.iter.rowwise<[8, 128], axis = 1>
      inputs  (%x: !mo.tensor<[8, 128], f32>)
      outputs (%out: !mo.tensor<[8, 128], f32>)
      row     (%row: !map.index<2>) -> !mo.tensor<[8, 128], f32> {
    %max = map.iter.reduce @builtin_kernels.monoids.ReduceMax index (%i: !map.index<2>) -> f32 {
      %v = map.load %x[%i] : !mo.tensor<[8, 128], f32>
      map.yield %v : f32
    }
    %sum = map.iter.reduce @builtin_kernels.monoids.ReduceSum index (%i: !map.index<2>) -> f32 {
      %v = map.load %x[%i] : !mo.tensor<[8, 128], f32>
      %d = map.call.elementwise @builtin_kernels.elementwise.Sub(%v, %max) : f32, f32 -> f32
      %e = map.call.elementwise @builtin_kernels.elementwise.Exp(%d) : f32 -> f32
      map.yield %e : f32
    }
    map.iter.map index (%j: !map.index<2>) {
      %v = map.load %x[%j] : !mo.tensor<[8, 128], f32>
      %d = map.call.elementwise @builtin_kernels.elementwise.Sub(%v, %max) : f32, f32 -> f32
      %e = map.call.elementwise @builtin_kernels.elementwise.Exp(%d) : f32 -> f32
      %y = map.call.elementwise @builtin_kernels.elementwise.Div(%e, %sum) : f32, f32 -> f32
      map.store %out[%j] = %y : !mo.tensor<[8, 128], f32>
    }
  }
  mo.output %r : !mo.tensor<[8, 128], f32>
}

// rms_norm(rms_norm(x) + residual) written as MAP IR: a cache computes
// h = rms_norm(x) + residual once per element, stores it, and the second fold
// and the map phase read it back through the cached overloads, which take the
// cache first and its `compute` last. The fold of the cache isn't a phase of
// its own, and the row doesn't split.
// CHECK-LABEL: def __iter_opaque_3(
// CHECK:       var [[ROW7:.*]] = algorithm.rowwise.Row[params, DType.float32, DType.bfloat16, 1, {{.*}}, keep_tile = True](row_coords, layout.Idx[128], row_ctx, [[LOAD7:load_+[0-9]+]])
// CHECK:       [[ROW7]].reduce[builtin_kernels.monoids.ReduceSum[dtype = DType.float32, W = params.simd_width]]({{contribute_+[0-9]+}}, [[LOAD7]])
// CHECK:       var [[INV7:.*]] = builtin_kernels.elementwise.Rsqrt.elementwise
// CHECK-NEXT:  @__allow_legacy_any_origin_fields
// CHECK-NEXT:  @inline(.always)
// CHECK-NEXT:  def [[COMPUTE7:compute_+[0-9]+]][w : Int](tile: SIMD[DType.bfloat16, w], idx: {{.*}}) {var} -> SIMD[DType.bfloat16, w]:
// CHECK-NEXT:    comptime [[AL7:.*]] = algorithm.rowwise_types.Context[params].element_alignment[DType.bfloat16, w]()
// CHECK-NEXT:    var [[XA7:.*]] = builtin_kernels.elementwise.Cast.elementwise[out_dtype = DType.float32](tile)
// CHECK-NEXT:    builtin_kernels.elementwise.Mul.elementwise[dtype = DType.float32]([[XA7]], [[INV7]].slice[w]())
// CHECK:         var [[H7:.*]] = builtin_kernels.elementwise.Add.elementwise[dtype = DType.bfloat16]
// CHECK-NEXT:    managed_tensor_slice.simd_store_into_tile[{{.*}}element_alignment = [[AL7]]]({{.*}}idx{{.*}}[[H7]]))
// CHECK-NEXT:    return [[H7]]
// CHECK:       var [[CACHE7:.*]] = [[ROW7]].cache[DType.bfloat16, shared = False]([[COMPUTE7]])
// CHECK-NEXT:  @__allow_legacy_any_origin_fields
// CHECK-NEXT:  @inline(.always)
// CHECK-NEXT:  def [[C7:contribute_+[0-9]+]][w : Int](tile: SIMD[DType.bfloat16, w], {{.*}}) {var} -> SIMD[DType.float32, w]:
// CHECK:       [[ROW7]].reduce[builtin_kernels.monoids.ReduceSum[dtype = DType.float32, W = params.simd_width]]([[CACHE7]], [[C7]], [[LOAD7]], [[COMPUTE7]])
// CHECK:       def [[EW7:elementwise_+[0-9]+]][w : Int](tile: SIMD[DType.bfloat16, w], {{.*}}) {var}:
// CHECK:       [[ROW7]].elementwise([[CACHE7]], [[EW7]], [[LOAD7]], [[COMPUTE7]])
// CHECK:       _rowwise[{{.*}}num_phases = 2, computationally_expensive = True, dtype_size = 0]
mo.graph @residual(%x: !mo.tensor<[8, 128], bf16>, %res: !mo.tensor<[8, 128], bf16>, %g1: !mo.tensor<[128], bf16>, %g2: !mo.tensor<[128], bf16>) -> (!mo.tensor<[8, 128], bf16>, !mo.tensor<[8, 128], bf16>) {
  %n = mo.constant <#M.dense_array<1.280000e+02> : tensor<f32>> : !mo.tensor<[], f32>
  %r:2 = map.iter.rowwise<[8, 128], axis = 1>
      inputs  (%x: !mo.tensor<[8, 128], bf16>, %res: !mo.tensor<[8, 128], bf16>, %g1: !mo.tensor<[128], bf16>, %g2: !mo.tensor<[128], bf16>, %n: !mo.tensor<[], f32>)
      outputs (%out: !mo.tensor<[8, 128], bf16>, %h: !mo.tensor<[8, 128], bf16>)
      row     (%row: !map.index<2>) -> (!mo.tensor<[8, 128], bf16>, !mo.tensor<[8, 128], bf16>) {
    %acc = map.iter.reduce @builtin_kernels.monoids.ReduceSum index (%i: !map.index<2>) -> f32 {
      %v = map.load %x[%i] : !mo.tensor<[8, 128], bf16>
      %va = map.call.elementwise @builtin_kernels.elementwise.Cast(%v) : bf16 -> f32
      %sq = map.call.elementwise @builtin_kernels.elementwise.Mul(%va, %va) : f32, f32 -> f32
      map.yield %sq : f32
    }
    %si = map.index.broadcast<#map.index.broadcast.spec<[] -> [8, 1]>> (%row) : !map.index<2> -> !map.index<0>
    %nv = map.load %n[%si] : !mo.tensor<[], f32>
    %ms = map.call.elementwise @builtin_kernels.elementwise.Div(%acc, %nv) : f32, f32 -> f32
    %inv = map.call.elementwise @builtin_kernels.elementwise.Rsqrt(%ms) : f32 -> f32
    %c = map.iter.cache index (%k: !map.index<2>) -> bf16 {
      %v = map.load %x[%k] : !mo.tensor<[8, 128], bf16>
      %va = map.call.elementwise @builtin_kernels.elementwise.Cast(%v) : bf16 -> f32
      %nx = map.call.elementwise @builtin_kernels.elementwise.Mul(%va, %inv) : f32, f32 -> f32
      %gi = map.index.broadcast<#map.index.broadcast.spec<[128] -> [8, 128]>> (%k) : !map.index<2> -> !map.index<1>
      %gv = map.load %g1[%gi] : !mo.tensor<[128], bf16>
      %ga = map.call.elementwise @builtin_kernels.elementwise.Cast(%gv) : bf16 -> f32
      %y = map.call.elementwise @builtin_kernels.elementwise.Mul(%nx, %ga) : f32, f32 -> f32
      %yb = map.call.elementwise @builtin_kernels.elementwise.Cast(%y) : f32 -> bf16
      %rv = map.load %res[%k] : !mo.tensor<[8, 128], bf16>
      %hv = map.call.elementwise @builtin_kernels.elementwise.Add(%yb, %rv) : bf16, bf16 -> bf16
      map.store %h[%k] = %hv : !mo.tensor<[8, 128], bf16>
      map.yield %hv : bf16
    }
    %acc2 = map.iter.reduce @builtin_kernels.monoids.ReduceSum index (%i: !map.index<2>) -> f32 {
      %hv = map.iter.cache.load %c[%i] : !map.index<2>, bf16
      %ha = map.call.elementwise @builtin_kernels.elementwise.Cast(%hv) : bf16 -> f32
      %sq = map.call.elementwise @builtin_kernels.elementwise.Mul(%ha, %ha) : f32, f32 -> f32
      map.yield %sq : f32
    }
    %ms2 = map.call.elementwise @builtin_kernels.elementwise.Div(%acc2, %nv) : f32, f32 -> f32
    %inv2 = map.call.elementwise @builtin_kernels.elementwise.Rsqrt(%ms2) : f32 -> f32
    map.iter.map index (%j: !map.index<2>) {
      %hv = map.iter.cache.load %c[%j] : !map.index<2>, bf16
      %ha = map.call.elementwise @builtin_kernels.elementwise.Cast(%hv) : bf16 -> f32
      %nh = map.call.elementwise @builtin_kernels.elementwise.Mul(%ha, %inv2) : f32, f32 -> f32
      %gi = map.index.broadcast<#map.index.broadcast.spec<[128] -> [8, 128]>> (%j) : !map.index<2> -> !map.index<1>
      %gv = map.load %g2[%gi] : !mo.tensor<[128], bf16>
      %ga = map.call.elementwise @builtin_kernels.elementwise.Cast(%gv) : bf16 -> f32
      %y = map.call.elementwise @builtin_kernels.elementwise.Mul(%nh, %ga) : f32, f32 -> f32
      %yb = map.call.elementwise @builtin_kernels.elementwise.Cast(%y) : f32 -> bf16
      map.store %out[%j] = %yb : !mo.tensor<[8, 128], bf16>
    }
  }
  mo.output %r#0, %r#1 : !mo.tensor<[8, 128], bf16>, !mo.tensor<[8, 128], bf16>
}

// A per-row output next to a map phase: the emit writes the row's sum once,
// before `row.elementwise`, and the row stays whole (`dtype_size = 0`).
// CHECK-LABEL: def __iter_opaque_4(
// CHECK:       var [[ROW5:.*]] = algorithm.rowwise.Row[
// CHECK:       var [[ACC5:.*]] = [[ROW5]].reduce[
// CHECK:       [[ROW5]].emit([[WRITE5:.*]])
// CHECK:       [[ROW5]].elementwise(
// CHECK:       _rowwise[{{.*}}num_phases = 2, computationally_expensive = True, dtype_size = 0]
mo.graph @sumAndScale(%x: !mo.tensor<[8, 128], f32>) -> (!mo.tensor<[8, 1], f32>, !mo.tensor<[8, 128], f32>) {
  %r:2 = map.iter.rowwise<[8, 128], axis = 1>
      inputs  (%x: !mo.tensor<[8, 128], f32>)
      outputs (%s: !mo.tensor<[8, 1], f32>, %out: !mo.tensor<[8, 128], f32>)
      row     (%row: !map.index<2>) -> (!mo.tensor<[8, 1], f32>, !mo.tensor<[8, 128], f32>) {
    %acc = map.iter.reduce @builtin_kernels.monoids.ReduceSum index (%i: !map.index<2>) -> f32 {
      %v = map.load %x[%i] : !mo.tensor<[8, 128], f32>
      map.yield %v : f32
    }
    map.store %s[%row] = %acc : !mo.tensor<[8, 1], f32>
    map.iter.map index (%j: !map.index<2>) {
      %xv = map.load %x[%j] : !mo.tensor<[8, 128], f32>
      %y = map.call.elementwise @builtin_kernels.elementwise.Mul(%xv, %acc) : f32, f32 -> f32
      map.store %out[%j] = %y : !mo.tensor<[8, 128], f32>
    }
  }
  mo.output %r#0, %r#1 : !mo.tensor<[8, 1], f32>, !mo.tensor<[8, 128], f32>
}

// Rotate-half reads each element's partner from a shared cache: the cache
// keeps the row, which the map phase reads `offset` elements away, in the
// select's regions.
// CHECK-LABEL: def __iter_opaque_5(
// CHECK:       var [[ROW8:.*]] = algorithm.rowwise.Row[params, DType.float32, DType.bfloat16, 1, {{.*}}, keep_tile = True]
// CHECK:       def [[COMPUTE8:compute_+[0-9]+]][w : Int](tile: SIMD[DType.bfloat16, w], idx: {{.*}}) {var} -> SIMD[DType.bfloat16, w]:
// CHECK:       var [[CACHE8:.*]] = [[ROW8]].cache[DType.bfloat16, shared = True]([[COMPUTE8]])
// CHECK:       def [[EW8:elementwise_+[0-9]+]][w : Int](tile: SIMD[DType.bfloat16, w], idx: {{.*}}) {var}:
// CHECK:       def {{concat_inputs_+[0-9]+}}[input_index : Int]
// CHECK:       [[CACHE8]].load[w](algorithm.rowwise_types.at_axis[1](idx, Int(idx[1]) + 64), [[LOAD8:load_+[0-9]+]], [[COMPUTE8]])
// CHECK:       [[CACHE8]].load[w](algorithm.rowwise_types.at_axis[1](idx, Int(idx[1]) + -64), [[LOAD8]], [[COMPUTE8]])
// CHECK:       [[ROW8]].elementwise([[CACHE8]], [[EW8]], [[LOAD8]], [[COMPUTE8]])
// CHECK:       _rowwise[{{.*}}num_phases = 2, computationally_expensive = True, dtype_size = 0]
mo.graph @rotateHalf(%x: !mo.tensor<[8, 128], bf16>) -> !mo.tensor<[8, 128], bf16> {
  %r = map.iter.rowwise<[8, 128], axis = 1>
      inputs  (%x: !mo.tensor<[8, 128], bf16>)
      outputs (%out: !mo.tensor<[8, 128], bf16>)
      row     (%row: !map.index<2>) -> !mo.tensor<[8, 128], bf16> {
    %acc = map.iter.reduce @builtin_kernels.monoids.ReduceSum index (%i: !map.index<2>) -> f32 {
      %v = map.load %x[%i] : !mo.tensor<[8, 128], bf16>
      %va = map.call.elementwise @builtin_kernels.elementwise.Cast(%v) : bf16 -> f32
      map.yield %va : f32
    }
    %c = map.iter.cache index (%k: !map.index<2>) -> bf16 {
      %v = map.load %x[%k] : !mo.tensor<[8, 128], bf16>
      %va = map.call.elementwise @builtin_kernels.elementwise.Cast(%v) : bf16 -> f32
      %s = map.call.elementwise @builtin_kernels.elementwise.Mul(%va, %acc) : f32, f32 -> f32
      %sb = map.call.elementwise @builtin_kernels.elementwise.Cast(%s) : f32 -> bf16
      map.yield %sb : bf16
    } {shared = true}
    map.iter.map index (%j: !map.index<2>) {
      %n = map.iter.cache.load %c[%j] : !map.index<2>, bf16
      %rot = map.index.concat.select<#map.index.concat.spec<[8, 64], [8, 64] -> [8, 128], axis = 1>> (%j) : !map.index<2> -> bf16 (%a: !map.index<2>) {
        %p = map.iter.cache.load %c[%j] offset(64) : !map.index<2>, bf16
        %np = map.call.elementwise @builtin_kernels.elementwise.Negative(%p) : bf16 -> bf16
        map.yield %np : bf16
      }, (%a: !map.index<2>) {
        %p = map.iter.cache.load %c[%j] offset(-64) : !map.index<2>, bf16
        map.yield %p : bf16
      }
      %y = map.call.elementwise @builtin_kernels.elementwise.Add(%n, %rot) : bf16, bf16 -> bf16
      map.store %out[%j] = %y : !mo.tensor<[8, 128], bf16>
    }
  }
  mo.output %r : !mo.tensor<[8, 128], bf16>
}

// A bf16 fold next to an f32 fold, as a bf16 gate before an f32 norm: the Row
// accumulates in f32, so the bf16 fold converts its contribution, and the
// f32 fold returns its own as it is.
// CHECK-LABEL: def __iter_opaque_6(
// CHECK:       algorithm.rowwise.Row[params, DType.float32, DType.bfloat16, 1,
// CHECK:       def {{contribute_+[0-9]+}}[w : Int](tile: SIMD[DType.bfloat16, w], {{.*}}) {var} -> SIMD[DType.float32, w]:
// CHECK-NEXT:    comptime {{.*}} = algorithm.rowwise_types.Context[params].element_alignment[{{.*}}, w]()
// CHECK-NEXT:    return tile.cast[DType.float32]()
// CHECK:       .reduce[builtin_kernels.monoids.ReduceSum[dtype = DType.bfloat16, W = params.simd_width]]
// CHECK:       def {{contribute_+[0-9]+}}[w : Int](tile: SIMD[DType.bfloat16, w], {{.*}}) {var} -> SIMD[DType.float32, w]:
// CHECK:         var [[SQ8:.*]] = builtin_kernels.elementwise.Mul.elementwise[dtype = DType.float32](
// CHECK-NEXT:    return [[SQ8]]{{$}}
// CHECK:       .reduce[builtin_kernels.monoids.ReduceSum[dtype = DType.float32, W = params.simd_width]]
mo.graph @bf16GateThenF32Norm(%x: !mo.tensor<[8, 128], bf16>) -> !mo.tensor<[8, 128], f32> {
  %r = map.iter.rowwise<[8, 128], axis = 1>
      inputs  (%x: !mo.tensor<[8, 128], bf16>)
      outputs (%out: !mo.tensor<[8, 128], f32>)
      row     (%row: !map.index<2>) -> !mo.tensor<[8, 128], f32> {
    %gate = map.iter.reduce @builtin_kernels.monoids.ReduceSum index (%i: !map.index<2>) -> bf16 {
      %v = map.load %x[%i] : !mo.tensor<[8, 128], bf16>
      map.yield %v : bf16
    }
    %squares = map.iter.reduce @builtin_kernels.monoids.ReduceSum index (%i: !map.index<2>) -> f32 {
      %v = map.load %x[%i] : !mo.tensor<[8, 128], bf16>
      %g = map.call.elementwise @builtin_kernels.elementwise.Mul(%v, %gate) : bf16, bf16 -> bf16
      %ga = map.call.elementwise @builtin_kernels.elementwise.Cast(%g) : bf16 -> f32
      %sq = map.call.elementwise @builtin_kernels.elementwise.Mul(%ga, %ga) : f32, f32 -> f32
      map.yield %sq : f32
    }
    map.iter.map index (%j: !map.index<2>) {
      %v = map.load %x[%j] : !mo.tensor<[8, 128], bf16>
      %va = map.call.elementwise @builtin_kernels.elementwise.Cast(%v) : bf16 -> f32
      %y = map.call.elementwise @builtin_kernels.elementwise.Div(%va, %squares) : f32, f32 -> f32
      map.store %out[%j] = %y : !mo.tensor<[8, 128], f32>
    }
  }
  mo.output %r : !mo.tensor<[8, 128], f32>
}
