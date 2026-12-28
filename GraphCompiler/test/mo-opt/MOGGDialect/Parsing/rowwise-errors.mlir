// RUN: mo-opt %s -split-input-file -verify-diagnostics

func.func @noResult(%shape: !mogg.shape, %ctx: !mogg.context, %x: !mogg.tensor) {
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) (%row : !map.index<2>) capturing {%cap = %x : !mogg.tensor} device = "cpu" {
    // expected-error @below{{must have at least one result}}
    mogg.rowwise.reduce @builtin_kernels.monoids.ReduceSum (%i : !map.index<2>) {
      %v = mogg.tensor.load %cap[%i] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
  }
  return
}

// -----

func.func @noContribution(%shape: !mogg.shape, %ctx: !mogg.context, %x: !mogg.tensor) {
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) (%row : !map.index<2>) capturing {%cap = %x : !mogg.tensor} device = "cpu" {
    // expected-error @below{{body must yield one contribution}}
    %acc = mogg.rowwise.reduce @builtin_kernels.monoids.ReduceSum (%i : !map.index<2>) -> !mogg.simd<f32> {
      mogg.yield
    }
  }
  return
}

// -----

func.func @outsideRowwise() {
  // expected-error @below{{expects parent op 'mogg.call.rowwise'}}
  %acc = mogg.rowwise.reduce @builtin_kernels.monoids.ReduceSum (%i : !map.index<2>) -> !mogg.simd<f32> {
    %c = mogg.constant.scalar 1.0 : f32 : !mogg.simd<f32>
    mogg.yield %c : !mogg.simd<f32>
  }
  return
}

// -----

func.func @mapTwoArgs(%shape: !mogg.shape, %ctx: !mogg.context, %x: !mogg.tensor) {
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) (%row : !map.index<2>) capturing {%cap = %x : !mogg.tensor} device = "cpu" {
    // expected-error @below{{body takes exactly one argument, the index}}
    mogg.rowwise.map (%i : !map.index<2>, %j : !map.index<2>) {
    }
  }
  return
}

// -----

func.func @mapOutsideRowwise() {
  // expected-error @below{{expects parent op 'mogg.call.rowwise'}}
  mogg.rowwise.map (%i : !map.index<2>) {
  }
  return
}

// -----

func.func @tileLoadOutsidePhase(%shape: !mogg.shape, %ctx: !mogg.context, %x: !mogg.tensor) {
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) (%row : !map.index<2>) capturing {%cap = %x : !mogg.tensor} device = "cpu" {
    // expected-error @below{{expects parent op to be one of 'mogg.rowwise.reduce, mogg.rowwise.map, mogg.rowwise.cache'}}
    %v = mogg.rowwise.tile.load : !mogg.simd<f32>
  }
  return
}

// -----

// Only the emit and the map phases store.
func.func @foldStores(%shape: !mogg.shape, %ctx: !mogg.context, %x: !mogg.tensor, %copy: !mogg.tensor) {
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) (%row : !map.index<2>) capturing {%cx = %x : !mogg.tensor, %cc = %copy : !mogg.tensor} device = "cpu" {
    // expected-error @below{{stores; only the emit and the map phases store}}
    %acc = mogg.rowwise.reduce @builtin_kernels.monoids.ReduceSum (%i : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.tensor.load %cx[%i] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.tensor.store %cc[%i] = %v : !mogg.tensor, !map.index<2>, !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
  }
  return
}

// -----

// A store directly in the body writes the row.
func.func @storeOffRow(%shape: !mogg.shape, %ctx: !mogg.context, %x: !mogg.tensor, %out: !mogg.tensor, %k: !map.index<2>) {
  // expected-error @below{{stores outside its row index, its emit and its map phases}}
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) (%row : !map.index<2>) capturing {%cx = %x : !mogg.tensor, %co = %out : !mogg.tensor} device = "cpu" {
    %acc = mogg.rowwise.reduce @builtin_kernels.monoids.ReduceSum (%i : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.tensor.load %cx[%i] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    mogg.tensor.store %co[%k] = %acc : !mogg.tensor, !map.index<2>, !mogg.simd<f32>
  }
  return
}

// -----

// Every fold comes before the map phases.
func.func @foldAfterMap(%shape: !mogg.shape, %ctx: !mogg.context, %x: !mogg.tensor, %out: !mogg.tensor) {
  // expected-error @below{{has a fold after a map phase}}
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) (%row : !map.index<2>) capturing {%cx = %x : !mogg.tensor, %co = %out : !mogg.tensor} device = "cpu" {
    %a = mogg.rowwise.reduce @builtin_kernels.monoids.ReduceSum (%i : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.tensor.load %cx[%i] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    mogg.rowwise.map (%j : !map.index<2>) {
      %v = mogg.tensor.load %cx[%j] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.tensor.store %co[%j] = %v : !mogg.tensor, !map.index<2>, !mogg.simd<f32>
    }
    %b = mogg.rowwise.reduce @builtin_kernels.monoids.ReduceSum (%i : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.tensor.load %cx[%i] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
  }
  return
}

// -----

// Without a map phase the body launches as one phase, which holds one fold.
func.func @twoFoldsNoMap(%shape: !mogg.shape, %ctx: !mogg.context, %x: !mogg.tensor, %out: !mogg.tensor) {
  // expected-error @below{{has several folds and no map phase}}
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) (%row : !map.index<2>) capturing {%cx = %x : !mogg.tensor, %co = %out : !mogg.tensor} device = "cpu" {
    %a = mogg.rowwise.reduce @builtin_kernels.monoids.ReduceSum (%i : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.tensor.load %cx[%i] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    %b = mogg.rowwise.reduce @builtin_kernels.monoids.ReduceMax (%i : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.tensor.load %cx[%i] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    mogg.tensor.store %co[%row] = %b : !mogg.tensor, !map.index<2>, !mogg.simd<f32>
  }
  return
}

// -----

// Per-row stores next to a map phase need the row whole: `Row.emit` runs once
// per row.
func.func @emitAndMapSplitRow(%shape: !mogg.shape, %ctx: !mogg.context, %x: !mogg.tensor, %out: !mogg.tensor, %sum: !mogg.tensor) {
  // expected-error @below{{splits its row and has per-row stores}}
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) (%row : !map.index<2>) capturing {%cx = %x : !mogg.tensor, %co = %out : !mogg.tensor, %cs = %sum : !mogg.tensor} device = "cpu" attributes {dtype_size = 4 : i64} {
    %acc = mogg.rowwise.reduce @builtin_kernels.monoids.ReduceSum (%i : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.tensor.load %cx[%i] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    mogg.rowwise.map (%j : !map.index<2>) {
      %v = mogg.tensor.load %cx[%j] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.tensor.store %co[%j] = %v : !mogg.tensor, !map.index<2>, !mogg.simd<f32>
    }
    mogg.rowwise.emit {
      mogg.tensor.store %cs[%row] = %acc : !mogg.tensor, !map.index<2>, !mogg.simd<f32>
    }
  }
  return
}

// -----

func.func @loadYieldType(%shape: !mogg.shape, %ctx: !mogg.context, %x: !mogg.tensor) {
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) (%row : !map.index<2>) capturing {%cap = %x : !mogg.tensor} device = "cpu" {
    // expected-error @below{{body must yield one value of the result type}}
    %p = mogg.rowwise.tile (%i : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.tensor.load %cap[%i] : !mogg.tensor, !map.index<2> -> !mogg.simd<f16>
      mogg.yield %v : !mogg.simd<f16>
    }
  }
  return
}

// -----

func.func @tileNotFirst(%shape: !mogg.shape, %ctx: !mogg.context, %x: !mogg.tensor, %out: !mogg.tensor) {
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) (%row : !map.index<2>) capturing {%cap = %x : !mogg.tensor, %co = %out : !mogg.tensor} device = "cpu" {
    mogg.rowwise.map (%j : !map.index<2>) {
      %v = mogg.tensor.load %cap[%j] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.tensor.store %co[%j] = %v : !mogg.tensor, !map.index<2>, !mogg.simd<f32>
    }
    // expected-error @below{{must come first in the row, after constants only}}
    %p = mogg.rowwise.tile (%i : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.tensor.load %cap[%i] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
  }
  return
}

// -----

func.func @tileStores(%shape: !mogg.shape, %ctx: !mogg.context, %x: !mogg.tensor, %out: !mogg.tensor) {
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) (%row : !map.index<2>) capturing {%cap = %x : !mogg.tensor, %co = %out : !mogg.tensor} device = "cpu" {
    // expected-error @below{{must not store; it only reads the row}}
    %p = mogg.rowwise.tile (%i : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.tensor.load %cap[%i] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.tensor.store %co[%i] = %v : !mogg.tensor, !map.index<2>, !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
  }
  return
}

// -----

func.func @staticAndDynamicLimit(%shape: !mogg.shape, %ctx: !mogg.context, %limit: !mogg.shape, %x: !mogg.tensor, %out: !mogg.tensor) {
  // expected-error @below{{expected a static or a dynamic max_simd_width, not both}}
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) dynamic_max_simd_width(%limit) (%row : !map.index<2>) capturing {%cx = %x : !mogg.tensor, %co = %out : !mogg.tensor} device = "cpu" attributes {max_simd_width = 2 : i64} {
    %acc = mogg.rowwise.reduce @builtin_kernels.monoids.ReduceSum (%i : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.tensor.load %cx[%i] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    mogg.tensor.store %co[%row] = %acc : !mogg.tensor, !map.index<2>, !mogg.simd<f32>
  }
  return
}

// -----

func.func @cacheBeforeTileFold(%shape: !mogg.shape, %ctx: !mogg.context, %x: !mogg.tensor, %out: !mogg.tensor) {
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) (%row : !map.index<2>) capturing {%cx = %x : !mogg.tensor, %co = %out : !mogg.tensor} device = "cpu" {
    %p = mogg.rowwise.tile (%k : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.tensor.load %cx[%k] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    // expected-error @below{{must follow a fold of the tile}}
    %c = mogg.rowwise.cache (%k : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.rowwise.tile.load : !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    mogg.rowwise.map (%j : !map.index<2>) {
      %v = mogg.rowwise.cache.load %c : !mogg.simd<f32>
      mogg.tensor.store %co[%j] = %v : !mogg.tensor, !map.index<2>, !mogg.simd<f32>
    }
  }
  return
}

// -----

func.func @cacheWithoutMapPhase(%shape: !mogg.shape, %ctx: !mogg.context, %x: !mogg.tensor, %out: !mogg.tensor) {
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) (%row : !map.index<2>) capturing {%cx = %x : !mogg.tensor, %co = %out : !mogg.tensor} device = "cpu" {
    %p = mogg.rowwise.tile (%k : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.tensor.load %cx[%k] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    %acc = mogg.rowwise.reduce @builtin_kernels.monoids.ReduceSum (%i : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.rowwise.tile.load : !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    // expected-error @below{{must be followed by a map phase}}
    %c = mogg.rowwise.cache (%k : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.rowwise.tile.load : !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    mogg.rowwise.emit {
      mogg.tensor.store %co[%row] = %acc : !mogg.tensor, !map.index<2>, !mogg.simd<f32>
    }
  }
  return
}

// -----

func.func @cacheStoresAtRow(%shape: !mogg.shape, %ctx: !mogg.context, %x: !mogg.tensor, %out: !mogg.tensor) {
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) (%row : !map.index<2>) capturing {%cx = %x : !mogg.tensor, %co = %out : !mogg.tensor} device = "cpu" {
    %p = mogg.rowwise.tile (%k : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.tensor.load %cx[%k] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    %acc = mogg.rowwise.reduce @builtin_kernels.monoids.ReduceSum (%i : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.rowwise.tile.load : !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    // expected-error @below{{must store at its own index}}
    %c = mogg.rowwise.cache (%k : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.rowwise.tile.load : !mogg.simd<f32>
      mogg.tensor.store %co[%row] = %v : !mogg.tensor, !map.index<2>, !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    mogg.rowwise.map (%j : !map.index<2>) {
      %v = mogg.rowwise.cache.load %c : !mogg.simd<f32>
      mogg.tensor.store %co[%j] = %v : !mogg.tensor, !map.index<2>, !mogg.simd<f32>
    }
  }
  return
}

// -----

func.func @cacheAndTileInOnePhase(%shape: !mogg.shape, %ctx: !mogg.context, %x: !mogg.tensor, %out: !mogg.tensor) {
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) (%row : !map.index<2>) capturing {%cx = %x : !mogg.tensor, %co = %out : !mogg.tensor} device = "cpu" {
    %p = mogg.rowwise.tile (%k : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.tensor.load %cx[%k] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    %acc = mogg.rowwise.reduce @builtin_kernels.monoids.ReduceSum (%i : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.rowwise.tile.load : !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    %c = mogg.rowwise.cache (%k : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.rowwise.tile.load : !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    mogg.rowwise.map (%j : !map.index<2>) {
      // expected-error @below{{must be the only source of its phase}}
      %v = mogg.rowwise.cache.load %c : !mogg.simd<f32>
      %t = mogg.rowwise.tile.load : !mogg.simd<f32>
      %r = builtin.unrealized_conversion_cast %v, %t : !mogg.simd<f32>, !mogg.simd<f32> to !mogg.simd<f32>
      mogg.tensor.store %co[%j] = %r : !mogg.tensor, !map.index<2>, !mogg.simd<f32>
    }
  }
  return
}

// -----

func.func @cacheLoadOfNonCache(%shape: !mogg.shape, %ctx: !mogg.context, %x: !mogg.tensor, %out: !mogg.tensor) {
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) (%row : !map.index<2>) capturing {%cx = %x : !mogg.tensor, %co = %out : !mogg.tensor} device = "cpu" {
    %p = mogg.rowwise.tile (%k : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.tensor.load %cx[%k] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    %acc = mogg.rowwise.reduce @builtin_kernels.monoids.ReduceSum (%i : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.rowwise.tile.load : !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    mogg.rowwise.map (%j : !map.index<2>) {
      // expected-error @below{{reads a value that isn't a mogg.rowwise.cache}}
      %v = mogg.rowwise.cache.load %p : !mogg.simd<f32>
      mogg.tensor.store %co[%j] = %v : !mogg.tensor, !map.index<2>, !mogg.simd<f32>
    }
  }
  return
}

// -----

func.func @cacheOffsetNotShared(%shape: !mogg.shape, %ctx: !mogg.context, %x: !mogg.tensor, %out: !mogg.tensor) {
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) (%row : !map.index<2>) capturing {%cx = %x : !mogg.tensor, %co = %out : !mogg.tensor} device = "cpu" {
    %p = mogg.rowwise.tile (%k : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.tensor.load %cx[%k] : !mogg.tensor, !map.index<2> -> !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    %acc = mogg.rowwise.reduce @builtin_kernels.monoids.ReduceSum (%i : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.rowwise.tile.load : !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    %c = mogg.rowwise.cache (%k : !map.index<2>) -> !mogg.simd<f32> {
      %v = mogg.rowwise.tile.load : !mogg.simd<f32>
      mogg.yield %v : !mogg.simd<f32>
    }
    mogg.rowwise.map (%j : !map.index<2>) {
      // expected-error @below{{reads another element of a cache that isn't shared}}
      %v = mogg.rowwise.cache.load %c offset(1) : !mogg.simd<f32>
      mogg.tensor.store %co[%j] = %v : !mogg.tensor, !map.index<2>, !mogg.simd<f32>
    }
  }
  return
}

// -----

// bf16 does not hold every f16 value, so a fold can't accumulate an f16
// contribution in a bf16 `accum`.
func.func @accumLosesContribution(%shape: !mogg.shape, %ctx: !mogg.context, %x: !mogg.tensor, %out: !mogg.tensor) {
  // expected-error @below{{accumulates in 'bf16', which does not hold every 'f16' contribution exactly}}
  mogg.call.rowwise shape(%shape) axis(1) context(%ctx) (%row : !map.index<2>) capturing {%cx = %x : !mogg.tensor, %co = %out : !mogg.tensor} device = "cpu" attributes {accum = bf16} {
    %acc = mogg.rowwise.reduce @builtin_kernels.monoids.ReduceSum (%i : !map.index<2>) -> !mogg.simd<f16> {
      %v = mogg.tensor.load %cx[%i] : !mogg.tensor, !map.index<2> -> !mogg.simd<f16>
      mogg.yield %v : !mogg.simd<f16>
    }
    mogg.tensor.store %co[%row] = %acc : !mogg.tensor, !map.index<2>, !mogg.simd<f16>
  }
  return
}
