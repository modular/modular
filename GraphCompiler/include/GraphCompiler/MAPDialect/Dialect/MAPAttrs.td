//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the MAX License:
// https://modular.com/legal/max-license
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//
// This defines attributes in the MAP dialect.
//
//===----------------------------------------------------------------------===//

#ifndef GENERICML_GRAPHCOMPILER_MAPDIALECT_MAPATTRS_TD
#define GENERICML_GRAPHCOMPILER_MAPDIALECT_MAPATTRS_TD

include "GraphCompiler/MAPDialect/Dialect/MAPDialect.td"
include "GraphCompiler/MOSHDialect/MOSHAttrs.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"

// Base class for attributes in this dialect.
class MAP_Attr<string attrName, string attrMnemonic, list<Trait> traits = []>
    : AttrDef<MAPDialect, attrName, traits> {
  let mnemonic = attrMnemonic;
}

def MAP_ViewSignatureAttr : MAP_Attr<"ViewSignature", "view.signature"> {
  let summary = "Input/output shape signature shared by all MAP views";
  let description = [{
    The static input/output `MOSH::ShapeAttr`s of a view op, embedded by
    every view kind. Printed as `in -> out`, e.g.:

    ```mlir
    #map.view.signature<[M, 64] -> [M, 32]>
    ```
  }];

  let parameters = (ins
    "MOSH::ShapeAttr":$in,
    "MOSH::ShapeAttr":$out
  );

  let hasCustomAssemblyFormat = 1;
}

def MAP_SliceSpecAttr : MAP_Attr<"SliceSpec", "index.slice.spec"> {
  let summary = "Static shape and per-dimension bounds for a slice view";
  let description = [{
    Static shape/bounds metadata for a `mo.slice` view. `signature` keeps the
    rank. `starts`/`stops`/`steps` hold one entry per dimension: the constant
    bound, or `?` (`ShapedType::kDynamic`) when it must be read at runtime
    from the `map.index.slice`/`map.index.slice.stride` tensor operand.

    Example:
    ```mlir
    #sspec = #map.index.slice.spec<[M, 64] -> [M, 32], starts = [?, 32], stops = [?, 64], steps = [1, 1]>
    ```
  }];

  let parameters = (ins
    "MAP::ViewSignatureAttr":$signature,
    "mlir::DenseI64ArrayAttr":$starts,
    "mlir::DenseI64ArrayAttr":$stops,
    "mlir::DenseI64ArrayAttr":$steps
  );

  // Custom so `starts`/`stops`/`steps` print `?` instead of the raw
  // `ShapedType::kDynamic` sentinel.
  let hasCustomAssemblyFormat = 1;

  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    /// Whether the spec holds every start and step. A view of such a slice
    /// reads no bound at runtime: its extent is the out shape.
    bool hasStaticStartsAndSteps() const;
  }];

  let builders = [
    AttrBuilder<(ins
      "MOSH::ShapeAttr":$in,
      "MOSH::ShapeAttr":$out,
      "llvm::ArrayRef<int64_t>":$starts,
      "llvm::ArrayRef<int64_t>":$stops,
      CArg<"llvm::ArrayRef<int64_t>", "{}">:$steps
    ), [{
      // Omitted steps are inferred; see `inferSliceSteps`.
      llvm::SmallVector<int64_t> inferredSteps;
      if (steps.empty()) {
        inferredSteps = MAP::inferSliceSteps(out, starts, stops);
        steps = inferredSteps;
      }
      MLIRContext *ctx = in.getContext();
      return $_get(ctx, MAP::ViewSignatureAttr::get(ctx, in, out),
                   mlir::DenseI64ArrayAttr::get(ctx, starts),
                   mlir::DenseI64ArrayAttr::get(ctx, stops),
                   mlir::DenseI64ArrayAttr::get(ctx, steps));
    }]>
  ];
}

def MAP_ConcatSpecAttr : MAP_Attr<"ConcatSpec", "index.concat.spec"> {
  let summary = "Input and output shapes and the axis of a concat view";
  let description = [{
    Static shape metadata for a `mo.concat` view: the shape of each input,
    the output's, and the concat axis, normalized to `[0, rank)`. Every dim
    but the axis matches the output's, and the axis extents sum to the
    output's where all are static.

    Example:
    ```mlir
    #cspec = #map.index.concat.spec<[M, 512], [M, 768] -> [M, 1280], axis = 1>
    ```
  }];

  let parameters = (ins
    ArrayRefParameter<"MOSH::ShapeAttr">:$inputShapes,
    "MOSH::ShapeAttr":$resultShape,
    "int64_t":$axis
  );

  let hasCustomAssemblyFormat = 1;

  let genVerifyDecl = 1;
}

def MAP_BroadcastSpecAttr : MAP_Attr<"BroadcastSpec", "index.broadcast.spec"> {
  let summary = "Static input/output shape signature for a broadcast view";
  let description = [{
    Static shape metadata for a `mo.static.broadcast_to` view, with numpy
    semantics: `in` aligns with `out`'s trailing dimensions, and leading `out`
    dimensions and aligned size-1 `in` dimensions are replicated. Whether a
    dynamic dimension replicates is left to the primitive `MAPToMOGG` lowers
    into.

    Example:
    ```mlir
    #bspec = #map.index.broadcast.spec<[1, 64] -> [8, 64]>
    ```
  }];

  let parameters = (ins
    "MAP::ViewSignatureAttr":$signature
  );

  let hasCustomAssemblyFormat = 1;

  let genVerifyDecl = 1;
}

def MAP_ReshapeSpecAttr : MAP_Attr<"ReshapeSpec", "index.reshape.spec"> {
  let summary = "Static input/output shape signature for a reshape view";
  let description = [{
    Static shape metadata for a `mo.static.reshape` view. Rank may change in
    either direction, and the projection is a function of `signature` alone.

    Example:
    ```mlir
    #rspec = #map.index.reshape.spec<[2, 3] -> [3, 2]>
    ```
  }];

  let parameters = (ins
    "MAP::ViewSignatureAttr":$signature
  );

  let hasCustomAssemblyFormat = 1;

  let genVerifyDecl = 1;
}

def MAP_TransposeSpecAttr : MAP_Attr<"TransposeSpec", "index.transpose.spec"> {
  let summary = "Static shape signature and permutation for a transpose view";
  let description = [{
    Static shape/permutation metadata for a `mo.transpose` view with a
    constant `perm`. `signature` keeps the rank, and
    `out.dim[i] == in.dim[perm[i]]`.

    Example:
    ```mlir
    #tspec = #map.index.transpose.spec<[2, 3] -> [3, 2], perm = [1, 0]>
    ```
  }];

  let parameters = (ins
    "MAP::ViewSignatureAttr":$signature,
    "mlir::DenseI64ArrayAttr":$perm
  );

  let hasCustomAssemblyFormat = 1;

  let genVerifyDecl = 1;
}

def MAP_GCDAttr : MAP_Attr<"GCD", "gcd",
                          [DeclareAttrInterfaceMethods<TypedAttrInterface>]> {
  let summary = "The GCD of SIMD widths";
  let description = [{
    A SIMD width is a number every width of the enclosing kernel must divide.
    It is a dim: a constant, a parameter known only at run time, or this
    attribute, the GCD of other widths. Its type is the MOSH dim type, so a
    GCD nests:

    ```mlir
    #map.gcd<[6, 10]>
    #map.gcd<[N0, N1]>
    #map.gcd<[#map.gcd<[N0, 6]>, 10]>
    ```

    `getSimplified` puts the GCD of some widths in normal form, which it also
    gives a single width: nested GCDs are flattened, constants folded,
    duplicate dims dropped, a 1 absorbs the rest, and a GCD of one element is
    that element, so the result is a constant, a parameter or a GCD. A
    parameter must be declared, not an expression: the lowering hands each one
    to the kernel by name (`buildShape`).
  }];

  let parameters = (ins ArrayRefParameter<"::mlir::TypedAttr">:$widths);

  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    /// Whether `attr` is a SIMD width: a constant dim, a parameter dim, or a
    /// `#map.gcd` of them.
    static bool isSimdWidth(::mlir::Attribute attr);

    /// Puts `widths` in normal form (see above), ignoring null widths; null
    /// when none is left.
    static ::mlir::TypedAttr getSimplified(
        ::mlir::MLIRContext *ctx,
        ::llvm::ArrayRef<::mlir::TypedAttr> widths);

    /// `width` in normal form (see above); null for null.
    static ::mlir::TypedAttr getSimplified(::mlir::TypedAttr width);

    /// Appends the constant and parameter dims `width` is the GCD of, nested
    /// GCDs flattened.
    static void collectDims(::mlir::TypedAttr width,
                            ::llvm::SmallVectorImpl<::mlir::TypedAttr> &dims);

    /// Parses a width: a dim (`2`, `N0`) or a `#map.gcd`.
    static ::mlir::ParseResult parseSimdWidth(::mlir::AsmParser &parser,
                                              ::mlir::TypedAttr &width);

    /// Prints a width as `parseSimdWidth` reads it.
    static void printSimdWidth(::mlir::AsmPrinter &printer,
                               ::mlir::TypedAttr width);
  }];
}

// A SIMD width, as a kernel body's `max_simd_width`: a constant or a parameter
// dim, or a `#map.gcd` of them (`GCDAttr::isSimdWidth`).
def MAP_SimdWidthAttr : Attr<CPred<"::M::MAP::GCDAttr::isSimdWidth($_self)">,
    "a constant or parameter dim, or a #map.gcd of them"> {
  let storageType = "::mlir::TypedAttr";
  let returnType = "::mlir::TypedAttr";
  let convertFromStorage = "$_self";
}

#endif // GENERICML_GRAPHCOMPILER_MAPDIALECT_MAPATTRS_TD
