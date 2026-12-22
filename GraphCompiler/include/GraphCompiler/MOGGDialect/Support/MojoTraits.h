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
// Mojo source emitted once per module for the advanced-fusion MOGG-ABI lane:
// the buffer capture and the input-load / output-store / legacy compute fusion
// argument definitions.
//
//===----------------------------------------------------------------------===//

#ifndef GENERICML_GRAPHCOMPILER_MOGGDIALECT_SUPPORT_MOJOTRAITS_H
#define GENERICML_GRAPHCOMPILER_MOGGDIALECT_SUPPORT_MOJOTRAITS_H

#include "llvm/ADT/StringRef.h"

namespace M::MOGG {

// Buffer identity (pointer + layout) at the region->stub boundary. The stub
// body builds the dense/fused wrappers from it and the contract metadata.
static constexpr llvm::StringLiteral kTensorBufferCaptureDefinitions = R"mojo(
from layout import TensorLayout


struct _MoggTensorBufferCapture[
    _dtype: DType,
    _LayoutType: TensorLayout,
](Copyable, Movable):
    comptime dtype = Self._dtype
    comptime LayoutType = Self._LayoutType
    var handle: Pointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin]
    var _layout: Self._LayoutType

    @inline(.always)
    def __init__(
        out self,
        ptr: Pointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin],
        layout: Self.LayoutType,
    ):
        self.handle = ptr
        self._layout = layout

    @inline(.always)
    def layout(self) -> Self.LayoutType:
        return self._layout
)mojo";

// The fused input-load argument (`Input & Fused & LoadAccess`):
//   * `InputLoadFusion` is the trait of the per-fusion functor emitted by
//     `emitInputLoadFusionFunctor`, which replays the producer body via dense
//     `tile.load(idx)`.
//   * `_MoggInputLoadFusionTensor` holds the functor and a layout and is
//     passed directly to `execute`; `load(idx)` delegates to the functor.
// One struct serves CPU and GPU. `_device_passable` lets the host proxy cross
// to the device; `_access_enabled` gates the callable surface, so GPU host
// proxies project through `device_type` to the access-enabled view. The
// functor captures bare `Pointer`s, which translate to device addresses; a
// `TileTensor` field would be bit-copied, so the tile is rebuilt in `__call__`.
//
// NOTE: this and `kOutputStoreFusionDefinitions` /
// `kLegacyComputeFusionDefinitions` are near-identical. If a fourth fused form
// appears, generate them from a builder instead of adding another verbatim
// block.
static constexpr llvm::StringLiteral kInputLoadFusionDefinitions = R"mojo(
from layout import Coord, TensorLayout, TileTensor
from extensibility import Fused, Input, LoadAccess, Loadable, Tensor, UnsafeFusedView
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.memory import MutOpaquePointer


trait InputLoadFusion(Deinitable, ImplicitlyCopyable, RegisterPassable):
    def __call__[
        dtype: DType,
        rank: Int,
        width: Int,
        element_alignment: Int = 1,
    ](self, idx: Coord) -> SIMD[dtype, width]:
        ...


# `LoadAccess` and `Loadable` are UNCONDITIONAL so a closure that captures the
# proxy can type-check a `.load()` call. The access gate is a `comptime assert
# Self._access_enabled` in the `load` body: `_access_enabled` is False on the
# device-passable HOST proxy and True on the projected `device_type` (device_type
# flips it), so a direct host-side load is a compile error while a load on the
# projected device value -- what the closure captures after projection -- is
# allowed. Same context gate as the store proxy.
struct _MoggInputLoadFusionTensor[
    _dtype: DType,
    _LayoutType: TensorLayout,
    _alignment: Int,
    _InFusion: InputLoadFusion,
    _device_passable: Bool,
    _access_enabled: Bool,
](
    Copyable,
    DevicePassable where _device_passable,
    Fused,
    ImplicitlyCopyable,
    Input,
    LoadAccess,
    Loadable,
    Movable,
    RegisterPassable,
    Tensor,
    UnsafeFusedView,
):
    comptime dtype = Self._dtype
    comptime LayoutType = Self._LayoutType
    comptime rank = Self.LayoutType.rank
    comptime alignment = Self._alignment
    comptime device_passable = Self._device_passable
    comptime access_enabled = Self._access_enabled
    comptime _shape_types = Self.LayoutType._shape_types
    comptime __shape_types = Self.LayoutType.__shape_types
    var in_fusion: Self._InFusion
    var _layout: Self.LayoutType

    comptime device_type: AnyType = _MoggInputLoadFusionTensor[
        Self._dtype,
        Self._LayoutType,
        Self._alignment,
        Self._InFusion,
        False,
        True,
    ]

    comptime FusedViewType: Deinitable & ImplicitlyCopyable & RegisterPassable = Self.device_type

    @inline(.always)
    def __init__(out self, in_fusion: Self._InFusion, layout: Self.LayoutType):
        self.in_fusion = in_fusion
        self._layout = layout

    @inline(.always)
    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ) where Self._device_passable:
        comptime in_fusion_offset = reflect[Self.device_type].field_offset[
            index=0, target=encoder.target()
        ]()
        encoder.encode_fields[Self._InFusion](
            self.in_fusion,
            target.unsafe_bitcast[UInt8]()
            .unsafe_offset(in_fusion_offset)
            .unsafe_bitcast[NoneType](),
        )
        comptime layout_offset = reflect[Self.device_type].field_offset[
            index=1, target=encoder.target()
        ]()
        encoder.encode(
            self._layout,
            target.unsafe_bitcast[UInt8]()
            .unsafe_offset(layout_offset)
            .unsafe_bitcast[NoneType](),
        )

    @staticmethod
    def get_type_name() -> String where Self._device_passable:
        return String("_MoggInputLoadFusionTensor")

    @inline(.always)
    def shape(self) -> Coord[*Self._shape_types]:
        return self._layout.shape_coord()

    @inline(.always)
    def load[
        width: Int,
        element_alignment: Int = 1,
    ](self, idx: Coord) -> SIMD[Self.dtype, width]:
        # Context gate (see the store proxy): `Loadable`/`LoadAccess` are
        # unconditional so a closure can type-check `.load()`; `_access_enabled`
        # is False on the device-passable host proxy and True on the projected
        # `device_type`, so a host-side load is a compile error while a load on
        # the projected device value is allowed.
        comptime assert Self._access_enabled, (
            "fused load is only valid on an access-enabled tensor (the projected"
            " device value); the device-passable host proxy cannot be loaded"
            " from directly"
        )
        return self.in_fusion.__call__[
            Self.dtype, Self.rank, width, element_alignment
        ](idx)
)mojo";

// The fused output-store argument (`Output & Fused & StoreAccess`), the
// epilogue counterpart of `kInputLoadFusionDefinitions`.
// `OutputStoreFusion.__call__` runs the fused consumer epilogue and writes.
// `Storable` is gated by
// `_access_enabled` as for fused load. The same wrapper fills a
// `_LegacyComputeOutput` slot whose epilogue can't be a compute lambda (a cast
// or reshape); `_compute_output_slot` adds that
// conformance there and only there, so a plain fused store never claims to be
// a compute-output slot.
static constexpr llvm::StringLiteral kOutputStoreFusionDefinitions = R"mojo(
from layout import Coord, TensorLayout, TileTensor
from extensibility import Fused, Output, StoreAccess, Storable, Tensor, UnsafeFusedView, _LegacyComputeOutput
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.memory import MutOpaquePointer


trait OutputStoreFusion(Deinitable, ImplicitlyCopyable, RegisterPassable):
    def __call__[
        dtype: DType,
        rank: Int,
        width: Int,
        element_alignment: Int = 1,
    ](self, idx: Coord, value: SIMD[dtype, width]):
        ...


# `StoreAccess` and `Storable` are UNCONDITIONAL, so a closure that captures the
# proxy can type-check a `.store()` call. The real access gate is a `comptime
# assert Self._access_enabled` in the `store` body: `_access_enabled` is False on
# the device-passable HOST proxy and True on the projected `device_type` (the
# device_type flips it). So a direct host-side store on the host proxy is a
# compile error, while a store on the projected device value -- which is what the
# closure body captures/runs on after projection -- is allowed. This is the
# context gate that denies host-side dereference of a device-passable proxy
# without any target-triple inspection.
struct _MoggOutputStoreFusionTensor[
    _dtype: DType,
    _LayoutType: TensorLayout,
    _alignment: Int,
    _OutFusion: OutputStoreFusion,
    _device_passable: Bool,
    _access_enabled: Bool,
    _compute_output_slot: Bool,
](
    Copyable,
    DevicePassable where _device_passable,
    Fused,
    ImplicitlyCopyable,
    Movable,
    Output,
    RegisterPassable,
    Storable,
    StoreAccess,
    Tensor,
    UnsafeFusedView,
    _LegacyComputeOutput where _compute_output_slot,
):
    comptime dtype = Self._dtype
    comptime LayoutType = Self._LayoutType
    comptime rank = Self.LayoutType.rank
    comptime alignment = Self._alignment
    comptime device_passable = Self._device_passable
    comptime access_enabled = Self._access_enabled
    comptime _shape_types = Self.LayoutType._shape_types
    comptime __shape_types = Self.LayoutType.__shape_types
    var out_fusion: Self._OutFusion
    var _layout: Self.LayoutType

    comptime device_type: AnyType = _MoggOutputStoreFusionTensor[
        Self._dtype,
        Self._LayoutType,
        Self._alignment,
        Self._OutFusion,
        False,
        True,
        Self._compute_output_slot,
    ]

    comptime FusedViewType: Deinitable & ImplicitlyCopyable & RegisterPassable = Self.device_type

    @inline(.always)
    def __init__(out self, out_fusion: Self._OutFusion, layout: Self.LayoutType):
        self.out_fusion = out_fusion
        self._layout = layout

    @inline(.always)
    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ) where Self._device_passable:
        comptime out_fusion_offset = reflect[Self.device_type].field_offset[
            index=0, target=encoder.target()
        ]()
        encoder.encode_fields[Self._OutFusion](
            self.out_fusion,
            target.unsafe_bitcast[UInt8]()
            .unsafe_offset(out_fusion_offset)
            .unsafe_bitcast[NoneType](),
        )
        comptime layout_offset = reflect[Self.device_type].field_offset[
            index=1, target=encoder.target()
        ]()
        encoder.encode(
            self._layout,
            target.unsafe_bitcast[UInt8]()
            .unsafe_offset(layout_offset)
            .unsafe_bitcast[NoneType](),
        )

    @staticmethod
    def get_type_name() -> String where Self._device_passable:
        return String("_MoggOutputStoreFusionTensor")

    @inline(.always)
    def shape(self) -> Coord[*Self._shape_types]:
        return self._layout.shape_coord()

    @inline(.always)
    def store[
        width: Int,
        element_alignment: Int = 1,
    ](self, idx: Coord, value: SIMD[Self.dtype, width]):
        # `Storable`/`StoreAccess` are unconditional so a host-created closure can
        # type-check `.store()`; the real gate is here in the body. `_access_enabled`
        # is False on the device-passable HOST proxy and True on the projected
        # `device_type`, so a direct host-side store is a compile error while a
        # store on the projected device value (the closure body runs there) is
        # allowed.
        comptime assert Self._access_enabled, (
            "fused store is only valid on an access-enabled tensor (the"
            " projected device value); the device-passable host proxy cannot be"
            " stored to directly"
        )
        self.out_fusion.__call__[
            Self.dtype, Self.rank, width, element_alignment
        ](idx, value)
)mojo";

// The fused legacy compute-output argument. The kernel both computes and
// writes one output edge, so a single operand composes
// `_LegacyComputable` (pure value->value) and `TileTensorable` (projects the
// output buffer for the parent's final store). The callable surfaces are gated
// by `_access_enabled`; the device kernel refines via `downcast[...,
// _LegacyComputable & TileTensorable]`. The buffer is a bare `Pointer` so it
// translates to a device address.
static constexpr llvm::StringLiteral kLegacyComputeFusionDefinitions = R"mojo(
from layout import Coord, DefaultEngine, TensorEngine, TensorLayout, TileTensor
from extensibility import Fused, Output, TileTensorable, UnsafeFusedView, _LegacyComputable, _LegacyComputeOutput
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.memory import MutOpaquePointer


trait LegacyComputeFusion(Deinitable, ImplicitlyCopyable, RegisterPassable):
    def __call__[
        dtype: DType,
        rank: Int,
        width: Int,
        element_alignment: Int = 1,
    ](self, idx: Coord, value: SIMD[dtype, width]) -> SIMD[dtype, width]:
        ...


# `_LegacyComputeOutput`, `_LegacyComputable`, and `TileTensorable` are UNCONDITIONAL so a
# closure that captures the proxy can type-check `.compute()` / `.to_tile_tensor()`.
# The access gate is a `comptime assert Self._access_enabled` in each callable
# body: `_access_enabled` is False on the device-passable HOST proxy and True on
# the projected `device_type` (device_type flips it), so a direct host-side
# compute/store is a compile error while access on the projected device value --
# what the closure captures after projection -- is allowed. Same context gate as
# the store proxy.
struct _MoggLegacyComputeTensor[
    _dtype: DType,
    _LayoutType: TensorLayout,
    _alignment: Int,
    _mut: Bool,
    _LegacyComputeFusion: LegacyComputeFusion,
    _device_passable: Bool,
    _access_enabled: Bool,
](
    Copyable,
    DevicePassable where _device_passable,
    Fused,
    ImplicitlyCopyable,
    Movable,
    Output,
    RegisterPassable,
    TileTensorable,
    UnsafeFusedView,
    _LegacyComputable,
    _LegacyComputeOutput,
):
    comptime dtype = Self._dtype
    comptime LayoutType = Self._LayoutType
    comptime rank = Self.LayoutType.rank
    comptime alignment = Self._alignment
    # The projection rebuilds a tile from the bare buffer pointer, so its
    # engine is the pointer engine on every target, not the target's default.
    comptime Engine: TensorEngine = DefaultEngine[element_width=1]
    comptime mut = Self._mut
    comptime device_passable = Self._device_passable
    comptime access_enabled = Self._access_enabled
    comptime _shape_types = Self.LayoutType._shape_types
    comptime __shape_types = Self.LayoutType.__shape_types
    var compute_fusion: Self._LegacyComputeFusion
    var _layout: Self.LayoutType
    var handle: Pointer[
        Scalar[Self.dtype], UnsafeUntrackedOrigin[mut = Self.mut]
    ]

    comptime device_type: AnyType = _MoggLegacyComputeTensor[
        Self._dtype,
        Self._LayoutType,
        Self._alignment,
        Self._mut,
        Self._LegacyComputeFusion,
        False,
        True,
    ]

    comptime FusedViewType: Deinitable & ImplicitlyCopyable & RegisterPassable = Self.device_type

    @inline(.always)
    def __init__(
        out self,
        compute_fusion: Self._LegacyComputeFusion,
        layout: Self.LayoutType,
        ptr: Pointer[Scalar[Self.dtype], UnsafeUntrackedOrigin[mut = Self.mut]],
    ):
        self.compute_fusion = compute_fusion
        self._layout = layout
        self.handle = ptr

    @inline(.always)
    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ) where Self._device_passable:
        comptime fusion_offset = reflect[Self.device_type].field_offset[
            index=0, target=encoder.target()
        ]()
        encoder.encode_fields[Self._LegacyComputeFusion](
            self.compute_fusion,
            target.unsafe_bitcast[UInt8]()
            .unsafe_offset(fusion_offset)
            .unsafe_bitcast[NoneType](),
        )
        comptime layout_offset = reflect[Self.device_type].field_offset[
            index=1, target=encoder.target()
        ]()
        encoder.encode(
            self._layout,
            target.unsafe_bitcast[UInt8]()
            .unsafe_offset(layout_offset)
            .unsafe_bitcast[NoneType](),
        )
        comptime handle_offset = reflect[Self.device_type].field_offset[
            index=2, target=encoder.target()
        ]()
        self.handle._to_device_type(
            encoder,
            target.unsafe_bitcast[UInt8]()
            .unsafe_offset(handle_offset)
            .unsafe_bitcast[NoneType](),
        )

    @staticmethod
    def get_type_name() -> String where Self._device_passable:
        return String("_MoggLegacyComputeTensor")

    @inline(.always)
    def shape(self) -> Coord[*Self._shape_types]:
        return self._layout.shape_coord()

    @inline(.always)
    def layout(self) -> Self.LayoutType:
        return self._layout

    # `TileTensorable`: the parent kernel stores the transformed value through
    # this projection (rebuilt from the bare output-buffer pointer).
    @inline(.always)
    def _to_tile_tensor(
        self,
    ) -> TileTensor[
        dtype = Self.dtype,
        LayoutType = Self.LayoutType,
        origin = UnsafeUntrackedOrigin[mut = Self.mut],
    ]:
        comptime assert Self._access_enabled, (
            "fused legacy compute output projection is only valid on an"
            " access-enabled tensor (the projected device value); the"
            " device-passable host proxy cannot be projected to a tile directly"
        )
        return TileTensor[
            dtype = Self.dtype,
            LayoutType = Self.LayoutType,
            origin = UnsafeUntrackedOrigin[mut = Self.mut],
        ](ptr=self.handle, layout=self._layout)

    @inline(.always)
    def compute[
        width: Int,
        element_alignment: Int = 1,
    ](self, idx: Coord, value: SIMD[Self.dtype, width]) -> SIMD[
        Self.dtype, width
    ]:
        comptime assert Self._access_enabled, (
            "fused legacy compute is only valid on an access-enabled tensor"
            " (the projected device value); the device-passable host proxy"
            " cannot compute directly"
        )
        return self.compute_fusion.__call__[
            Self.dtype, Self.rank, width, element_alignment
        ](idx, value)
)mojo";

// Inline Mojo definitions for the trait tensor-argument struct, emitted once
// per module (via `EmitMojoState::declare`). One struct
// serves every execute lane. `_Engine` names how the storage is referenced: a
// raw pointer under `DefaultEngine`, a stable address slot under
// `StableAddrEngine`. `_is_device_passable` selects whether it crosses to the
// device (as the projected `TileTensor`, itself `DevicePassable`). The
// `_MoggDenseTensorArg` and `_MoggStableTensorArg`
// aliases bind the engine, so a stub names the lane rather than the engine.
static constexpr llvm::StringLiteral kTensorArgumentDefinitions = R"mojo(
from layout import Coord, DefaultEngine, TensorEngine, TensorLayout, TileTensor
from extensibility import (
    Input,
    MutableInput,
    Output,
    Stable,
    StableAddrEngine,
    StableStorage,
    TileTensorable,
)
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.memory import AddressSpace, MutOpaquePointer


@fieldwise_init("implicit")
@__transparent_wrapper
struct _MoggTensorIO(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    var value: Int

    comptime INPUT = _MoggTensorIO(0)
    comptime OUTPUT = _MoggTensorIO(1)
    comptime MUTABLE_INPUT = _MoggTensorIO(2)

    @always_inline("builtin")
    def __eq__(self, other: Self) -> Bool:
        return self.value == other.value

    @always_inline("builtin")
    def __ne__(self, other: Self) -> Bool:
        return self.value != other.value

    @always_inline("builtin")
    def is_input(self) -> Bool:
        return self == _MoggTensorIO.INPUT or self == _MoggTensorIO.MUTABLE_INPUT

    @always_inline("builtin")
    def is_mut(self) -> Bool:
        return self == _MoggTensorIO.OUTPUT or self == _MoggTensorIO.MUTABLE_INPUT


struct _MoggTensorArg[
    _dtype: DType,
    _LayoutType: TensorLayout,
    _alignment: Int,
    _io: _MoggTensorIO,
    _is_device_passable: Bool,
    _Engine: TensorEngine = DefaultEngine[element_width=1],
](
    # A storage handle and a layout, so copies alias the same buffer, as
    # `TileTensor` copies do. `TensorTuple` holds its elements by value.
    Copyable,
    DevicePassable where _is_device_passable,
    Input where _io == _MoggTensorIO.INPUT,
    MutableInput where _io == _MoggTensorIO.MUTABLE_INPUT,
    Movable,
    # An output is written through a live pointer, never through a slot.
    Output where _io == _MoggTensorIO.OUTPUT
    and _Engine == DefaultEngine[element_width=1],
    Stable where _Engine == StableAddrEngine[element_width=1],
    TileTensorable,
):
    comptime mut = Self._io.is_mut()
    comptime dtype = Self._dtype
    comptime LayoutType = Self._LayoutType
    comptime _shape_types = Self.LayoutType._shape_types
    comptime __shape_types = Self.LayoutType.__shape_types
    comptime rank = Self.LayoutType.rank
    comptime alignment = Self._alignment
    comptime Engine = Self._Engine
    comptime Origin = UnsafeUntrackedOrigin[mut = Self.mut]
    # The projection names its engine explicitly instead of inheriting the
    # pointer-backed default, so the arg's engine stays a per-target choice.
    comptime TileTensorType = TileTensor[
        dtype = Self.dtype,
        LayoutType = Self.LayoutType,
        origin = Self.Origin,
        Engine = Self.Engine,
    ]
    var _storage: Self.Engine.StorageType[
        Self.dtype, Self.Origin, AddressSpace.generic
    ]
    var _layout: Self.LayoutType

    # `ptr` is whatever the stub received as the buffer's data pointer, and the
    # engine decides what that is: the data itself under `DefaultEngine`, the
    # slot's address under `StableAddrEngine`. The storage field's type is
    # opaque behind the `TensorEngine` bound, hence the `rebind` once the
    # engine is pinned.
    @inline(.always)
    def __init__(
        out self,
        ptr: Pointer[NoneType, MutAnyOrigin],
        layout: Self.LayoutType,
    ) where Self.Engine == DefaultEngine[element_width=1]:
        self._storage = rebind[type_of(self._storage)](
            ptr.unsafe_bitcast[Scalar[Self.dtype]]()
            .unsafe_mut_cast[Self.mut]()
            .unsafe_origin_cast[Self.Origin]()
        )
        self._layout = layout

    @inline(.always)
    def __init__(
        out self,
        ptr: Pointer[NoneType, MutAnyOrigin],
        layout: Self.LayoutType,
    ) where Self.Engine == StableAddrEngine[element_width=1]:
        self._storage = rebind[type_of(self._storage)](
            StableStorage[Self.dtype, Self.Origin, AddressSpace.generic](ptr)
        )
        self._layout = layout

    # A declarative launch passes the argument to the device as its projection,
    # and the device rebuilds it here.
    @inline(.always)
    def __init__(out self, tile: Self.TileTensorType):
        self._storage = tile._storage
        self._layout = tile.layout

    # The device representation is the projected `TileTensor`: the device
    # kernel receives a real tile (Coord-indexed load/store), not this arg. The
    # encoder copies the storage handle bit-for-bit, so the graph must have
    # transferred the buffer to the device (see the GPU e2e tests'
    # `mo.transfer`) for a pointer handle to be a valid device address. A slot
    # handle's two pointer layers are device addresses already.
    comptime device_type: AnyType = Self.TileTensorType

    @inline(.always)
    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ) where Self._is_device_passable:
        encoder.encode(Self.TileTensorType(self._storage, self._layout), target)

    @staticmethod
    def get_type_name() -> String where Self._is_device_passable:
        var name = String("_MoggTensorArg[Engine=")
        Self.Engine.write_type_name_to(name)
        name += "]"
        return name^

    @inline(.always)
    def shape(self) -> Coord[*Self._shape_types]:
        return self._layout.shape_coord()

    @inline(.always)
    def layout(self) -> Self.LayoutType:
        return self._layout

    @inline(.always)
    def _to_tile_tensor(
        self,
    ) -> Self.TileTensorType:
        return {self._storage, self._layout}


comptime _MoggDenseTensorArg = _MoggTensorArg[
    _Engine=DefaultEngine[element_width=1], ...
]

# A `Stable` argument is GPU only, so the alias pins it device-passable.
comptime _MoggStableTensorArg = _MoggTensorArg[
    _is_device_passable=True,
    _Engine=StableAddrEngine[element_width=1],
    ...,
]
)mojo";

// The `Workspace` argument of a kernel, defined once per module. It crosses to
// the device as a `TileTensor` over its bytes, as a dense tensor argument does.
static constexpr llvm::StringLiteral kWorkspaceDefinitions = R"mojo(
from layout import DefaultEngine, TensorLayout, TileTensor
from extensibility import Workspace
from std.builtin.device_passable import DeviceTypeEncoder
from std.memory import AddressSpace, MutOpaquePointer


struct _MoggWorkspace[_LayoutType: TensorLayout](Copyable, Movable, Workspace):
    comptime Engine = DefaultEngine[element_width=1]
    comptime TileTensorType = TileTensor[
        dtype = DType.uint8,
        LayoutType = Self._LayoutType,
        origin = MutUnsafeUntrackedOrigin,
        Engine = Self.Engine,
    ]
    var _storage: Self.Engine.StorageType[
        DType.uint8, MutUnsafeUntrackedOrigin, AddressSpace.generic
    ]
    var _layout: Self._LayoutType

    @inline(.always)
    def __init__(
        out self,
        bytes: TileTensor[mut=True, DType.int8, ...],
        layout: Self._LayoutType,
    ):
        self._storage = rebind[type_of(self._storage)](
            bytes.unsafe_ptr()
            .unsafe_bitcast[Scalar[DType.uint8]]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        self._layout = layout

    # A declarative launch passes the argument to the device as its projection,
    # and the device rebuilds it here.
    @inline(.always)
    def __init__(out self, tile: Self.TileTensorType):
        self._storage = tile._storage
        self._layout = tile.layout

    comptime device_type: AnyType = Self.TileTensorType

    @inline(.always)
    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(Self.TileTensorType(self._storage, self._layout), target)

    @staticmethod
    def get_type_name() -> String:
        return "_MoggWorkspace"

    @inline(.always)
    def storage(self) -> type_of(self._storage):
        return self._storage

    @inline(.always)
    def size(self) -> Int:
        return self._layout.size()
)mojo";

// The host-only `_MoggShapeTensorArg`, which backs every shape-function
// trait tensor argument (see `kShapeTensorArgStructName` in
// MOGGOpsEmitters.cpp).
static constexpr llvm::StringLiteral kShapeTensorArgumentDefinitions = R"mojo(
from layout import Coord, CurrentTensorEngine, TensorLayout, TileTensor
from extensibility import Tensor, TileTensorable


struct _MoggShapeTensorArg[
    _dtype: DType,
    _LayoutType: TensorLayout,
    _alignment: Int,
    _data_visible: Bool,
](
    Copyable,
    Movable,
    Tensor,
    # `_data_visible` gates `TileTensorable` off for a bare `Tensor` bound, so
    # such an argument cannot reach element values and AddFallbackShapeFuncs
    # leaves it on its device.
    TileTensorable where _data_visible,
):
    comptime mut = False
    comptime dtype = Self._dtype
    comptime LayoutType = Self._LayoutType
    comptime _shape_types = Self.LayoutType._shape_types
    comptime __shape_types = Self.LayoutType.__shape_types
    comptime rank = Self.LayoutType.rank
    comptime alignment = Self._alignment
    comptime Engine = CurrentTensorEngine[Self.LayoutType]
    var handle: Pointer[
        Scalar[Self.dtype], UnsafeUntrackedOrigin[mut = Self.mut]
    ]
    var _layout: Self.LayoutType

    @inline(.always)
    def __init__(
        out self,
        ptr: Pointer[NoneType, MutAnyOrigin],
        layout: Self.LayoutType,
    ):
        self.handle = ptr.unsafe_bitcast[Scalar[Self.dtype]]().unsafe_mut_cast[
            Self.mut
        ]().unsafe_origin_cast[UnsafeUntrackedOrigin[mut = Self.mut]]()
        self._layout = layout

    @inline(.always)
    def shape(self) -> Coord[*Self._shape_types]:
        return self.layout().shape_coord()

    @inline(.always)
    def layout(self) -> Self.LayoutType:
        return self._layout

    @inline(.always)
    def _to_tile_tensor(
        self,
    ) -> TileTensor[
        dtype = Self.dtype,
        LayoutType = Self.LayoutType,
        origin = UnsafeUntrackedOrigin[mut = Self.mut],
        Engine = Self.Engine,
    ]:
        return TileTensor[
            dtype = Self.dtype,
            LayoutType = Self.LayoutType,
            origin = UnsafeUntrackedOrigin[mut = Self.mut],
            Engine = Self.Engine,
        ](ptr=self.handle, layout=self.layout())
)mojo";

} // namespace M::MOGG

#endif // GENERICML_GRAPHCOMPILER_MOGGDIALECT_SUPPORT_MOJOTRAITS_H
