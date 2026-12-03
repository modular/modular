# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Defines the `EnumLike` trait used by enum-style pattern matching."""

from std.builtin.variadics import TypeList, _MLIR


comptime KGENString = __mlir_type.`!kgen.string`
"""The MLIR string type used for enum case names."""


trait EnumLike:
    """A type with named, mutually exclusive alternatives.

    `__enum` declarations synthesize this conformance. Hand-written types
    (notably `Optional`) may also conform so pattern matching can treat their
    alternatives as cases, such as `case .some(x):` / `case .none:`.

    By default, the declared alternatives cover every value. An open enum sets
    `_enum_is_exhaustive` to `False` when other values may exist. Each case's
    payload type is a `Tuple` of its payload elements: `Tuple[]` for a case
    without a payload, `Tuple[T]` for one payload type, and `Tuple[A, B]` for
    several.
    """

    comptime _enum_case_names: _MLIR.KGENParamListType[KGENString]
    """Case names in discriminant order."""

    comptime _enum_case_types: _MLIR.KGENParamListType[AnyType]
    """Tuple payload types in case-index order."""

    comptime _enum_is_exhaustive: Bool = True
    """Whether the declared cases cover every value of the conforming type."""

    comptime _enum_elt_type_for_case[id: Int]: AnyType = TypeList[
        Trait=AnyType, Self._enum_case_types
    ]()[id]
    """Payload type for case `id`."""

    comptime _is_empty_payload[Type: AnyType] = Type == Tuple[]

    comptime _enum_has_no_payloads: Bool = TypeList[
        Trait=AnyType, Self._enum_case_types
    ].all[Self._is_empty_payload]()
    """Whether no case carries a payload."""

    def _get_enum_discriminant(self) -> Int:
        """Return the active case index.

        Different cases must return different discriminants. Two values are
        equal when their discriminants and payloads are equal, so for a case
        without a payload the discriminant alone defines the value. An open
        enum must give each value outside its declared cases a distinct
        discriminant that is not a case index.
        """
        ...

    # Return type uses TypeList directly (not `_enum_elt_type_for_case`) to
    # avoid a recursive alias cycle.
    def _unsafe_get_enum_payload[
        id: Int
    ](ref self) -> ref[origin_of(self)._subtree] TypeList[
        Trait=AnyType, Self._enum_case_types
    ]()[id]:
        """Return a reference to the payload of case `id`.

        Only valid when `_get_enum_discriminant()` equals `id`.

        Implementations choose an origin within the subject's subtree. An
        interior origin invalidates payload references when the subject is
        mutated, including when another case replaces the active payload.
        """
        ...
