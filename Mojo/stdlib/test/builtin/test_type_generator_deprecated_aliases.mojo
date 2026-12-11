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
# RUN: %mojo -Wno-error %s 2>&1 | FileCheck %s

# Checks that each deprecated snake_case type generator warns and forwards its
# parameters to the PascalCase generator that replaces it.

from std.collections import TypeDict


struct Point:
    var x: Int
    var y: Float64


comptime _IdxToType[idx: Int]: AnyType = Int if idx == 0 else String
comptime _IdxSquared[idx: Int]: Int = idx * idx
comptime _ToList[T: Copyable]: Copyable = List[T]
comptime _KeepEven[T: Copyable, idx: Int]: Bool = idx % 2 == 0
comptime _IsInt[T: Copyable]: Bool = T == Int
comptime _IntToType[value: Int]: AnyType = Int if value == 0 else String

comptime TL = TypeList.Of[Trait=Copyable, Int, String, Float64, Bool]()
comptime PL = ParameterList.Of[0, 1, 0]()


def map_pack[*Ts: Copyable]() -> Bool:
    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'map' is deprecated, use 'Map' instead
    return Ts.map[_ToList] == Ts.Map[_ToList]


def main():
    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'of' is deprecated, use 'Of' instead
    comptime OfKeyword = TypeList.of[Trait=AnyType, Int, String]
    comptime assert OfKeyword == TypeList.Of[Trait=AnyType, Int, String]
    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'of' is deprecated, use 'Of' instead
    comptime assert TypeList.of[Int, String] == TypeList.Of[Int, String]
    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'tabulate' is deprecated, use 'Tabulate' instead
    comptime Tabulated = TypeList.tabulate[2, _IdxToType]
    comptime assert Tabulated == TypeList.Tabulate[2, _IdxToType]
    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'splat' is deprecated, use 'Splat' instead
    comptime assert TypeList.splat[3, Int] == TypeList.Splat[3, Int]
    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'map' is deprecated, use 'Map' instead
    comptime assert TL.map[_ToList] == TL.Map[_ToList]
    comptime assert map_pack[Int, String]()
    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'filter_idx' is deprecated, use 'FilterIdx' instead
    comptime assert TL.filter_idx[_KeepEven] == TL.FilterIdx[_KeepEven]
    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'map_to_values' is deprecated, use 'MapToValues' instead
    comptime assert TL.map_to_values[_IsInt] == TL.MapToValues[_IsInt]
    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'slice' is deprecated, use 'Slice' instead
    comptime assert TL.slice[start=1, end=3] == TL.Slice[start=1, end=3]
    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'slice' is deprecated, use 'Slice' instead
    comptime assert TL.slice[2] == TL.Slice[2]
    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'slice' is deprecated, use 'Slice' instead
    comptime assert TL.slice[] == TL.Slice[]

    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'empty_of' is deprecated, use 'EmptyOf' instead
    comptime assert ParameterList.empty_of[Int] == ParameterList.EmptyOf[Int]
    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'of' is deprecated, use 'Of' instead
    comptime assert ParameterList.of[1, 2, 3] == ParameterList.Of[1, 2, 3]
    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'of' is deprecated, use 'Of' instead
    comptime assert ParameterList.of[T=Int] == ParameterList.Of[T=Int]
    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'tabulate' is deprecated, use 'Tabulate' instead
    comptime TabulatedValues = ParameterList.tabulate[3, _IdxSquared]
    comptime assert TabulatedValues == ParameterList.Tabulate[3, _IdxSquared]
    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'splat' is deprecated, use 'Splat' instead
    comptime assert ParameterList.splat[3, 7] == ParameterList.Splat[3, 7]
    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'map_to_type' is deprecated, use 'MapToType' instead
    comptime assert PL.map_to_type[_IntToType] == PL.MapToType[_IntToType]

    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'field' is deprecated, use 'Field' instead
    comptime assert reflect[Point].field["y"] == reflect[Point].Field["y"]
    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'field_at' is deprecated, use 'FieldAt' instead
    comptime assert reflect[Point].field_at[1] == reflect[Point].FieldAt[1]

    comptime td = TypeDict[T=Int, Trait=AnyType, [1, 2], Int, String]
    # CHECK: [[@LINE+1]]:{{[0-9]+}}: warning: 'get' is deprecated, use 'Get' instead
    comptime assert td.get[2] == td.Get[2]

    # CHECK: aliases forward
    print("aliases forward")
