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
"""Moves the lanes of a monoid's state, field by field, through reflection.

Each field is read as its own `SIMD` type, so a `bool` field (whose lanes are
bits, not bytes) moves correctly.
"""

from std.builtin.rebind import downcast
from std.sys import size_of
from std.utils.coord import CoordLike

from .reduce_op import ReduceOp


@inline(.always)
def check[S: ReduceOp]():
    """Fails to compile unless every field of `S` is a `SIMD` of `S.width`
    lanes and `S.Lanes[1]` has the same fields at one lane.

    Parameters:
        S: The monoid.
    """
    comptime count = reflect[S].field_count()
    comptime assert (
        count == reflect[S.Lanes[1]].field_count()
    ), "a ReduceOp and its Lanes[1] must have the same fields"
    comptime for i in range(count):
        comptime F = reflect[S].field_types()[i]
        comptime assert conforms_to(
            F, CoordLike
        ), "every field of a ReduceOp must be a SIMD of `width` lanes"
        comptime dtype = downcast[F, CoordLike].DTYPE
        comptime assert (
            size_of[F]() == size_of[SIMD[dtype, S.width]]()
        ), "every field of a ReduceOp must be a SIMD of `width` lanes"
        comptime F1 = reflect[S.Lanes[1]].field_types()[i]
        comptime assert conforms_to(
            F1, CoordLike
        ), "every field of Lanes[1] must be a SIMD of one lane"
        comptime assert (
            downcast[F1, CoordLike].DTYPE == dtype
            and size_of[F1]() == size_of[Scalar[dtype]]()
        ), "Lanes[1] must have the same fields as the ReduceOp, at one lane"


@inline(.always)
def lane[S: ReduceOp](state: S, index: Int) -> S.Lanes[1]:
    """Returns lane `index` of every field of `state`, as a one-lane state.

    Parameters:
        S: The monoid.

    Args:
        state: The state to read.
        index: The lane, in `[0, S.width)`.

    Returns:
        A one-lane state whose fields hold lane `index` of `state`'s fields.
    """
    check[S]()
    var result = S.Lanes[1]()
    comptime for i in range(reflect[S].field_count()):
        comptime dtype = downcast[reflect[S].field_types()[i], CoordLike].DTYPE
        var field = rebind[SIMD[dtype, S.width]](reflect[S].field_ref[i](state))
        Pointer(to=reflect[S.Lanes[1]].field_ref[i](result)).unsafe_bitcast[
            Scalar[dtype]
        ]()[] = field[index]
    return result


@inline(.always)
def set_lane[S: ReduceOp](mut state: S, index: Int, value: S.Lanes[1]):
    """Writes the one-lane state `value` into lane `index` of `state`.

    Parameters:
        S: The monoid.

    Args:
        state: The state to write.
        index: The lane, in `[0, S.width)`.
        value: The one-lane state to write.
    """
    check[S]()
    comptime for i in range(reflect[S].field_count()):
        comptime dtype = downcast[reflect[S].field_types()[i], CoordLike].DTYPE
        var field = rebind[SIMD[dtype, S.width]](reflect[S].field_ref[i](state))
        field[index] = rebind[Scalar[dtype]](
            reflect[S.Lanes[1]].field_ref[i](value)
        )
        Pointer(to=reflect[S].field_ref[i](state)).unsafe_bitcast[
            SIMD[dtype, S.width]
        ]()[] = field


@inline(.always)
def rotated_left[S: ReduceOp, shift: Int](state: S) -> S:
    """Returns `state` with every field's lanes rotated left by `shift`.

    Lane `j` of the result holds lane `(j + shift) % width` of `state`.

    Parameters:
        S: The monoid.
        shift: The number of lanes to rotate by.

    Args:
        state: The state to rotate.

    Returns:
        The rotated state.
    """
    check[S]()
    var result = state
    comptime for i in range(reflect[S].field_count()):
        comptime dtype = downcast[reflect[S].field_types()[i], CoordLike].DTYPE
        var field = rebind[SIMD[dtype, S.width]](reflect[S].field_ref[i](state))
        Pointer(to=reflect[S].field_ref[i](result)).unsafe_bitcast[
            SIMD[dtype, S.width]
        ]()[] = field.rotate_left[shift]()
    return result


@inline(.always)
def selected[
    S: ReduceOp
](keep: SIMD[DType.bool, S.width], kept: S, otherwise: S) -> S:
    """Returns, lane by lane, `kept` where `keep` is true, else `otherwise`.

    Parameters:
        S: The monoid.

    Args:
        keep: Which lanes to take from `kept`.
        kept: The state whose lanes `keep` selects.
        otherwise: The state that fills the other lanes.

    Returns:
        The selected state.
    """
    check[S]()
    var result = otherwise
    comptime for i in range(reflect[S].field_count()):
        comptime dtype = downcast[reflect[S].field_types()[i], CoordLike].DTYPE
        var a = rebind[SIMD[dtype, S.width]](reflect[S].field_ref[i](kept))
        var b = rebind[SIMD[dtype, S.width]](reflect[S].field_ref[i](otherwise))
        Pointer(to=reflect[S].field_ref[i](result)).unsafe_bitcast[
            SIMD[dtype, S.width]
        ]()[] = keep.select(a, b)
    return result
