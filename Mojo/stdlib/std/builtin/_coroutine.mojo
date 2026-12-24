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
"""Implements low-level coroutine helpers.

Async support in Mojo is unfinished and these helpers are not ready for
general use. Nothing here carries a stability guarantee, and the design is
expected to change substantially.
"""

# ===----------------------------------------------------------------------=== #
# _suspend_async
# ===----------------------------------------------------------------------=== #


comptime AnyCoroutine = __mlir_type.`!co.routine`
"""The MLIR type representing a coroutine handle."""


@inline(.always)
def _suspend_async(body: Some[def(AnyCoroutine) -> None]):
    __mlir_region await_body(hdl: __mlir_type.`!co.routine`):
        body(hdl)
        __mlir_op.`co.suspend.end`()

    __mlir_op.`co.suspend`[_region="await_body".value]()


# ===----------------------------------------------------------------------=== #
# _CoroutineContext
# ===----------------------------------------------------------------------=== #


struct _CoroutineContext(TrivialRegisterPassable):
    """The default context for a Coroutine, capturing the resume function
    callback and parent Coroutine. The resume function will typically just
    resume the parent. May be overwritten by other context types with different
    interpretations of the payload, but which nevertheless be the same size
    and contain the resume function and a payload pointer."""

    # Passed the coroutine being completed and its context's payload.
    comptime _resume_fn_type = def(AnyCoroutine) thin -> None

    var _resume_fn: Self._resume_fn_type
    var _parent_hdl: AnyCoroutine


@inline(.always)
def _coro_get_resume_fn(handle: AnyCoroutine) -> def(AnyCoroutine) thin -> None:
    """This function is a generic coroutine resume function."""
    return __mlir_op.`co.resume`[_type=def(AnyCoroutine) thin -> None](handle)


@inline(.always)
def _coro_resume_fn(handle: AnyCoroutine):
    """This function is a generic coroutine resume function."""
    _coro_get_resume_fn(handle)(handle)


@inline(.always)
def _coro_destroy_fn(handle: AnyCoroutine):
    __mlir_op.`co.destroy`(handle)


def _coro_resume_noop_callback(null: AnyCoroutine):
    """Returns immediately since nothing to resume."""
    return
