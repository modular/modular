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
"""Implements classes and methods for coroutines.

Async support in Mojo is unfinished and these types are not ready for general
use. They are the return types the compiler synthesizes for `__async def`, so
they appear in inferred types and diagnostics, but nothing here carries a
stability guarantee and the design is expected to change substantially. This
module is private for that reason: `Coroutine` is not exported from the prelude,
and code outside the standard library should not depend on it.
"""

from std.sys import size_of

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


# ===----------------------------------------------------------------------=== #
# Coroutine
# ===----------------------------------------------------------------------=== #


@__transparent_wrapper
struct Coroutine[T: Deinitable, origins: OriginSet](
    not Deinitable,
    RegisterPassable,
):
    """Represents a coroutine.

    Coroutines can pause execution saving the state of the program (including
    values of local variables and the location of the next instruction to be
    executed). When the coroutine is resumed, execution continues from where it
    left off, with the saved state restored.

    Parameters:
        T: Type of value returned upon completion of the coroutine.
        origins: The origin of the coroutine's captures.
    """

    var _handle: AnyCoroutine

    @inline(.always)
    def _get_ctx[
        CtxType: AnyType
    ](self) -> Pointer[CtxType, MutUnsafeUntrackedOrigin]:
        """Returns the pointer to the coroutine context.

        Parameters:
            CtxType: The type of the coroutine context.

        Returns:
            The coroutine context.
        """
        comptime assert (
            size_of[_CoroutineContext]() == size_of[CtxType]()
        ), "context size must be 16 bytes"
        return {
            kgen_pointer = __mlir_op.`co.get_callback_ptr`[
                _type=__mlir_type[`!kgen.pointer<`, CtxType, `>`]
            ](self._handle)
        }

    @inline(.always)
    def _set_result_slot(self, slot: MutPointer[Self.T, ...]):
        __mlir_op.`co.set_byref_error_result`(
            self._handle, slot._get_kgen_pointer()
        )

    @inline(.always)
    def _set_noop_callback(self):
        """Sets the resume function of the coroutine context to a no-op so it
        doesn't try to resume anything else after executing. This makes
        coroutines suitable for executing from external code (e.g. AsyncRT)
        using _coro_resume_fn.
        """
        self._get_ctx[
            _CoroutineContext
        ]()[]._resume_fn = _coro_resume_noop_callback

    @inline(.always)
    @implicit
    def __init__(out self, handle: AnyCoroutine):
        """Constructs a coroutine object from a handle.

        Args:
            handle: The init handle.
        """
        self._handle = handle

    @inline(.always)
    def _unsafe_force_deinit(deinit self):
        """Destroys the coroutine object without running its body to completion.

        This is unsafe: if the coroutine is mid-suspension, any linear values
        still live inside its frame are dropped without cleanup. Only call this
        when the coroutine has run to completion (or was never resumed and holds
        no linear state).
        """
        __mlir_op.`co.destroy`(self._handle)

    @inline(.always)
    def _take_handle(deinit self) -> AnyCoroutine:
        """Takes ownership of the raw handle."""
        return self._handle

    @inline(.always)
    def __await__(deinit self, out result: Self.T):
        """Suspends the current coroutine until the coroutine is complete.

        Returns:
            The coroutine promise.
        """

        # Black magic! Internal implementation detail!
        # Don't you dare copy this code! 😤
        var handle = self._handle
        __mlir_op.`co.await`[_type=NoneType](
            handle,
            __mlir_op.`lit.ref.to_pointer`(__get_mvalue_as_litref(result)),
        )
        __mlir_op.`lit.ownership.mark_initialized`(
            __get_mvalue_as_litref(result)
        )
