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
"""Mojo bindings for the driver's kernel-load gate.

The gate keeps first-time kernel loads from interleaving with a multi-device
collective's per-device enqueues. Load waits suspend on an AsyncRT value, so a
waiting worker still runs the collective tasks pinned to it, and the
collective side never waits; see `CollectiveGate`.

Every type here is a no-op on a backend without a gate. The scopes release in
`__exit__`, which also runs when the `with` body raises.

TODO(DRIV-781): The HAL backend has no gate yet, so on HAL with the CUDA plugin
a first-time load can still deadlock against a multi-device collective.
"""

from std.atomic import Atomic
from std.ffi import external_call
from std.runtime._asyncrt import (
    _Chain,
    _async_and_then_call,
    _del_asyncrt_chain,
)

from max._driver.max_license.device_context_dispatch.device_context import (
    HAL_DEVICE_CONTEXT,
)
from max.gpu.host import DeviceContext


def _call_gate[entry_point: StaticString](ctx: DeviceContext.Unknown):
    """Calls an AsyncRT gate entry point that takes only the context.

    A no-op on the HAL backend, which has no gate yet.
    """
    comptime guard not HAL_DEVICE_CONTEXT else:
        return
    external_call[entry_point, NoneType](ctx._handle_ptr())


struct CollectiveGate:
    """Claims the gate for one collective's enqueues, without blocking.

    `try_acquire` either grants the gate now or leaves a pending grant in
    `grant`, which runs the dispatch through `call_when_granted`. Each
    per-device enqueue then calls `enqueue_done`, and the last one releases
    the gate.

    Nothing here waits: a frame that held the gate across a donating wait
    could be buried beneath a task that needs the gate.

    Keep it alive until the fan-out has finished: the enqueues reference it.
    """

    var _ctx: DeviceContext.Unknown
    var _remaining: Atomic[Int]
    var grant: _Chain
    """The pending grant when `try_acquire` returned False; empty otherwise."""

    def __init__(out self, ctx: DeviceContext, num_enqueues: Int):
        # Any participating context resolves the same gate: it belongs to the
        # backend's driver, which every device in the collective shares.
        self._ctx = ctx.copy().into_unknown_target()
        self._remaining = Atomic[Int](num_enqueues)
        self.grant = _Chain()

    def __deinit__(deinit self):
        if self.grant:
            _del_asyncrt_chain(Pointer(to=self.grant))

    def try_acquire(mut self) -> Bool:
        """Claims the gate, or queues this collective for it.

        Returns:
            True if this collective owns the gate now. False if it must
            await the gate before dispatching.
        """
        comptime guard not HAL_DEVICE_CONTEXT else:
            return True
        return external_call[
            "AsyncRT_KernelLoadGate_tryAcquireCollective", Bool
        ](self._ctx._handle_ptr(), Pointer(to=self.grant))

    @staticmethod
    def call_when_granted[F: def() -> None](var grant: _Chain, mut func: F):
        """Runs `func()` once the pending grant is available.

        Only valid after `try_acquire` returned False. Nothing waits here, so
        nothing can bury the dispatch beneath a task that needs the gate. The
        body runs on any worker, which is fine for a dispatch that only
        starts pinned lanes.

        This takes a copy of the gate's `grant` rather than the gate, because
        the body's lanes usually hold the gate mutably. Registration only
        reads the chain's value, and the gate keeps the chain alive.

        Parameters:
            F: The body's type.

        Args:
            grant: A copy of the gate's `grant`.
            func: The body to run. It must stay alive until it has run.
        """
        _async_and_then_call(func, Pointer(to=grant))

    def enqueue_done(mut self):
        """Records one per-device enqueue as finished; the last releases."""
        if self._remaining.fetch_sub(1) == 1:
            _call_gate["AsyncRT_KernelLoadGate_releaseCollective"](self._ctx)


struct CollectiveEnqueueScope:
    """Registers this thread as enqueueing one device's share of a collective.

    Its loads then proceed instead of waiting on the gate their own collective
    holds. The driver keys this on thread identity, which is sound only because
    a per-device launch body never suspends.
    """

    var _ctx: DeviceContext.Unknown

    def __init__(out self, ctx: DeviceContext):
        self._ctx = ctx.copy().into_unknown_target()

    def __enter__(self):
        _call_gate["AsyncRT_KernelLoadGate_beginEnqueue"](self._ctx)

    def __exit__(self):
        _call_gate["AsyncRT_KernelLoadGate_endEnqueue"](self._ctx)


struct KernelLoadScope:
    """Keeps a driver call that can block on a busy device out of a
    collective's enqueue window.

    For calls that reach the driver without `loadFunction`, such as vendor
    library calls. Waits on an AsyncRT value while a collective holds or is
    queued for the gate. On a collective's own enqueue thread it is counted
    but does not wait.
    """

    var _ctx: DeviceContext.Unknown

    def __init__(out self, ctx: DeviceContext):
        self._ctx = ctx.copy().into_unknown_target()

    def __enter__(self):
        _call_gate["AsyncRT_KernelLoadGate_beginLoad"](self._ctx)

    def __exit__(self):
        _call_gate["AsyncRT_KernelLoadGate_endLoad"](self._ctx)
