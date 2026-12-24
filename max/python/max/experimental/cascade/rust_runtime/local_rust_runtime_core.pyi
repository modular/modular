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
"""Type stubs for the ``local_rust_runtime_core`` Rust extension module.

The Cascade :py:class:`Runtime` built on this module is ``RustRuntime`` in
``local_rust_runtime.py``.
"""

from max.experimental.cascade.core.type_hints import CascadeValue

def registered_workers() -> list[str]:
    """Returns the names of the workers linked into this build, sorted.

    ``MachModelWorker`` is present only in a build with the ``mach`` feature.
    """

def has_fast_path(model: str) -> bool:
    """Returns whether the Rust tokenizer has a native fast path for *model*.

    A model without one is left to the tokenizer's Universal Hugging Face
    fallback.
    """

def universal_verified(model: str) -> bool:
    """Returns whether the Rust tokenizer serves *model* with Universal.

    Each such checkpoint's Universal tokenizer matches Hugging Face's in the
    tokenizer crate's live parity harness.
    """

class Result:
    """Oneshot handle to one value, with a private wake fd."""

    def __init__(self) -> None: ...
    @property
    def fd(self) -> int:
        """Fd that becomes readable once :py:meth:`done` is true."""
    def done(self) -> bool:
        """Whether :py:meth:`result` can be called without waiting."""
    def send(
        self, value: CascadeValue = None, error: str | None = None
    ) -> None:
        """Sets the value, or ``error`` if given.

        Raises ``RuntimeError`` if the value was already set.
        """
    def result(self) -> CascadeValue:
        """Takes the value, raising the worker's error as ``RuntimeError``.

        A request the worker refused raises
        :py:class:`~max.experimental.cascade.core.InvalidRequestError`
        instead. Also raises ``RuntimeError`` if called before :py:meth:`done`, or if
        the value was already taken.
        """

class ResultIter:
    """Bounded stream handle, with a private wake fd."""

    def __init__(self, capacity: int = 1024) -> None: ...
    @property
    def fd(self) -> int:
        """Fd that becomes readable on new items, close, or freed capacity."""
    def send_nowait(self, value: CascadeValue) -> bool:
        """Pushes one item, or returns False when the channel is full."""
    def close(self) -> None:
        """Ends the stream cleanly: the consumer sees end-of-stream."""
    def drop_receiver(self) -> None:
        """Stops consuming: the producer sees the stream closed."""
    def try_recv_batch(self) -> tuple[list[CascadeValue], bool]:
        """Returns ``(values, closed)`` without blocking.

        A worker error, or a producer that went away without finishing,
        raises ``RuntimeError`` once the values queued before it have been
        returned; a refused request raises
        :py:class:`~max.experimental.cascade.core.InvalidRequestError`.
        """

class RustRuntimeBinding:
    """Direct binding to the in-process multithreaded Rust runtime.

    Every method is synchronous and returns immediately: work runs on Rust
    threads, and its outcome arrives on a :py:class:`Result` or
    :py:class:`ResultIter` handle the caller waits on through that handle's
    fd. This is not a Cascade ``Runtime``; ``RustRuntime`` implements that
    interface on top of this binding.
    """

    def __init__(self, num_threads: int = 8) -> None: ...
    @property
    def num_threads(self) -> int:
        """Size of the blocking pool that runs worker calls."""
    def deploy_worker(
        self,
        worker_type: str,
        state: CascadeValue = None,
        timeout_s: float | None = None,
    ) -> tuple[Result, Result]:
        """Starts constructing a registered worker.

        ``state`` is the Python worker's pickle state, passed to the Rust
        constructor, which ``timeout_s`` bounds (default 30 s). Returns two
        :py:class:`Result` objects: the new worker id, and the reason the
        worker stopped serving, which resolves only once it has. Raises
        ``KeyError`` for an unregistered ``worker_type``.
        """
    def undeploy_worker(self, worker_id: str) -> None:
        """Drops a deployed worker and stops watching it.

        Its in-flight calls keep it alive until they end. A no-op for an
        unknown id.
        """
    def call_method(
        self,
        worker_id: str,
        func_name: str,
        args: list[CascadeValue],
        kwargs: dict[str, CascadeValue],
    ) -> str:
        """Enqueues a method call and returns its result id.

        The call's output handle is published before this returns; take it
        with :py:meth:`get_result` or :py:meth:`stream_result`.
        """
    def get_result(self, result_id: str) -> Result:
        """Takes the :py:class:`Result` handle of a scalar call.

        Each handle can be taken once. Raises ``KeyError`` for an unknown or
        already taken id, or for a streaming call.
        """
    def stream_result(self, result_id: str) -> ResultIter:
        """Takes the :py:class:`ResultIter` handle of a streaming call.

        Each handle can be taken once. Raises ``KeyError`` for an unknown or
        already taken id, or for a scalar call.
        """
    def discard(self, result_id: str) -> None:
        """Drops the handle of a call that was never taken.

        Releases its fd, and a stream's producer stops. A no-op once the
        handle is taken.
        """
