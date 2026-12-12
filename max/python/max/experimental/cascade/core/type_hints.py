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
"""Worker-method type-hint introspection, plus the `CascadeValue` boundary type."""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterable, Callable
from typing import (
    Any,
    Protocol,
    TypeAlias,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

import numpy as np
from typing_extensions import TypeForm


class Result(Protocol):
    """Scalar handle that can be passed as a :data:`CascadeValue`.

    Concrete runtimes supply their own Result (such as the rust-backed
    pyclass). The protocol is structural so this public module does not
    import a runtime-private type. Awaiting is optional: some Results are
    only consumed from Rust.
    """

    @property
    def fd(self) -> int:
        """Wake fd the consumer waits on until the value lands."""
        ...


class ResultIter(Protocol):
    """Streaming handle that can be passed as a :data:`CascadeValue`.

    Concrete runtimes supply their own ResultIter (such as the rust-backed
    pyclass). The protocol is structural so this public module does not
    import a runtime-private type. Async iteration is optional: some
    ResultIters are only consumed from Rust.
    """

    @property
    def fd(self) -> int:
        """Wake fd the producer or consumer waits on."""
        ...

    def send_nowait(self, value: CascadeValue) -> bool:
        """Push one item, or return False when the bounded channel is full."""
        ...

    def close(self) -> None:
        """Drop the producer so the consumer sees end-of-stream."""
        ...


CascadeValue: TypeAlias = Union[
    "np.ndarray",
    bytes,
    str,
    float,
    bool,
    int,
    dict[str, "CascadeValue"],
    list["CascadeValue"],
    Result,
    ResultIter,
    None,
]


def arg_types(method: Callable[..., Any]) -> dict[str, TypeForm[Any] | None]:
    """Returns the parameter hints of a method keyed by name in order.

    Every declared parameter is present (unannotated ones map to None) so
    the i-th entry always corresponds to the i-th positional argument.
    ``*args`` / ``**kwargs`` catch-alls are excluded.
    """
    hints = get_type_hints(method, include_extras=True)
    return {
        name: hints.get(name)
        for name, param in inspect.signature(method).parameters.items()
        if param.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }


def return_type(method: Callable[..., Any]) -> TypeForm[Any] | None:
    """Returns the resolved return hint of a method, or None if unresolvable.

    ``Annotated`` metadata stays, since it tells the ``TypeAdapter`` that
    rebuilds a value how to validate it, such as ``InstanceOf`` for a type
    pydantic has no schema for.
    """
    try:
        return get_type_hints(method, include_extras=True).get("return")
    except Exception:
        return None


def async_elem_type(hint: TypeForm[Any] | None) -> TypeForm[Any] | None:
    """Returns the element type of an async-iterable hint.

    That is, the ``T`` in ``AsyncIterator[T]``, or None for anything else.
    """
    origin = get_origin(hint)
    if isinstance(origin, type) and issubclass(origin, AsyncIterable):
        args = get_args(hint)
        return args[0] if args else None
    return None


def stream_elem_type(method: Callable[..., Any]) -> TypeForm[Any] | None:
    """Returns the element type of an async-generator method's return hint."""
    return async_elem_type(return_type(method))
