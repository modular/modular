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

"""Provides utilities for taking nested values apart and putting them back.

Import the module as a namespace. Interior nodes are ``list``, ``tuple``,
``dict``, and any class declaring the protocol; everything else is a leaf.
``__tree_flatten__`` returns ``(children, meta)`` and ``__tree_unflatten__``
rebuilds.

.. code-block:: python

    from max import tree

    class Linear:
        def __init__(self, weight, eps=1e-5):
            self.weight, self.eps = weight, eps

        def __tree_flatten__(self):
            return {"weight": self.weight}, self.eps

        @classmethod
        def __tree_unflatten__(cls, eps, children):
            return cls(children["weight"], eps)

    model = [Linear("w0"), Linear("w1")]

    tree.paths(model, leaf=str)               # {"0.weight": "w0", "1.weight": "w1"}
    tree.map(str.upper, model, leaf=str)      # a fresh model, weights mapped
    tree.update(model, {"0.weight": "new"}, leaf=str)   # written in place
    flat, treedef = tree.flatten(model, leaf=str)
    tree.unflatten(treedef, flat)             # a rebuilt model, eps intact

Declare ``__tree_empty__(meta)`` instead of ``__tree_unflatten__`` when the node
must exist before its children, and optionally ``__tree_setattr__(key, value)``.
Every walk takes ``leaf``, saying where it stops, and ``shared``, saying whether
a value reachable by two paths is one object or two.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass as _std_dataclass
from dataclasses import field, fields, is_dataclass
from typing import Any, Protocol, TypeAlias, TypeVar, overload

from typing_extensions import dataclass_transform

__all__ = [
    "Selector",
    "Tree",
    "TreeDef",
    "as_predicate",
    "dataclass",
    "extend_path",
    "flatten",
    "flatten_one_level",
    "is_node",
    "kind",
    "kind_of",
    "leaves",
    "map",
    "node_of_kind",
    "nodes",
    "paths",
    "unflatten",
    "update",
]

_T = TypeVar("_T")
_T_co = TypeVar("_T_co", covariant=True)

#: What ``leaf`` accepts: a type, a tuple of types, or a predicate.
Selector = type | tuple[type, ...] | Callable[[Any], bool]

#: Interned at the interpreter's whim, so ``shared`` never tracks them.
_INTERNED_ATOMS = (type(None), bool, int, float, complex, str, bytes)

#: Reserves a slot while its node's children are still being built.
_BUILDING = object()

#: "Nothing was passed", which a caller's own ``None`` is not.
_MISSING = object()


def as_predicate(
    selector: Selector | None, default: Callable[[Any], bool]
) -> Callable[[Any], bool]:
    """Resolves a :obj:`Selector` into a predicate.

    Args:
        selector: A type, a tuple of types, a predicate, or ``None``.
        default: The predicate to use when ``selector`` is ``None``.

    Returns:
        A predicate over one value.
    """
    if selector is None:
        return default
    if isinstance(selector, (type, tuple)):
        types = selector
        return lambda value: isinstance(value, types)
    return selector


def extend_path(path: str, key: Any) -> str:
    """Extends a dotted path by one key.

    An empty key adds no segment, and the root takes no leading dot:

    .. code-block:: python

        from max import tree

        assert tree.extend_path("blocks.3", "bias") == "blocks.3.bias"
        assert tree.extend_path("", "blocks") == "blocks"
        assert tree.extend_path("blocks.3", "") == "blocks.3"

    Args:
        path: The path so far, or ``""`` at the root.
        key: This position's key, rendered with :func:`str`.

    Returns:
        The extended path.
    """
    if (segment := str(key)) == "":
        return path
    return f"{path}.{segment}" if path else segment


def _path_or_root(path: str) -> str:
    """Names a path in an error message; the root has no name of its own."""
    return repr(path) if path else "<root>"


def _equal(a: Any, b: Any) -> bool:
    """Returns whether ``a == b`` is ``True``.

    Returns ``False`` if the comparison raises or does not return a single
    boolean, as it does for arrays.
    """
    if a is b:
        return True
    try:
        return bool(a == b)
    except Exception:
        return False


def _place_child(node: Any, key: Any, value: Any) -> None:
    """Puts one child on a node: its own setter first, then ``setattr``."""
    if hasattr(type(node), "__tree_setattr__"):
        node.__tree_setattr__(key, value)
    elif isinstance(key, str):
        setattr(node, key, value)
    else:
        raise TypeError(
            f"cannot write child {key!r} into a {type(node).__name__}: a "
            "positional child has no attribute name, so the node must declare "
            "__tree_setattr__(key, value) to say where it goes."
        )


@overload
@dataclass_transform(field_specifiers=(field,))
def dataclass(cls: type[_T], /) -> type[_T]: ...


@overload
@dataclass_transform(field_specifiers=(field,))
def dataclass(
    cls: None = ..., /, **kwargs: Any
) -> Callable[[type[_T]], type[_T]]: ...


@dataclass_transform(field_specifiers=(field,))
def dataclass(
    cls: type[_T] | None = None, /, **kwargs: Any
) -> type[_T] | Callable[[type[_T]], type[_T]]:
    """Makes a dataclass a tree node.

    Usable bare or with :func:`dataclasses.dataclass` arguments.

    .. code-block:: python

        from max import tree

        @tree.dataclass
        class AttentionInputs:
            layer_idx: TensorValue
            freqs_cis: TensorValue
            indexer: TensorValue | None = None

        @tree.dataclass(frozen=True)
        class PLEInputs:
            conv_pool: BufferValue
            slot_idx: TensorValue

    The generated ``__tree_flatten__`` includes fields that are not ``None`` at
    flatten time, in declaration order. The generated ``__tree_unflatten__``
    restores any absent field to ``None`` -- a field is dropped only when it is
    ``None``, so a non-``None`` default is not reapplied.

    Args:
        cls: The class to decorate, or ``None`` when called with arguments.
        kwargs: Passed to :func:`dataclasses.dataclass` when ``cls`` is not
            already a dataclass.

    Returns:
        The decorated class, or a decorator when called with arguments.
    """

    def wrap(cls: type[_T]) -> type[_T]:
        if not is_dataclass(cls):
            cls = _std_dataclass(**kwargs)(cls)
        typed_cls: type[Any] = cls
        # The init fields, to fall back to None when absent at rebuild.
        init_fields = tuple(f.name for f in fields(typed_cls) if f.init)

        def __tree_flatten__(self: Any) -> tuple[dict[str, Any], None]:
            return {
                f.name: value
                for f in fields(self)
                if (value := getattr(self, f.name)) is not None
            }, None

        def __tree_unflatten__(
            cls_: type[_T], meta: None, children: Mapping[str, Any]
        ) -> _T:
            values = dict(children)
            # Flatten drops a field only when it is None, so an absent field was
            # None: restore that rather than a non-None default it never held.
            for name in init_fields:
                values.setdefault(name, None)
            return cls_(**values)

        typed_cls.__tree_flatten__ = __tree_flatten__
        typed_cls.__tree_unflatten__ = classmethod(__tree_unflatten__)
        return cls

    return wrap if cls is None else wrap(cls)


#: Node classes by the name :func:`kind` registered them under, and back.
_NODE_KINDS: dict[str, type] = {}
_KIND_NAMES: dict[type, str] = {}


def kind(name: str) -> Callable[[type[_T]], type[_T]]:
    """Names a node class, so a serialized tree structure can refer to it.

    .. code-block:: python

        @tree.kind("paged_kv")
        @tree.dataclass
        class KVCacheInputs: ...

    Args:
        name: The class's name in serialized structures, unique among
            registered classes.

    Returns:
        A decorator that registers the class and returns it.

    Raises:
        ValueError: If another class is registered under ``name``.
    """

    def register(cls: type[_T]) -> type[_T]:
        registered = _NODE_KINDS.setdefault(name, cls)
        if registered is not cls:
            raise ValueError(
                f"tree kind {name!r} already names {registered.__qualname__}"
            )
        _KIND_NAMES[cls] = name
        return cls

    return register


def kind_of(cls: type) -> str | None:
    """Returns the name :func:`kind` registered ``cls`` under, if any."""
    return _KIND_NAMES.get(cls)


def node_of_kind(name: str) -> type:
    """Returns the node class :func:`kind` registered under ``name``.

    Raises:
        KeyError: If no class is registered under ``name``.
    """
    try:
        return _NODE_KINDS[name]
    except KeyError:
        raise KeyError(
            f"no tree node class is registered as {name!r}"
        ) from None


#: By exact type: another subclass is a leaf unless it declares the protocol.
_BUILTIN_KINDS: dict[type, str] = {
    list: "list",
    tuple: "tuple",
    dict: "dict",
    OrderedDict: "dict",
    defaultdict: "dict",
}


class _Flattenable(Protocol[_T_co]):
    def __tree_flatten__(
        self,
    ) -> tuple[
        Sequence[Tree[_T_co]] | Mapping[Any, Tree[_T_co]],
        Any,
    ]: ...


class _NamedTuple(Protocol[_T_co]):
    _fields: tuple[str, ...]

    def __iter__(self) -> Iterator[_T_co]: ...


#: A nested value: a leaf, or a node whose children are trees. Nodes are
#: lists, tuples, dicts, named tuples, and classes declaring
#: ``__tree_flatten__``. Rebuilding a node calls ``__tree_unflatten__`` or,
#: when the node must exist before its children, ``__tree_empty__``.
Tree: TypeAlias = (
    _T_co
    | list["Tree[_T_co]"]
    | tuple["Tree[_T_co]", ...]
    | dict[Any, "Tree[_T_co]"]
    | OrderedDict[Any, "Tree[_T_co]"]
    | defaultdict[Any, "Tree[_T_co]"]
    | _NamedTuple["Tree[_T_co]"]
    | _Flattenable[_T_co]
)


def _node_kind(value: Any) -> str | None:
    """Returns the kind ``value`` flattens to, or ``None`` if it is not a node."""
    # On the type, so a class object stored in a tree is a value, not a node.
    if hasattr(type(value), "__tree_flatten__"):
        return "node"
    # A namedtuple rebuilds positionally, not from an iterable.
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return "namedtuple"
    return _BUILTIN_KINDS.get(type(value))


def is_node(value: Any) -> bool:
    """Returns whether ``value`` is an interior node rather than a leaf.

    Reads the type without taking ``value`` apart.

    Args:
        value: Any value.
    """
    return _node_kind(value) is not None


def flatten_one_level(
    value: Any,
) -> tuple[tuple[Any, ...], tuple[Any, ...], Any]:
    """Takes one interior node apart, one level deep.

    Args:
        value: An interior node, as :func:`is_node` judges it.

    Returns:
        ``(children, keys, meta)``; ``keys`` is empty when the children are
        positional.

    Raises:
        TypeError: If ``value`` is not an interior node, or a ``dict``'s keys
            are not mutually sortable.
    """
    kind = _node_kind(value)
    if kind == "node":
        children, meta = value.__tree_flatten__()
        if isinstance(children, Mapping):
            return tuple(children.values()), tuple(children), meta
        return tuple(children), (), meta
    if kind == "namedtuple":
        return tuple(value), tuple(value._fields), type(value)
    if kind in ("list", "tuple"):
        return tuple(value), (), None
    if kind == "dict":
        if type(value) is OrderedDict:
            # Ordered by contract, so its own order is its structure.
            keys = tuple(value)
        else:
            try:
                keys = tuple(sorted(value))
            except TypeError:
                raise TypeError(
                    "dict keys must be mutually sortable to flatten a dict, "
                    "because a tree's structure is defined by its sorted keys; "
                    f"got keys of types "
                    f"{sorted({type(k).__name__ for k in value})}."
                ) from None
        return tuple(value[key] for key in keys), keys, _mapping_meta(value)
    raise TypeError(f"{type(value).__name__} is not a tree node.")


def _mapping_meta(value: Any) -> tuple[type, tuple[Any, ...]] | None:
    """Returns what rebuilds an empty ``value``, or ``None`` for a plain dict."""
    if type(value) is dict:
        return None
    args = (value.default_factory,) if type(value) is defaultdict else ()
    return type(value), args


@_std_dataclass(frozen=True, eq=False)
class TreeDef:
    """The shape of a tree, with its leaves abstracted away.

    Equal structures rebuild each other's leaves. Hashing skips the payloads.
    """

    kind: str
    """What this position holds: ``"leaf"`` (a leaf slot), ``"static"`` (a
    value carried as-is in :attr:`meta`), ``"ref"`` (a repeat of an earlier
    value), or one of the container tags ``"list"``, ``"tuple"``,
    ``"namedtuple"``, ``"dict"`` and ``"node"``."""

    children: tuple[TreeDef, ...] = ()
    """The structure of each child, in leaf order."""

    keys: tuple[Any, ...] = ()
    """One key per child, or empty when the children are positional."""

    meta: Any = None
    """Whatever the kind needs to rebuild: the value itself for ``"static"``,
    the referenced slot number for ``"ref"``, the concrete type for
    ``"namedtuple"``, and a ``(type, metadata)`` pair for ``"node"``."""

    @property
    def num_leaves(self) -> int:
        """The number of leaf slots in this structure; a ``"ref"`` counts none."""
        if self.kind == "leaf":
            return 1
        return sum(child.num_leaves for child in self.children)

    @property
    def child_keys(self) -> tuple[Any, ...]:
        """The key of each child: :attr:`keys`, or positions if empty."""
        return self.keys or tuple(range(len(self.children)))

    @property
    def leaf_paths(self) -> tuple[str, ...]:
        """The dotted path to each leaf, in leaf order."""
        found: list[str] = []

        def walk(treedef: TreeDef, path: str) -> None:
            if treedef.kind == "leaf":
                found.append(path)
                return
            for key, child in zip(
                treedef.child_keys, treedef.children, strict=True
            ):
                walk(child, extend_path(path, key))

        walk(self, "")
        return tuple(found)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TreeDef):
            return False
        if (self.kind, self.keys) != (other.kind, other.keys):
            return False
        return _equal(self.meta, other.meta) and self.children == other.children

    def __hash__(self) -> int:
        return hash((self.kind, self.children, self.keys))

    def flatten_up_to(self, tree: Any, path: str = "") -> list[Any]:
        """Flattens ``tree`` using this structure to locate the leaves.

        The walk descends into ``tree`` wherever this structure has a
        container and stops wherever it has a leaf, returning whatever
        ``tree`` holds at that position. Use this to flatten a second tree the
        same way as a first one, without a ``leaf`` predicate that might stop
        at different positions.

        The following example flattens a tree whose leaves are containers:

        .. code-block:: python

            from max import tree

            _, treedef = tree.flatten({"a": 1, "b": [2, 3]}, leaf=int)
            other = {"a": [0], "b": [[], {}]}
            assert treedef.flatten_up_to(other) == [[0], [], {}]

        Args:
            tree: The value to flatten. It must have this structure, with
                equal values at the positions of static values.
            path: The path of ``tree``, used in error messages.

        Returns:
            The value at each leaf position, in order.

        Raises:
            ValueError: If ``tree`` does not have this structure.
        """
        where = _path_or_root(path)
        if self.kind == "leaf":
            return [tree]
        if self.kind == "static" and not _equal(self.meta, tree):
            raise ValueError(f"{where}: expected {self.meta!r}, got {tree!r}")
        if self.kind in ("ref", "static"):
            return []
        if (kind := _node_kind(tree)) != self.kind:
            raise ValueError(
                f"{where}: expected a {self.kind}, got {type(tree).__name__}"
            )
        children, keys, meta = flatten_one_level(tree)
        child_keys = keys or tuple(range(len(children)))
        # Include the class in the metadata, as ``flatten`` does.
        if kind == "node":
            meta = (type(tree), meta)
        if child_keys != self.child_keys:
            raise ValueError(
                f"{where}: expected keys {list(self.child_keys)}, got "
                f"{list(child_keys)}"
            )
        if not _equal(meta, self.meta):
            raise ValueError(f"{where}: expected {self.meta!r}, got {meta!r}")
        return [
            entry
            for key, child, grand in zip(
                child_keys, self.children, children, strict=True
            )
            for entry in child.flatten_up_to(grand, extend_path(path, key))
        ]


def _aliasable(value: Any) -> bool:
    """Returns whether ``shared=True`` tracks ``value`` by identity.

    A tracked value reached by two paths flattens to one leaf (or one node)
    plus a ``"ref"`` to it, so :func:`unflatten` rebuilds one object that both
    paths point to, as in the input.
    """
    if hasattr(type(value), "__tree_flatten__"):
        return True
    # CPython can reuse one object for equal small ints, strings and constant
    # tuples (interning, constant folding), so their identity means nothing.
    return not isinstance(value, (*_INTERNED_ATOMS, tuple))


def _cycle_error(path: str, shared_aliases: bool) -> ValueError:
    if not shared_aliases:
        return ValueError(
            f"cycle at {_path_or_root(path)}: the value contains itself, "
            "and shared=False has no way to represent a cycle. Pass "
            "shared=True to keep the cycle as a reference."
        )
    return ValueError(
        f"cycle at {_path_or_root(path)}: the cycle closes through a tuple. "
        "unflatten builds a tuple from its finished children, so no child "
        "can refer back to it. Route the cycle through a list, a dict, or a "
        "node with __tree_empty__."
    )


# Every leaf slot has this structure, so one immutable instance serves all.
_LEAF = TreeDef("leaf")


class _CyclicRefError(Exception):
    """Raised when the tree contains an unsupported cycle.

    - With ``shared=False``, every cycle is unsupported.
    - With ``shared=True``, the walk records a reference back to a container
      it is already inside (a :class:`TreeDef` of kind ``"ref"``) instead of
      walking into it again. That fails only for a tuple, because
      :func:`unflatten` builds a tuple after all its children, so a child
      cannot point back to it.

    As the error propagates up through the recursive calls, each call adds
    the key of the child it was visiting, so the walk builds a path only when
    it needs one for the message.
    """

    def __init__(self) -> None:
        super().__init__()
        # Keys from the cycle up to the root.
        self.keys: list[Any] = []


def _not_a_node(value: Any) -> bool:
    return _node_kind(value) is None


def _walk(
    tree: Any,
    leaf: Selector | None,
    shared_aliases: bool,
    build_treedef: bool,
    on_value: Callable[[Any, str], None] | None = None,
) -> tuple[list[Any], TreeDef | None]:
    """Collects ``tree``'s leaves, and its structure if ``build_treedef``.

    The one traversal behind :func:`flatten`, :func:`leaves` and
    :func:`nodes`. If given, ``on_value`` sees every value the walk reaches,
    with its path. Without it, the walk builds no paths.

    Raises:
        ValueError: If ``tree`` holds a cycle this walk cannot express.
    """
    is_leaf = None if leaf is None else as_predicate(leaf, _not_a_node)
    leaves: list[Any] = []
    # Number of slots claimed so far. Every leaf, static and node claims one,
    # and a ``"ref"`` points at its target by slot number.
    num_slots = 0
    # Maps the id of each aliasable value seen to its slot, so a repeat becomes
    # a ``"ref"``. Holding the value stops Python from reusing its id.
    first_slots: dict[int, tuple[int, Any]] = {}
    # Ids of the containers between the root and the current value. Meeting
    # one of them again means the tree has a cycle.
    ancestors: set[int] = set()
    # Path of each value from the root to the current one. The walk keeps it
    # only when ``on_value`` is given.
    path_stack: list[str] = [""]

    def claim_slot(value: Any) -> TreeDef | None:
        """Returns a ``"ref"`` for a repeat, or claims a slot for a new value."""
        nonlocal num_slots
        aliasable = _aliasable(value)
        if aliasable and (first := first_slots.get(id(value))) is not None:
            return TreeDef("ref", meta=first[0])
        if aliasable:
            first_slots[id(value)] = (num_slots, value)
        num_slots += 1
        return None

    def visit(value: Any) -> TreeDef | None:
        nonlocal num_slots
        if on_value is not None:
            on_value(value, path_stack[-1])
        if is_leaf is None:
            kind = _node_kind(value)
            value_is_leaf = kind is None
        else:
            value_is_leaf = is_leaf(value)
            kind = None if value_is_leaf else _node_kind(value)
        if kind is None and not value_is_leaf:
            # Rejected by the selector and has no children, so the structure
            # keeps it as a constant.
            num_slots += 1
            return TreeDef("static", meta=value) if build_treedef else None
        if shared_aliases and (ref := claim_slot(value)) is not None:
            return ref
        if value_is_leaf:
            leaves.append(value)
            return _LEAF
        if id(value) in ancestors:
            # With shared=False every cycle is an error. With shared=True only a
            # cycle through a tuple is, since the other containers become a ref.
            raise _CyclicRefError
        ancestors.add(id(value))
        if kind in ("list", "tuple"):
            children, keys, meta = value, (), None
        else:
            children, keys, meta = flatten_one_level(value)
        child_defs: list[TreeDef | None] = []
        try:
            if on_value is None:
                for child in children:
                    child_defs.append(visit(child))
            else:
                path = path_stack[-1]
                for index, child in enumerate(children):
                    path_stack.append(
                        extend_path(path, keys[index] if keys else index)
                    )
                    child_defs.append(visit(child))
                    path_stack.pop()
        except _CyclicRefError as e:
            e.keys.append(keys[len(child_defs)] if keys else len(child_defs))
            raise
        finally:
            ancestors.discard(id(value))
        if not build_treedef:
            return None
        assert kind is not None
        return TreeDef(
            kind,
            tuple(d for d in child_defs if d is not None),
            keys,
            (type(value), meta) if kind == "node" else meta,
        )

    try:
        return leaves, visit(tree)
    except _CyclicRefError as e:
        path = ""
        for key in reversed(e.keys):
            path = extend_path(path, key)
        raise _cycle_error(path, shared_aliases) from None
    finally:
        # ``visit`` refers to itself through its closure and holds ``leaves``.
        # Without this, that cycle keeps every leaf alive until a gc pass.
        del visit


def flatten(
    tree: Any, *, leaf: Selector | None = None, shared: bool = False
) -> tuple[list[Any], TreeDef]:
    """Splits ``tree`` into its leaves and the structure around them.

    Args:
        tree: The value to take apart.
        leaf: Where the walk stops.
        shared: Whether a value reachable by two paths is one object or two.

    Returns:
        The leaves, left to right, and the :class:`TreeDef` that rebuilds them.

    Raises:
        TypeError: If a ``dict`` in ``tree`` has keys that are not mutually
            sortable.
        ValueError: If ``tree`` holds a cycle this walk cannot express.
    """
    flat, treedef = _walk(tree, leaf, shared, build_treedef=True)
    assert treedef is not None
    return flat, treedef


def unflatten(
    treedef: TreeDef, leaves: Iterable[Any], *, exact: bool = True
) -> Any:
    """Rebuilds a tree from a structure and its leaves.

    The inverse of :func:`flatten`, always building a fresh tree.

    Args:
        treedef: The structure, as :func:`flatten` reported it.
        leaves: One value per leaf slot, left to right; with ``exact``,
            any trailing values are left unconsumed.
        exact: When ``False``, stop after the structure's leaves and leave
            trailing values (such as a shared iterator's later items) in place
            instead of raising. Too few leaves is always an error.

    Returns:
        The rebuilt tree.

    Raises:
        TypeError: If a cycle closes through a node whose class declares no
            ``__tree_empty__``.
        ValueError: If there are too few leaves for the structure (or too many
            when ``exact`` is ``True``), or if ``treedef`` did not come
            from :func:`flatten`.
    """
    remaining = iter(leaves)
    filled: list[Any] = []

    def next_leaf() -> Any:
        # A node's own StopIteration must not be mistaken for a shortfall.
        try:
            return next(remaining)
        except StopIteration:
            raise ValueError(
                f"ran out of leaves: the structure has {treedef.num_leaves} "
                "leaf slots."
            ) from None

    def resolve(slot: Any) -> Any:
        if not isinstance(slot, int) or not 0 <= slot < len(filled):
            raise ValueError(
                f"reference to slot {slot!r} points at nothing, so this "
                "structure did not come from flatten."
            )
        if (value := filled[slot]) is _BUILDING:
            raise TypeError(
                "a cycle closes through a node built by __tree_unflatten__, "
                "which needs its children first. Declare __tree_empty__(meta) "
                "on its class so the node can exist before them."
            )
        return value

    def build(treedef: TreeDef) -> Any:
        kind = treedef.kind
        if kind == "ref":
            return resolve(treedef.meta)
        if kind == "leaf":
            filled.append(value := next_leaf())
            return value
        if kind == "static":
            filled.append(treedef.meta)
            return treedef.meta

        # Claimed before the children, so a back-reference finds something.
        slot = len(filled)
        filled.append(_BUILDING)

        # These exist before their children, so a cycle through them closes.
        cls = treedef.meta[0] if kind == "node" else None
        empty = getattr(cls, "__tree_empty__", None)
        if kind in ("list", "dict") or empty is not None:
            if kind == "list":
                node: Any = []
            elif kind == "dict":
                mapping = treedef.meta
                node = {} if mapping is None else mapping[0](*mapping[1])
            else:
                assert empty is not None
                node = empty(treedef.meta[1])
            filled[slot] = node
            # On the kind, so a node subclassing list still uses the protocol.
            if kind == "list":
                node.extend(build(child) for child in treedef.children)
            else:
                for key, child in zip(
                    treedef.child_keys, treedef.children, strict=True
                ):
                    value = build(child)
                    if kind == "dict":
                        node[key] = value
                    else:
                        _place_child(node, key, value)
            return node

        built = [build(child) for child in treedef.children]
        if kind == "namedtuple":
            value = treedef.meta(*built)
        elif kind == "tuple":
            value = tuple(built)
        elif kind == "node":
            node_cls, node_meta = treedef.meta
            if (
                rebuild := getattr(node_cls, "__tree_unflatten__", None)
            ) is None:
                raise TypeError(
                    f"{node_cls.__name__} declares __tree_flatten__ but no "
                    "way to rebuild: add a classmethod __tree_unflatten__("
                    "meta, children) to build it from its children, or "
                    "__tree_empty__(meta) to create it before them."
                )
            value = rebuild(
                node_meta,
                dict(zip(treedef.keys, built, strict=True))
                if treedef.keys
                else built,
            )
        else:
            raise ValueError(f"unknown TreeDef kind: {kind!r}")
        filled[slot] = value
        return value

    try:
        result = build(treedef)
        if exact and next(remaining, _MISSING) is not _MISSING:
            raise ValueError(
                f"too many leaves: the structure has {treedef.num_leaves} "
                "leaf slots."
            )
        return result
    finally:
        # ``build`` recurses through its own closure cell, so that cell holds
        # every leaf reachable until a gc pass runs. A leaf backed by device
        # memory is far too large to wait for one, so the cycle closes here
        # and the leaves are released by reference count.
        del build


# ─── reads ──────────────────────────────────────────────────────────────────


@overload
def leaves(
    tree: Any,
    *,
    leaf: type[_T] | tuple[type[_T], ...],
    shared: bool = ...,
) -> list[_T]: ...


@overload
def leaves(
    tree: Any,
    *,
    leaf: Callable[[Any], bool] | None = ...,
    shared: bool = ...,
) -> list[Any]: ...


def leaves(
    tree: Any, *, leaf: Selector | None = None, shared: bool = False
) -> list[Any]:
    """Returns ``tree``'s leaves, left to right, dropping the structure.

    Args:
        tree: The value to read.
        leaf: Where the walk stops.
        shared: Whether an aliased value is one leaf or one per path.
    """
    return _walk(tree, leaf, shared, build_treedef=False)[0]


def paths(
    tree: Any, *, leaf: Selector | None = None, shared: bool = False
) -> dict[str, Any]:
    """Returns ``tree``'s leaves keyed by their dotted path.

    The result is what :func:`update` consumes.

    Args:
        tree: The value to read.
        leaf: Where the walk stops.
        shared: Whether an aliased value is one leaf or one per path.

    Returns:
        One entry per leaf, in leaf order.

    Raises:
        ValueError: If two leaves share a path, so it names neither.
    """
    flat, treedef = flatten(tree, leaf=leaf, shared=shared)
    leaf_paths = treedef.leaf_paths
    found = dict(zip(leaf_paths, flat, strict=True))
    if len(found) != len(leaf_paths):
        clashing = sorted(
            {path for path in leaf_paths if leaf_paths.count(path) > 1}
        )
        raise ValueError(
            f"two leaves share a path, so it names neither: {clashing}"
        )
    return found


def nodes(
    tree: Any,
    node_type: type[_T] | tuple[type[_T], ...],
    *,
    leaf: Selector | None = None,
    shared: bool = False,
) -> dict[str, _T]:
    """Returns every ``node_type`` value inside ``tree``, keyed by its path.

    The root matches at path ``""``.

    Args:
        tree: The value to walk.
        node_type: The type, or tuple of types, to report.
        leaf: Where the walk stops.
        shared: Whether a value reachable twice is reported once.

    Returns:
        ``{path: node}`` in the order the walk found them.
    """
    # Aliasable values already reported, by id. Holding the value stops
    # Python from reusing its id.
    seen: dict[int, Any] = {}
    found: dict[str, _T] = {}

    def report(value: Any, path: str) -> None:
        if not isinstance(value, node_type):
            return
        if shared and _aliasable(value):
            if id(value) in seen:
                return
            seen[id(value)] = value
        found[path] = value

    _walk(tree, leaf, shared, build_treedef=False, on_value=report)
    return found


# ─── transform ──────────────────────────────────────────────────────────────


def map(
    f: Callable[..., Any],
    tree: Any,
    *rest: Any,
    leaf: Selector | None = None,
    shared: bool = False,
) -> Any:
    """Builds a new tree with each leaf replaced by what ``f`` returns.

    With extra trees in ``rest``, ``f`` receives one leaf from each.

    Args:
        f: Applied to one leaf from ``tree`` and one from each of ``rest``.
        tree: The structure whose leaves are mapped.
        rest: More trees, each with ``tree``'s structure.
        leaf: Where the walk stops.
        shared: Whether an aliased value is one leaf or one per path. Set,
            ``f`` runs once per distinct leaf and ``rest`` must alias in the
            same places.

    Returns:
        A new tree with ``tree``'s structure, holding the mapped leaves.

    Raises:
        ValueError: If a tree in ``rest`` does not match ``tree``'s structure.
    """
    flat, treedef = flatten(tree, leaf=leaf, shared=shared)
    columns = [flat]
    for index, other in enumerate(rest):
        # Use the first tree's structure so that all trees flatten the same way.
        try:
            columns.append(treedef.flatten_up_to(other))
        except ValueError as e:
            raise ValueError(
                f"tree structure mismatch: tree argument {index + 2} does "
                f"not match the structure of tree argument 1, at {e}"
            ) from None
    mapped = [f(*row) for row in zip(*columns, strict=True)]
    return unflatten(treedef, mapped)


def update(
    tree: Any,
    state: Mapping[str, Any],
    *,
    leaf: Selector | None = None,
    shared: bool = False,
) -> Any:
    """Writes path-keyed values into ``tree``, in place.

    The counterpart of :func:`paths`, taking the same knobs. Only leaves are
    written, and an unnamed leaf is left alone.

    Args:
        tree: The tree to write into. Mutated.
        state: The values to write, keyed by dotted path as :func:`paths`
            returns them.
        leaf: Where the walk stops, and so what counts as a writable position.
        shared: Whether a value reachable by two paths is one leaf or two. Set,
            one write reaches every path to it, and the tie survives.

    Returns:
        ``tree`` itself, or a rebuilt root when the root is a ``tuple``.

    Raises:
        TypeError: If a value must be written under a positional key and its
            node declares no ``__tree_setattr__``.
        ValueError: If some entry in ``state`` names no leaf in ``tree``.
    """
    is_leaf = as_predicate(leaf, lambda value: not is_node(value))
    unwritten = dict(state)
    descending: set[int] = set()
    #: What each tied leaf was replaced by, so every path agrees.
    written: dict[int, Any] = {}

    def visit(value: Any, path: str) -> Any:
        if is_leaf(value):
            if shared and id(value) in written:
                return written[id(value)]
            # Popped, so whatever is left at the end names what never landed.
            new = unwritten.pop(path, value)
            if shared:
                written[id(value)] = new
            return new
        kind = _node_kind(value)
        if kind is None or id(value) in descending:
            # Static structure has no leaf path; a back-edge closes a cycle.
            return value
        children, keys, _ = flatten_one_level(value)
        child_keys = keys or tuple(range(len(children)))
        descending.add(id(value))
        try:
            updated = [
                visit(child, extend_path(path, key))
                for key, child in zip(child_keys, children, strict=True)
            ]
        finally:
            descending.discard(id(value))
        changed = [
            (key, new)
            for key, old, new in zip(child_keys, children, updated, strict=True)
            if new is not old
        ]
        if not changed:
            return value
        if kind == "list":
            value[:] = updated
        elif kind == "dict":
            for key, new in changed:
                value[key] = new
        elif kind in ("tuple", "namedtuple"):
            # Immutable, so the replacement goes back to the parent to place.
            return (
                type(value)(*updated)
                if kind == "namedtuple"
                else tuple(updated)
            )
        else:
            for key, new in changed:
                _place_child(value, key, new)
        return value

    try:
        result = visit(tree, "")
        if unwritten:
            raise ValueError(
                "update: no leaf at "
                f"{sorted(_path_or_root(path) for path in unwritten)}, so "
                "these values were not written. Check them against "
                "paths(tree)."
            )
        return result
    finally:
        # Same self-referencing closure as ``flatten``'s walk.
        del visit
