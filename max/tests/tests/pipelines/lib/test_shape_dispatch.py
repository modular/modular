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
"""Tests for max.pipelines.lib.shape_dispatch."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence

import numpy as np
import pytest
from max.driver import CPU
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import (
    DeviceRef,
    Graph,
    StaticDim,
    SymbolicDim,
    TensorType,
    TensorValue,
    Weight,
    ops,
)
from max.pipelines.lib.shape_dispatch import (
    REFUSAL_MESSAGE,
    RaggedPadding,
    ShapeVariant,
    StepLimits,
    dispatch_dim_names,
    dispatch_input_types,
    dispatch_shapes,
    pin_static_dims,
    trace_shape_dispatch,
    varying_inputs,
)

_CPU = DeviceRef.CPU()
_SCALE = TensorType(DType.float32, [], device=_CPU)


def _rows(n: int, dtype: DType = DType.float32) -> TensorType:
    return TensorType(dtype, [n, 4], device=_CPU)


def _column_sums() -> Callable[..., TensorValue]:
    # Each variant declares its own weight, as each traces its own copy of a
    # model; the graph binds both by name.
    weight = Weight("weight", DType.float32, [4], _CPU)

    def forward(rows: TensorValue, scale: TensorValue) -> TensorValue:
        return ops.sum(rows, axis=0) * weight * scale

    return forward


def _variant(n: int, traced: list[int] | None = None) -> ShapeVariant:
    @contextlib.contextmanager
    def record() -> Iterator[None]:
        if traced is not None:
            traced.append(n)
        yield

    return ShapeVariant(
        input_types=[_rows(n), _SCALE],
        forward=_column_sums(),
        context=record,
    )


def test_dispatch_joins_inputs_and_runs_each_variant_in_a_branch() -> None:
    traced: list[int] = []

    graph = trace_shape_dispatch(
        "dispatch", [_variant(n, traced) for n in (2, 8, 32)]
    )

    rows, scale = (value.type for value in graph.inputs)
    assert isinstance(rows, TensorType)
    assert not isinstance(rows.shape[0], StaticDim)
    assert rows.shape[1] == StaticDim(4)
    assert scale == _SCALE
    assert graph.output_types == [TensorType(DType.float32, [1, 4], _CPU)]
    assert traced == [2, 8, 32]
    # One mo.if per variant but the last, which runs in the final else.
    assert str(graph._mlir_op).count("mo.if") == 2


def test_dispatch_rejects_variants_that_differ_in_dtype() -> None:
    variants = [
        _variant(2),
        ShapeVariant([_rows(8, DType.float16), _SCALE], _column_sums()),
    ]

    with pytest.raises(ValueError, match="more than its static dims"):
        trace_shape_dispatch("dispatch", variants)


def test_dispatch_rejects_variants_with_the_same_shapes() -> None:
    with pytest.raises(ValueError, match="same input shapes"):
        trace_shape_dispatch(
            "dispatch", [_variant(2), _variant(8), _variant(2)]
        )


def test_dispatch_rejects_variants_with_different_output_structures() -> None:
    def keyed(n: int, keys: tuple[str, str]) -> ShapeVariant:
        column_sums = _column_sums()

        def forward(
            rows: TensorValue, scale: TensorValue
        ) -> dict[str, TensorValue]:
            sums = column_sums(rows, scale)
            return {keys[0]: sums, keys[1]: sums}

        return ShapeVariant([_rows(n), _SCALE], forward)

    # The outputs have the same types, so only their keys tell them apart.
    variants = [keyed(2, ("hidden", "logits")), keyed(8, ("logits", "next"))]

    with pytest.raises(ValueError, match="different structure"):
        trace_shape_dispatch("dispatch", variants)


def test_dispatch_rejects_a_varying_dim_that_is_not_static() -> None:
    symbolic = TensorType(DType.float32, ["rows", 4], device=_CPU)
    variants = [
        _variant(2),
        ShapeVariant([symbolic, _SCALE], _column_sums()),
    ]

    with pytest.raises(ValueError, match="not static"):
        trace_shape_dispatch("dispatch", variants)


_SYMBOLIC_ROWS = TensorType(DType.float32, ["rows", 4], device=_CPU)


def _scaled_rows(n: int | str) -> ShapeVariant:
    def forward(rows: TensorValue, scale: TensorValue) -> TensorValue:
        return rows * scale

    rows = _SYMBOLIC_ROWS if isinstance(n, str) else _rows(n)
    return ShapeVariant(input_types=[rows, _SCALE], forward=forward)


def test_fallback_takes_its_inputs_and_gives_its_output_types() -> None:
    graph = trace_shape_dispatch(
        "fallback",
        [_scaled_rows(2), _scaled_rows(8)],
        fallback=_scaled_rows("rows"),
    )

    assert [value.type for value in graph.inputs] == [_SYMBOLIC_ROWS, _SCALE]
    assert graph.output_types == [_SYMBOLIC_ROWS]
    # One `mo.if` per variant, and the last else runs the fallback.
    assert str(graph._mlir_op).count("mo.if") == 2


def test_fallback_rejects_variants_that_do_not_pin_its_dims() -> None:
    fallback = _scaled_rows("rows")
    unpinned = ShapeVariant(
        [TensorType(DType.float32, [2, 8], device=_CPU), _SCALE],
        fallback.forward,
    )

    with pytest.raises(ValueError, match="pin no symbolic dim"):
        trace_shape_dispatch("fallback", [fallback], fallback=fallback)
    with pytest.raises(ValueError, match="does not pin"):
        trace_shape_dispatch("fallback", [unpinned], fallback=fallback)
    with pytest.raises(ValueError, match="pass only one"):
        trace_shape_dispatch(
            "fallback", [_scaled_rows(2)], padding=_PADDING, fallback=fallback
        )


def test_fallback_runs_the_steps_that_match_no_variant_on_cpu() -> None:
    def doubled(rows: TensorValue, scale: TensorValue) -> TensorValue:
        return rows * scale * 2

    graph = trace_shape_dispatch(
        "fallback_run",
        [ShapeVariant([_rows(2), _SCALE], doubled)],
        fallback=_scaled_rows("rows"),
    )
    model = InferenceSession(devices=[CPU()]).load(graph)

    def run(rows: int) -> np.ndarray:
        x = np.ones((rows, 4), np.float32)
        (out,) = model.execute(x, np.array(3.0, np.float32))
        return out.to_numpy()

    np.testing.assert_array_equal(run(2), np.full((2, 4), 6.0))
    np.testing.assert_array_equal(run(3), np.full((3, 4), 3.0))


def _ragged_variant(rows: int, tokens: int) -> ShapeVariant:
    def forward(
        x: TensorValue, offsets: TensorValue, lengths: TensorValue
    ) -> TensorValue:
        ends = ops.cast(offsets[1:], DType.float32)
        doubled = ops.cast(lengths, DType.float32) * 2
        # Adding the variant's tokens shows which variant ran.
        return (
            ops.reshape(ends + doubled + tokens, [rows, 1])
            + ops.sum(ops.sum(x), axis=0) * 0
        )

    return ShapeVariant(
        input_types=[
            TensorType(DType.float32, [tokens, 4], device=_CPU),
            TensorType(DType.uint32, [rows + 1], device=_CPU),
            TensorType(DType.uint32, [rows], device=_CPU),
        ],
        forward=forward,
    )


_RAGGED = [_ragged_variant(1, 1), _ragged_variant(4, 4), _ragged_variant(1, 8)]
_PADDING = RaggedPadding(tokens=0, row_offsets=1, fills={2: 1})


def test_padding_takes_unpadded_steps_and_declares_its_limits() -> None:
    graph = trace_shape_dispatch("ragged", _RAGGED, padding=_PADDING)

    x, offsets, lengths = (value.type for value in graph.inputs)
    for t in (x, offsets, lengths):
        assert isinstance(t, TensorType)
        assert not isinstance(t.shape[0], StaticDim)
        assert t.device == _CPU
    assert _PADDING.limits(_RAGGED) == StepLimits(8, {1: 4})
    # One mo.if per variant, and the last else refuses the step.
    assert str(graph._mlir_op).count("mo.if") == 3


def _runner(
    graph: Graph,
) -> Callable[[Sequence[int]], list[np.ndarray]]:
    """Returns a function that runs one step, given its tokens per row."""
    model = InferenceSession(devices=[CPU()]).load(graph)

    def run(row_tokens: Sequence[int]) -> list[np.ndarray]:
        tokens = sum(row_tokens)
        x = np.arange(1, tokens * 4 + 1, dtype=np.float32).reshape(tokens, 4)
        offsets = np.cumsum([0, *row_tokens], dtype=np.uint32)
        lengths = np.arange(5, 5 + 2 * len(row_tokens), 2, dtype=np.uint32)
        return [out.to_numpy() for out in model.execute(x, offsets, lengths)]

    return run


def test_padding_pads_trims_and_refuses_on_cpu() -> None:
    graph = trace_shape_dispatch("ragged_run", _RAGGED, padding=_PADDING)
    model = InferenceSession(devices=[CPU()]).load(graph)

    def run(tokens: int, ends: list[int]) -> np.ndarray:
        x = np.ones((tokens, 4), np.float32)
        offsets = np.array([0, *ends], np.uint32)
        lengths = np.arange(1, len(ends) + 1, dtype=np.uint32)
        (out,) = model.execute(x, offsets, lengths)
        return out.to_numpy()

    # Decode of 2 rows pads to the 4-row variant; a 3-token prompt pads to
    # the 8-token one. Pad rows never reach the output.
    np.testing.assert_array_equal(run(2, [1, 2]), [[7.0], [10.0]])
    np.testing.assert_array_equal(run(3, [3]), [[13.0]])
    np.testing.assert_array_equal(run(1, [1]), [[4.0]])
    with pytest.raises(Exception, match=REFUSAL_MESSAGE):
        run(9, [9])


def test_padding_refuses_offsets_that_are_not_canonical() -> None:
    graph = trace_shape_dispatch("offsets", _RAGGED, padding=_PADDING)
    model = InferenceSession(devices=[CPU()]).load(graph)

    def run(tokens: int, offsets: list[int]) -> np.ndarray:
        x = np.ones((tokens, 4), np.float32)
        lengths = np.ones(len(offsets) - 1, np.uint32)
        (out,) = model.execute(x, np.array(offsets, np.uint32), lengths)
        return out.to_numpy()

    # Each of these steps runs with canonical offsets.
    for tokens, offsets in ((2, [3, 4, 5]), (3, [1, 4]), (3, [0, 2])):
        with pytest.raises(Exception, match=REFUSAL_MESSAGE):
            run(tokens, offsets)
    np.testing.assert_array_equal(run(2, [0, 1, 2]), [[7.0], [8.0]])
    np.testing.assert_array_equal(run(3, [0, 3]), [[13.0]])


def test_padding_order_of_variants_does_not_matter() -> None:
    graph = Graph(
        "direct",
        lambda *inputs: dispatch_shapes(inputs, _RAGGED[::-1], _PADDING),
        input_types=dispatch_input_types(_RAGGED[::-1], _PADDING),
    )
    run = _runner(graph)

    # The 1-token row would also fit the 8-token variant, tried first here.
    np.testing.assert_array_equal(run([1])[0], [[12.0]])
    np.testing.assert_array_equal(run([1, 1])[0], [[15.0], [20.0]])
    assert varying_inputs(_RAGGED) == [(0, 0), (1, 0), (2, 0)]


def test_padding_limits_match_what_the_graph_runs() -> None:
    limits = _PADDING.limits(_RAGGED)
    run = _runner(trace_shape_dispatch("limits", _RAGGED, padding=_PADDING))

    steps = [[1], [8], [9], [], [0], [1, 1], [1] * 4, [1] * 5, [2, 2], [3, 3]]
    steps += [[2, 0], [0, 2], [1, 2, 1]]
    for row_tokens in steps:
        if limits.accepts(row_tokens):
            assert len(run(row_tokens)[0]) == len(row_tokens), row_tokens
        else:
            with pytest.raises(Exception, match=REFUSAL_MESSAGE):
                run(row_tokens)


def _probe_variant(rows: int, tokens: int) -> ShapeVariant:
    def forward(
        x: TensorValue, offsets: TensorValue, lengths: TensorValue
    ) -> tuple[TensorValue, ...]:
        doubled = ops.cast(lengths, DType.float32) * 2
        cube = ops.broadcast_to(
            ops.reshape(doubled, [rows, 1, 1]), [rows, 2, 2]
        )
        pairs = ops.reshape(
            ops.broadcast_to(ops.reshape(doubled, [rows, 1, 1]), [rows, 2, 3]),
            [rows * 2, 3],
        )
        return doubled, cube, pairs, offsets, lengths, x

    return ShapeVariant(
        input_types=[
            TensorType(DType.float32, [tokens, 4], device=_CPU),
            TensorType(DType.uint32, [rows + 1], device=_CPU),
            TensorType(DType.uint32, [rows], device=_CPU),
        ],
        forward=forward,
    )


_PROBE_PADDING = RaggedPadding(
    tokens=0, row_offsets=1, fills={2: 9}, trim_outputs={0: 1, 1: 1, 2: 2}
)


def test_padding_pad_rows_and_trims_on_one_variant() -> None:
    graph = trace_shape_dispatch(
        "probe", [_probe_variant(4, 8)], padding=_PROBE_PADDING
    )
    run = _runner(graph)

    doubled, cube, pairs, offsets, lengths, x = run([2, 2])
    np.testing.assert_array_equal(doubled, [10.0, 14.0])
    np.testing.assert_array_equal(
        cube, np.full((2, 2, 2), [[[10.0]], [[14.0]]])
    )
    np.testing.assert_array_equal(
        pairs, np.full((4, 3), [[10.0], [10.0], [14.0], [14.0]])
    )
    # The untrimmed outputs show the pad rows: offsets continue at 2 tokens
    # per row, lengths take their fill, and tokens are zero.
    np.testing.assert_array_equal(offsets, [0, 2, 4, 6, 8])
    np.testing.assert_array_equal(lengths, [5, 7, 9, 9])
    np.testing.assert_array_equal(x[:4], np.arange(1, 17).reshape(4, 4))
    np.testing.assert_array_equal(x[4:], 0)

    # Equal totals that are ragged or mixed, and an empty step.
    for row_tokens in ([1, 3], [4], [3, 1], []):
        with pytest.raises(Exception, match=REFUSAL_MESSAGE):
            run(row_tokens)
    # A refusal leaves the model usable.
    np.testing.assert_array_equal(run([2])[0], [10.0])


def test_padding_rejects_variants_it_cannot_pad() -> None:
    def wrong_trim() -> None:
        trace_shape_dispatch(
            "trim",
            [_probe_variant(4, 8)],
            padding=RaggedPadding(tokens=0, row_offsets=1, trim_outputs={2: 1}),
        )

    with pytest.raises(ValueError, match="first axis of 4, 1 per row"):
        wrong_trim()
    with pytest.raises(ValueError, match="multiple of its rows"):
        trace_shape_dispatch(
            "ragged", [_ragged_variant(2, 3)], padding=_PADDING
        )
    with pytest.raises(ValueError, match="does not pad"):
        trace_shape_dispatch(
            "unpadded",
            [_ragged_variant(1, 1), _ragged_variant(4, 4)],
            padding=RaggedPadding(tokens=0, row_offsets=1),
        )


def test_pin_static_dims_pins_only_named_symbolic_dims() -> None:
    """A pin replaces the named symbolic dims and refuses a name no input
    declares, so a variant cannot silently miss its input."""
    inputs = {
        "tokens": TensorType(DType.int64, ["total_seq_len"], device=_CPU),
        "row_offsets": TensorType(
            DType.uint32, ["input_row_offsets_len", 1], device=_CPU
        ),
    }
    pinned = pin_static_dims(
        inputs, {"total_seq_len": 4, "input_row_offsets_len": 5}
    )
    assert pinned["tokens"].shape == [StaticDim(4)]
    assert pinned["row_offsets"].shape == [StaticDim(5), StaticDim(1)]
    with pytest.raises(ValueError, match="no input declares"):
        pin_static_dims(inputs, {"total_seq_len": 4, "absent": 1})


def test_pin_static_dims_pins_every_input_that_declares_a_dim() -> None:
    """A dim several inputs share, such as a KV cache's page count on two
    lookup tables, is pinned on every one of them."""
    table = TensorType(DType.uint32, ["batch", "pages"], device=_CPU)
    lengths = TensorType(DType.uint32, ["batch"], device=_CPU)
    pinned = pin_static_dims([table, table, lengths], {"batch": 4, "pages": 8})
    assert [t.shape for t in pinned] == [
        [StaticDim(4), StaticDim(8)],
        [StaticDim(4), StaticDim(8)],
        [StaticDim(4)],
    ]


def _drafts_variant(rows: int, tokens: int, width: int) -> ShapeVariant:
    def forward(
        x: TensorValue,
        offsets: TensorValue,
        host_offsets: TensorValue,
        drafts: TensorValue,
    ) -> tuple[TensorValue, ...]:
        kept = ops.reshape(ops.sum(ops.sum(x), axis=0), []) * 0
        if width:
            values = ops.cast(drafts, DType.float32)
            per_row = ops.reshape(ops.sum(values, axis=1), [rows])
            total = ops.sum(ops.reshape(values, [rows * width]), axis=0)
        else:
            per_row = ops.broadcast_to(
                ops.constant(-1.0, DType.float32, device=_CPU), [rows]
            )
            total = ops.constant(
                np.array([-1.0], np.float32), DType.float32, _CPU
            )
        ends = ops.cast(
            ops.concat([offsets[-1:], host_offsets[-1:]], axis=0),
            DType.float32,
        )
        return per_row + kept, total, ends

    return ShapeVariant(
        input_types=[
            TensorType(DType.float32, [tokens, 4], device=_CPU),
            TensorType(DType.uint32, [rows + 1], device=_CPU),
            TensorType(DType.uint32, [rows + 1], device=_CPU),
            TensorType(DType.int64, [rows, width], device=_CPU),
        ],
        forward=forward,
    )


_DRAFTS = [_drafts_variant(1, 8, 0), _drafts_variant(4, 4, 2)]
_DRAFTS_PADDING = RaggedPadding(
    tokens=0,
    row_offsets=1,
    row_offsets_copies=(2,),
    fills={3: 42},
    trim_outputs={0: 1},
)


def _drafts_runner(
    graph: Graph,
) -> Callable[[Sequence[int], int], list[np.ndarray]]:
    """Returns a function that runs one step, given its tokens per row and
    its draft width."""
    model = InferenceSession(devices=[CPU()]).load(graph)

    def run(row_tokens: Sequence[int], width: int) -> list[np.ndarray]:
        tokens = sum(row_tokens)
        offsets = np.cumsum([0, *row_tokens], dtype=np.uint32)
        drafts = np.arange(
            1, len(row_tokens) * width + 1, dtype=np.int64
        ).reshape(len(row_tokens), width)
        outs = model.execute(
            np.ones((tokens, 4), np.float32), offsets, offsets, drafts
        )
        return [out.to_numpy() for out in outs]

    return run


def test_padding_matches_a_varying_later_axis_exactly() -> None:
    run = _drafts_runner(
        trace_shape_dispatch("drafts", _DRAFTS, padding=_DRAFTS_PADDING)
    )

    # Two verify rows of two drafts pad to four rows: the pad rows' drafts
    # take the fill, and both offset inputs continue at one token per row.
    per_row, total, ends = run([1, 1], 2)
    np.testing.assert_array_equal(per_row, [3.0, 7.0])
    np.testing.assert_array_equal(total, [1 + 2 + 3 + 4 + 4 * 42])
    np.testing.assert_array_equal(ends, [4.0, 4.0])
    # A one-token row with no drafts is a context step, not a verify one.
    np.testing.assert_array_equal(run([1], 0)[0], [-1.0])
    np.testing.assert_array_equal(run([5], 0)[2], [5.0, 5.0])
    # No variant takes one draft per row, or drafts on a prompt row.
    for row_tokens, width in (([1, 1], 1), ([5], 2), ([1], 3)):
        with pytest.raises(Exception, match=REFUSAL_MESSAGE):
            run(row_tokens, width)


def test_padding_limits_per_draft_width_match_what_the_graph_runs() -> None:
    run = _drafts_runner(
        trace_shape_dispatch("limits", _DRAFTS, padding=_DRAFTS_PADDING)
    )

    steps = [[1], [5], [8], [9], [1, 1], [1] * 4, [1] * 5, [2, 2]]
    for width in (0, 1, 2):
        limits = _DRAFTS_PADDING.limits(
            [v for v, w in zip(_DRAFTS, (0, 2), strict=True) if w == width]
        )
        for row_tokens in steps:
            if limits.accepts(row_tokens):
                outs = run(row_tokens, width)
                assert len(outs[0]) == len(row_tokens), (row_tokens, width)
            else:
                with pytest.raises(Exception, match=REFUSAL_MESSAGE):
                    run(row_tokens, width)


def test_padding_still_refuses_an_unpadded_first_axis() -> None:
    with pytest.raises(ValueError, match="first dims the padding does not"):
        trace_shape_dispatch(
            "unpadded",
            _DRAFTS,
            padding=RaggedPadding(tokens=0, row_offsets=1, fills={3: 42}),
        )


def test_dispatch_dims_name_the_dims_they_were_pinned_from() -> None:
    symbolic = [
        TensorType(DType.float32, ["total_seq_len", 4], device=_CPU),
        TensorType(DType.uint32, ["row_offsets_len"], device=_CPU),
        TensorType(DType.uint32, ["row_offsets_len"], device=_CPU),
        TensorType(DType.int64, ["batch_size", "num_steps"], device=_CPU),
    ]

    names = dispatch_dim_names(_DRAFTS, _DRAFTS_PADDING, symbolic)

    graph_dims = {
        dim.name
        for t in dispatch_input_types(_DRAFTS, _DRAFTS_PADDING)
        if isinstance(t, TensorType)
        for dim in t.shape
        if isinstance(dim, SymbolicDim)
    }
    assert set(names) == graph_dims
    assert names == {
        "shape_dispatch_0_0": "total_seq_len",
        "shape_dispatch_1_0": "row_offsets_len",
        "shape_dispatch_2_0": "row_offsets_len",
        "shape_dispatch_3_0": "batch_size",
        "shape_dispatch_3_1": "num_steps",
    }
