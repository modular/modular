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
"""Checks the mixed-step split of ragged paged MHA under the relative-logits mask.

Each case runs one mixed batch twice, with an all-zero split record (one
launch) and with the record the host fills (decode rows and prompt rows on
separate routes), and checks both against a PyTorch reference. The shapes are
one TP8 GPU of Inkling 2: 6 query heads over 1 KV head, depth 128, global
layers with a 4096-wide bias and local layers with a 1024 window and bias.
"""

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from max import tree
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType, ops
from max.nn._graph_ops import flash_attention_ragged
from max.nn.attention_mask import MHAMaskVariant
from max.nn.kv_cache import MIXED_STEP_SPLIT_SIZE, MHAKVCacheParams
from test_common.simple_kv_cache import paged_kv_cache_inputs

HEADS, KV_HEADS, HEAD_DIM, PAGE_SIZE = 6, 1, 128, 128
SCALE = 1.0 / math.sqrt(HEAD_DIM)
WINDOW = 1024


@dataclass(frozen=True)
class Case:
    # `(query tokens, cached tokens)` per request, in batch order.
    rows: list[tuple[int, int]]
    # Leading (or, if `decode_first` is false, trailing) rows that are decode.
    decode_rows: int
    decode_first: bool
    window: int
    extent: int
    sink: bool = True


def _decode_caches(count: int) -> list[int]:
    # Odd, spread contexts up to ~32k.
    return [1009 + (31991 * i) // max(count - 1, 1) | 1 for i in range(count)]


CASES = {
    "global_1_decode": Case([(1, 20011), (1031, 4093)], 1, True, -1, 4096),
    "global_64_decode": Case(
        [*[(1, c) for c in _decode_caches(64)], (4099, 0), (97, 7001)],
        64,
        True,
        -1,
        4096,
    ),
    "global_decode_last": Case(
        [(2053, 0), (131, 7001), *[(1, c) for c in _decode_caches(17)]],
        17,
        False,
        -1,
        4096,
    ),
    "global_verify_rows": Case(
        [*[(8, c) for c in _decode_caches(13)], (1031, 3001)],
        13,
        True,
        -1,
        4096,
    ),
    "global_no_sink": Case(
        [*[(1, c) for c in _decode_caches(9)], (257, 0)],
        9,
        True,
        -1,
        4096,
        sink=False,
    ),
    "local_1_decode": Case([(1, 20011), (1031, 4093)], 1, True, WINDOW, WINDOW),
    "local_64_decode": Case(
        [*[(1, c) for c in _decode_caches(64)], (4099, 0), (97, 7001)],
        64,
        True,
        WINDOW,
        WINDOW,
    ),
    "local_decode_last": Case(
        [(2053, 0), (131, 7001), *[(1, c) for c in _decode_caches(17)]],
        17,
        False,
        WINDOW,
        WINDOW,
    ),
    "local_verify_rows": Case(
        [*[(8, c) for c in _decode_caches(13)], (1031, 3001)],
        13,
        True,
        WINDOW,
        WINDOW,
    ),
    "local_no_sink": Case(
        [*[(1, c) for c in _decode_caches(9)], (257, 0)],
        9,
        True,
        WINDOW,
        WINDOW,
        sink=False,
    ),
}


def _kv_params() -> MHAKVCacheParams:
    return MHAKVCacheParams(
        dtype=DType.bfloat16,
        n_kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        num_layers=1,
        page_size=PAGE_SIZE,
        devices=[DeviceRef.GPU()],
    )


def _build(window: int, sink: bool) -> Graph:
    kv_params = _kv_params()
    sink_types = (
        [TensorType(DType.bfloat16, ["tokens", HEADS], DeviceRef.GPU())]
        if sink
        else []
    )
    with Graph(
        "relative_logits_mixed_split",
        input_types=[
            TensorType(
                DType.bfloat16, ["tokens", HEADS, HEAD_DIM], DeviceRef.GPU()
            ),
            TensorType(DType.uint32, ["batch_plus_1"], DeviceRef.GPU()),
            TensorType(
                DType.bfloat16, ["tokens", HEADS, "extent"], DeviceRef.GPU()
            ),
            *sink_types,
            *kv_params.flattened_kv_inputs(),
        ],
    ) as g:
        q, offsets, bias = (x.tensor for x in g.inputs[:3])
        token_sink = g.inputs[3].tensor if sink else None
        kv_collection = kv_params.unflatten_kv_inputs(
            iter(g.inputs[3 + len(sink_types) :])
        )[0]
        out = flash_attention_ragged(
            kv_params,
            input=q,
            input_row_offsets=offsets,
            kv_collection=kv_collection,
            layer_idx=ops.constant(0, DType.uint32, DeviceRef.CPU()),
            mask_variant=(
                MHAMaskVariant.SLIDING_WINDOW_CAUSAL_MASK
                if window > 0
                else MHAMaskVariant.CAUSAL_MASK
            ),
            scale=SCALE,
            local_window_size=window,
            rel_logits=bias,
            token_sink=token_sink,
        )
        g.output(out.cast(DType.float32))
    return g


@pytest.fixture(scope="module")
def models() -> dict[tuple[int, bool], Model]:
    session = InferenceSession(devices=[Accelerator()])
    keys = sorted({(c.window, c.sink) for c in CASES.values()})
    return {key: session.load(_build(*key)) for key in keys}


def _split_record(case: Case) -> np.ndarray:
    """The host's record for `case`, in the layout of `read_mixed_split`."""
    n = len(case.rows)
    widths = [q for q, _ in case.rows]
    valid = [q + c for q, c in case.rows]
    head_rows = case.decode_rows if case.decode_first else n - case.decode_rows
    head, tail = slice(0, head_rows), slice(head_rows, n)
    prefill = tail if case.decode_first else head
    return np.array(
        [
            head_rows,
            sum(widths[head]),
            max(widths[head]),
            max(valid[head]),
            max(widths[tail]),
            max(valid[tail]),
            sum(valid[prefill]),
        ],
        np.uint32,
    )


def _reference(
    q: torch.Tensor,
    blocks: torch.Tensor,
    bias: torch.Tensor,
    sink: torch.Tensor | None,
    case: Case,
) -> torch.Tensor:
    group = HEADS // KV_HEADS
    out = torch.empty_like(q)
    offset, page = 0, 0
    for width, cache_len in case.rows:
        length = cache_len + width
        pages = -(-length // PAGE_SIZE)
        flat = blocks[page : page + pages, :, 0].transpose(0, 1)
        flat = flat.reshape(2, pages * PAGE_SIZE, KV_HEADS, HEAD_DIM)
        kr = flat[0, :length].float().repeat_interleave(group, dim=1)
        vr = flat[1, :length].float().repeat_interleave(group, dim=1)
        page += pages
        rows = slice(offset, offset + width)
        offset += width
        qr = q[rows]
        scores = torch.einsum("phd,lhd->hpl", qr, kr) * SCALE
        q_pos = cache_len + torch.arange(width, device=q.device)[:, None]
        k_pos = torch.arange(length, device=q.device)[None, :]
        dist = q_pos - k_pos
        visible = dist >= 0
        if case.window > 0:
            visible &= dist < case.window
        in_extent = visible & (dist < case.extent)
        gathered = torch.gather(
            bias[rows].permute(1, 0, 2),
            2,
            dist.clamp(0, case.extent - 1)[None].expand(HEADS, -1, -1),
        )
        scores = scores + torch.where(in_extent, gathered, 0.0)
        scores = scores.masked_fill(~visible, -math.inf)
        if sink is not None:
            column = sink[rows].permute(1, 0)[:, :, None]
            probs = torch.cat([scores, column], dim=-1).softmax(-1)[..., :-1]
        else:
            probs = scores.softmax(-1)
        out[rows] = torch.einsum("hpl,lhd->phd", probs, vr)
    return out


@pytest.mark.parametrize("name", list(CASES))
def test_split_matches_one_launch(
    models: dict[tuple[int, bool], Model], name: str
) -> None:
    case = CASES[name]
    torch.manual_seed(0)
    prompt_lens = [q for q, _ in case.rows]
    cache_lengths = [c for _, c in case.rows]
    kv_inputs = paged_kv_cache_inputs(
        _kv_params(), prompt_lens, cache_lengths=cache_lengths
    )
    blocks = torch.randn(
        *kv_inputs.kv_blocks.shape, dtype=torch.bfloat16, device="cuda"
    )
    kv_inputs = dataclasses.replace(
        kv_inputs, kv_blocks=Buffer.from_dlpack(blocks)
    )
    split_inputs = dataclasses.replace(
        kv_inputs,
        mixed_step_split=Buffer.from_numpy(_split_record(case)),
    )
    assert len(_split_record(case)) == MIXED_STEP_SPLIT_SIZE

    offsets = np.cumsum([0, *prompt_lens]).tolist()
    tokens = offsets[-1]
    q = torch.randn(tokens, HEADS, HEAD_DIM, dtype=torch.bfloat16)
    bias = torch.randn(tokens, HEADS, case.extent, dtype=torch.bfloat16)
    sink = torch.randn(tokens, HEADS, dtype=torch.bfloat16)

    def run(inputs: object) -> np.ndarray:
        args = [
            Buffer.from_dlpack(q).to(Accelerator()),
            Buffer.from_numpy(np.array(offsets, np.uint32)).to(Accelerator()),
            Buffer.from_dlpack(bias).to(Accelerator()),
        ]
        if case.sink:
            args.append(Buffer.from_dlpack(sink).to(Accelerator()))
        out = models[(case.window, case.sink)].execute(
            *args, *tree.leaves(inputs)
        )[0]
        assert isinstance(out, Buffer)
        return out.to(CPU()).to_numpy()

    one_launch = run(kv_inputs)
    split = run(split_inputs)

    expected = (
        _reference(
            q.cuda().float(),
            blocks,
            bias.cuda().float(),
            sink.cuda().float() if case.sink else None,
            case,
        )
        .cpu()
        .numpy()
    )
    np.testing.assert_allclose(one_launch, expected, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(split, expected, rtol=2e-2, atol=2e-2)
    # Control: the record changed the route, so the bits move.
    assert not np.array_equal(split, one_launch), "the split did not run"
