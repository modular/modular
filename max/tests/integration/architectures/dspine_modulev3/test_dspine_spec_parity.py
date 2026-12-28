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
"""DSpine spec decode must commit the plain target's greedy tokens."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import NonCallableMock, patch

import block_pair_fixtures
import numpy as np
import pytest
from block_pair_fixtures import (
    MAX_LENGTH,
    BlockPair,
)
from block_proposal_fixtures import fused_pair, raw_checkpoint
from fixture import T, V
from max import functional as F
from max import tree
from max.driver import (
    CPU,
    Accelerator,
    Buffer,
    CompletionFlag,
    DeviceSpec,
    Usage,
    bfloat16_as_uint16_to_float32,
    float32_array_to_buffer,
)
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef
from max.graph.type import Shape
from max.graph.weights import SafetensorWeights, WeightData
from max.nn.kv_cache import (
    KVCacheInputs,
    KVCacheInputsPerDevice,
    MHAKVCacheParams,
    MultiKVCacheParams,
    RecurrentLeafInputs,
    RecurrentStateInputsPerDevice,
    RecurrentStateParams,
)
from max.nn.legacy.comm import Signals
from max.nn.legacy.graph_groups import DecoderGraphInputs
from max.nn.outputs import LogitRows
from max.pipelines.architectures.qwen3_5_modulev3 import (
    Qwen3_5Config,
    Qwen3_5Decoder,
)
from max.pipelines.lib import PipelineConfig
from max.pipelines.lib.interfaces.arch_config import ModelOutputConfig
from max.pipelines.lib.module_registration import (
    _DecoderGraph,
    _signal_buffer_index,
    decoder_input_types,
    device_mesh,
)
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    _SpecDecodeModule,
)
from max.pipelines.speculative import SpeculativeConfig
from max.pipelines.speculative.spec_input_types import (
    SpecDecodeGraphInputs,
    spec_decode_input_tree,
)
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.compilation import CompiledCallable
from safetensors.torch import save_file
from test_common.simple_kv_cache import paged_kv_cache_inputs

WIDTH = 2
PROMPT_LEN = 5
STEPS = 6
# The plain run must outfeed the spec stream even if every draft accepted.
PLAIN_STEPS = STEPS * (WIDTH + 1) + WIDTH + 2
POOL_ROWS = 4


@pytest.fixture
def checkpoint(tmp_path: Path) -> SafetensorWeights:
    path = tmp_path / "draft.safetensors"
    save_file(raw_checkpoint(), path)
    return SafetensorWeights([path])


def _pair(speculative: SpeculativeConfig) -> BlockPair:
    return fused_pair(speculative)


def _host(values: np.ndarray) -> Buffer:
    return Buffer.from_numpy(np.ascontiguousarray(values))


def _row(buffer: Buffer) -> np.ndarray:
    host = buffer.to(CPU())
    if host.dtype == DType.bfloat16:
        # NumPy reads no bfloat16.
        return bfloat16_as_uint16_to_float32(host.view(DType.uint16).to_numpy())
    return np.array(host.to_numpy())


def _seeded_weights(
    module: _SpecDecodeModule, seed: int
) -> dict[str, WeightData]:
    """Seeded non-zero values for every parameter, at its declared shape."""
    rng = np.random.default_rng(seed)
    weights: dict[str, WeightData] = {}
    seen: dict[int, WeightData] = {}
    for name, param in module.parameters:
        if id(param) in seen:
            # Shared slots bind one tensor under two names; one value.
            weights[name] = seen[id(param)]
            continue
        shape = tuple(int(dim) for dim in param.shape)
        if param.dtype.is_float():
            values = rng.standard_normal(shape).astype(np.float32)
            if "norm" in name:
                # Norm scales near one keep the residual stream in range.
                values = values / np.sqrt(max(shape[-1], 1)) + 1.0
            data = float32_array_to_buffer(
                values, dtype=param.dtype, device=CPU()
            )
        else:
            ints = rng.integers(1, 7, shape)
            data = Buffer.from_numpy(ints.astype(param.dtype.to_numpy()))
        weights[name] = seen[id(param)] = WeightData(
            name=name,
            dtype=param.dtype,
            shape=Shape(shape),
            data=data,
        )
    return weights


def _state_inputs(
    params: RecurrentStateParams, device: Accelerator, batch: int
) -> RecurrentStateInputsPerDevice[Buffer, Buffer]:
    """Zero-filled state pools, one row per request, as the kernels bind.

    A cache that checkpoints in the forward also takes its checkpoint
    tables; every token is -1, so the forward writes none.
    """
    slots = params.checkpoint_slots
    leaves = [
        RecurrentLeafInputs(
            pool=Buffer.zeros(
                [POOL_ROWS, *region.row_shape], region.dtype, device=device
            ),
            live_row_ids=_host(
                np.arange(batch, dtype=np.uint32).reshape(1, batch)
            ).to(device),
            checkpoint_row_ids=_host(
                np.full((1, batch, slots), POOL_ROWS - 1, dtype=np.uint32)
            ).to(device)
            if region.writes_checkpoints
            else None,
        )
        for region in params.regions
    ]
    return RecurrentStateInputsPerDevice(
        leaves=tuple(leaves),
        checkpoint_tokens=_host(np.full((batch, slots), -1, dtype=np.int32)).to(
            device
        )
        if slots
        else None,
    )


def _attn_at(
    base: KVCacheInputsPerDevice[Buffer, Buffer],
    params: MHAKVCacheParams,
    dev: Accelerator,
    ctx: int,
    rows: int,
) -> KVCacheInputsPerDevice[Buffer, Buffer]:
    """The leaf's per-step lengths and dispatch metadata."""
    return replace(
        base,
        cache_lengths=_host(np.array([ctx], np.uint32)).to(dev),
        max_prompt_length=_host(np.array([rows], np.uint32)),
        max_cache_length=_host(np.array([ctx + rows], np.uint32)),
        attention_dispatch_metadata=params.resolve_attn_key(
            1, rows, ctx + rows
        ).pack_into_buffer(dev, ctx + rows),
    )


def test_spec_decode_commits_the_plain_greedy_tokens(
    checkpoint: SafetensorWeights,
) -> None:
    device = Accelerator()
    ref = DeviceRef.from_device(device)
    session = InferenceSession(devices=[device])
    speculative = SpeculativeConfig(
        speculative_method="dspine", num_speculative_tokens=WIDTH
    )
    pair = _pair(speculative)
    pair.config.model.device_specs[:] = [DeviceSpec.accelerator()]
    # The shared staging fixture normally constructs its mesh on the CPU.
    with patch.object(block_pair_fixtures, "CPU", return_value=device):
        module = pair.build_module(checkpoint=checkpoint)
    call = module.driver_call()
    weights = _seeded_weights(module, seed=7)
    # Every compile must land before the first device allocation, or
    # the MEF record stops before it and the GPU pays at test time.
    staged, registry = module.stage(
        *call.arguments, weights=weights, name=pair.graph_name()
    )
    artifact = session.compile_reusing_mefs(staged.graph)
    run: CompiledCallable[..., Any] = CompiledCallable(
        staged.signature,
        artifact,
        session.init(artifact, weights_registry=dict(registry)),
        registry,
    )

    # The plain side: the same target weights over the same attention pool,
    # one token a step, argmax-committed.
    pc_plain = NonCallableMock(
        spec=PipelineConfig,
        models=pair.config.models,
        model=pair.config.model,
        draft_model=pair.config.draft_model,
        speculative=None,
        runtime=pair.config.runtime,
        needs_bitmask_constraints=True,
        artifact_export=False,
    )
    plain_config = Qwen3_5Config.initialize(pc_plain, max_seq_len=MAX_LENGTH)
    plain_config.finalize(
        pair.config.model.huggingface_config,
        {},
        ModelOutputConfig(logit_row_kind=LogitRows.LAST, taps=()),
    )
    plain_kv = plain_config.kv_params
    assert isinstance(plain_kv, MultiKVCacheParams)
    with (
        F.lazy(),
        default_dtype(DType.bfloat16),
        default_device(device_mesh([device], 1)),
    ):
        plain_decoder = Qwen3_5Decoder(plain_config)
    plain_graph = _DecoderGraph(plain_decoder)
    plain_types = decoder_input_types(plain_kv, ref, logit_rows=True)
    plain_weights = {
        name.removeprefix("target."): weight
        for name, weight in weights.items()
        if name.startswith("target.")
    }
    run_plain = plain_graph.compile(
        plain_types,
        weights=plain_weights,
        name="plain_greedy_target",
        session=session,
        signal_buffer_index=_signal_buffer_index(
            plain_types, Qwen3_5Decoder.input_layout
        ),
    )

    # Negating the bridge's write weights flips every layer's write
    # delta; the same artifact serves both weight sets.
    writes = weights["draft.selected_prefix_bridge.feature_write_weights"]
    assert isinstance(writes.data, Buffer)
    other_registry = dict(registry)
    other_registry["draft.selected_prefix_bridge.feature_write_weights"] = (
        Tensor.from_dlpack(
            float32_array_to_buffer(
                -bfloat16_as_uint16_to_float32(
                    writes.data.view(DType.uint16).to_numpy()
                ),
                dtype=writes.dtype,
                device=CPU(),
            )
        )
    )
    run_other: CompiledCallable[..., Any] = CompiledCallable(
        staged.signature,
        artifact,
        session.init(artifact, weights_registry=other_registry),
        other_registry,
    )
    spec = call.driver.input_spec
    kv = call.kv_params
    target_params = kv.child("target", MultiKVCacheParams).child(
        "attn", MHAKVCacheParams
    )
    state_params = kv.child("target", MultiKVCacheParams).child(
        "state", RecurrentStateParams
    )
    draft_params = kv.child("draft", MHAKVCacheParams)
    extent = PROMPT_LEN + (STEPS + 2) * (WIDTH + 1) + T

    target_attn = paged_kv_cache_inputs(
        target_params, [extent], cache_lengths=[0]
    )
    # The draft attention queries a block, not the whole extent.
    draft_attn = replace(
        paged_kv_cache_inputs(draft_params, [extent], cache_lengths=[0]),
        attention_dispatch_metadata=draft_params.resolve_attn_key(
            1, T, extent
        ).pack_into_buffer(device, extent),
    )
    spec_state = _state_inputs(state_params, device, 1)
    signals = Signals.allocate([device])

    # Stochastic at temperature zero: the fused kernel answers greedy rows
    # with the target argmax, which is what parity needs.
    seed = _host(np.array([1], np.uint64)).to(device)
    temperature = _host(np.array([0.0], np.float32)).to(device)
    top_k = _host(np.array([1], np.int64)).to(device)
    max_k = Buffer.scalar(1, DType.int64)
    top_p = _host(np.array([1.0], np.float32)).to(device)
    min_top_p = Buffer.scalar(1.0, DType.float32)
    packed_vocab = -(-V // 32)
    flag = CompletionFlag(device)
    payload = Buffer(
        dtype=DType.int64,
        shape=(2,),
        device=device,
        usage=Usage.STAGING | Usage.UNTRACKED,
    )
    payload_view = payload.to_numpy()
    payload_view[0] = flag._unsafe_ptr
    payload_view[1] = 1
    pinned_bitmask = _host(np.full((1, WIDTH + 1, packed_vocab), -1, np.int32))
    bitmask_scratch = Buffer.zeros(
        (1, WIDTH + 1, packed_vocab), DType.int32, device=device
    )
    # The in-graph wait passes once signalled; nothing resets the flag.
    flag.signal(1)

    def spec_tree(
        tokens: Buffer,
        offsets: Buffer,
        n_logits: Buffer,
        drafts: Buffer,
        attn: KVCacheInputsPerDevice[Buffer, Buffer],
        context: int,
        state: RecurrentStateInputsPerDevice[Buffer, Buffer] | None = None,
    ) -> DecoderGraphInputs:
        target_tree: KVCacheInputs[Buffer, Buffer] = OrderedDict(
            attn=(attn,), state=(state if state is not None else spec_state,)
        )
        kv_tree: KVCacheInputs[Buffer, Buffer] = OrderedDict(
            target=target_tree, draft=(draft_attn,)
        )
        inputs = SpecDecodeGraphInputs(
            tokens=tokens,
            input_row_offsets=offsets,
            return_n_logits=n_logits,
            kv_tree=kv_tree,
            draft_tokens=drafts,
            seed=seed,
            temperature=temperature,
            top_k=top_k,
            max_k=max_k,
            top_p=top_p,
            min_top_p=min_top_p,
            host_input_row_offsets=offsets.to(CPU()),
            data_parallel_splits=_host(np.array([0, 1], np.int64)),
            batch_context_lengths=[_host(np.array([context], np.int32))],
            pinned_bitmask=pinned_bitmask,
            wait_payload=payload,
            device_bitmask_scratch=bitmask_scratch,
            signal_buffers=signals,
        )
        return spec_decode_input_tree(spec, inputs)

    plain_state = _state_inputs(
        plain_kv.child("state", RecurrentStateParams), device, 1
    )

    def plain_tree(
        tokens: Buffer,
        offsets: Buffer,
        rows: Buffer,
        attn: KVCacheInputsPerDevice[Buffer, Buffer],
    ) -> DecoderGraphInputs:
        named = DecoderGraphInputs()
        named["tokens"] = tokens
        named["input_row_offsets"] = offsets
        named["logit_rows"] = rows
        # Insertion order is the leaf order, not tree.flatten's sorted keys.
        named["kv"] = OrderedDict(attn=(attn,), state=(plain_state,))
        return named

    rng = np.random.default_rng(11)
    prompt = rng.integers(0, V, PROMPT_LEN).astype(np.int64)
    prompt_buf = _host(prompt).to(device)
    offsets_prompt = _host(np.array([0, PROMPT_LEN], np.uint32)).to(device)
    offsets_one = _host(np.array([0, 1], np.uint32)).to(device)
    one_logit = _host(np.array([1], np.int64))
    last_prompt_row = _host(np.array([PROMPT_LEN - 1], np.int32)).to(device)
    only_row = _host(np.array([0], np.int32)).to(device)
    window_logits = _host(np.array([WIDTH + 1], np.int64))

    plain_tokens: list[int] = []
    attn = _attn_at(target_attn, target_params, device, 0, PROMPT_LEN)
    (logits_buf,) = run_plain.execute_raw(
        *tree.leaves(
            plain_tree(prompt_buf, offsets_prompt, last_prompt_row, attn)
        )
    )
    plain_tokens.append(int(np.argmax(_row(logits_buf)[0])))
    ctx = PROMPT_LEN
    for _ in range(PLAIN_STEPS):
        attn = _attn_at(target_attn, target_params, device, ctx, 1)
        (logits_buf,) = run_plain.execute_raw(
            *tree.leaves(
                plain_tree(
                    _host(np.array([plain_tokens[-1]], np.int64)).to(device),
                    offsets_one,
                    only_row,
                    attn,
                )
            )
        )
        plain_tokens.append(int(np.argmax(_row(logits_buf)[0])))
        ctx += 1

    # The comparison is only meaningful on a non-constant observation.
    assert len(set(plain_tokens)) > 1

    # Spec side: prefill with no drafts, then verify the drafter's blocks.
    attn = _attn_at(target_attn, target_params, device, 0, PROMPT_LEN)
    accepted_buf, next_buf, drafts_buf = run.execute_raw(
        *tree.leaves(
            spec_tree(
                prompt_buf,
                offsets_prompt,
                one_logit,
                _host(np.zeros((1, 0), np.int64)).to(device),
                attn,
                PROMPT_LEN,
            )
        )
    )
    assert _row(drafts_buf).shape == (1, WIDTH)
    fed = [int(token) for token in _row(drafts_buf)[0]]
    prefill_drafts = list(fed)
    stream: list[int] = [int(_row(next_buf)[0])]
    last = stream[-1]
    ctx = PROMPT_LEN
    accepted_total = 0
    for _ in range(STEPS):
        attn = _attn_at(target_attn, target_params, device, ctx, 1 + WIDTH)
        accepted_buf, next_buf, drafts_buf = run.execute_raw(
            *tree.leaves(
                spec_tree(
                    _host(np.array([last], np.int64)).to(device),
                    offsets_one,
                    window_logits,
                    _host(np.array([fed], np.int64)).to(device),
                    attn,
                    ctx,
                )
            )
        )
        accepted = int(_row(accepted_buf)[0])
        accepted_total += accepted
        stream.extend(fed[:accepted])
        stream.append(int(_row(next_buf)[0]))
        last = stream[-1]
        fed = [int(token) for token in _row(drafts_buf)[0]]
        ctx += accepted + 1

    assert stream == plain_tokens[: len(stream)]
    # An always-rejected drafter keeps every assert above green, so the
    # draft path is only proven load-bearing by real acceptance.
    assert accepted_total > 0

    # Engagement: the verify accepts the fed ids in full, so the verdict
    # counts the drafts it is given.
    forced = plain_tokens[len(stream) : len(stream) + WIDTH]
    # The forced step rolls the state pool forward; snapshot it so the
    # wrong-draft step verifies against the state at ctx, not after it.
    state_at_ctx = replace(
        spec_state,
        leaves=tuple(
            replace(leaf, pool=leaf.pool.copy()) for leaf in spec_state.leaves
        ),
    )
    attn = _attn_at(target_attn, target_params, device, ctx, 1 + WIDTH)
    accepted_buf, next_buf, _ = run.execute_raw(
        *tree.leaves(
            spec_tree(
                _host(np.array([last], np.int64)).to(device),
                offsets_one,
                window_logits,
                _host(np.array([forced], np.int64)).to(device),
                attn,
                ctx,
            )
        )
    )
    assert int(_row(accepted_buf)[0]) == WIDTH
    assert int(_row(next_buf)[0]) == plain_tokens[len(stream) + WIDTH]

    # Deliberately wrong drafts must all be rejected: the verdict depends
    # on the draft ids, not on a constant or emission-only acceptance.
    wrong = [(token + 1) % V for token in forced]
    attn = _attn_at(target_attn, target_params, device, ctx, 1 + WIDTH)
    accepted_buf, _, _ = run.execute_raw(
        *tree.leaves(
            spec_tree(
                _host(np.array([last], np.int64)).to(device),
                offsets_one,
                window_logits,
                _host(np.array([wrong], np.int64)).to(device),
                attn,
                ctx,
                state=state_at_ctx,
            )
        )
    )
    assert int(_row(accepted_buf)[0]) == 0

    fresh_state = _state_inputs(state_params, device, 1)
    _, _, other_buf = run_other.execute_raw(
        *tree.leaves(
            spec_tree(
                prompt_buf,
                offsets_prompt,
                one_logit,
                _host(np.zeros((1, 0), np.int64)).to(device),
                _attn_at(target_attn, target_params, device, 0, PROMPT_LEN),
                PROMPT_LEN,
                state=fresh_state,
            )
        )
    )
    assert _row(other_buf).shape == (1, WIDTH)
    assert list(_row(other_buf)[0]) != prefill_drafts

    # The plain run must outfeed the reads above: the stream plus the
    # window the wrong-draft step re-runs at the same ctx.
    assert len(plain_tokens) > len(stream) + WIDTH
