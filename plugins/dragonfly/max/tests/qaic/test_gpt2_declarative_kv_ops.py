# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Runs the GPT-2 serving model on one Dragonfly device with the built-in and the
declarative RoPE store and attention, under the default graph blob cap.

Greedy-decodes GPT-2 small from its fp16 checkpoint through the paged KV
cache, the way the serving pipeline runs it, and checks the tokens against the
torch fp16 reference ``test_gpt2.py`` checks its own model against. The KV
cache's host-resident inputs stay on the host, as the serving pipeline passes
them; the declarative ops don't take them.
"""

from __future__ import annotations

import os
import struct
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from gpt2.model import GPT2
from gpt2.model_config import GPT2Config
from max import functional as F
from max import tree
from max.driver import CPU, Accelerator, Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, TensorType
from max.nn.kv_cache import (
    MIXED_STEP_SPLIT_SIZE,
    PACKED_PAGE_STRIDE,
    KVCacheInputsPerDevice,
    MHAKVCacheParams,
)
from max.pipelines.lib import ModuleV3Outputs
from max.pipelines.lib.interfaces.batch_processor import (
    modulev3_ragged_kv_symbolic_inputs,
)
from max.tensor import default_dtype

# The fp16 export of the HuggingFace `gpt2` checkpoint that `test_gpt2.py`
# loads, in the layout its `_load_bin_weights` documents.
_GPT2_BIN_PATH = Path(os.environ["GPT2_BIN_PATH"])

# "The capital of France is", and its greedy fp16 completion from the torch
# reference: `_PROMPT_TOKENS` and `_EXPECTED_GREEDY_FP16` in `test_gpt2.py`.
_PROMPT_TOKENS = [464, 3139, 286, 4881, 318]
_EXPECTED_GREEDY_FP16 = [
    262, 3139, 286, 262, 4141, 2066, 11, 290, 262, 3139,
    286, 262, 4141, 2066, 318, 262, 3139, 286, 262, 4141,
]  # fmt: skip

# `_FA_PAGED_MAX_BATCH` x `_FA_PAGED_MAX_LUT_PAGES_PER_SEQ` in
# `attention/_mha_per_tile.mojo`: the most entries the attention bodies' VTCM
# page-table copy holds, the batch x table width product the paged table
# check bounds.
_MAX_LUT_ENTRIES = 32 * 1024


def _load_state_dict(
    path: Path, declarative_kv_ops: bool
) -> tuple[dict[str, np.ndarray], GPT2Config]:
    """Reads the fp16 export into the serving model's weight names, with the
    Conv1D weights transposed to `[out, in]`, and returns it with the matching
    config on one Dragonfly device."""
    with open(path, "rb") as f:
        n_embd, n_layer, n_head, vocab_size, n_positions = struct.unpack(
            "iiiii", f.read(20)
        )

        def read(*shape: int) -> np.ndarray:
            count = int(np.prod(shape))
            return (
                np.frombuffer(f.read(count * 2), dtype=np.float16)
                .reshape(shape)
                .copy()
            )

        state = {
            "wte.weight": read(vocab_size, n_embd),
            "wpe.weight": read(n_positions, n_embd),
        }
        for i in range(n_layer):
            p = f"layers.{i}"
            state[f"{p}.ln_1.weight"] = read(n_embd)
            state[f"{p}.ln_1.bias"] = read(n_embd)
            state[f"{p}.attn.c_attn.weight"] = read(n_embd, 3 * n_embd).T.copy()
            state[f"{p}.attn.c_attn.bias"] = read(3 * n_embd)
            state[f"{p}.attn.c_proj.weight"] = read(n_embd, n_embd).T.copy()
            state[f"{p}.attn.c_proj.bias"] = read(n_embd)
            state[f"{p}.ln_2.weight"] = read(n_embd)
            state[f"{p}.ln_2.bias"] = read(n_embd)
            state[f"{p}.mlp.c_fc.weight"] = read(n_embd, 4 * n_embd).T.copy()
            state[f"{p}.mlp.c_fc.bias"] = read(4 * n_embd)
            state[f"{p}.mlp.c_proj.weight"] = read(4 * n_embd, n_embd).T.copy()
            state[f"{p}.mlp.c_proj.bias"] = read(n_embd)
        state["ln_f.weight"] = read(n_embd)
        state["ln_f.bias"] = read(n_embd)
    state["lm_head.weight"] = state["wte.weight"]

    devices = [DeviceRef.GPU(0)]
    head_dim = n_embd // n_head
    config = GPT2Config(
        hidden_size=n_embd,
        num_attention_heads=n_head,
        num_hidden_layers=n_layer,
        vocab_size=vocab_size,
        max_position_embeddings=n_positions,
        intermediate_size=4 * n_embd,
        layer_norm_eps=1e-5,
        head_dim=head_dim,
        dtype=DType.float16,
        kv_params=MHAKVCacheParams(
            dtype=DType.float16,
            n_kv_heads=n_head,
            head_dim=head_dim,
            num_layers=n_layer,
            devices=devices,
        ),
        devices=devices,
        max_seq_len=n_positions,
        declarative_kv_ops=declarative_kv_ops,
    )
    return state, config


def _compile(
    state: dict[str, np.ndarray],
    config: GPT2Config,
    accel: Accelerator,
    ir_output_dir: Path,
) -> tuple[Callable[..., ModuleV3Outputs], str]:
    """Compiles the serving model with the checkpoint's weights, as
    `GPT2PipelineModel` does, and returns it with the Mojo the compiler
    wrote."""
    with F.lazy(), default_dtype(config.dtype):
        model = GPT2(config)
        model.to(accel)
    tokens, return_n_logits, row_offsets, *kv = (
        modulev3_ragged_kv_symbolic_inputs(
            kv_params=config.kv_params, device_refs=config.devices
        )
    )
    assert isinstance(tokens, TensorType)
    position_ids = TensorType(DType.uint32, tokens.shape, device=tokens.device)
    previous_ir_output_dir = InferenceSession.debug.ir_output_dir
    InferenceSession.debug.ir_output_dir = str(ir_output_dir)
    try:
        compiled = model.compile(
            tokens,
            return_n_logits,
            row_offsets,
            position_ids,
            *kv,
            weights=state,
            session=InferenceSession(devices=[accel]),
        )
    finally:
        InferenceSession.debug.ir_output_dir = previous_ir_output_dir
    emitted = "\n".join(p.read_text() for p in ir_output_dir.rglob("*.mojo"))
    return compiled, emitted


def _kv_inputs(
    kv_blocks: Buffer,
    accel: Accelerator,
    cache_len: int,
    total_len: int,
    num_pages: int,
    num_blocks: int | None = None,
) -> KVCacheInputsPerDevice[Buffer, Buffer]:
    """Returns one step's KV cache inputs over `kv_blocks`, with the page
    stride, max lengths, dispatch metadata and mixed-step split record on the
    host, as the serving pipeline passes them.

    The lookup table is `num_pages` wide; its columns name blocks round-robin
    over the `num_blocks` blocks `kv_blocks` holds (all `num_pages` when
    unset)."""
    return KVCacheInputsPerDevice(
        kv_blocks=kv_blocks,
        # The cache length before this step's tokens.
        cache_lengths=Buffer.from_numpy(
            np.array([cache_len], dtype=np.uint32)
        ).to(accel),
        lookup_table=Buffer.from_numpy(
            (
                np.arange(num_pages, dtype=np.uint32)
                % (num_blocks or num_pages)
            ).reshape(1, num_pages)
        ).to(accel),
        max_prompt_length=Buffer.from_numpy(
            np.array([total_len], dtype=np.uint32)
        ),
        max_cache_length=Buffer.from_numpy(
            np.array([total_len], dtype=np.uint32)
        ),
        page_stride=Buffer.from_numpy(
            np.array([PACKED_PAGE_STRIDE], dtype=np.int64)
        ),
        attention_dispatch_metadata=Buffer.from_numpy(
            np.zeros((4,), dtype=np.int64)
        ),
        # Zeros: a batch of one never mixes decode and prefill rows.
        mixed_step_split=Buffer.from_numpy(
            np.zeros((MIXED_STEP_SPLIT_SIZE,), dtype=np.uint32)
        ),
    )


def _step(
    model: Callable[..., ModuleV3Outputs],
    accel: Accelerator,
    step_tokens: list[int],
    cache_len: int,
    kv_inputs: KVCacheInputsPerDevice[Buffer, Buffer],
) -> ModuleV3Outputs:
    """Runs the model on one step's tokens."""
    total_len = cache_len + len(step_tokens)
    return model(
        Buffer.from_numpy(np.array(step_tokens, dtype=np.int64)).to(accel),
        Buffer.from_numpy(np.array([1], dtype=np.int64)).to(CPU()),
        Buffer.from_numpy(np.array([0, len(step_tokens)], dtype=np.uint32)).to(
            accel
        ),
        Buffer.from_numpy(np.arange(cache_len, total_len, dtype=np.uint32)).to(
            accel
        ),
        *tree.leaves(kv_inputs),
    )


def _greedy_decode(
    model: Callable[..., ModuleV3Outputs],
    config: GPT2Config,
    accel: Accelerator,
    prompt_tokens: list[int],
    num_generate: int,
) -> list[int]:
    """Prefills `prompt_tokens`, then decodes one token per step, reusing one
    set of paged KV blocks the model writes in place."""
    kv_params = config.kv_params
    page_size = kv_params.page_size
    num_pages = (len(prompt_tokens) + num_generate + page_size - 1) // page_size
    kv_blocks = kv_params.allocate_buffers(num_pages)[0].values[0]

    generated: list[int] = []
    cache_len = 0
    step_tokens = list(prompt_tokens)
    for _ in range(num_generate):
        total_len = cache_len + len(step_tokens)
        kv_inputs = _kv_inputs(
            kv_blocks, accel, cache_len, total_len, num_pages
        )
        outputs = _step(model, accel, step_tokens, cache_len, kv_inputs)
        logits = outputs.next_token_logits.driver_tensor.to_numpy().reshape(
            -1, config.vocab_size
        )
        assert np.all(np.isfinite(logits)), "logits are not finite"
        next_token = int(np.argmax(logits[-1]))
        generated.append(next_token)
        cache_len = total_len
        step_tokens = [next_token]
    return generated


@pytest.mark.parametrize(
    "declarative_kv_ops", [False, True], ids=["builtin", "declarative"]
)
def test_gpt2_dragonfly_greedy_decode(
    declarative_kv_ops: bool, tmp_path: Path
) -> None:
    """Greedy-decodes 20 tokens and matches the torch fp16 reference."""
    if accelerator_count() < 1:
        pytest.fail("requires a Dragonfly device", pytrace=False)
    accel = Accelerator(id=0)
    state, config = _load_state_dict(_GPT2_BIN_PATH, declarative_kv_ops)
    model, emitted = _compile(state, config, accel, tmp_path)
    for op in ("RopeSplitStoreDeclarativeOp", "MhaRaggedPagedDeclarativeOp"):
        assert (op in emitted) == declarative_kv_ops, op
    if declarative_kv_ops:
        assert "_graph_blob_barrier()" in emitted
    generated = _greedy_decode(
        model, config, accel, _PROMPT_TOKENS, len(_EXPECTED_GREEDY_FP16)
    )
    assert generated == _EXPECTED_GREEDY_FP16


def test_a_wide_table_fits_at_batch_one(tmp_path: Path) -> None:
    """The bound is the batch x width product, not the width alone: a
    batch-1 decode over a table past 1024 columns still runs, where a
    batch-32 table of the same width would not."""
    if accelerator_count() < 1:
        pytest.fail("requires a Dragonfly device", pytrace=False)
    accel = Accelerator(id=0)
    state, config = _load_state_dict(_GPT2_BIN_PATH, declarative_kv_ops=True)
    model, _ = _compile(state, config, accel, tmp_path)
    # A table wider than the per-sequence cap the old check enforced, over
    # only the blocks the decode writes: a pool of 1025 blocks would not fit
    # one launch's mapping.
    num_pages = 1025
    page_size = config.kv_params.page_size
    num_blocks = (
        len(_PROMPT_TOKENS) + len(_EXPECTED_GREEDY_FP16) + page_size - 1
    ) // page_size
    kv_blocks = config.kv_params.allocate_buffers(num_blocks)[0].values[0]

    generated: list[int] = []
    cache_len = 0
    step_tokens = list(_PROMPT_TOKENS)
    for _ in range(len(_EXPECTED_GREEDY_FP16)):
        total_len = cache_len + len(step_tokens)
        kv_inputs = _kv_inputs(
            kv_blocks, accel, cache_len, total_len, num_pages, num_blocks
        )
        outputs = _step(model, accel, step_tokens, cache_len, kv_inputs)
        logits = outputs.next_token_logits.driver_tensor.to_numpy().reshape(
            -1, config.vocab_size
        )
        next_token = int(np.argmax(logits[-1]))
        generated.append(next_token)
        cache_len = total_len
        step_tokens = [next_token]
    assert generated == _EXPECTED_GREEDY_FP16


def test_attention_configuration_raises(tmp_path: Path) -> None:
    """The declarative attention's `execute_configuration` rejects a page
    table past its bodies' VTCM copy with an error, before anything
    launches."""
    if accelerator_count() < 1:
        pytest.fail("requires a Dragonfly device", pytrace=False)
    accel = Accelerator(id=0)
    state, config = _load_state_dict(_GPT2_BIN_PATH, declarative_kv_ops=True)
    model, _ = _compile(state, config, accel, tmp_path)
    kv_blocks = config.kv_params.allocate_buffers(1)[0].values[0]
    num_pages = _MAX_LUT_ENTRIES + 1
    kv_inputs = _kv_inputs(kv_blocks, accel, 0, len(_PROMPT_TOKENS), num_pages)
    with pytest.raises(Exception, match="pages per sequence exceed"):
        _step(model, accel, _PROMPT_TOKENS, 0, kv_inputs)
