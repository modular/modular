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
"""Runs MAX's ModuleV3 MiMo-V2 port on a checkpoint directory, teacher-forced.

The ModuleV3 counterpart of ``../mimo_v2/mimo_runner.py``, which the V2-vs-V3
parity test runs on the same fixture. The model builds under ``F.lazy()`` on
a ``DeviceMesh`` and compiles through ``Module.compile`` instead of a
hand-built graph-API ``Graph``; it takes no signal buffers (the residual
reduces through ``Tensor.to(mapping)``), and returns no per-layer hidden
states (a speculative-decode concern this port refuses), so the runner
scores logits only. The teacher-forced loop is the same discipline as the
V2 runner's: chunked ragged prefill, one-token decode, through the shared
paged KV cache.

Used by ``test_serving_numerics_gpu.py`` (V3 vs HF goldens) and
``test_v2_v3_parity_gpu.py`` (V3 vs V2).
"""

from __future__ import annotations

import json
import time
from contextlib import ExitStack
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
from max import functional as F
from max import tree
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef
from max.graph.weights import SafetensorWeights
from max.nn.kv_cache import KVCacheInputsPerDevice, MultiKVCacheParams
from max.nn.legacy.graph_groups import (
    DecoderGraphInputs,
    DecoderOutputs,
    Logits,
)
from max.nn.outputs import LogitRows
from max.pipelines.architectures.mimo_v2_modulev3.mimo_v2 import MiMoV2Decoder
from max.pipelines.architectures.mimo_v2_modulev3.model_config import (
    MiMoV2Config,
)
from max.pipelines.architectures.mimo_v2_modulev3.weight_adapters import (
    convert_safetensor_state_dict,
)
from max.pipelines.context import TextContext, TokenBuffer
from max.pipelines.kv_cache import KVCacheConfig
from max.pipelines.kv_cache.paged_kv_cache.jenga_cache_manager import (
    JengaKVCacheManager,
)
from max.pipelines.lib import (
    MAXModelConfig,
    ModelManifest,
    PipelineConfig,
)
from max.pipelines.lib.module_registration import (
    _DecoderGraph,
    decoder_input_types,
)
from max.pipelines.lib.output_tail import build_logit_rows
from max.pipelines.modeling.types import RequestID
from max.pipelines.speculative import SpeculativeConfig
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.sharding import DeviceMesh
from transformers.configuration_utils import PretrainedConfig

SCHEDULES = {"chunked": (96, 4), "long_chunk": (160, 4), "verify": (8, 0)}
"""The tests' teacher-forced schedules, each a :meth:`Runner.teacher_forced`
``(chunk, decode)``. ``chunked`` prefills 96-token chunks, with and without
cached keys, then decodes a token at a time; ``long_chunk`` prefills chunks
longer than the 128-key sliding window, so the window's edge falls inside
one chunk; ``verify`` runs 8-token steps over the growing cache, the shape
of a DFlash verify step, which takes the split cache's decode tile."""


def pipeline_config(
    speculative: SpeculativeConfig | None = None,
) -> PipelineConfig:
    """Returns a pipeline config holding what ``construct_kv_params`` reads:
    ``speculative``, and a default main model (one data-parallel replica).

    Built without validation, so it names no checkpoint.
    """
    return PipelineConfig.model_construct(
        models=ModelManifest({"main": MAXModelConfig()}),
        speculative=speculative,
    )


def kv_params(
    hf: PretrainedConfig, devices: list[DeviceRef], page_size: int
) -> MultiKVCacheParams:
    """Returns the ``{sliding_attention, full_attention}`` KV tree.

    Built by the model config, as serving builds it, so the tests run the
    cache geometry the model serves with. Prefix caching is off and nothing
    is speculative: the teacher-forced loop replays its prompts.
    """
    return MiMoV2Config.construct_kv_params(
        hf,
        pipeline_config(),
        devices,
        KVCacheConfig(
            kv_cache_page_size=page_size, enable_prefix_caching=False
        ),
        DType.bfloat16,
    )


class Runner:
    """A compiled ModuleV3 MiMo-V2 that returns every row's logits.

    The sequences run as one ragged batch: each one's ``seq[:-decode]`` is
    prefilled in chunks of at most ``chunk`` tokens, and its last ``decode``
    tokens are fed one decode step at a time.
    """

    def __init__(
        self,
        checkpoint: Path,
        num_devices: int,
        max_seq_len: int,
        kv_cache_bytes: int = 16 * 1024**3,
        fused_sliding_qkv: bool = False,
        fused_full_qkv: bool = False,
    ) -> None:
        """Adapts the checkpoint, then compiles and loads the model.

        Args:
            checkpoint: A directory with ``config.json`` and Xiaomi-format
                safetensors.
            num_devices: The GPUs to shard over.
            max_seq_len: The longest sequence to run.
            kv_cache_bytes: The paged KV cache's size per device.
            fused_sliding_qkv: Whether sliding layers use fused QKV
                preparation.
            fused_full_qkv: Whether full layers use fused QKV preparation.
        """
        self.hf = PretrainedConfig(
            **json.loads((checkpoint / "config.json").read_text())
        )
        self.devices = [Accelerator(i) for i in range(num_devices)]
        refs = [DeviceRef.GPU(i) for i in range(num_devices)]
        self.kv_params = kv_params(self.hf, refs, 128)
        config = MiMoV2Config.from_huggingface_config(
            self.hf,
            devices=refs,
            kv_params=self.kv_params,
            max_seq_len=max_seq_len,
        )
        config.logit_row_kind = LogitRows.ALL
        config.fused_sliding_qkv = fused_sliding_qkv
        config.fused_full_qkv = fused_full_qkv

        t0 = time.time()
        weights = SafetensorWeights(sorted(checkpoint.glob("*.safetensors")))
        state = convert_safetensor_state_dict(dict(weights.items()))
        print(f"adapted {len(state)} tensors in {time.time() - t0:.0f} s")

        mesh = DeviceMesh(tuple(self.devices), (num_devices,), ("tp",))
        # The module builds under the same contexts the serving path's
        # ``graph_specs`` gives it; ``compile`` runs outside them, as it does
        # there.
        with F.lazy(), default_device(mesh), default_dtype(config.dtype):
            model = MiMoV2Decoder(config)
            # ``Module.compile`` silently ignores a checkpoint entry no
            # parameter matches, so pin the name contract the way the
            # graph-API runner's strict load does.
            names = {name for name, _ in model.parameters}
            assert names == set(state), (
                f"module lacks {sorted(set(state) - names)[:8]}; no parameter "
                f"matches {sorted(names - set(state))[:8]}"
            )

        inputs = decoder_input_types(
            self.kv_params,
            refs[0],
            logit_rows=True,
            input_layout=MiMoV2Decoder.input_layout,
        )
        t0 = time.time()
        session = InferenceSession(devices=self.devices)
        # ``Module.compile`` split in two, to count the fused QKV op sites in
        # the staged graph before it compiles. The registered graph is the
        # role's: staged through ``_DecoderGraph``, under the name the
        # precompiled MEFs and Mach's registry keep.
        staged, registry = _DecoderGraph(model).stage(
            inputs,
            weights=state,
            name=MiMoV2Decoder.graph_name,
        )
        self.fused_qkv_count = str(staged).count(
            "kv_cache.chunked_qkv_rope_store.ragged.paged"
        )
        self.model = staged.compile(registry, session=session)
        print(f"compiled and loaded in {time.time() - t0:.0f} s")
        self.kv = JengaKVCacheManager.create(
            params=self.kv_params,
            available_bytes=kv_cache_bytes * num_devices,
            max_batch_size=16,
            max_seq_len=max_seq_len,
        )
        self.kv_blocks: list[tuple[tuple[int, ...], bool]] = []
        """Each cache input's ``kv_blocks`` shape, and whether it is marked
        split, in tree order, as the last forward received them."""

    def _execute(self, batch: list[TextContext]) -> npt.NDArray[np.float32]:
        for ctx in batch:
            self.kv.alloc(ctx)
        sizes = [ctx.tokens.active_length for ctx in batch]
        kv_inputs = self.kv.runtime_inputs([batch])
        self.kv_blocks = [
            (tuple(leaf.kv_blocks.shape), leaf.split_head_dims is not None)
            for leaf in tree.leaves(kv_inputs, leaf=KVCacheInputsPerDevice)
        ]
        host_offsets = np.cumsum([0] + sizes).astype(np.uint32)
        offsets = Buffer.from_numpy(host_offsets).to(self.devices[0])
        tokens = Buffer.from_numpy(
            np.concatenate(
                [np.asarray(c.tokens.active, np.int64) for c in batch]
            )
        ).to(self.devices[0])
        logit_rows = Buffer.from_numpy(
            build_logit_rows(host_offsets, LogitRows.ALL)
        ).to(self.devices[0])
        outputs = self.model(
            DecoderGraphInputs(
                tokens=tokens,
                logit_rows=logit_rows,
                input_row_offsets=offsets,
                kv=kv_inputs,
            )
        )
        # The role's grouped outputs: every row's logits under ``logits``.
        # ``_DecoderGraph`` groups the decoder's outputs (``last_stage`` is
        # its default True), so the compiled graph returns the group; its
        # leaves are the driver buffers the graph wrote.
        assert isinstance(outputs, DecoderOutputs), type(outputs)
        logits = outputs.group("logits", Logits)
        row_logits = cast(Tensor, logits["logits"])
        return row_logits.driver_tensor.to(CPU()).to_numpy().copy()

    def teacher_forced(
        self,
        seqs: list[npt.NDArray[np.int64]],
        chunk: int,
        decode: int,
    ) -> list[npt.NDArray[np.float32] | None]:
        """Returns each sequence's ``[T, vocab]`` logits.

        The sequences run as one ragged batch. Each one's ``seq[:-decode]``
        is prefilled in chunks of at most ``chunk`` tokens, and its last
        ``decode`` tokens are fed one decode step at a time, so both the
        chunked-prefill and the one-token paths of the KV cache and attention
        are exercised. The final row of each sequence is the last decoded
        token's, matching the V2 runner's coverage.
        """
        ctxs = [
            TextContext(
                request_id=RequestID(),
                max_length=len(seq) + 1,
                tokens=TokenBuffer(
                    np.ascontiguousarray(seq[: len(seq) - decode])
                ),
            )
            for seq in seqs
        ]
        rows: list[list[npt.NDArray[np.float32]]] = [[] for _ in seqs]
        for ctx in ctxs:
            self.kv.claim(ctx)
        live = list(range(len(seqs)))
        try:
            while live:
                chunked = {}
                for i in live:
                    tokens = ctxs[i].tokens
                    chunked[i] = tokens.active_length > chunk
                    if chunked[i]:
                        tokens.chunk(chunk)
                sizes = [ctxs[i].tokens.active_length for i in live]
                logits = self._execute([ctxs[i] for i in live])
                bounds = np.cumsum([0] + sizes)
                for j, i in enumerate(live):
                    rows[i].append(logits[bounds[j] : bounds[j + 1]])
                still = []
                for i in live:
                    tokens, seq = ctxs[i].tokens, seqs[i]
                    done = tokens.processed_length + tokens.active_length
                    if chunked[i]:
                        tokens.advance_chunk()
                    elif done < len(seq):
                        tokens.advance_with_token(int(seq[done]))
                    else:
                        continue
                    self.kv.step(ctxs[i])
                    still.append(i)
                live = still
        finally:
            with ExitStack() as cleanup:
                for ctx in ctxs:
                    cleanup.callback(self.kv.release, ctx)
        return [
            np.concatenate(rows[i]) if rows[i] else None
            for i in range(len(seqs))
        ]
