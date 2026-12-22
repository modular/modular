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
"""Graph-construction coverage for DP4 DSpark fusion paths."""

from __future__ import annotations

import dataclasses
import re
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import cast

import pytest
from dspark_test_support import (
    _full_hf,
    _real_config,
    _small_config,
    _text,
)
from max import functional as F
from max import tree
from max.driver import (
    Accelerator,
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)
from max.dtype import DType
from max.graph import BufferType, DeviceRef, Dim, TensorType, TensorValue
from max.nn import Module
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kv_cache import KVCacheInputsPerDevice, MultiKVCacheParams
from max.nn.legacy.comm import Signals
from max.pipelines.architectures.deepseekV41.deepseekV41 import (
    DeepseekV41,
)
from max.pipelines.architectures.deepseekV41.dspark_drafter import (
    DSparkDrafter,
)
from max.pipelines.architectures.deepseekV41.interface import (
    PAGE_SIZE,
    V41Config,
    build_kv_params,
)
from max.pipelines.architectures.deepseekV41.layers.rope import (
    RopeParams,
)
from max.pipelines.architectures.deepseekV41.model_config import (
    DeepseekV41Config,
)
from max.pipelines.architectures.deepseekV41.spec_adapters import (
    WINDOW_LEAF,
    DSparkDeepseekV41Proposer,
    block_row_positions,
    window_starts,
)
from max.pipelines.lib import KVCacheConfig
from max.pipelines.speculative.block_driver import (
    Accepted,
    ArgmaxDraftSampler,
    BlockBatch,
    SampledDraftSampler,
)
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.compilation import StagedGraph
from max.tensor.sharding import DeviceMapping, DeviceMesh, Sharded

_DP = 4


@pytest.fixture(params=[4, 8], autouse=True)
def _replica_count(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(globals(), "_DP", request.param)


@contextmanager
def _virtual_devices(n_devices: int) -> Iterator[None]:
    """SM100 virtual devices: graph staging with no GPU attached."""
    set_virtual_device_api("cuda")
    set_virtual_device_target_arch("sm_100a")
    set_virtual_device_count(max(n_devices, 8))
    try:
        yield
    finally:
        set_virtual_device_count(0)


class _ContextStore(Module[..., None]):
    """The proposer's ``materialize`` over per-rank graph inputs."""

    def __init__(
        self,
        drafter: DSparkDrafter,
        config: DeepseekV41Config,
        kv_params: MultiKVCacheParams,
    ) -> None:
        super().__init__()
        self.drafter = drafter
        self.config = config
        self.kv_params = kv_params

    def forward(self, *inputs: Tensor) -> None:
        # Traced from a copy of the module with graph-constant weights, so
        # the proposer is built here over that copy's drafter.
        proposer = DSparkDeepseekV41Proposer(
            self.drafter, cast(DeepseekV41, None), self.config
        )
        mapping = DeviceMapping(self.drafter.mesh, (Sharded(0),))
        taps, offsets, positions = (
            Tensor.from_shard_values(inputs[i * _DP : (i + 1) * _DP], mapping)
            for i in range(3)
        )
        upstream = self.kv_params.unflatten_kv_inputs(
            iter(x._graph_value for x in inputs[3 * _DP :])
        )
        # The payload is row-sharded as the trunk's DP forward leaves it;
        # materialize reads nothing off the batch.
        proposer.materialize(
            cast(BlockBatch, None),
            (taps, offsets, positions),
            tree.leaves(upstream[WINDOW_LEAF], leaf=KVCacheInputsPerDevice),
        )


def test_dp4_context_store_stages_per_rank() -> None:
    config = _small_config()
    text = _text()
    with _virtual_devices(_DP):
        devices = tuple(Accelerator(i) for i in range(_DP))
        refs = [DeviceRef.from_device(d) for d in devices]
        mesh = DeviceMesh(devices, (_DP,), ("dp",))
        kv_params = build_kv_params(
            V41Config.from_hf(_full_hf()),
            KVCacheConfig(kv_cache_page_size=PAGE_SIZE),
            refs,
            data_parallel_degree=_DP,
        )
        with F.lazy(), default_device(mesh), default_dtype(DType.bfloat16):
            drafter = DSparkDrafter(
                config,
                mesh,
                rope=RopeParams.from_text_config(text),
                data_parallel_degree=_DP,
            )
            module = _ContextStore(drafter, config, kv_params)
        taps_width = config.hidden_size * len(config.dspark_target_layer_ids)
        inputs: list[TensorType | BufferType] = []
        inputs += [
            TensorType(DType.bfloat16, [f"rows_{r}", taps_width], refs[r])
            for r in range(_DP)
        ]
        inputs += [
            TensorType(DType.uint32, [f"offsets_{r}"], refs[r])
            for r in range(_DP)
        ]
        inputs += [
            TensorType(DType.int32, [f"rows_{r}"], refs[r]) for r in range(_DP)
        ]
        inputs += kv_params.flattened_kv_inputs()
        staged = module.trace(*inputs)
    assert "window_kv_store" in str(staged)


class _ReplicaHead(Module[..., tuple[Tensor, ...]]):
    """The per-replica draft ``head`` over a vocab-sharded LM head."""

    def __init__(
        self,
        drafter: DSparkDrafter,
        config: DeepseekV41Config,
        *,
        sampled: bool,
        scores: bool = False,
    ) -> None:
        super().__init__()
        self.drafter = drafter
        self.config = config
        self.sampled = sampled
        self.scores = scores

    def forward(self, *inputs: Tensor) -> tuple[Tensor, ...]:
        mesh = self.drafter.mesh
        block_hs = Tensor.from_shard_values(
            inputs[:_DP], DeviceMapping(mesh, (Sharded(0),))
        )
        head_weight = Tensor.from_shard_values(
            inputs[_DP : 2 * _DP], DeviceMapping(mesh, (Sharded(0),))
        )
        splits, next_tokens, seed, temperature, top_k, top_p = inputs[
            2 * _DP : 2 * _DP + 6
        ]
        signals = [x._graph_value for x in inputs[2 * _DP + 6 :]]
        target = SimpleNamespace(head=SimpleNamespace(weight=head_weight))
        proposer = DSparkDeepseekV41Proposer(
            self.drafter,
            cast(DeepseekV41, target),
            self.config,
            scores=self.scores,
        )
        sampler = (
            SampledDraftSampler(
                seed=TensorValue(seed),
                temperature=TensorValue(temperature),
                top_k=TensorValue(top_k),
                top_p=TensorValue(top_p),
                vocab_size=self.config.vocab_size,
            )
            if self.sampled
            else ArgmaxDraftSampler()
        )
        headed = proposer.head(
            cast(
                BlockBatch,
                SimpleNamespace(
                    devices=[DeviceRef.from_device(d) for d in mesh.devices],
                    data_parallel_splits=splits,
                    signal_buffers=signals,
                ),
            ),
            block_hs,
            cast(
                Accepted, SimpleNamespace(next_tokens=TensorValue(next_tokens))
            ),
            sampler,
        )
        drafts, *scores = headed if isinstance(headed, tuple) else (headed,)
        assert isinstance(drafts, TensorValue)
        # Drafts keep the drafter's dtype, as the vocab-sharded head's do.
        assert drafts.dtype == DType.int32
        joined = [Tensor.from_graph_value(v) for v in (drafts, *scores)]
        if not isinstance(sampler, SampledDraftSampler):
            return tuple(joined)
        dists = sampler.replica_distributions
        assert dists is not None
        for replica, dist in enumerate(dists):
            assert dist.device == DeviceRef.from_device(mesh.devices[replica])
        return (*joined, *(Tensor.from_graph_value(dist) for dist in dists))


def _staged_replica_head(
    config: DeepseekV41Config, *, sampled: bool, scores: bool = False
) -> StagedGraph[..., object]:
    """The traced per-replica head's graph, on SM100 virtual devices."""
    text = _text()
    with _virtual_devices(_DP):
        devices = tuple(Accelerator(i) for i in range(_DP))
        refs = [DeviceRef.from_device(d) for d in devices]
        mesh = DeviceMesh(devices, (_DP,), ("dp",))
        with F.lazy(), default_device(mesh), default_dtype(DType.bfloat16):
            drafter = DSparkDrafter(
                config,
                mesh,
                rope=RopeParams.from_text_config(text),
                data_parallel_degree=_DP,
            )
            module = _ReplicaHead(
                drafter, config, sampled=sampled, scores=scores
            )
        head_rows = config.vocab_size // _DP
        inputs: list[TensorType | BufferType] = []
        inputs += [
            TensorType(
                DType.bfloat16,
                [f"dspark_block_rows_r{r}", config.hidden_size],
                refs[r],
            )
            for r in range(_DP)
        ]
        inputs += [
            TensorType(DType.bfloat16, [head_rows, config.hidden_size], refs[r])
            for r in range(_DP)
        ]
        inputs += [TensorType(DType.int64, [_DP + 1], DeviceRef.CPU())]
        inputs += [
            TensorType(dtype, ["batch_size"], refs[0])
            for dtype in (
                DType.int64,
                DType.uint64,
                DType.float32,
                DType.int64,
                DType.float32,
            )
        ]
        inputs += Signals(refs).input_types()
        return module.trace(*inputs)


def _head_gemm_widths(staged: str, hidden_size: int) -> list[int]:
    """The vocabulary width of every LM head GEMM.

    The head contracts over the hidden size; the Markov bias GEMM, also
    bfloat16, contracts over the Markov rank.
    """
    return [
        int(width)
        for contraction, width in re.findall(
            r"matmul\([^)]*\) : \(!mo\.tensor<\[[^\]]*, (\d+)\], bf16"
            r".*-> !mo\.tensor<\[[^\]]*, (\d+)\], bf16",
            staged,
        )
        if int(contraction) == hidden_size
    ]


@pytest.mark.parametrize("sampled", [True, False])
def test_dp4_replica_head_drafts_on_every_device(sampled: bool) -> None:
    """A per-replica draft stages one head per device.

    Every device scores every replica's rows against its own shard of the
    LM head, one all-to-all hands each device its replica's rows over the
    whole vocabulary, and each rank then drafts its own rows every
    position, so a sampled graph holds a draw per device per position. Each
    replica's distributions stay on the device that drew them.
    The anchors and the sampling parameters reach the replicas in one
    broadcast per carrier dtype: int64 for the integers and float32 for the
    floats.
    """
    config = dataclasses.replace(_small_config(), vocab_size=128)
    staged = str(_staged_replica_head(config, sampled=sampled))
    draws = staged.count("sampler.fused_token_sampling_with_dist")
    assert draws == (_DP * config.dspark_block_size if sampled else 0)
    # The block rows and the drafted tokens cross the mesh.
    assert staged.count("mo.distributed.allgather") == 2
    assert staged.count("mo.distributed.all_to_all") == 1
    assert staged.count("mo.distributed.broadcast") == (2 if sampled else 1)
    assert (
        _head_gemm_widths(staged, config.hidden_size)
        == [config.vocab_size // _DP] * _DP
    )


def test_dp4_replica_head_joins_head_free_scores_on_device_0() -> None:
    """Each replica scores its own drafts head-free, and one more
    all-gather joins the scores on device 0 beside the drafts: one float32
    score per drafted position."""
    config = dataclasses.replace(_small_config(), vocab_size=128)
    staged = _staged_replica_head(config, sampled=False, scores=True)
    drafts, scores = staged.out_layouts
    assert drafts.device.id == scores.device.id == 0
    assert scores.dtype == DType.float32
    assert list(scores.shape) == list(drafts.shape)
    assert list(scores.shape) == [
        Dim("batch_size"),
        Dim(config.dspark_block_size),
    ]
    # The block rows, the drafts and the scores cross the mesh.
    assert str(staged).count("mo.distributed.allgather") == 3


class _StageBlock(Module[..., Tensor]):
    """The proposer's block forward, with the embed supplied as an input."""

    def __init__(
        self, drafter: DSparkDrafter, kv_params: MultiKVCacheParams
    ) -> None:
        super().__init__()
        self.drafter = drafter
        self.kv_params = kv_params

    def forward(self, *inputs: Tensor) -> Tensor:
        ids, hidden, offsets = inputs[:3]
        upstream = self.kv_params.unflatten_kv_inputs(
            iter(x._graph_value for x in inputs[3:])
        )
        swa = PagedCacheValues.from_upstream(
            tree.leaves(upstream[WINDOW_LEAF], leaf=KVCacheInputsPerDevice),
            DeviceMapping.replicated(self.drafter.mesh),
        )
        positions = block_row_positions(
            offsets, swa.cache_lengths, ids.shape[0]
        )
        windows = self.drafter.windows(swa, window_starts(swa))
        return self.drafter.forward_block(
            ids, positions, windows, embed=lambda _: hidden
        )


def test_stages_lower_to_the_graph_api_models_fused_kernels() -> None:
    config = _real_config()
    stages = config.num_dspark_layers
    with _virtual_devices(1):
        device = Accelerator(0)
        ref = DeviceRef.from_device(device)
        mesh = DeviceMesh((device,), (1,), ("tp",))
        kv_params = build_kv_params(
            V41Config.from_hf(_full_hf()),
            KVCacheConfig(kv_cache_page_size=PAGE_SIZE),
            [ref],
        )
        with F.lazy(), default_device(mesh), default_dtype(DType.bfloat16):
            drafter = DSparkDrafter(
                config, mesh, rope=RopeParams.from_text_config(_text())
            )
            module = _StageBlock(drafter, kv_params)
        inputs: list[TensorType | BufferType] = [
            TensorType(DType.int32, ["block_rows"], ref),
            TensorType(DType.bfloat16, ["block_rows", config.hidden_size], ref),
            TensorType(DType.uint32, ["block_offsets"], ref),
            *kv_params.flattened_kv_inputs(),
        ]
        staged = str(module.trace(*inputs))
    kernels = Counter(re.findall(r'symbol = "([\w.]+)"', staged))
    assert kernels["attention.csa.rms_norm_quantize_q_store_kv"] == stages
    assert kernels["attention.csa.window_kv_store"] == 0
    assert kernels["matmul.mxfp8.rope_tail"] == stages
    assert kernels["moe.create.indices.with.slots"] == stages
    assert kernels["moe.create.indices"] == 0
