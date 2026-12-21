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
"""The Nemotron-H hybrid decoder.

The module tree mirrors the checkpoint's (``backbone.layers.{i}.mixer``), so
weights load under their own names.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

from max import functional as F
from max import tree
from max.driver import CPU
from max.dtype import DType
from max.graph import BufferValue, TensorValue
from max.nn import Module, as_subgraph
from max.nn.common_layers.kv_cache import (
    PagedCacheValues,
    cache_tensor,
    kv_input_values,
)
from max.nn.common_layers.mesh_axis import TP
from max.nn.embedding import Embedding
from max.nn.kv_cache import (
    KVCacheInputsPerDevice,
    KVCacheParams,
    MHAKVCacheParams,
    RecurrentLeafInputs,
    RecurrentStateInputsPerDevice,
)
from max.nn.norm import RMSNorm
from max.nn.outputs import LogitRows
from max.nn.sequential import ModuleList
from max.pipelines.lib.output_tail import (
    LogitRowsArg,
    LogitsHead,
    TailOutputs,
    TapRecorder,
    unified_tail,
)
from max.pipelines.lib.role_contracts import RowDecoderInputs
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, NamedMapping

from .layers.attention import NemotronHAttention
from .layers.mamba2 import (
    MambaReplayCapture,
    MambaStateAccess,
    NemotronHMamba2Mixer,
)
from .layers.moe import NemotronHMLP, NemotronHMoE
from .layers.quantized import quantized_linear
from .model_config import (
    ATTN_CACHE_KEY,
    STATE_CACHE_KEY,
    LayerKind,
    NemotronHConfig,
)


def _distributed_state(
    per_device: list[RecurrentStateInputsPerDevice[TensorValue, BufferValue]],
    mapping: DeviceMapping,
) -> RecurrentStateInputsPerDevice[Tensor, Tensor]:
    """Builds one state tensor per leaf from each device's pool.

    Each device's pool holds the state of its own Mamba heads, so the pools
    are sharded on their channel axis. The pool rows of each request, and the
    in-forward checkpoint rows and tokens, are the same on every device, so
    they take the replicated token placement.
    """
    leaves: list[RecurrentLeafInputs[Tensor, Tensor]] = []
    for index in range(len(per_device[0].leaves)):
        pools = [device.leaves[index].pool for device in per_device]
        spec = (None, TP) + (None,) * (pools[0].rank - 2)
        checkpoint_rows = [
            device.leaves[index].checkpoint_row_ids for device in per_device
        ]
        leaves.append(
            RecurrentLeafInputs(
                pool=cache_tensor(pools, NamedMapping(mapping.mesh, spec)),
                live_row_ids=cache_tensor(
                    [
                        device.leaves[index].live_row_ids
                        for device in per_device
                    ],
                    mapping,
                ),
                checkpoint_row_ids=cache_tensor(
                    [rows for rows in checkpoint_rows if rows is not None],
                    mapping,
                )
                if checkpoint_rows[0] is not None
                else None,
            )
        )
    tokens = [device.checkpoint_tokens for device in per_device]
    return RecurrentStateInputsPerDevice(
        leaves=tuple(leaves),
        checkpoint_tokens=cache_tensor(
            [t for t in tokens if t is not None], mapping
        )
        if tokens[0] is not None
        else None,
    )


class NemotronHBlock(Module[..., Tensor]):
    """A pre-norm residual block around one mixer."""

    def __init__(
        self,
        mixer: Module[..., Tensor],
        config: NemotronHConfig,
        capture_replay: bool = False,
    ):
        self.norm = RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.mixer = mixer
        self.capture_replay = capture_replay

    def forward(self, h: Tensor, *mixer_args: object) -> Any:
        """Runs the block's mixer over ``h``."""
        # Row-parallel mixers leave partial sums; reduce before the residual add.
        if self.capture_replay:
            # A Mamba block that hands back the inputs of its state updates,
            # after its output.
            # Only Mamba mixers capture replay inputs, with their own arguments.
            mixed, replay = cast(Any, self.mixer).forward_with_replay(
                self.norm(h), *mixer_args
            )
            return h + mixed.to(h.mapping), replay
        mixed = self.mixer(self.norm(h), *mixer_args).to(h.mapping)
        return h + mixed


class NemotronHBackbone(Module[..., tuple[Tensor, tuple[Any, ...]]]):
    """Embedding, then the hybrid layer stack. Returns pre-norm hidden states."""

    def __init__(self, config: NemotronHConfig, attn_params: KVCacheParams):
        self.embeddings = Embedding(config.vocab_size, dim=config.hidden_size)
        self.layer_kinds = tuple(config.layer_kinds)
        layers: list[NemotronHBlock] = []
        w4a4_mixers = config.w4a4_mixers()
        for i, kind in enumerate(self.layer_kinds):
            name = f"backbone.layers.{i}.mixer"
            mixer: Module[..., Tensor]
            match kind:
                case LayerKind.MAMBA:
                    mixer = NemotronHMamba2Mixer(config, name)
                case LayerKind.ATTENTION:
                    attn_idx = self.layer_kinds[:i].count(LayerKind.ATTENTION)
                    mixer = NemotronHAttention(config, attn_params, attn_idx)
                case LayerKind.MOE:
                    mixer = NemotronHMoE(
                        config, name, w4a4_experts=name in w4a4_mixers
                    )
                case LayerKind.MLP:
                    mixer = NemotronHMLP(config, name)
            layers.append(
                NemotronHBlock(
                    mixer,
                    config,
                    capture_replay=(
                        config.capture_mamba_replay and kind is LayerKind.MAMBA
                    ),
                )
            )
        self.layers = ModuleList(layers)
        self.norm_f = RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)

    def forward(
        self,
        tokens: Tensor,
        kv_collection: PagedCacheValues,
        state: RecurrentStateInputsPerDevice[Tensor, Tensor],
        input_row_offsets: Tensor,
        recorder: TapRecorder,
        capture_rows: Tensor | None = None,
        update_state: Tensor | None = None,
        verify_width: Tensor | None = None,
    ) -> tuple[Tensor, tuple[MambaReplayCapture, ...]]:
        """Runs the layer stack.

        Args:
            tokens: The ragged token ids.
            kv_collection: The attention layers' cache.
            state: The Mamba state to run on. Only its first two leaves, the
                convolution and SSM pools, are read.
            input_row_offsets: The ragged row offsets of the sequences.
            recorder: Records each layer's output the taps read.
            capture_rows: The token rows to capture each Mamba layer's replay
                inputs of. Required when the config sets
                ``capture_mamba_replay``.
            update_state: The ``[batch_size]`` bool flags selecting which
                requests write their new Mamba state back to their rows. A
                request with the flag false only reads its state. ``None``
                updates every request.
            verify_width: The verify's ``[0..K]`` width operand, zero-length on
                a per-row export's context step; required when the config sets
                ``capture_mamba_replay``.

        Returns:
            The final pre-norm hidden states and each Mamba layer's captured
            replay inputs.
        """
        h = self.embeddings(tokens)
        replays: list[MambaReplayCapture] = []
        query_start_loc = F.cast(input_row_offsets, DType.int32)
        # In the order NemotronHConfig.construct_kv_params declares them.
        conv, ssm = state.leaves[:2]
        # Jenga zeroes a request's state rows before its first forward, so
        # every request can resume from its rows.
        batch_size = conv.live_row_ids.shape[1]
        has_initial_state = F.full(
            [batch_size], True, dtype=DType.bool, device=h.mesh
        )
        if update_state is None:
            update_state = has_initial_state
        mamba_idx = 0
        for index, (kind, layer) in enumerate(
            zip(self.layer_kinds, self.layers, strict=True)
        ):
            if kind is LayerKind.ATTENTION:
                h = layer(h, kv_collection, input_row_offsets)
            elif kind is LayerKind.MAMBA:
                # Attention bakes its KV layer index in as a constant, so only
                # the other kinds share a subgraph, each call using its weights.
                call: Callable[..., Any] = as_subgraph(layer, name=kind.value)
                # Every layer's rows go into the shared subgraph with the
                # layer index, and the layer slices its own rows there.
                access = MambaStateAccess(
                    conv_pool=conv.pool,
                    conv_rows=conv.live_row_ids,
                    ssm_pool=ssm.pool,
                    ssm_rows=ssm.live_row_ids,
                    layer=F.constant(mamba_idx, DType.int64, device=CPU()),
                    checkpoint_tokens=state.checkpoint_tokens,
                    conv_checkpoint_rows=conv.checkpoint_row_ids,
                    ssm_checkpoint_rows=ssm.checkpoint_row_ids,
                )
                if layer.capture_replay:
                    assert capture_rows is not None, (
                        "capture_mamba_replay needs the rows to capture"
                    )
                    assert verify_width is not None, (
                        "capture_mamba_replay needs the verify width"
                    )
                    h, replay = call(
                        h,
                        access,
                        query_start_loc,
                        has_initial_state,
                        update_state,
                        capture_rows,
                        verify_width,
                    )
                    replays.append(replay)
                else:
                    h = call(
                        h,
                        access,
                        query_start_loc,
                        has_initial_state,
                        update_state,
                    )
                mamba_idx += 1
            else:
                h = as_subgraph(layer, name=kind.value)(h)
            h = recorder(index, h)
        return h, tuple(replays)


class NemotronH(Module[[RowDecoderInputs[Tensor]], TailOutputs]):
    """Nemotron-H for causal language modeling, registered as the decoder."""

    # The graph keeps the input order it had before registration, which the
    # bare MEFs Mach boots from its registry are compiled with.
    input_layout = (
        "tokens",
        "return_n_logits",
        "logit_rows",
        "input_row_offsets",
        "kv",
    )

    def __init__(self, config: NemotronHConfig) -> None:
        if any(
            layer >= len(config.layer_kinds)
            for tap in config.taps
            for layer in tap.layers
        ):
            raise ValueError(
                "Nemotron-H hidden-state layer ids must be below the layer count"
            )
        # The outputs hold one copy, so a per-device last-row tap would
        # silently drop every device but the first.
        if any(
            tap.per_device and tap.rows is LogitRows.LAST for tap in config.taps
        ):
            raise ValueError(
                "Nemotron-H cannot return per-device hidden states: its"
                " outputs hold one copy, so a per-device tap would silently"
                " drop every device but the first."
            )
        self.kv_params = config.kv_params
        self.taps = config.taps
        attn_params = config.kv_params.child(ATTN_CACHE_KEY, MHAKVCacheParams)
        self.backbone = NemotronHBackbone(config, attn_params)
        self.lm_head = quantized_linear(config, "lm_head")

    def logits_head(self) -> LogitsHead:
        """Returns the final norm and the float32 projection of its rows."""

        def project(x: Tensor) -> Tensor:
            # Gather the vocabulary before the tail selects the sampler's
            # device.
            logits = F.allgather(self.lm_head(x), tensor_axis=-1)
            return logits.cast(DType.float32)

        return LogitsHead(norm=self.backbone.norm_f, project=project)

    def _place(
        self, tokens: Tensor, input_row_offsets: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Replicates the single-device tokens and offsets across the mesh."""
        mesh = self.backbone.norm_f.weight.mesh
        if input_row_offsets.is_distributed:
            return F.distributed_broadcast(tokens, mesh), input_row_offsets
        if mesh.num_devices > 1:
            # Device graph capture records each device's stream on its own,
            # and a peer copy makes one stream wait on another, which
            # invalidates the capture. The collective syncs on the devices.
            return (
                F.distributed_broadcast(tokens, mesh),
                F.distributed_broadcast(input_row_offsets, mesh),
            )
        return tokens.to(mesh), input_row_offsets.to(mesh)

    def forward(self, inputs: RowDecoderInputs[Tensor]) -> TailOutputs:
        """Runs the decoder stack over the tokens."""
        tokens = inputs.tokens
        logit_rows = inputs.logit_rows
        input_row_offsets = inputs.input_row_offsets
        kv_inputs = tree.leaves(inputs.kv)
        tokens, input_row_offsets = self._place(tokens, input_row_offsets)
        kv_tree = self.kv_params.unflatten_kv_inputs(
            iter(kv_input_values(kv_inputs))
        )
        kv_collection = PagedCacheValues.from_upstream(
            tree.leaves(kv_tree[ATTN_CACHE_KEY], leaf=KVCacheInputsPerDevice),
            tokens.mapping,
        )
        state = _distributed_state(
            tree.leaves(
                kv_tree[STATE_CACHE_KEY], leaf=RecurrentStateInputsPerDevice
            ),
            tokens.mapping,
        )
        outputs, _, _ = self._run(
            tokens,
            logit_rows,
            input_row_offsets,
            kv_collection,
            state,
            None,
        )
        return outputs

    def verify(
        self,
        tokens: Tensor,
        logit_rows: LogitRowsArg,
        input_row_offsets: Tensor,
        kv_collection: PagedCacheValues,
        state: RecurrentStateInputsPerDevice[Tensor, Tensor],
        capture_rows: Tensor,
        update_state: Tensor,
        verify_width: Tensor,
    ) -> tuple[TailOutputs, Tensor, tuple[MambaReplayCapture, ...]]:
        """Runs a speculative verify pass on the given Mamba state.

        Args:
            tokens: The single-device merged tokens, ``[tokens]``.
            logit_rows: The rows to project, in this replica's local row
                space. A per-row verify passes each request's own prefix rows.
            input_row_offsets: The single-device ragged offsets.
            kv_collection: The attention layers' cache, on the mesh.
            state: The Mamba state the verify runs on.
            capture_rows: The token rows to capture each Mamba layer's replay
                inputs of.
            update_state: The ``[batch_size]`` bool flags selecting which
                requests advance their state. A request with drafts must not,
                since its accepted prefix is not known until the replay.
            verify_width: The verify's ``[0..K]`` width operand, zero-length on
                a per-row export's context step; required when the config sets
                ``capture_mamba_replay``.

        Returns:
            The model outputs, the selected hidden states as one tensor
            placed on the mesh, and each Mamba layer's replay inputs.
        """
        tokens, input_row_offsets = self._place(tokens, input_row_offsets)
        outputs, hidden, replays = self._run(
            tokens,
            logit_rows,
            input_row_offsets,
            kv_collection,
            state,
            capture_rows,
            update_state,
            verify_width,
        )
        assert hidden is not None, "a verify pass returns hidden states"
        return outputs, hidden, replays

    def _run(
        self,
        tokens: Tensor,
        logit_rows: LogitRowsArg,
        input_row_offsets: Tensor,
        kv_collection: PagedCacheValues,
        state: RecurrentStateInputsPerDevice[Tensor, Tensor],
        capture_rows: Tensor | None,
        update_state: Tensor | None = None,
        verify_width: Tensor | None = None,
    ) -> tuple[
        TailOutputs,
        Tensor | None,
        tuple[MambaReplayCapture, ...],
    ]:
        recorder = TapRecorder(self.taps)
        h, replays = self.backbone(
            tokens,
            kv_collection,
            state,
            input_row_offsets,
            recorder,
            capture_rows,
            update_state,
            verify_width,
        )
        outputs = unified_tail(
            h,
            logit_rows,
            recorder,
            self.logits_head(),
            input_row_offsets=input_row_offsets,
        )
        hidden = outputs.hidden_states[0] if outputs.hidden_states else None
        return outputs, hidden, replays
