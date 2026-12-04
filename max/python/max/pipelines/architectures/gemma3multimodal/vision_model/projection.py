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
"""Projects Gemma 3's vision output into the text width."""

from __future__ import annotations

from collections.abc import Iterable

from max.dtype import DType
from max.graph import (
    DeviceRef,
    ShardingStrategy,
    TensorValue,
    Weight,
    ops,
)
from max.graph.ops import avg_pool2d
from max.nn.legacy.layer import Module, Shardable
from max.nn.legacy.linear import Linear
from max.pipelines.architectures.gemma_common.layers.rms_norm import (
    Gemma3RMSNorm,
)

from ..model_config import Gemma3ForConditionalGenerationConfig


class Gemma3MultiModalProjector(Module, Shardable):
    """Projects vision encoder outputs to text embedding space."""

    def __init__(
        self,
        config: Gemma3ForConditionalGenerationConfig,
        device: DeviceRef | None = None,
    ):
        """Prepare the normalisation and projection weights based on config."""
        super().__init__()

        self.config = config
        self.device = device if device is not None else config.devices[0]

        vision_dtype = DType.bfloat16

        self.mm_input_projection_weight = Weight(
            "mm_input_projection_weight",
            dtype=vision_dtype,
            shape=(
                config.vision_config.hidden_size,
                config.text_config.hidden_size,
            ),
            device=self.device,
        )

        self.mm_soft_emb_norm = Gemma3RMSNorm(
            config.vision_config.hidden_size,
            eps=config.vision_config.layer_norm_eps,
            dtype=vision_dtype,
        )

        self.patches_per_image = int(
            config.vision_config.image_size // config.vision_config.patch_size
        )

        self.tokens_per_side = int(config.mm_tokens_per_image**0.5)
        self.kernel_size = self.patches_per_image // self.tokens_per_side

    def __call__(self, vision_outputs: TensorValue) -> TensorValue:
        """Pools the vision output and projects it into the text width.

        The config's ``mm_pooling_kernel_size`` sets the pooling window.
        """
        batch_size, _, seq_length = vision_outputs.shape

        transposed_vision_outputs = vision_outputs.transpose(1, 2)

        reshaped_vision_outputs = ops.reshape(
            transposed_vision_outputs,
            [
                batch_size,
                seq_length,
                self.patches_per_image,
                self.patches_per_image,
            ],
        )

        # reshape to 0 2 3 1 NHWL (or NHWC) for avg pool
        reshaped_vision_outputs = ops.permute(
            reshaped_vision_outputs, [0, 2, 3, 1]
        )
        pooled_vision_outputs = avg_pool2d(
            input=reshaped_vision_outputs,
            kernel_size=(self.kernel_size, self.kernel_size),
            stride=self.kernel_size,
        )

        pooled_vision_outputs = ops.permute(pooled_vision_outputs, [0, 3, 1, 2])
        pooled_vision_outputs = pooled_vision_outputs.flatten(2)
        pooled_vision_outputs = pooled_vision_outputs.transpose(1, 2)

        normed_vision_outputs = self.mm_soft_emb_norm(pooled_vision_outputs)

        projected_vision_outputs = (
            normed_vision_outputs @ self.mm_input_projection_weight
        )

        image_hidden_states = ops.flatten(
            projected_vision_outputs, start_dim=0, end_dim=1
        )

        return image_hidden_states

    @property
    def sharding_strategy(self) -> ShardingStrategy | None:
        """How the projection weight is split across devices."""
        return self.mm_input_projection_weight.sharding_strategy

    @sharding_strategy.setter
    def sharding_strategy(self, strategy: ShardingStrategy) -> None:
        self.mm_input_projection_weight.sharding_strategy = strategy
        self.mm_soft_emb_norm.weight.sharding_strategy = strategy

    def shard(
        self, devices: Iterable[DeviceRef]
    ) -> list[Gemma3MultiModalProjector]:
        """Splits the projection weight across ``devices``."""
        assert self.sharding_strategy

        projection_weight_shards = self.mm_input_projection_weight.shard(
            devices
        )
        norm_weight_shards = self.mm_soft_emb_norm.weight.shard(devices)

        shards = []
        for device, proj_weight_shard, norm_weight_shard in zip(
            devices,
            projection_weight_shards,
            norm_weight_shards,
            strict=True,
        ):
            sharded = Gemma3MultiModalProjector(self.config, device)

            sharded.mm_input_projection_weight = proj_weight_shard
            sharded.mm_soft_emb_norm.weight = norm_weight_shard

            shards.append(sharded)

        return shards


class Gemma3VisionMLP(Module):
    """Two-layer MLP with GELU activation for vision encoder."""

    def __init__(
        self,
        config: Gemma3ForConditionalGenerationConfig,
        device: DeviceRef | None = None,
    ):
        super().__init__()
        self.config = config
        self.hidden_size = config.vision_config.hidden_size
        self.intermediate_size = config.vision_config.intermediate_size
        self.device = device if device is not None else config.devices[0]

        vision_dtype = DType.bfloat16

        self.fc1 = Linear(
            self.hidden_size,
            self.intermediate_size,
            dtype=vision_dtype,
            device=self.device,
            has_bias=True,
        )

        self.fc2 = Linear(
            self.intermediate_size,
            self.hidden_size,
            dtype=vision_dtype,
            device=self.device,
            has_bias=True,
        )

    def __call__(self, x: TensorValue):
        """Runs the vision MLP.

        The hidden states expand to the intermediate width, pass through a GELU,
        and come back to the hidden width.
        """
        x = self.fc1(x)
        x = ops.gelu(x, self.config.vision_config.hidden_act)
        x = self.fc2(x)
        return x

    @property
    def sharding_strategy(self) -> ShardingStrategy | None:
        """How the MLP's weights are split across devices."""
        return self.fc1.sharding_strategy

    @sharding_strategy.setter
    def sharding_strategy(self, strategy: ShardingStrategy) -> None:
        self.fc1.sharding_strategy = strategy
        self.fc2.sharding_strategy = strategy

    def shard(self, devices: Iterable[DeviceRef]) -> list[Gemma3VisionMLP]:
        """Splits the MLP's weights across ``devices``."""
        assert self.sharding_strategy

        fc1_shards = self.fc1.shard(devices)
        fc2_shards = self.fc2.shard(devices)

        shards = []
        for device, fc1_shard, fc2_shard in zip(
            devices,
            fc1_shards,
            fc2_shards,
            strict=True,
        ):
            sharded = Gemma3VisionMLP(self.config, device)

            sharded.fc1 = fc1_shard
            sharded.fc2 = fc2_shard

            shards.append(sharded)

        return shards
