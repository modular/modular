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
"""Checks Muse Glimmer's role contracts and optional image tower."""

from unittest.mock import MagicMock, NonCallableMock

from max.graph.weights import Weights
from max.pipelines.architectures.muse_glimmer.model_config import (
    MuseGlimmerConfig,
)
from max.pipelines.architectures.muse_glimmer.modules import (
    MuseGlimmerDecoder,
    MuseGlimmerVision,
)
from max.pipelines.architectures.muse_glimmer.weight_adapters import (
    muse_glimmer_weight_rules,
)
from max.pipelines.lib import WeightTransform
from max.pipelines.lib.role_contracts import RowDecoderInputs, VisionInputs


def test_a_text_checkpoint_constructs_no_vision_tower() -> None:
    config = MuseGlimmerConfig.__new__(MuseGlimmerConfig)
    config.vision_config = None
    assert not MuseGlimmerVision.is_enabled(config)
    config.vision_config = NonCallableMock()
    assert MuseGlimmerVision.is_enabled(config)


def test_decoder_uses_semantic_fields_in_the_existing_tower_order() -> None:
    tokens, offsets, count, rows, embeddings, indices, cache = (
        NonCallableMock() for _ in range(7)
    )
    tail = NonCallableMock()
    model = MagicMock(return_value=tail)
    decoder = NonCallableMock(spec=MuseGlimmerDecoder, model=model)
    outputs = MuseGlimmerDecoder.forward(
        decoder,
        RowDecoderInputs(
            tokens=tokens,
            input_row_offsets=offsets,
            return_n_logits=count,
            logit_rows=rows,
            vision=VisionInputs(embeddings=embeddings, scatter_indices=indices),
            kv=(cache,),
        ),
    )
    # The tower projects the host's row indices in its old argument slot.
    model.assert_called_once_with(
        tokens, rows, offsets, embeddings, indices, cache
    )
    assert outputs is tail


def test_registered_weights_adapt_both_roles_without_cross_contamination() -> (
    None
):
    language = NonCallableMock(data=lambda: "language")
    vision = NonCallableMock(data=lambda: "vision")
    weights: dict[str, Weights] = {
        "model.language_model.embed_tokens.weight": language,
        "model.vision_tower.patch_embedder.position_embedding_table.weight": vision,
    }
    rules = muse_glimmer_weight_rules(NonCallableMock())
    assert WeightTransform(rules)(weights) == {
        "decoder.language_model.embed_tokens.weight": "language",
        "vision.vision_tower.patch_embedder.position_embedding_table": "vision",
    }
