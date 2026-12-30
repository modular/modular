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
"""MAX Serve's tokenizer for MiMo-V2, which takes text only."""

from max.pipelines.lib import TextTokenizer


class MiMoV2Tokenizer(TextTokenizer):
    """Tokenizes text; MAX Serve takes no images or video for MiMo-V2.

    A serving engine encodes MiMo-V2's media through the artifact's
    preprocessing and vision graphs. The caps of zero make MAX Serve refuse
    a request that carries media, and tell its memory ledger that no step
    runs the vision tower.
    """

    max_images_per_request = 0
    max_videos_per_request = 0
