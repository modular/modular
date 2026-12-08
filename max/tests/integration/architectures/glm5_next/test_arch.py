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
"""GLM-5.3-Flash's registration: Mach serves it from the pipeline's export."""

from __future__ import annotations

import json
from pathlib import Path

from max.pipelines.architectures.glm5_next.arch import glm5_next_arch
from max.pipelines.architectures.mtp_glm5_next.arch import (
    mtp_glm5_next_draft_arch,
)
from max.pipelines.lib import ServeEngine


def test_only_mach_serves_glm_5_3_flash() -> None:
    assert glm5_next_arch.engine is ServeEngine.MACH_ONLY
    assert mtp_glm5_next_draft_arch.engine is ServeEngine.MACH_ONLY


def test_names_its_own_format_spec() -> None:
    document = glm5_next_arch.format_spec
    assert isinstance(document, Path)
    assert document.parent.name == "glm5_next"
    spec = json.loads(document.read_text())
    assert spec["format"] == "formatspec.spec"
    assert spec["argument_syntax"] == "glm_xml"
