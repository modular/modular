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
"""Configures the session that runs the framework's own tests.

That session imports the specimen suites to read the rows they declare. It
does not load the plugin, so it has to know the markers they use.
"""

from __future__ import annotations

import pytest
from test_common.endpoint_behavior.markers import register_markers


def pytest_configure(config: pytest.Config) -> None:
    register_markers(config)
