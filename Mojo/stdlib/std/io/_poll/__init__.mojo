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
"""Provides pollers, which wait until descriptors can be read or written.

A poller is the lowest layer of an event loop. It reports which of its
registered descriptors became ready.
"""

from .poller import (
    DetachedRegistration,
    Event,
    Interest,
    PollEvents,
    PollMode,
    Poller,
    Registration,
    max_capacity,
)
