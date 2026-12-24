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
"""Provides standard library APIs that are still under design.

New APIs start here so that people can try them and give feedback while their
design is still changing. Nothing here is stable: any API can be renamed,
changed, moved, or removed in any release, without a deprecation cycle. Don't
rely on these APIs in production code, or in libraries and other code that
people depend on. Use them only in experiments and prototypes.

APIs don't stay here forever. There's no set number of releases, but each API's
time here is limited: it either moves into the rest of the standard library
when its design settles, or it's removed. The table below lists every API here
and the Mojo release that added it, so you can see how long each one has been
experimental.

| API           | Import from                                | Added in |
|---------------|--------------------------------------------|----------|
| `Mutex`       | `std.experimental.sync`                    | 1.3      |
| `LockGuard`   | `std.experimental.sync.mutex`              | 1.3      |
| `TCPListener` | `std.experimental.net.blocking`            | 1.3      |
| `TCPSocket`   | `std.experimental.net.blocking`            | 1.3      |
| `TCPStream`   | `std.experimental.net.blocking`            | 1.3      |
| `NoDelay`     | `std.experimental.net.blocking.tcp.option` | 1.3      |
| `KeepAlive`   | `std.experimental.net.blocking.tcp.option` | 1.3      |
"""
