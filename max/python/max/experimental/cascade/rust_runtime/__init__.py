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
"""Cascade runtime written in Rust that runs workers in this process.

:py:mod:`.local_rust_runtime` holds the Python ``RustRuntime`` over the
``local_rust_runtime_core`` extension. :py:mod:`.adder` and
:py:mod:`.tokenizer` declare the interfaces of the built-in Rust workers.
"""
