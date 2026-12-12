//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//

#ifndef KGEN_COMPILER_TARGET_NVPTX_NVPTXBACKEND_H
#define KGEN_COMPILER_TARGET_NVPTX_NVPTXBACKEND_H

namespace M::KGEN {

class TargetBackend;

/// Returns the NVPTX backend, for the NVPTX compiler plugin to hand to the
/// host.
const TargetBackend &getNVPTXBackend();

} // namespace M::KGEN

#endif // KGEN_COMPILER_TARGET_NVPTX_NVPTXBACKEND_H
