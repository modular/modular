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

#ifndef KGEN_KGENTOLLVM_TARGET_NVPTX_NVPTXLOWERING_H
#define KGEN_KGENTOLLVM_TARGET_NVPTX_NVPTXLOWERING_H

namespace M::KGEN {

class TargetLowering;

/// Returns the NVPTX lowering, for the NVPTX compiler plugin to hand to the
/// host.
const TargetLowering &getNVPTXLowering();

} // namespace M::KGEN

#endif // KGEN_KGENTOLLVM_TARGET_NVPTX_NVPTXLOWERING_H
