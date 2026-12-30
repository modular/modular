//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the MAX License:
// https://modular.com/legal/max-license
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//
// A `libamdhip64.so` that exports none of the HIP API, standing in for a ROCm
// runtime too old to have the symbols the HIP plugin needs.
//
//===----------------------------------------------------------------------===//

extern "C" __attribute__((visibility("default"))) void emptyHIPRuntime() {}
