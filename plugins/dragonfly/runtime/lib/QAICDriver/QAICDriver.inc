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
// This file lists QAIC driver functions along with their types. This is used
// by the QAICDriver which defines QAIC_FUNC macros and then include this to
// define wrappers, types, and so on, for all the QAIC APIs easily. The table
// itself is in qaic_sdk/QAicSdkFunctions.inc.
//
// To add a new QAIC API to the driver class, add an entry to that table in
// the format:
//
//     QAIC_FUNC(<API name>, <return type>, <parameter type>...)
//
// Note: For parameters it should be the type only, no parameter names.
//
//===----------------------------------------------------------------------===//

// No macro guards since this is meant to be included multiple times, but make
// sure QAIC_FUNC is defined.
#ifndef QAIC_FUNC
#error "QAICDriver.inc included without defining QAIC_FUNC"
#endif

// The qshmem entry points are optional: only qshmem-enabled overlay builds of
// the runtime library export them, and the stock SDK has none of them.
// Includers that treat missing symbols specially define QAIC_FUNC_OPTIONAL
// themselves; everyone else gets QAIC_FUNC behavior via the fallback below.
// `QAICDriver::hasQshmem()` is the availability gate; never call these
// wrappers when it returns false.
#ifndef QAIC_FUNC_OPTIONAL
#define QAIC_FUNC_OPTIONAL QAIC_FUNC
#define QAIC_FUNC_OPTIONAL_DEFAULTED
#endif

#include "qaic_sdk/QAicSdkFunctions.inc"

#ifdef QAIC_FUNC_OPTIONAL_DEFAULTED
#undef QAIC_FUNC_OPTIONAL
#undef QAIC_FUNC_OPTIONAL_DEFAULTED
#endif
