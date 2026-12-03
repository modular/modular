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
// C ABI variadic function tests for integers narrower than int.
// Mojo tests: test_variadic_promoted_ints.mojo

#include <stdarg.h>
#include <stdint.h>

// Variadic inputs: `count` values of char, short or _Bool. The caller promotes
// each to int, so each is read as an int and written to `out`.
void c_func_variadic_promoted_ints(int32_t *out, int count, ...) {
  va_list args;
  va_start(args, count);
  for (int i = 0; i < count; i++)
    out[i] = va_arg(args, int);
  va_end(args);
}
