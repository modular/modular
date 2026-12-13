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

#include <stdint.h>

struct PtrInt32 {
  void *p;
  int32_t i;
};

struct PtrInt32 c_func_ptr_int32(struct PtrInt32 s) {
  s.p = (char *)s.p + 1;
  s.i += 1;
  return s;
}

struct ThreePtr {
  void *a;
  void *b;
  void *c;
};

struct ThreePtr c_func_three_ptr(struct ThreePtr s) {
  s.a = (char *)s.a + 1;
  s.b = (char *)s.b + 1;
  s.c = (char *)s.c + 1;
  return s;
}
