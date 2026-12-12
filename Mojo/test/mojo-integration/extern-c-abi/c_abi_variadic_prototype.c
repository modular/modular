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

#include <stdarg.h>
#include <stdint.h>

// Takes a count, then that many int64_t values, returns their sum + count
int64_t c_func_variadic_sum_ints(int count, ...) {
  va_list args;
  va_start(args, count);

  int64_t sum = 0;
  for (int i = 0; i < count; i++) {
    int64_t val = va_arg(args, int64_t);
    sum += val + 1; // Add 1 to each value
  }

  va_end(args);
  return sum;
}

struct Struct4 {
  uint8_t a, b, c, d;
};

struct Struct4 c_func_variadic_struct4(int marker, ...) {
  va_list args;
  va_start(args, marker);

  struct Struct4 s = va_arg(args, struct Struct4);
  s.a += 1;
  s.b += 1;
  s.c += 1;
  s.d += 1;

  va_end(args);
  return s;
}

struct Struct16 {
  uint64_t a;
  uint64_t b;
};

struct Struct16 c_func_variadic_struct16(int marker, ...) {
  va_list args;
  va_start(args, marker);

  struct Struct16 s = va_arg(args, struct Struct16);
  s.a += 1;
  s.b += 1;

  va_end(args);
  return s;
}

struct Struct17 {
  uint64_t a;
  uint64_t b;
  uint8_t c;
};

struct Struct17 c_func_variadic_struct17(int marker, ...) {
  va_list args;
  va_start(args, marker);

  // Large structs in variadic context are passed by pointer
  struct Struct17 s = va_arg(args, struct Struct17);
  s.a += 1;
  s.b += 1;
  s.c += 1;

  va_end(args);
  return s;
}

// Variadic inputs: int64_t, then double
double c_func_variadic_mixed(int count, ...) {
  va_list args;
  va_start(args, count);

  // First arg is int, second is double
  if (count >= 2) {
    int64_t i = va_arg(args, int64_t);
    double d = va_arg(args, double);
    va_end(args);
    return (double)(i + 1) + (d + 1.0);
  }

  va_end(args);
  return 0.0;
}
