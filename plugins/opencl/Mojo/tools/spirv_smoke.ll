; A minimal OpenCL kernel that LLVM's SPIR-V backend lowers to a SPIR-V module.
target triple = "spirv64-unknown-unknown"

define spir_kernel void @store_one(ptr addrspace(1) %out) {
  store i32 1, ptr addrspace(1) %out, align 4
  ret void
}
