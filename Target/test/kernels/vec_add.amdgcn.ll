; c[i] = a[i] + b[i] for i < n, the HIP plugin's test kernel. It is
; hand-written LLVM IR, so the build needs no HIP toolchain; `:vec_add_hsaco`
; compiles it for each GPU, which sets the target triple. Its signature in
; HIP, with the global index computed in 32 bits:
;
;   extern "C" __global__ void vec_add(const float *a, const float *b,
;                                      float *c, long n);

define amdgpu_kernel void @vec_add(ptr addrspace(1) noalias readonly %a,
                                   ptr addrspace(1) noalias readonly %b,
                                   ptr addrspace(1) noalias %c, i64 %n) {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %block = call i32 @llvm.amdgcn.workgroup.id.x()
  ; `workgroup_size_x` of the HSA kernel dispatch packet.
  %dispatch = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()
  %sizeAddr = getelementptr inbounds i8, ptr addrspace(4) %dispatch, i64 4
  %size16 = load i16, ptr addrspace(4) %sizeAddr, align 4
  %size = zext i16 %size16 to i32
  %base = mul i32 %block, %size
  %idx32 = add i32 %base, %tid
  %idx = zext i32 %idx32 to i64
  %inRange = icmp slt i64 %idx, %n
  br i1 %inRange, label %body, label %exit

body:
  %aAddr = getelementptr inbounds float, ptr addrspace(1) %a, i64 %idx
  %bAddr = getelementptr inbounds float, ptr addrspace(1) %b, i64 %idx
  %cAddr = getelementptr inbounds float, ptr addrspace(1) %c, i64 %idx
  %av = load float, ptr addrspace(1) %aAddr, align 4
  %bv = load float, ptr addrspace(1) %bAddr, align 4
  %sum = fadd float %av, %bv
  store float %sum, ptr addrspace(1) %cAddr, align 4
  br label %exit

exit:
  ret void
}

declare i32 @llvm.amdgcn.workitem.id.x()
declare i32 @llvm.amdgcn.workgroup.id.x()
declare ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()
