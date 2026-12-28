// RUN: kgen-opt -allow-unregistered-dialect %s | kgen-opt -allow-unregistered-dialect -verify-parameters | FileCheck %s

// COM: Extracting the scalar field lets a `Bool` conditional fold like its
// COM: scalar equivalent.

lit.struct.decl @B {
  lit.struct.field _mlir_value: !kgen.scalar<bool>
}

lit.struct.decl @I {
  lit.struct.field v: index
}

// CHECK-LABEL: @extract_cond
lit.fn @extract_cond<c: scalar<bool>, p: !lit.struct<@B>, q: !lit.struct<@B>, x: !lit.struct<@B>>() {
  // COM: A general ternary keeps the `cond`, with the access in each arm.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <cond(c, #lit.struct.extract<:!lit.struct<@B> p, "_mlir_value">, #lit.struct.extract<:!lit.struct<@B> q, "_mlir_value">)>
  kgen.param.constant: scalar<bool> = <#lit.struct.extract<:!lit.struct<@B> cond(c, p, q), "_mlir_value">>
  // COM: `p.__bool__() and q`, as emitted for `Bool` operands.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<and, [#lit.struct.extract<:!lit.struct<@B> p, "_mlir_value">, #lit.struct.extract<:!lit.struct<@B> q, "_mlir_value">]>>
  kgen.param.constant: scalar<bool> = <#lit.struct.extract<:!lit.struct<@B> cond(#lit.struct.extract<:!lit.struct<@B> p, "_mlir_value">, q, p), "_mlir_value">>
  // COM: `p or q`.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <#kgen.prop_chain<or, [#lit.struct.extract<:!lit.struct<@B> p, "_mlir_value">, #lit.struct.extract<:!lit.struct<@B> q, "_mlir_value">]>>
  kgen.param.constant: scalar<bool> = <#lit.struct.extract<:!lit.struct<@B> cond(#lit.struct.extract<:!lit.struct<@B> p, "_mlir_value">, p, q), "_mlir_value">>
  // COM: Preserve the original spelling of the field access when folding
  // COM: through sugar.
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <sugar_preserved(#lit.struct.extract<:!lit.struct<@B> x, "_mlir_value">, cond(c, #lit.struct.extract<:!lit.struct<@B> p, "_mlir_value">, #lit.struct.extract<:!lit.struct<@B> q, "_mlir_value">))>
  kgen.param.constant: scalar<bool> = <#lit.struct.extract<:!lit.struct<@B> sugar_alias(x, cond(c, p, q)), "_mlir_value">>
  // CHECK-NEXT: = kgen.param.constant: scalar<bool> = <sugar_preserved(#lit.struct.extract<:!lit.struct<@B> x, "_mlir_value">, #kgen.prop_chain<or, [c, #lit.struct.extract<:!lit.struct<@B> q, "_mlir_value">]>)>
  kgen.param.constant: scalar<bool> = <#lit.struct.extract<:!lit.struct<@B> sugar_alias(x, cond(c, #lit.struct<{_mlir_value = true}> : !lit.struct<@B>, q)), "_mlir_value">>
  hlcf.return
}

// COM: A field that is not a scalar bool stays outside the `cond`.
// CHECK-LABEL: @extract_cond_not_bool
lit.fn @extract_cond_not_bool<c: scalar<bool>, r: !lit.struct<@I>, s: !lit.struct<@I>>() {
  // CHECK-NEXT: = kgen.param.constant = <#lit.struct.extract<:!lit.struct<@I> cond(c, r, s), "v">>
  kgen.param.constant: index = <#lit.struct.extract<:!lit.struct<@I> cond(c, r, s), "v">>
  hlcf.return
}
