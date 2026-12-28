// RUN: kgen-opt -allow-unregistered-dialect %s -verify-diagnostics -split-input-file

// expected-error @+2 {{'prop_chain' must have at least two operands}}
"some.op"() {
  b = #kgen.prop_chain<and, [#kgen.param.decl.ref<"a"> : !kgen.scalar<bool>]>
} : () -> ()

// -----

// COM: Operands parse as scalar bools, so a mistyped one fails to parse.
// expected-error @+2 {{attribute type different than expected: expected '!kgen.scalar<bool>', but got 'index'}}
"some.op"() {
  b = #kgen.prop_chain<or, [#kgen.param.decl.ref<"a"> : !kgen.scalar<bool>, #kgen.param.decl.ref<"n"> : index]>
} : () -> ()

// -----

// expected-error @+3 {{expected one of [and, or] for How a proposition chain joins its operands, got: xor}}
// expected-error @+2 {{failed to parse KGEN_PropositionChainAttr parameter 'kind'}}
"some.op"() {
  b = #kgen.prop_chain<xor, [#kgen.param.decl.ref<"a"> : !kgen.scalar<bool>, #kgen.param.decl.ref<"b"> : !kgen.scalar<bool>]>
} : () -> ()
