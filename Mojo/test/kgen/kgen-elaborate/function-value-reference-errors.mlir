// RUN: kgen-opt %s -elaborate-generators="max-depth=8 use-parametric-interpret=false" --asyncrt-single-thread -verify-diagnostics -o /dev/null

// A referenced function that fails to elaborate fails every function that
// references it, with the same note. On one thread, `@first_reference` finds
// `@broken` still elaborating and gets its error through the dependency.
// `@second_reference` first waits on `@gate`, which runs after `@broken`, so
// it finds `@broken` already failed.

// expected-note @below @times(2) {{function instantiation failed}}
kgen.generator @broken() {
  // expected-note @below @times(2) {{constraint failed: nope}}
  kgen.param.assert <false>, "nope"
  hlcf.return
}

kgen.generator @gate() -> index {
  %0 = kgen.param.constant = <1>
  hlcf.return %0 : index
}

// expected-error @below {{function instantiation failed}}
kgen.generator export @first_reference() {
  // expected-note @below {{call expansion failed}}
  kgen.param.constant: () -> () = <@broken>
  hlcf.return
}

// expected-error @below {{function instantiation failed}}
kgen.generator export @second_reference() {
  kgen.param.apply v = [() -> index: @gate]()
  // expected-note @below {{call expansion failed}}
  kgen.param.constant: () -> () = <@broken>
  hlcf.return
}

// A function value that names a deeper instance of its own generator hits the
// same depth limit as a call does.

// expected-note @below @times(9) {{function instantiation failed}}
// expected-note-re @below {{elaborator expansion is {{[0-9]+}} levels deep - infinite recursion?}}
// expected-note-re @below @times(8) {{error recurses {{[0-9]+}} times}}
// expected-note @below @times(8) {{remaining errors after}}
kgen.generator @grow<x: index>() {
  // expected-note @below @times(8) {{call expansion failed with parameter value(s)}}
  kgen.param.constant: () -> () = <@grow<add(x, 1)>>
  hlcf.return
}

// expected-error @below {{function instantiation failed}}
kgen.generator export @start_growing() {
  // expected-note @below {{call expansion failed with parameter value(s): ("x": 0)}}
  kgen.param.constant: () -> () = <@grow<:index 0>>
  hlcf.return
}
