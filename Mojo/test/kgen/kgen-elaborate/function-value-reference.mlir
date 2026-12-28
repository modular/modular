// RUN: kgen-opt %s -elaborate-generators="use-parametric-interpret=false" | FileCheck %s

// A function used as a value needs only the callee's concrete name, so the
// elaborator does not wait for the callee to finish. Recursion that runs
// through the referenced function is then ordinary recursion, as it is
// through a call.

// CHECK-LABEL: kgen.func @"ping,x=1"
// CHECK: constant: () -> () = <@"pong,x=1">
kgen.generator @ping<x: index>() {
  kgen.param.constant: () -> () = <@pong<x>>
  hlcf.return
}

// CHECK-LABEL: kgen.func @"pong,x=1"
// CHECK: kgen.call @"ping,x=1"
kgen.generator @pong<x: index>() {
  kgen.call @ping<x>() : () -> ()
  hlcf.return
}

kgen.generator export @recurse_through_value() {
  kgen.call @ping<:index 1>() : () -> ()
  hlcf.return
}

// The first constant registers `@"seven,x=7"` without waiting for it. The
// comptime call then reaches it by its concrete name, and must wait for it
// before it runs it.

kgen.generator @seven<x: index>() -> index {
  %0 = kgen.param.constant = <x>
  hlcf.return %0 : index
}

// CHECK-LABEL: kgen.func export @value_then_comptime_call
// CHECK: constant: () -> index = <@"seven,x=7">
// CHECK: constant = <7>
kgen.generator export @value_then_comptime_call() -> index {
  kgen.param.constant: () -> index = <@seven<:index 7>>
  %0 = kgen.param.constant = <apply(:() -> index @"seven,x=7")>
  hlcf.return %0 : index
}

// The smallest cycle: a generator that references itself by value.

// CHECK-LABEL: kgen.func @"self,x=1"
// CHECK: constant: () -> () = <@"self,x=1">
kgen.generator @self<x: index>() {
  kgen.param.constant: () -> () = <@self<x>>
  hlcf.return
}

kgen.generator export @reference_self() {
  kgen.call @self<:index 1>() : () -> ()
  hlcf.return
}

// A function value forwarded as a parameter and referenced again in the
// callee, where `back` calls back into the generator that forwarded it.

// CHECK-LABEL: kgen.func @"helper,f=back<1>"
// CHECK: constant: () -> () = <@"back,x=1">
kgen.generator @helper<f: () -> ()>() {
  kgen.param.constant: () -> () = <f>
  hlcf.return
}

// CHECK-LABEL: kgen.func @"forward,x=1"
// CHECK: kgen.call @"helper,f=back<1>"
kgen.generator @forward<x: index>() {
  kgen.param.declare g: () -> () = <@back<x>>
  kgen.call @helper<g>() : () -> ()
  hlcf.return
}

// CHECK-LABEL: kgen.func @"back,x=1"
// CHECK: kgen.call @"forward,x=1"
kgen.generator @back<x: index>() {
  kgen.call @forward<x>() : () -> ()
  hlcf.return
}

kgen.generator export @forward_value() {
  kgen.call @forward<:index 1>() : () -> ()
  hlcf.return
}

// A function value that names an unfinished instance by its concrete name
// does not wait for it either.

// CHECK-LABEL: kgen.func @"by_name,x=1"
// CHECK: constant: () -> () = <@"called_back,x=1">
kgen.generator @by_name<x: index>() {
  kgen.call @called_back<x>() : () -> ()
  kgen.param.constant: () -> () = <@"called_back,x=1">
  hlcf.return
}

// CHECK-LABEL: kgen.func @"called_back,x=1"
// CHECK: kgen.call @"by_name,x=1"
kgen.generator @called_back<x: index>() {
  kgen.call @by_name<x>() : () -> ()
  hlcf.return
}

kgen.generator export @reference_by_concrete_name() {
  kgen.call @by_name<:index 1>() : () -> ()
  hlcf.return
}
