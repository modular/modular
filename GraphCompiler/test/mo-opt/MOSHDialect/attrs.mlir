// RUN: mo-opt --allow-unregistered-dialect %s -o %t
// RUN: mo-opt --allow-unregistered-dialect %t | FileCheck %s

// CHECK: kgen.generator @shape_attr_and_type() {
kgen.generator @shape_attr_and_type() {
  // CHECK: "foo.static"() {aa = #mosh<ape[1, 2, 3]> : !mosh.ape} : () -> !mosh.ape
  %0 = "foo.static"() {aa = #mosh<ape[1, 2, 3]> : !mosh.ape} : () -> !mosh.ape
  // CHECK: kgen.param.declare [[N:.*]] =
  kgen.param.declare N = <5>
  // CHECK: kgen.param.declare [[M:.*]] =
  kgen.param.declare M = <7>
  // CHECK: "foo.parametric"() {bb = #mosh<ape[[[N]], [[M]], 3]> : !mosh.ape} : () -> !mosh.ape
  %1 = "foo.parametric"() {bb = #mosh<ape[N, M, 3]> : !mosh.ape} : () -> !mosh.ape
  // CHECK: "foo.empty"() {cc = #mosh<ape[]> : !mosh.ape} : () -> !mosh.ape
  %2 = "foo.empty"() {cc = #mosh<ape[]> : !mosh.ape} : () -> !mosh.ape
  // CHECK: "foo.expression"() {dd = #mosh<ape[mul([[M]], [[N]]), [[N]]]> : !mosh.ape} : () -> !mosh.ape
  %3 = "foo.expression"() {dd = #mosh<ape[mul(M, N), N]> : !mosh.ape} : () -> !mosh.ape

  // CHECK: kgen.param.declare [[P:.*]]: !mosh.ape = <apply(:() -> !mosh.ape "mosh.foobar")>
  kgen.param.declare P: !mosh.ape = <apply(:() -> !mosh.ape "mosh.foobar")>

  // CHECK: kgen.param.declare [[S:.*]]: !mosh.ape = <[[[N]], 2, [[M]]]>
  kgen.param.declare S: !mosh.ape = <[N, 2, M]>
  hlcf.return
}
