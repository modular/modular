// RUN: kgen-opt %s -verify-parameters -verify-diagnostics -split-input-file -o /dev/null

// This tests verification errors which are not enabled in production builds
// UNSUPPORTED: production

lit.fn @im_a_func() {
  hlcf.return
}

lit.fn @struct_attr() {
  // expected-error @below {{invalid symbol use within this operator}}
  // expected-error @below {{struct attribute type @im_a_func does not refer to a struct declaration}}
  kgen.param.constant: @im_a_func = <#lit.struct<{}>>
  hlcf.return
}

// -----

lit.fn @invalid_try_handler() {
  lit.try "try0" {
    // expected-error @below {{'lit.try.raise' op handler index is out of range}}
    lit.try.raise "try0" handler 1
  } except {
    lit.try.yield
  } else {
    lit.try.yield
  }
  hlcf.return
}

// -----

// expected-note @below {{see struct declaration here}}
lit.struct.decl @TwoFields {
  lit.struct.field a : index
  lit.struct.field b : index
}

lit.fn @struct_attr() {
  // expected-error @below {{invalid symbol use within this operator}}
  // expected-error @below {{struct declaration expected 2 fields but struct attribute has 0}}
  kgen.param.constant: @TwoFields = <#lit.struct<{}>>
  hlcf.return
}

// -----

// expected-note @below {{see struct declaration here}}
lit.struct.decl @TwoFields {
  lit.struct.field a : index
  lit.struct.field b : index
}

lit.fn @struct_attr() {
  // expected-error @below {{invalid symbol use within this operator}}
  // expected-error @below {{struct attribute field name "c" at position #1 does not match the name "b" in the struct declaration}}
  kgen.param.constant: @TwoFields = <#lit.struct<{a = 1, c = 2}>>
  hlcf.return
}

// -----

// expected-note @below {{see struct declaration here}}
lit.struct.decl @ParamField<ty: type> {
  lit.struct.field a : !kgen.param<ty>
}

lit.fn @struct_attr() {
  // expected-error @below {{invalid symbol use within this operator}}
  // expected-error @below {{struct attribute field #0 has type 'index' but corresponding struct field "a" expected 'i1'}}
  kgen.param.constant: @ParamField<:type i1> = <#lit.struct<{a = 5}>>
  hlcf.return
}

// -----

lit.struct.decl @ParamField<ty: type> {
  lit.struct.field a : !kgen.param<ty>
}

lit.fn @struct_attr() {
  // expected-error @below {{'kgen.param.constant' op invalid use of parameter with no declaration "A"}}
  kgen.param.constant: @ParamField<:type i1> = <#lit.struct<{a: i1 = A}>>
  hlcf.return
}

// -----

lit.fn @empty_origins() {
  // expected-error @below {{requires at least one read-only origin}}
  lit.access.scope readonly [] {
    lit.access.yield
  }
  hlcf.return
}

// -----

lit.fn @region_arguments[mut a]() {
  // expected-error @below {{region should have no arguments}}
  lit.access.scope readonly [mut a] {
  ^bb0(%arg: i32):
    lit.access.yield
  }
  hlcf.return
}

// -----

lit.fn @yield_mismatch[mut a](%input: i32) {
  // expected-note @below {{to end of parent operation here}}
  %result = lit.access.scope readonly [mut a] -> i64 {
    // expected-error @below {{branch input #0 has type 'i32' but target expected 'i64'}}
    lit.access.yield %input : i32
  }
  hlcf.return
}

// -----

lit.fn @non_origin() {
  // expected-error @below {{expected a read-only origin}}
  lit.access.scope readonly [42 : index] {
    lit.access.yield
  }
  hlcf.return
}

// -----

// expected-error @below {{access root references undeclared parameter "missing"}}
lit.fn @invalid_access_root<origin: origin<true>>(%arg: index) accesses[mut missing: []] {
  hlcf.return
}

// -----

// expected-error @below {{origin has multiple refined access sets}}
lit.fn @conflicting_access_sets<origin: origin<true>>(%arg: index) accesses[mut origin: [], mut origin: [mut origin]] {
  hlcf.return
}

// -----

// expected-error @below {{origin has multiple refined access sets}}
lit.fn @duplicate_access_sets<origin: origin<true>>(%arg: index) accesses[mut origin: [], mut origin: []] {
  hlcf.return
}
