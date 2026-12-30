// RUN: kgen-opt %s -split-input-file -elaborate-generators="use-parametric-interpret=false" -verify-diagnostics=only-expected | FileCheck %s
// RUN: kgen-opt %s -split-input-file -elaborate-generators="use-parametric-interpret=true" -verify-diagnostics=only-expected | FileCheck %s

// The elaborators report the failed instantiation at different ops, so the
// runs check only the expected diagnostics.

// A missing witness is not an error when the rest of the expression folds
// without it, even when the lookup is evaluated before its guard.
// Related to MOCO-5669.

#has_flag = #kgen.type<typevalue<#kgen.trait_ref<[@HasFlag]>>, type> : !kgen.type
#flagged = #kgen.type<typevalue<#kgen.genref<@Flagged>>, struct<() memoryOnly>> : !kgen.type
#not_flagged = #kgen.type<typevalue<#kgen.genref<@NotFlagged>>, struct<() memoryOnly>> : !kgen.type

kgen.struct.generator @Flagged = struct_inst<"Flagged" memoryOnly> {
  kgen.conformance @HasFlag {
    kgen.witness "flag" : scalar<bool> = true
  }
}

kgen.struct.generator @NotFlagged = struct_inst<"NotFlagged" memoryOnly>

// Lowered from:
//   struct GuardedRP[T: AnyType](
//       RegisterPassable
//       where (conforms_to(T, HasFlag) and downcast[T, HasFlag].flag)
//   ):
//       var x: Int
//
//   def guarded_type[T: AnyType]():
//       sink[GuardedRP[T]]()
// The guard is part of the struct layout type that the call passes.
kgen.struct.generator @GuardedRP<T: type> = struct_inst<"GuardedRP"[T]<:type T>(x: index) memoryOnly(to_builtin(:scalar<bool> not(and(#kgen.get_witness<T, @HasFlag, "flag">, conforms_to(:type T, :type #has_flag)))))> {
  kgen.conformance @RegisterPassable {
  } where #kgen.constraint<and(#kgen.get_witness<T, @HasFlag, "flag">, conforms_to(:type T, :type #has_flag)), loc(unknown)>
}

kgen.generator @sink<U: type>() -> !kgen.none {
  %none = kgen.param.constant: none = <#kgen.none>
  hlcf.return %none : !kgen.none
}

// CHECK-LABEL: kgen.func @"guarded_type,T={{.*}}<NotFlagged>
// CHECK-NEXT:    kgen.call tail @"sink,U={{.*}}GuardedRP,T={{.*}}<NotFlagged>{{.*}}struct<(index) memoryOnly>]"
kgen.generator @guarded_type<T: type>() -> !kgen.none {
  %0 = kgen.call tail @sink<:type #kgen.type<typevalue<#kgen.genref<@GuardedRP<:type T>>>, struct<(index) memoryOnly(to_builtin(:scalar<bool> not(and(#kgen.get_witness<T, @HasFlag, "flag">, conforms_to(:type T, :type #has_flag)))))>>>() : () -> !kgen.none
  %none = kgen.param.constant: none = <#kgen.none>
  hlcf.return %none : !kgen.none
}

// The same guard as a value, the form a `where` clause takes once its
// clauses are sorted. Unlike the struct case, no type holds the result.

// CHECK-LABEL: kgen.func @"guarded,T={{.*}}<Flagged>
// CHECK-NEXT:    kgen.param.constant: scalar<bool> = <true>
// CHECK-LABEL: kgen.func @"guarded,T={{.*}}<NotFlagged>
// CHECK-NEXT:    kgen.param.constant: scalar<bool> = <false>
kgen.generator @guarded<T: type>() -> !kgen.scalar<bool> {
  %0 = kgen.param.constant: scalar<bool> = <and(#kgen.get_witness<T, @HasFlag, "flag">, conforms_to(:type T, :type #has_flag))>
  hlcf.return %0 : !kgen.scalar<bool>
}

// An `or` guard is True for a type that fails the check, so the lookup does
// not matter either.

// CHECK-LABEL: kgen.func @"guarded_or,T={{.*}}<NotFlagged>
// CHECK-NEXT:    kgen.param.constant: scalar<bool> = <true>
kgen.generator @guarded_or<T: type>() -> !kgen.scalar<bool> {
  %0 = kgen.param.constant: scalar<bool> = <or(#kgen.get_witness<T, @HasFlag, "flag">, not(conforms_to(:type T, :type #has_flag)))>
  hlcf.return %0 : !kgen.scalar<bool>
}

kgen.generator export @use_guarded() {
  kgen.call @guarded<:type #not_flagged>() : () -> !kgen.scalar<bool>
  kgen.call @guarded<:type #flagged>() : () -> !kgen.scalar<bool>
  kgen.call @guarded_or<:type #not_flagged>() : () -> !kgen.scalar<bool>
  kgen.call @guarded_type<:type #not_flagged>() : () -> !kgen.none
  hlcf.return
}

// -----

// A missing witness is an error when the rest of the expression does not
// fold without it.

#other = #kgen.type<typevalue<#kgen.trait_ref<[@Other]>>, type> : !kgen.type
#not_flagged = #kgen.type<typevalue<#kgen.genref<@NotFlagged>>, struct<() memoryOnly>> : !kgen.type

kgen.struct.generator @NotFlagged = struct_inst<"NotFlagged" memoryOnly> {
  kgen.conformance @Other {}
}

kgen.generator @unguarded<T: type>() -> !kgen.scalar<bool> {
  // expected-note @below {{struct 'NotFlagged' does not have witness table for trait 'HasFlag'}}
  %0 = kgen.param.constant: scalar<bool> = <and(#kgen.get_witness<T, @HasFlag, "flag">, conforms_to(:type T, :type #other))>
  hlcf.return %0 : !kgen.scalar<bool>
}

kgen.generator export @use_unguarded() {
  kgen.call @unguarded<:type #not_flagged>() : () -> !kgen.scalar<bool>
  hlcf.return
}
