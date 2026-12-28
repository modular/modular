// RUN: rm -rf %t.cache
// RUN: env MODULAR_CACHE_DIR=%t.cache kgen %s -emit=asm --num-threads=2 --target-triple=x86_64-unknown-linux -o %t.s
// RUN: FileCheck %s --check-prefix=KEPT --implicit-check-not='{{^}}kept:' --input-file=%t.s
// RUN: FileCheck %s --check-prefix=HELPER --implicit-check-not='{{^}}helper:' --input-file=%t.s

// Check deterministic code generation when thread count is fixed with module splits.
//
// When several slices define the same function, the highest-numbered slice
// that still defines the function after optimization emits the function. This
// test makes slice 2's copy of @kept differ from the copies in slices 0 and 1.
// The checks at the end verify that the output holds slice 2's copy of @kept.
//
//   slice  defines before optimization  defines after optimization
//   0      @a0, @kept, @helper          @a0, @kept, @helper
//   1      @a1, @kept, @helper          @a1, @kept, @helper
//   2      @a2, @kept, @helper          @a2, @kept
//   3      @tail                        @tail
//
// Slice 2 emits @kept. Slice 2 deletes @helper, so slice 1 emits @helper.

// @tail is large to keep a copy of @helper and @kept in each of slices 0, 1
// and 2. With a small @tail, the split can move @helper and @kept into new
// slices and remove their copies from slices 0, 1 and 2. See
// `pickOutlineRoots` in SplitPlanner.cpp.
kgen.func @tail(%x: index) inline<4 : index> {
  pop.external_call @sink(%x) : (index) -> ()
  pop.external_call @sink(%x) : (index) -> ()
  pop.external_call @sink(%x) : (index) -> ()
  pop.external_call @sink(%x) : (index) -> ()
  pop.external_call @sink(%x) : (index) -> ()
  pop.external_call @sink(%x) : (index) -> ()
  pop.external_call @sink(%x) : (index) -> ()
  pop.external_call @sink(%x) : (index) -> ()
  hlcf.return
}

// `llvm.no_unwind` differs from the attributes of @kept, @a0 and @a1, so KGEN
// does not inline @helper before the split.
kgen.func @helper(%x: index) <fnAttrs = {llvm.no_unwind = unit}> {
  kgen.call @tail(%x) : (index) -> ()
  kgen.call @tail(%x) : (index) -> ()
  hlcf.return
}

// @kept has `llvm.minsize`, so LLVM inlines @helper into @kept only in slice 2,
// where @kept is the only caller of @helper. Slice 2 then deletes its copy of
// @helper.
kgen.func @kept(%x: index) inline<4 : index> <fnAttrs = {llvm.minsize = unit}> {
  kgen.call @helper(%x) : (index) -> ()
  kgen.call @tail(%x) : (index) -> ()
  hlcf.return
}

kgen.func export @a0(%x: index) {
  kgen.call @kept(%x) : (index) -> ()
  kgen.call @helper(%x) : (index) -> ()
  hlcf.return
}

kgen.func export @a1(%x: index) {
  kgen.call @kept(%x) : (index) -> ()
  kgen.call @helper(%x) : (index) -> ()
  hlcf.return
}

kgen.func export @a2(%x: index) {
  kgen.call @kept(%x) : (index) -> ()
  hlcf.return
}

// Slice 2's copy is the only copy of @kept without a call to @helper. The
// emitted @kept must have no call to @helper.
// KEPT:      {{^}}kept:
// KEPT-NOT:  helper
// KEPT:      {{^}}.Lfunc_end

// @helper is emitted once.
// HELPER:    {{^}}helper:
