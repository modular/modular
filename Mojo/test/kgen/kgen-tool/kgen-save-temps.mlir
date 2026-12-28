// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: kgen %s --emit=object -o %t_my_kernel.o --save-temps --temps-dir=%t.dir/temps
// COM: Check the save tmp files.
// RUN: find %t.dir -type f -name "*.s" -print -quit | xargs cat | FileCheck %s -check-prefix=ASM
// RUN: find %t.dir -type f -name "*.pre-split.*.ll" -print -quit | xargs cat | FileCheck %s -check-prefix=PRESPLIT

kgen.func export @my_exported_kernel(%arg0: f32) cabi -> f32 {
  hlcf.return %arg0 : f32
}

kgen.func export @noop() {
  hlcf.return
}

// ASM-DAG: .section

// PRESPLIT-LABEL: ; ModuleID = 'kgen-save-temps.mlir'
// PRESPLIT-DAG: define dso_local float @my_exported_kernel(float noundef %0) #0
// PRESPLIT-DAG: define dso_local void @noop() #0
