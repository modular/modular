// RUN: kgen-opt -sccp -allow-unregistered-dialect %s | FileCheck %s

// CHECK-LABEL: @loop_generates_constant
kgen.func @loop_generates_constant() -> (index, index) {
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2

  %0 = index.add %idx1, %idx2
  %1 = index.mul %0, %0

  // CHECK: [[FALSE:%.*]] = kgen.param.constant: scalar<bool> = <false>
  // CHECK-DAG: [[IDX11:%.*]] = index.constant 11
  // CHECK-DAG: [[IDX9:%.*]] = index.constant 9
  // CHECK-DAG: [[IDX3:%.*]] = index.constant 3
  // CHECK-DAG: [[IDX2:%.*]] = index.constant 2
  // CHECK-DAG: [[IDX1:%.*]] = index.constant 1
  // CHECK-DAG: [[IDX0:%.*]] = index.constant 0

  // The result of this loop will be 2
  %2 = hlcf.loop(%arg0 = %idx0: index) -> index {
    // CHECK: index.cmp
    %3 = index.cmp slt(%arg0, %idx2)
    %b3 = pop.cast_from_builtin %3 : i1 to !kgen.scalar<bool>
    hlcf.if %b3 {
      hlcf.yield
    } else {
      %4 = index.add %arg0, %1
      hlcf.break %4: index
    }
    %5 = index.add %arg0, %idx1
    hlcf.continue %5 : index
  }

  // COM: %2 will be a constant, so this cmp result will be a constant
  // CHECK-NOT: index.cmp
  %6 = index.cmp slt(%2, %idx2)
  %b6 = pop.cast_from_builtin %6 : i1 to !kgen.scalar<bool>

  // CHECK: [[V1:%.*]] = hlcf.if [[FALSE]]
  %7 = hlcf.if %b6 -> index {
    hlcf.yield %idx0: index
  } else {
    // CHECK: hlcf.yield [[IDX9]]
    hlcf.yield %1: index
  }

  // CHECK: hlcf.return [[IDX11]], [[IDX9]]
  hlcf.return %2, %7 : index, index
}

// CHECK-LABEL: @not_much_can_be_known
kgen.func @not_much_can_be_known(%cond: !kgen.scalar<bool>) -> (index, index) {
  // COM: Not much can be folded except obvious one that has constant operands.
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2

  // CHECK-DAG: [[IDX9:%.*]] = index.constant 9
  // CHECK-DAG: [[IDX3:%.*]] = index.constant 3
  // CHECK-DAG: [[IDX2:%.*]] = index.constant 2
  // CHECK-DAG: [[IDX1:%.*]] = index.constant 1
  // CHECK-DAG: [[IDX0:%.*]] = index.constant 0

  %0 = index.add %idx1, %idx2
  %1 = index.mul %0, %0
  %2 = hlcf.loop(%arg0 = %idx0: index, %arg1 = %cond: !kgen.scalar<bool>) -> index {
    %3 = hlcf.if %arg1 -> index {
      hlcf.yield %idx0: index
    } else {
      hlcf.yield %idx1: index
    }

    %4 = index.cmp slt(%3, %arg0)
    %b4 = pop.cast_from_builtin %4 : i1 to !kgen.scalar<bool>
    hlcf.if %b4 {
      hlcf.yield
    } else {
      %5 = index.add %3, %3
      hlcf.break %5: index
    }

    %6 = index.add %3, %idx1
    %7 = index.cmp slt(%3, %idx2)
    %b7 = pop.cast_from_builtin %7 : i1 to !kgen.scalar<bool>
    hlcf.continue %6, %b7 : index, !kgen.scalar<bool>
  }

  // CHECK: hlcf.return [[IDX9]], [[V0:%.*]]
  hlcf.return %1, %2 : index, index
}

// CHECK-LABEL: @should_not_crash
kgen.func @should_not_crash() -> (i1) {
  %idx0 = index.constant 0

  %2 = hlcf.loop(%arg0 = %idx0: index) -> index {
    hlcf.loop "_loop_0" {
        hlcf.continue "_loop_0"
    }
    hlcf.unreachable
  }

  %6 = index.cmp slt(%2, %idx0)
  hlcf.return %6 : i1
}


// CHECK-LABEL: @nested_if_constant_result
kgen.func @nested_if_constant_result(%cond: !kgen.scalar<bool>) -> index {
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2

  %0 = index.add %idx1, %idx2
  %1 = index.mul %0, %0

  // CHECK: [[TRUE:%.*]] = kgen.param.constant: scalar<bool> = <true>
  // CHECK-DAG: [[IDX9:%.*]] = index.constant 9
  // CHECK-DAG: [[IDX3:%.*]] = index.constant 3
  // CHECK-DAG: [[IDX2:%.*]] = index.constant 2
  // CHECK-DAG: [[IDX1:%.*]] = index.constant 1
  // CHECK-DAG: [[IDX0:%.*]] = index.constant 0

  %2 = hlcf.if %cond -> index {
    %3:2 = hlcf.if %cond -> index, index {
      // CHECK: hlcf.yield [[IDX9]], [[IDX1]]
      hlcf.yield %1, %idx1: index, index
    } else {
      // CHECK: hlcf.yield [[IDX2]], [[IDX1]]
      hlcf.yield %idx2, %idx1: index, index
    }
    kgen.call @foo(%3#0) : (index) -> ()
    // COM: This cmp has constant result.
    %4 = index.cmp slt (%3#1, %idx2)
    %b4 = pop.cast_from_builtin %4 : i1 to !kgen.scalar<bool>

    // CHECK: [[V2:%.*]] = hlcf.if [[TRUE]]
    %5 = hlcf.if %b4 -> index {
      // CHECK: hlcf.yield [[IDX1]]
      hlcf.yield %3#1: index
    } else {
      hlcf.yield %3#0: index
    }

    // CHECK: hlcf.yield [[IDX1]]
    hlcf.yield %5: index
  } else {
    // CHECK: hlcf.yield [[IDX3]]
    hlcf.yield %0: index
  }

  hlcf.return %2 : index
}

// CHECK-LABEL: @test_switches
kgen.func @test_switches(%arg0: index) -> (index, index, index) {
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2

  %0 = index.add %idx1, %idx2
  %1 = index.mul %0, %0

  // CHECK-DAG: [[INDEX2:%.*]] = kgen.param.constant = <2>
  // CHECK-DAG: [[IDX9:%.*]] = index.constant 9
  // CHECK-DAG: [[IDX3:%.*]] = index.constant 3
  // CHECK-DAG: [[IDX2:%.*]] = index.constant 2
  // CHECK-DAG: [[IDX1:%.*]] = index.constant 1
  // CHECK-DAG: [[IDX0:%.*]] = index.constant 0

  // COM: switch result is constant.
  %2 = hlcf.switch %arg0 -> index
  default {
    %3 = index.mul %0, %0

    // CHECK: hlcf.yield [[IDX9]]
    hlcf.yield %3: index
  }
  case 2 {
    // CHECK: hlcf.yield [[IDX9]]
    hlcf.yield %1: index
  }

  // COM: switch result is unknown.
  // CHECK: [[V4:%.*]] = hlcf.switch
  %4 = hlcf.switch %arg0 -> index
  default {
    hlcf.yield %arg0: index
  }
  case 1 {
    hlcf.yield %1: index
  }

  // COM: complex switch result is constant.
  %5 = hlcf.switch %arg0 -> index
  default {
    // COM: loop result is constant
    %6 = hlcf.loop(%arg1 = %idx0: index) -> index {
      %7 = index.cmp slt(%arg1, %idx2)
      %b7 = pop.cast_from_builtin %7 : i1 to !kgen.scalar<bool>
      hlcf.if %b7 {
        hlcf.yield
      } else {
        hlcf.break %arg1: index
      }
      %8 = index.add %arg1, %idx1
      hlcf.continue %8 : index
    }
    // CHECK: hlcf.yield [[INDEX2]]
    hlcf.yield %6: index
  }
  case 2 {
    hlcf.yield %idx2: index
  }

  // CHECK: hlcf.return [[IDX9]], [[V4]], [[INDEX2]]
  hlcf.return %2, %4, %5: index, index, index
}

kgen.func @test_for_loop(%arg0: index) -> (index) {
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2

  // CHECK-DAG: [[IDX3:%.*]] = index.constant 3
  // CHECK-DAG: [[IDX2:%.*]] = index.constant 2
  // CHECK-DAG: [[IDX1:%.*]] = index.constant 1
  // CHECK-DAG: [[IDX0:%.*]] = index.constant 0

  %0 = hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%arg1 = %idx0 : index, %arg2 = %idx1: index) -> index {
    %1 = index.add %arg1, %idx1
    %2 = index.add %arg2, %idx1
    kgen.call @foo(%1, %arg0) : (index, index) -> ()
    hlcf.for.yield [induction_var (%1 : index)] [retvals (%2: index)] [iterargs ()]
  }

  // CHECK: hlcf.return [[IDX3]]
  hlcf.return %0: index
}

// CHECK-LABEL: @nested_loops
kgen.func @nested_loops() -> index {
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2
  %idx4 = index.constant 4

  %0 = index.add %idx1, %idx2
  %1 = index.mul %0, %idx1

  // CHECK-DAG: [[IDX10:%.*]] = index.constant 10
  // CHECK-DAG: [[IDX3:%.*]] = index.constant 3
  // CHECK-DAG: [[IDX4:%.*]] = index.constant 4
  // CHECK-DAG: [[IDX2:%.*]] = index.constant 2
  // CHECK-DAG: [[IDX1:%.*]] = index.constant 1
  // CHECK-DAG: [[IDX0:%.*]] = index.constant 0

  // COM: The result of this loop will be 10
  %2 = hlcf.loop(%arg0 = %idx0: index) -> index {
    %3 = hlcf.loop(%arg1 = %idx0: index) -> index {
      %4 = index.cmp slt(%arg1, %arg0)
      %b4 = pop.cast_from_builtin %4 : i1 to !kgen.scalar<bool>
      hlcf.if %b4 {
        hlcf.yield
      } else {
        %5 = index.add %arg1, %1
        hlcf.break %5: index
      }
      %6 = index.add %arg1, %idx2
      hlcf.continue %6: index
    }

    %7 = index.cmp slt(%3, %idx4)
    %b7 = pop.cast_from_builtin %7 : i1 to !kgen.scalar<bool>
    hlcf.if %b7 {
      hlcf.yield
    } else {
      %8 = index.add %3, %1
      hlcf.break %8: index
    }

    hlcf.continue %3 : index
  }

  // CHECK: hlcf.return [[IDX10]]
  hlcf.return %2: index
}

// CHECK-LABEL: @loop_generates_constant_but_hits_limit
kgen.func @loop_generates_constant_but_hits_limit() -> (index, index) {
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2
  %idx110 = index.constant 110

  %0 = index.add %idx1, %idx2
  %1 = index.mul %0, %0

  // CHECK-DAG: [[IDX9:%.*]] = index.constant 9
  // CHECK-DAG: [[IDX3:%.*]] = index.constant 3
  // CHECK-DAG: [[IDX110:%.*]] = index.constant 110
  // CHECK-DAG: [[IDX2:%.*]] = index.constant 2
  // CHECK-DAG: [[IDX1:%.*]] = index.constant 1
  // CHECK-DAG: [[IDX0:%.*]] = index.constant 0

  // COM: The result of this loop will be 110, but hits analysis threshold before finishing,
  // COM: so result will be unknown.
  // CHECK: [[V2:%.*]] = hlcf.loop
  %2 = hlcf.loop(%arg0 = %idx0: index) -> index {
    // CHECK: index.cmp
    %3 = index.cmp slt(%arg0, %idx110)
    %b3 = pop.cast_from_builtin %3 : i1 to !kgen.scalar<bool>
    hlcf.if %b3 {
      hlcf.yield
    } else {
      %4 = index.add %arg0, %1
      hlcf.break %4: index
    }
    %5 = index.add %arg0, %idx1
    hlcf.continue %5 : index
  }

  // CHECK: [[V6:%.*]] = index.cmp slt([[V2]], [[IDX2]])
  %6 = index.cmp slt(%2, %idx2)
  %b6 = pop.cast_from_builtin %6 : i1 to !kgen.scalar<bool>

  // CHECK: [[V7:%.*]] = hlcf.if
  %7 = hlcf.if %b6 -> index {
    hlcf.yield %idx0: index
  } else {
    // CHECK: hlcf.yield [[IDX9]]
    hlcf.yield %1: index
  }

  // CHECK: hlcf.return [[V2]], [[V7]]
  hlcf.return %2, %7 : index, index
}


 // CHECK-LABEL: @nested_if_breaks
 kgen.func @nested_if_breaks(%cond: !kgen.scalar<bool>) -> (index, index) {
   %idx0 = index.constant 0
   %idx1 = index.constant 1
   %idx2 = index.constant 2

   // CHECK-DAG: %idx6 = index.constant 6
   // CHECK-DAG: %idx3 = index.constant 3
   // CHECK-DAG: %idx2 = index.constant 2
   // CHECK-DAG: %idx1 = index.constant 1
   // CHECK-DAG: %idx0 = index.constant 0

   // %0 = 3
   %0 = index.add %idx1, %idx2
   // %1 = 6
   %1 = index.mul %0, %idx2

   // COM: break is in a nested hlcf.if
   // COM: loop generates constant 6.
   %2 = hlcf.loop(%arg0 = %idx0: index) -> index {
     %3 = index.cmp slt(%arg0, %idx2)
     %b3 = pop.cast_from_builtin %3 : i1 to !kgen.scalar<bool>
     hlcf.if %b3 {
       hlcf.yield
     } else {
       %4 = index.add %arg0, %idx2
       %5 = index.cmp slt(%4, %1)
       %b5 = pop.cast_from_builtin %5 : i1 to !kgen.scalar<bool>
       hlcf.if %b5 {
         hlcf.yield
       } else {
         // break and return 6
         hlcf.break %4: index
       }
       hlcf.yield
     }
     %5 = index.add %arg0, %idx1
     hlcf.continue %5 : index
   }

   // COM: loop generates constant 1.
   %6 = hlcf.loop(%arg0 = %cond: !kgen.scalar<bool>) -> index {
     // COM: Both regions of hlcf.if will terminate the current iteration
     // COM: immediately so that %9 and operations after will never be evaluated.
     %8 = hlcf.if %arg0 -> index {
       hlcf.break %idx1: index
     } else {
       hlcf.break %idx1: index
     }
     %9 = index.add %8, %idx1
     %10 = index.cmp slt (%9, %idx2)
     %b10 = pop.cast_from_builtin %10 : i1 to !kgen.scalar<bool>
     hlcf.continue %b10 : !kgen.scalar<bool>
   }
   // CHECK: hlcf.return %idx6, %idx1
   hlcf.return %2, %6 : index, index
 }

// COM: A break under an unknown condition is only one of the loop's exits, so
// COM: the loop result cannot take its value.
// CHECK-LABEL: @partial_early_exit
kgen.func @partial_early_exit(%cond: !kgen.scalar<bool>) -> index {
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx3 = index.constant 3

  // CHECK: [[R:%.*]] = hlcf.loop
  %0 = hlcf.loop(%arg0 = %idx0: index) -> index {
    %1 = index.cmp slt(%arg0, %idx3)
    %b1 = pop.cast_from_builtin %1 : i1 to !kgen.scalar<bool>
    hlcf.if %b1 {
      hlcf.yield
    } else {
      // COM: the loop leaves here with 3.
      hlcf.break %arg0: index
    }
    hlcf.if %cond {
      %2 = index.cmp eq(%arg0, %idx0)
      %b2 = pop.cast_from_builtin %2 : i1 to !kgen.scalar<bool>
      // COM: this break executes on the first iteration only, and only if
      // COM: %cond holds.
      hlcf.if %b2 {
        hlcf.break %arg0: index
      } else {
        hlcf.yield
      }
      hlcf.yield
    } else {
      hlcf.yield
    }
    %3 = index.add %arg0, %idx1
    hlcf.continue %3 : index
  }

  // COM: the result stays the loop's, not the guarded break's value.
  // CHECK: hlcf.return [[R]] : index
  hlcf.return %0: index
}

// COM: A break under a condition that folds to false cannot execute, so it does
// COM: not stand in the way of knowing where the loop exits.
// CHECK-LABEL: @break_in_untaken_branch
kgen.func @break_in_untaken_branch() -> index {
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx3 = index.constant 3
  %idx5 = index.constant 5
  %false = kgen.param.constant: scalar<bool> = <false>

  %0 = hlcf.loop(%arg0 = %idx0: index) -> index {
    hlcf.if %false {
      hlcf.break %idx1: index
    } else {
      hlcf.yield
    }
    %1 = index.cmp eq(%arg0, %idx3)
    %b1 = pop.cast_from_builtin %1 : i1 to !kgen.scalar<bool>
    hlcf.if %b1 {
      hlcf.break %idx5: index
    } else {
      hlcf.yield
    }
    %2 = index.add %arg0, %idx1
    hlcf.continue %2 : index
  }

  // CHECK: hlcf.return %idx5
  hlcf.return %0: index
}

// COM: A break in a switch case the index does not select cannot execute.
// CHECK-LABEL: @break_in_untaken_switch_case
kgen.func @break_in_untaken_switch_case() -> index {
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx3 = index.constant 3
  %idx5 = index.constant 5

  %0 = hlcf.loop(%arg0 = %idx0: index) -> index {
    hlcf.switch %idx0
    default {
      hlcf.yield
    }
    case 1 {
      hlcf.break %idx1: index
    }
    %1 = index.cmp eq(%arg0, %idx3)
    %b1 = pop.cast_from_builtin %1 : i1 to !kgen.scalar<bool>
    hlcf.if %b1 {
      hlcf.break %idx5: index
    } else {
      hlcf.yield
    }
    %2 = index.add %arg0, %idx1
    hlcf.continue %2 : index
  }

  // CHECK: hlcf.return %idx5
  hlcf.return %0: index
}

// COM: A break leaving the outer loop from inside an inner one that stops at
// COM: the unroll threshold may supply results the analysis never saw.
// CHECK-LABEL: @outer_break_from_unconverged_inner
kgen.func @outer_break_from_unconverged_inner() -> index {
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx9 = index.constant 9

  // CHECK: [[R:%.*]] = hlcf.loop "outer"
  %0 = hlcf.loop "outer"(%arg0 = %idx0: index) -> index {
    %i = hlcf.loop "inner"(%arg1 = %idx0: index) -> index {
      %1 = index.cmp eq(%arg1, %idx9)
      %b1 = pop.cast_from_builtin %1 : i1 to !kgen.scalar<bool>
      hlcf.if %b1 {
        hlcf.break "outer" %idx9 : index
      } else {
        hlcf.yield
      }
      %2 = index.add %arg1, %idx1
      hlcf.continue "inner" %2 : index
    }
    hlcf.break "outer" %arg0 : index
  }

  // CHECK: hlcf.return [[R]] : index
  hlcf.return %0: index
}

// COM: A continue that re-enters an outer loop is one of its entry edges.
// COM: The inner loop stops at the unroll threshold before reaching it, so the
// COM: outer loop's iterations are not all known and its result is not either.
// CHECK-LABEL: @outer_continue_from_unconverged_inner
kgen.func @outer_continue_from_unconverged_inner() -> index {
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx9 = index.constant 9

  // CHECK: [[R:%.*]] = hlcf.loop "outer"
  %0 = hlcf.loop "outer"(%arg0 = %idx0: index) -> index {
    %i = hlcf.loop "inner"(%arg1 = %idx0: index) -> index {
      %1 = index.cmp eq(%arg0, %idx1)
      %b1 = pop.cast_from_builtin %1 : i1 to !kgen.scalar<bool>
      hlcf.if %b1 {
        hlcf.break "inner" %arg1 : index
      } else {
        hlcf.yield
      }
      %2 = index.cmp eq(%arg1, %idx9)
      %b2 = pop.cast_from_builtin %2 : i1 to !kgen.scalar<bool>
      // COM: reached only past the threshold, on outer iteration 0.
      hlcf.if %b2 {
        %3 = index.add %arg0, %idx1
        hlcf.continue "outer" %3 : index
      } else {
        hlcf.yield
      }
      %4 = index.add %arg1, %idx1
      hlcf.continue "inner" %4 : index
    }
    hlcf.break "outer" %arg0 : index
  }

  // CHECK: hlcf.return [[R]] : index
  hlcf.return %0: index
}

// COM: The second break cannot execute: the first one always leaves the loop.
// COM: The result is still known even though the analysis never reaches it.
// CHECK-LABEL: @break_dominated_by_break
kgen.func @break_dominated_by_break(%cond: !kgen.scalar<bool>) -> index {
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx5 = index.constant 5
  %true = kgen.param.constant: scalar<bool> = <true>

  %0 = hlcf.loop(%arg0 = %idx0: index) -> index {
    hlcf.if %true {
      hlcf.break %idx5: index
    } else {
      hlcf.yield
    }
    hlcf.if %cond {
      hlcf.break %idx1: index
    } else {
      hlcf.yield
    }
    %1 = index.add %arg0, %idx1
    hlcf.continue %1 : index
  }

  // CHECK: hlcf.return %idx5
  hlcf.return %0: index
}

// CHECK-LABEL: @none_hlcf_controlflownode_donot_crash
kgen.generator @none_hlcf_controlflownode_donot_crash() -> index {
  // COM: Conservatively mark all results as Unknown, but process the subregions.
  kgen.param.declare condition: scalar<bool> = <false>
  %0 = hlcf.comptime.if condition -> index {
    %i0 = index.constant 0
    hlcf.comptime.yield %i0: index
  } else {
    %i1 = index.constant 1
    hlcf.comptime.yield %i1: index
  }

  // CHECK: hlcf.return [[V0:%.*]]
  hlcf.return %0: index
}

// COM: This test should not fail with lattice value assertion due to early exits in the loop.
// CHECK-LABEL: @should_continue
kgen.func @should_continue() -> index {
  // CHECK: [[IDX0:%.*]] = kgen.param.constant = <0>
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %0 = hlcf.loop (%arg0 = %idx0 : index, %arg1 = %idx1 : index) -> index {
    %2 = index.cmp sgt(%arg1, %idx0)
    %b2 = pop.cast_from_builtin %2 : i1 to !kgen.scalar<bool>
    hlcf.if %b2 {
      hlcf.yield
    } else {
      hlcf.break %arg0 : index
    }
    %3 = index.sub %arg1, %idx1
    %4 = index.cmp eq(%idx1, %arg1)
    %b4 = pop.cast_from_builtin %4 : i1 to !kgen.scalar<bool>
    hlcf.if %b4 {
      hlcf.continue %arg0, %3 : index, index
    } else {
      hlcf.yield
    }
    %5 = index.add %arg0, %idx1
    hlcf.continue %5, %3 : index, index
  }
  // CHECK: kgen.call @f([[IDX0]]) : (index) -> index
  %1 = kgen.call @f(%0) : (index) -> index
  hlcf.return %1: index
}


// CHECK-LABEL: @indirect_loop_break
kgen.func @indirect_loop_break(%cond: index) -> index {
  // CHECK-DAG: %idx0 = index.constant 0
  // CHECK-DAG: %idx1 = index.constant 1
  // CHECK-DAG: %idx7 = index.constant 7
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx7 = index.constant 7

  // CHECK: [[V0:%.*]] = hlcf.loop
  %0 = hlcf.loop "inlined_cf_scope" () -> index {
    // This loop can't converge and it will lead to the outer loop
    // fail to converge too because one of the break inside breaks
    // the outer loop.
    %2 = hlcf.loop(%arg0 = %idx0: index) -> index {
      // CHECK: index.cmp
      %3 = index.cmp slt(%arg0, %cond)
      %b3 = pop.cast_from_builtin %3 : i1 to !kgen.scalar<bool>
      hlcf.if %b3 {
        // This breaks to the outer loop instead of the inner one.
        hlcf.break "inlined_cf_scope" %arg0 : index
      } else {
        %4 = index.cmp slt(%arg0, %idx7)
        %b4 = pop.cast_from_builtin %4 : i1 to !kgen.scalar<bool>
        hlcf.if %b4 {
          hlcf.yield
        } else {
          %5 = index.add %arg0, %idx1
          hlcf.break %5: index
        }
        hlcf.yield
      }
      %5 = index.add %arg0, %idx1
      hlcf.continue %5 : index
    }
    hlcf.break "inlined_cf_scope" %idx0: index
  }
  // CHECK: kgen.call @f([[V0]])
  %1 = kgen.call @f(%0) : (index) -> index
  hlcf.return %1: index
}


// CHECK-LABEL: @single_unreachable_indirect_loop_break
kgen.func @single_unreachable_indirect_loop_break(%cond: index) -> index {
  // CHECK-DAG: %idx0 = index.constant 0
  // CHECK-DAG: %idx1 = index.constant 1
  // CHECK-DAG: %idx100000 = index.constant 100000
  %idx0 = index.constant 0
  %idx1 = index.constant 1

  // MOCO-1318: A large enough trip count such that `else` branch would never be
  // processed by sccp.
  %idx100000 = index.constant 100000

  // CHECK: hlcf.loop
  %0 = hlcf.loop "inlined_cf_scope" () -> index {
    hlcf.loop "_loop_0" (%arg2 = %idx100000 : index, %arg3 = %idx0 : index) {
      %18 = index.cmp sgt(%arg2, %idx0)
      %b18 = pop.cast_from_builtin %18 : i1 to !kgen.scalar<bool>
      hlcf.if %b18 {
        hlcf.yield
      } else {
        hlcf.break "inlined_cf_scope" %idx1 : index
      }
      %19 = index.sub %arg2, %idx1
      hlcf.continue %19, %arg3 : index, index
    }
    hlcf.unreachable
  }

  // CHECK: kgen.call @f([[V0]])
  %1 = kgen.call @f(%0) : (index) -> index
  hlcf.return %1: index
}

// COM: An elif chain is a single multi-arm `hlcf.if`, so the then, else, elif
// COM: condition and elif arm regions all go through the generic fallthrough
// COM: path. Constants in each region must still fold, and constants from the
// COM: enclosing scope stay known after the chain.
// CHECK-LABEL: @elif_chain
kgen.func @elif_chain(%cond0: !kgen.scalar<bool>, %cond1: !kgen.scalar<bool>) -> (index, index) {
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2
  %idx3 = index.constant 3
  %idx5 = index.constant 5

  // CHECK-DAG: [[IDX6:%.*]] = index.constant 6
  // CHECK-DAG: [[IDX5:%.*]] = index.constant 5
  // CHECK-DAG: [[IDX3:%.*]] = index.constant 3
  // CHECK-DAG: [[IDX2:%.*]] = index.constant 2
  // CHECK-DAG: [[IDX1:%.*]] = index.constant 1
  // CHECK-DAG: [[IDX0:%.*]] = index.constant 0
  // CHECK-DAG: [[TRUE:%.*]] = kgen.param.constant: scalar<bool> = <true>

  // CHECK: [[V0:%.*]] = hlcf.if
  %0 = hlcf.if %cond0 -> index {
    // COM: folds to true.
    %1 = index.cmp sgt(%idx3, %idx2)
    %b1 = pop.cast_from_builtin %1 : i1 to !kgen.scalar<bool>
    // CHECK: hlcf.yield [[IDX1]]
    hlcf.yield %idx1 : index
  } else {
    // CHECK: hlcf.if.elifcond.yield
    hlcf.if.elifcond.yield %cond1
  } then {
    %2 = index.add %idx1, %idx5
    // CHECK: hlcf.yield [[IDX6]]
    hlcf.yield %2 : index
  } else {
    // COM: folds to 5.
    %3 = index.mul %idx1, %idx5
    // CHECK: hlcf.yield [[IDX5]]
    hlcf.yield %3 : index
  }

  // COM: The chain's result is unknown, but the constants after it still fold.
  // CHECK: hlcf.return [[V0]], [[IDX6]]
  %4 = index.add %idx1, %idx5
  hlcf.return %0, %4 : index, index
}

// COM: The same chain in a loop body goes through the fallthrough path once per
// COM: iteration. Multiplying the chain's result keeps the loop result unknown.
// CHECK-LABEL: @elif_chain_in_loop
kgen.func @elif_chain_in_loop(%cond0: !kgen.scalar<bool>, %cond1: !kgen.scalar<bool>) -> (index, index) {
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2
  %idx7 = index.constant 7

  // CHECK-DAG: [[IDX7:%.*]] = index.constant 7
  // CHECK-DAG: [[IDX3:%.*]] = index.constant 3
  // CHECK-DAG: [[IDX2:%.*]] = index.constant 2
  // CHECK-DAG: [[IDX1:%.*]] = index.constant 1
  // CHECK-DAG: [[IDX0:%.*]] = index.constant 0

  // CHECK: [[LOOP:%.*]] = hlcf.loop
  %0 = hlcf.loop(%arg0 = %idx0 : index) -> index {
    %1 = index.cmp slt(%arg0, %idx2)
    %b1 = pop.cast_from_builtin %1 : i1 to !kgen.scalar<bool>
    // CHECK: hlcf.if.elifcond.yield
    %2 = hlcf.if %b1 -> index {
      hlcf.yield %arg0 : index
    } else {
      hlcf.if.elifcond.yield %cond1
    } then {
      hlcf.yield %idx7 : index
    } else {
      %3 = index.add %idx1, %idx7
      hlcf.yield %3 : index
    }
    %4 = index.mul %2, %2
    hlcf.continue %4 : index
  }

  // CHECK: hlcf.return [[LOOP]], [[IDX3]]
  %5 = index.add %idx1, %idx2
  hlcf.return %0, %5 : index, index
}

// COM: MOCO-5350 with a constant bound: the loop runs once and must fold to
// COM: 1, not stay on the entry value.
// CHECK-LABEL: @elif_dead_abort_arm_constant_bound
kgen.func @elif_dead_abort_arm_constant_bound() -> index {
  %idx0 = index.constant 0
  %idx1 = index.constant 1

  %0 = hlcf.loop(%i = %idx0 : index) -> index {
    %cond = index.cmp slt(%i, %idx1)
    %bcond = pop.cast_from_builtin %cond : i1 to !kgen.scalar<bool>
    hlcf.if %bcond {
      hlcf.yield
    } else {
      hlcf.break %i : index
    }
    %inc = index.add %i, %idx1
    %neg = index.cmp slt(%inc, %idx0)
    %bneg = pop.cast_from_builtin %neg : i1 to !kgen.scalar<bool>
    hlcf.if %bneg {
      %nonneg = index.cmp sge(%inc, %idx0)
      %bnonneg = pop.cast_from_builtin %nonneg : i1 to !kgen.scalar<bool>
      hlcf.if %bnonneg {
        hlcf.unreachable
      } else {
        hlcf.yield
      }
      hlcf.yield
    } else {
      %neg2 = index.cmp slt(%inc, %idx0)
      %bneg2 = pop.cast_from_builtin %neg2 : i1 to !kgen.scalar<bool>
      hlcf.if.elifcond.yield %bneg2
    } then {
      hlcf.yield
    } else {
      hlcf.yield
    }
    hlcf.continue %inc : index
  }

  // CHECK: [[ONE:%.*]] = kgen.param.constant = <1>
  // CHECK: hlcf.return [[ONE]] : index
  hlcf.return %0 : index
}

// CHECK-LABEL: @match_region_terminators_do_not_leave
kgen.func @match_region_terminators_do_not_leave(%cond: !kgen.scalar<bool>) -> index {
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2

  %0 = hlcf.match -> index {
    hlcf.if %cond {
      hlcf.match.complete %idx0 : index
    } else {
      hlcf.match.next
    }
    hlcf.unreachable
  }
  case {
    hlcf.match.complete %idx1 : index
  }
  else {
    hlcf.yield %idx2 : index
  }

  // CHECK: [[THREE:%.*]] = index.constant 3
  // CHECK: hlcf.return [[THREE]] : index
  %2 = index.add %idx1, %idx2
  hlcf.return %2 : index
}

// COM: The first condition is a parameter, so the elif arm may run. It yields,
// COM: so the chain does reach the add after it and the add must fold.
// CHECK-LABEL: @comptime_if_nonconstant_first_cond_keeps_elif
kgen.generator @comptime_if_nonconstant_first_cond_keeps_elif<
    c0: scalar<bool>, c1: scalar<bool>>() -> index {
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2

  %0 = hlcf.comptime.if c0 -> index {
    hlcf.return %idx0 : index
  } elif c1 {
    hlcf.comptime.yield %idx1 : index
  } else {
    hlcf.return %idx2 : index
  }

  // CHECK: [[THREE:%.*]] = index.constant 3
  // CHECK: hlcf.return [[THREE]] : index
  %1 = index.add %idx1, %idx2
  hlcf.return %1 : index
}

// COM: lit.try raises from inside a for nested in the try body. The except
// COM: region yields, so the loop keeps running and its result must stay
// COM: unknown instead of folding to the break value in the try body.
// CHECK-LABEL: @raise_in_for_inside_try_does_not_leave
kgen.func @raise_in_for_inside_try_does_not_leave(%end: index) -> index {
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2

  // CHECK: [[LOOP:%.*]] = hlcf.loop
  %r = hlcf.loop(%acc = %idx0 : index) -> index {
    lit.try "t0" {
      hlcf.for [%idx0 to %end step %idx1 slt add] (%i = %idx0 : index) {
        kgen.call @may_raise(%i) : (index) -> ()
        lit.try.raise "t0" handler 0
      }
      hlcf.break %idx2 : index
    }
    except () {
      lit.try.yield
    } else () {
      lit.try.yield
    }
    %next = index.add %acc, %idx1
    hlcf.continue %next : index
  }

  // CHECK-NOT: hlcf.return %idx
  // CHECK: hlcf.return [[LOOP]]
  hlcf.return %r : index
}

// COM: bound recursion in lit.try.raise
// CHECK-LABEL: @raise_targets_enclosing_try
kgen.func @raise_targets_enclosing_try() -> index {
  %idx0 = index.constant 0
  lit.try "t0" {
    lit.try.raise "t0" handler 0
  } except () {
    lit.try.raise "t0" handler 0
  } else () {
    lit.try.yield
  }
  // CHECK: lit.try
  hlcf.return %idx0 : index
}

// COM: Every arm of this comptime.if returns, so nothing after it in the
// COM: function can execute and SCCP must stop analyzing here. If it keeps
// COM: going it folds the index.add below into a constant.
// CHECK-LABEL: @no_fallthrough_after_all_arms_return
kgen.func @no_fallthrough_after_all_arms_return() -> index {
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  kgen.param.declare condition: scalar<bool> = <false>
  %0 = hlcf.comptime.if condition -> index {
    hlcf.return %idx0 : index
  } else {
    hlcf.return %idx1 : index
  }
  // CHECK: index.add
  %1 = index.add %idx0, %idx1
  hlcf.return %1 : index
}

// COM: The loop before the break keeps SCCP walking past the if, although no
// COM: yield defines %x. The pop.add fold must then read %x as unknown.
// CHECK-LABEL: @if_result_without_reached_yield
kgen.func @if_result_without_reached_yield() -> !kgen.scalar<index> {
  %idx0 = index.constant 0
  %one = kgen.param.constant: scalar<index> = <1>
  %zero = kgen.param.constant: scalar<index> = <0>
  %true = kgen.param.constant: scalar<bool> = <true>
  // CHECK: [[LOOP:%.*]] = hlcf.loop
  %0 = hlcf.loop(%arg0 = %zero: !kgen.scalar<index>) -> !kgen.scalar<index> {
    %x = hlcf.if %true -> !kgen.scalar<index> {
      %i = hlcf.loop(%arg1 = %idx0: index) -> index {
        hlcf.break %arg1: index
      }
      hlcf.break %arg0: !kgen.scalar<index>
    } else {
      hlcf.yield %arg0: !kgen.scalar<index>
    }
    // CHECK: pop.add
    %y = pop.add %x, %one : !kgen.scalar<index>
    hlcf.continue %y : !kgen.scalar<index>
  }
  // CHECK: hlcf.return [[LOOP]]
  hlcf.return %0: !kgen.scalar<index>
}

// COM: The same as @if_result_without_reached_yield, for an hlcf.switch case.
// CHECK-LABEL: @switch_result_without_reached_yield
kgen.func @switch_result_without_reached_yield() -> !kgen.scalar<index> {
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %one = kgen.param.constant: scalar<index> = <1>
  %zero = kgen.param.constant: scalar<index> = <0>
  // CHECK: [[LOOP:%.*]] = hlcf.loop
  %0 = hlcf.loop(%arg0 = %zero: !kgen.scalar<index>) -> !kgen.scalar<index> {
    %x = hlcf.switch %idx1 -> !kgen.scalar<index>
    default {
      hlcf.yield %arg0: !kgen.scalar<index>
    }
    case 1 {
      %i = hlcf.loop(%arg1 = %idx0: index) -> index {
        hlcf.break %arg1: index
      }
      hlcf.break %arg0: !kgen.scalar<index>
    }
    // CHECK: pop.add
    %y = pop.add %x, %one : !kgen.scalar<index>
    hlcf.continue %y : !kgen.scalar<index>
  }
  // CHECK: hlcf.return [[LOOP]]
  hlcf.return %0: !kgen.scalar<index>
}

// COM: An op with a region that is not a control-flow node. Its result must
// COM: be unknown when the pop.add folder reads it.
// CHECK-LABEL: @region_op_result_is_unknown
kgen.func @region_op_result_is_unknown() -> !kgen.scalar<index> {
  %one = kgen.param.constant: scalar<index> = <1>
  // CHECK: [[R:%.*]] = "test.region_op"
  %r = "test.region_op"() ({
    "test.terminator"() : () -> ()
  }) : () -> !kgen.scalar<index>
  // CHECK: pop.add [[R]]
  %y = pop.add %r, %one : !kgen.scalar<index>
  hlcf.return %y: !kgen.scalar<index>
}
