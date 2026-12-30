// RUN: mo-opt %s -split-input-file -verify-diagnostics

// expected-error @below{{expected all elements to have the same type}}
#foo = #mosh<ape[:scalar<si64> 1, :scalar<si8> 2, :scalar<si32> N]> : !mosh.ape

// -----

// expected-error @below{{expected a static or named dimension at position 1, but got an unknown dimension}}
#foo = #mosh<ape[1, *?]> : !mosh.ape

// -----

// expected-error @below{{expected a static or named dimension at position 0, but got an unknown dimension}}
#foo = #mosh<ape[mul_no_wrap(N, *?)]> : !mosh.ape

// -----

// expected-error @below{{expected attribute value}}
#foo = #mosh<ape[1, ?]> : !mosh.ape
