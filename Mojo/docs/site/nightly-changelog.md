---
title: Mojo nightly
---

This version is still a work in progress.

## Highlights

## Documentation

## Language enhancements

## Language changes

- Delete `RaisingCoroutine`. We are rebuilding the library components for Mojo
  async and will start deleting the old pieces as a prerequisite.

- An assignment target such as `box.get()` that returns a mutable reference is
  now evaluated before the right-hand side. The reference's element type also
  provides context for inferred members, as in `box.get() = .gray(level)`.

## Library stabilizations

## Library performance improvements

## Library changes

- `logger.Level` is now an `enum`. Its cases and their ordering are unchanged,
  and it is now `Hashable`. A `match` over `Level` is exhaustive, so remove any
  `case _` arm. A `Level` can no longer be built from an integer, and its
  `_value` field is gone.

## GPU programming

## Tooling changes

## Removed

## Fixed

- Fixed a hang in `gcd()` when an input is `Int.MIN`. Contributed by
  [@MSedgeMC](https://github.com/MSedgeMC) in
  [#7980](https://github.com/modular/modular/pull/7980).

- [#7787](https://github.com/modular/modular/issues/7787) - A field can now be
  moved out of a value before a nested loop when an assignment restores the
  field after the loop. Previously the compiler rejected this.
