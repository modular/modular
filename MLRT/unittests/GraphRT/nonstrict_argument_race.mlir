// @outer's nonstrict grt.invoke can start while @outer is still filling its
// argument registers. The test invokes @outer directly; the top-level code
// only exists to reference it.
mef.callable @inner(%a: si32, %b: si32, %c: si32) -> si32 {
  %started = "test.started"(%a) : (si32) -> si32
  %r = "test.increment"(%c) : (si32) -> si32
  mef.output %r : si32
}

mef.callable @outer(%a: si32, %b: si32, %trigger: si32, %c: si32) -> si32 {
  %r = grt.invoke @inner(%a, %b, %c) : (si32, si32, si32) -> si32
  mef.output %r : si32
}

%x = "test.value"() : () -> si32
%y = grt.invoke @outer(%x, %x, %x, %x) : (si32, si32, si32, si32) -> si32
