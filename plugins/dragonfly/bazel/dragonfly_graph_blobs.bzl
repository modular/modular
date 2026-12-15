"""Graph blob env for Dragonfly Python targets."""

# Every Dragonfly compile forms graph blobs of at most this many calls. The cap is
# the per-target switch: only Dragonfly sets it, because a GPU compile with it set
# fails. Serving outside bazel sets the same variable (`packaging/README.md`).
# TODO(GEX-4308): a launch keeps every buffer its calls touch mapped, so a
# larger cap overflows a core's address window on long prefills (Gemma4 31B
# fails past 1536 tokens at 24). Raise the cap once blobs map buffers on demand.
DRAGONFLY_GRAPH_BLOB_ENV = {
    "MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS": "16",
}
