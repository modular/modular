"""Graph blob env for Dragonfly Python targets."""

# Every Dragonfly compile forms graph blobs of at most this many calls. The cap is
# the per-target switch: only Dragonfly sets it, because a GPU compile with it set
# fails. Serving outside bazel sets the same variable (`packaging/README.md`).
# TODO(GEX-4308): a launch keeps every buffer its calls touch mapped, so the cap
# also bounds the bytes one launch maps into a core's address window. 32 fits
# serving's 2048-token prefill chunks while prefill matmuls stay host-launched; a
# blob that maps matmul weights overflowed at 24 (Gemma4 31B past 1536 tokens).
# Bound mapped bytes instead of calls once blobs map buffers on demand.
DRAGONFLY_GRAPH_BLOB_ENV = {
    "MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS": "32",
}
