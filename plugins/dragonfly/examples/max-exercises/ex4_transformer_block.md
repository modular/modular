# Exercise 4: a GPT-2 block as modules

Write a GPT-2 transformer block with MAX's module API: an MLP, causal
multi-head attention, and the pre-norm residual block around them. You'll see
how the graph compiler turns a dozen small ops into one fused attention kernel
on dragonfly.

Edit `ex4_transformer_block.py`. Check your work with:

```bash
./bazelw test --test_output=streamed \
  //plugins/dragonfly/examples/max-exercises:test_ex4_transformer_block
```

The test runs each module on random fp16 weights and compares it against numpy,
so you can finish the MLP, check it, and then move on to attention.

## Background

### Modules

Exercises 1–3 built graphs op by op. Models are written as modules instead, with
`max.nn` (MAX code calls this API "ModuleV3"). It will look
familiar if you know PyTorch:

```python
import max.functional as F
from max.nn import Linear, Module


class MLP(Module):
    def __init__(self, dim: int) -> None:
        self.up = Linear(dim, 4 * dim, bias=True)  # weight: [out, in]
        self.down = Linear(4 * dim, dim, bias=True)

    def forward(self, x):  # x: max.tensor.Tensor
        return self.down(F.relu(self.up(x)))
```

`F` (`max.functional`) has the same ops as `max.graph.ops`, and
`Tensor` supports the usual operators and methods: `@`, `+`, `.reshape()`,
`.transpose()`, `.shape`, `.dtype`. Attribute names become weight names:
`self.up` owns `up.weight` and `up.bias`.

To run a module on dragonfly:

```python
with F.lazy(), default_device(dev), default_dtype(DType.float16):
    mlp = MLP(768)
    mlp.load_state_dict({"up.weight": ..., "up.bias": ..., ...})
    mlp.to(dev)

compiled = mlp.compile(
    TensorType(DType.float16, ("batch", "seq_len", 768), device=dev),
)
y = compiled(Tensor.from_dlpack(x_np).to(dev))      # a Tensor on dev
y_np = np.from_dlpack(y.to(CPU()))
```

`compile()` traces `forward()` with symbolic inputs into the same `Graph` you
built by hand in exercise 2, weights included, and compiles it.

> [!CAUTION]
> Always build modules for dragonfly under `F.lazy()`. Without it, `Tensor` ops
> run eagerly, each through an internal graph that doesn't carry the dragonfly
> kernel library, and the generic kernels behind them fail or hang on dragonfly.
> Under `F.lazy()` nothing runs until `compile()`.

### How attention reaches dragonfly

Write attention the textbook way:

```text
qkv = c_attn(x)                   # [B, S, 3E]
q, k, v = split(qkv)              # each [B, S, E]
q, k, v = split_heads(...)        # each [B, H, S, D] (reshape, transpose)
scores = q @ k^T / sqrt(D) + causal_mask
out = softmax(scores) @ v         # [B, H, S, D]
out = c_proj(merge_heads(out))    # transpose back, reshape to [B, S, E]
```

You never call an attention kernel. The graph compiler's attention fusion
(`GraphCompiler/lib/MODialect/Patterns/Fusion.cpp`, the
`MaskedFlashAttentionGPUOp` rewrite) recognizes
`softmax(Q @ Kᵀ * scale + mask) @ V`, together with the head transposes around
it, and replaces the whole subgraph with one
`attention.masked_flash_attention_gpu` op. The dragonfly library implements that
op in `plugins/dragonfly/max/kernels/src/qaic/sdpa.mojo`. The batched
matmuls, the softmax, and the head transposes it replaced never run as separate
ops.

Two consequences:

- Write attention in the canonical shape above. The fusion also requires the
  mask operand, rank-4 Q, K, and V, a head dimension of 64 or 128, and a static
  head count (see the checks near the `MaskedFlashAttentionGPUOp` rewrite). If
  the pattern doesn't match, the pieces stay as separate ops, and some of them
  have no dragonfly kernel. So keep the mask, even though the dragonfly kernel
  ignores it.
- Read `sdpa.mojo`: the dragonfly kernel ignores the `mask` input and always
  applies a causal mask. That's correct for GPT-2, but the kernel can't serve
  bidirectional attention.

## Tasks

1. `GPT2MLP.forward()`: `c_proj(gelu(c_fc(x), approximate="tanh"))`.
2. `GPT2Attention.forward()`: the attention above. `F.split(t, [e, e, e],
   axis=-1)` splits the fused QKV projection. Use the provided `causal_mask()`
   helper; `q.shape[-2]` is the (symbolic) sequence length.
3. `GPT2Block.forward()`: `x + attn(ln_1(x))`, then `x + mlp(ln_2(x))`.

Keep the attribute names in `__init__`. They're the contract with the weight
loader in exercise 5.

## Questions

- Count the kernel launches you expect for one `GPT2Block` call. Which ops fuse
  into a matmul epilogue, which become the attention composite, and what's left
  standing alone?
- `plugins/dragonfly/max/tests/qaic/test_gpt2.py` has two fused block
  variants, `GPT2BlockFused` and `GPT2BlockFusedLayer`, that call dragonfly-only
  custom ops (`fused_attention`, `fused_post_mha`, `fused_transformer_layer`).
  What do they fuse that the graph compiler can't, and what do they give up in
  generality? Check the shape restrictions in
  `plugins/dragonfly/max/kernels/src/qaic/fused_layer.mojo`.
