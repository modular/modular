# Exercise 5: GPT-2 end to end

Assemble GPT-2 small from your exercise 4 block, load the real Hugging Face
weights, and greedy-decode a prompt on dragonfly. Finishing means 20 tokens that
match the PyTorch fp16 reference exactly.

The design is deliberately simple: no KV cache, so every decode step recomputes
the whole sequence. Getting it correct first is the point; the questions at the
end point at what the production path does differently.

Edit `ex5_gpt2.py`. It imports `GPT2Block` from your `ex4_transformer_block.py`,
so finish exercise 4 first. Check your work with:

```bash
./bazelw test --test_output=streamed \
  //plugins/dragonfly/examples/max-exercises:test_ex5_gpt2
```

Compiling the model takes about a minute the first time; generating the 20
tokens takes well under a second.

## Background

GPT-2 small: 12 blocks, 768 wide, 12 heads, a 50,257-token vocabulary, and 1,024
learned positions.

```text
x = wte[input_ids] + wpe[0 .. seq_len-1]     # [B, S, 768]
x = block_11(... block_0(x))
logits = lm_head(ln_f(x))                    # [B, S, 50257]
```

### Weights

`common.load_gpt2_bin()` reads the fp16 checkpoint that Bazel downloads
(`@gpt2-weights-fp16`) into a dict keyed like Hugging Face's
`GPT2Model.state_dict()`. Two details stand between that dict and your module:

- Hugging Face implements GPT-2's projections (`c_attn`, `c_proj`, `c_fc`) as
  `Conv1D`, which stores weights `[in, out]`. `Linear` stores `[out, in]`. The
  shapes of `c_attn` (`[768, 2304]` against `[2304, 768]`) make a missing
  transpose fail loudly, but the square `attn.c_proj` would load either way and
  silently produce garbage.
- GPT-2 has no separate output projection. `lm_head` shares `wte`'s weights.

Everything else (embeddings, layer norms, biases) maps one to one, because your
attribute names match Hugging Face's.

### Compiling once for every length

Give `compile()` an input type of `("batch", "seq_len")` int64 tokens. One
compiled model then serves the 5-token prompt and every longer sequence the
decode loop produces. Inside `forward()`, `input_ids.shape` holds symbolic
dimensions; `Tensor.arange(seq_len, dtype=..., device=...)` builds the position
ids from them.

## Tasks

1. `GPT2.forward()`: embeddings, `self.h` (a `Sequential` of blocks), `ln_f`,
   and `lm_head`. Return logits for every position.
2. `adapt_hf_weights()`: transpose the four `Conv1D` weights per layer (keep the
   arrays contiguous; `np.ascontiguousarray()`) and add `lm_head.weight`.
3. `build_gpt2()`: construct the model under `F.lazy()` with fp16 and the device
   as defaults, then load the weights and move it to the device. This is the
   same pattern exercise 4's test uses.
4. `compile_gpt2()`: compile with the symbolic input type and the dragonfly
   kernel library.
5. `generate()`: loop `num_tokens` times. Run the whole sequence, copy the
   logits back, take the argmax of the last position, and append it.

`test_adapt_hf_weights` checks names, shapes, and the transpose without running
anything on the device, so run it first.

The test prints the 20 token ids. To read them, use
`plugins/dragonfly/max/tests/qaic/data/gpt2/gpt2_tokenizer.py`.

## Questions

- Each step copies `[1, S, 50257]` fp16 logits to the host to read one row.
  `plugins/dragonfly/max/tests/qaic/test_gpt2.py` has a `greedy_argmax`
  option. What does it change, and how much traffic does it save per token?
- Step cost grows with sequence length because nothing is cached. Compare two
  ways of fixing that:
  - `GPT2BlockFusedLayer` in `test_gpt2.py` keeps one KV buffer per layer as a
    mutable `BufferType` graph input and decodes one token per step.
  - The serving architecture in
    `plugins/dragonfly/max/pipelines/architectures/gpt2/model.py` uses a
    paged KV cache through `flash_attention_ragged`, the path `max serve` needs
    for batching many requests.
- How many kernel launches does one decode step make? Estimate it from your
  answer to exercise 4, then compare with the per-mode launch counts in the
  `fusion_mode` comment on `GPT2Config` in `test_gpt2.py`.

## Where to go next

- Plug your exercise 3 op into this model: in the MLP, compute
  `x @ self.c_fc.weight.T` yourself, flatten it to rank 2, and apply
  `F.custom("dragonfly_bias_gelu", ...)` with `self.c_fc.bias`, with
  `KERNELS_DIR` in `custom_extensions`. Check that GPT-2 still produces the
  expected tokens, then compare TTFT: the generic version fuses the bias and
  GELU into the matmul epilogue, and yours doesn't.
- Run the production GPT-2 through the MAX pipelines CLI. The commands are at
  the top of `plugins/dragonfly/max/pipelines/BUILD.bazel`.
- The public LLM book (`oss/max-llm-book/`) builds a Llama-architecture
  model, SmolLM2, step by step and continues into KV caching and serving.
