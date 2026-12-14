# MAX Contrib

MAX Contrib provides community-maintained model architectures for MAX.

Install it with MAX Serve:

```bash
pip install "max[contrib]"
```

## Models

### Qwen3

Qwen3 is a family of text-generation models with dense and mixture-of-experts
variants. For example:

```bash
max serve --model Qwen/Qwen3-8B
```

### Gemma 3

Gemma 3 includes text-only and vision-language models. For example:

```bash
max serve --model google/gemma-3-4b-it
```

## Contributing

See [Contributing new model architectures](../docs/contributing-models.md).
