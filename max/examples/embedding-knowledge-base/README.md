# Knowledge base with a text embedding model

A document management system that uses embeddings and clustering to organize and
search through documents semantically.

1. Start the embeddings endpoint on a machine with a [compatible
   GPU](https://max.modular.com/system-requirements/#gpu-compatibility):

    ```bash
    max serve --model Qwen/Qwen3-Embedding-0.6B --task embeddings_generation
    ```

1. Run the system:

    ```bash
    python -m embeddings.kb_system
    ```

For more about the embeddings endpoint, see
[Embeddings](https://max.modular.com/serve/embeddings/).
