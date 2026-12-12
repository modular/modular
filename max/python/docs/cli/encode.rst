:title: max encode

Converts input text into embeddings for semantic search, text similarity, and
NLP applications.

For example, encode a sentence with a Qwen3 embedding model:

.. code-block:: bash

    max encode \
      --model Qwen/Qwen3-Embedding-0.6B \
      --prompt "Convert this text into embeddings"

The command prints the embedding vector and timing for the run. Pair it with
``max list`` to see which encoder architectures MAX supports.

.. click:: max._entrypoints.pipelines:encode
  :prog: max encode
  :hide-description:
