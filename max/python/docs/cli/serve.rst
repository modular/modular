:title: max serve

Launches a model server with an OpenAI-compatible endpoint. Specify the
model as a Hugging Face model ID or a local path.

For example, start a server for a Qwen3.8 model on the first GPU:

.. code-block:: bash

    max serve \
      --model Qwen/Qwen3.8-27B \
      --devices gpu:0 \
      --max-batch-size 8 \
      --device-memory-utilization 0.9 \
      --max-length 16384

The endpoints exposed depend on the value of the ``MAX_SERVE_API_TYPES``
environment variable, a JSON array of API type names (default:
``["openai","sagemaker"]``). For example,
``MAX_SERVE_API_TYPES='["openai","responses"]'`` serves the OpenAI and
Responses routes. The API types are:

- ``openai``: ``/v1/completions``, ``/v1/chat/completions``,
  ``/v1/embeddings``, ``/v1/models``, ``/v1/health``
- ``sagemaker``: SageMaker-compatible inference endpoints
- ``kserve``: KServe-compatible inference endpoints
- ``responses``: ``/v1/responses`` (required for the ``pixel_generation``
  task)

The OpenAI routes are always registered when the ``openai`` API type is
enabled, but each only functions when the model is served with a
compatible ``--task`` value (for example ``embeddings_generation`` for
``/v1/embeddings``).

To run inference without an HTTP server, see
`max generate </cli/generate>`_ (text completion) or
`max encode </cli/encode>`_ (embeddings).

For details about the endpoint APIs provided by the server, see [the MAX REST
API reference](/rest-api/).

Running on multiple GPUs
------------------------

Pass a comma-separated list of GPU IDs to ``--devices``:

.. code-block:: bash

    max serve \
      --model Qwen/Qwen3.8-27B \
      --devices=gpu:0,1,2,3 \
      --max-batch-size 16

Use ``--devices=gpu:all`` to target every visible GPU. Omit ``--devices`` to
use the model or config default.

Prefer ``--devices`` over the ``CUDA_VISIBLE_DEVICES`` environment variable.
That variable renumbers the GPUs the runtime sees, so ``gpu:0`` then means the
first visible GPU rather than the first physical one, and setting both makes
device routing hard to follow.

You can extend MAX with your own model implementations by loading custom
architectures through the ``--custom-architectures`` flag. Each value is
either a path to your architecture package, such as ``my_arch_package``, or a
directory and a package name joined by a colon, such as
``folder/path/to/import:my_arch_package``. MAX adds the directory (for a bare
path, the path's parent directory) to ``sys.path`` and imports the package by
name:

.. code-block:: bash

    max serve \
      --model Qwen/Qwen3.8-27B \
      --custom-architectures my_arch_package \
      --custom-architectures folder/path/to/import:other_arch_package


.. raw:: markdown

    :::note Custom architectures

    For a full example using the
    [`--custom-architectures`](#--custom-architectures-custom_architectures) flag,
    see [Serve custom model architectures
    ](/develop/serve-custom-model-architectures).

    :::

.. click:: max._entrypoints.pipelines:cli_serve
  :prog: max serve
  :hide-description:
