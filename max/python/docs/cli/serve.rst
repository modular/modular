:title: max serve

Launches a model server with an OpenAI-compatible endpoint. Pass one of the
following to ``--model``:

- A Hugging Face model ID, such as ``Qwen/Qwen3.8-27B``.
- A path to a local checkpoint.
- A pipeline artifact that `max export </cli/export>`_ wrote. See
  `Serve a pipeline artifact <#serve-a-pipeline-artifact>`_.

For example, start a server for a Qwen3.8 model on the first GPU:

.. code-block:: bash

    max serve \
      --model Qwen/Qwen3.8-27B \
      --devices gpu:0 \
      --max-batch-size 8 \
      --device-memory-utilization 0.9 \
      --max-length 16384

To run inference without an HTTP server, see
`max generate </cli/generate>`_ (text and image generation) or
`max encode </cli/encode>`_ (embeddings).

For details about the endpoint APIs provided by the server, see [the MAX REST
API reference](/rest-api/).

.. raw:: markdown

    ## Run on multiple GPUs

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

.. raw:: markdown

    ## Serve a pipeline artifact

`max export </cli/export>`_ writes a pipeline artifact: a directory whose name
ends in ``.m``, with one subdirectory of compiled graphs for each pipeline
role, such as ``decoder`` and ``sampler``. Pass that directory to ``--model``,
and the server loads the compiled graphs instead of compiling the model again:

.. code-block:: bash

    max serve --model qwen38.m

The artifact fixes the settings it was exported with, such as the devices and
the maximum batch size. It doesn't contain the weights: the server loads them
from the checkpoint at the commit the export read. Keep the ``.m`` suffix if
you rename the directory, because ``max serve`` uses it to recognize an
artifact.

.. raw:: markdown

    ## Serve custom model architectures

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
