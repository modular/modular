:title: max generate


Generates output from a given model and prompt without using an endpoint.
This is primarily useful for debugging and testing.

For example, generate a short completion from a prompt:

.. code-block:: bash

    max generate \
      --model Qwen/Qwen3.8-27B \
      --max-length 1024 \
      --max-new-tokens 500 \
      --top-k 40 \
      --temperature 0.7 \
      --seed 42 \
      --prompt "Explain quantum computing"

``max generate`` also runs image generation models, such as FLUX.2, and saves
the images to ``--output``:

.. code-block:: bash

    max generate \
      --model black-forest-labs/FLUX.2-klein-4B \
      --prompt "A watercolor painting of a lighthouse at dawn" \
      --output lighthouse.png
.. click:: max._entrypoints.pipelines:cli_pipeline
  :prog: max generate
  :hide-description:
