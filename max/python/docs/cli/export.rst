:title: max export

Compiles a model's pipeline and writes the compiled graphs to a pipeline
artifact directory. ``max export`` takes the same model and pipeline options as
``max serve`` and builds the pipeline the same way.

For example, export the pipeline for a small Llama model:

.. code-block:: bash

    max export \
      --model HuggingFaceTB/SmolLM2-135M-Instruct \
      --max-batch-size 1 \
      --output smollm2

The command adds ``.m`` to the ``--output`` path when it's missing, so this
example writes ``smollm2.m``. The path must not exist yet. The directory holds
a subdirectory of compiled graphs for each pipeline role, such as ``decoder``
and ``sampler``, along with ``artifact.json``, ``metadata.json``, and the
tokenizer. The model weights stay in the checkpoint.

Compile for other hardware
--------------------------

Pass ``--target`` to compile for a GPU the machine doesn't have. MAX compiles
on virtual devices, which have no memory to size the batch from, so
``--target`` requires ``--max-batch-size``:

.. code-block:: bash

    max export \
      --model HuggingFaceTB/SmolLM2-135M-Instruct \
      --target cuda:sm_100 \
      --max-batch-size 8 \
      --output smollm2-sm100

Quantize inside the graphs
--------------------------

Pass ``--quantization-format`` and ``--targets`` to quantize the matching
linear layers inside the exported graphs. The options select layers as they
do for `max quantize </cli/quantize>`_. The artifact holds no weights, so the
checkpoint stays in its source format:

.. code-block:: bash

    max export \
      --model HuggingFaceTB/SmolLM2-135M-Instruct \
      --quantization-format nvfp4 \
      --targets '^language_model\.layers\.\d+\.mlp\.down_proj$' \
      --max-batch-size 1 \
      --output smollm2-nvfp4

.. click:: max._entrypoints.pipelines:cli_export
  :prog: max export
  :hide-description:
