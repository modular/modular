:title: max export

Compiles a model's pipeline and writes the compiled graphs to a pipeline
artifact directory. ``max export`` takes the same model and pipeline options as
``max serve`` and builds the pipeline the same way.

For example, export the pipeline for a Qwen3.8 model:

.. code-block:: bash

    max export \
      --model Qwen/Qwen3.8-27B \
      --max-batch-size 1 \
      --output qwen38

The command adds ``.m`` to the ``--output`` path when it's missing, so this
example writes ``qwen38.m``. The directory holds a subdirectory of compiled
graphs for each pipeline role, such as ``decoder`` and ``sampler``, along with
files such as ``artifact.json`` and ``metadata.json`` and the tokenizer. The
model weights stay in the checkpoint.

Serve the artifact
------------------

Pass the artifact to ``max serve`` as the model. The server boots the Rust
engine (Mach) on the compiled graphs, without compiling them again:

.. code-block:: bash

    max serve --model qwen38.m

The server reads the settings the artifact was exported with, including the
model, batch size, maximum length and devices. It downloads the tokenizer and
weights at the checkpoint revision the export read. To change one of those
settings, export again: the server refuses those flags beside an artifact. It
takes ``--served-model-name``, ``--port`` and the other server options.

Only Mach serves an artifact. ``max serve`` stops with an error when the build
has no Mach runtime, when the artifact targets a CPU, and when the artifact
needs a feature the Mach worker lacks, such as speculative decoding. It also
stops on ``--no-cascade`` and ``--headless``, which use the Python engine.

Export again
------------

``metadata.json`` records the settings the artifact was exported with. When
you run ``max export`` again with the same ``--output``, the command compares
them with the new ones:

- If the settings and the MAX version match, the command skips the build and
  keeps the artifact.
- If anything differs, the command stops and lists each changed setting. If
  the change is intentional, run the command again with ``--overwrite`` to
  rebuild the artifact and replace it.

``--overwrite`` only replaces a pipeline artifact. Any other directory at the
path stops the command.

Compile for other hardware
--------------------------

Pass ``--target`` to compile for a GPU the machine doesn't have. MAX compiles
on virtual devices, which have no memory to size the batch from, so
``--target`` requires ``--max-batch-size``:

.. code-block:: bash

    max export \
      --model Qwen/Qwen3.8-27B \
      --target cuda:sm_100 \
      --max-batch-size 8 \
      --output qwen38-sm100

Quantize inside the graphs
--------------------------

Pass ``--quantization-format`` and ``--targets`` to quantize the matching
linear layers inside the exported graphs. The options select layers as they
do for `max quantize </cli/quantize>`_. The artifact holds no weights, so the
checkpoint stays in its source format:

.. code-block:: bash

    max export \
      --model Qwen/Qwen3.8-27B \
      --quantization-format nvfp4 \
      --targets 'layers\.\d+\.mlp\.down_proj$' \
      --max-batch-size 1 \
      --output qwen38-nvfp4

.. click:: max._entrypoints.pipelines:cli_export
  :prog: max export
  :hide-description:
