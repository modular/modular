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

.. raw:: markdown

    ## What the artifact holds

Besides the compiled graphs, every artifact holds these files:

- ``tokenizer/tables.blob``: the fast tokenizer's tables, compiled from the
  checkpoint's tokenizer files. The server loads them instead of compiling
  them again. The export leaves this file out when the build has no fast
  tokenizer, or when no tokenizer family matches the model.
- ``tokenizer/family.json``: the descriptor of a tokenizer family that a model
  package registers at run time rather than the fast tokenizer library
  building it in. The server registers it before it builds the tokenizer, so
  serving the artifact does not need the package. The export leaves this file
  out for a built-in family. The chat templates it writes already carry the
  family's template patches.
- ``LICENSE``: the MAX License, which covers the files that MAX generates.
- ``README.md``: the list of files under the MAX License and of files under
  the checkpoint's own license, such as the chat templates.

``metadata.json`` records the sha256 of every file. Before the server reads
any file, it compares each file with its hash. It refuses an artifact whose
``LICENSE`` is missing, changed or moved, and an artifact whose
``metadata.json`` doesn't list ``LICENSE`` or ``README.md``. Don't change,
remove or move ``LICENSE``, and keep it at the top of the artifact directory
with the other files.

``metadata.json`` also records the artifact format version. A server reads
only the format version of its own MAX release. For an artifact in an older
format, it stops with an error that lists what changed and tells you to export
again with the current MAX. For an artifact in a newer format, it tells you to
upgrade MAX.

.. raw:: markdown

    ## Export again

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

.. raw:: markdown

    ## Compile for other hardware

Pass ``--target`` to compile for a GPU the machine doesn't have. MAX compiles
on virtual devices, which have no memory to size the batch from, so
``--target`` requires ``--max-batch-size``:

.. code-block:: bash

    max export \
      --model Qwen/Qwen3.8-27B \
      --target cuda:sm_100 \
      --max-batch-size 8 \
      --output qwen38-sm100

.. raw:: markdown

    ## Quantize inside the graphs

Pass ``--quantization-format`` and ``--targets`` to quantize the matching
linear layers inside the exported graphs. The options select layers as they
do for `max quantize </cli/quantize>`_. The artifact holds no weights, so the
checkpoint stays in its source format. For example, quantize the MLP
projections of an Olmo 3 model to NVFP4:

.. code-block:: bash

    max export \
      --model allenai/Olmo-3-7B-Instruct \
      --quantization-format nvfp4 \
      --targets 'layers\.\d+\.mlp\.\w+_proj$' \
      --max-batch-size 1 \
      --output olmo3-nvfp4

The log reports how many weight tensors the graphs quantize, such as
``Quantizing 96 weight tensors.`` When the patterns match no layer, the
command still writes the artifact, so check the count.

.. click:: max._entrypoints.pipelines:cli_export
  :prog: max export
  :hide-description:
