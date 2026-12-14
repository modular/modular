:title: max quantize

Quantizes the linear layers you select in a model and writes the result as a
new checkpoint that you can serve with ``max serve``.

.. note::

    ``max quantize`` is experimental, and its options can change between
    releases.

For example, quantize the multilayer perceptron (MLP) projections in every
decoder layer of Gemma 4 31B to NVFP4:

.. code-block:: bash

    max quantize \
      --model google/gemma-4-31B-it \
      --quantization-format nvfp4 \
      --targets '(?:^|\.)layers\.\d+\.mlp\.(?:gate|up|down)_proj$' \
      --output gemma-4-31B-it-nvfp4

The output directory holds the quantized and unquantized weights, a
``config.json`` whose ``quantization_config`` names the format, and the source
model's other files, such as the tokenizer files. Serve the checkpoint from
that directory:

.. code-block:: bash

    max serve --model gemma-4-31B-it-nvfp4

.. raw:: markdown

    ## Choose a format MAX can serve

MAX serves a quantized checkpoint only when the model's architecture supports
the encoding that the ``--quantization-format`` weights use:

- ``nvfp4`` and ``mxfp4``: ``float4_e2m1fnx2``
- ``mxfp8``: ``float8_e4m3fn``

`max list </cli/list>`_ prints the encodings each architecture supports. When
the architecture lacks the encoding, the command logs a warning before it
quantizes and still writes the checkpoint. For example, the LFM3 architecture
supports only ``bfloat16``, so an NVFP4 run on ``LiquidAI/LFM3-1.7B`` logs:

.. code-block:: text

    WARNING: A nvfp4 checkpoint exported for Lfm3ForCausalLM will not be servable: serving it needs the 'float4_e2m1fnx2' encoding, but the architecture supports only: bfloat16.

.. raw:: markdown

    ## Select the layers to quantize

Target the MLP projections, and in a mixture-of-experts model, the expert
projections. Each ``--targets`` value is a Python regular expression. MAX
searches for it in the module path of each linear layer, such as
``language_model.layers.0.mlp.down_proj`` in Gemma 4. The module path can
differ from the layer's tensor name in the checkpoint, which is
``model.language_model.layers.0.mlp.down_proj`` for the same layer. Pass
``--targets`` more than once to quantize the layers that any pattern matches.
To print the model's module tree, add ``--verbose``.

MAX runs ``q_proj``, ``k_proj``, and ``v_proj`` as one matmul, and
``gate_proj`` and ``up_proj`` as another. The patterns must match every layer
in such a group or none of them. When they match part of a group, the command
raises an error that names the layers it matched and the layers it left out.

When a matched layer uses the architecture's own projection class, the command
replaces it with a ``QuantizedLinear`` and logs a warning that starts with
``Replaced a custom`` and names the class.

When the patterns match no layer, the command writes no checkpoint and exits
with status 0. The log shows the count and the reason:

.. code-block:: text

    INFO: Quantizing 0 weight tensors.
    INFO: No quantizers inserted, aborting export.

.. raw:: markdown

    ## Measure the quantization error

To see how far each quantized weight moved from the source weight, pass a
directory to ``--error-report-dir``. Quantize the MLP projections of
LFM3, which the architecture names ``w1``, ``w2``, and ``w3``:

.. code-block:: bash

    max quantize \
      --model LiquidAI/LFM3-1.7B \
      --quantization-format nvfp4 \
      --targets '(?:^|\.)layers\.\d+\.feed_forward\.w[123]$' \
      --output lfm3-nvfp4 \
      --error-report-dir lfm3-nvfp4-error

After it writes the checkpoint, the command prints one row per quantized
weight, with the largest relative error first. The first rows look like
this:

.. code-block:: text

    layer                                    rel_error    snr_db     max_abs
    ------------------------------------------------------------------------
    model.layers.1.feed_forward.w1.weight   9.5059e-02     20.44  2.8460e-02
    model.layers.20.feed_forward.w2.weight  9.5047e-02     20.44  2.4972e-02
    model.layers.0.feed_forward.w3.weight   9.5033e-02     20.44  1.5648e-02

``rel_error`` is the norm of the difference between the quantized and source
weights, divided by the norm of the source weight. ``snr_db`` is the
signal-to-quantization-noise ratio in decibels, and ``max_abs`` is the largest
absolute difference in one element. The command also writes the report to
``quant_error_report.json`` in that directory. ``--error-report-dir`` doesn't
work with ``--eager``.

For NVFP4, ``--mse-sweep-scales`` picks each block's scale to minimize the
quantization error.

.. raw:: markdown

    ## Quantization options

Choose the model to quantize with ``--model``, as for ``max serve``. These
options control the quantization:

- ``--output``: The directory that receives the checkpoint. Required.
- ``--quantization-format``: The format, one of ``nvfp4``, ``mxfp8``, or
  ``mxfp4``. Defaults to ``nvfp4``.
- ``--targets``: A regular expression that matches the module paths of the
  linear layers to quantize. Required. Repeat it to add patterns.
- ``--source-format``: ``bf16`` or ``fp8``. When set, the command checks that
  every targeted weight has that format in the source checkpoint.
- ``--error-report-dir``: The directory that receives the per-weight error
  report.
- ``--mse-sweep-scales``: When set, the command searches each NVFP4 block's
  scale for the smallest error.
- ``--verbose``: When set, the command prints the model's module tree with the
  quantized layers in place.

``max quantize`` builds the model's pipeline to load the model, so the full
option list also includes every model and pipeline option:

.. click:: max._entrypoints.pipelines:quantize
  :prog: max quantize
  :hide-description:
