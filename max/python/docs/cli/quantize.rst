:title: max quantize

Quantizes the linear layers you select in a model and writes the result as a
new checkpoint directory.

.. note::

    ``max quantize`` is experimental, and its options can change between
    releases.

For example, quantize the attention projections in each decoder layer of a
Qwen3.8 model to MXFP8:

.. code-block:: bash

    max quantize \
      --model Qwen/Qwen3.8-27B \
      --quantization-format mxfp8 \
      --targets 'layers\.\d+\.(self_attn|linear_attn)\.\w*proj\w*$' \
      --output qwen38-mxfp8

``--quantization-format`` accepts ``nvfp4``, ``mxfp8``, and ``mxfp4``, and
defaults to ``nvfp4``.

Before it quantizes, the command checks whether the model's architecture can
serve a checkpoint in that format. If it can't, the command logs a warning and
writes the checkpoint anyway, so you can still inspect it.

The output directory holds the weights as safetensors, a ``config.json``
whose ``quantization_config`` names the format, and every other non-weight
file from the source model, such as the tokenizer files. Weights that no
pattern matches are copied unchanged, and the ``ignore`` list in
``quantization_config`` names the decoder modules that stay unquantized.

.. raw:: markdown

    ## Select the layers to quantize

Each ``--targets`` value is a Python regular expression that MAX searches for
in the module path of each linear layer in the MAX model, such as
``model.layers.0.linear_attn.out_proj``. The module path can differ from the
tensor name in the checkpoint, which is
``model.language_model.layers.0.linear_attn.out_proj`` for the same Qwen3.8
layer. Pass ``--targets`` more than once to quantize the layers
any pattern matches. To print the model's module tree, add ``--verbose``.

A layer that MAX fuses into one matmul is quantized whole: the patterns must
match all of ``q_proj``, ``k_proj``, and ``v_proj``, or all of ``gate_proj``
and ``up_proj``, or none of them.

When the patterns match no layer, the command writes no checkpoint and exits
with status 0. The log reports the count:

.. code-block:: text

    INFO: Quantizing 0 weight tensors.
    INFO: Exporting quantized weights to qwen38-mxfp8
    INFO: No quantizers inserted, aborting export.

.. click:: max._entrypoints.pipelines:quantize
  :prog: max quantize
  :hide-description:
