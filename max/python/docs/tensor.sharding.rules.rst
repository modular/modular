:title: max.tensor.sharding.rules
:type: module
:lang: python
:wrapper_class: rst-module-autosummary

max.tensor.sharding.rules
=========================

.. automodule:: max.tensor.sharding.rules
   :no-members:

.. currentmodule:: max.tensor.sharding.rules

Buffer writes
-------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   buffer_store_rule
   buffer_store_slice_rule

Control flow
------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   cond_rule
   while_loop_rule

Convolution
-----------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   conv2d_rule
   conv2d_transpose_rule
   conv3d_rule

Elementwise ops
---------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   binary_rule
   cast_rule
   div_rule
   linear_binary_rule
   linear_unary_rule
   mul_rule
   ternary_rule
   unary_rule

Matrix multiplication
---------------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   matmul_rule
   outer_rule

Other ops
---------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   as_interleaved_complex_rule
   band_part_rule
   dequantize_rule
   fold_rule
   irfft_rule
   masked_scatter_rule
   qmatmul_rule
   resize_rule
   scatter_nd_add_rule
   scatter_nd_rule

Normalization
-------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   layer_norm_rule
   rms_norm_rule

Pooling
-------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   linear_pool_rule
   pool_rule

Reductions
----------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   cumsum_rule
   linear_reduce_rule
   reduce_rule
   softmax_rule

Shape and indexing ops
----------------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   argsort_rule
   broadcast_to_rule
   chunk_rule
   concat_rule
   flatten_rule
   gather_nd_rule
   gather_rule
   nonzero_rule
   pad_rule
   permute_rule
   repeat_interleave_rule
   reshape_rule
   scatter_add_rule
   scatter_rule
   slice_tensor_rule
   split_rule
   squeeze_rule
   stack_rule
   tile_rule
   top_k_rule
   transpose_rule
   unsqueeze_rule
