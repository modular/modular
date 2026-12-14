:title: max.pipelines.speculative.driver
:type: module
:lang: python
:wrapper_class: rst-module-autosummary

max.pipelines.speculative.driver
================================

.. automodule:: max.pipelines.speculative.driver
   :no-members:

.. currentmodule:: max.pipelines.speculative.driver

Driver
------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   SequentialDriver
   SequentialProposer

Graph inputs
------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   DistributedInputs
   SequentialBatch

Draft state
-----------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   CarryDimNames
   DraftStepInput
   Proposed
   ReuseSpec

Draft cache
-----------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   DecodeKVSwap
   DraftCache

Experimental tensor adapters
----------------------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   TensorAdapter

Functions
---------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   gather_prefix_rows
   gather_variable_rows
   gather_verify_or_tail
   gather_verify_prefix
   mesh_verify_lengths
   replica_size
   slice_requests
   tensor_compat_verify
