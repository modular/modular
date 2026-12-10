:title: max.nn.ep
:type: module
:lang: python
:wrapper_class: rst-module-autosummary

max.nn.ep
========================

.. automodule:: max.nn.ep
   :no-members:

.. currentmodule:: max.nn.ep

Configuration and buffers
-------------------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   EPBuffers
   EPConfig

Exchange
--------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   Grouped
   Route

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   combine
   combine_finish
   combine_local
   combine_send_one_device
   combine_start
   combine_wait_one_device
   dispatch
   dispatch_finish
   dispatch_local
   dispatch_one_device
   dispatch_start
   grouped_matmul_bounds

Fused expert FFN
----------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   mega_ffn_combine_send
   mega_ffn_fused
   mega_ffn_w4a8_combine_send
   mega_ffn_w4a8_combine_send_one_device

Functions
---------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   check_supported
