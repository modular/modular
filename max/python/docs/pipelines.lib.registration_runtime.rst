:title: max.pipelines.lib.registration_runtime
:type: module
:lang: python
:wrapper_class: rst-module-autosummary

max.pipelines.lib.registration_runtime
======================================

.. automodule:: max.pipelines.lib.registration_runtime
   :no-members:

.. currentmodule:: max.pipelines.lib.registration_runtime

Deployment
----------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   DeploymentConfig
   ExpertParallelDeploymentConfig
   ModuleRuntime

Expert parallelism
------------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   ExpertParallelExchange
   ExpertParallelInputs

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   ep_input_tree
   initialize_ep_comm_buffers
   uses_expert_parallel_exchange

Weights
-------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   prepare_weights
   role_weights

Graph constants
---------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   ConstantInputs

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   allocate_static_buffers

Batch context lengths
---------------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   BatchContextLengths

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   batch_context_length_types
