:title: max.experimental
:type: package
:lang: python
:wrapper_class: rst-index

max.experimental
================

Experimental APIs, such as the PyTorch integration in
:mod:`max.experimental.torch`. For tensors, use :mod:`max.tensor`; for ops,
:mod:`max.functional`; for sharding, :mod:`max.tensor.sharding`; and for
modules, :mod:`max.nn`.

.. caution::

    Experimental. The public API is not stable; names and module structure
    may change.

.. currentmodule:: max.experimental

Modules
-------

.. autosummary::
   :nosignatures:

   max.experimental.cascade
   max.experimental.torch

.. toctree::
   :maxdepth: 1
   :hidden:

   experimental.cascade
   experimental.torch
