.. bartz/docs/guide/installation.rst
..
.. Copyright (c) 2024-2026, The Bartz Contributors
..
.. This file is part of bartz.
..
.. Permission is hereby granted, free of charge, to any person obtaining a copy
.. of this software and associated documentation files (the "Software"), to deal
.. in the Software without restriction, including without limitation the rights
.. to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
.. copies of the Software, and to permit persons to whom the Software is
.. furnished to do so, subject to the following conditions:
..
.. The above copyright notice and this permission notice shall be included in all
.. copies or substantial portions of the Software.
..
.. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
.. IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
.. FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
.. AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
.. LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
.. OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
.. SOFTWARE.

Installation
============

Install and set up Python. There are various ways to do it; my favorite one is to use `uv <https://docs.astral.sh/uv/>`_. Then:

.. code-block:: sh

    pip install bartz

(Or the equivalent command for your Python installation manager, e.g., :code:`uv add bartz`.) To install the latest development version, do instead

.. code-block:: sh

    pip install git+https://github.com/bartz-org/bartz.git

To install a specific commit, do

.. code-block:: sh

    pip install git+https://github.com/bartz-org/bartz.git@<commit hash>

`bartz` is meant to be used with GPUs. This requires to install special driver modules. To install support for a NVIDIA GPU, use one of these two extras:

.. code-block:: sh

    pip install bartz[cuda12]
    pip install bartz[cuda13]

The CUDA version can be read from the output of the command, e.g., :code:`nvidia-smi`. For other GPUs, follow `the installation instructions of jax <https://docs.jax.dev/en/latest/installation.html>`_.

CUDA kernels
------------

On NVIDIA GPUs, the heaviest parts of the MCMC can run with custom CUDA kernels in place of the jax implementation, which is typically 1.5 to 3 times as fast:

.. code-block:: python

    from bartz import Bart
    from bartz.mcmcstep import CudaReduction

    bart = Bart(X, y, init_kw=dict(resid_reduction_config=CudaReduction()))

This requires jax 0.12.1 or later. The releases of `bartz` come with the kernels already compiled; to compile them when installing the development version, first install `pixi <https://pixi.prefix.dev/latest/#installation>`_, which `bartz` uses to download the compiler. If the kernels do not support the configuration, the jax implementation is used. See `bartz.mcmcstep.CudaReduction`.
