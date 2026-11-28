# bartz/src/bartz/__init__.py
#
# Copyright (c) 2024-2026, The Bartz Contributors
#
# This file is part of bartz.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
Super-fast BART (Bayesian Additive Regression Trees) in Python.

See the manual at https://bartz-org.github.io/bartz/docs
"""

from bartz import _workarounds

# apply before importing anything that could initialize a jax backend
_workarounds.apply_workarounds()

# on Python 3.15+, load the submodules imported below only on first access
__lazy_modules__ = ('bartz',)

from bartz import BART, bcf, grove, mcmcloop, mcmcstep, npz, prepcovars, stochtree  # noqa: F401
from bartz._interface import (  # noqa: F401
    Bart,
    DataFrame,
    OutcomeType,
    PredictKind,
    ScoreKind,
    ScoreTarget,
    Series,
    SparseConfig,
)
from bartz._version import __version__, __version_info__  # noqa: F401
