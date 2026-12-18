# bartz/contrib/histobart/tests/hb_plugin.py
#
# Copyright (c) 2026, The Bartz Contributors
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

"""Pytest plugin running the bartz test suite with the kernels as defaults.

    HISTOBART_DEFAULT=full|fused pytest -p hb_plugin ...

Records how many times each kernel entry point was traced, to check the
suite did exercise them.
"""

import json
import os
from collections import Counter
from pathlib import Path

import pytest

COUNTS = Counter()


@pytest.hookimpl(trylast=True)
def pytest_sessionstart(session):  # noqa: ARG001
    variant = os.environ.get('HISTOBART_DEFAULT', '')
    if variant not in ('full', 'fused', 'trees'):
        return

    # import here, after the conftest of bartz installed its import hooks
    from bartz.mcmcstep import AutoOneHotOrPopcountReduction, _state

    import histobart
    from histobart import HistocacheReduction, _reduction

    if variant == 'full':
        defaults = dict(
            resid_reduction_config=HistocacheReduction(sweep=True),
            count_reduction_config=HistocacheReduction(
                grow=True, fallback=AutoOneHotOrPopcountReduction()
            ),
        )
    elif variant == 'trees':
        defaults = dict(
            resid_reduction_config=HistocacheReduction(
                sweep=True, general=True, data=True, trees=True
            ),
            count_reduction_config=HistocacheReduction(
                grow=True, fallback=AutoOneHotOrPopcountReduction()
            ),
        )
    else:
        defaults = dict(resid_reduction_config=HistocacheReduction(fused=True))

    f, patched = _state.init, 0
    while f is not None:
        kwd = getattr(f, '__kwdefaults__', None)
        if kwd and 'resid_reduction_config' in kwd:
            f.__kwdefaults__ = dict(kwd, **defaults)
            patched += 1
        f = getattr(f, '__wrapped__', None)
    assert patched, 'could not patch the defaults of bartz.mcmcstep.init'

    def counting(name):
        orig = getattr(_reduction, name)

        def wrapper(*a, **k):
            COUNTS[name] += 1
            return orig(*a, **k)

        setattr(_reduction, name, wrapper)

    for name in (
        'sweep', 'grow', 'accept_moves', 'sum_by_index', 'count', 'step_trees',
        'pre_step', 'resid_moments', 'gsweep',
    ):
        counting(name)
    histobart.register()


def pytest_sessionfinish(session, exitstatus):  # noqa: ARG001
    out = Path(os.environ.get('HISTOBART_COUNTS_DIR', '/tmp/hb_counts'))  # noqa: S108
    out.mkdir(parents=True, exist_ok=True)
    counts = dict(COUNTS)
    if COUNTS:
        from histobart import _reduction

        counts.update({'trace:' + k: v for k, v in _reduction.TRACES.items() if v})
    (out / f'{os.getpid()}.json').write_text(json.dumps(counts))
