# bartz/contrib/histobart/summarize_kernel.py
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

for g in ('RTX-PRO-6000','B200'):
    rows=[]
    for l in open(f'results/kernel_{g}_64.txt'):
        if 'us_per_tree' not in l: print(g, l.strip()[:300]); continue
        d=dict(kv.split('=') for kv in l.split())
        rows.append({k:(float(v) if '.' in v else int(v)) for k,v in d.items()})
    print(g)
    for n in (10000,100000,1000000,4000000):
        for r in (1,4):
            for m in (0,1,2):
                sel=[x for x in rows if x['n']==n and x['rows']==r and x['mode']==m]
                full=sorted([x for x in sel if x['debug']==0], key=lambda x:x['us_per_tree'])
                print(n,r,'mode',m,'auto:',[x['us_per_tree'] for x in sel if x['threads']==0 and x['debug']==0],'best:',[(x['threads'],x['ipt'],x['us_per_tree']) for x in full[:5]])
