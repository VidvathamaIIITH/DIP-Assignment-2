"""List the overfull boxes of report/latex/main.log per section file (diagnostic helper for build_latex.py)."""
import os
import re
from collections import Counter

LOG = os.path.join(os.path.dirname(__file__), '..', 'report', 'latex', 'main.log')
log = open(LOG, encoding='latin-1').read()
pat = re.compile(r'\((?:\./)?sections/(\w+)\.tex|Overfull \\hbox \(([\d.]+)pt too wide\) '
                 r'(?:in paragraph at lines (\d+)|detected at line (\d+)|in alignment at lines (\d+))')
cur, res = None, []
for m in pat.finditer(log):
    if m.group(1):
        cur = m.group(1)
    else:
        res.append((cur, int(m.group(3) or m.group(4) or m.group(5)), float(m.group(2))))
big = [r for r in res if r[2] > 3]
print('overfull > 3pt per file:', Counter(r[0] for r in big))
for r in sorted(big, key=lambda r: -r[2])[:40]:
    print(r)
for pat2 in ('Undefined', 'undefined', 'Missing character', 'multiply defined', 'Float too large'):
    n = log.count(pat2)
    if n:
        print(pat2, n)
