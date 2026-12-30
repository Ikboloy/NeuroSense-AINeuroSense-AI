"""Image-only routing; replay cached metrics only after selecting a method."""
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np
from photometric import histogram, local
from multiscale import load


def tiles(image):
    return np.array([[block.mean() for block in np.array_split(row, 8, axis=1)]
                     for row in np.array_split(image, 6)])


def select(a, b):
    """Return method, corrected pair and diagnostics for quarter-size stereo."""
    _, corrected = histogram(a, b)
    change = np.abs(corrected - b).mean()
    # Approximate horizontal alignment for the 0..72 disparity range.
    left = tiles(a[:, 72:])
    residual = min(np.median(abs(left - tiles(corrected[:, 72-d:corrected.shape[1]-d])))
                   for d in range(0, 73, 8))
    if residual > 10:
        return 'local', (local(a), local(b)), change, residual
    if change > 8:
        return 'histogram', (a, corrected), change, residual
    return 'raw', (a, b), change, residual


def main(root):
    if '--probe' in sys.argv:
        for i in (1, 2):
            a, b, _ = load(root, i)
            for tag, x in [('original', b), ('dark', b*.6),
                           ('gradient', b*np.linspace(.45, 1.4, b.shape[1]))]:
                method, _, change, residual = select(a, np.clip(np.rint(x), 0, 255))
                print(i, tag, method, round(change, 2), round(residual, 2))
        return
    decisions = []
    for variant, name in product(('', 'E', 'L'), ('perfect', 'imperfect')):
        a, b, _ = load(root, name, variant)
        method, _, change, residual = select(a, b)
        decisions.append((name, 'im1'+variant, method, change, residual))
    with open('photometric.csv') as f:
        cache = {(r['geometry'], r['right'], r['method']): r for r in csv.DictReader(f)}
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('geometry right selected change residual coverage_pct bad_pct passes_half'.split())
    for name, right, method, change, residual in decisions:
        row = cache[name, right, method]
        writer.writerow([name, right, method, round(change, 3), round(residual, 3),
                         row['coverage_pct'], row['bad_pct'], row['passes_half']])

    for policy in ('raw', 'histogram', 'local', 'auto'):
        rows = [cache[n, r, m if policy == 'auto' else policy] for n, r, m, *_ in decisions]
        passed = [r for r in rows if r['passes_half'] == 'True']
        print(policy, len(passed), 'passed; mean frame coverage / Bad-2 (all, passed):',
              [[round(np.mean([float(r[key]) for r in group]), 3)
                for key in ('coverage_pct', 'bad_pct')] for group in (rows, passed)], file=sys.stderr)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
