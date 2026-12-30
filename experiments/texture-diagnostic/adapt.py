"""Cross-scene supervised confidence adaptation; diagnostics before frame rejection."""
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np
from confidence import SCENES, samples, train
from real import load_pair

ROI = 270 * (480 - 148)


def describe(pair, frozen):
    x, left, mask, gt, valid = pair
    # Local support from predictions only. No reference disparities in features.
    support = []
    for radius in (1, 3, 6):
        size = 2 * radius + 1
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(left, radius, constant_values=-100), (size, size))
        support.append((abs(windows[mask] - left[mask, None, None]) <= 1).mean((1, 2)))
    z = np.column_stack([x, frozen(x), *support])
    return z, valid[mask], abs(left[mask] - gt[mask]) > 2


def main(root):
    frozen = train([samples(scene, 100*i+j, d, sigma)
                    for i, scene in enumerate(SCENES)
                    for j, (d, sigma) in enumerate(product(range(1, 13), (3, 10)))])
    with open('selective.csv') as f:
        cutoff = float(next(r['threshold'] for r in csv.DictReader(f) if r['method'] == 'mlp'))
    pairs = {i: describe(load_pair(root, i), frozen) for i in (1, 2)}
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('train_pair test_pair method kept coverage_pct labeled bad2 bad_pct passes_half'.split())
    for source, target in [(1, 2), (2, 1)]:
        x, valid, bad = pairs[source]
        model = train([(x[valid], (~bad[valid]).astype(float))])
        z, labeled, errors = pairs[target]
        baseline = z[:, 5] >= cutoff
        score = model(z)
        equal = np.zeros(len(z), bool)
        equal[np.argsort(-score, kind='stable')[:baseline.sum()]] = True
        assert equal.sum() == baseline.sum()
        for name, keep in [('frozen', baseline), ('matched', equal),
                           ('adapted', score >= np.log(9))]:
            n = int(keep.sum())
            k = int((keep & labeled).sum())
            b = int((keep & labeled & errors).sum())
            writer.writerow([source if name != 'frozen' else '-', target, name, n,
                             round(100*n/ROI, 3), k, b, round(100*b/k, 3) if k else 'NA',
                             n >= ROI/2])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
