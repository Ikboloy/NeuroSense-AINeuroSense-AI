"""Out-of-fold temperature scaling for stereo match correctness."""
import csv
from pathlib import Path
import sys

import numpy as np
from adaptive import thresholds
from multiscale import predictions


def sigmoid(x):
    return np.exp(-np.logaddexp(0, -x))


def fit(logits, y):
    # Minimize binary log loss by bisection on its inverse-temperature derivative.
    lo, hi = .05, 20.
    for _ in range(45):
        mid = (lo + hi) / 2
        if np.mean(logits * (sigmoid(mid * logits) - y)) > 0:
            hi = mid
        else:
            lo = mid
    return 2 / (lo + hi)


def metrics(scores, labels, bad, roi):
    p = sigmoid(scores[labels])
    y = (~bad[labels]).astype(float)
    bins = np.minimum((10*p).astype(int), 9)
    ece = abs(np.bincount(bins, weights=p-y)).sum()/len(y)
    brier = np.mean((p-y)**2)
    cutoff = dict(thresholds(scores, roi))['risk5']
    keep = scores >= cutoff
    selected = keep & labels
    k = int(selected.sum())
    b = int(bad[selected].sum())
    return [len(y), round(100*ece, 3), round(brier, 6), int(keep.sum()),
            round(100*keep.sum()/roi, 3), k, b, round(100*b/k, 3) if k else 'NA']


def main(root):
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('geometry right method temperature labeled ece_pct brier kept coverage_pct scored bad2 bad_pct'.split())
    for variant in ('', 'E', 'L'):
        rows = iter(predictions(root, ['single'], variant))
        if not variant:
            folds = [next(rows), next(rows)]
            assert [r[0] for r in folds] == [1, 2]
            x = np.concatenate([s[v] for _, _, _, s, v, _ in folds])
            y = np.concatenate([~b[v] for _, _, _, _, v, b in folds])
            temp = fit(x, y)
            assert np.logaddexp(0, (1-2*y.astype(float))*x/temp).mean() <= np.logaddexp(0, (1-2*y.astype(float))*x).mean()+1e-10
        for name, _, roi, scores, labels, bad in rows:
            if name not in ('perfect', 'imperfect'):
                continue
            for method, t in [('raw', 1.), ('scaled', temp)]:
                writer.writerow([name, 'im1'+variant, method, round(t, 7),
                                 *metrics(scores/t, labels, bad, roi)])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
