"""Compare fixed, per-frame quota and estimated-risk cutoffs."""
import csv
from pathlib import Path
import sys

import numpy as np
from multiscale import predictions


def thresholds(scores, roi):
    yield 'fixed', np.log(9)
    ranked = np.sort(scores)[::-1]
    quota = (roi + 1) // 2
    # Diagnostic only: a quota can force unreliable predictions.
    yield 'half', ranked[quota-1] if len(ranked) >= quota else -np.inf
    # Sigmoid outputs are proxies, not calibrated error probabilities.
    costs = np.exp(-np.logaddexp(0, ranked))
    feasible = costs.cumsum() <= .05 * np.arange(1, len(scores)+1)
    if len(scores):
        feasible[:-1] &= ranked[:-1] != ranked[1:]
    ends = np.flatnonzero(feasible)
    yield 'risk5', ranked[ends[-1]] if ends.size else np.inf


def main(root):
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('test rule cutoff roi kept coverage_pct labeled bad2 bad_pct passes_half'.split())
    for target, _, roi, scores, labels, bad in predictions(root, ['single']):
        assert np.isfinite(scores).all()
        for rule, cutoff in thresholds(scores, roi):
            keep = scores >= cutoff
            n = int(keep.sum())
            k = int((keep & labels).sum())
            errors = int((keep & labels & bad).sum())
            writer.writerow([target, rule, cutoff, roi, n, round(100*n/roi, 3),
                             k, errors, round(100*errors/k, 3) if k else 'NA', n*2 >= roi])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
