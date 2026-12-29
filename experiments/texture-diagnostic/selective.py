"""Validation-selected stereo abstention; no per-frame quota."""
import csv
import sys
from itertools import product

import numpy as np
from confidence import SCENES, samples, train
from noise import h, w

ROI = h * (w - 52)


def frames(score, start, sigma):
    for i, scene in enumerate(SCENES):
        for d in range(1, 13):
            x, y = samples(scene, start + 100*i + d, d, sigma)
            yield scene, np.column_stack((x[:, 0], score(x))), y == 0


def cutoff(values, bad):
    # Maximize coverage at <=1% pooled validation error, keeping ties intact.
    order = np.argsort(-values)
    ranked = values[order]
    ends = np.r_[ranked[:-1] != ranked[1:], True]
    valid = np.flatnonzero(ends & (100 * bad[order].cumsum() <= np.arange(1, len(bad)+1)))
    return ranked[valid[-1]] if valid.size else np.inf


def main():
    score = train([samples(scene, 100*i+j, d, sigma)
                   for i, scene in enumerate(SCENES)
                   for j, (d, sigma) in enumerate(product(range(1, 13), (3, 10)))])
    _, features, errors = zip(*frames(score, 2000, 10))
    limits = [cutoff(v, np.concatenate(errors)) for v in np.concatenate(features).T]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("sigma method threshold scene frames empty candidates kept bad2 roi_pct bad_pct".split())
    for start, sigma in [(3000, 10), (4000, 30), (5000, 10), (6000, 30)]:
        test = list(frames(score, start, sigma))
        methods = [(0, "gap", limits[0]), (1, "mlp", limits[1]), (0, "all", None)]
        if start >= 5000:
            methods = [(1, "mlp_fresh", limits[1]), (1, "mlp_gate", limits[1])]
        for col, name, t in methods:
            for group in (*SCENES, "pooled"):
                n = empty = candidates = kept = bad = 0
                for scene, x, err in test:
                    if group not in (scene, "pooled"):
                        continue
                    keep = np.ones(len(err), bool) if t is None else x[:, col] >= t
                    if name == "mlp_gate" and keep.sum() < ROI / 2:
                        keep[:] = False
                    n += 1
                    empty += int(not keep.any())
                    candidates += len(err)
                    kept += int(keep.sum())
                    bad += int(err[keep].sum())
                assert 0 <= bad <= kept <= candidates <= n*ROI
                writer.writerow([sigma, name, t, group, n, empty, candidates, kept, bad,
                                 round(100*kept/(n*ROI), 3), round(100*bad/kept, 3) if kept else "NA"])


if __name__ == "__main__":
    main()
