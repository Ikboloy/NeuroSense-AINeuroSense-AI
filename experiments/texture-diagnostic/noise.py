"""Noise stress test for the NumPy SAD matcher from uniqueness.py."""
import csv
import sys
import numpy as np

h, w, d = 96, 192, 6
# Mean SAD in 5x5 windows; search integer disparities 0..12.
def match(a, b, direction, max_shift=12):
    costs = []
    for k in range(max_shift + 1):
        v = np.abs(a.astype(float) - np.roll(b, direction*k, axis=1))
        z = np.pad(v, 2, mode="edge")
        costs.append(np.lib.stride_tricks.sliding_window_view(z, (5,5)).mean(axis=(-1,-2)))
    best_two = np.partition(costs, 1, axis=0)[:2]
    return np.argmin(costs, axis=0), best_two[1] - best_two[0]


def evaluate(scene, sigma, seed):
    rng = np.random.default_rng(seed)
    x = np.indices((h, w))[1]
    clean = rng.integers(0, 256, (h, w))
    if scene == "stripes":
        clean = (x % 4 < 2) * 200
    elif scene == "blank-center":
        clean[20:78, 50:146] = 128
    other = np.roll(clean, -d, axis=1)
    other[:, -d:] = 0

    def noisy(image):
        return np.clip(np.rint(image + rng.normal(0, sigma, image.shape)), 0, 255)

    a, b = noisy(clean), noisy(other)
    left, gap = match(a, b, 1)
    right, _ = match(b, a, -1)
    roi = (x >= 26) & (x < w - 26)
    back = np.take_along_axis(right, np.maximum(x - left, 0), axis=1)
    lr = roi & (left > 0) & (abs(left - back) <= 1)
    for threshold in (0, 1, 3, 6):
        keep = lr & (gap > threshold)
        errors = abs(left[keep] - d)
        yield [int(roi.sum()), errors.size, int((errors > 2).sum()), int(errors.sum())]


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("scene sigma gap_gt evaluated retained bad2 coverage_pct bad2_retained_pct mae_px".split())
    for scene in ("random", "blank-center", "stripes"):
        for sigma in (0, 3, 10):
            counts = np.sum([list(evaluate(scene, sigma, seed)) for seed in range(47, 52)], axis=0)
            assert np.all(np.diff(counts[:, 1]) <= 0)
            if sigma == 0 and scene == "stripes":
                assert counts[0, 1] == 0
            if sigma == 0 and scene == "random":
                assert counts[0, 1] == counts[0, 0] and counts[0, 3] == 0
            for gap, (n, k, bad, total) in zip((0, 1, 3, 6), counts):
                writer.writerow([scene, sigma, gap, n, k, bad, round(100*k/n, 3),
                                 round(100*bad/k, 3) if k else "NA",
                                 round(total/k, 4) if k else "NA"])


if __name__ == "__main__":
    main()

