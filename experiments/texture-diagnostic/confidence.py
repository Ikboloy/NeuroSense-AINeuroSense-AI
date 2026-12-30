"""Rank stereo matches by estimated correctness, without using disparity as input."""
import csv
import sys
import numpy as np
from noise import match, h, w

SCENES = ("random", "blank-center", "stripes")


def samples(scene, seed, shift, sigma):
    rng = np.random.default_rng(seed)
    x = np.indices((h, w))[1]
    a = rng.integers(256, size=x.shape)
    if scene == "blank-center":
        a[20:78, 50:146] = 128
    elif scene == "stripes":
        a = 200 * (x % 4 < 2)
    b = np.roll(a, -shift, axis=1)
    a, b = [np.clip(np.rint(im + rng.normal(0, sigma, x.shape)), 0, 255)
            for im in (a, b)]
    features, left, mask = candidates(a, b, 12, 26)
    return features, (abs(left[mask] - shift) <= 2).astype(float)


def candidates(a, b, limit, border, matcher=match):
    x = np.indices(a.shape)[1]
    left, gap = matcher(a, b, 1, limit)
    right, rgap = matcher(b, a, -1, limit)
    index = np.maximum(x - left, 0)
    diff = abs(left - np.take_along_axis(right, index, axis=1))
    mask = (x >= border) & (x < a.shape[1]-border) & (left > 0) & (diff <= 1) & (gap > 0)
    features = np.column_stack([v[mask] for v in (
        np.log1p(gap), np.log1p(np.take_along_axis(rgap, index, axis=1)),
        diff, abs(a - np.roll(a, 4, axis=1)), abs(a - np.roll(a, 1, axis=1)))])
    return features, left, mask


def train(data):
    rng = np.random.default_rng(73)
    x, y = map(np.concatenate, zip(*data))
    mean, scale = x.mean(0), x.std(0)
    x = (x - mean) / scale
    weights = rng.normal(0, .3, (x.shape[1], 8))
    bias = np.zeros(8)
    out = rng.normal(0, .3, 8)
    offset = 0.
    for _ in range(1500):
        i = rng.integers(len(y), size=512)
        z = np.tanh(x[i] @ weights + bias)
        delta = (1 / (1 + np.exp(-(z @ out + offset))) - y[i]) / len(i)
        grad = delta[:, None] * out * (1 - z*z)
        weights -= .1 * x[i].T @ grad
        bias -= .1 * grad.sum(0)
        out -= .1 * z.T @ delta
        offset -= .1 * delta.sum()
    return lambda f: np.tanh((f - mean) / scale @ weights + bias) @ out + offset


def main():
    score = train([samples(scene, 100*i+j, d, s)
                   for i, scene in enumerate(SCENES)
                   for j, (d, s) in enumerate((d, s) for d in range(1, 13) for s in (3, 10))])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("scene keep_pct candidates kept gap_bad2 mlp_bad2 gap_bad_pct mlp_bad_pct".split())
    total = np.zeros((3, 4), dtype=int)
    for i, scene in enumerate((*SCENES, "pooled")):
        counts = np.zeros_like(total)
        if scene == "pooled":
            counts = total
        else:
            for d in range(1, 13):
                seed = 1000 + 100*i + d
                x, y = samples(scene, seed, d, 10)
                order = np.random.default_rng(seed+500).permutation(len(y))
                x, y = x[order], y[order]
                ranks = [np.argsort(-v, kind="stable") for v in (x[:, 0], score(x))]
                for row, pct in zip(counts, (25, 50, 100)):
                    k = len(y)*pct//100
                    row += [len(y), k, *(int(k-y[r[:k]].sum()) for r in ranks)]
            total += counts
        assert counts[-1, 2] == counts[-1, 3]
        for pct, (n, k, a, b) in zip((25, 50, 100), counts):
            writer.writerow([scene, pct, n, k, a, b, round(100*a/k, 3), round(100*b/k, 3)])


if __name__ == "__main__":
    main()
