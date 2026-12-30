"""Compare test-time brightness corrections with frozen confidence weights."""
import csv
import sys
from itertools import product
from pathlib import Path

import numpy as np
from adapt import describe
from calibration import metrics
from confidence import SCENES, candidates, samples, train
from multiscale import BORDER, load, matcher, mean


def histogram(a, b):
    def cdf(im):
        counts = np.bincount(im.astype(int).ravel(), minlength=256)
        return (counts.cumsum() - counts/2) / im.size, np.flatnonzero(counts)
    target, levels = cdf(a)
    source, _ = cdf(b)
    lut = np.interp(source, target[levels], levels)
    return a, lut[b.astype(int)]


def local(im):
    center = mean(im, 21)
    scale = np.sqrt(np.maximum(mean(im**2, 21) - center**2, 0) + 25)
    return np.clip(128 + 32*(im-center)/scale, 0, 255)


def features(a, b, gt, frozen):
    x, left, mask = candidates(a, b, 72, BORDER, matcher(False))
    valid = np.isfinite(gt) & (gt > 0)
    return describe((x, left, mask, gt, valid), frozen)


def main(root):
    frozen = train([samples(scene, 100*i+j, d, sigma)
                    for i, scene in enumerate(SCENES)
                    for j, (d, sigma) in enumerate(product(range(1, 13), (3, 10)))])
    training = []
    for i in (1, 2):
        z, valid, bad = features(*load(root, i), frozen)
        training.append((z[valid], (~bad[valid]).astype(float)))
    model = train(training)
    with open('calibration.csv') as f:
        reference = {(r['geometry'], r['right']): r for r in csv.DictReader(f)
                     if r['method'] == 'scaled'}
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('geometry right method labeled ece_pct brier kept coverage_pct scored bad2 bad_pct passes_half'.split())
    for variant, name in product(('E', 'L', ''), ('perfect', 'imperfect')):
        a, b, gt = load(root, name, variant)
        roi = a.shape[0]*(a.shape[1]-2*BORDER)
        ref = reference[name, 'im1'+variant]
        for method, pair in [('raw', (a, b)), ('histogram', histogram(a, b)),
                             ('local', (local(a), local(b)))]:
            z, labels, bad = features(*pair, gt, frozen)
            scores = model(z) / float(ref['temperature'])
            values = metrics(scores, labels, bad, roi)
            if method == 'raw':
                assert values[3] == int(ref['kept']) and values[6] == int(ref['bad2'])
            writer.writerow([name, 'im1'+variant, method, *values, values[3]*2 >= roi])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
