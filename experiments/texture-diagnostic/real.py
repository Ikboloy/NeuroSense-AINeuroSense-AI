"""Frozen synthetic confidence model on two rectified stereo pairs."""
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from confidence import SCENES, candidates, samples, train


def load_pair(root, i):
    size = (480, 270)
    def read(side):
        with Image.open(root / f'im{side}({i}).png') as im:
            assert im.size == (1920, 1080)
            return np.asarray(im.convert('L').resize(size, Image.Resampling.BOX), float)

    x, left, mask = candidates(read(0), read(1), 72, 74)
    with (root / f'disp0({i}).pfm').open('rb') as f:
        assert f.readline().strip() == b'Pf'
        assert f.readline().split() == [b'1920', b'1080']
        assert float(f.readline()) < 0
        raw = np.fromfile(f, '<f4').reshape(1080, 1920)[::-1]
    gt = raw[2::4, 2::4] / 4
    valid = np.isfinite(gt) & (gt > 0)
    assert gt[valid].max() <= 72
    return x, left, mask, gt, valid


def evaluate(root, i, score, cutoff):
    x, left, mask, gt, valid = load_pair(root, i)
    logits = score(x)
    keep = mask.copy()
    keep[mask] = logits >= cutoff
    roi = 270 * (480 - 148)
    decision = keep.sum() >= roi / 2
    for name, selected in [('base', mask), ('mlp', keep), ('gate', keep & decision)]:
        err = abs(left[selected & valid] - gt[selected & valid])
        bad = int((err > 2).sum())
        yield [i, name, roi, int(selected.sum()), round(100*selected.sum()/roi, 3),
               err.size, bad, round(100*bad/err.size, 3) if err.size else 'NA']

    # Group equal color runs into compact SVG paths. No input photos embedded.
    bins = np.zeros(mask.shape, int)
    bins[mask] = 1 + np.searchsorted([-2, cutoff, 2, 4], logits, side='right')
    paths = [''] * 6
    for y, row in enumerate(bins):
        edges = np.r_[0, np.flatnonzero(np.diff(row))+1, len(row)]
        for a, b in zip(edges, edges[1:]):
            if row[a]:
                paths[row[a]] += f'M{a} {y}h{b-a}'
    with open(f'confidence-{i}.svg', 'w') as out:
        print('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 300" width="960" height="600">', file=out)
        print('<rect width="480" height="300" fill="#101928"/>', file=out)
        colors = ['#101928','#bd4958','#ff9966','#18898e','#41d5ad','#c2ffaf']
        for color, path in zip(colors[1:], paths[1:]):
            print(f'<path transform="translate(0 .5)" stroke="{color}" d="{path}"/>', file=out)
        for j, label in enumerate(['Unknown', 'Low', 'Reject', 'Keep', 'High', 'Highest']):
            print(f'<rect x="{80*j+6}" y="281" width="9" height="9" stroke="white" fill="{colors[j]}"/>'
                  f'<text x="{80*j+20}" y="290" font-family="sans-serif" font-size="10" fill="white">{label}</text>', file=out)
        print('</svg>', file=out)


if __name__ == '__main__':
    model = train([samples(scene, 100*i+j, d, sigma)
                   for i, scene in enumerate(SCENES)
                   for j, (d, sigma) in enumerate(product(range(1, 13), (3, 10)))])
    with open('selective.csv') as f:
        threshold = float(next(r['threshold'] for r in csv.DictReader(f) if r['method'] == 'mlp'))
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('pair method roi kept coverage_pct labeled bad2 bad_pct'.split())
    for pair in (1, 2):
        writer.writerows(evaluate(Path(sys.argv[1]), pair, model, threshold))
