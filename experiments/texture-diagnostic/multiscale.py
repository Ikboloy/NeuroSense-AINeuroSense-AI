"""Two-resolution SAD fusion and held-out Motorcycle transfer."""
import csv
from pathlib import Path
from itertools import product
from zipfile import ZipFile
import sys

from PIL import Image
import numpy as np

from adapt import describe
from confidence import SCENES, candidates, samples, train

BORDER = 74


def mean(a, size):
    pad = size // 2
    s = np.pad(a, pad, mode='edge').cumsum(0).cumsum(1)
    s = np.pad(s, ((1, 0), (1, 0)))
    return (s[size:, size:] - s[:-size, size:] - s[size:, :-size] + s[:-size, :-size]) / size**2


def matcher(fuse):
    def match(a, b, direction, limit):
        costs = []
        for d in range(limit + 1):
            shifted = np.roll(b, direction*d, axis=1)
            cost = mean(abs(a - shifted), 5)
            if fuse:
                # Pool after shifting so odd shifts are represented too.
                h, w = a.shape
                diff = (a - shifted).reshape(h//2, 2, w//2, 2).mean((1, 3))
                coarse = mean(abs(diff), 7).repeat(2, 0).repeat(2, 1)
                cost = .35*cost + .65*coarse
            costs.append(cost)
        best = np.argmin(costs, axis=0)
        first, second = np.partition(costs, 1, axis=0)[:2]
        return best, second-first
    return match


def load(root, name, variant=""):
    def read(open_file):
        with open_file('disp0.pfm') as f:
            assert f.readline().strip() == b'Pf'
            w, h = map(int, f.readline().split())
            assert float(f.readline()) < 0
            gt = np.frombuffer(f.read(), '<f4').reshape(h, w)[::-1]
        # Trim bottom/right so each half-scale cell covers exactly 8x8 native pixels.
        W, H = w//8*8, h//8*8
        images = []
        for side in (0, "1" + variant):
            with open_file(f'im{side}.png') as f, Image.open(f) as im:
                assert im.size == (w, h)
                gray = im.convert('L').crop((0, 0, W, H))
                images.append(np.asarray(gray.resize((W//4, H//4), Image.Resampling.BOX), float))
        return images[0], images[1], gt[2:H:4, 2:W:4]/4

    if isinstance(name, int):
        return read(lambda file: (root / file.replace('.', f'({name}).')).open('rb'))
    with ZipFile(root / f'Motorcycle-{name}(1).zip') as archive:
        return read(lambda file: archive.open(f'Motorcycle-{name}/{file}'))


def predictions(root, methods, variant=""):
    frozen = train([samples(scene, 100*i+j, d, sigma)
                    for i, scene in enumerate(SCENES)
                    for j, (d, sigma) in enumerate(product(range(1, 13), (3, 10)))])
    for method in methods:
        data = {}
        for name in (1, 2, 'perfect', 'imperfect'):
            a, b, gt = load(root, name, variant if isinstance(name, str) else "")
            x, left, mask = candidates(a, b, 72, BORDER, matcher(method == "fusion"))
            valid = np.isfinite(gt) & (gt > 0)
            z, labels, bad = describe((x, left, mask, gt, valid), frozen)
            if method == "support":
                alt, gap = matcher(True)(a, b, 1, 72)
                z = np.column_stack((z, np.log1p(abs(alt[mask]-left[mask])), np.log1p(gap[mask])))
            roi = a.shape[0]*(a.shape[1]-2*BORDER)
            data[name] = z, labels, bad, roi
        for target, sources in [(1, [2]), (2, [1]), ('perfect', [1, 2]), ('imperfect', [1, 2])]:
            assert target not in sources
            model = train([(x[v], (~err[v]).astype(float))
                           for x, v, err, _ in (data[s] for s in sources)])
            z, labels, bad, roi = data[target]
            yield target, method, roi, model(z), labels, bad


def main(root):
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('test method roi kept coverage_pct labeled bad2 bad_pct passes_half'.split())
    for target, method, roi, scores, labels, bad in predictions(root, ("single", "fusion", "support")):
        keep = scores >= np.log(9)
        n = int(keep.sum())
        k = int((keep & labels).sum())
        errors = int((keep & labels & bad).sum())
        writer.writerow([target, method, roi, n, round(100*n/roi, 3),
                     k, errors, round(100*errors/k, 3) if k else 'NA', n*2 >= roi])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
