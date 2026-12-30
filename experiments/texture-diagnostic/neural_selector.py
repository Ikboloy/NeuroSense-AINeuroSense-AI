"""Learn a preprocessing choice from sparse stereo error on augmented training pairs."""
import csv
import sys
from pathlib import Path
import numpy as np
from selector import histogram, local, load, tiles

METHODS = ('raw', 'histogram', 'local')


def inputs(a, b):
    _, c = histogram(a, b)
    left = tiles(a[:, 72:])
    residual = min(np.median(abs(left - tiles(c[:, 72-d:c.shape[1]-d]))) for d in range(0, 73, 8))
    return np.array([abs(c-b).mean(), residual, abs(a.mean()-b.mean()),
                     abs(a.std()-b.std()), (b < 5).mean(), (b > 250).mean()])


def examples(root):
    rng = np.random.default_rng(42)
    for i in (1, 2):
        a, b, gt = load(root, i)
        y, x = np.where(np.isfinite(gt) & (gt > 0))
        idx = np.flatnonzero((x >= 74) & (x < a.shape[1]-74) & (y >= 2) & (y < len(a)-2))
        idx = rng.choice(idx, 768, replace=False)
        y, x = y[idx], x[idx]
        offsets = np.arange(73)

        def loss(l, r):
            patches = np.lib.stride_tricks.sliding_window_view
            lp = patches(l, (5, 5))[y-2, x-2]
            rp = patches(r, (5, 5))[y[:, None]-2, x[:, None]-2-offsets]
            best = abs(lp[:, None]-rp).sum((2, 3)).argmin(1)
            return (abs(best-gt[y, x]) > 2).mean()

        yy, xx = np.indices(a.shape)/np.array(a.shape)[:, None, None]
        for j in range(36):
            gain = rng.uniform(.45, 1.65)
            angle = rng.uniform(0, 2*np.pi)
            ramp = (xx-.5)*np.cos(angle)+(yy-.5)*np.sin(angle)
            image = (b+rng.uniform(-6, 6), b*gain, b*(1+gain*ramp))[j % 3]
            r = np.clip(np.rint(image), 0, 255)
            losses = [loss(a, r), loss(*histogram(a, r)), loss(local(a), local(r))]
            yield inputs(a, r), np.argmin(losses)


def fit(data, balanced=False):
    x, y = map(np.array, zip(*data))
    print('training labels:', np.bincount(y, minlength=3), file=sys.stderr)
    mu, sd = x.mean(0), x.std(0).clip(min=1e-6)
    x = (x-mu)/sd
    rng = np.random.default_rng(73)
    w = rng.normal(0, .3, (6, 8))
    v = rng.normal(0, .3, (8, 3))
    b, c = np.zeros(8), np.zeros(3)
    weights = len(y)/(3*np.bincount(y)[y, None]) if balanced else 1.0
    targets = np.eye(3)[y]
    for _ in range(800):
        h = np.tanh(x@w+b)
        s = h@v+c
        p = np.exp(s-s.max(1, keepdims=True))
        delta = weights*(p/p.sum(1, keepdims=True)-targets)/len(x)
        grad = (delta@v.T)*(1-h*h)
        v -= .1*(h.T@delta+.001*v)
        w -= .1*(x.T@grad+.001*w)
        b -= .1*grad.sum(0)
        c -= .1*delta.sum(0)

    def choose(a, right):
        h = np.tanh((inputs(a, right)-mu)/sd@w+b)
        return METHODS[np.argmax(h@v+c)]
    return choose


def main(root):
    data = list(examples(root))
    choose, balanced = fit(data), fit(data, True)
    decisions = []
    for geometry in ('perfect', 'imperfect'):
        for variant in ('', 'E', 'L'):
            a, b, _ = load(root, geometry, variant)
            decisions.append((geometry, 'im1'+variant, choose(a, b), balanced(a, b)))
    with open('photometric.csv') as f:
        cache = {(r['geometry'], r['right'], r['method']): r for r in csv.DictReader(f)}
    with open('selector.csv') as f:
        rules = {(r['geometry'], r['right']): r['selected'] for r in csv.DictReader(f)}
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('geometry right policy method coverage_pct bad_pct passes_half'.split())
    for g, r, method, alternative in decisions:
        for policy, m in [('rule', rules[g, r]), ('mlp', method), ('balanced', alternative)]:
            row = cache[g, r, m]
            writer.writerow([g, r, policy, m, row['coverage_pct'], row['bad_pct'], row['passes_half']])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
