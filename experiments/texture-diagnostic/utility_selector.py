"""Fit a post-filter utility regressor on generated planes, replay real outcomes."""
import csv
import sys
from itertools import product
from pathlib import Path
import numpy as np
from adaptive import thresholds
from adapt import describe
from confidence import SCENES, candidates, train, samples
from multiscale import load, matcher
from neural_selector import inputs, METHODS
from photometric import features, histogram, local
from selector import select


def plane(seed, texture, light):
    rng = np.random.default_rng(seed)
    h, w = 80, 160
    y, x = np.indices((h, w))
    a = rng.uniform(20, 230, (h, w))
    if texture == 'blocks':
        a = a[y//5, x//5]
    elif texture == 'waves':
        a = 120 + 70*np.sin(x/6 + y/16) + .2*(a-120)
    elif texture == 'stripes':
        a = 40 + 160*(x % 8 < 4) + .06*(a-120)
    elif texture == 'mixed':
        a[:, 50:110] = 120
    d = rng.integers(1, 13)
    b = np.roll(a, -d, 1)
    if light == 'gain':
        b *= rng.choice([.5, 1.5])
    elif light == 'gradient':
        b *= np.linspace(.45, 1.55, w)
    elif light == 'shadow':
        b[:, :80] *= .5
    def camera(im):
        return np.clip(np.rint(im+rng.normal(0, 4, im.shape)), 0, 255)
    return camera(a), camera(b), np.full(a.shape, d)


def measure(pair, gt, frozen, head, temp):
    x, left, mask = candidates(*pair, 12, 26, matcher(False))
    if not len(x):
        return 0., 0.
    z, _, bad = describe((x, left, mask, gt, np.ones_like(mask)), frozen)
    roi = gt.shape[0]*(gt.shape[1]-52)
    scores = head(z)/temp
    keep = scores >= dict(thresholds(scores, roi))['risk5']
    return keep.sum()/roi, bad[keep].mean() if keep.any() else 0.


def utility(cov, err):
    return cov*(1-10*err)


def fit(x, y):
    # Random hidden layer, multi-output ridge fit; each method gets every row.
    rng = np.random.default_rng(91)
    mu, sd = x.mean(0), x.std(0).clip(min=1e-6)
    w = rng.normal(0, .4, (6, 24))
    b = rng.normal(0, .5, 24)
    def hidden(v):
        return np.tanh((v-mu)/sd@w+b)
    h = hidden(x)
    weights = np.linalg.solve(h.T@h + np.eye(24), h.T@(y-y.mean(0)))
    return lambda v: METHODS[np.argmax(hidden(v)@weights+y.mean(0))]


def prepare(root):
    frozen = train([samples(scene, 100*i+j, d, s) for i, scene in enumerate(SCENES)
                    for j, (d, s) in enumerate(product(range(1, 13), (3, 10)))])
    data = []
    for i in (1, 2):
        z, valid, bad = features(*load(root, i), frozen)
        data.append((z[valid], (~bad[valid]).astype(float)))
    head = train(data)
    with open('calibration.csv') as f:
        temp = float(next(r['temperature'] for r in csv.DictReader(f) if r['method']=='scaled'))
    x, y, test = [], [], []
    for i, (texture, light, repeat) in enumerate(product(
            ['random','blocks','waves','mixed','stripes'],
            ['normal','gain','gradient','shadow'], range(6))):
        a, b, gt = plane(9000+i, texture, light)
        results = [measure(pair, gt, frozen, head, temp) for pair in
                   [(a,b), histogram(a,b), (local(a),local(b))]]
        if texture == 'stripes':
            test.append((light, repeat, a, b, dict(zip(METHODS,results))))
        else:
            x.append(inputs(a,b))
            y.append([utility(*r) for r in results])
    choose = fit(np.array(x), np.array(y))
    return frozen, head, temp, choose, test


def main(root):
    _, _, _, choose, test = prepare(root)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('scene condition policy method coverage_pct bad_pct utility'.split())
    def report(scene, condition, a, b, results):
        for policy, method in [('rule', select(a,b)[0]), ('learned', choose(inputs(a,b))),
                               ('constant_local','local')]:
            cov, err = results[method]
            writer.writerow([scene,condition,policy,method,round(100*cov,3),
                             round(100*err,3) if cov else 'NA',round(utility(cov,err),5)])
    for light, repeat, a, b, results in test:
        report('stripes',light+str(repeat),a,b,results)
    with open('photometric.csv') as f:
        cache = list(csv.DictReader(f))
    for name, variant in product(('perfect','imperfect'), ('','E','L')):
        a,b,_ = load(root,name,variant)
        results = {r['method']:(float(r['coverage_pct'])/100,float(r['bad_pct'])/100)
                   for r in cache if r['geometry']==name and r['right']=='im1'+variant}
        report(name,'im1'+variant,a,b,results)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
