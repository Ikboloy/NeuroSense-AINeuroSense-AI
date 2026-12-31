"""Run in experiments/texture-diagnostic with NumPy, Pillow, Node:
python matched.py ALL-2views.zip --cache train05
python matched.py scenes06.zip --2006 --cache test06
OPENBLAS_NUM_THREADS=1 python residual.py > residual.csv
OPENBLAS_NUM_THREADS=1 python residual.py --huber > huber.csv
Add --audit to either command to append threshold diagnostics.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def patches(z):
    # Shared 5x5 convolution via im2col, evaluated only at retained centers.
    d = z["disparity"].astype(float)
    keep = d > 0

    def windows(a):
        return np.lib.stride_tricks.sliding_window_view(
            np.pad(a, 2), (5, 5))[keep].reshape(-1, 25)

    neighbors = windows(d)
    mask = neighbors > 0
    delta = np.clip((neighbors-d[keep][:, None])/3, -1, 1)
    gray = z["gray"].astype(float)
    contrast = np.abs(windows(gray)-gray[keep][:, None])/255
    return np.column_stack((mask*delta, mask, mask*contrast))


def fit(huber):
    rng = np.random.default_rng(42)
    points = []
    for name in ("Art", "Books", "Dolls", "Laundry", "Moebius", "Reindeer"):
        with np.load(f"train05/{name}.npz") as z:
            d, gt = z["disparity"], z["gt"]
            keep = d > 0
            ok = gt[keep] > 0
            target = np.clip(gt[keep]-d[keep], -1, 1)
            points.append(np.column_stack((patches(z)[ok], target[ok])))
    data = np.vstack(points)
    assert len(data) == 281472
    # 16 ReLU filters, then a linear 1x1 convolution. SGD with momentum.
    w = rng.normal(0, .1, (75, 16))
    v = rng.normal(0, .05, 16)
    dw, dv = np.zeros_like(w), np.zeros_like(v)
    for epoch in range(12):
        rng.shuffle(data)
        for batch in np.array_split(data, 275):
            x = batch[:, :-1]
            h = np.maximum(x @ w, 0)
            error = h @ v - batch[:, -1]
            if huber:
                error = np.clip(error, -.25, .25)
            error /= len(batch)
            dw = .9*dw + x.T @ ((error[:, None]*v)*(h > 0))
            dv = .9*dv + h.T @ error
            w -= .02*dw
            v -= .02*dv
    return w, v


parser = argparse.ArgumentParser()
parser.add_argument("--huber", action="store_true", help="Huber delta = 0.25 px")
parser.add_argument("--audit", action="store_true")
args = parser.parse_args()
w, v = fit(args.huber)
with open("huber_weights.json" if args.huber else "residual_weights.json", "w") as output:
    json.dump({"filters": w.tolist(), "projection": v.tolist()}, output, allow_nan=False)
print("scene,scored,raw,fixed5,adaptive,cnn,edge_n,edge_cnn,corrected,introduced" +
      (",raw_exact2,introduced_at2,raw_abs_sum,cnn_abs_sum" if args.audit else ""))
with open("adaptive2006.csv") as source:
    for row in csv.DictReader(source):
        name = row["scene"]
        with np.load(f"test06/{name}.npz") as z:
            d = z["disparity"]
            keep = d > 0
            shift = np.clip(np.maximum(patches(z) @ w, 0) @ v, -1, 1)
            pred = np.clip(d[keep]+shift, 1, 72)
            assert np.isfinite(pred).all() and len(pred) == int(row["kept"])
            gt = z["gt"][keep]
            raw = (gt > 0) & (np.abs(d[keep]-gt) > 2)
            bad = (gt > 0) & (np.abs(pred-gt) > 2)
            edge = z["edge"][keep] & (gt > 0)
            assert (raw.sum(), edge.sum(), (gt > 0).sum()) == tuple(
                int(row[k]) for k in ("raw", "edge_n", "scored"))
            audit = []
            if args.audit:
                valid = gt > 0
                distance = np.abs(d[keep]-gt)
                exact = valid & (distance == 2)
                audit = [exact.sum(), (exact & bad).sum(), distance[valid].sum(),
                         np.abs(pred[valid]-gt[valid]).sum()]
            print(name, row["scored"], raw.sum(), row["fixed5"], row["adaptive"],
                  bad.sum(), edge.sum(), bad[edge].sum(), (raw & ~bad).sum(),
                  (bad & ~raw).sum(), *audit, sep=",")
