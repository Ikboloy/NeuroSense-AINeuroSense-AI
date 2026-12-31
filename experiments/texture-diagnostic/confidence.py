"""After caching both archives as in residual.py:
OPENBLAS_NUM_THREADS=1 python confidence.py > confidence.csv
"""
import csv
import json
import numpy as np
from residual import fit, patches


def predict(z, w, v):
    d = z["disparity"]
    raw = d[d > 0].astype(float)
    h = np.maximum(patches(z) @ w, 0)
    proposal = np.clip(raw + np.clip(h @ v, -1, 1), 1, 72)
    shift = proposal - raw
    return raw, proposal, np.column_stack((h, shift, abs(shift)))


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


# Separate scenes prevent the gate from learning on in-sample corrections.
w, v = fit(False, True, ("Art", "Books", "Dolls", "Laundry"))
rows = []
for name in ("Moebius", "Reindeer"):
    with np.load(f"train05/{name}.npz") as z:
        raw, proposal, x = predict(z, w, v)
        gt = z["gt"][z["disparity"] > 0]
        useful = abs(proposal-gt) < abs(raw-gt)
        rows.append(np.column_stack((x, useful))[gt > 0])
data = np.vstack(rows)
x, y = data[:, :-1], data[:, -1]
mu, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
x = np.column_stack(((x-mu)/scale, np.ones(len(x))))
beta = np.zeros(x.shape[1])
for _ in range(300):
    beta -= .2 * (x.T @ (sigmoid(x @ beta)-y) / len(y))
with open("confidence_weights.json", "w") as out:
    json.dump({k: a.tolist() for k, a in dict(filters=w, projection=v,
              mean=mu, scale=scale, gate=beta).items()}, out, allow_nan=False)

print("scene,n,raw_bad,all_bad,gated_bad,raw_abs,all_abs,gated_abs,changed,improved,edge_bad,brier_sum,positive")
with open("adaptive2006.csv") as source:
    for row in csv.DictReader(source):
        name = row["scene"]
        with np.load(f"test06/{name}.npz") as z:
            raw, proposal, x = predict(z, w, v)
            p = sigmoid(((x-mu)/scale) @ beta[:-1] + beta[-1])
            gated = np.where(p >= .5, proposal, raw)
            assert len(raw) == int(row["kept"]) and np.isfinite(p).all()
            mask = z["disparity"] > 0
            gt = z["gt"][mask]
            ok = gt > 0
            a, b, c = [abs(t[ok]-gt[ok]) for t in (raw, proposal, gated)]
            assert len(a) == int(row["scored"]) and (a > 2).sum() == int(row["raw"])
            print(name, len(a), (a > 2).sum(), (b > 2).sum(), (c > 2).sum(),
                  a.sum(), b.sum(), c.sum(), (raw[ok] != gated[ok]).sum(),
                  (c < a).sum(), (c[z["edge"][mask][ok]] > 2).sum(),
                  ((p[ok]-(b < a))**2).sum(), (b < a).sum(), sep=",")
