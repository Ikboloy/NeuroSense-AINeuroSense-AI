"""Run python edge_gate.py > edge_gate.csv with Node, Pillow and NumPy."""
import json
import subprocess
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from PIL import Image
from residual import patches

BASE = "https://vision.middlebury.edu/stereo/data/scenes2001/data/"
space = Path(__file__).resolve().parent / "space"
js = "\n".join((space / f).read_text() for f in ("weights.js", "stereo.js"))
js += """
const [w,h] = process.argv.slice(1).map(Number);
const buf = require('fs').readFileSync(0);
const {score,d} = infer(buf.subarray(0,w*h),buf.subarray(w*h),w,h);
for(let i=0;i<d.length;i++) if(score[i]<0.95) d[i]=0;
process.stdout.write(Buffer.from(d));
"""



def boundary(gt):
    """Evaluation only: disparity jump >2 to a labeled 4-neighbor."""
    edge = np.zeros_like(gt, dtype=bool)
    for axis in (0, 1):
        x = gt.swapaxes(0, axis)
        e = edge.swapaxes(0, axis)
        jump = (x[1:] > 0) & (x[:-1] > 0) & (np.abs(np.diff(x, axis=0)) > 2)
        e[1:] |= jump
        e[:-1] |= jump
    return edge



def read(scene, file):
    path = Path(scene+"_"+file)
    if not path.exists():
        urlretrieve(BASE+scene+"/"+file, path)
    with Image.open(path) as im:
        return np.asarray(im.convert("L"))


weights = json.loads(Path("confidence_weights.json").read_text())
w, v, mu, scale, beta = (np.array(weights[k]) for k in
                          ("filters", "projection", "mean", "scale", "gate"))


def stereo(a, b):
    h, width = a.shape
    out = subprocess.check_output(["node", "-e", js, str(width), str(h)],
                                  input=a.tobytes()+b.tobytes())
    d = np.frombuffer(out, dtype=np.uint8).reshape(a.shape)
    return d


def refine(a, d):
    keep = d > 0
    raw = d[keep].astype(float)
    hidden = np.maximum(patches({"gray": a, "disparity": d}) @ w, 0)
    proposal = np.clip(raw + np.clip(hidden @ v, -1, 1), 1, 72)
    shift = proposal - raw
    x = np.column_stack((hidden, shift, abs(shift)))
    logit = ((x-mu)/scale) @ beta[:-1] + beta[-1]
    gated = np.where(logit >= 0, proposal, raw)
    return gated, proposal, logit


if __name__ == "__main__":
    print("scene,method,roi,kept,n,bad2,abs_sum,edge_n,edge_bad2,edge_abs_sum,changed")
    for scene in ("barn1", "barn2", "bull", "sawtooth"):
        a, b = read(scene, "im2.ppm"), read(scene, "im6.ppm")
        h, width = a.shape
        assert a.shape == b.shape
        d = stereo(a, b)
        keep = d > 0
        raw = d[keep].astype(float)
        gated, proposal, logit = refine(a, d)
        # Raise the acceptance threshold from 0.5 to 0.8 near predicted edges.
        gray = a.astype(float)
        risk = boundary(d.astype(float))
        for axis in (0, 1):
            jump = np.abs(np.diff(gray.swapaxes(0, axis), axis=0)) > 30
            view = risk.swapaxes(0, axis)
            view[1:] |= jump
            view[:-1] |= jump
        guarded = np.where(logit >= risk[keep]*np.log(4), proposal, raw)
        gt = read(scene, "disp2.pgm") / 8
        valid = gt[keep] > 0
        edge = boundary(gt)[keep] & valid
        for name, pred in (("raw", raw), ("gate", gated), ("guard", guarded)):
            err = abs(pred-gt[keep])
            assert np.isfinite(err).all()
            print(scene, name, h*(width-148), len(raw), valid.sum(),
                  (err[valid] > 2).sum(), err[valid].sum(), edge.sum(),
                  (err[edge] > 2).sum(), err[edge].sum(), (pred[valid]!=raw[valid]).sum(), sep=",")
