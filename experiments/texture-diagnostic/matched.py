"""python matched.py ALL-2views.zip > matched.csv (Node, Pillow, NumPy)
python matched.py ALL-2views.zip --adaptive > adaptive.csv
python matched.py ALL-2views.zip --adaptive --strict > strict.csv
python matched.py scenes06.zip --adaptive --2006 > adaptive2006.csv
Save as scenes06.zip: https://vision.middlebury.edu/stereo/data/scenes2006/ThirdSize/zip-2views/ALL-2views.zip
Source: https://vision.middlebury.edu/stereo/data/scenes2005/ThirdSize/zip-2views/ALL-2views.zip
"""
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image


space = Path(__file__).resolve().parent / "space"
js = "\n".join((space / f).read_text() for f in ("weights.js", "stereo.js"))
js += """
const [w,h] = process.argv.slice(1).map(Number);
const buf = require('fs').readFileSync(0);
const {score,d} = infer(buf.subarray(0,w*h),buf.subarray(w*h),w,h);
for(let i=0;i<d.length;i++) if(score[i]<0.95) d[i]=0;
process.stdout.write(Buffer.from(d));
"""


def refine(d):
    # Ignore missing estimates. Require a strict majority of the 5x5 window.
    from numpy.lib.stride_tricks import sliding_window_view
    tiles = sliding_window_view(np.pad(d, 2), (5, 5)).reshape(*d.shape, 25)
    count = (tiles > 0).sum(axis=-1)
    tiles = np.sort(tiles, axis=-1)
    mid = np.take_along_axis(tiles, (24-count//2)[..., None], axis=-1)[..., 0]
    return np.where((d > 0) & (count >= 13), mid, d)


def adaptive(d, image):
    """Prefer small windows and only replace isolated disparity outliers."""
    from numpy.lib.stride_tricks import sliding_window_view
    result = d.copy()
    pending = d > 0
    gray = image.astype(np.int16)
    for r in (1, 2, 3):
        size = 2*r+1
        def tiles(x):
            return sliding_window_view(np.pad(x, r), (size, size))
        similar = np.abs(tiles(gray)-gray[..., None, None]) <= 20
        values = np.where(similar, tiles(d), 0).reshape(*d.shape, -1)
        count = (values > 0).sum(-1)
        ready = pending & (count >= max(5, size*size//3))
        values.sort(axis=-1)
        idx = values.shape[-1]-1-count//2
        med = np.take_along_axis(values, idx[..., None], -1)[..., 0].astype(int)
        votes = ((values > 0) & (np.abs(values-med[..., None]) <= 1)).sum(-1)
        if "--strict" in sys.argv[2:]:
            change = ready & (votes*4 >= count*3) & (np.abs(d-med) > 2)
        else:
            change = ready & (votes*3 >= count*2) & (np.abs(d-med) >= 1)
        result[change] = med[change]
        pending &= ~ready
    return result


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


compare = "--adaptive" in sys.argv[2:]
if compare:
    print("scene,scored,raw,fixed5,adaptive,edge_n,edge_raw,edge_fixed5,edge_adaptive,corrected,introduced" + (",roi,kept" if "--2006" in sys.argv else ""))
else:
    print("scene,roi,kept,coverage_pct,scored,raw_bad2,median_bad2,fixed,introduced")
with zipfile.ZipFile(sys.argv[1]) as archive:
    scenes = ("Art", "Books", "Dolls", "Laundry", "Moebius", "Reindeer")
    if "--2006" in sys.argv[2:]:
        scenes = sorted(p.split("/")[0] for p in archive.namelist() if p.endswith("/disp1.png"))
        if len(set(scenes)) != 21 or len(scenes) != 21:
            raise ValueError("Expected 21 labeled Middlebury 2006 pairs")
    for scene in scenes:
        def read(name):
            with archive.open(f"{scene}/{name}.png") as file:
                return np.asarray(Image.open(file).convert("L"))
        a, b, gt = read("view1"), read("view5"), read("disp1") / 3
        h, w = a.shape
        assert a.shape == b.shape == gt.shape
        out = subprocess.check_output(["node", "-e", js, str(w), str(h)],
                                      input=a.tobytes()+b.tobytes())
        d = np.frombuffer(out, dtype=np.uint8).reshape(h, w)
        if "--cache" in sys.argv:
            folder = Path(sys.argv[sys.argv.index("--cache")+1])
            folder.mkdir(parents=True, exist_ok=True)
            np.savez(folder / (scene+".npz"), gray=a, disparity=d, gt=gt, edge=boundary(gt))
            continue
        m = refine(d)
        assert np.array_equal(d > 0, m > 0)
        roi = h*(w-148)
        kept = np.count_nonzero(d)
        valid = (gt > 0) & (d > 0)
        raw = np.abs(d[valid]-gt[valid]) > 2
        post = np.abs(m[valid]-gt[valid]) > 2
        if compare:
            filtered = adaptive(d, a)
            assert np.array_equal(filtered > 0, d > 0)
            err = np.abs(filtered[valid]-gt[valid]) > 2
            edge = boundary(gt)[valid]
            print(scene, valid.sum(), raw.sum(), post.sum(), err.sum(), edge.sum(),
                  raw[edge].sum(), post[edge].sum(), err[edge].sum(),
                  (raw & ~err).sum(), (~raw & err).sum(), *((roi, kept) if "--2006" in sys.argv else ()), sep=",")
            continue
        print(scene, roi, kept, round(100*kept/roi, 3), valid.sum(), raw.sum(),
              post.sum(), (raw & ~post).sum(), (~raw & post).sum(), sep=",")
