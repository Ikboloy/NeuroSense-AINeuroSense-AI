"""python matched.py ALL-2views.zip > matched.csv (Node, Pillow, NumPy)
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


print("scene,roi,kept,coverage_pct,scored,raw_bad2,median_bad2,fixed,introduced")
with zipfile.ZipFile(sys.argv[1]) as archive:
    for scene in ("Art", "Books", "Dolls", "Laundry", "Moebius", "Reindeer"):
        def read(name):
            with archive.open(f"{scene}/{name}.png") as file:
                return np.asarray(Image.open(file).convert("L"))
        a, b, gt = read("view1"), read("view5"), read("disp1") / 3
        h, w = a.shape
        assert a.shape == b.shape == gt.shape
        out = subprocess.check_output(["node", "-e", js, str(w), str(h)],
                                      input=a.tobytes()+b.tobytes())
        d = np.frombuffer(out, dtype=np.uint8).reshape(h, w)
        m = refine(d)
        assert np.array_equal(d > 0, m > 0)
        roi = h*(w-148)
        kept = np.count_nonzero(d)
        valid = (gt > 0) & (d > 0)
        raw = np.abs(d[valid]-gt[valid]) > 2
        post = np.abs(m[valid]-gt[valid]) > 2
        print(scene, roi, kept, round(100*kept/roi, 3), valid.sum(), raw.sum(),
              post.sum(), (raw & ~post).sum(), (~raw & post).sum(), sep=",")
