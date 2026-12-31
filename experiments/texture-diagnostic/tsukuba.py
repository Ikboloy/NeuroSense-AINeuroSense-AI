"""Run from this directory with Python, Pillow and Node.js: python tsukuba.py > tsukuba.csv"""
from io import BytesIO
from pathlib import Path
import subprocess
from urllib.request import urlopen

from PIL import Image

BASE = "https://vision.middlebury.edu/stereo/data/scenes2001/data/tsukuba/"
SPACE = Path(__file__).resolve().parent / "space"


def read(name):
    path = Path(name)
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(BASE + name, timeout=30) as response:
            data = response.read()
    with Image.open(BytesIO(data)) as image:
        if image.size != (384, 288):
            raise ValueError(name)
        return image.convert("L").tobytes()


images = b"".join(read(name) for name in (
    "scene1.row3.col3.ppm", "scene1.row3.col4.ppm", "truedisp.row3.col3.pgm"))
js = "\n".join((SPACE / name).read_text(encoding="utf-8")
               for name in ("weights.js", "stereo.js"))
js += """
const bytes = require('fs').readFileSync(0), n = 384*288;
const {score,d,roi} = infer(bytes.subarray(0,n),bytes.subarray(n,2*n),384,288);
console.log('cutoff,roi,kept,coverage_pct,scored,bad2,bad_pct');
for (const cutoff of [0,0.90,0.95,0.99]) {
  let kept=0, scored=0, bad=0;
  for(let i=0;i<n;i++){
    if(!(score[i]>=cutoff)) continue;
    kept++;
    const gt=bytes[2*n+i]/16;
    if(!gt) continue;
    scored++;
    if(Math.abs(d[i]-gt)>2) bad++;
  }
  console.log([cutoff,roi,kept,(100*kept/roi).toFixed(3),scored,bad,
               scored?(100*bad/scored).toFixed(3):'NA'].join(','));
}
"""
subprocess.run(["node", "-e", js], input=images, check=True)
