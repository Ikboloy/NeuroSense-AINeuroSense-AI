from itertools import product
from pathlib import Path
import inspect
import json
import sys
import numpy as np
from photometric import features
from confidence import train, samples, SCENES
from multiscale import load

def export(fn):
    p = inspect.getclosurevars(fn).nonlocals
    return {k: np.asarray(p[k]).tolist() for k in ('weights','mean','scale','out','offset','bias')}

if __name__ == '__main__':
    frozen = train([samples(scene, 100*i+j, d, s) for i, scene in enumerate(SCENES)
                    for j, (d, s) in enumerate(product(range(1, 13), (3, 10)))])
    data = []
    for i in (1, 2):
        z, valid, bad = features(*load(Path(sys.argv[1]), i), frozen)
        data.append((z[valid], (~bad[valid]).astype(float)))
    head = train(data)
    Path('space/weights.js').write_text('const nets='+json.dumps([export(frozen),export(head)])+';')
