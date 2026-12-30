"""External stereo comparison. INPUT and PNG directories are separate."""
import csv
from pathlib import Path
import sys
import numpy as np
from PIL import Image

from utility_selector import prepare, inputs, histogram, local, select, features
from multiscale import BORDER
from calibration import metrics


def main(root, images):
    frozen, head, temp, choose, _ = prepare(root)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('scene method rule learned labeled ece_pct brier kept coverage_pct scored bad2 bad_pct'.split())
    for scene, scale in [('cones', 4), ('teddy', 4), ('venus', 8)]:
        def read(key):
            with Image.open(images / f'{scene}_{key}.png') as im:
                return np.array(im.convert('L'), float)
        a, b = read('im2'), read('im6')
        rule, learned = select(a, b)[0], choose(inputs(a,b))
        gt = read('disp2')/scale
        assert a.shape == b.shape == gt.shape and gt.max() <= 72
        roi = len(a)*(a.shape[1]-2*BORDER)
        for method, pair in [('raw',(a,b)), ('histogram',histogram(a,b)), ('local',(local(a),local(b)))]:
            x, labels, bad = features(*pair, gt, frozen)
            values = metrics(head(x)/temp, labels, bad, roi)
            writer.writerow([scene, method, rule, learned, *values])


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
