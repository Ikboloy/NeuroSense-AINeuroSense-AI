"""Linux CPU benchmark. Run from this directory after edge_gate.py:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python latency.py > latency.csv
"""
import csv
import resource
import sys
from time import perf_counter_ns

import numpy as np
from edge_gate import read, refine, stereo

writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow("scene width height repeat stereo_ms cnn_gate_ms total_ms python_peak_mib child_peak_mib".split())
with open("edge_gate.csv") as file:
    for row in csv.DictReader(file):
        if row["method"] != "gate":
            continue
        name = row["scene"]
        a, b = read(name, "im2.ppm"), read(name, "im6.ppm")
        for rep in range(6):
            start = perf_counter_ns()
            d = stereo(a, b)
            split = perf_counter_ns()
            pred, _, _ = refine(a, d)
            end = perf_counter_ns()
            assert len(pred) == int(row["kept"])
            if not rep:
                reference = pred.copy()
                gt = read(name, "disp2.pgm")[d > 0]/8
                error = abs(gt[gt > 0]-pred[gt > 0])
                assert (error > 2).sum() == int(row["bad2"])
                assert np.isclose(error.sum(), float(row["abs_sum"]), rtol=1e-10)
            else:
                assert np.array_equal(reference, pred)
                peaks = [round(resource.getrusage(r).ru_maxrss/1024, 2)
                         for r in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
                writer.writerow([name, a.shape[1], a.shape[0], rep,
                                 round((split-start)/1e6, 3), round((end-split)/1e6, 3),
                                 round((end-start)/1e6, 3), *peaks])
            del d, pred, _
