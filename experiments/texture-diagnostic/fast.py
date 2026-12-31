"""Linux / Jetson CPU. Build locally in this directory:
g++ -std=c++17 -O3 -march=native -fopenmp -ffp-contract=off -shared -fPIC fast.cpp -o fast.so
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python fast.py verify
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python fast.py > fast.csv
"""
import ctypes as ct
import json
import resource
import sys
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from edge_gate import read, w, v, mu, scale, beta

lib = ct.CDLL("./fast.so")
u8 = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
dbl = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
lib.stereo.argtypes = [u8, u8, ct.c_int, ct.c_int, dbl, u8]
lib.gate.argtypes = [u8, u8, ct.c_int, ct.c_int] + [dbl]*6
lib.stereo.restype = lib.gate.restype = None
nets = np.zeros((2, 107))
models = json.loads(Path("space/weights.js").read_text().split("=",1)[1].strip().rstrip(";"))
for row, m in zip(nets, models):
    n = len(m["mean"])
    row[:17] = [m["offset"], *m["bias"], *m["out"]]
    row[17:17+n] = m["mean"]
    row[26:26+n] = m["scale"]
    row[35:35+n*8] = np.ravel(m["weights"])
if [x.shape for x in (w,v,mu,scale,beta)] != [(75,16),(16,),(18,),(18,),(19,)]:
    raise ValueError("Unexpected gate weights")


def run(a, b):
    height, width = a.shape
    if a.shape != b.shape or width <= 148 or a.size > 100000000:
        raise ValueError("Expected matching grayscale frames wider than 148 pixels")
    d = np.zeros_like(a)
    pred = np.zeros(a.shape)
    lib.stereo(a,b,width,height,nets,d)
    split = perf_counter_ns()
    lib.gate(a,d,width,height,w,v,mu,scale,beta,pred)
    return d, pred[d>0], split


if __name__ == "__main__":
    verify = "verify" in sys.argv
    if not verify:
        print("scene,repeat,stereo_ms,gate_ms,total_ms,peak_mib")
    for name in ("barn1","barn2","bull","sawtooth"):
        a,b = read(name,"im2.ppm"),read(name,"im6.ppm")
        d, ref, _ = run(a,b)
        if verify:
            from edge_gate import stereo, refine
            np.testing.assert_array_equal(d, stereo(a,b))
            expected = refine(a,d)[0]
            np.testing.assert_allclose(ref,expected,atol=1e-10,rtol=0)
            print(name,len(ref),max(abs(ref-expected)))
            continue
        for i in range(5):
            start = perf_counter_ns()
            mask, pred, mid = run(a,b)
            end = perf_counter_ns()
            np.testing.assert_array_equal(d,mask)
            np.testing.assert_array_equal(ref,pred)
            print(name,i+1,(mid-start)/1e6,(end-mid)/1e6,(end-start)/1e6,
                  resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,sep=",")
