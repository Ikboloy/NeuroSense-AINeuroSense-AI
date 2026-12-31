"""Run from this directory after building fast.so (see fast.py).
CPU parity: g++ -x c++ -O3 -ffp-contract=off -DHOST_CHECK -shared -fPIC stereo_gpu.cu -o check.so
python jetson.py --host-check
Jetson Linux: install CuPy compatible with the device CUDA runtime.
OMP_NUM_THREADS=4 python jetson.py > device.csv
"""
import ctypes as ct
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
# Load by path because fast.so is a ctypes library, not a Python extension.
import importlib.util
spec = importlib.util.spec_from_file_location("cpu_reference", "fast.py")
fast = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fast)
from edge_gate import read

single = "--fp32" in sys.argv
host = "--host-check" in sys.argv
if host:
    xp = np
    lib = ct.CDLL("./check32.so" if single else "./check.so")
else:
    import cupy as xp
    lib = xp.RawModule(code=Path("stereo_gpu.cu").read_text(),
                       options=("--std=c++17", "--fmad=false") + (("-DUSE_FP32",) if single else ()))


def kernel(name):
    if not host:
        fun = lib.get_function(name)
        return lambda n, *args: fun(((n+127)//128,), (128,), args)
    fun = getattr(lib, name)
    fun.restype = None
    def call(n, *args):
        fun(*(ct.c_int(int(a)) if isinstance(a, np.int32)
              else ct.c_void_p(a.ctypes.data) for a in args))
    return call


match, score, gate = map(kernel, ("match", "filter_score", "gate"))
dtype = xp.float32 if single else xp.float64
nets, *weights = [xp.asarray(t, dtype=dtype) for t in
                  (fast.nets, fast.w, fast.v, fast.mu, fast.scale, fast.beta)]


def run(a, b):
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] <= 148 or not 0 < a.size <= 100000000:
        raise ValueError("Expected equal, nonempty grayscale frames wider than 148")
    h, w = map(np.int32, a.shape)
    a, b = (xp.asarray(t, dtype=xp.uint8, order="C") for t in (a, b))
    left, right, d = [xp.zeros_like(a) for _ in range(3)]
    lg, rg, pred = [xp.zeros(a.shape, dtype=dtype) for _ in range(3)]
    match(a.size, a, b, w, h, np.int32(1), left, lg)
    match(a.size, b, a, w, h, np.int32(-1), right, rg)
    score(a.size, a, w, h, left, right, lg, rg, nets, d)
    gate(a.size, a, d, w, h, *weights, pred)
    if not host:
        d, pred = xp.asnumpy(d), xp.asnumpy(pred)
    return d, pred[d > 0]


if __name__ == "__main__":
    print("mode,scene,repeat,ms,kept,max_abs_delta,cupy_pool_bytes")
    for scene in ("barn1", "barn2", "bull", "sawtooth"):
        a, b = read(scene, "im2.ppm"), read(scene, "im6.ppm")
        mask, ref, _ = fast.run(a, b)
        for rep in range(1 if host else 21):
            start = perf_counter()
            d, pred = run(a, b)
            ms = 1000*(perf_counter()-start)
            np.testing.assert_array_equal(mask, d)
            np.testing.assert_allclose(pred, ref, rtol=0, atol=1e-9)
            if host or rep:
                print("host" if host else "cuda", scene, rep, ms, len(pred),
                      np.max(abs(pred-ref)), 0 if host else xp.get_default_memory_pool().total_bytes(),
                      sep=",")

