"""Run precision.py [--host-check] [--fp32] separately for each precision."""
from time import perf_counter
import numpy as np
from jetson import run, read, fast, single, host

print("mode,bits,scene,repeat,ms,kept,mask_changes,mae,bad2,max_common_delta")
for scene in ("barn1", "barn2", "bull", "sawtooth"):
    a, b = read(scene,"im2.ppm"), read(scene,"im6.ppm")
    gt = read(scene,"disp2.pgm") / 8
    mask, ref, _ = fast.run(a,b)
    for i in range(1 if host else 21):
        start = perf_counter()
        d, pred = run(a,b)
        ms = (perf_counter()-start)*1000
        if not single:
            np.testing.assert_array_equal(d,mask)
            np.testing.assert_allclose(pred,ref,rtol=0,atol=1e-9)
        if i or host:
            valid = gt[d>0] > 0
            err = abs(pred[valid]-gt[d>0][valid])
            delta = abs(pred[mask[d>0]>0]-ref[d[mask>0]>0])
            assert np.isfinite(pred).all() and valid.all()
            print("host" if host else "cuda",32 if single else 64,scene,i,ms,
                  len(pred),np.count_nonzero(d!=mask),err.mean(),(err>2).sum(),
                  delta.max(),sep=",")
