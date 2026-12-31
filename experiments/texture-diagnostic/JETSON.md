# Jetson Orin Nano: experimental CUDA parity benchmark

Run in experiments/texture-diagnostic on Jetson Linux with g++, OpenMP,
Python, NumPy, Pillow and a CuPy build matching the installed CUDA runtime.
Build the CPU reference on the target device. Keep fast.so beside fast.py.

```bash
g++ -std=c++17 -O3 -march=native -fopenmp -ffp-contract=off -shared -fPIC fast.cpp -o fast.so
OMP_NUM_THREADS=4 python jetson.py > device.csv
```

The first run downloads four Middlebury pairs if absent. Each pair has
one untimed warm-up followed by 20 runs. Every run checks exact filtered
disparities and absolute refined differences <= 1e-9 against the CPU.
A successful CSV must contain 80 data rows. Compute throughput as
80000 / sum(ms). Timing includes host transfers and waits for both output
arrays, excluding image decoding, validation and camera I/O. CuPy pool
bytes are reserved allocator capacity, not total device usage. Monitor
system memory and throttling separately with tegrastats.

## Evidence so far

CUDA source compiled to an sm_87 CUBIN with NVRTC (--std=c++17 --fmad=false).
No NVIDIA GPU was available. The same kernel math compiled as serial C++
matched 344749 retained predictions exactly (see host_check.csv).
Host timings are not GPU performance. The direct 5x5 matcher and FP64
network are a correctness baseline; device speed and memory remain unknown.

```bash
g++ -x c++ -O3 -ffp-contract=off -DHOST_CHECK -shared -fPIC stereo_gpu.cu -o check.so
OMP_NUM_THREADS=4 python jetson.py --host-check
```
