# Stereo video: locating regions of high disparity

Run from experiments/texture-diagnostic. Use a synchronized, rectified left|right recording with equally sized views. A single ordinary camera video is not sufficient.

```bash
docker build -f Dockerfile.video -t neurosense-video .
docker run --rm neurosense-video
docker run --rm -v "$PWD:/data:ro" neurosense-video python stereo_video.py /data/pair.avi --threshold 10 --min-area 250 > regions.jsonl
```

With the native CPU build from fast.py and OpenCV installed, run `python smoke_video.py` directly. No dataset download or GPU required.

Each JSON line contains a zero-based frame index, coverage (fraction of the entire left view retained by the stereo filter), and [x,y,width,height] boxes in left-image pixels. Connected regions must contain at least 250 pixels with refined disparity ≥10 px by default. The CPU matcher excludes 74 columns on each side. Missing disparity is unknown. No object labels, metric distances, temporal IDs or real-time guarantees.

## Local CPU check

The lossless FFV1 fixture moves a 64×64 textured square across a 320×128 view. Foreground disparity is 16 px and background disparity is 4 px. Expected center x: 122, 162, 202. Observed: 121, 160.5, 201.5. One box per textured frame; zero boxes and zero coverage on the blank fourth frame.

An earlier trial using unsmoothed random textures and x origins 160, 196, 232 produced no boxes. The passing fixture uses Gaussian smoothing and keeps the square inside the valid region. Both variables changed, so this does not isolate the cause. This check exercises decoding and inference, not generalization to real recordings.
