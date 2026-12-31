# NeuroSense AI · Stereo depth estimation with confidence filtering

**[Try NeuroSense Stereo Lab on Hugging Face](https://huggingface.co/spaces/Ikbola/NeuroSense-Stereo-Lab)** · Explore a synthetic example or load a rectified stereo pair locally in your browser. Adjust the confidence threshold to see how coverage changes. [Methods and evaluation](experiments/texture-diagnostic/README.md)

**Which depth estimates should a stereo system trust?** Try increasing the confidence threshold in the demo. Black regions represent missing or rejected estimates, not free space.

[Run the GPU benchmark in Colab](https://colab.research.google.com/github/Ikboloy/NeuroSense-AINeuroSense-AI/blob/main/experiments/texture-diagnostic/precision.ipynb) · [CUDA kernels](experiments/texture-diagnostic/stereo_gpu.cu) · [Evaluation code](experiments/texture-diagnostic/precision.py) · [Test locally](#installation)

[Run the stereo video demo](experiments/texture-diagnostic/VIDEO.md) · CPU inference, JSON Lines output and a synthetic motion test.

## Engineering results

On four Middlebury stereo pairs, changing the CUDA implementation from FP64 to FP32 nearly doubled throughput without changing which pixels were retained.

| NVIDIA T4 | Stereo pairs/s | p95 latency | Errors over 2 px |
| --- | ---: | ---: | ---: |
| FP64 | 116.19 | 14.53 ms | 452 |
| FP32 | 231.26 | 4.51 ms | 452 |

[Measured GPU summary](experiments/texture-diagnostic/t4_summary.csv) · [Per-scene reference](experiments/texture-diagnostic/edge_gate.csv)

Each precision used 80 timed runs over the same four pairs. Error counts cover 344,749 retained estimates once. Timing includes host/device transfers and excludes image decoding, camera capture and display. These are T4 measurements, not Jetson or live-camera rates.

**Model selection:** On [21 other scenes](experiments/texture-diagnostic/confidence.csv), accepting every CNN correction produced 16,716 errors over two pixels. A [learned gate](experiments/texture-diagnostic/confidence.py) reduced this to 16,334 at the same coverage. A fixed median filter still had fewer such errors (16,199). [Read the experiment notes](experiments/texture-diagnostic/paper.tex).

NeuroSense AI explores classical stereo matching, left–right consistency, confidence-aware depth estimation and offline 3D candidate analysis for assistive perception research. It is **not** a deployed navigation or haptic system; no pedestrian safety evaluation has been conducted.

**Research preprint:** Sobirova Ikboloy Ikrom Kizi (2026), *NeuroSense AI: Confidence-Aware Stereo Depth Estimation — An Offline Error Characterization for Assistive Perception*. Zenodo: https://doi.org/10.5281/zenodo.24299509

[Three-scene texture experiment: images, error, coverage and runtime](experiments/texture-diagnostic/README.md)

## Installation

Requires Python 3.10 or newer.

```bash
python -m pip install -e '.[experiments,test]'
python -m pytest -q
```

The reusable Python library contains preliminary utilities for disparity-to-depth conversion, signed left–right disparity consistency, common-valid disparity error and near-surface metrics. The library now includes reusable Chess1 confidence and near-surface evaluation and Motorcycle disparity-to-depth metrics. The original Chess1 image-to-metric calculations have been independently recomputed and match the archived CSV results; direct full-dataset regression of the installed package remains an opt-in local test. See [Chess1 reproduction instructions](docs/CHESS1_PACKAGE_REPRODUCTION.md).

## Reproduce Chess1

```bash
python -m neurosense_ai.chess1_cli --scene dataset/middlebury/chess1 --output results/chess1
```

To compare the installed package against the archived metrics, set `NEUROSENSE_CHESS1_DIR` to the Chess1 dataset directory and run `python -m pytest -q tests/test_chess1_regression.py`. Without the dataset this regression test is skipped. See [detailed instructions](docs/CHESS1_PACKAGE_REPRODUCTION.md).

## Data and safety

Obtain Middlebury stereo datasets from https://vision.middlebury.edu/stereo/ and comply with the original licensing terms. Datasets are not redistributed. Rejected estimates represent unknown regions, not confirmed free space. No safety claims are made.

## JOSS status

This repository is **not currently eligible for immediate JOSS submission**. Additional scientific software development, an auditable public development history, reliable installation, fuller tests, reproduction documentation and evidence of research use are still required.

## License

Original source code: MIT — see [LICENSE](LICENSE). Third-party material is not covered by this license.

Copyright (c) 2026 Sobirova Ikboloy Ikrom Kizi.
