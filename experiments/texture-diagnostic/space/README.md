---
title: NeuroSense Stereo Lab
emoji: 🔭
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
---
Browser-only stereo research demo. No server-side processing.
Uses rectified pairs, integer 5x5 SAD, consistency filtering and two exported
NumPy neural networks. Inputs fit within 480×320. Disparity search: 0–72
working pixels. The score cutoff is per pixel, not the benchmark Risk5 rule.
Dark pixels mean unknown. Scores are not guarantees or metric distances.
Research only, not for navigation.

[Research and training code](https://github.com/Ikboloy/NeuroSense-AINeuroSense-AI/tree/main/experiments/texture-diagnostic)
