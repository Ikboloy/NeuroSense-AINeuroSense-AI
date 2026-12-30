# When consistent stereo is wrong

![Three synthetic stereo conditions: input, absolute disparity error and retained pixels](comparison.svg)

These are controlled synthetic planes at 6 px disparity, not Middlebury scenes or a navigation evaluation. This standalone NumPy SAD baseline is separate from the package's Chess1 pipeline. Repeated stripes admit several equally good matches. Both views choose disparity 2 instead of 6: every evaluated pixel passes consistency despite a 4 px error.

[Measured CSV](results.csv) · [Generator and evaluation](benchmark.py)

Run `python benchmark.py` in this folder with NumPy and Matplotlib installed. Coverage is the retained fraction of the interior ROI (26 columns excluded per side). Positive disparities with left/right difference ≤1 px are retained. MAE is disparity error in pixels, not metric depth error. Timing is the median of five runs of both matchers and the filter, excluding data generation and plotting (x86_64, NumPy 2.3.5). It is not a device latency prediction.

## What if the best match is tied?

![Interior crop of each scene and both retention masks, white means retained](uniqueness.png)

Run `python uniqueness.py` here to regenerate the figure and [paired results](uniqueness.csv). Using the same seed, scene order, matcher and interior region, the second filter also requires the second-lowest left matching cost to exceed the lowest. Ground truth is used only for scoring. All three LR-only coverage and error values reproduce the baseline at its reported precision.

On the blank-center scene 54 additional estimates are rejected; retained MAE falls from 0.0317 to 0 px. Random texture loses no pixels. On stripes every candidate pixel is rejected: coverage is zero and retained MAE is undefined, not zero. This rule flags exact ties only. Near ties in noisy real imagery and unique but wrong matches remain untested.

## Can noise break a tie without resolving ambiguity?

Run `python noise.py > noise.csv` with NumPy (reference: 2.3.5). [Code](noise.py) · [All 36 conditions](noise.csv)

Five paired seeds (47–51), three synthetic textures, independent Gaussian noise per view (σ = 0, 3, 10 grayscale levels, rounded and clipped to 0–255). Random planes use default integer draws, so these are not pixel-identical to the earlier uint8 draws. Same 6 px disparity, ROI, SAD matcher and LR rule as above. Keep only left cost gaps strictly above the specified margin in mean absolute intensity units. Pool counts across seeds; overlapping windows are not independent samples.

At σ = 10, each row evaluates 67,200 pixels. Bad-2 means absolute disparity error >2 px among retained pixels.

| Texture | Margin | Retained | Coverage | Bad-2 count | Bad-2 rate |
|---|---:|---:|---:|---:|---:|
| random | 0 | 67200 | 100.0% | 0 | 0.0% |
| random | 3 | 67200 | 100.0% | 0 | 0.0% |
| random | 6 | 67200 | 100.0% | 0 | 0.0% |
| blank-center | 0 | 53393 | 79.454% | 6187 | 11.588% |
| blank-center | 3 | 42300 | 62.946% | 45 | 0.106% |
| blank-center | 6 | 41880 | 62.321% | 0 | 0.0% |
| stripes | 0 | 35221 | 52.412% | 23597 | 66.997% |
| stripes | 3 | 1630 | 2.426% | 1169 | 71.718% |
| stripes | 6 | 3 | 0.004% | 3 | 100.0% |

On clean stripes the exact-tie rule rejects everything. At σ = 10 noise creates apparent winners: 23,597 of 35,221 retained estimates are wrong by more than two pixels. Margin 3 reduces the number of wrong outputs but the remaining estimates are still unreliable. Margin 6 keeps just three pixels on stripes; that rate cannot support a general claim. On the blank-center plane margin 3 reduces errors at the expense of coverage. A larger gap alone does not establish correctness. These synthetic results do not validate a threshold for real cameras or navigation.

## Learned confidence ranking

Run `OPENBLAS_NUM_THREADS=1 python confidence.py > confidence.csv` in this folder (NumPy).
A 5–8–1 tanh MLP learns binary correctness (absolute error ≤2 px) with logistic loss.
Inputs: log margins in both directions, left/right disagreement, and intensity
differences at offsets 1 and 4 (the known stripe period). Neither true nor
predicted shift is an input. Scores are rankings, not calibrated probabilities.

Train: 72 planes, shifts 1–12, noise σ 3 and 10, three scene types.
Test: 36 new seeds, same shifts and templates, σ 10. This tests new noise
realizations, not unseen texture families. For each image, both methods keep
the same fraction (rounded down) of positive left/right-consistent matches
with positive margin. Ties use a shared seeded shuffle.

| Fraction retained | Matches | Gap errors >2 px | MLP errors >2 px |
|---|---:|---:|---:|
| 25% | 91,628 | 12,867 | 12,815 |
| 50% | 183,270 | 25,634 | 25,715 |
| 100% | 366,556 | 67,162 | 67,162 |

No consistent improvement. At both reduced budgets all remaining errors
come from stripes. Even knowing the period does not identify the correct
repeat. Per-image quotas force predictions on ambiguous images; evaluate
whole-image abstention separately. Pixels share windows and are not independent.
See [per-scene counts](confidence.csv). No real-camera validation.

## Selective prediction under noise shift

Run `OPENBLAS_NUM_THREADS=1 python selective.py > selective.csv`.
Reuse the previous training split. On 36 separate validation planes (seed
base 2000, σ=10), maximize retained pixels subject to pooled Bad-2 ≤1%,
including all ties. Freeze each cutoff (log1p gap or MLP logit, not a
probability). Test 36 planes per noise level (bases 3000/4000).
Coverage counts retained pixels over the full evaluation region; error is
the fraction of retained disparities off by more than 2 px. "All" still
uses the original consistency and uniqueness checks.

| σ | Method | ROI coverage | Error |
|---|---|---:|---:|
| 10 | All | 75.849% | 18.520% |
| 10 | Gap | 55.158% | 1.045% |
| 10 | MLP | 55.206% | 1.073% |
| 30 | All | 75.768% | 18.823% |
| 30 | Gap | 64.005% | 10.604% |
| 30 | MLP | 66.146% | 12.257% |

Neither cutoff met the validation target on test. Gap had lower error
at slightly lower coverage. At σ=10 the MLP retained just 2.194% of the
stripe region, yet 68.626% of those outputs were wrong.

### Exploratory frame rejection

After inspecting this failure, reject a whole frame if MLP coverage is
below 50% of its evaluation region. Compare against the same MLP on fresh
seeds (bases 5000/6000), without retuning.

| σ | Error before → after | ROI coverage before → after | Frames rejected |
|---|---|---|---|
| 10 | 1.092% → 0.176% | 55.207% → 54.467% | 12/36 |
| 30 | 12.244% → 2.830% | 66.025% → 56.403% | 12/36 |

All rejected frames were stripes. Their error is undefined, not zero.
Most remaining high-noise errors came from blank-center planes.
These are repeated synthetic templates with new noise, not evidence of
safe navigation. Missing depth must remain unknown, not free space.
[Full counts](selective.csv) · [Experiment](selective.py)

## Real stereo transfer: two photographs

Frozen synthetic MLP and cutoff from selective.csv, no tuning on photos.
The original 50% frame rule **abstains on both pairs**. Below are
diagnostics before frame rejection, not usable navigation outputs.

| Pair | Base → MLP coverage | Base → MLP Bad-2 |
|---|---:|---:|
| Chess | 64.765% → 15.884% | 17.108% → 11.426% |
| Winter gear | 63.279% → 24.909% | 21.402% → 7.680% |

![Chess confidence](confidence-1.svg)
![Winter gear confidence](confidence-2.svg)

Dark = no candidate or outside ROI; red/orange = rejected; teal through
light green = retained. Logit boundaries: −2, validation cutoff, 2, 4.
Scores are not probabilities. Unknown regions are not free space.

Run `OPENBLAS_NUM_THREADS=1 python real.py INPUT_DIR > real.csv` with NumPy
and Pillow. Supply rectified 1920×1080 im0(i).png, im1(i).png and left
disp0(i).pfm (i=1 chess, 2 gear; literal parentheses). Inputs not bundled.
Quarter-size grayscale BOX resize; SAD search 0–72 instead of 0–12;
exclude 74 columns on either side. Read little-endian bottom-up PFM
as pixel shifts, sample at (4x+2,4y+2) and divide by four.
Coverage uses all ROI pixels; Bad-2 uses finite positive labeled outputs
with absolute disparity error >2 working pixels (>8 native pixels).
[Counts](real.csv) include NA for no outputs. Lower conditional error
comes with substantial coverage loss; two pairs cannot establish generalization.

## Cross-scene confidence adaptation

Run `OPENBLAS_NUM_THREADS=1 python adapt.py INPUT_DIR > adapt.csv` with the
same files as above. Train a new 9–8–1 head on valid candidates from one
real pair, evaluate on the other, then swap. Inputs: the five original
features, frozen synthetic logit, and fraction of neighboring raw disparities
within one pixel of the center in 3×3, 7×7 and 13×13 windows (including
center; padding counts as disagreement). Target labels are used only for
metrics. Both scenes were inspected in previous experiments.

| Test scene | Frozen coverage → adapted | Frozen Bad-2 → adapted | Adapted Bad-2 at frozen coverage |
|---|---:|---:|---:|
| Chess | 15.884% → 37.091% | 11.426% → 2.496% | 0.259% |
| Winter gear | 24.909% → 36.206% | 7.680% → 3.567% | 1.437% |

Adapted uses a fixed logit cutoff of ln(9), not a calibrated probability.
Matched selects the same number of predictions as the frozen filter;
the subset with reference labels differs. Bad-2 is conditional on labeled
retained pixels at quarter resolution. Both frames still fail the unchanged
50% coverage rule. This pilot combines real supervision and local support;
it does not isolate either effect or validate navigation on new scenes.
[Code](adapt.py) · [Counts and frame decisions](adapt.csv)

## Two-scale SAD: fusion vs confidence support

Run `OPENBLAS_NUM_THREADS=1 python multiscale.py INPUT_DIR > multiscale.csv`.
Add Motorcycle-perfect(1).zip and Motorcycle-imperfect(1).zip with
Motorcycle-{variant}/im0.png, im1.png and disp0.pfm inside each.
Trim bottom/right to multiples of eight, then use the real-pair protocol.
Single-scale reproduces both adapted rows above. Fusion mixes 35% fine
5×5 SAD with 65% coarse 7×7 SAD after 2×2 pooling at each shift.
Support keeps single-scale predictions, adding log1p absolute disagreement
with fusion and log1p fused margin to the confidence head. This third
approach was added after viewing fusion results and is exploratory.

Retrain each head with the same fixed logit cutoff ln(9). Chess and gear
use each other for training. Both Motorcycle variants use both training
pairs and no Motorcycle labels for fitting. They represent one additional
scene, not two independent samples. Metrics are before frame rejection.
Each cell shows **ROI coverage / Bad-2 among labeled outputs (%)**.

| Scene | Single | Fusion | Support |
|---|---:|---:|---:|
| Chess | 37.091 / 2.496 | 25.496 / 7.538 | 37.519 / 2.675 |
| Winter gear | 36.206 / 3.567 | 26.413 / 5.798 | 37.163 / 3.588 |
| Motorcycle perfect | 46.075 / 2.118 | 37.854 / 3.49 | 46.222 / 2.047 |
| Motorcycle imperfect | 41.939 / 2.536 | 36.083 / 3.844 | 42.053 / 2.423 |

Fusion reduced coverage and increased error throughout. Support improved
both metrics slightly on Motorcycle but raised error on chess and gear.
No run passed 50% coverage. Keep single-scale as reference; new scenes
are needed to evaluate support independently.
[Full results](multiscale.csv) · [Script](multiscale.py)

## Adaptive confidence cutoffs

Run `OPENBLAS_NUM_THREADS=1 python adaptive.py INPUT_DIR > adaptive.csv`
with the same files and single-scale folds as above. Fixed reproduces all
four previous single-scale rows. Half uses the cutoff reaching 50% of
the ROI (all candidates if insufficient). Risk5 sorts scores descending,
keeping the largest prefix with mean sigmoid(−logit) ≤5%. Ties stay
together. Neither rule sees test labels. This proxy is not calibrated.

| Scene | Fixed coverage / Bad-2 (%) | Half coverage / Bad-2 (%) | Risk5 coverage / Bad-2 (%) |
|---|---:|---:|---:|
| Chess | 37.091 / 2.496 | 50.0 / 6.128 | 43.995 / 4.233 |
| Winter gear | 36.206 / 3.567 | 50.0 / 8.616 | 43.946 / 6.222 |
| Motorcycle perfect | 46.075 / 2.118 | 50.0 / 2.806 | 54.792 / 4.073 |
| Motorcycle imperfect | 41.939 / 2.536 | 50.0 / 4.436 | 50.093 / 4.469 |

Both alternatives increased conditional error in every case. Risk5 passed
the coverage gate only on the two variants of one Motorcycle scene. Its
observed Bad-2 exceeded 5% on winter gear. Forcing 50% is diagnostic only.
Retain fixed as the reference. These are previously inspected scenes;
validate calibration on separate scenes before relying on a risk target.
[Script](adaptive.py) · [Cutoffs and counts](adaptive.csv)

## Temperature calibration under lighting shift

Run `OPENBLAS_NUM_THREADS=1 python calibration.py INPUT_DIR > calibration.csv`.
Use the same archives, now also reading im1E.png and im1L.png.
Fit one positive temperature by minimizing binary log loss on pooled
out-of-fold labeled predictions (train on chess, score gear and vice versa).
Apply it unchanged to the head trained on both scenes. No Motorcycle
labels enter fitting. The six tests are variants of one previously seen
scene, not six independent scenes.

ECE (10 equal-width bins) compares confidence to the fraction correct
within two working pixels on all labeled candidates. Brier measures mean
squared probability error. Lower is better for both. Scaling preserves
ranking, but can change which candidates the 5% estimated-risk rule keeps.
Coverage uses the whole ROI; Bad-2 uses retained labeled candidates.
All columns below are percentages, raw → scaled.

| Geometry | Right image | ECE | Coverage | Bad-2 |
|---|---|---:|---:|---:|
| perfect | im1 | 2.699 → 2.484 | 54.792 → 55.471 | 4.073 → 4.272 |
| imperfect | im1 | 2.115 → 1.902 | 50.093 → 50.837 | 4.469 → 4.705 |
| perfect | im1E | 24.539 → 24.324 | 1.617 → 1.729 | 71.375 → 70.867 |
| imperfect | im1E | 24.598 → 24.39 | 1.628 → 1.743 | 70.819 → 70.309 |
| perfect | im1L | 8.275 → 8.152 | 4.123 → 4.355 | 12.141 → 12.457 |
| imperfect | im1L | 8.796 → 8.669 | 3.908 → 4.135 | 12.857 → 13.289 |

T = 0.9712787. ECE fell slightly throughout, but Brier improved in only
three cases. The exposure mismatch gave over 70% observed error despite
the 5% proxy. The 50% frame gate rejects all four altered pairs. Retain
the existing reference; test photometric normalization before matching.
[Script](calibration.py) · [Full counts and Brier scores](calibration.csv)

## Photometric normalization before stereo matching

Run `OPENBLAS_NUM_THREADS=1 python photometric.py INPUT_DIR > photometric.csv`
with calibration.csv and the inputs above. Reuse the single-scale head
trained on unmodified chess and winter gear, the saved temperature and
Risk5 selection rule. No fitting on Motorcycle. Raw reruns check retained
and erroneous counts against the scaled calibration baseline.

- Histogram maps right image gray levels to left image quantiles using
  mid-bin cumulative probabilities and linear interpolation.
- Local independently centers both views in 21×21 windows and divides
  by sqrt(variance + 25), then rescales to 128 + 32z and clips to [0,255].

Each cell shows **ROI coverage / labeled Bad-2 (%)** before frame rejection.
The same Motorcycle scene is reused across geometry and lighting variants.

| Geometry | Right | Raw | Histogram | Local |
|---|---|---:|---:|---:|
| perfect | im1E | 1.729 / 70.867 | 64.324 / 4.014 | 73.922 / 4.636 |
| imperfect | im1E | 1.743 / 70.309 | 60.989 / 4.618 | 71.471 / 5.067 |
| perfect | im1L | 4.355 / 12.457 | 5.191 / 12.839 | 26.939 / 4.253 |
| imperfect | im1L | 4.135 / 13.289 | 4.849 / 13.105 | 25.953 / 4.463 |
| perfect | im1 | 55.471 / 4.272 | 67.584 / 4.404 | 80.326 / 5.083 |
| imperfect | im1 | 50.837 / 4.705 | 61.593 / 5.276 | 74.766 / 5.675 |

Histogram brought both exposure variants above 60% coverage with less
than 5% Bad-2. Local raised coverage most, but exceeded 5% on three
variants. Only local substantially reduced errors under changed lighting;
both such frames still fail the 50% gate. On standard pairs both methods
increased conditional error. The proxy is not a guarantee. Keep these
as experimental options pending evaluation on unrelated scenes.
[Script](photometric.py) · [Counts, ECE and Brier](photometric.csv)

## Image-only preprocessing selector

Run `python selector.py INPUT_DIR > selector.csv`. The rule returns a
processed pair without reference labels. It compares mean brightness
across 6×8 tiles after histogram matching, taking the smallest median
absolute mismatch over horizontal shifts 0:8:72. Above 10 gray levels
use local normalization. Otherwise use histogram matching if its mean
absolute intensity change exceeds 8; else use raw. Thresholds were
chosen after inspecting these images. This is an exploratory rule.

After routing, replay the corresponding saved photometric.csv rows
(no new model fit). Equal-weight frame means; Bad-2 excludes unlabeled pixels.

| Policy | Frames passing 50% | All coverage / Bad-2 (%) | Passing coverage / Bad-2 (%) |
|---|---:|---:|---:|
| Raw | 2/6 | 19.71 / 29.32 | 53.15 / 4.49 |
| Histogram | 4/6 | 44.09 / 7.38 | 63.62 / 4.58 |
| Local | 4/6 | 58.90 / 4.86 | 75.12 / 5.12 |
| Automatic | 4/6 | 47.42 / 4.39 | 57.91 / 4.40 |

Auto reduces mean error at a coverage cost versus local. Raw passes a
different subset. Both altered-lighting frames remain rejected.
Run with `--probe` for routing-only checks: winter gear selects raw,
histogram and local under original, dimmed and gradient conditions.
Chess selects local throughout, suggesting scene structure can mimic
lighting shifts. These probes do not measure depth error. No independent
validation or deployment change.
[Selector](selector.py) · [Decisions](selector.csv)

## Learned preprocessing selector: single-choice failure

Run `python neural_selector.py INPUT_DIR > neural_selector.csv` using
the prior selector and photometric CSVs. Train a 6–8–3 tanh classifier
on 36 right-image variations per chess/gear pair (offset, gain, gradient).
Features: histogram correction magnitude, tile residual, differences in
mean and standard deviation, and right-image dark and bright fractions.
For each variant choose the lowest sparse Bad-2 among the three methods
(768 fixed valid reference points per scene, 5×5 SAD before filtering,
ties favor raw then histogram). These proxy labels differ from the final
coverage and error objective. Only two underlying training scenes.

Labels: raw 3, histogram 6, local 63. After seeing the imbalance we also
tried inverse-frequency weighting. Neither classifier used Motorcycle
labels to fit. Replay cached photometric results after routing on the
same six previously inspected variants of one Motorcycle scene.

| Policy | Passed | Mean coverage / Bad-2 (%) | Passing frames only (%) |
|---|---:|---:|---:|
| Rule | 4/6 | 47.42 / 4.39 | 57.91 / 4.40 |
| MLP | 4/6 | 58.90 / 4.86 | 75.12 / 5.12 |
| Weighted MLP | 4/6 | 58.90 / 4.86 | 75.12 / 5.12 |

Both networks always selected local normalization, matching the constant
local baseline. Higher coverage did not improve frame acceptance or error.
Keep the rule as reference. Next test training on post-filter outcomes
from more scenes rather than sparse winner labels.
[Code](neural_selector.py) · [Decisions](neural_selector.csv)

## Learning from all three post-filter outcomes

Run `OPENBLAS_NUM_THREADS=1 python utility_selector.py INPUT_DIR > utility_selector.csv`.
Generate 96 training pairs (four textures × four lighting conditions ×
six seeds) and hold out 24 period-eight stripe pairs for the router.
These 80×160 planes use shifts 1–12, a 26-column border and known labels.
Reuse the chess/gear confidence head and saved temperature. The underlying
synthetic confidence model has seen other stripe patterns.

Instead of winner labels, each pair supplies all three Risk5 outcomes
(288 targets). Fit three ridge outputs over 24 seeded tanh features.
Utility = coverage × (1 − 10 × conditional Bad-2), both as fractions;
no output scores zero. This illustrative penalty is not a safety bound.
Report equal-weight frame means **before** the 50% gate. Real outcomes
replay photometric.csv on six previously inspected variants of one
Motorcycle scene, not six new independent scenes.

| Test | Policy | Coverage % | Bad-2 % | Utility | Passed |
|---|---|---:|---:|---:|---:|
| Stripes | Rule | 80.77 | 1.61 | 0.685 | 23/24 |
| Stripes | Learned | 82.97 | 1.61 | 0.707 | 24/24 |
| Stripes | Local | 82.97 | 1.61 | 0.707 | 24/24 |
| Motorcycle | Rule | 47.42 | 4.39 | 0.266 | 4/6 |
| Motorcycle | Learned | 55.55 | 4.68 | 0.288 | 4/6 |
| Motorcycle | Local | 58.90 | 4.86 | 0.294 | 4/6 |

Learned routing chose histogram for both exposure variants and local
otherwise, including every stripe pair. It never chose raw. It did not
beat constant local on utility or the rule on real error. Keep the
existing rule as reference pending evaluation on unrelated real scenes.
[Code](utility_selector.py) · [Per-frame results](utility_selector.csv)

## External stereo validation · [Offline dashboard](NeuroSense.html)

Download the HTML and open locally. Select a scene or all three and vary
the reporting threshold. This does not retrain the model. CSV export
includes all three methods for the selected scenes.

Run `OPENBLAS_NUM_THREADS=1 python external.py INPUT_DIR PNG_DIR > external.csv`.
Use the existing training inputs and [OpenCV Extra stereo fixtures](https://github.com/opencv/opencv_extra/tree/4.x/testdata/cv/stereomatching/datasets).
Save im2.png, im6.png and disp2.png for cones, teddy and venus under
PNG_DIR with the scene prefix, e.g. cones_im2.png. Follow datasets.xml:
divide disparity by 4, 4 and 8 respectively, exclude zeros. No resizing;
Bad-2 uses supplied image pixels. Do not pool with quarter-scale results.

No external scene used in fitting. The rule selected raw and the learned
router local on all three. Equal-weight means across scenes:

| Method | Coverage | Bad-2 | ≥50% coverage and ≤5% Bad-2 |
|---|---:|---:|---:|
| Raw / rule | 70.33% | 3.64% | 3/3 |
| Histogram | 79.41% | 3.48% | 2/3 |
| Local / learned | 84.55% | 5.62% | 1/3 |

Higher coverage came with higher learned-router error on every scene.
Histogram had lowest mean error but missed the target on Teddy. Keep
the rule as reference. Three scenes are insufficient for deployment claims.
[All measurements](external.csv) · [Evaluation](external.py)

## Browser inference · [NeuroSense Stereo Lab](space/)

Open space/index.html alongside both JS files. For a static Hugging Face
Space, copy the four files inside space/ to its root. To regenerate the
networks: OPENBLAS_NUM_THREADS=1 python export_demo.py INPUT_DIR.
Uses unmodified images, the synthetic and adapted confidence heads,
and temperature 0.9712787. The slider is a per-pixel cutoff, not Risk5.
On the same Pillow grayscale Cones inputs, JS and Python both retained
73,991 of 113,250 ROI pixels when applying Risk5 offline. Browser resizing
and grayscale conversion can differ. No metric distance or navigation claims.
