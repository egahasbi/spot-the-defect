# Results

Measured on 2026-12-22 on one laptop. This is a public dataset, not a production line.

## Stage 1: how good is the inspector?

**Chosen model: PatchCore with a 1% memory bank on a ResNet-18.** On the test split it caught
40 of 50 defects on pcb1, 33 of 50 on cashew and 48 of 50 on chewinggum, with 8, 1 and 4 false
alarms. It learned from good products only.

### Data

Counts are good + defective photos. Splits are saved in `inspector/splits/`.

<!-- splits:start -->
| Category | Train | Validation | Development | Test | Crop (px) | Most a product sticks out |
| --- | --- | --- | --- | --- | --- | --- |
| pcb1 | 602 + 0 | 121 + 0 | 140 + 50 | 141 + 50 | 1166 x 1070 of 1404 x 1070 | 0.0% |
| cashew | 300 + 0 | 60 + 0 | 70 + 50 | 70 + 50 | 1059 x 1059 of 1274 x 1176 | 1.6% |
| chewinggum | 302 + 0 | 60 + 0 | 71 + 50 | 70 + 50 | 1008 x 1008 of 1342 x 1118 | 0.0% |
<!-- splits:end -->

- The threshold comes from the validation photos only, aiming at 5% false alarms.
- Models were compared and chosen on the development split. The test split was run once,
  after the choice was committed (`docs/stage1/chosen.json`).
- Near-duplicates: the six most similar photo pairs per category were inspected. One pcb1 pair
  looks like the same board twice; both are in train. For cashew and chewinggum all products
  look alike, so this check cannot tell whether two photos show the same piece.
- The crop is one fixed box per category, taken from train and widened (cashew) until no
  product is visibly cut, using product outlines only.

### Development split (used to choose)

Brackets are 95% confidence intervals.

<!-- dev:start -->
| Category | Model | Image AUROC | AUPRO | Defects caught | False alarms | Model data (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| pcb1 | baseline | 0.801 (0.73-0.86) | 0.524 (0.45-0.59) | 12/50 (0.14-0.37) | 12/140 (0.05-0.14) | 0.2 |
| pcb1 | padim-small | 0.903 (0.86-0.94) | 0.884 (0.83-0.94) | 17/50 (0.22-0.48) | 4/140 (0.01-0.07) | 8.0 |
| pcb1 | padim-full | 0.940 (0.90-0.97) | 0.921 (0.88-0.96) | 21/50 (0.29-0.56) | 2/140 (0.00-0.05) | 126.7 |
| pcb1 | patchcore-1pct | 0.942 (0.90-0.97) | 0.849 (0.77-0.92) | 39/50 (0.65-0.87) | 5/140 (0.02-0.08) | 7.2 |
| cashew | baseline | 0.696 (0.60-0.78) | 0.540 (0.47-0.60) | 9/50 (0.10-0.31) | 0/70 (0.00-0.05) | 0.2 |
| cashew | padim-small | 0.863 (0.79-0.92) | 0.778 (0.69-0.86) | 18/50 (0.24-0.50) | 1/70 (0.00-0.08) | 8.0 |
| cashew | padim-full | 0.878 (0.81-0.93) | 0.877 (0.81-0.93) | 20/50 (0.28-0.54) | 1/70 (0.00-0.08) | 126.7 |
| cashew | patchcore-1pct | 0.899 (0.83-0.95) | 0.909 (0.87-0.94) | 32/50 (0.50-0.76) | 4/70 (0.02-0.14) | 3.6 |
| chewinggum | baseline | 0.527 (0.42-0.63) | 0.311 (0.24-0.38) | 8/50 (0.08-0.29) | 13/71 (0.11-0.29) | 0.2 |
| chewinggum | padim-small | 0.972 (0.95-0.99) | 0.777 (0.69-0.85) | 47/50 (0.84-0.98) | 11/71 (0.09-0.26) | 8.0 |
| chewinggum | padim-full | 0.968 (0.93-0.99) | 0.811 (0.73-0.89) | 48/50 (0.87-0.99) | 13/71 (0.11-0.29) | 126.7 |
| chewinggum | patchcore-1pct | 0.989 (0.96-1.00) | 0.810 (0.73-0.89) | 49/50 (0.90-1.00) | 5/71 (0.03-0.15) | 3.6 |
<!-- dev:end -->

### Test split (final)

<!-- test:start -->
| Category | Model | Image AUROC | AUPRO | Defects caught | False alarms | Model data (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| pcb1 | baseline | 0.825 (0.77-0.88) | 0.454 (0.38-0.53) | 11/50 (0.13-0.35) | 14/141 (0.06-0.16) | 0.2 |
| pcb1 | patchcore-1pct | 0.967 (0.94-0.98) | 0.920 (0.88-0.96) | 40/50 (0.67-0.89) | 8/141 (0.03-0.11) | 7.2 |
| cashew | baseline | 0.616 (0.51-0.71) | 0.586 (0.51-0.65) | 10/50 (0.11-0.33) | 0/70 (0.00-0.05) | 0.2 |
| cashew | patchcore-1pct | 0.951 (0.91-0.98) | 0.924 (0.89-0.96) | 33/50 (0.52-0.78) | 1/70 (0.00-0.08) | 3.6 |
| chewinggum | baseline | 0.563 (0.47-0.66) | 0.309 (0.24-0.39) | 11/50 (0.13-0.35) | 8/70 (0.06-0.21) | 0.2 |
| chewinggum | patchcore-1pct | 0.985 (0.96-1.00) | 0.762 (0.61-0.89) | 48/50 (0.87-0.99) | 4/70 (0.02-0.14) | 3.6 |
<!-- test:end -->

### Reading these numbers

- **AUROC**: how well scores separate good from defective (1.0 perfect, 0.5 guessing).
  **AUPRO**: how well the heatmap covers each defect region.
- **False alarms are not reliably 5%.** With only 60 to 121 validation photos the threshold is rough: the
  test rate ranged from about 1% to 6% across categories.
- The share of defects caught depends on the threshold. pcb1 has a high AUROC but still
  misses 10 of 50 at this setting.
- Looking at development heatmaps: missing parts, burnt spots and broken edges are marked
  well; thin scratches on cashew are faint or missed.
- Cashew and chewinggum have only 70 good photos per split, so their intervals are wide.

### Size and speed of the chosen model

The model data is 3.6 to 7.2 MB per category, plus the backbone. In the Stage 0 browser test a
PatchCore with a larger bank (6272 patches) took a median of 264 to 666 ms per image. The real
models are not exported yet, so their size and speed in the browser are **not measured**.

## Stage 0: the risky parts

Is the game playable on a phone, and can the model run in a browser?
### Verdict: go, with live inference in the browser

- Small PaDiM and small PatchCore models fit the budget on this laptop. The full-size versions do not.
- Defects in the recommended categories can be seen on a phone-width image.
- Still unproven: speed on a phone, and whether the small models are accurate enough (Stage 1).

### Budget

| Limit | Value |
|---|---|
| Downloaded before the visitor can play | at most 30 MB (model and runtime, first category) |
| Inference per image | at most 1 s (p95, this laptop, one thread) |

Game images and page code are not in these figures yet.

### Speed and size

Each model is a ResNet-18 up to layer3 at 224 x 224. PaDiM and PatchCore variants carry
**random** statistics of realistic size, so only size and speed are meaningful.

| Variant | Data added to the backbone |
|---|---|
| backbone | none |
| padim-full | 56 x 56 positions, 100 dimensions |
| padim-small | 28 x 28 positions, 50 dimensions |
| patchcore-10pct / -1pct | 10% / 1% of the patches from an assumed 800 training images |
| -fp16 | same data stored as fp16, converted back to fp32 when loaded |

<!-- speed:start -->
| Model | Model file (MB) | Download on GitHub Pages (MB) | All uncompressed (MB) | Session create, ms (run1 / run2 / run3) | Inference median, ms | Inference p95, ms | Within budget |
| --- | --- | --- | --- | --- | --- | --- | --- |
| backbone | 11.2 | 15.0 | 26.1 | 790 / 1314 / 1329 | 156 / 298 / 310 | 196 / 411 / 415 | yes |
| padim-full | 137.9 | 141.8 | 152.8 | 957 / 1610 / 1740 | 176 / 351 / 347 | 234 / 477 / 421 | no |
| padim-small | 19.2 | 23.1 | 34.1 | 907 / 1740 / 1097 | 151 / 319 / 275 | 248 / 498 / 411 | yes |
| padim-small-fp16 | 15.3 | 19.2 | 30.2 | 828 / 1509 / 714 | 166 / 299 / 122 | 420 / 437 / 156 | yes |
| patchcore-10pct | 107.6 | 111.4 | 122.5 | 1496 / 2257 / 1014 | 2721 / 4164 / 1775 | 4737 / 5075 / 2998 | no |
| patchcore-1pct | 20.8 | 24.7 | 35.8 | 895 / 1148 / 632 | 666 / 378 / 264 | 872 / 638 / 441 | yes |
| patchcore-1pct-fp16 | 16.0 | 19.9 | 31.0 | 1452 / 843 / 686 | 734 / 364 / 253 | 1017 / 743 / 276 | no |
<!-- speed:end -->

Notes:

- The three values are three separate runs. They differ by up to about three times, and the
  cause was not identified (CPU load from other processes was seen between runs). Read them
  as a range. "Within budget" uses the worst p95 of the three.
- The laptop was on AC power with the Windows "Balanced" power plan.
- Download time is not reported: the test server is on localhost.
- "Session create" also includes starting the WebAssembly runtime.
- GitHub Pages was seen to send a `.wasm` file with `Content-Encoding: gzip`
  (checked with `curl -I` on a public `github.io` site).
- **Not measured: any phone.**

Environment:

<!-- environment:start -->
- cpu: 11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz
- logicalCores: 8
- ramGB: 32
- os: 10.0.26300
- browser: Chrome 160.0.8195.45 (headless)
- loadsPerModel: 3
- warmupRuns: 5
- timedRunsPerLoad: 30
- threads: 1
- crossOriginIsolated: False
- server: vite preview on localhost (no network delay)
- runtime (JS and WASM): 14.9 MB, 3.9 MB gzip
<!-- environment:end -->

### Defects at phone size

"Defect size" is the diameter of a circle with the same area as the whole defect mask,
with the full uncropped photo shown 360 px wide, or squashed to the 224 px model input.

<!-- defects:start -->
| Category | Good | Defective | Median defect size, 360 px wide (px) | Under 5 px on phone | Median defect size, 224 px input (px) | Under 5 px in model |
| --- | --- | --- | --- | --- | --- | --- |
| candle | 1000 | 100 | 15.2 | 17% | 9.9 | 20% |
| capsules | 602 | 100 | 12.8 | 14% | 9.8 | 20% |
| cashew | 500 | 100 | 15.0 | 7% | 9.7 | 20% |
| chewinggum | 503 | 100 | 27.1 | 0% | 18.5 | 2% |
| fryum | 500 | 100 | 15.3 | 16% | 11.7 | 25% |
| macaroni1 | 1000 | 100 | 7.6 | 16% | 5.8 | 34% |
| macaroni2 | 1000 | 100 | 7.2 | 18% | 5.5 | 41% |
| pcb1 | 1004 | 100 | 15.8 | 0% | 11.3 | 0% |
| pcb2 | 1001 | 100 | 18.3 | 0% | 13.0 | 0% |
| pcb3 | 1006 | 100 | 15.5 | 0% | 12.3 | 0% |
| pcb4 | 1005 | 100 | 35.3 | 0% | 24.4 | 0% |
| pipe_fryum | 500 | 100 | 15.4 | 1% | 10.2 | 12% |
<!-- defects:end -->

Seen on the contact sheets (6 random good and 6 random defective items per category):

- The product fills only part of each photo. Cropping to the product should make defects
  clearly larger, both for players and for the model. The effect is not measured yet.
- Recommended: **pcb1, cashew, chewinggum**. They look clearly different and most sampled
  defects are visible. Some cashew scratches are faint.
- Weaker for a game: macaroni1, macaroni2, capsules and candle (several objects per photo,
  and some very small defects).
- **pcb4 has a possible shortcut:** all 6 sampled defective boards carry an "FC-75" print,
  but only 1 of 6 good boards does. A player or a model could react to the board version
  and not to the defect. This is a small sample; check all images before using pcb4.
- pcb1 boards appear in two orientations, among both good and defective items.

### What this means for later stages

- Crop to the product before resizing, the same way in Python and in the browser.
- The backbone (about 11 MB) could be shared by all categories, with only each category's
  statistics downloaded separately.
- Check the licence of the ImageNet ResNet-18 weights before publishing (Stage 4).

## Reproduce

Finished results are skipped; delete `docs/stage0/bench-*.json` or `docs/stage1/dev` and
`docs/stage1/test` to measure again. Needs the VisA archive extracted to `data/VisA`
(<https://github.com/amazon-science/spot-diff>, CC BY 4.0).

```sh
python -m venv .venv
.venv/Scripts/python -m pip install -r inspector/requirements.lock
.venv/Scripts/python -m pip install --no-deps -e inspector
.venv/Scripts/python inspector/scripts/contact_sheet.py
.venv/Scripts/python inspector/scripts/export_benchmark_models.py
cd web && npm ci && npm run bench:build && node scripts/run-bench.ts run1 && cd ..
.venv/Scripts/python -m inspector.prepare
.venv/Scripts/python -m inspector.evaluate dev
.venv/Scripts/python -m inspector.evaluate test
.venv/Scripts/python inspector/scripts/make_results_tables.py
```
