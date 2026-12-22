# Results

Stage 0 only: is the game playable on a phone, and can the model run in a browser?
**No accuracy has been measured yet.** Measured on 2026-12-22.

## Verdict: go, with live inference in the browser

- Small PaDiM and small PatchCore models fit the budget on this laptop. The full-size versions do not.
- Defects in the recommended categories can be seen on a phone-width image.
- Still unproven: speed on a phone, and whether the small models are accurate enough (Stage 1).

## Budget

| Limit | Value |
|---|---|
| Downloaded before the visitor can play | at most 30 MB (model and runtime, first category) |
| Inference per image | at most 1 s (p95, this laptop, one thread) |

Game images and page code are not in these figures yet.

## Speed and size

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

## Defects at phone size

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

## What this means for later stages

- Crop to the product before resizing, the same way in Python and in the browser.
- The backbone (about 11 MB) could be shared by all categories, with only each category's
  statistics downloaded separately.
- Check the licence of the ImageNet ResNet-18 weights before publishing (Stage 4).

## Reproduce

Needs the VisA archive extracted to `data/VisA`
(<https://github.com/amazon-science/spot-diff>, CC BY 4.0).

```sh
python -m venv .venv
.venv/Scripts/python -m pip install -r inspector/requirements.lock
.venv/Scripts/python inspector/scripts/contact_sheet.py
.venv/Scripts/python inspector/scripts/export_benchmark_models.py
cd web && npm ci && npm run bench:build && node scripts/run-bench.ts run1 && cd ..
.venv/Scripts/python inspector/scripts/make_results_tables.py
```
