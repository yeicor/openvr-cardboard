# Tracking benchmarks

This document records the measured behaviour of the five-marker board tracker
against a single-marker baseline. The design and the reasoning behind the board
geometry are in [`DESIGN.md`](DESIGN.md); this page is the measurement report.

The short version:

- Detection is 100% at 0.5 m, 1 m and 2 m, at 0°, 45° and 60° yaw, with all
  five markers visible.
- The board stays solvable with two peripheral markers hidden. Centre-only is
  still solvable but its position error grows to about 37 mm, which is why it
  is reported as `DEGRADED`.
- At the 2 m design range the board's static position error is 3.4 mm versus
  8.0 mm for the central marker alone.
- Resting frame-to-frame jitter is 1.2–7.5× lower in position and 1.1–5.2×
  lower in orientation than the raw single-marker solve. The HMD position and
  the left-hand rotation improve the most.
- The custom 3×3 dictionary keeps all five markers decodable at 720p/2 m where
  the 4×4, 5×5 and 36h11 alternatives lose one or two, and it loses only one
  under a 6 px horizontal blur where the others lose four.
- The tracking stage costs 7.5 ms mean and 9.8 ms p99 at 1080p on the test
  machine, with no frame over the 33 ms budget in 300 frames.
- On the 12-thread reference machine the pipelined tracker sustains 720p240 at
  about 240 processed FPS in the real `TrackingWorker` (and through the full
  phone-camera WebSocket → ffmpeg → ordered FIFO fallback path), plus 720p120
  and 1080p60 with full headroom for serialized detection, with all three
  boards `TRACKING` and the 30 Hz raw-plus-driver preview running on a separate
  worker.
- With the optional CUDA/NVDEC phone-camera backend, one fused preprocessing
  kernel per frame plus cadenced preview/inference planes sustains 1080p240
  (and 1080p300) end to end through the real WebSocket, receiver, decoder and
  `TrackingWorker` with zero skipped/dropped frames and all three boards
  `TRACKING`. Its OpenCV-compatible GPU ArUco pipeline keeps OpenCV's 3/23 px
  windows for standard/downscaled detection, adds geometric adaptive windows
  for 4K/8K full-resolution markers at 0.5–3 m, skips the full gray D2H copy
  when no consumer needs it, and keeps full-resolution OpenCV as the fallback.

## Environment

Absolute timings depend on the CPU, OpenCV build, enabled SIMD paths and the
number of worker threads. The numbers below are a reference point from a
desktop x86_64 machine running Python 3.13.12, OpenCV 5.1.0 and NumPy 2.5.5; rerun the
benchmark locally for your own hardware.

The measurement setup is a 1920 × 1080, 30 FPS synthetic camera using
`DICT_3X3_15` and the shipped 200 × 112 mm board with an 80 mm centre marker
and four 40 mm peripherals at ±70/±26 mm.

The accuracy scenarios render a synthetic scene at 4× resolution and downsample
with `INTER_AREA`. This removes most of the marker rasterizer's scale-dependent
corner bias, which otherwise shows up as a false board tilt. The runtime
scenario renders at the target resolution so that tracker timing is not mixed
with supersampling cost.

The synthetic camera is placed at `(0, 1.20, −2.00)` m with a 60° horizontal
field of view. The HMD board is about 2.0 m away; the hand boards are about
1.4 m away. This is the 2 m design range, not the 2.6 m framing used by the
in-app synthetic webcam (that framing exists to keep MediaPipe's full body in
view).

## Reproducing

From the repository root:

```bash
cd desktop
python -m pip install -e '.[tracking]'
python ../scripts/benchmark_tracking.py \
  --width 1920 --height 1080 --frames 180 --supersample 4 \
  --runtime-frames 300
```

The script writes `artifacts/tracking-benchmark.json` and prints the same JSON
to stdout. `--supersample 1` disables supersampling; `--skip-reacquire` omits
the occlusion cases. The runtime section below is the `--runtime-frames 300`
portion of the same run.

## Marker family

Two measurements are reported. The timing row is a detector-only microbenchmark
on full 1080p frames containing all three device boards, using the shipped
detector parameters and 30 frames. The two right-hand columns render one board
at 2 m and 60° yaw at 720p, where a 40 mm peripheral is only about 22 px wide,
and count how many of the five markers decode. The last column applies a
6-tap horizontal box blur, an aggressive stress case well beyond a normal
1/200 s exposure at walking speed.

| Candidate | 15-marker 1080p mean | p99 | 720p 2 m/60° | 720p + 6 px blur |
| --- | ---: | ---: | ---: | ---: |
| ArUco `DICT_3X3_15` (custom) | 1.93 ms | 3.29 ms | **5/5** | **4/5** |
| ArUco `DICT_4X4_50` | 1.46 ms | 2.06 ms | 4/5 | 1/5 |
| ArUco `DICT_5X5_100` | 1.53 ms | 1.91 ms | 3/5 | 1/5 |
| AprilTag 3 `DICT_APRILTAG_36h11` | 1.87 ms | 2.70 ms | 3/5 | 1/5 |

At full 1080p all four dictionaries decode 5/5 at 2 m and 60°; the choice only
shows up when the markers get small or blurred. The 3×3 payload has 8 mm
modules on a 40 mm marker, versus 6.7 mm for 4×4 and 5.7 mm for 5×5 once the
black border is included. That 40% module-size advantage is what keeps the
peripheral markers decodable at 720p and under blur, and it is the reason the
project ships a custom family instead of OpenCV's smallest predefined
dictionary.

`DICT_3X3_15` contains exactly fifteen rotation-unique codes, enough for the HMD
and both hands; body tracking is MediaPipe-only and consumes no marker IDs. The
minimum rotation-invariant Hamming distance across the set is two, so the
dictionary is built with `maxCorrectionBits = 0`: one flipped module must never
be "corrected" into a different valid code. The detector still refines corners
to sub-pixel accuracy. The timing cost is about 0.3–0.5 ms over 4×4/5×5, which
is small against a 7.5 ms total tracking stage.

Subpixel corner refinement and the board PnP are shared by every dictionary, so
corner accuracy is the same whenever a marker is decoded; the choice is about
how often the payload survives. The timings above are the complete per-frame
detector latency. Board PnP, robust rejection and filtering add about 5.5 ms on
top of the 2 ms detector at 1080p (see the runtime benchmark). Predefined
OpenCV dictionaries remain configurable for users with existing printed tags.

The synthetic renderer blends marker edges with a fractional alpha mask so that
sub-pixel edges are represented honestly. Residual corner bias in the renderer
is about 0.25–0.4 px inward radially; it is a property of the synthetic raster,
not of the detector, and is called out in the benchmark notes. Real cameras
add optical blur, rolling shutter and sensor noise that the synthetic scene
does not model.

## Static accuracy and jitter

A stationary board is rendered for 180 frames with 2.0 gray-level Gaussian
sensor noise and all three boards in view. Errors are against the exact
synthetic ground truth. `baseline` is one IPPE square solve of the 80 mm central
marker; `raw` is the board PnP measurement; `filtered` is the error-state filter
at the capture time; `+35 ms` evaluates the same filter 35 ms ahead, matching
the fixed horizon these tables were recorded with. The current benchmark script
derives a one-processed-frame horizon from `tracking.pose_prediction_strength`
(33.3 ms at the default 100% strength and 30 FPS). No tracker or composer adds
its own prediction. The filter uses the default Balanced preset: adaptive process noise
on, `marker_static_noise_scale` 0.2, and output smoothing off.

### Position error (mm)

| Board | Estimator | Mean | p95 | Max |
| --- | --- | ---: | ---: | ---: |
| HMD | baseline | 8.01 | 8.38 | 8.75 |
| HMD | board raw | 3.37 | 3.59 | 4.81 |
| HMD | board filtered | 3.37 | 3.48 | 3.73 |
| HMD | board +35 ms | 3.37 | 3.49 | 3.78 |
| Left | baseline | 1.19 | 1.28 | 1.38 |
| Left | board raw | 2.10 | 2.19 | 2.25 |
| Left | board filtered | 2.10 | 2.15 | 2.19 |
| Left | board +35 ms | 2.10 | 2.15 | 2.22 |
| Right | baseline | 2.91 | 3.04 | 3.09 |
| Right | board raw | 3.78 | 4.22 | 4.28 |
| Right | board filtered | 3.77 | 4.32 | 4.38 |
| Right | board +35 ms | 3.76 | 4.37 | 4.43 |

### Orientation error (degrees)

| Board | Estimator | Mean | p95 | Max |
| --- | --- | ---: | ---: | ---: |
| HMD | baseline | 0.163 | 0.244 | 0.332 |
| HMD | board raw | 1.036 | 1.095 | 1.169 |
| HMD | board filtered | 1.035 | 1.070 | 1.100 |
| HMD | board +35 ms | 1.035 | 1.075 | 1.111 |
| Left | baseline | 0.353 | 0.385 | 0.400 |
| Left | board raw | 0.165 | 0.180 | 0.196 |
| Left | board filtered | 0.165 | 0.172 | 0.179 |
| Left | board +35 ms | 0.165 | 0.174 | 0.183 |
| Right | baseline | 0.130 | 0.140 | 0.144 |
| Right | board raw | 0.192 | 0.249 | 0.258 |
| Right | board filtered | 0.192 | 0.261 | 0.269 |
| Right | board +35 ms | 0.193 | 0.271 | 0.278 |

### Jitter and drift

Jitter is the RMS frame-to-frame change; drift is the magnitude of a linear fit
to the whole stationary sequence. Lower is better.

| Board | Position jitter (mm) | Rotation jitter (°) | Position drift (mm) |
| --- | ---: | ---: | ---: |
| HMD baseline | 0.331 | 0.086 | 0.010 |
| HMD board filtered | **0.044** | **0.023** | 0.037 |
| Left baseline | 0.095 | 0.031 | 0.011 |
| Left board filtered | **0.016** | **0.006** | 0.012 |
| Right baseline | 0.095 | 0.016 | 0.005 |
| Right board filtered | **0.079** | **0.015** | 0.031 |

Static jitter improves because the filter scales linear process noise down while
the board is at rest (`marker_static_noise_scale` 0.2 by default) instead of
relying on output smoothing. Angular process noise is unchanged.

The HMD board runs at 2 m where the central-marker baseline is weakest in depth;
its position error drops from 8.0 mm to 3.4 mm and its jitter drops 7.5×. The
hand boards run at about 1.4 m where the central marker is already large (about
92 px), and the single-marker depth error is only 1.2–2.9 mm. At that range the
board's position error is dominated by the same synthetic peripheral corner bias
that affects orientation, so it is roughly 1–2 mm worse rather than better. The
important result is that the board stays within 2.1–3.8 mm across the whole
1.4–2.0 m range instead of degrading with distance.

### Why the synthetic rotation error is pessimistic

Board-level rotation is the one metric where the synthetic scene does not show
an improvement at the HMD range. The cause is the renderer, not the estimator:

- The 80 mm centre is 66 px wide at 2 m and IPPE_SQUARE fits its four outer
  corners with a very strong square prior. Its measured orientation error in the
  same frames is 0.1–0.3°.
- The 40 mm peripherals are only 33 px wide. At that size the 4× rasterizer and
  `INTER_AREA` downsample leave a 0.3–0.7 px systematic corner offset. The
  offset is coherent across a marker and tilts the combined planar solve by
  about 0.7–1.0°.
- The bias is visible with zero sensor noise, changes sign when the subpixel
  phase or the supersampling factor changes, and is much larger than the
  detector's real subpixel refinement error. It is not stable enough to model
  as a calibration term.
- The filter cannot remove a static bias without also lagging real motion. It
  does remove the frame-to-frame component: HMD rotation jitter is 3.7× lower
  than the raw single-marker solve.

Real-camera validation is required before making a claim about absolute board
rotation accuracy. The measured jitter, position consistency, detection and
occlusion behaviour are the results that the synthetic scene supports.

## Dynamic accuracy and prediction

The scripted scene sways the root, bobs the head, and waves both wrists while
the three boards rotate. The same 180-frame, 30 FPS, 2.0-noise run is used.
`+35 ms` is the historical estimate 35 ms ahead compared with the ground truth
at that future time; the baseline cannot predict and is shown at its current
frame. At runtime the horizon instead adapts to capture age and actual processed
frame rate, scaled by `tracking.pose_prediction_strength` (0–100%).

### Position error (mm), 180 frames

| Board | Estimator | Mean | p95 | Max |
| --- | --- | ---: | ---: | ---: |
| HMD | baseline | 7.17 | 10.03 | 12.64 |
| HMD | board raw | 5.75 | 10.26 | 12.71 |
| HMD | board filtered | 5.85 | 8.04 | 9.18 |
| HMD | board +35 ms | 5.92 | 8.44 | 9.68 |
| Left | baseline | 3.34 | 4.52 | 5.15 |
| Left | board filtered | 3.61 | 5.11 | 5.62 |
| Left | board +35 ms | 3.83 | 5.39 | 6.11 |
| Right | baseline | 3.70 | 4.92 | 6.77 |
| Right | board filtered | 4.01 | 5.26 | 6.06 |
| Right | board +35 ms | 4.14 | 5.46 | 6.54 |

### Orientation error (degrees), 180 frames

| Board | Estimator | Mean | p95 | Max |
| --- | --- | ---: | ---: | ---: |
| HMD | baseline | 0.405 | 1.118 | 1.937 |
| HMD | board raw | 0.729 | 1.493 | 2.077 |
| HMD | board filtered | 0.603 | 1.068 | 1.387 |
| HMD | board +35 ms | 0.601 | 1.097 | 1.454 |
| Left | baseline | 0.297 | 0.765 | 2.596 |
| Left | board filtered | 0.777 | 1.490 | 1.826 |
| Left | board +35 ms | 1.049 | 1.854 | 2.150 |
| Right | baseline | 0.279 | 0.660 | 2.608 |
| Right | board filtered | 0.707 | 1.282 | 1.698 |
| Right | board +35 ms | 0.948 | 1.578 | 2.064 |

The board lowers the HMD position tail (p95 10.0 → 8.0 mm, max 12.6 → 9.2 mm)
and caps the worst single-frame orientation excursion. Filtered, the hand
maxima are 1.70–1.83° versus 2.60–2.61° for the baseline; applying the driver's
35 ms horizon raises the board maxima to 2.06–2.15°, still below the baseline
while removing the added latency. Dynamic orientation is otherwise the
synthetic weak spot: the peripheral corner bias raises the board's mean and p95
on the hands. The baseline has no temporal model and no prediction; its mean is
therefore an optimistic lower bound during motion.

Overshoot is the distance by which an estimate leads the current ground truth
along the direction of motion. The default filter keeps the HMD below 3.7 mm:

| Board | Baseline (mm) | Board filtered (mm) | Board +35 ms (mm) |
| --- | ---: | ---: | ---: |
| HMD | 4.76 | 3.36 | 3.67 |
| Left | 1.45 | 1.57 | 2.10 |
| Right | 3.36 | 4.29 | 4.42 |

The 35 ms lead adds less than 0.25 mm of mean position error on the hands and
less than 0.1 mm on the HMD. It is a real extrapolation, but a conservative one.

## Composed output and step response

`composed_static` runs a stationary board through `BoardTracker` and
`PoseComposer`, which is the path that actually reaches the driver. Over 170
samples after warm-up the composed output has 0.043 mm RMS radial scatter,
0.027 mm frame-to-frame jitter and 0.012° rotation jitter. The 8.6 mm mean
offset from the commanded board origin includes the scene's normal planar-solve
bias at that pose; the spread, not that constant, is the meaningful result.

`step_latency` injects a rigid 120 mm step in the HMD board at 0.35 s and
measures the composed position:

| Metric | Value |
| --- | ---: |
| Time to 63% | 316.7 ms |
| Time to 90% | 350.0 ms |
| Overshoot | 0.11% |
| Final progress | 100.1% |

This is not detection latency: the same five markers are visible before and
after the step. It is the default Balanced policy rejecting the first frames as
NIS outliers, holding through `marker_hold_s`, then blending the reacquired
measurement. A real head does not jump 120 mm between frames; the metric is a
stress test of the outlier/blend path. It also shows why the preset offers
`Responsive` and why `marker_reinitialize_gap_s` and the process noise are
exposed for tuning.

## Detection and occlusion

A single HMD board is rendered at each distance and yaw for 40 frames. All five
markers are visible.

| Distance | Yaw | Mean markers | Central marker | Baseline solve | Board solve |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 m | 0° | 5.0 | 100% | 100% | 100% |
| 0.5 m | 45° | 5.0 | 100% | 100% | 100% |
| 0.5 m | 60° | 5.0 | 100% | 100% | 100% |
| 1.0 m | 0° | 5.0 | 100% | 100% | 100% |
| 1.0 m | 45° | 5.0 | 100% | 100% | 100% |
| 1.0 m | 60° | 5.0 | 100% | 100% | 100% |
| 2.0 m | 0° | 5.0 | 100% | 100% | 100% |
| 2.0 m | 45° | 5.0 | 100% | 100% | 100% |
| 2.0 m | 60° | 5.0 | 100% | 100% | 100% |

Occlusion groups at 1 m:

| Visible markers | Detection rate | Position error mean | p95 | Max |
| --- | ---: | ---: | ---: | ---: |
| All five | 100% | 1.34 mm | 1.37 mm | 1.40 mm |
| Left pair hidden (3/5) | 100% | 4.50 mm | 4.62 mm | 4.67 mm |
| Centre only (1/5) | 100% | 37.01 mm | 37.10 mm | 37.14 mm |

Hiding one pair removes the horizontal baseline on that side and roughly
triples the position error while remaining fully usable. Centre-only keeps the
board detected but its planar depth and orientation are weak, so the tracker
reports reduced confidence and the `DEGRADED` state rather than pretending the
pose is as good as a five-marker solve.

## Reacquisition

A moving left-hand board is visible, fully occluded, and then visible again.
The tables report the error on the first accepted visible frame after the
occlusion, the number of frames until the tracker is back in `TRACKING` with
error under 50 mm, and the largest output step. The baseline is the raw
single-marker solve; the board tracker starts its blend from the predicted pose.

| Occlusion | Error at restore | Recovery | Baseline first step | Board max step |
| ---: | ---: | ---: | ---: | ---: |
| 0.2 s | 0.51 mm | 0 frames | 30.3 mm | 4.9 mm |
| 0.5 s | 25.92 mm | 2 frames (67 ms) | 52.6 mm | 7.5 mm |
| 1.0 s | 118.17 mm | 3 frames (100 ms) | 42.4 mm | 40.9 mm |

At 0.2 s the board is still inside the prediction hold and reacquires without a
blend. A 0.5 s gap exceeds `marker_reinitialize_gap_s`, so the filter restarts,
but the first outputs still blend from the last prediction: the restore error
is 26 mm and the largest step is 7.5 mm instead of the baseline's 52.6 mm. After
a full second the hand has moved about 118 mm, so the first blended output is
still that far from the truth. It converges in 3 frames, and its 40.9 mm
maximum step is close to the baseline snap because there is no continuity left
to preserve. Very long occlusions remain a visible reacquisition, not a
teleport-free continuation.

## Runtime

A 300-frame target-resolution run at 1920 × 1080 and 30 FPS, all three boards
in view. `detect` measures `BoardTracker.detect` only; `frame` additionally
contains the CPU synthetic renderer and is not a camera-pipeline measurement.

| Metric | Value |
| --- | ---: |
| Frames | 300 |
| Detect mean | 7.53 ms |
| Detect p95 | 8.93 ms |
| Detect p99 | 9.76 ms |
| Detect max | 11.09 ms |
| Marker detection mean | 2.01 ms |
| Marker detection p95 | 2.46 ms |
| Frames over 33 ms | 0 / 300 |
| Process CPU time | 26.2 ms per frame, summed across threads |
| Wall time (detect) | 7.5 ms per frame |
| Peak RSS | 275.4 MB |
| Detection width | 1920 (full resolution) |

The tracking stage uses about 23% of the 33 ms frame budget on average and 30%
at p99. OpenCV parallelises the detector across multiple worker threads, so the
26 ms of process CPU is spread over several cores rather than one. The marker
detector itself is only 2.0 ms of the total; the rest is board PnP, outlier
checks, filtering and the debug metadata for three boards. On a machine with
fewer cores the wall time may increase, but there is more than 3× headroom
before the 30 FPS budget is exhausted, and no GPU marker path is needed.

The synthetic renderer costs about 77 ms per frame at 1080p on the test machine,
which is why `frame_*` is not a usable pipeline FPS. Camera capture and MediaPipe
inference are not part of this benchmark.

## High-FPS pipeline proof

The development webcam only negotiates `1280x720@30 MJPG`, so sustained
720p240, 720p120 and 1080p60 performance is proven with deterministic
pre-rendered frames. The harness separates full-frame detection from the
complete paced `TrackingWorker` loop; the latter runs a real 250 Hz
`FusionWorker` and copies every composed frame like `DriverLink`, while the
preview path records the vector overlay scene with raw detections and driver
poses on a separate worker and mirrors the 30 Hz base image; the GUI paints the
overlay scene natively. MediaPipe hand/body inference is disabled because it
already runs on its own decoupled worker in the application.

```bash
cd desktop
uv run python ../scripts/benchmark_high_fps.py
```

The script writes `artifacts/high-fps-benchmark.json` and exits non-zero if a
gate fails. Reference results (Intel Core i7-9750H, 12 logical CPUs, Python
3.13.12, NumPy 2.5.5, OpenCV 5.1.0, 4 OpenCV threads, 4 s measurement after
0.5 s warm-up):

| Scenario | Detect mean / p95 | Frame budget | Detect p95 / budget | Pipeline processed | Delivered / processed / skipped | Worker full-detect p95 | Preview p95 | Filtered p95 position / rotation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1280×720@120 | 3.10 / 3.35 ms | 8.33 ms | 0.402 | 119.94 FPS | 480 / 480 / 0 | 4.02 ms | 3.20 ms | 22.8 mm / 3.69° |
| 1280×720@240 | 3.50 / 4.33 ms | 4.17 ms | 1.039 (info) | 237.91 FPS | 953 / 952 / 0 | 5.72 ms | 5.73 ms | 23.4 mm / 3.72° |
| 1920×1080@60 | 7.43 / 7.83 ms | 16.67 ms | 0.470 | 59.98 FPS | 240 / 240 / 0 | 7.41 ms | 4.33 ms | 14.2 mm / 3.53° |

All scenarios kept all three boards `TRACKING` for every sample, detected all
three boards on 100% of frames, and passed the gates (processed FPS ≥ 95% of
target, frame utilization ≥ 98%, preview p95 ≤ 25 ms, filtered p95 position
≤ 75 mm and rotation ≤ 6°). For 720p120 and 1080p60 a serialized
`BoardTracker.detect()` p95 ≤ 95% of the frame budget is also required. At
240 FPS the serialized prepare+solve time (~5 ms) exceeds the 4.17 ms budget,
so that ratio is reported for information only: the production tracker
pipelines corner preparation and PnP/EKF solving on two threads and is gated on
sustained throughput and frame utilization instead.

The relevant hot-path changes are:

- The inner tracking math is batched into an optional C extension
  (`openvrcardboard._native`, built by `desktop/setup.py`: ~20× faster EKF
  updates, ~7× faster prediction and ~5× faster board projection; see
  [Native hot-path acceleration](#native-hot-path-acceleration)).
- OpenCV threads are capped at `min(4, cpu_count)` to avoid oversubscribing
  small runs; ArUco uses `adaptiveThreshWinSizeStep=20`. Full-frame
  `detectMarkers` costs about 1.7–1.8 ms at 720p and 3.2–3.5 ms at 1080p.
- `TrackingWorker` splits `BoardTracker.detect()` into `_prepare_detection()`
  (grayscale conversion + ArUco corner detection, run on a dedicated capture
  thread) and `_finish_detection()` (corner decoding, board PnP, EKF update and
  state machines, run on the tracking thread), connected by a depth-1 queue.
  OpenCV releases the GIL during detection, so the two stages overlap and each
  fits inside the 4.17 ms 240 Hz budget. The synchronous `detect()` wrapper is
  unchanged for scripts and tests.
- Board PnP solves a cheap planar IPPE first, skips RANSAC when markers agree
  within `ransac_threshold_px`, refines one candidate when a continuity prior
  exists (two on acquisition/gap), and uses reduced Levenberg–Marquardt
  iterations. Branch scoring uses the best-supported 60% of markers, then
  refines the winning candidate on every marker that passed the per-marker
  threshold instead of only that subset; this removes the subset corner-bias
  trade-off without adding a second LM pass after outlier rejection. The EKF
  skips zero-dt propagation, applies `F P F^T` with direct block row/column
  updates instead of two dense 12×12 matmuls, uses a closed-form symmetric
  3×3 max eigenvalue for sigma, Cholesky as a positive-definite fast path,
  sliced `H P` and a single solve for innovation and gain, and the compact
  `P - K(H P)` covariance update. Throwaway prediction copies skip redundant
  covariance stabilisation.
- Camera intrinsics/models are cached per actual frame size so resolution
  fallbacks never rescale per board, and each tracker uses the frame's model.
- Preview overlay scene recording and mirroring run on a dedicated latest-job
  worker, never on the tracking thread. The worker records vector primitives
  without touching the camera pixels and lets the Qt preview paint them sharply
  at the widget's native resolution. Its schedule advances from the previous
  tick so a 30 Hz camera still receives 30 preview updates/s instead of drifting
  down to ~20, and it eases to ~10 Hz when the tracking preparation queue is
  under backpressure so it cannot steal the CPU/GIL budget needed at 240 Hz.
  Mirroring the base image uses `cv2.flip` (0.13 ms at 720p and 0.46 ms at
  1080p versus 4.7/10.6 ms for a NumPy slice copy). Driver previews are built
  from the latest composed frame only on preview ticks. Local webcam capture
  polls at 1 ms when idle instead of 2 ms, which avoids missing 120 Hz camera
  ticks; phone capture wakes on a condition variable for each ordered frame.
  Overlay text and stroke geometry scale from a 720p baseline by
  `min(width, height) / 720` so labels stay readable at 1080p/4K; the debug
  overlay projects all of a board's outline, axes and anchors in one scalar
  pinhole pass (cached transforms and cached text metrics).

### Phone-camera end-to-end proof: CUDA 1080p240+ and ffmpeg fallback

`scripts/benchmark_phone_camera.py` exercises the real phone path rather than a
paced in-process camera. It encodes a deterministic five-marker scene as
low-latency Annex-B H.264, sends it over the real `/camera` WebSocket into
`PhoneCameraReceiver`, decodes it with the production backend (CUDA/NVDEC +
fused preprocessing kernel when available, ffmpeg `-threads 2` otherwise),
passes every decoded frame through the bounded ordered FIFO and tracks it in
the real `TrackingWorker`. `--width`/`--height` select the stream resolution,
`--burst 4` sends four frames every 16.7 ms like MediaCodec/socket bursts, and
`--require-cuda` makes the run fail unless the CUDA decoder produced the
frames. The JSON report includes the selected decoder, CUDA flag, decoder frame
latency and output-plane cadence.

```bash
cd desktop
uv run python ../scripts/benchmark_phone_camera.py \
  --width 1920 --height 1080 --fps 240 --duration 4 --burst 1 --require-cuda
uv run python ../scripts/benchmark_phone_camera.py \
  --width 1920 --height 1080 --fps 240 --duration 4 --burst 4 --require-cuda
# CPU fallback comparison: OPENVRCARDBOARD_DISABLE_CUDA=1 ...
```

The pass gate requires worker FPS ≥ 95% of target, worker frame utilization
≥ 95%, receiver dropped frames ≤ 1%, no send errors, all three boards
`TRACKING` and preview updates. Reference results on the GTX 1650 4 GB /
12-thread i7-9750H machine:

| Resolution / target | Backend | Delivery | Receiver FPS | Worker FPS | Decoder frame | Skipped | Dropped | Worker full-detect p95 | Preview p95 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1280×720 @ 240 | ffmpeg fallback | burst 1 | 240.0 | 240.0 | 4.08 ms | 0 | 0 | 5.55 ms | 4.05 ms |
| 1280×720 @ 240 | ffmpeg fallback | burst 4 | 245.0 | 245.0 | 3.83 ms | 4 | 0 | 5.35 ms | 14.84 ms |
| 1920×1080 @ 240 | CUDA/NVDEC | burst 1 | 240.0 | 240.3 | 2.41 ms | 0 | 0 | 7.35 ms | 7.12 ms |
| 1920×1080 @ 240 | CUDA/NVDEC | burst 4 | 240.0 | 240.0 | 2.37 ms | 0 | 0 | 5.15 ms | 5.31 ms |
| 1920×1080 @ 300 | CUDA/NVDEC | burst 1 | 300.0 | 300.0 | 3.24 ms | 0 | 0 | 5.63 ms | 5.30 ms |
| 1920×1080 @ 240 | ffmpeg fallback | burst 1 | 186.5 | 186.2 | 5.38 ms | 0 | 30 | 9.40 ms | 7.52 ms |

Every CUDA run passed all gates with all three boards `TRACKING` and zero
decoder/queue drops; the 1080p240 runs consumed the full target cadence and the
300 FPS run shows additional decode/tracking headroom on the same GPU. The
CPU fallback still passes 720p240 but drops below 240 FPS at 1080p240, which is
the case CUDA acceleration is for. The reported receiver FPS comes from the
sliding-window `FrameRateMeter` and reflects the source rate instead of spiking
from bursty arrival intervals. Worker full-detect latency includes decode,
queue wait, ArUco detection and PnP/EKF finish; the two-stage pipeline overlaps
them and keeps every burst. Preview work runs on its own worker and slows
itself under backpressure so rendering does not steal tracking throughput.

The CUDA path decodes with libavcodec's `h264_cuvid` into device NV12 surfaces
and launches one fused kernel per frame that produces full-resolution gray,
area-downscaled detection gray, preview BGR, area-averaged MediaPipe RGB and
brightness statistics. Outputs are staged into pinned host slots and exposed as
zero-copy NumPy views. Only planes needed by the pipeline are computed and
copied: BGR follows `ui.preview_fps` (30 Hz in the benchmark), and the
MediaPipe RGB plane is disabled when hands/body tracking are off (the benchmark
configuration); gray/detection/brightness remain full-rate. Compared with
copying every plane every frame (~10.8 MB/frame at 1080p), the cadenced path
moves about 3 MB/frame plus periodic BGR/RGB, while marker tracking still sees
every decoded frame. Kernel output parity against ffmpeg/OpenCV references and
BT.709 metadata is covered in `desktop/tests/test_cuda.py`.

A physical M2012K11AG (alioth, Android 17) over `adb reverse` was also checked
with the debug APK. Camera mode negotiated `1280×720@240` and the phone reported
234–244 sent FPS; the desktop sliding-window meter reported about 235 FPS on
average instead of a burst-inflated spike. With the screen powered off
(`mWakefulness=Asleep`), `CameraService` remained foreground with type `camera`
(`0x40`), the partial wake lock `OpenVRCardboard:camera` and high-performance
Wi-Fi lock stayed held, and decoded frames continued at 219–247 FPS with zero
frame-rate collapse. Stopping the stream from the app (Back) stopped the
service, released both locks and closed the camera WebSocket.

The synthetic frames still contain all three boards with five markers each,
including the HMD at the 2 m design range. Raw detect rotation at 720p has the
known fronto-parallel ambiguity in some frames (p95 8.4°); the EKF-filtered
pipeline stays near 3.7° because the ambiguity is zero-mean frame to frame.

### Native hot-path acceleration

`desktop/setup.py` builds an optional CPython extension,
`openvrcardboard._native`, from `desktop/openvrcardboard/_native.c`. It uses
only the CPython buffer protocol and `libm` (no NumPy C API), so it builds
against any supported Python with a C compiler. If compilation is unavailable
or a caller passes an unsupported buffer shape, the code falls back to the
pure-Python/OpenCV implementation with identical results. The extension
batches whole operations into one Python→C call:

- the complete EKF measurement update (propagation, residual, innovation
  solve, gate inflation, correction, covariance update and acceleration
  filtering) and standalone prediction/propagation;
- position/orientation sigmas and symmetric 3×3 eigenvalue sigma;
- board projection with OpenCV's plumb/rational distortion model;
- candidate projection, per-marker scoring, outlier ranking and continuity
  angle for initial PnP; projection diagnostics and RMS difference.

Single-thread CPU microbenchmarks on the reference machine (Python 3.13.12,
NumPy 2.5.5, OpenCV 5.1.0, 60-point board projection):

| Operation | Pure Python / OpenCV | Native | Speedup |
| --- | ---: | ---: | ---: |
| EKF measurement update | 150–200 µs | 6–11 µs | ~20× |
| EKF 10 ms prediction | ~30 µs | ~4.5 µs | ~6–7× |
| Project 60 board points (5-coefficient distortion) | ~25 µs | ~5 µs | ~5× |

`desktop/tests/test_native.py` checks the native and fallback paths against
each other on multi-hundred-step EKF sequences (including rejected updates,
gate inflation and covariance stabilisation), projection with none/4/5/8
distortion coefficients and skewed camera matrices, candidate scoring with and
without a continuity prior, diagnostics and sigmas.

### Motion blur

The detector is not changed for motion blur because a parameter sweep did not
improve survival. On 720p crops with one synthetic blur axis, all tested
detector variants decode 15 markers through 3 px blur; 5 px leaves 14, 7 px
leaves 11 for the shipped configuration (a lower threshold-step / looser
perimeter-and-polygon variant leaves 9), 9 px leaves 6, 11 px leaves 2 and
13 px leaves none. Making the detector more permissive would only add false
positives at the sizes where ArUco is still reliable.

The physical mitigations instead reduce the exposure that creates the blur:

- `auto_marker_control` shortens exposure whenever every marker is visible and
  above a dark floor, increases gain first when light is missing, and backs off
  immediately if marker coverage drops (see `docs/SETUP.md` for the V4L2
  frame-rate and gain prerequisites).
- `marker_exposure_s` feeds a motion-blur estimate into measurement
  confidence; lower confidence scales the EKF measurement covariance so
  blurred frames are trusted less without hiding the motion model.
- The preview shows raw and driver poses separately, so exposure-induced blur
  or lag is visible instead of silently blended into one overlay.

## GPU ArUco marker pipeline

The optional `openvrcardboard._cuda` extension runs the OpenCV-compatible ArUco
pipeline on the GPU alongside its fused NV12 preprocessing kernel, so the phone
camera path avoids a full-resolution CPU round-trip. The decoder takes the
marker size and horizontal field of view (or an explicit focal length), starts
from OpenCV's 3 and 23 px adaptive-threshold windows for exact standard parity,
and extends them geometrically by odd ×3 steps up to eight windows for large
close-range markers. At 8K with an 80 mm marker and 60° FOV the ladder is
`[3, 23, 69, 207]`; at 640×480 it remains `[3, 23]`. Conflicting contours from
different windows are kept as candidates, identified independently, and the
lowest border error wins with a tie-break toward smaller source windows.
Candidates under an extra (>23 px) window whose side is more than 3× smaller
than that window are rejected as threshold artifacts, while the original
3/23 px passes keep OpenCV's small/distant-marker behavior unchanged. Marker
corners use the same IPP bilinear patch sampling and Gaussian-mask sub-pixel
solver as OpenCV, and final results are sorted by ascending ID. Malformed or
absent marker headers, downscaled detection, missing gray data, older native
builds and `OPENVRCARDBOARD_DISABLE_CUDA=1` fall back to CPU OpenCV; the
`TrackingWorker` path and decoder tests remain unchanged.

For full-resolution detection the native decoder defaults to copying the
33 MB gray plane (one byte per pixel at 8K) from device to host every frame. When
the runtime enables `copy_gray=False` and the GPU marker header proves a valid
full-resolution result, that copy is skipped and the header publishes a
reserved bit so the wrapper can expose `gray=None`; the pipeline accepts those
already-refined full-resolution markers directly. If detection was downscaled,
if the header is malformed, or if another consumer needs pixels, the gray plane
is still copied (and a host sync recovers it). `flush()` always copies the gray
plane. The benchmark enables this opt-in path by default for full-resolution
detection; `--copy-gray` forces the always-copy behavior for comparison.

`scripts/benchmark_gpu_markers.py` compares the CUDA decode + marker path with
an independent CPU OpenCV baseline on the same encoded frames. GPU time includes
NVDEC decode, the GPU marker pipeline and host postprocessing. The CPU baseline
decodes its own copy of the clip through OpenCV, converts BGR to gray, applies
the configured downscale/refinement, runs the default 3/23 px ArUco detector
using all logical CPU cores, and performs postprocessing; it never reuses the
GPU gray plane. Its synthetic source defaults to a physically motivated camera
model (`openvrcardboard/synthetic_camera.py`) rather than an ideal pinhole
render: finite shutter exposure integration, rolling shutter, width-scaled lens
PSF and vignetting, photon shot + read + row noise, PRNU, auto-exposure drift,
100 Hz flicker, 12-bit quantisation and H.264 compression. `--camera-profile
ideal` uses the deterministic renderer. `--exposure-ms`, `--shutter-samples`,
`--rolling-shutter-fraction`, `--lens-blur`, `--vignette`, `--full-well`,
`--read-noise`, `--prnu`, `--flicker-fraction`, `--noise-seed`, `--crf`,
`--marker-size`, `--horizontal-fov` and `--cpu-threads` override the model and
baseline settings. Raw Annex-B H.264 and HEVC clips (`.h264/.264/.hevc/.h265`)
are accepted with `--width`, `--height` and `--frames`; HEVC selects
`hevc_cuvid`. `--profile-gpu` enables optional CUDA-event stage profiling
(disabled by default so clean timing pays no event overhead) and prints
per-stage means.

```bash
cd desktop
uv run python ../scripts/benchmark_gpu_markers.py \
  --width 1920 --height 1080 --fps 240 --frames 30 --warmup 5
uv run python ../scripts/benchmark_gpu_markers.py \
  --width 1920 --height 1080 --fps 240 --frames 30 --camera-profile ideal
uv run python ../scripts/benchmark_gpu_markers.py \
  --width 4096 --height 2160 --fps 60 --frames 25 --warmup 5
uv run python ../scripts/benchmark_gpu_markers.py \
  --video clip.h264 --width 1920 --height 1080 --fps 160 --frames 115 --warmup 0
uv run python ../scripts/benchmark_gpu_markers.py \
  --video clip.hevc --width 7680 --height 4320 --fps 30 --frames 3 --warmup 0 \
  --profile-gpu
```

Reference results on the same GTX 1650 4 GB / 12-thread i7-9750H machine
(Python 3.13.12, OpenCV 5.1.0, NumPy 2.5.5, H.264 CRF 20 unless noted). "GPU"
includes NVDEC decode plus GPU marker processing and host marker
postprocessing; "CPU" includes independent CPU video decode, gray conversion,
preprocessing, OpenCV `ArucoDetector` detection, any configured full-resolution
refinement and postprocessing, so the comparison covers the complete pipeline.
Each run was preceded by 0.3 s of CUDA burn-in because this GPU idles near
300 MHz and boosts under load; shared system load still moves CPU timings by
tens of percent.

| Source | Resolution / target | GPU mean / p95 | CPU mean / p95 | Speedup | Accuracy / notes |
| --- | --- | ---: | ---: | ---: | --- |
| synthetic realistic 1080p | 1920×1080 @ 240 FPS | 5.332 / 5.628 ms | 5.764 / 7.181 ms | 1.08× | GT recall 97.3% both, 0 FP; corner mean/max 0.091/2.03 px |
| synthetic ideal 1080p | 1920×1080 @ 240 FPS | 4.077 / 4.165 ms | 6.337 / 7.344 ms | 1.55× | 100% exact IDs; corner mean/max 0.023/0.999 px |
| synthetic realistic 4K | 4096×2160 @ 60 FPS | 16.938 / 17.364 ms | 21.211 / 25.434 ms | 1.25× | GPU GT recall 100%, CPU 89.7%, 0 FP; GPU recovers 31 CPU misses |
| phone H.264 1080p | 1920×1080 @ 160 FPS | 5.140 / 6.341 ms | 7.599 / 8.973 ms | 1.48× | 1150 markers, exact ID sets 100%, corner max 0.205 px |
| phone H.264 4K | 3840×2160 @ 60 FPS | 23.232 / 26.389 ms | 26.182 / 30.070 ms | 1.13× | GPU 474 vs CPU 461 markers; adaptive windows recover 13 CPU misses |
| phone HEVC 8K | 7680×4320 @ 30 FPS | 52.563 / 60.317 ms | 147.242 / 221.908 ms | 2.80× | GPU finds all 10 IDs/frame (30 markers); default CPU full-res finds 0 |

The synthetic runs stream frames through libx264 at the requested frame rate
and CRF 20; the 8K phone clip is HEVC. No frame overflowed the 65536-component,
1024-candidate or 128-result tables. On the real 4K phone clip the GPU's
adaptive windows recover markers that the CPU's default 3/23 px detector misses
during large motion/blur, which is why the frame-level ID sets differ in some
frames even though both detect the same marker family; common-marker corner
differences against the CPU default are not ground-truth errors and the larger
window candidates match OpenCV when run with the corresponding 69 px window.
The 8K phone HEVC clip is the case where the default full-resolution OpenCV
3/23 px detector is outside its reliable range at this framing: the CPU full-res
baseline decodes all three frames but detects zero markers, while the GPU
adaptive full-resolution path finds all ten IDs in every frame. The older
downscaled path (`--det-width 1920 --det-height 1080`) still detects markers on
this clip (30 GPU / 29 CPU detections across three frames) but needs the full
gray D2H copy and has larger corner errors than full resolution.

Synthetic 8K distance validation at 0.5, 1, 2 and 3 m (80 mm central / 40 mm
peripheral markers, 8K HEVC CRF 20) confirms the near/far behavior without any
per-clip tuning:

| Path | Recall | Corner mean / max vs truth |
| --- | ---: | ---: |
| GPU full-res adaptive (skip-gray enabled) | 35/35 | 2.354 / 2.898 px |
| GPU 1080p downscale | 35/35 | 4.741 / 8.298 px |
| CPU full-res default 3/23 px | 33/35 (misses 2 at 3 m) | 2.339 / 2.945 px on matched markers |
| CPU 1080p downscale + corner refine | 35/35 | 4.695 / 8.298 px |

The GPU full-resolution adaptive path therefore keeps all markers through 3 m
while the CPU full-resolution default misses two, and its corners are about
2× more accurate than the 1080p downscale at every distance. The full-res
skip-gray path remains valid for all four frames; 8K validation uses HEVC on
this GTX 1650 because its NVDEC rejects 8K H.264.

Optional GPU profiling on the three-frame 8K HEVC clip (`--profile-gpu`, mean
ms per frame unless noted): `host_total` ≈ 42.0 ms (excludes some NVDEC queue
latency), `preprocess` 1.08, `primary.integral` 1.75, `primary.threshold` 3.77
per invocation (3 invocations/frame ≈ 11.3 ms total), `primary.subpass_dark`
2.54 per invocation (4/frame ≈ 10.2 ms), `primary.subpass_invert` 1.46 per
invocation (4/frame ≈ 5.8 ms), `refine` 5.56, `primary.identify` 0.43,
`primary.group_select` 0.27, `primary.hierarchy` 0.07 and `primary.conflicts`
0.03. With skip-gray, per-frame `copy` p50 is 0.025 ms; the 3-frame mean is
3.55 ms because the final flush always copies the full gray plane once.

## Desktop UI refresh

The desktop window samples runtime status at 4 Hz and the preview at the
configured `ui.preview_fps` (30 Hz by default). Two costs matter when tracking
runs at 120–240 Hz: the GUI's shared-state lock traffic per preview refresh and
wake-ups that keep firing while the preview is hidden on the Phone or
Diagnostics page. `scripts/benchmark_ui.py` runs the real `MainWindow` and
`Runtime` offscreen with a temporary configuration and reports both without
opening a camera or network port.

```bash
cd desktop
QT_QPA_PLATFORM=offscreen uv run python ../scripts/benchmark_ui.py \
  --iterations 1000 --timer-seconds 0.5
```

Reference measurement on the same x86_64 development machine before and after
the preview publication polish:

| Metric | Before | After |
| --- | ---: | ---: |
| State lock acquisitions per preview refresh | 3.0 | **1.0** |
| GUI wake-ups from 100 preview publications while off the Preview page | 100 | **0** |
| Preview timer ticks per second while off the Preview page or hidden | 30–32 | **0** |
| Tracking pipeline preview work enabled while off the Preview page | yes | **no** |
| Native overlay repaint, representative 57-op scene at 1120×630 (median) | 2.66 ms | **2.10 ms** |

`SharedState.preview_bundle()` now samples the full-resolution image, the
pre-downscaled display image, the overlay scene, timestamp and sequence under
one lock. The previous split reads could observe a new image with an older
scene if publication landed between calls, forcing a retry; the atomic bundle
removes both the mismatch and the extra lock acquisitions. `MainWindow` also
stops the preview timer and skips queued preview wake-ups while another page is
active or the window is hidden/minimized, then refreshes immediately when the
Preview page becomes visible again. The same visibility signal disables the
pipeline preview path in `SharedState`, so the tracking and preview workers do
not spend time recording overlays, mirroring or downscaling frames that no page
will display.

The native overlay painter uses square line caps instead of round caps for
antialiased strokes wider than one pixel. Qt's raster path stroker takes a much
slower branch for wide round-capped lines (about 8× slower for a batch of
2 px segments), while square caps preserve full line-end coverage and rounded
joins still keep polylines smooth. The five-run median on the same machine
improved from 2.66 ms to 2.10 ms for a representative scene with 21 line ops,
18 polylines, 12 text labels, 5 circles and 1 rectangle; native overlay tests
verify the rendered geometry and fill coverage.

A further pass reduces background polling and repeated painter state changes.
The status timer now updates only the visible page, hidden pages catch up
immediately when selected, the setup checklist only refreshes while Preview is
visible, and both status timers stop while the window is hidden or minimized.
The overlay painter skips `setPen`/`setBrush`/`setFont` calls when consecutive
vector ops reuse the same cached pen, brush or font. A fresh paired run against
the previous commit on the same machine gave:

| Metric | Before | After |
| --- | ---: | ---: |
| Hidden-page status updates per Phone-page status tick | 2 | **0** |
| Setup report refreshes per setup tick while on the Phone page | 1 | **0** |
| Status and setup timers active while hidden | yes | **no** |
| Native overlay repaint, representative 57-op scene at 1120×630 (9-run median) | 1.980 ms | **1.915 ms** |

The overlay median improved by about 3%; rendered output was byte-identical to
the previous painter for mirrored and unmirrored scenes at 800×450 and
1120×630. The script also prints wall-clock refresh times for information; those
vary with CPU scheduling and are not treated as a regression gate, whereas
active-page counts, hidden-timer state, lock counts, wake-up counts and the
pipeline visibility flag are deterministic.

A further preview-paint pass removes the GUI-thread smooth upscale. The
Preview widget now reports its fitted paint rectangle through
`PreviewWidget.surface_resized`; `SharedState.preview_target()` stores that hint
for the tracking worker, and `_preview_display_size()` scales the display copy
to the exact target rectangle while still honoring the `ui.preview_width` cap
and preserving the source aspect ratio. The GUI therefore receives pixels at
the size it will paint and performs a 1:1 blit rather than stretching a
560 px-wide copy. The default `ui.preview_width` rises from 560 to 1280 px so
normal window sizes keep native detail, while smaller source frames are left
for Qt's smooth transform instead of being upscaled in the pipeline.

`scripts/benchmark_ui.py` now feeds a real 1280×720 frame through
`TrackingWorker._render_preview()` and the shown offscreen `MainWindow`,
then renders the actual Preview widget. Five paired runs against the previous
commit on the same machine gave:

| Metric | Before | After |
| --- | ---: | ---: |
| Preview paint rectangle in the default offscreen window | 1113×626 | 1113×626 |
| Pre-scaled display copy published by the pipeline | 560×315 | **1113×626** |
| Display copy exactly matches the painted surface | no | **yes** |
| Preview widget paint time per frame (5-run median) | 1.865 ms | **0.573 ms** |

The median preview paint fell by 69% (about 3.3× faster). The script's
deterministic `preview_display_matches_surface`,
`preview_display_width`/`preview_display_height` and
`preview_surface_width`/`preview_surface_height` metrics capture the exact-blit
behaviour; `preview_paint_us` is informational timing and varies with CPU
scheduling like the other wall-clock values.

A follow-up pass moves the remaining per-frame format conversion off the GUI
thread and skips QLabel's stylesheet background path. The tracking preview
worker now converts the surface to BGRA, matching Qt's native little-endian
`Format_RGB32` layout, and binds the NumPy owner to the QImage so
`QPixmap.fromImage()` shares the buffer instead of converting 3-channel BGR on
the GUI thread. The preview canvas paints the solid preview background with a
direct fill and uses a pixel-aligned 1:1 `drawPixmap` blit when the published
surface already matches the fitted rectangle, falling back to Qt's smooth scale
for small source frames. Paired seven-run medians against `14d48c5` on the same
machine:

| Metric | Before | After |
| --- | ---: | ---: |
| Published preview surface | 3-channel BGR | **4-channel BGRA** |
| GUI convert/upload + paint per frame (7-run median) | 995 µs | **421 µs** |
| Preview widget paint only (7-run median) | 581 µs | **439 µs** |
| Rendered pixels vs. previous BGR conversion (1113×626 random frame) | — | **0 bytes differ** |

The combined GUI preview update fell by 58% (about 2.4× faster) and paint-only
by 25%. The additional BGRA conversion runs on the preview worker and adds
roughly 0.15–0.25 ms to its off-thread render at 30 Hz, while freeing the GUI
thread for input and window painting. `scripts/benchmark_ui.py` reports
`preview_display_channels` and `preview_gui_us` alongside the existing metrics;
the deterministic hidden-page, timer, lock and exact-blit checks are unchanged.

The last GUI-thread overlay cost is now moved to the preview worker. When the
display surface matches the Preview widget's exact paint rectangle, the worker
paints the native vector scene directly into that BGRA surface before
publishing it (the preview bundle records `overlays_baked`), and the canvas
blits the pre-composited frame without replaying the vector scene. The GUI
vector path remains the fallback whenever the surface or target does not match,
the scene is empty, Qt is unavailable, or the bake fails. Pixel-parity tests
cover mirrored and offset scenes, text, and painting from the background worker
thread, and confirm the opaque alpha channel is preserved.

`scripts/benchmark_ui.py` now measures the representative 57-op scene in both
modes on the default 1113×626 preview surface. Seven paired runs on the same
machine gave:

| Metric | GUI vector paint (before) | Pre-baked blit (after) |
| --- | ---: | ---: |
| GUI preview convert/upload + paint with representative overlay scene (median) | 2.462 ms | **0.429 ms** |
| Preview worker vector bake into the BGRA surface (median) | — | 1.982 ms |
| GUI preview convert/upload + paint without overlays (median, context) | 0.432 ms | 0.429 ms |

The GUI preview update with overlays fell by 83% (about 5.7× faster), freeing
roughly 2.0 ms of GUI time per 30 Hz frame. Total per-frame rasterisation work
is essentially unchanged (2.46 ms before versus 2.41 ms split between worker
and GUI after), but the expensive vector pass no longer runs on the GUI
thread. The new metrics are `preview_gui_vector_us`, `preview_gui_baked_us` and
`preview_bake_us`; `preview_gui_us` remains the no-overlay baseline, and the
deterministic hidden-page, timer, lock and exact-blit checks are unchanged.

A further vector-raster pass removes Qt's slow wide-pen polygon stroker from the
overlay hot path. For strokes wider than one device pixel, the overlay painter
draws each polyline segment with a flat-capped pen, adds round join discs at
vertices, and extends the ends of open polylines by half a pen width for square
caps. Strokes up to one pixel keep the native polygon/polyline path. Geometry
tests verify that rounded joins stay inside the expected diagonal and that open
square caps extend by the right amount; a visual comparison against the
previous Qt-wide polygon stroke showed equivalent 5×-zoomed output (10,427
differing edge pixels across the representative scene, mean difference 1.48 on
painted pixels). Seven paired runs on the same machine gave:

| Metric | Before | After |
| --- | ---: | ---: |
| Overlay repaint, representative 57-op scene at 1120×630 (median) | 1.902 ms | **1.091 ms** |
| Preview worker vector bake into BGRA surface (median) | 1.982 ms | **1.173 ms** |
| GUI preview vector paint with overlays (median) | 2.462 ms | **1.636 ms** |
| Pre-baked GUI blit path, no vector repaint (median, context) | 0.429 ms | 0.428 ms |

Thick polylines were the dominant cost in the representative scene (18 of 57
ops); segment-wise flat-capped lines use Qt's fast span rasteriser. The
pre-baked blit path is unchanged because it skips vector painting entirely.

Preview display scaling also moved to a single-pass path for reductions up to
2×. Instead of flipping/copying to the preview image, resizing 3-channel BGR,
and converting to BGRA, `_scale_preview_surface_bgra()` converts the original
frame once and uses OpenCV's 4-channel `warpAffine` with a pixel-centre-matched
affine matrix and edge replication to combine optional mirroring, linear
resampling and BGRA conversion. Larger reductions still take the stepped
`INTER_AREA` downscale so anti-aliasing quality is retained. Parity tests
confirm the warped output matches the legacy flip + resize + BGRA path within
1 LSB with alpha 255 for mirrored and unmirrored reductions. Seven paired runs
using `scripts/benchmark_ui.py` gave:

| Metric (display surface only) | Legacy path (median) | Single-pass warp (median) |
| --- | ---: | ---: |
| Unmirrored resize + BGRA | 796 µs | **644 µs** |
| Mirrored flip + resize + BGRA | 894 µs | **713 µs** |

Those paired runs included the full-frame preview copy/flip that the pipeline
published at the time, so the surface scaling itself improved by about 19–20%
in the end-to-end preview path; isolated microbenchmarks of the surface step
alone showed a 12–23% reduction. The new metrics are
`preview_surface_legacy_us`, `preview_surface_warp_us`,
`preview_surface_mirrored_legacy_us` and `preview_surface_mirrored_warp_us`.

Preview publication now avoids materializing that full-resolution raw copy on
the common single-pass scaling path. The camera frame is immutable after
publication, so mirrored previews are published as a horizontal view and
unmirrored previews reuse the frame directly while
`_scale_preview_surface_bgra()` still produces the BGRA display surface from
the original frame. Larger reductions, missing targets, missing OpenCV and
bake failure keep contiguous full-frame copies with identical pixels. Seven
interleaved paired runs on the same machine gave:

| Metric | Before | After |
| --- | ---: | ---: |
| Marker annotation draw, three boards plus driver previews (median) | 235.0 µs | **234.3 µs** |
| Label placement, five mixed blocks (median) | 91.5 µs | **91.2 µs** |
| Full preview worker render including scaling and bake (median) | 2.1157 ms | **1.7830 ms** |

The full preview worker render fell by 15.7% (about 333 µs), matching the
removed 283 µs full-frame `cv2.flip` measured in an isolated breakdown, while
the marker and label paths stayed at parity. New regression tests verify
direct mirrored and unmirrored output without a full-frame copy, exact legacy
pixels for the large-reduction and no-target fallbacks, the mirrored no-OpenCV
fallback, and that the camera frame stays unmodified. Overlay vector scenes
remain byte-identical.

A final painter-overhead pass removes Python work from the overlay hot loop.
`paint_overlay_scene()` now reads the target origin and scale factors once per
scene, maps point coordinates inline instead of calling per-point closures,
avoids repeated `QRectF` accessor calls, caches Qt enum constants, and avoids
repeated pen/brush state checks. Seven paired runs on the same machine gave:

| Metric | Before | After |
| --- | ---: | ---: |
| Overlay repaint, representative 57-op scene at 1120×630 (median) | 1.091 ms | **0.997 ms** |
| Preview worker vector bake into BGRA surface (median) | 1.173 ms | **1.062 ms** |
| GUI preview vector paint with overlays (median) | 1.636 ms | **1.511 ms** |
| Pre-baked GUI blit path, no vector repaint (median, context) | 0.428 ms | 0.430 ms |

Repaint, worker bake and GUI vector paint improved by about 8.7%, 9.5% and
7.7% respectively. The rendered output was checked byte-for-byte against the
previous painter for representative mirrored, unmirrored, scaled and fractional
origin scenes; every rendered pixel is identical. A regression test covers
non-zero fractional target origins and mirrored mapping.

The preview canvas also stopped clearing the whole widget on every frame. When
an opaque frame already matches the fitted rectangle at an integer offset, its
pixels cover the target completely, so `paintEvent()` now fills only the
letterbox bars (and skips the fill entirely when the target is the whole
canvas). Translucent frames still receive the full preview background beneath
them, and the fast path is used only for pixel-aligned blits. Seven paired runs
of `scripts/benchmark_ui.py` on the same machine gave:

| Metric | Before | After |
| --- | ---: | ---: |
| Preview canvas repaint without overlays (median) | 464 µs | **404 µs** |
| Pre-baked GUI upload + paint (median) | 430 µs | **363 µs** |
| GUI upload + paint without overlays (median) | 458 µs | **378 µs** |

That is a 13% reduction in the canvas paint itself and 16–17% in the complete
GUI upload-and-paint path. Regression tests prime the canvas with a frame that
covers the new bars and verify that landscape, portrait and square aspect
changes both clear the stale pixels outside the target and paint the target
exactly, while an alpha-containing frame still composites over `preview_bg`.

Stable overlay label placement also reduced its Python overhead. The candidate
ring offsets around an anchor are now precomputed once, duplicate offsets are
filtered without a closure, clamping avoids nested `min`/`max` calls, and
non-overlapping occupied rectangles are rejected before the intersection math.
The placement score and ordering are unchanged, so a randomized 600-placement
sequence produces identical origins. Paired seven-run medians on the same
machine gave:

| Metric | Before | After |
| --- | ---: | ---: |
| Placing five two-line label blocks per frame (median) | 235 µs | **168 µs** |
| Marker annotation draw, three boards plus driver previews (median) | 874 µs | **821 µs** |
| Full preview worker render including scaling and bake (median, context) | 2.885 ms | **2.866 ms** |

Label placement is 28% faster and marker annotation drawing is about 6% faster
while outputs remain byte-identical; the full worker render only moves within
noise because scaling and rasterisation dominate it. A regression test covers
labels anchored at opposite frame corners to verify clamped candidates stay
inside the frame and do not overlap.

A follow-up overlay hot-path pass keeps the same placement and recording
semantics while removing more Python and NumPy overhead. `LabelLayout.place_block`
now rejects candidates whose distance plus switch penalty cannot beat the
current score, stops accumulating rectangle overlap once the overlap term alone
exceeds the best score, and stops after finding a zero-overlap, zero-distance
slot. `SceneCv2` converts NumPy polylines through one `tolist()` call and
fast-paths exact three-channel integer tuples; text measurement no longer
allocates backend key tuples on every cache hit. Marker annotation drawing uses
the cached `CameraModel.has_distortion` flag instead of calling
`np.any(distortion)` per projection, checks finite raw pose scalars without
NumPy reductions, and projects device-axis triads with scalar arithmetic.
Eight paired runs on the same machine gave:

| Metric | Before | After |
| --- | ---: | ---: |
| Placing five mixed label blocks per frame (median) | 193 µs | **121 µs** |
| Marker annotation draw, three boards plus driver previews (median) | 588 µs | **477 µs** |
| Full preview worker render including scaling and bake (median, context) | 2.688 ms | **2.607 ms** |

Label placement is about 37% faster, marker annotation drawing about 19% faster
and the full worker render about 3% faster. Recorded vector scenes for
representative synthetic frames are byte-identical to the previous
implementation, and new randomized parity tests compare label origins against
the unpruned scoring loop across frames, clipping, reserved areas and switch
penalties; projection tests cover both pinhole and distorted camera models.

A further overlay pass targets text shaping and label placement. The native
painter now caches shaped `QStaticText` layouts per thread and positions them
with cached font ascents, keeping repeated 30 Hz repaints from re-shaping the
same legend and label strings while staying safe when the preview worker bakes
overlays concurrently with the GUI. `LabelLayout.place_block` also evaluates
the retained slot before building the ring-candidate list and returns
immediately when that slot is overlap-free, which is the common case. Seven
interleaved paired runs on the same machine gave:

| Metric | Before | After |
| --- | ---: | ---: |
| Placing five mixed label blocks per frame (median) | 111 µs | **100 µs** |
| Marker annotation draw, three boards plus driver previews (median) | 461 µs | **421 µs** |
| Full preview worker render including scaling and bake (median, context) | 2.532 ms | **2.355 ms** |

Label placement is about 10% faster, marker annotation drawing about 9% faster
and the full preview worker render about 7% faster. Randomized coverage against
the unpruned placement reference still produces identical origins, and new
regression tests compare cached text rendering against a baseline `drawText`
reference (including mirrored, scaled and fractional-origin text with
markup-like characters) and verify concurrent overlay bakes match the
single-threaded result.

A follow-up overlay pass trims the remaining recording and placement
bookkeeping while batching native painter strokes. The legend's layout and
recorded ops are cached per resolution and prediction horizon, label rows are
measured once and shared between placement and recording, `LabelLayout.place_block`
only allocates its switch penalty and padded obstacle list when the retained
slot collides, and marker drawing inlines pinhole projection with scalar
quaternion math. In `paint_overlay_scene()`, consecutive plain lines with one
colour and width are drawn with a single `drawLines` call, and consecutive
thick polylines share one segment batch and join-disc pass instead of switching
painter state per shape. Seven paired runs of `scripts/benchmark_ui.py` on the
same machine gave:

| Metric | Before | After |
| --- | ---: | ---: |
| Overlay repaint, representative 57-op scene at 1120×630 (median) | 1.034 ms | **0.914 ms** |
| Preview worker vector bake into BGRA surface (median) | 1.069 ms | **0.967 ms** |
| GUI preview vector paint with overlays (median) | 1.468 ms | **1.353 ms** |
| Pre-baked GUI blit path, no vector repaint (median, context) | 0.369 ms | **0.368 ms** |

Overlay repaint is about 12% faster, preview worker vector bake about 10% faster
and GUI vector paint about 8% faster; the pre-baked blit path is unchanged as
expected because it skips vector painting. In a separate seven-run interleaved
marker benchmark, annotation drawing with three boards plus driver previews
fell from 418 µs to 326 µs (~22% faster), and the full preview worker render
including scaling and bake fell from 2.371 ms to 2.325 ms (~2% faster).
Recorded vector scenes remain identical apart from timestamp-dependent label
text, and batching tests compare line and thick-polyline batches pixel-for-pixel
against drawing each op individually in mirrored and unmirrored scenes. Other
new tests cover legend cache reuse, the direct `TextOp` path, precomputed
label metrics and pinhole debug projection parity.

A further overlay hot-path pass removes per-frame allocations and repeated
lookups without changing recorded primitives or rendered pixels. Marker drawing
returns the pinhole debug projection directly before allocating zeroed fallback
buffers, uses a shared failure helper instead of defining a closure per board,
caches scalar camera and board geometry tuples, partitions corner quads in one
pass and reuses the legend layout cache key for recorded legend ops. `SceneCv2`
fast-paths NumPy polyline arrays, scalar point conversion and text recording,
`LabelLayout.place_block` avoids generator-based extent calculations, and the
native painter uses the pixel-identical `QLineF` single-line overload, a combined
font/ascent cache and direct coordinate unpacking for four-point closed
polylines. Six interleaved paired marker runs on the same machine gave:

| Metric | Before | After |
| --- | ---: | ---: |
| Placing five mixed label blocks per frame (median) | 108.5 µs | **101.6 µs** |
| Marker annotation draw, three boards plus driver previews (median) | 347.5 µs | **316.0 µs** |
| Full preview worker render including scaling and bake (median, context) | 2.270 ms | **2.208 ms** |

Marker annotation drawing is about 9% faster, label placement about 6% faster
and the full preview worker render about 3% faster. An eight-pair focused
painter probe on the representative 57-op scene at 1120×630 lowered overlay
repaint from 860.6 µs to 850.3 µs (~1% faster). Recorded vector primitives for a
representative synthetic frame are byte-identical to the previous commit, and
rendered pixels match for mirrored, unmirrored, scaled and fractional-origin
scenes. New tests compare `QLineF` strokes against the previous `QPointF`
overload pixel-for-pixel, cover mirrored closed thick polylines, and verify
NumPy polyline recording, outlier corner grouping, legend cache-key reuse and
failed debug projection.

A further overlay hot-path pass removes per-frame allocations, Python wrapper
calls and NumPy dispatch without changing recorded primitives, rendered pixels
or pose metadata. Overlay ops and `LabelLine` use `NamedTuple`; `text_size`
uses proxy metadata and plain dict FIFO eviction; `put_text` shares a
precomputed margin and direct `round()`; `_polyline_points` unrolls 2D 4×2
corner quads; and marker drawing localizes style, math and board lookups, passes
2D corner quads directly, normalizes raw poses with scalar helpers, sums
float64 label centroids in row order, sorts label blocks in place and checks
4×2 debug outlines without `ndarray.any()`. `extrapolate_pose` constructs the
result `Pose` once. Seven interleaved paired runs on the same machine gave:

| Metric | Before | After |
| --- | ---: | ---: |
| Placing five mixed label blocks per frame (median) | 94.6 µs | **93.9 µs** |
| Marker annotation draw, three boards plus driver previews (median) | 303.9 µs | **235.9 µs** |
| Full preview worker render including scaling and bake (median, context) | 2.286 ms | **2.105 ms** |

Marker annotation drawing is about 22% faster and the full preview worker
render about 8% faster; label placement is at parity. Every paired run lowered
marker drawing and worker render. Recorded vector scenes for a representative
synthetic frame remain byte-identical, the scalar float64 centroid path matches
`np.add.reduce(..., axis=0)` bit-for-bit with a NumPy fallback for other dtypes
and shapes, and new tests cover NamedTuple field/default/equality/hash
semantics, 2D and odd-shaped polyline recording, quaternion fast-path parity
across dtypes, non-finite and overflow inputs, centroid fast-path and fallback
parity, text-size cache FIFO eviction and proxy metadata sharing, explicit text
margins and extrapolated pose metadata preservation.

A driver-preview extrapolation pass removes NumPy overhead from the per-frame
overlay reconciliation of every device pose. `_finite_vector` fast-paths finite
one-dimensional float64 vectors with scalar checks while keeping the existing
zero-filled defaults, copied fallbacks and reshaped views for every other
input. `extrapolate_pose` computes the extrapolated position and world
angular-velocity quaternion propagation in scalar float64 arithmetic using the
same operation order as `normalize`/`multiply`/`from_rotvec`. Seven interleaved
paired runs on the same machine measured:

| Metric | Before | After |
| --- | ---: | ---: |
| Driver preview extrapolation, three devices with non-zero velocity (median) | 48.54 µs | **21.62 µs** |
| Full preview worker render including scaling and bake (median, nine paired runs, context) | 1.764 ms | **1.742 ms** |

Driver preview extrapolation fell by 55.5% (about 27 µs per frame); marker and
label benchmark paths stayed at parity within run noise. A 600-case randomized
extrapolation sweep (covering non-finite values, zero and fallback-like
vectors, foreign dtypes/lists and degenerate or non-normalised quaternions),
the recorded 55-op preview scene and the baked display pixels remained
byte-identical to the previous implementation. New regression tests cover
bit-exact scalar parity against the vector helpers, shared reshaped views,
non-finite default/fallback behaviour and foreign input conversion.

A fusion hot-path pass targets the 250 Hz `FusionWorker` step that runs
alongside tracking. `PhonePoseEstimator` prediction, pose construction and
marker-yaw alignment use scalar float64 quaternion helpers instead of NumPy
dispatch and temporary arrays. State publication adds internal ownership-aware
`phone(copy=False)`, `set_phone_pose(copy=False)` and `_snapshot_for_composer()`
paths: the composer skips the unused raw phone copy, shares the freshly
published read-only phone pose and wraps live tracker marker arrays in fresh
per-device `Pose` objects so hybrid HMD composition never mutates a shared
wrapper or tracker pose. Public `phone()`, `set_phone_pose()` and `snapshot()`
retain full-copy isolation, and the composer falls back to copying when the
internal reuse flag is absent.

Five interleaved paired runs of the realistic worker benchmark (paced 250 Hz
fusion steps with detections at 120 Hz and phone samples at 100 Hz; timing
excludes tracker detection and phone publication through a wrapper) on the
same machine measured:

| Metric | Before | After |
| --- | ---: | ---: |
| Full `FusionWorker` step (median) | 136.93 µs | **108.50 µs** |
| Internal composer snapshot | 35.32 µs | **29.47 µs** |
| `PoseComposer.update` | 34.60 µs | **32.20 µs** |
| `PhonePoseEstimator.pose` | 20.53 µs | **13.03 µs** |
| `SharedState.set_phone_pose` | 4.45 µs | **1.57 µs** |
| `SharedState.phone` | 3.46 µs | **0.88 µs** |

The full step is 20.8% faster, with the largest isolated changes in phone
pose publication and prediction; unrelated worker bookkeeping stayed at
parity within noisy-run bounds. The preview path was untouched, and fresh
offscreen `scripts/benchmark_ui.py` runs were within run-to-run noise.

A 240-step randomized end-to-end sweep across default/hybrid, markers-only
with output smoothing and smoothed tracker scenarios (including phone
dropouts, recenter, hands, body, gamepads, clear and lost states) plus six
direct composer scenarios over 80 steps each (default, markers-only, smoothed,
phone-only, body and one marker ID shared by HMD and controllers) produced
bit-identical frames, timestamps, source labels and arrays compared with the
previous commit. A separate four-configuration, 400-step randomized phone
estimator sweep was byte-identical, as were non-finite/edge quaternion cases.
Internal composer snapshot values matched public snapshot values apart from
the intentionally omitted raw phone sample, and mutating public snapshots did
not affect live state or tracker poses. New regression tests cover bit-exact
scalar quaternion helpers and estimator math, copy/ownership accessors,
internal composer snapshot sharing, duplicate-marker per-device wrapper
isolation, the copy fallback and pipeline publication isolation.

A tracking hot-path pass targets the Python post-detection work that runs on
the tracking thread after OpenCV's ArUco detector returns corners. The
detection stage now validates and casts the whole frame's corner list in one
NumPy pass with a per-marker fallback for malformed or irregular input,
`_finish_detection` reuses the already validated marker dictionaries, sorts
board marker IDs only when the incoming order is not ascending, and constructs
marker/board/measurement results positionally. Board solving and finalization
skip redundant dtype conversions, reuse a shared board normal, fast-path the
all-inlier case and let the internal tracker skip copying corners that it
never mutates; the public estimator still validates inputs and returns copied
corner arrays. On the state side, the public `observe()` contract is unchanged
while an internal deferred-output path avoids copying the output pose that
`pose_at()` immediately replaces, acceptance is returned without re-reading a
counter, the TRACKING filter path skips covariance copies, and scalar motion
bookkeeping avoids temporary arrays. The seven-run paired benchmark used the
realistic synthetic tracker at 1280×720 and 1920×1080, three boards, 250 timed
frames after 30 warm-up frames, alternating baseline and optimized runs on the
same machine:

| Metric (median per frame) | Before | After |
| --- | ---: | ---: |
| `_finish_detection`, 1280×720 | 1119.5 µs | **916.5 µs** |
| `_finish_detection`, 1920×1080 | 1130.5 µs | **973.4 µs** |
| Nested board estimation, 1280×720 | 719.7 µs | **635.3 µs** |
| Nested confidence calculation, 1280×720 | 17.9 µs | **13.3 µs** |
| Nested debug projection, 1280×720 | 22.0 µs | **19.4 µs** |
| Full `detect()` including native ArUco, 1280×720 (context) | 3651.0 µs | **3567.0 µs** |
| Full `detect()` including native ArUco, 1920×1080 (context) | 5855.9 µs | **5827.7 µs** |

The paired per-run median reduction in `_finish_detection` was 148.2 µs
(-13.9%) at 720p and 142.3 µs (-13.2%) at 1080p, removing roughly 1.7% of the
8.33 ms 120 Hz budget from the tracking-thread finish stage; the full-frame
medians are dominated by native OpenCV detector variance and moved within run
noise. A deterministic parity harness rendered 45 moving synthetic frames with
noise, blank/dropout frames crossing TRACKING → PREDICTING → REACQUIRING →
TRACKING, plus a 60-step direct `TrackedObject` sequence with rejections and
gap queries. Every float and array field (solved poses, candidate decisions,
filter state, motion estimates and detections) was hex-encoded and compared
byte-for-byte against the previous commit, with bit-identical output. New
regression tests cover acceptance reporting and deferred `_last_output`
behavior, public corner-copy isolation versus the validated solve path,
cache normalization for reordered/duplicate/iterable marker IDs, non-finite
corner rejection, malformed/unknown corner fallbacks and non-finite GPU
marker rejection.

A pose-geometry hot-path pass targets the MediaPipe hand and body landmark
conversion that runs on the tracking thread for every processed frame.
`mathutil` now exposes scalar float64 quaternion and vector helpers behind
`from_axis_angle`, `from_matrix`, `normalize_axis`, `from_two_vectors`,
`yaw_only` and `camera_optical_to_play`, plus a cached camera-to-play transform;
`pose_geometry` uses scalar palm/body geometry, precomputed camera transform
reuse, cached visibility decisions and scalar `hand_model_points`. This keeps
the 120/240 Hz tracking path lighter while avoiding temporary NumPy arrays.

`scripts/benchmark_pose_tracking.py` isolates the geometry stage from MediaPipe
inference with deterministic synthetic hand/body landmarks. Four interleaved
paired runs (alternating baseline and optimized checkouts on the same machine,
`--iterations 4000 --repeats 7`, median across runs) measured:

| Metric (median per call) | Before | After |
| --- | ---: | ---: |
| Frame geometry (two hands + body depth + body pose) | 1190.9 µs | **312.1 µs** |
| Hand pose from landmarks | 217.0 µs | **52.0 µs** |
| Hand inputs (`pinch`, `grip`) | 15.6 µs | **5.0 µs** |
| `hand_model_points` | 62.5 µs | **18.4 µs** |
| Body depth estimate | 37.3 µs | **16.6 µs** |
| Body pose with estimated depth | 728.8 µs | **191.5 µs** |
| Body pose with given depth | 672.9 µs | **161.1 µs** |
| Yaw from direction | 50.8 µs | **5.3 µs** |

The combined frame geometry path is 3.82× faster (−73.8%), removing about
0.88 ms of Python geometry work per processed frame. One paired run had a
higher absolute median from background CPU load; using the median across all
four alternating rounds keeps the comparison paired and robust to that noise.
A deterministic parity harness compared the baseline and optimized packages on
randomized math/pose fixtures, 80 `hand_model_points` cases, normalized
landmarks, yaw edges and NaN/Inf/overflow/extra-column inputs. Every encoded
float and array field (poses, positions, rotations, inputs, joints,
orientations and landmarks) was byte-identical. New regression tests cover the
scalar matrix/vector/camera helpers, extra-column landmark handling, non-finite
visibility and visible-joint dropping, and malformed yaw/visibility semantics.

## Driver STATE and phone IMU packet paths

`scripts/benchmark_io_links.py` isolates the Python serialization and parsing
on the two highest-rate links: the 250 Hz driver STATE datagram built from a
composed frame and the 240 Hz phone IMU packets validated, normalized and
reordered by `PhoneImuReceiver`. It uses deterministic synthetic poses and
packets so the comparison does not depend on sockets, hardware or wall-clock
capture timestamps.

```bash
cd desktop
python ../scripts/benchmark_io_links.py --iterations 3000 --repeats 7
```

Five alternating paired runs against the previous commit on the same machine
(median per-call time across runs) measured:

| Metric (median per call) | Before | After |
| --- | ---: | ---: |
| Driver `build_state_packet` (3 devices) | 57.844 µs | **15.185 µs** |
| `pack_state` (3 devices, 2 inputs) | 4.635 µs | **3.458 µs** |
| `parse_packet` for an IMU datagram | 2.524 µs | **1.668 µs** |
| `unpack_imu` | 1.823 µs | **1.296 µs** |
| `PhoneImuReceiver.handle_datagram` per queued sample | 25.544 µs | **12.996 µs** |
| `ComposedFrame.copy` | 6.567 µs | 6.543 µs |
| `Pose.copy` | 1.900 µs | 1.869 µs |

The driver STATE builder is 3.81× faster (−73.7%), `pack_state` is 25.4%
faster, and IMU parsing/unpacking plus receiver datagram handling are 1.4–2.0×
faster. The builder sanitizes pose vectors and normalizes quaternions with
scalar float64 helpers and fuses the fixed STATE prefix into one struct;
`pack_state` uses a tuple fast path for the tuples the builder emits;
`unpack_imu` and `parse_packet` share a payload decoder that avoids temporary
generators on the common IMU datagram; and `PhoneImuReceiver` validates scalar
float tuples from `unpack_imu` without NumPy dispatch and inserts reordered
samples with stable backward insertion so equal timestamps keep arrival order.
Pose and frame copies stayed within run-to-run noise; their helpers preserve
exact ndarray dtype, shape, strides, values and isolation from the source.

A deterministic parity harness compared baseline and optimized packages across
state packet construction/packing, protocol parse/unpack/auth and bytes-like
inputs, malformed/non-finite/out-of-range fields, equal-timestamp reordering,
receiver clock candidates and copy layouts. Every wire byte, scalar field,
error counter and encoded array (including strides and writeability) was
identical. New regression tests cover the scalar fast paths, near-threshold
quaternions, malformed vectors, bytes-like/auth packets, stable equal-timestamp
reordering and Fortran-order/non-contiguous copies.

## Fusion and phone IMU hot paths

`scripts/benchmark_fusion.py` measures the 250 Hz fusion composition loop and
phone IMU update path with deterministic synthetic board detections, phone
samples and a fixed clock. The worker tick includes marker/phone fusion,
prediction and composition on every step; microbenchmarks isolate the
quaternion helpers, phone update/pose, marker alignment, composer snapshot and
composer update.

```bash
cd desktop
python ../scripts/benchmark_fusion.py --iterations 1000 --repeats 5
```

Six alternating paired runs against the previous commit on the same machine
(base and optimized checkouts interleaved, medians across the six runs)
measured:

| Metric (median per call) | Before | After |
| --- | ---: | ---: |
| Fusion worker step (250 Hz) | 169.511 µs | **141.012 µs** |
| `PhonePoseEstimator.update` | 32.460 µs | **16.761 µs** |
| `align_to_marker_orientation` | 17.976 µs | **11.657 µs** |
| `_snapshot_for_composer` | 23.452 µs | **21.169 µs** |
| `_finite_quaternion_components` | 3.737 µs | **1.685 µs** |
| `_quat_slerp_components` | 2.853 µs | **1.028 µs** |
| `PhonePoseEstimator.pose` | 5.792 µs | 5.685 µs |
| `PoseComposer.update` | 14.694 µs | 14.390 µs |

The paired median reductions were 28.5 µs (-16.8%) for the full worker step,
15.6 µs (-48.4%, 1.94×) for the phone update, 6.3 µs (-35.1%) for marker
alignment, 2.1 µs (-9.7%) for the composer snapshot, 2.0 µs (-54.9%) for
finite quaternion normalization and 1.8 µs (-64.0%) for quaternion slerp;
phone pose and composer update stayed within noise. `PhonePoseEstimator.update`
now avoids temporary quaternion arrays by inlining Android-to-play/screen
conversion, relative product and conjugate screen gyro rotation with the same
scalar expression order as `normalize`/`multiply`/`rotate`; slerp uses a
scalar branch preview away from the 0.9995 threshold and falls back to NumPy
dot near it; finite quaternion normalization uses the same NumPy dot reduction
as `np.linalg.norm`. `SharedState._snapshot` also skips copying raw marker
detections when the live board tracker supersedes them, and `ObjectPose`
copy/pose construction avoids keyword-dict overhead.

A deterministic bit-parity harness compared baseline and optimized packages
end-to-end across three tracker scenarios and six direct composer scenarios
(including a marker ID reused by HMD and controllers), plus randomized helper
sweeps over strided/non-contiguous quaternion views, tiny/huge scales, near-threshold
and antipodal slerp, malformed screen rotations, phone conversion/body omega
vectors and full estimator update state for `recenter_on_start` both true and
false. Every encoded float and array field was byte-identical. New regression
tests cover those helper vectors and masks, near-threshold slerp fallbacks,
bit-exact estimator update state, snapshot isolation and `ObjectPose.copy`.

## Fusion worker and phone pose latency refinement

`scripts/benchmark_fusion.py` drives the 250 Hz fusion worker tick plus
isolated phone update/pose, marker alignment, composer snapshot and composition
microbenchmarks with deterministic synthetic boards, phone samples and a fixed
clock.

```bash
cd desktop
python ../scripts/benchmark_fusion.py --iterations 1200 --repeats 3
```

Six alternating paired runs against the previous commit on the same machine
(base and optimized checkouts interleaved, medians across the six runs)
measured:

| Metric (median per call) | Before | After |
| --- | ---: | ---: |
| Fusion worker step (250 Hz) | 127.923 µs | **114.556 µs** |
| `PhonePoseEstimator.update` | 14.467 µs | **11.392 µs** |
| `PhonePoseEstimator.pose` | 5.158 µs | **3.300 µs** |
| `align_to_marker_orientation` | 11.230 µs | **10.310 µs** |
| `_snapshot_for_composer` | 20.174 µs | **18.380 µs** |
| `PoseComposer.update` | 11.927 µs | **9.515 µs** |
| `_finite_quaternion_components` | 1.421 µs | **1.129 µs** |
| `_quat_slerp_components` | 0.893 µs | **0.838 µs** |

The paired median reductions were 13.4 µs (-10.4%) for the worker step,
3.1 µs (-21.3%) for the phone update, 1.9 µs (-36.0%) for phone pose, 0.9 µs
(-8.2%) for marker alignment, 1.8 µs (-8.9%) for the composer snapshot,
2.4 µs (-20.2%) for composer update, 0.29 µs (-20.6%) for finite quaternion
normalization and 0.06 µs (-6.1%) for quaternion slerp.
`PhonePoseEstimator.pose` fuses interpolation, normalization and pose
construction on the validated float64 path while keeping both normalization
passes of the historical `_predict` plus `_build_pose` sequence.
`PhonePoseEstimator.update` fuses finite-quaternion validation with the
Android-to-play/screen conversion, reuses cached normalized screen conjugates
for body angular velocity and avoids `_finite_vector` dispatch on validated
float64 gyroscope arrays. Tracker predictions behind
`_snapshot_for_composer` reuse a private scratch covariance, avoid rebuilding
the native engine/module lookup every tick and keep public `predict_to`
returning isolated fresh arrays; the composer's lost-pose cache keeps only
private position/rotation copies because invalid fallbacks replace velocity
with fresh zero arrays. `Pose.copy` uses one combined dtype check for its
layout-preserving `copy(order="K")` fast path.

A deterministic end-to-end parity harness compared baseline and optimized
packages across 160 fusion worker/composer ticks with periodic tracker
detection refreshes, phone resets, zero-gyro samples, stale/future pose queries
and all four screen rotations, plus snapshot marker/tracked-object records and
an estimator alignment sequence. The complete 696 KB serialized output matched
byte for byte. Regression tests additionally cover screen conversion/body
omega parity across malformed, strided and float32 inputs, fused `pose()` parity
with the historical reference path (stale, zero-horizon, moving and fallback
states), internal `pose_at` prediction parity with public `predict_to` on
native and Python paths with isolation checks, and held/invalid pose copy
isolation.

## Temporal filters and pose smoothing

`scripts/benchmark_filters.py` isolates the temporal filters that run on every
hand/body landmark frame and composed device pose using deterministic synthetic
landmark tables, 3-vectors, quaternions and poses with monotonic timestamps.

```bash
cd desktop
python ../scripts/benchmark_filters.py --iterations 3000 --repeats 7
```

Six alternating paired runs against the previous commit on the same machine
(base and optimized checkouts interleaved and run order alternated,
`--iterations 5000 --repeats 7`, medians across the six runs) measured:

| Metric (median per call) | Before | After |
| --- | ---: | ---: |
| `AdaptiveQuaternionFilter.filter` | 18.355 µs | **8.659 µs** |
| `PoseSmoother.update` | 42.353 µs | **24.232 µs** |
| `LandmarkSmoother.filter` (hand, 21×2) | 33.593 µs | **27.313 µs** |
| `LandmarkSmoother.filter` (body, 33×2 weighted) | 51.762 µs | **42.189 µs** |
| `OneEuroFilter.filter` (scalar, unchanged) | 0.547 µs | 0.550 µs |
| `OneEuroVec3.filter` (unchanged) | 2.603 µs | 2.602 µs |

The paired median improvements were 54.3% (2.19×) for the adaptive quaternion
filter, 43.0% (1.76×) for pose smoothing, 20.3% (1.26×) for hand landmarks and
19.8% (1.25×) for weighted body landmarks; scalar and 3-vector One-Euro
timings stayed within run noise. `AdaptiveQuaternionFilter` normalizes once with
scalar float64 arithmetic, reuses a single NumPy dot reduction for the angle,
pending-glitch check and slerp sign/threshold, and inlines the slerp update
with the original near-identity branch and final normalization.
`LandmarkSmoother` iterates its live nested `OneEuroFilter` objects directly
instead of indexing NumPy arrays per coordinate, while reading and mutating
their public parameters/state so direct calls, resets and live tuning keep
working. `PoseSmoother.update` computes position velocity with scalar float64
components and world angular velocity with a scalar relative-quaternion
`to_rotvec` helper in the same operation order as
`to_rotvec(multiply(current, conjugate(previous)))`, while keeping the baseline
`pose.copy()` plus field assignment so malformed pose fields raise the same
way.

A deterministic parity harness compared baseline and optimized packages across
randomized and malformed scalar/vector/quaternion/landmark/pose sequences,
including non-finite and overflowing inputs, non-finite/duplicate/out-of-order/
long-gap timestamps, missing coordinates, invalid weights, extra columns,
antipodal and near-threshold rotations, reset and public nested-filter
mutation, and malformed pose fields. Every encoded float, array and filter
state field stayed byte-identical. New regression tests cover the adaptive
filter against a reference `angle_between`/`slerp` implementation, scalar
relative-rotvec parity with `mathutil`, live nested landmark filter mutations
and `PoseSmoother` malformed-pose validation.

## Fusion composition and phone estimator refinement

`scripts/benchmark_fusion.py` also drives the 250 Hz fusion worker tick plus
isolated phone update/pose, marker alignment, composer snapshot and composition
microbenchmarks. The same deterministic warmed synthetic board tracker, phone
samples, fixed clock and iteration settings are used for both checkouts.

```bash
cd desktop
python ../scripts/benchmark_fusion.py --iterations 1000 --repeats 5
```

Six alternating paired runs against the previous commit on the same machine
(base and optimized checkouts interleaved, medians across the six runs)
measured:

| Metric (median per call) | Before | After |
| --- | ---: | ---: |
| Fusion worker step (250 Hz) | 128.534 µs | **120.311 µs** |
| `PhonePoseEstimator.update` | 15.159 µs | **13.075 µs** |
| `PhonePoseEstimator.pose` | 5.072 µs | **4.764 µs** |
| `align_to_marker_orientation` | 10.492 µs | **10.245 µs** |
| `_snapshot_for_composer` | 19.018 µs | **18.724 µs** |
| `PoseComposer.update` | 12.848 µs | **10.906 µs** |
| `_finite_quaternion_components` | 1.496 µs | **1.276 µs** |
| `_quat_slerp_components` | 0.926 µs | **0.839 µs** |

The paired median reductions were 8.222 µs (-6.4%) for the worker step,
2.083 µs (-13.7%) for the phone update, 0.308 µs (-6.1%) for phone pose,
0.247 µs (-2.3%) for marker alignment, 0.294 µs (-1.5%) for the composer
snapshot, 1.942 µs (-15.1%) for composer update, 0.220 µs (-14.7%) for finite
quaternion normalization and 0.088 µs (-9.4%) for quaternion slerp.
`_finite_quaternion_components` reads fast float64 arrays through a single
`tolist()` while keeping the same NumPy dot reduction and scalar division;
`_quat_slerp_components` and `_quat_yaw_only_components` inline normalization
with identical operation order; `align_to_marker_orientation` inlines the
scalar multiply/normalize/yaw sequence and reuses its writable, non-aliased
internal state buffers while still returning a fresh rotation array.
`PhonePoseEstimator.update` replaces the `np.linalg.norm` dispatcher on body
angular velocity with the same `dot` reduction and square root, `_predict` and
`_build_pose` inline scalar normalization and construct poses positionally, and
`Pose.copy`/`PhoneSample.copy` inline their `copy(order="K")`/dtype conversion
paths with positional constructors and preserved field-validation order.
`SharedState._snapshot` constructs `TrackingSnapshot` and marker `Pose`
wrappers positionally and uses a finite-float timestamp fast path, while the
composer skips local-offset helper calls when no offset is configured.

A deterministic parity harness compared baseline and optimized packages across
randomized/malformed finite-quaternion, slerp, estimator alignment/update and
composer frame scenarios (including shared marker IDs and reused tracker marker
arrays), plus `Pose`/`PhoneSample` layout, isolation and malformed-field copy
order. Every encoded float, array and estimator/composer state field stayed
byte-identical. New regression tests cover alias-safe estimator buffer reuse,
preserved output isolation and copy validation order.

## Gamepad polling and input mapping

`scripts/benchmark_gamepad.py` measures the 250 Hz gamepad poll loop with a
deterministic fake pygame joystick pair, isolating controller reads, semantic
mapping and state publication from real hardware, SDL and scheduler wake-up
jitter.

```bash
cd desktop
python ../scripts/benchmark_gamepad.py --iterations 5000 --repeats 7
```

Six alternating paired runs against the previous commit on the same machine
(base and optimized checkouts interleaved, medians across the six runs)
measured:

| Metric (median per call) | Before | After |
| --- | ---: | ---: |
| Left-pad read (`_read_pad`) | 19.188 µs | **12.137 µs** |
| Right-pad read (`_read_pad`) | 16.995 µs | **10.754 µs** |
| Both pads read | 35.689 µs | **23.175 µs** |
| `map_gamepad` | 7.892 µs | **5.462 µs** |
| Two-pad poll and publish cycle | 38.841 µs | **26.352 µs** |
| `SharedState.set_gamepads` | 1.452 µs | 1.457 µs |

The paired median reductions were 7.051 µs (-36.7%) for the left-pad read,
6.241 µs (-36.7%) for the right-pad read, 12.514 µs (-35.1%) for both pads,
2.430 µs (-30.8%) for `map_gamepad` and 12.490 µs (-32.2%) for the complete
poll-and-publish cycle; publication timing stayed within noise. At 250 Hz the
measured two-pad read-and-publish cycle accounts for about 6.6 ms of Python
work per second of runtime. `map_gamepad` reuses module-level button metadata,
applies the
deadzone to finite pre-validated floats with the same arithmetic order and
constructs controller inputs positionally. `_read_pad` resolves
`CONTROLLER_AXIS_*`/`CONTROLLER_BUTTON_*` dynamically from the active pygame
namespace on every poll using shared binding tables instead of creating
closures and binding tuples each call.

A deterministic parity harness compared baseline and optimized packages across
dynamic, missing and `None` pygame constants, failing joystick calls, malformed
and non-finite/overflow values, negative zero, all button bindings and invalid
controller cases. Every encoded `ControllerInput` field and button mask (and
error result) stayed byte-identical. New regression tests cover deadzone and
button-map parity against the public helpers plus per-field `_read_pad`
fallbacks.

## Desktop status refresh and formatting

`scripts/benchmark_ui_status.py` drives a real offscreen `MainWindow` with a
deterministic rich telemetry snapshot so the 4 Hz status refresh, individual
page update methods, changing-token ring and pure formatting/smoothness helpers
can be compared on the same machine without a camera, sockets or scheduler
jitter.

```bash
cd desktop
QT_QPA_PLATFORM=offscreen python ../scripts/benchmark_ui_status.py \
  --iterations 1000 --repeats 7
```

Six alternating paired runs against the previous commit on the same machine
(base and optimized checkouts interleaved, medians across the six runs)
measured:

| Metric (median per call) | Before | After |
| --- | ---: | ---: |
| Full three-page `_refresh()` | 90.493 µs | **56.968 µs** |
| Changing-snapshot `_refresh()` | 106.773 µs | **74.901 µs** |
| Home page update | 3.278 µs | **2.633 µs** |
| Phone page update | 13.177 µs | **5.324 µs** |
| Diagnostics page update | 35.968 µs | **30.194 µs** |
| Diagnostics changing update | 49.535 µs | **46.151 µs** |
| `motion_tuning` | 3.210 µs | **0.851 µs** |
| `smoothness_from_params` | 2.702 µs | **0.628 µs** |
| `smoothness_params` | 0.986 µs | **0.210 µs** |
| `camera_summary` | 2.232 µs | **2.010 µs** |

The paired median reductions were 33.525 µs (-37.0%) for the full refresh,
31.872 µs (-29.8%) for changing snapshots, 7.853 µs (-59.6%) for the Phone
page, 5.774 µs (-16.1%) for Diagnostics and 2.074 µs (-76.8%) for
`smoothness_from_params`. `CachedLabel`/`CachedButton` keep text and explicit
enabled state in Python while tracking direct `setText`/`setEnabled`/
`setDisabled` calls; `StatusPill` caches its normalized tone property; exact
bounded caches for `finite_float`/`finite_int` formatting, `SliderField`
values, smoothness parameters/anchors/results and reused phone-summary
connection checks remove repeated Qt getters and formatter/loop work. Every
displayed string, tone, malformed/non-finite fallback, phone-freshness decision
and hidden-page refresh rule stays unchanged. New regression tests cover exact
format helper output (including signed zero, overflow and malformed types),
cached widget and `StatusPill` synchronization, `SliderField` updates, phone
summary reuse and cached smoothness results against the reference formula.

## Settings dialog startup and first visit

`scripts/benchmark_settings_ui.py` constructs a real offscreen
`SettingsDialog` with a deterministic camera-mode probe (no hardware access)
and measures construction, open+show+processEvents and the first visit to every
section, plus the widget count visible in the dialog tree. Timing excludes
module import, includes one warm-up dialog and uses medians of repeated
samples per run.

```bash
cd desktop
QT_QPA_PLATFORM=offscreen python ../scripts/benchmark_settings_ui.py \
  --repeats 5
```

Six alternating paired runs against the previous commit on the same machine
(base and optimized checkouts interleaved, medians across the six runs)
measured:

| Metric | Before | After |
| --- | ---: | ---: |
| Construct (`default`) | 286.451 ms | **38.316 ms** |
| Construct (`phone` initial section) | 287.925 ms | **54.647 ms** |
| Construct (`tracking` initial section) | 285.971 ms | **65.616 ms** |
| Open + show (`default`) | 304.225 ms | **68.160 ms** |
| Open + show (`phone` initial section) | 305.772 ms | **93.950 ms** |
| Open + show (`tracking` initial section) | 305.922 ms | **112.727 ms** |
| Open and visit every section once | 391.758 ms | **289.930 ms** |
| Widgets at open (`default` / `phone` / `tracking`) | 1082 / 1082 / 1082 | **377 / 535 / 656** |

The paired median reductions were 248.136 ms (-86.6%) for default
construction and 236.065 ms (-77.6%) for default open+show. The Camera, Driver
and OpenXR pages stay eager so integration labels and setup actions are
immediately discoverable; Boards, Tracking, Phone, Lens & display, Gamepad and
Interface are created and loaded on first navigation, `field()`,
`_bindings`/`_advanced_sections` inspection or direct page-attribute access.
That deferred build now appears in measured first-visit navigation (for
example Boards 27.0→48.8 ms, Tracking 17.6→68.5 ms, Phone 13.0→44.1 ms), while
the total time to open and visit every section once still fell by 101.828 ms
(-26.0%). Lazy pages load from the opening config, preserve pending edits on
already-visited pages, sync presets/camera probes, follow the advanced
disclosure and normalize the initial comparison baseline through the same
widget precision so opening and closing unedited dialogs reports no false
unsaved changes. Regression tests cover lazy page materialization, edit
persistence across pages, reset on unvisited pages, advanced visibility and
widget/label/first-use API compatibility.

## Phone video streaming and JPEG encoding

`scripts/benchmark_video_stream.py` measures the desktop CPU work between a
capture source and a compressed phone frame without sockets or hardware:
RGB-to-JPEG encoding, mono/stereo composition, camera/screen source reads and
the source `read_encoded` paths at 720p and the default 2400x1080
side-by-side size. Deterministic synthetic frames stand in for capture
devices.

```bash
cd desktop
python ../scripts/benchmark_video_stream.py --iterations 3 --repeats 3
```

Six alternating paired runs against the previous commit on the same machine
(base and optimized checkouts interleaved, medians across the six runs)
measured:

| Metric (median per call) | Before | After |
| --- | ---: | ---: |
| `encode_jpeg` 1280x720 RGB | 8.025 ms | **3.796 ms** |
| `encode_jpeg` 2400x1080 RGB | 22.014 ms | **9.925 ms** |
| `compose_image` SBS 1200x1080 | 1.635 ms | 1.532 ms |
| Camera `read()` 1280x720 | 5.569 ms | **1.262 ms** |
| Camera SBS `read_encoded()` 1280x720 | 22.273 ms | **4.807 ms** |
| Screen `read()` 1920x1080 | 15.473 ms | **3.627 ms** |
| Screen mono `read_encoded()` 1920x1080 | 32.807 ms | **6.103 ms** |
| Screen SBS `read_encoded()` 1200x1080 | 55.303 ms | **32.479 ms** |
| Test-pattern SBS `read_encoded()` 1200x1080 | 25.236 ms | **13.679 ms** |

The paired median reductions were 4.229 ms (-52.7%) for 720p encoding,
12.089 ms (-54.9%) for 2400x1080 encoding, 4.307 ms (-77.3%) for camera reads,
17.466 ms (-78.4%) for camera SBS encoding, 11.846 ms (-76.6%) for screen
reads, 26.704 ms (-81.4%) for screen mono encoding, 22.824 ms (-41.3%) for
screen SBS encoding and 11.557 ms (-45.8%) for test-pattern SBS encoding;
`compose_image` stayed within noise.

`encode_jpeg` performs the RGB-to-BGR conversion with OpenCV `cvtColor`
instead of a strided NumPy channel swap. `CameraSource.read_encoded` and
`ScreenSource.read_encoded` take direct BGR/BGRA fast paths when the captured
frame already matches the requested eye dimensions and no eye annotations are
needed: they convert channels once, duplicate the eye into the mono/SBS/
top-bottom layout in a contiguous buffer, clamp quality exactly like
`encode_jpeg`, and feed OpenCV directly without constructing PIL images.
Larger or smaller captures, annotations, KWin frames and missing OpenCV still
use the original Pillow composition/encoding path. `_fit` also skips a
redundant `convert("RGB")` for images already in RGB mode, preserving the
`ImageOps.pad` result pixel for pixel.

Regression tests verify byte-identical OpenCV JPEG output against the NumPy
channel-swap reference across sizes and qualities, quality clamping and
Pillow fallback without OpenCV for both fast paths, exact encoded parity with
the Pillow composition/encoding reference for camera and screen sources across
layouts/annotations/resizes, and RGB `_fit` pixel parity with `ImageOps.pad`.

## Built-in stereo game rendering

`scripts/benchmark_game_render.py` drives deterministic 60 FPS frames through
`StereoGameSource` across mono, side-by-side and top-bottom layouts at 720p,
640x360 and the default 1200x1080 per-eye size, including the full
`read_encoded` JPEG path. It measures rendering only, with a synthetic tick
clock and no sockets or display output.

```bash
cd desktop
python ../scripts/benchmark_game_render.py --iterations 3 --repeats 3
```

Six alternating paired runs against the previous commit on the same machine
(base and optimized checkouts interleaved, medians across the six runs)
measured:

| Metric (median per frame) | Before | After |
| --- | ---: | ---: |
| `read()` SBS 640x360 | 2.599 ms | **0.800 ms** |
| `read()` SBS 1280x720 | 5.523 ms | **2.950 ms** |
| `read()` SBS 1200x1080 | 7.564 ms | **5.126 ms** |
| `read()` top-bottom 1200x1080 | 7.436 ms | **5.035 ms** |
| `read()` mono 1200x1080 | 2.362 ms | **1.079 ms** |
| `read_encoded()` SBS 1200x1080 | 26.186 ms | **23.812 ms** |

The paired median reductions were 1.799 ms (-69.2%) at 640x360, 2.573 ms
(-46.6%) at 1280x720, 2.438 ms (-32.2%) for SBS 1200x1080, 2.401 ms (-32.3%)
for top-bottom 1200x1080, 1.283 ms (-54.3%) for mono 1200x1080 and 2.374 ms
(-9.1%) for encoded SBS 1200x1080. The game HUD reuses cached FreeType glyph
masks through Pillow's `draw_bitmap` blending instead of rerunning text
rasterisation for static labels and both eyes on every frame, pre-renders the
opaque static banner when its labels fit inside it (falling back to live
drawing on narrow frames), stores star/ring rows as Python floats (same
float64 values) and calls `ImagingDraw` primitives with packed inks directly.
A deterministic frame-hash parity harness across layouts, sizes,
steering/orientation inputs and frames matched the previous renderer exactly,
including the HUD fallback path; new regression tests verify cached-text
pixel parity for fractional positions, cache hits and unsupported fallback
cases, cache eviction, static HUD panel parity and stereo layout/eye
separation.

## Phone video composition and BGR encoding refinement

`scripts/benchmark_video_stream.py` again measures the deterministic phone
video capture/composition/JPEG path on synthetic frames without sockets or
hardware.

```bash
cd desktop
python ../scripts/benchmark_video_stream.py --iterations 3 --repeats 3
```

Six alternating paired runs against `893262f` on the same machine (base and
optimized checkouts interleaved, medians across the six runs) measured:

| Metric (median per call) | Before | After |
| --- | ---: | ---: |
| `encode_jpeg` 1280x720 RGB | 3.768 ms | **3.009 ms** |
| `encode_jpeg` 2400x1080 RGB | 9.239 ms | **8.302 ms** |
| Screen SBS `read_encoded()` 1200x1080 | 29.147 ms | **23.771 ms** |
| Test-pattern SBS `read_encoded()` 1200x1080 | 12.579 ms | **9.477 ms** |

The paired median reductions were 0.759 ms (-20.1%) for 720p JPEG encoding,
0.937 ms (-10.1%) for 2400x1080 JPEG encoding, 5.375 ms (-18.4%) for the
mismatched screen SBS capture path and 3.101 ms (-24.7%) for the animated
test-pattern SBS path; matched-size camera/screen paths and `compose_image`
stayed within run-to-run noise.

`_compose_bgr_frame` reproduces `compose_image`'s aspect-fit `BILINEAR`
resize, rounding and centered black padding while writing directly into a
contiguous BGR NumPy array, avoiding both the intermediate composed Pillow
image and the subsequent RGB-to-BGR conversion. `_encode_pil_frame` uses it
for unannotated RGB frames when OpenCV is available, and non-stereo
`VideoSource.read_encoded` sources now call `_encode_pil_frame` directly
instead of composing and re-encoding through `read_frame`. `encode_jpeg`
extracts BGR bytes from RGB Pillow images with `tobytes("raw", "BGR")` rather
than NumPy plus OpenCV channel conversion, and `_encode_bgr_jpeg` skips its
contiguous copy when the input array is already C-contiguous (including Pillow
raw byte views). `ScreenSource` decodes mismatched-size BGRA captures through
Pillow's `BGRX` raw mode without an extra channel-conversion array. Annotated
frames, unsupported layouts, non-RGB images, non-contiguous arrays and missing
OpenCV still use the original Pillow composition/encoding path.

New regression tests assert exact `_compose_bgr_frame` pixel equality with
`compose_image` in BGR channel order across mono/SBS/top-bottom layouts,
matched sizes and both vertical and horizontal letterbox padding. Additional
tests assert exact JPEG byte parity for mismatched camera and screen captures
across layouts, source/eye sizes, qualities and the no-OpenCV fallback.

## Setup guide and SteamVR discovery

`scripts/benchmark_setup_guide.py` measures setup-guide evaluation and
SteamVR integration discovery without touching the real user configuration or
Steam installation. It isolates `HOME`, `XDG_CONFIG_HOME`, app config/state
paths and SteamVR environment variables in temporary directories, comparing a
machine without SteamVR against a fixture with a library-folder VDF and a
SteamVR installation.

```bash
cd desktop
python ../scripts/benchmark_setup_guide.py --iterations 30 --repeats 7
```

Six alternating paired runs against `a39c4e5` on the same machine (base and
optimized checkouts interleaved, medians across the six runs) measured:

| Metric (median per call) | Before | After |
| --- | ---: | ---: |
| Full `evaluate_setup()` missing SteamVR | 1330.837 µs | **404.647 µs** |
| Full `evaluate_setup()` found SteamVR | 1237.333 µs | **496.169 µs** |
| Validation-only live `evaluate_setup()` | 276.526 µs | **98.974 µs** |
| Integration-only `evaluate_setup()` missing | 1065.323 µs | **291.821 µs** |
| Integration-only `evaluate_setup()` found | 957.596 µs | **381.133 µs** |
| `integration.status()` missing SteamVR | 584.891 µs | **255.596 µs** |
| `integration.status()` found SteamVR | 540.927 µs | **342.377 µs** |
| `find_steamvr()` missing SteamVR | 436.803 µs | **96.178 µs** |
| `find_steamvr()` found SteamVR | 354.396 µs | **135.711 µs** |
| Live-only `evaluate_setup()` | 11.884 µs | 11.743 µs |

The median before/after reductions were 926.190 µs (-69.6%) for full missing
SteamVR, 741.164 µs (-59.9%) for full found SteamVR, 177.552 µs (-64.2%) for
live validation, 773.502 µs (-72.6%) for integration-only missing and
576.463 µs (-60.2%) for integration-only found, 329.295 µs (-56.3%) and
198.549 µs (-36.7%) for `integration.status()`, 340.625 µs (-78.0%) and
218.685 µs (-61.7%) for `find_steamvr()`; the live-only checklist change
(0.141 µs, -1.2%) was within run-to-run noise.

`evaluate_setup` previously ran SteamVR discovery twice per full report: once
inside `integration.status` and again for the SteamVR-found checklist row.
`integration.status_and_steamvr` now shares a single discovery pass with
`evaluate_setup` while `status`/`find_steamvr` monkeypatch overrides keep
their previous behavior. `find_steamvr` and `_steam_library_roots` build and
check candidate paths with string operations instead of constructing many
short-lived `Path` objects, preserving candidate order, library/VDF ordering,
returned `Path` objects and symlink candidates. The validation probe
shallow-copies the nested config dataclasses rather than deep-copying the
whole config, relying on `validate_config` replacing (never mutating in
place) existing lists and dictionaries, so original config data stays
untouched and warning output is unchanged.

Regression tests verify one-pass discovery, fallback to the public
`status`/`find_steamvr` path when `status` is monkeypatched,
`status_and_steamvr` parity with `status`, SteamVR candidate order including
library VDF entries and symlinks, and validation-warning plus config-isolation
parity with `validate_config(copy.deepcopy(config))`.

## Configuration validation, serialization and loading

`scripts/benchmark_config.py` measures configuration validation, stdlib
`dataclasses.asdict`, saving and loading without touching the real user
configuration. It writes default, complex multi-entry offset/dictionary and
malformed fixtures inside a temporary directory, then times `validate_config`,
`dataclasses.asdict(AppConfig())`, `save_config`, and `load_config` for the
default, complex and malformed files.

```bash
cd desktop
python ../scripts/benchmark_config.py --iterations 50 --repeats 7
```

Six alternating paired runs against `a0e2d42` on the same machine, with both
checkouts pinned to one CPU core per run and medians across the six runs,
measured:

| Metric (median per call) | Before | After |
| --- | ---: | ---: |
| `validate_config()` | 62.680 µs | **53.791 µs** (-14.2%) |
| `dataclasses.asdict(AppConfig())` reference | 80.121 µs | 80.781 µs (+0.8%) |
| `save_config()` | 327.629 µs | **288.499 µs** (-11.9%) |
| `load_config()` default | 573.793 µs | **320.169 µs** (-44.2%) |
| `load_config()` complex offsets | 996.853 µs | **450.570 µs** (-54.8%) |
| `load_config()` malformed values | 591.020 µs | **330.520 µs** (-44.1%) |

The unchanged stdlib `dataclasses.asdict` reference stayed within noise,
confirming the paired comparison tracked the machine's CPU frequency state.
`_merge_dataclass` now caches per-dataclass field specs and coercion kinds
(scalars, scalar lists, `dict[str, list[float]]` and nested dataclasses) instead
of repeatedly calling `fields`, `is_dataclass`, `get_origin` and recursive
`_coerce_value`, while retaining the generic union/`Any`/arbitrary-annotation
fallback and exact warning text/order. Valid fields no longer build unused
warning paths, and `_clamp`, `_float_list` and `_vector_dict` keep identical
clamping and finite-vector normalization with faster common paths.
`save_config` uses a spec-driven payload builder that copies lists/dicts like
`dataclasses.asdict` and preserves exact indented JSON bytes and version
handling. Regression tests assert exact warnings/order and coercion results for
malformed fields, unknown-key removal on save, isolated list/vector results
across loads, exact saved UTF-8 bytes against `dataclasses.asdict`, generic
union/`Any` fallback behavior, and benchmark harness metrics.

## Camera calibration detection, solving and preview packaging

`scripts/benchmark_calibration.py` builds a deterministic tilted 9x6-inner-corner
chessboard on a 1280x720 frame plus a clean synthetic seven-view corner set. It
measures `detect_chessboard`, a full `calibrate_camera_views` solve and
`_detect_frame` packaging on a 1080p frame with a no-board detector stub (so the
last metric isolates grey conversion, copy and annotation overhead rather than
OpenCV detection). No camera or user configuration is touched.

```bash
cd desktop
python ../scripts/benchmark_calibration.py --iterations 2 --repeats 3
```

Six alternating paired runs against `a24c4e4` on the same machine, with both
checkouts pinned to one CPU core per run and medians across the six runs,
measured:

| Metric (median per call) | Before | After |
| --- | ---: | ---: |
| `detect_chessboard()` 1280x720 | 677.915 ms | **216.731 ms** (-68.0%, 3.13× faster) |
| `calibrate_camera_views()` clean seven-view solve | 16.910 ms | 16.954 ms (+0.3%, noise) |
| `_detect_frame()` 1080p no-board packaging | 2.950 ms | **2.046 ms** (-30.6%) |

The live wizard now keeps OpenCV's exhaustive multi-radius search but omits the
extra accuracy pass (`CALIB_CB_ACCURACY`) while aiming, and requests that pass
on the third stable detection that auto-captures a view. Regression tests check
the exact flag difference, shape parity and corner agreement within 1 px on a
synthetic board. Annotated preview packaging returns the input frame unchanged
when there is no board and no mirroring; Qt shares that owned buffer with a
retained NumPy owner instead of copying a second full-resolution image.

Multi-view solving also rejects one grossly inconsistent input view at a time
when more than three views exist and the worst reprojection error is at least
`max(2 px, 4 × median)`, then re-solves with the remaining views. The
tuple-compatible result records ignored indices in `rejected_indices` while
keeping one error per original input view. In the deterministic regression
scenario with one noisy view, the naive all-view solve produced RMS 3.87 px and
`fx = 508.3`, whereas the robust solve rejected that view and recovered
`fx ≈ 600` with RMS below 0.1 px. With exactly three views all views are kept.
The wizard also reports 3×3 zone coverage, distinct tilt directions and
close/far scale spread, and mentions ignored outlier views in its save summary.

## Limitations

- The synthetic camera results model perspective, finite exposure, rolling
  shutter, lens blur, vignetting, sensor noise/PRNU/flicker, quantisation and
  compression, but not every real ISP, autofocus or auto-exposure behavior; the
  phone H.264/HEVC clips supplement them with real encoded footage.
- The rasterizer still has the 0.3–0.7 px peripheral corner bias described
  above. It affects absolute board orientation most; jitter, detection,
  occlusion and reacquisition are measured with the same bias on both the board
  and the baseline.
- The baseline is a raw per-frame single-marker IPPE solve. The retired app also
  applied temporal smoothing and continuity gating, so the baseline here is
  noisier than a real application's published output and has no prediction.
- Accuracy scenarios place the camera at the 2 m design range. The in-app
  synthetic webcam uses a 2.6 m framing so MediaPipe can see the full body.
- Runtime numbers are from one desktop x86_64 machine. They are a headroom
  check, not a guarantee for every machine.
- Real webcam, phone, SteamVR, Monado and Windows behaviour still require manual
  hardware validation; see [`TESTING.md`](TESTING.md).
