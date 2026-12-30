# Changelog

All notable changes to OpenVR Cardboard are documented here. The project
follows semantic versioning for the desktop package and the release tags.

## [Unreleased]

### Fixed

- Android emulator E2E recording verification now samples several frame times
  when the predicted active-streaming timestamp falls on a black transition
  frame or beyond `screenrecord`'s compressed timeline, and fails explicitly
  instead of silently skipping the check when no frame can be extracted.
- CI now uses the Node 24 releases of `actions/checkout`, `actions/cache`,
  `actions/setup-python`, `actions/upload-artifact` and
  `actions/download-artifact`, removing the Node 20 deprecation warnings.
  Added `renovate.json` with branch automerge and PR fallback for failed or
  pending checks so dependency updates run through CI automatically.
- Linux OpenXR demo launchers (`openxr-simple-example` in the standalone
  archive and `openvrcardboard-demo` in the portable package/AppImage) now
  select the same Vulkan driver and OpenGL vendor as the Monado service,
  including NVIDIA PRIME offload and NVIDIA GLX on hybrid laptops. This avoids
  cross-GPU texture imports that produced
  `GL_INVALID_FRAMEBUFFER_OPERATION`, `FBO incomplete: depth attachment
  incomplete` and a blank demo window when the service shared textures from a
  different GPU vendor. The launchers also preload the bundled capture shim
  when present and set the standard capture defaults.

### Changed

- Board pose finishing now uses a single-refinement fast path when a valid
  continuity prior is available, tracking the best scored candidate directly
  instead of materialising and sorting all candidate tuples and recomputing
  unused post-refinement continuity angles. `_finalize` computes the quaternion
  incidence scalar directly and reuses the diagnostic error pass,
  `_quaternion_from_rvec` returns a normalized quaternion without a second
  normalization allocation, and the board tracker builds already-validated
  measurements through an internal trusted helper that preserves rotation
  normalization and raw-field aliasing. Six alternating paired runs of the new
  deterministic `scripts/benchmark_board_finish.py` (`--iterations 400
  --repeats 7`, pinned to one core per run, medians across the six runs)
  lowered 1280x720 three-board `_finish_detection` from 982.459 µs to
  885.841 µs (**-9.8%**), with all six pairs faster (-4.5% to -18.3%).
  Regression tests cover usable-prior branch selection with a single
  refinement and diagnostics parity, plus the trusted measurement builder's
  normalization and raw-field aliasing contract.
- Vector overlay recording for the preview now constructs recorded
  NamedTuple primitives directly, preserves the tuple/scalar `_color` fast
  paths, flattens four-point NumPy polylines in one conversion (including
  non-contiguous arrays, NumPy subclasses and signed zero), and places label
  blocks without rebuilding per-frame dedup sets or computing distances for
  retained slots. Marker overlay recording also uses cached float64 dtype
  checks, fast corner/outline paths that skip work for outlier-free frames,
  and a direct `SceneCv2` axis-triad recording path. Six alternating paired
  runs of the new deterministic `scripts/benchmark_overlay_recording.py`
  (`--iterations 500 --repeats 7`, pinned to one core per run, medians across
  the six runs) lowered 1280x720 three-board `BoardTracker.draw` recording
  from 297.675 µs to 270.123 µs (**-9.3%**), with all six pairs faster
  (-8.0% to -14.2%) and identical 52 recorded ops. Regression tests cover
  direct primitive construction, color normalization edge cases,
  non-contiguous/signed-zero/subclass polylines, non-finite `put_text`
  clamping, axis-triad fast-path parity and full scene draw recording parity.
- Live chessboard calibration detection now caps the symmetric pattern search
  at 640 px on the long side, maps the corners back and refines them with
  `cornerSubPix` on the full-resolution frame, falling back to full-resolution
  pattern detection and the classic detector when a small board is missed.
  Full-resolution captures (auto-capture and manual capture) search the original
  frame directly and use the same `cornerSubPix` refinement instead of OpenCV's
  much slower symmetric-detector accuracy pass, preserving sub-pixel corner
  accuracy. Six alternating paired runs of `scripts/benchmark_calibration.py`
  (`--iterations 3 --repeats 5`, pinned to one core per run, medians across the
  six runs) lowered 1280x720 live-preview detection from 217.220 ms to
  50.212 ms (**-76.9%**, 4.33× faster) and full-resolution capture detection
  from 602.106 ms to 247.019 ms (**-59.0%**, 2.44× faster), while clean
  multi-view solving stayed within noise (15.055 ms vs 16.023 ms, +6.4%).
  Regression tests cover the downscaled live search and full-resolution
  refinement, full-resolution fallback for small boards and removal of the
  accuracy-pass flag.
- The SteamVR/OpenXR integration dialog now opens without blocking the UI
  thread: initial integration status and XR application discovery run in
  daemon workers and apply through queued Qt signals, showing `Checking…` /
  `Scanning…` placeholders with action buttons disabled until results arrive.
  Manual refresh and scan actions remain synchronous and supersede pending
  worker results through generation tokens, and late worker emissions are safe
  after the dialog is destroyed. Status refreshes now call
  `integration.status_and_steamvr` once (with the existing fallback when
  `integration.status` is monkeypatched), eliminating the duplicate SteamVR
  discovery scan. Six alternating paired runs of the new deterministic
  `scripts/benchmark_integration_dialog.py` (`--iterations 20 --repeats 7`,
  pinned to one core per run, medians across the six runs) lowered dialog
  construction from 27.868 ms to 18.159 ms (**-34.8%**), time until XR
  applications and status are ready from 78.209 ms to 73.599 ms (-5.9%) and
  repeated status refresh from 1464.875 µs to 1153.546 µs (-21.3%).
  Regression tests cover non-blocking opening, synchronous manual actions
  superseding delayed workers, initial XR scan failure reporting, single
  SteamVR discovery per refresh and safe late emission after destruction.
- The Settings dialog now honors a direct `initial_section` entry point
  without first selecting and constructing the Camera page while applying the
  initial advanced-visibility state; unknown sections still fall back to
  Camera. Six alternating paired runs of `scripts/benchmark_settings_ui.py`
  (`--repeats 7`, pinned to one core per run, medians across the six runs)
  lowered Phone entry construction from 93.120 ms to 50.513 ms (**-45.8%**),
  open from 162.887 ms to 97.714 ms (-40.0%) and widgets created at open from
  446 to 235 (-47.3%), and Tracking entry construction from 116.128 ms to
  71.126 ms (-38.8%), open from 201.799 ms to 133.666 ms (-33.8%) and widgets
  from 567 to 356 (-37.2%). The default entry point and a full visit through
  every section stayed within noise (110.435 vs 110.870 ms and 602.300 vs
  603.041 ms). Regression tests cover direct entries building only the
  requested page and unknown-section fallback.
- Generic XR application discovery now traverses XDG application directories
  with `os.walk` and string paths instead of constructing a `Path` object for
  every unrelated desktop entry, while preserving sorted path precedence and
  Windows case-folded ordering. Six alternating paired runs of
  `scripts/benchmark_xr_discovery.py` (`--iterations 10 --repeats 5`, pinned to
  one core per run, medians across the six runs) lowered scanning the
  241-entry fixture from 14.823 ms to 7.761 ms (**-47.6%**, 1.91× faster).
  Regression tests cover sorted same-root desktop-ID shadowing precedence.
- The desktop main window now builds the Phone and Diagnostics pages on first
  use instead of eagerly constructing them at launch, applying pending busy,
  status and activity-log state when a page is materialized and preserving the
  existing page attributes, navigation and signal wiring. Six alternating
  paired runs of the new deterministic `scripts/benchmark_main_window.py`
  (`--repeats 7`, pinned to one core per run, medians across the six runs)
  lowered main-window construction from 80.557 ms to 17.112 ms (**-78.8%**),
  first show/open from 96.356 ms to 27.949 ms (-71.0%), widgets created at
  startup from 151 to 40 (-73.5%) and a full visit through every page
  (including construction, show and first visits) from 137.835 ms to
  119.205 ms (-13.5%); deferred first visits measured 28.054 ms for Phone and
  51.898 ms for Diagnostics. Regression tests cover lazy construction, cached
  status/busy/log replay, navigation and benchmark metrics.
- Generic XR application discovery now pre-filters XDG desktop entries before
  running the line parser, skipping the hundreds of unrelated entries installed
  on a typical desktop while preserving shadowing precedence, localized keys,
  comments, continuations and category matching. Six alternating paired runs
  of the new deterministic `scripts/benchmark_xr_discovery.py`
  (`--iterations 10 --repeats 3`, pinned to one core per run, medians across
  the six runs) lowered scanning a 241-entry fixture from 24.426 ms to
  14.806 ms (**-39.4%**), and opening the integration dialog on the test
  machine dropped from about 40.7 ms to 29.2 ms. Regression tests cover
  higher-priority non-XR shadowing, spaced/case-insensitive categories,
  continued keys and values, literal double backslashes and localized or
  commented category lines.
- Quick desktop CLI commands no longer import the runtime, UI or configuration
  modules eagerly. Historical `openvrcardboard.app` attributes remain available
  through lazy module lookup, and new subprocess tests assert that `--version`,
  `--help`, `--print-config`, `--save-config` and `--list-xr-apps --json` leave
  `openvrcardboard.runtime` unimported. Six alternating paired runs of the new
  `scripts/benchmark_startup.py` (isolated `HOME`/XDG paths, one fresh process
  per command) lowered median cold startup from 315.50 ms to 64.05 ms for
  `--version` (-79.7%), 316.19 ms to 64.09 ms for `--help` (-79.7%),
  315.17 ms to 89.11 ms for `--print-config` (-71.7%), 316.43 ms to 114.16 ms
  for `--save-config` (-63.9%) and 316.57 ms to 114.21 ms for
  `--list-xr-apps --json` (-63.9%).
- The documentation is now a concise public `README.md` with quickstart,
  features and screenshots, without the old `docs/` pages or `SECURITY.md`.
  Deterministic offscreen fixture screenshots under `screenshots/` are rendered
  by `scripts/generate_screenshots.py`, covered by `desktop/tests/test_screenshots.py`,
  and refreshed and committed by CI on `main` pushes after the quality job
  passes. The synthetic preview includes tracked marker boards, both hand
  skeletons and the body skeleton, and the diagnostics fixture reports hands
  and body as visible.
- Camera calibration is now more accurate, more informative and more
  responsive. Multi-view solves iteratively exclude a grossly inconsistent view
  (reprojection error above `max(2 px, 4 × median)`) while retaining at least
  three views, so one blurry or distorted capture cannot skew intrinsics; the
  historical 3-tuple return remains compatible and `per_view_errors` still has
  one entry per input view with the ignored indices exposed via
  `CalibrationResult.rejected_indices`. The wizard shows live 3×3 image-zone
  coverage, tilt-direction and close/far distance guidance, reports ignored
  outlier views in the saved-calibration summary, and uses the fast exhaustive
  chessboard search for live aiming while requesting OpenCV's accuracy pass for
  auto-captured and manually captured views. Manual Capture view now re-detects
  the displayed frame asynchronously with a visible busy state, safe failure
  feedback, reset/solve cancellation and a fallback for injected corner
  adapters, so stored manual views match auto-captured corner precision instead
  of reusing the fast preview coordinates. Annotated preview packaging no
  longer copies a full-resolution frame when no board is found or mirrors it,
  and shares an owned buffer with Qt instead of copying twice. Six alternating
  paired runs of the new deterministic `scripts/benchmark_calibration.py` on
  the same machine (`--iterations 2 --repeats 3`, pinned to one core per run,
  medians across the six runs) lowered 1280x720 chessboard detection from
  677.915 ms to 216.731 ms (**-68.0%, 3.13× faster**) and 1080p no-board preview
  packaging from 2.950 ms to 2.046 ms (**-30.6%**), while clean multi-view
  solving stayed within noise (16.910 ms vs 16.954 ms, +0.3%). Regression tests
  verify synthetic outlier rejection (naive all-view solve RMS 3.87 px / fx
  508.3 vs robust RMS < 0.1 px / fx ≈ 600), the three-view floor, fast/accurate
  detector flag and corner parity, coverage zones/tilt/scale, auto-capture and
  manual-capture accuracy modes, outlier reporting and preview copy/qimage
  lifetime behavior.
- The standalone `scripts/calibrate_camera.py` helper now uses the same
  chessboard detector and robust multi-view solver as the desktop wizard.
  Pressing SPACE re-detects the current frame with the accuracy pass before
  storing it, reports when the board moved during refinement, prints per-view
  error and ignored outlier indices, and stops automatically once the requested
  sample count is captured. Regression tests cover refined captures, the
  moved-board retry path and outlier reporting.
- The Settings dialog now builds every page on first use instead of eagerly
  constructing the Driver and OpenXR pages (and the Camera page on other entry
  points) while the dialog opens. Six alternating paired runs of
  `scripts/benchmark_settings_ui.py` (`--repeats 5`, pinned to one core per
  run, medians across the six runs) lowered median dialog open time from
  139.7 ms to 111.3 ms (**-20.3%**) for the default entry point, 196.7 ms to
  166.8 ms (-15.2%) for Phone and 233.6 ms to 201.2 ms (-13.9%) for Tracking,
  while widgets created at open fell from 377 to 288, 535 to 446 and 656 to
  567 respectively. Full first-visit work was unchanged within noise
  (611.7 ms vs 608.2 ms, -0.6%), as deferred page construction moved into the
  first visit of those sections. Regression tests assert that Driver and
  OpenXR stay unbuilt until selected and still render their integration copy.
- Desktop configuration loading, validation and saving now cache per-dataclass
  field specs and coercion kinds while preserving exact warnings/messages/order,
  clamping, malformed-field handling, unknown-key removal, copy isolation and
  saved JSON bytes. `_merge_dataclass` dispatches scalar/list/dict coercion
  through cached scalar helpers with a generic union/`Any` fallback and avoids
  constructing warning paths on valid fields; `_clamp`, `_float_list` and
  `_vector_dict` keep identical clamping/normalization while avoiding
  redundant conversion work, and `save_config` uses a spec-driven payload
  builder instead of `dataclasses.asdict` while keeping copy semantics and
  exact output bytes. Six alternating paired runs of the new deterministic
  `scripts/benchmark_config.py` (`--iterations 50 --repeats 7`, medians across
  the six runs) lowered default `load_config` from 573.793 µs to 320.169 µs
  (-44.2%), complex multi-entry `load_config` from 996.853 µs to 450.570 µs
  (-54.8%), malformed `load_config` from 591.020 µs to 330.520 µs (-44.1%),
  `validate_config` from 62.680 µs to 53.791 µs (-14.2%) and `save_config` from
  327.629 µs to 288.499 µs (-11.9%); the unchanged stdlib
  `dataclasses.asdict` reference stayed within noise (80.121 µs vs 80.781 µs,
  +0.8%). Regression tests cover exact coercion warnings/order, unknown-key
  removal, list/vector/dict isolation, exact saved JSON bytes, generic
  union/`Any` fallback and benchmark harness metrics.
- Desktop setup-guide evaluation now discovers SteamVR once per report and
  avoids pathlib-heavy discovery and validation work while preserving
  identical checklist results, warnings and config isolation.
  `integration.status_and_steamvr` shares one discovery pass with
  `evaluate_setup` (falling back to the public `status`/`find_steamvr` calls
  when status is monkeypatched), `find_steamvr` and `_steam_library_roots` use
  string path operations while preserving candidate/library/VDF order,
  returned `Path` objects and symlink candidates, and the validation probe
  shallow-copies the config dataclass tree instead of `copy.deepcopy` while
  leaving the live config untouched. Six alternating paired runs of the new
  deterministic `scripts/benchmark_setup_guide.py` (`--iterations 30
  --repeats 7`, medians across the six runs) lowered a full setup report with
  missing SteamVR from 1330.837 µs to 404.647 µs (-69.6%) and with found
  SteamVR from 1237.333 µs to 496.169 µs (-59.9%), `integration.status` from
  584.891 µs to 255.596 µs (-56.3%, missing) and 540.927 µs to 342.377 µs
  (-36.7%, found), `find_steamvr` from 436.803 µs to 96.178 µs (-78.0%,
  missing) and 354.396 µs to 135.711 µs (-61.7%, found), and live validation
  from 276.526 µs to 98.974 µs (-64.2%), while the live-only checklist stayed
  within noise (11.884 µs vs 11.743 µs). Regression tests cover one-pass
  discovery, monkeypatched `status`/`find_steamvr` compatibility, discovery
  candidate/VDF/symlink order, `status_and_steamvr` parity and
  validation-warning/config-isolation parity.
- Desktop phone-video JPEG encoding now composes unannotated frames directly
  into a BGR NumPy buffer while preserving Pillow's exact resize, rounding and
  centered letterbox pixels. `_compose_bgr_frame` mirrors `compose_image`'s
  aspect-fit `BILINEAR` resize and black padding in one pass, avoiding the
  intermediate composed Pillow image and the later RGB-to-BGR conversion;
  `encode_jpeg` extracts BGR bytes directly from RGB Pillow images with
  `tobytes("raw", "BGR")`, and `_encode_bgr_jpeg` skips its redundant copy for
  already contiguous arrays. `ScreenSource` builds mismatched-size captures
  through Pillow's `BGRX` raw decoder instead of a separate NumPy/cv2 channel
  pass, and non-stereo `VideoSource.read_encoded` sources (including the test
  pattern) use `_encode_pil_frame` directly. Annotated frames, unsupported
  layouts, non-RGB images and systems without OpenCV keep the original Pillow
  path. Six alternating paired runs of `scripts/benchmark_video_stream.py` on
  the same machine (`--iterations 3 --repeats 3`, medians across the runs)
  lowered screen SBS `read_encoded()` (1920x1080 to 1200x1080) from 29.147 ms
  to 23.771 ms (-18.4%), test-pattern SBS `read_encoded()` from 12.579 ms to
  9.477 ms (-24.7%), `encode_jpeg` 1280x720 RGB from 3.768 ms to 3.009 ms
  (-20.1%) and `encode_jpeg` 2400x1080 RGB from 9.239 ms to 8.302 ms (-10.1%).
  Regression tests verify `_compose_bgr_frame` BGR pixel equality with
  `compose_image` (including vertical/horizontal padding), plus exact JPEG
  byte parity for mismatched camera/screen captures across layouts, sizes,
  qualities and the no-OpenCV fallback.
- Fusion worker and phone pose hot paths now avoid redundant validation,
  allocations and prediction passes while preserving every output bit and
  isolation guarantee. `PhonePoseEstimator.pose` fuses interpolation,
  normalization and pose construction on the common float64 path while
  retaining both historical normalization passes; `PhonePoseEstimator.update`
  fuses quaternion validation/screen conversion, caches normalized screen
  conjugates and uses a prevalidated gyroscope fast path; `SharedState`'s
  per-composer tracker predictions reuse a private scratch covariance and avoid
  per-call native-engine config/class churn while public `predict_to` still
  returns isolated fresh arrays; and `PoseComposer` holds only private
  position/rotation copies for its lost-fallback cache (`_invalid_copy` still
  creates fresh zeroed velocity arrays). `Pose.copy` uses one combined dtype
  check for its layout-preserving `copy(order="K")` path. Six alternating
  paired runs of `scripts/benchmark_fusion.py` on the same machine
  (`--iterations 1200 --repeats 3`, medians across the runs) lowered the 250 Hz
  fusion worker step from 127.923 µs to 114.556 µs (-10.4%),
  `PhonePoseEstimator.update` from 14.467 µs to 11.392 µs (-21.3%),
  `PhonePoseEstimator.pose` from 5.158 µs to 3.300 µs (-36.0%),
  `align_to_marker_orientation` from 11.230 µs to 10.310 µs (-8.2%),
  `_snapshot_for_composer` from 20.174 µs to 18.380 µs (-8.9%),
  `PoseComposer.update` from 11.927 µs to 9.515 µs (-20.2%),
  `_finite_quaternion_components` from 1.421 µs to 1.129 µs (-20.6%) and
  `_quat_slerp_components` from 0.893 µs to 0.838 µs (-6.1%). Regression tests
  cover screen-conversion/body-omega parity across malformed/strided/dtype
  inputs, fused `pose()` parity with the historical path (stale, zero-horizon,
  moving and fallback cases), internal `pose_at` prediction parity with public
  `predict_to` isolation, and held/invalid pose copy isolation.
- Desktop built-in stereo game rendering now avoids repeated text
  rasterisation and per-primitive Pillow wrapper overhead while preserving
  every rendered pixel. The HUD caches rasterised FreeType glyph masks in a
  bounded `OrderedDict` (128 entries) and reuses them across frames and both
  eyes through `draw_bitmap` with identical ink blending; unsupported
  fonts/modes and multiline text fall back to `draw.text`. When the static
  banner labels fit inside the opaque HUD bar, the rectangle and two static
  labels are pre-rendered once and pasted, with narrow frames falling back to
  the live primitives so clipping stays identical. Star and ring rows are
  stored as Python floats (the same float64 values) and ellipses, lines and
  rectangles call `ImagingDraw` with packed inks directly. Six alternating
  paired runs of the new deterministic `scripts/benchmark_game_render.py` on
  the same machine (`--iterations 3 --repeats 3`, medians across the six runs)
  lowered SBS 640x360 rendering from 2.599 ms to 0.800 ms (-69.2%), SBS
  1280x720 from 5.523 ms to 2.950 ms (-46.6%), SBS 1200x1080 from 7.564 ms to
  5.126 ms (-32.2%), top-bottom 1200x1080 from 7.436 ms to 5.035 ms (-32.3%),
  mono 1200x1080 from 2.362 ms to 1.079 ms (-54.3%) and encoded SBS 1200x1080
  from 26.186 ms to 23.812 ms (-9.1%). A deterministic frame-hash parity
  harness across layouts, sizes, steering/orientation inputs and frames
  matched the previous renderer exactly, and new regression tests cover
  cached-text pixel parity (including fractional positions, cache hits and
  fallbacks), cache eviction, static HUD panel parity and stereo layout/eye
  separation.
- Desktop phone-video streaming hot paths now avoid full-frame channel
  reorders and Pillow round trips for common webcam and screen captures while
  keeping JPEG bytes identical. `encode_jpeg` converts RGB to BGR with OpenCV
  `cvtColor` (falling back to the NumPy channel swap), `CameraSource` and
  `ScreenSource` add direct BGR/BGRA `read_encoded` paths that clamp JPEG
  quality exactly like `encode_jpeg` and duplicate matched-size eyes into the
  requested layout without a PIL round trip, and `_fit` skips a redundant RGB
  conversion. Six alternating paired runs of the new deterministic
  `scripts/benchmark_video_stream.py` on the same machine (`--iterations 3
  --repeats 3`, medians across the six runs) lowered 720p RGB JPEG encoding
  from 8.025 ms to 3.796 ms (-52.7%), 2400x1080 RGB encoding from 22.014 ms to
  9.925 ms (-54.9%), camera `read()` from 5.569 ms to 1.262 ms (-77.3%),
  camera SBS `read_encoded()` from 22.273 ms to 4.807 ms (-78.4%), screen
  `read()` from 15.473 ms to 3.627 ms (-76.6%), screen mono `read_encoded()`
  from 32.807 ms to 6.103 ms (-81.4%), screen SBS `read_encoded()` from
  55.303 ms to 32.479 ms (-41.3%) and animated test-pattern SBS
  `read_encoded()` from 25.236 ms to 13.679 ms (-45.8%). New regression tests
  cover byte-exact OpenCV encoding against the NumPy channel-swap reference,
  quality clamping/fallback without OpenCV for both source fast paths, camera
  and screen encoded parity with the Pillow composition/encoding reference,
  and RGB `_fit` pixel parity with `ImageOps.pad`.
- Settings dialog pages are now built and loaded on first use instead of
  constructing all nine pages eagerly, cutting the time to open the dialog by
  about three quarters while keeping the complete section, binding and reset
  API. Page scroll scaffolds, navigation, footer, advanced disclosure and the
  Camera/Driver/OpenXR pages (kept eager for immediate label discovery and
  setup actions) are available immediately; Boards, Tracking, Phone, Lens &
  display, Gamepad and Interface materialize on navigation, `field()`,
  `_bindings`, `_advanced_sections` or direct page-attribute access. Lazy pages
  load from the opening configuration (or defaults after Reset), apply the
  current advanced visibility, sync presets/camera probes and normalize their
  initial baseline through the same widget precision so unedited pages do not
  report false unsaved changes. Six alternating paired runs of the new
  deterministic `scripts/benchmark_settings_ui.py` on the same machine
  (`--repeats 5`, medians across the six runs) lowered default dialog
  construction from 286.451 ms to 38.316 ms (-86.6%), default open+show from
  304.225 ms to 68.160 ms (-77.6%), Phone open from 305.772 ms to 93.950 ms
  (-69.3%) and Tracking open from 305.922 ms to 112.727 ms (-63.2%), with
  widgets at open falling from 1082 to 377; opening and visiting every section
  once still fell from 391.758 ms to 289.930 ms (-26.0%). New regression tests
  cover lazy construction, edit persistence across section switches, initial
  baseline precision, reset plus advanced visibility for unvisited pages.
- Desktop UI status-refresh hot paths now avoid redundant Qt widget getters,
  repeated float formatting and repeated smoothness/anchor math while keeping
  every displayed string, tone, malformed/non-finite fallback, phone freshness
  decision, hidden-page refresh and widget API unchanged. `CachedLabel` and
  `CachedButton` track direct `setText`/`setEnabled`/`setDisabled` calls and
  `StatusPill` keeps its `tone` property in sync without Qt property-getter
  round trips; `set_text_if_changed`/`set_enabled_if_changed` still route real
  writes through the widget so monkeypatched widget-write tests keep working.
  Formatting adds bounded exact caches for `finite_float`/`finite_int`-based
  zero/one-decimal output with signed-zero, overflow and malformed-value
  parity; `SliderField` caches its integer value; tuning caches
  `smoothness_params` inputs and normalized `smoothness_from_params` results;
  and diagnostics/phone pages reuse the phone connection check and precomputed
  summaries. Six alternating paired runs of the new deterministic
  `scripts/benchmark_ui_status.py` on the same machine (`--iterations 1000
  --repeats 7`, medians across the six runs) lowered the full three-page
  refresh from 90.493 µs to 56.968 µs (-37.0%), changing-snapshot refresh from
  106.773 µs to 74.901 µs (-29.8%), Phone page refresh from 13.177 µs to
  5.324 µs (-59.6%), Diagnostics page refresh from 35.968 µs to 30.194 µs
  (-16.1%), motion tuning from 3.210 µs to 0.851 µs (-73.5%),
  `smoothness_from_params` from 2.702 µs to 0.628 µs (-76.8%) and
  `smoothness_params` from 0.986 µs to 0.210 µs (-78.6%). New regression
  tests cover exact formatted output and malformed values, cached widget and
  `StatusPill` synchronization, `SliderField` updates, phone-summary reuse and
  cached smoothness results against the reference formula.
- Gamepad polling and input mapping hot paths now avoid per-poll closures,
  temporary binding tuples/dicts and redundant float conversions while keeping
  outputs bit-exact. `map_gamepad` reuses module-level button metadata,
  applies the already-validated deadzone formula directly and constructs
  controller inputs positionally; `GamepadManager._read_pad` resolves pygame
  controller constants dynamically against shared binding tables and safely
  falls back per axis/button on missing constants or failing joystick calls.
  Six alternating paired runs of the new deterministic
  `scripts/benchmark_gamepad.py` on the same machine (`--iterations 5000
  --repeats 7`, medians across runs) lowered both-pad reads from 35.689 µs to
  23.175 µs (-35.1%), left-pad reads from 19.188 µs to 12.137 µs (-36.7%),
  right-pad reads from 16.995 µs to 10.754 µs (-36.7%), `map_gamepad` from
  7.892 µs to 5.462 µs (-30.8%) and the complete two-pad poll-and-publish
  cycle from 38.841 µs to 26.352 µs (-32.2%); state publication timing stayed
  at parity. A deterministic parity harness across dynamic/missing pygame
  constants, failing joystick calls, non-finite/overflow/malformed values,
  negative zero and all button bindings stayed byte-identical, with new
  regression tests for deadzone/button mapping parity and per-field read
  fallbacks.
- Fusion composition and phone estimator hot paths now avoid scalar helper
  dispatch, temporary allocations and redundant copies while preserving
  bit-exact outputs and isolation. `_finite_quaternion_components` reads
  float64 arrays with one `tolist()` while keeping the same NumPy dot
  reduction; `_quat_slerp_components` and `_quat_yaw_only_components` inline
  normalization; `align_to_marker_orientation` inlines scalar
  multiply/normalize/yaw math and reuses writable, non-aliased internal state
  buffers while returning fresh output arrays; `PhonePoseEstimator.update`
  computes the body-angular-velocity norm with the same NumPy dot reduction
  without the `np.linalg.norm` dispatcher; `_predict`/`_build_pose` inline
  scalar normalization and construct poses positionally. `Pose.copy` and
  `PhoneSample.copy` inline their dtype/layout-preserving `copy(order="K")`
  paths with positional constructors and preserved field-validation order;
  `SharedState._snapshot` builds snapshots and marker wrappers positionally with
  a finite-float timestamp fast path; and `PoseComposer` skips unconfigured
  offset helper calls. Six alternating paired runs of
  `scripts/benchmark_fusion.py` on the same machine (`--iterations 1000
  --repeats 5`, medians across runs) lowered the 250 Hz fusion worker step from
  128.534 µs to 120.311 µs (-6.4%), `PhonePoseEstimator.update` from
  15.159 µs to 13.075 µs (-13.7%), `PhonePoseEstimator.pose` from 5.072 µs to
  4.764 µs (-6.1%), `PoseComposer.update` from 12.848 µs to 10.906 µs
  (-15.1%), `_finite_quaternion_components` from 1.496 µs to 1.276 µs
  (-14.7%) and `_quat_slerp_components` from 0.926 µs to 0.839 µs (-9.4%),
  with 2.3% alignment and 1.5% snapshot reductions. A deterministic parity
  harness across randomized, malformed, strided, extreme and estimator/composer
  state scenarios stayed byte-identical, with new regression tests for
  alias-safe buffer reuse and copy validation order.
- Temporal filter and pose-smoothing hot paths now avoid redundant
  normalization, temporary quaternion arrays and NumPy indexing while keeping
  outputs bit-exact. `AdaptiveQuaternionFilter` normalizes each quaternion once
  with scalar float64 arithmetic, shares one NumPy dot reduction for the angle,
  pending-glitch check and slerp branch, and inlines the slerp step with the
  original near-identity threshold and final normalization; `LandmarkSmoother`
  drives its live nested `OneEuroFilter` objects directly while preserving
  weight, missing-coordinate, duplicate-timestamp, long-gap, reset and public
  filter mutation semantics; `PoseSmoother.update` derives angular velocity
  with a scalar relative-quaternion rotvec helper matching
  `to_rotvec(multiply(current, conjugate(previous)))` and scalar position
  velocity while keeping `pose.copy()` validation of malformed pose fields.
  Six alternating paired runs of the new deterministic
  `scripts/benchmark_filters.py` on the same machine (`--iterations 5000
  --repeats 7`, medians across runs) lowered `AdaptiveQuaternionFilter.filter`
  from 18.355 µs to 8.659 µs (2.19×, −54.3%), `PoseSmoother.update` from
  42.353 µs to 24.232 µs (1.76×, −43.0%), 21-landmark smoothing from 33.593 µs
  to 27.313 µs (1.26×, −20.3%) and 33-landmark weighted smoothing from
  51.762 µs to 42.189 µs (1.25×, −19.8%); unchanged scalar/vector One-Euro
  timings stayed within run noise. A deterministic parity harness covering
  randomized, malformed, overflow, non-finite, duplicate and long-gap
  timestamps, missing landmarks, weights, antipodal and near-threshold
  rotations, extra columns, reset/public filter mutation and malformed pose
  fields stayed byte-identical, with new regression tests for bit-exact
  adaptive filtering, relative rotvec parity, live nested filter mutations and
  `PoseSmoother` malformed-pose validation.
- Fusion and phone IMU hot paths now avoid temporary quaternion arrays,
  repeated scalar/NumPy normalization dispatch and redundant copies while
  keeping outputs bit-exact. `_finite_quaternion_components` uses the same
  NumPy dot reduction as `np.linalg.norm` with scalar checks/divisions,
  `_quat_slerp_components` adds a scalar near-identity branch fast path with
  exact fallback near the `0.9995` threshold, and `PhonePoseEstimator.update`
  inlines Android-to-play/screen conversion, relative quaternion product and
  conjugate screen-frame gyro rotation; redundant `_base_rotation` copies were
  removed where the source/result arrays are already freshly allocated.
  `SharedState._snapshot` skips copying raw marker detections when the live
  board tracker supplies predicted objects, and `ObjectPose.copy`/`pose_at`
  construct poses positionally. Six alternating paired runs of the new
  deterministic `scripts/benchmark_fusion.py` on the same machine lowered the
  250 Hz fusion worker step from 169.511 µs to 141.012 µs (paired median
  -28.499 µs, -16.8%), `PhonePoseEstimator.update` from 32.460 µs to
  16.761 µs (-48.4%, 1.94×), marker alignment from 17.976 µs to 11.657 µs
  (-35.1%), `_snapshot_for_composer` from 23.452 µs to 21.169 µs (-9.7%),
  `_finite_quaternion_components` from 3.737 µs to 1.685 µs (-54.9%) and
  `_quat_slerp_components` from 2.853 µs to 1.028 µs (-64.0%); unchanged
  phone-pose/composer metrics stayed within run noise. A deterministic
  end-to-end parity sweep across three tracker scenarios and six direct
  composer scenarios (including a marker ID shared by multiple devices)
  stayed byte-identical, and new regression tests cover strided/extreme
  quaternion normalization, near-threshold/antipodal/NaN slerp, screen
  rotation masks and malformed values, scalar phone conversion/body-omega
  vectors, bit-exact full estimator update state and isolated `ObjectPose`
  copies.
- Driver STATE and phone IMU packet hot paths now avoid per-field NumPy
  dispatch, temporary generators and redundant array copies while preserving
  exact wire bytes, validation, ordering and copy semantics. `build_state_packet`
  uses scalar float64 vector/quaternion helpers and emits tuples consumed by a
  `pack_state` fast path with a fused STATE prefix; `unpack_imu`/`parse_packet`
  share a payload decoder; `PhoneImuReceiver` validates scalar IMU tuples
  directly and uses stable backward insertion for reordered samples; and
  `Pose`/`PhoneSample` copies preserve exact ndarray dtype, shape, strides and
  isolation. Five alternating paired runs of the new deterministic
  `scripts/benchmark_io_links.py` lowered driver STATE construction from
  57.844 µs to 15.185 µs (3.81×, −73.7%), `pack_state` 4.635 → 3.458 µs,
  IMU `parse_packet` 2.524 → 1.668 µs, `unpack_imu` 1.823 → 1.296 µs and
  `handle_datagram` 25.544 → 12.996 µs (1.97×); frame/pose copies stayed within
  run-to-run noise. A deterministic parity harness covering packet bytes,
  auth/bytes-like inputs, malformed and non-finite fields, equal-timestamp
  reordering, clock candidates and Fortran-order/non-contiguous copies stayed
  byte-identical, with new regression tests for the scalar fast paths,
  near-threshold quaternions, malformed vectors and stable reorder behavior.
- Hand/body landmark pose geometry now uses scalar float64 vector and
  quaternion math and caches per-frame camera transforms and visibility
  decisions while preserving exact poses, controller inputs and malformed-input
  behavior. `mathutil` adds scalar helpers behind `from_axis_angle`,
  `from_matrix`, `normalize_axis`, `from_two_vectors`, `yaw_only`,
  `camera_optical_to_play` and a reusable camera-to-play transform;
  `pose_geometry` uses scalar palm/body geometry, precomputed camera transform
  reuse, cached visibility checks and scalar `hand_model_points`. Four
  interleaved paired runs of the new deterministic
  `scripts/benchmark_pose_tracking.py` on the same machine lowered one-body
  plus two-hands frame geometry from 1190.9 µs to 312.1 µs (3.82×, −73.8%),
  hand pose 217.0 → 52.0 µs (4.17×), body pose with estimated depth
  728.8 → 191.5 µs (3.81×), body depth 37.3 → 16.6 µs, `hand_inputs`
  15.6 → 5.0 µs, `hand_model_points` 62.5 → 18.4 µs and yaw
  50.8 → 5.3 µs. A deterministic parity harness comparing baseline and current
  math, pose geometry, hand model points, normalized/malformed/overflow
  landmarks and yaw edges stayed byte-identical for every encoded float and
  array field, with new regression tests for scalar matrix/vector/camera
  helpers, extra-column landmarks, non-finite visibility/joints and malformed
  yaw/visibility inputs.
- Marker/board tracking hot paths now avoid redundant per-frame copies,
  keyword dataclass dictionaries, repeated dict lookups and per-marker NumPy
  dispatch while preserving exact poses, filter state and decisions. Corner
  rows are validated/coerced in one batch with a per-marker fallback,
  `BoardPoseEstimator` keeps public input validation and corner copies while
  using an internal prevalidated path for sorted tracker corners, board marker
  caches fast-path canonical tuple keys, and `TrackedObject` defers the
  duplicate `_remember_output` copy until the immediate `pose_at()` call and
  skips covariance copies on the common TRACKING path. Seven interleaved paired
  runs on the same machine lowered `_finish_detection` from a 1.1195 ms median
  to 0.9165 ms at 720p (paired median delta -148.2 µs, -13.9%) and from
  1.1305 ms to 0.9734 ms at 1080p (paired median delta -142.3 µs, -13.2%);
  full `detect()` remained dominated by native ArUco detector noise. A
  deterministic 45-frame synthetic parity sweep (including noise, blank frames
  and state transitions) plus a 60-step direct tracking sequence remained
  byte-identical in every hex-encoded float and array field, with new
  regression tests for deferred observation output, public estimate copy
  isolation, validated-solve parity, cache normalization, non-finite corner
  rejection, malformed detection fallback and GPU input validation.
- Fusion hot-path math and publication now avoid NumPy dispatch, redundant
  array copies and temporary quaternion arrays while preserving bit-exact
  composed frames and public snapshot isolation. `PhonePoseEstimator`
  prediction, pose construction and marker-yaw alignment use scalar float64
  quaternion helpers with bit-identical results to
  `normalize`/`multiply`/`slerp`/`yaw_only`; `SharedState` adds internal
  ownership-aware `phone(copy=False)`, `set_phone_pose(copy=False)` and
  `_snapshot_for_composer()` paths (the composer skips the unused raw phone
  copy, shares the freshly published read-only phone pose and wraps tracker
  marker arrays in fresh per-call `Pose` objects), while public `phone()`,
  `snapshot()` and `copy()` keep full isolation. Five interleaved paired runs
  lowered the realistic `FusionWorker` step from 136.93 µs to 108.50 µs
  (~21% faster), with snapshot 35.32 → 29.47 µs, composer update 34.60 →
  32.20 µs, phone pose 20.53 → 13.03 µs, `set_phone_pose` 4.45 → 1.57 µs and
  `phone()` 3.46 → 0.88 µs. A randomized end-to-end parity sweep across three
  tracker scenarios plus six direct composer scenarios (including a marker ID
  shared by HMD and controllers) produced bit-identical frames and snapshots,
  and new regression tests cover bit-exact quaternion helpers, scalar
  estimator math, copy/ownership APIs, composer wrapper isolation and pipeline
  publication isolation.
- Driver-preview pose extrapolation now avoids NumPy dispatch and temporary
  quaternion arrays on the hot path. `_finite_vector` fast-paths finite 1-D
  float64 vectors with scalar checks while preserving reshaped views,
  zero-filled defaults and copied fallbacks for every other input, and
  `extrapolate_pose` computes extrapolated positions and world angular-velocity
  rotations with scalar float64 arithmetic in the same operation order as
  `normalize`, `multiply` and `from_rotvec`. Seven interleaved paired runs
  lowered `build_driver_previews` for three devices from 48.54 µs to 21.62 µs
  (~55% faster); nine paired end-to-end preview runs lowered the worker render
  median from 1.764 ms to 1.742 ms (~1.3% faster) while marker and label paths
  stayed at parity. A 600-case randomized extrapolation sweep including
  non-finite, zero, fallback dtype/list and degenerate-quaternion inputs, the
  recorded 55-op scene and the baked preview pixels remained byte-identical.
  New tests cover exact scalar parity, shared views, non-finite defaults,
  copied fallbacks and foreign input dtypes.
- Preview publication no longer allocates a full-resolution mirrored/copied
  raw frame on the common single-pass scaling path: the immutable camera frame
  is published directly (mirrored as a horizontal view) while the BGRA display
  surface is still built off-thread. Larger reductions, missing targets,
  missing OpenCV and overlay-bake failure keep contiguous full-frame copies
  with identical pixels, and the camera frame stays unmodified. Seven
  interleaved paired runs lowered the full preview worker render from 2.116 ms
  to 1.783 ms (~16% faster), with marker and label paths at parity. New tests
  cover direct mirrored/unmirrored output, exact fallback pixels, no-OpenCV
  mirrored fallback and camera immutability.
- Overlay recording and marker drawing now avoid hot-path allocations, Python
  wrappers and NumPy dispatch while preserving recorded primitives, rendered
  pixels and pose metadata. Overlay ops and `LabelLine` are NamedTuples,
  `OverlayStyle.px`, clipping and debug rounding avoid redundant wrappers,
  `text_size` uses plain FIFO eviction and proxy metadata, polyline conversion
  unrolls 2D corner quads, and marker drawing caches constants, passes 2D
  corner quads directly, normalizes raw poses with scalar helpers and sums
  float64 label centroids in row order with a NumPy fallback;
  `extrapolate_pose` builds the result `Pose` once and preserves `valid`,
  `orientation_only` and `source`. Seven interleaved paired runs on the same
  machine lowered marker annotation drawing from 303.9 µs to 235.9 µs (~22%
  faster) and the full preview worker render from 2.286 ms to 2.105 ms (~8%
  faster), while label placement stayed at parity (94.6 µs vs 93.9 µs).
  Recorded vector scenes remain byte-identical, and new regression tests cover
  NamedTuple semantics, 2D and odd-shaped polyline recording, quaternion
  fast-path parity across dtypes and non-finite inputs, centroid
  fast-path/fallback parity, text-size cache eviction and proxy sharing,
  explicit text margins and extrapolated pose metadata.
- Overlay recording and painting now skip per-frame allocations and repeated
  lookups while keeping recorded primitives and rendered pixels identical.
  Marker drawing returns the pinhole debug projection before allocating fallback
  buffers, uses a shared failure helper, caches scalar camera and board geometry
  tuples, partitions corner quads directly and reuses the legend layout cache
  key when recording legend ops. `SceneCv2` fast-paths NumPy polyline arrays,
  scalar point conversion and text recording, and `LabelLayout.place_block`
  avoids generator-based extent calculations. The native painter uses the
  pixel-identical `QLineF` single-line overload, caches font ascent with the
  font and unpacks four-point closed polylines directly. Six interleaved paired
  marker runs lowered annotation drawing from 347.5 µs to 316.0 µs (~9% faster),
  label placement from 108.5 µs to 101.6 µs (~6% faster), and the full preview
  worker render from 2.270 ms to 2.208 ms (~3% faster); an eight-pair focused
  painter probe lowered overlay repaint from 860.6 µs to 850.3 µs (~1% faster).
  Recorded vector scenes remain byte-identical and new tests cover `QLineF`
  pixel parity, mirrored closed thick polylines, NumPy polyline recording,
  outlier corner grouping, legend cache-key reuse and failed debug projection.
- Further overlay hot-path work keeps recorded geometry and rendered pixels
  intact while removing per-frame bookkeeping and Qt draw-call overhead. Marker
  drawing now inlines the common pinhole projection, uses scalar quaternion
  angles and rotation tuples, shares precomputed label text metrics between
  placement and recording, appends `TextOp` directly, and caches legend layout
  and recorded legend ops; `LabelLayout.place_block` defers switch-penalty and
  padded-rectangle allocation until the fallback search. The native painter
  batches consecutive same-colour plain lines into one `drawLines` call and
  groups consecutive thick polylines into one segment batch plus shared join
  discs. Seven paired runs of `scripts/benchmark_ui.py` lowered overlay repaint
  from 1.034 ms to 0.914 ms (~12% faster), preview worker vector bake from
  1.069 ms to 0.967 ms (~10% faster), and GUI vector paint from 1.468 ms to
  1.353 ms (~8% faster), while the pre-baked blit stayed at 0.368 ms. Seven
  interleaved marker-benchmark runs lowered annotation drawing with three
  boards and driver previews from 418 µs to 326 µs (~22% faster) and the full
  preview worker render from 2.371 ms to 2.325 ms (~2% faster). New tests
  cover line and thick-polyline batching against individual ops, legend cache
  reuse, the `put_text` recording fast path, precomputed label metrics, and
  pinhole debug projection against a NumPy reference.
- Preview overlay text now reuses per-thread cached `QStaticText` layouts
  positioned from cached font ascents, avoiding repeated glyph shaping on
  30 Hz repaints while preserving baseline `drawText` pixels for plain,
  mirrored, scaled and fractional-origin labels. `LabelLayout.place_block`
  evaluates the retained slot first and returns immediately when it is
  overlap-free, skipping ring-candidate generation and dedup for the common
  case. Seven paired runs lowered placing five mixed label blocks from 111 µs
  to 100 µs (~10% faster), marker annotation drawing with three boards and
  driver previews from 461 µs to 421 µs (~9% faster), and the full preview
  worker render from 2.532 ms to 2.355 ms (~7% faster). Randomized placement
  parity against the unpruned reference remained exact, and new tests compare
  cached text rendering against a baseline `drawText` reference and exercise
  concurrent worker-thread bakes.
- Further overlay hot-path optimizations preserve exact placement and recording
  output: label placement prunes provably non-improving candidates and overlap
  loops, early-exits on a free slot, scene recording fast-paths NumPy polyline
  points and exact RGB tuples, text measurement avoids per-hit key allocations,
  and marker drawing uses cached distortion flags with scalar raw-pose and
  device-axis projection math. Eight paired runs lowered placing five mixed
  label blocks from 193 µs to 121 µs (~37% faster), marker annotation drawing
  with three boards and driver previews from 588 µs to 477 µs (~19% faster),
  and the full preview worker render from 2.688 ms to 2.607 ms (~3% faster).
  Recorded vector scenes remained byte-identical, and randomized label parity
  plus pinhole/distorted projection regression tests were added.
- Overlay label placement now scans a precomputed ring-candidate table and
  uses allocation-free clamping, overlap rejection and switch checks while
  preserving identical slot decisions. A paired seven-run median of placing five
  two-line blocks fell from 235 µs to 168 µs (~28% faster), marker annotation
  drawing fell from 874 µs to 821 µs (~6% faster), and the full preview worker
  render stayed at parity while clamped edge-placement regression tests were
  added.
- The preview canvas now repaints only the letterbox bars around an opaque,
  pixel-aligned frame instead of filling the entire canvas before every blit,
  while translucent frames keep the full background fill under them. Seven
  paired runs of `scripts/benchmark_ui.py` lowered the canvas repaint median
  from 464 µs to 404 µs (~13% faster), the pre-baked GUI upload + paint path
  from 430 µs to 363 µs (~16% faster), and the no-overlay GUI upload + paint
  path from 458 µs to 378 µs (~17% faster). New tests verify that aspect-ratio
  changes clear both letterbox and pillarbox bars and that fully transparent
  frames still composite over the preview background.
- Preview refreshes now read the image, pre-downscaled display copy, overlay
  scene, timestamp and sequence atomically from one state lock, eliminating
  torn image/scene combinations and cutting preview lock traffic from three
  acquisitions to one.
- The desktop app stops the preview refresh timer and suppresses queued preview
  wake-ups while another page is selected or the window is hidden/minimized,
  then refreshes immediately when Preview becomes visible again. The tracking
  pipeline also skips preview overlay recording, mirroring and downscaling while
  Preview is hidden. Measured with `scripts/benchmark_ui.py`: 0 off-page timer
  ticks/s, 0 off-page queued wake-ups for 100 preview publications and preview
  work disabled off-page, down from about 30/s, 100 and always enabled.
- Native overlay rendering uses square line caps instead of round caps for
  antialiased strokes, avoiding Qt's slow wide round-cap raster path while
  keeping full line-end coverage and rounded joins. A representative overlay
  repaint improved from 2.66 ms to 2.10 ms (about 21%) with identical geometry
  and fill coverage in the native overlay tests.
- Background status polling now updates only the visible page on timer ticks;
  hidden pages catch up immediately when selected, the setup checklist
  refreshes only on the Preview page, and both poll timers pause while the
  window is hidden or minimized. `scripts/benchmark_ui.py` measures 0 hidden
  page status updates per phone-page tick (down from 2), 0 setup refreshes off
  Preview (down from 1), and inactive status/setup timers while hidden. Direct
  `_refresh()` still refreshes every page.
- The native overlay painter caches the last applied pen, brush and font
  identity to skip redundant Qt state changes between vector ops. A paired
  nine-run median overlay repaint improved from 1.980 ms to 1.915 ms (~3%) with
  byte-identical rendered output.
- Preview frames are now scaled off the GUI thread to the exact rectangle the
  Preview widget will paint, capped by `ui.preview_width` (default raised from
  560 to 1280 px), then drawn as a 1:1 blit instead of smooth-upscaling a
  560 px copy. On the default benchmark surface (1113×626), the pipeline
  display copy changed from 560×315 (not matching) to 1113×626 (exact match)
  and the five-run median preview paint time fell from 1.865 ms to 0.573 ms
  (~69% faster). Small source frames are still smooth-scaled by Qt rather than
  upscaled off-thread.
- Preview surfaces are published as BGRA (Qt's native `Format_RGB32` layout)
  with the NumPy buffer lifetime tied to the QImage, so uploading a frame no
  longer triggers a full BGR conversion on the GUI thread. The preview canvas
  paints its background directly and uses a pixel-aligned 1:1 blit when the
  surface matches the fitted rectangle. A paired seven-run median of combined
  GUI preview upload + paint fell from 995 µs to 421 µs (~58% faster; painted
  pixels remain identical), while off-thread preview rendering adds about
  0.15–0.25 ms per 30 Hz frame.
- The tracking preview worker now rasterises the native vector overlay scene
  directly into the BGRA display surface when it matches the Preview widget's
  exact paint rectangle, and the GUI blits that pre-composited frame without
  repainting the vectors. A paired seven-run median of GUI preview upload +
  paint with the representative 57-op scene fell from 2.462 ms to 0.429 ms
  (~83% faster, 5.7×), shifting the ~1.98 ms vector bake to the preview worker
  at 30 Hz. Rendered pixels remain byte-identical to GUI vector painting; the
  GUI path is preserved as the fallback when Qt, the scene, or the target
  rectangle does not match.
- Thick polylines now avoid Qt's slow wide anti-aliased polygon stroker by
  drawing flat-capped segments with round join discs and square end extensions;
  strokes up to one pixel keep the native polyline path. A paired seven-run
  median overlay repaint fell from 1.902 ms to 1.091 ms (~43% faster), the
  preview worker bake fell from 1.982 ms to 1.173 ms, and GUI vector paint fell
  from 2.462 ms to 1.636 ms, with join and cap geometry covered by regression
  tests.
- Preview display scaling now uses a single-pass `warpAffine` path for
  reductions up to 2×, combining mirroring, linear resampling and BGRA
  conversion with edge replication while matching the previous flip + resize +
  BGRA output within 1 LSB. Larger reductions keep the stepped `INTER_AREA`
  path for anti-aliasing. A seven-run median display-surface timing fell from
  796 µs to 644 µs unmirrored (~19% faster) and from 894 µs to 713 µs mirrored
  (~20% faster).
- The native overlay painter now caches the target origin and scale factors
  once per scene and maps vector coordinates inline, removing per-point helper
  calls, repeated `QRectF` accessors and enum lookups from the 30 Hz repaint
  path. Rendered output remains byte-identical for mirrored and unmirrored
  scenes. A paired seven-run median overlay repaint fell from 1.091 ms to
  0.997 ms (~9% faster), the worker bake fell from 1.173 ms to 1.062 ms, and
  GUI vector paint fell from 1.636 ms to 1.511 ms.

## [1.2.3] - 2026-12-28

### Fixed

- Hardened protocol decoding, configuration validation, calibration and state
  writes, and camera/phone setup against malformed or overflowing inputs.
- Fixed stale pairing tokens and race conditions in the driver link, phone
  receiver, rate limiter and OpenXR process cleanup. Integration config files
  are now replaced atomically and symlinks are preserved and backed up.
- Rejected horizontally overlapping board marker layouts and overflowing
  measurement quaternions instead of accepting invalid tracking data.
- Improved tracking stability for partial marker boards and coarse monotonic
  timestamps.

### Changed

- Reduced preview and phone-capture latency and hot-path overhead across
  fusion, filters, marker tracking, UI telemetry and adaptive prediction.
- Added live preview sliders for prediction strength and movement smoothness.
- Portable OpenXR runtime support now handles two tracked controllers and a
  generic XR launch path.

## [1.2.2] - 2026-11-22

### Fixed

- Desktop and Android phone cameras now share one resolution/FPS fallback
  ladder: 1080p120, 720p120, 1080p90, 720p90, 1080p60, 720p60, 1080p30,
  720p30, then the best mode the backend accepts. A manually configured
  target is tried first and the ladder resumes at the closest lower mode
  without raising the resolution or frame rate; if every listed mode fails,
  the backend's best available mode is kept.

### Added

- The Android phone-camera target is configurable from **Settings → Phone**
  and sent in `camera_welcome` instead of being fixed at 720p120.
- The camera ladder and fallback cases live in `protocol/camera_modes.txt`
  and `protocol/camera_mode_attempts.txt`, shared by the Python and Kotlin
  tests.

## [1.2.1] - 2026-11-21

### Added

- Android 17 local-network permission handling. The app declares and requests
  `ACCESS_LOCAL_NETWORK` before headset or camera streaming, shows a denial in
  the status panel, and resumes the pending start after approval. Android 17
  blocks LAN TCP and UDP for apps targeting API 37 until this permission is
  granted, which made Wi-Fi and USB-tethering connections time out.

### Fixed

- Camera mode prefers a fixed high-speed FPS range such as `[120, 120]` over a
  variable range such as `[30, 120]`. Some Camera2 HALs advertise the variable
  range but reject it with `ERROR_CAMERA_DEVICE`.
- A rejected constrained high-speed camera session now falls back once to a
  standard capture session at the best supported rate instead of reconnecting
  to the same failing mode every two seconds.
- The camera log now records the selected mode, FPS range and whether it is a
  high-speed session, making device-specific failures easier to diagnose.

### Verified

- An Android 17 phone: 1280×720 H.264 camera upload at
  120 FPS and 40 Mbps over Wi-Fi and USB tethering with zero dropped frames,
  plus a 720p30 fallback when the variable high-speed range was forced.
- The same phone streamed HEVC 2400×1080 at 90 FPS to the desktop with zero
  dropped frames while sending IMU samples and completing UDP clock sync over
  Wi-Fi and USB tethering, with and without a pairing token.

## [1.2.0] - 2026-11-21

### Added

- Android **Camera** mode: the phone uploads its rear camera as H.264 to the
  desktop's `/camera` WebSocket, targeting 1280×720 at up to 120 FPS with
  Camera2 constrained high-speed capture when available.
- Desktop phone-camera receiver and ffmpeg decoder with token authentication,
  keyframe recovery, replacement handling and drop statistics.
- Per-phone-camera chessboard calibration. The Android handshake reports the
  device and Camera2 camera ID; **Tools → Calibrate phone camera…** stores each
  lens under `phone:<device>:<camera_id>` in `camera.phone_calibration_file`
  (default `phone_calibrations.json`). A stored profile takes precedence over
  the reported FOV.
- `CameraRouter` uses fresh phone frames while they arrive and releases the
  local camera, reopening it on a background thread after
  `phone.camera_timeout_s`. Only the active camera is kept open.
- Separate quality controls for both directions: `phone.camera_bitrate_mbps`
  for the phone upload and `phone.bitrate_mbps` for the headset stream.
- The phone reports its approximate horizontal FOV so marker PnP and body
  tracking use the phone's intrinsics at the streamed resolution.
- Synthetic camera scene now loops cleanly over six seconds with more joint and
  board motion for tracking tests, plus a cached `SyntheticClip`.

### Changed

- USB tethering with internet sharing is documented as the recommended
  phone-to-desktop link for camera mode and 720p120.
- Camera-mode bitrate defaults to 40 Mbps, with 60–80 Mbps recommended on USB.
- Phone camera switching is no longer instantaneous: the local camera is
  released while the phone is active and reopened in the background on
  fallback, trading a short tracking gap for exclusive device access.
- Phone calibration entries are merged atomically, so calibrating one camera
  never overwrites another device's profile; corrupt stores are moved aside
  before a new entry is written.

### Fixed

- A replaced phone camera connection can no longer close the new decoder or
  clear the new session state.
- Camera streaming ignores duplicate disconnect callbacks, cancels stale
  WebSocket clients and avoids joining its own camera thread.
- The phone camera ffmpeg decoder now emits live frames instead of waiting for
  the input stream to close; the `nobuffer` probe flag silently discarded a
  piped H.264 stream.
- Camera mode validates the camera port before saving settings and clears a
  pending permission start when the mode changes.
- Phone camera decoder shutdown now kills ffmpeg before closing its input
  pipe, preventing a Windows deadlock when the writer is still blocked in a
  pipe write.
- Camera mode reports the selected Camera2 ID in its status line so the lens
  used for a calibration is unambiguous.

## [1.1.0] - 2026-11-19

### Added

- Five-marker 3x3 ArUco boards for the headset and both controllers, solved as
  rigid bodies with a predictive error-state Kalman filter.
- Phone IMU and clock-sync authentication using a fixed 16-byte trailer derived
  from `phone.token`; video WebSocket authentication uses the same token.
- Cross-language protocol golden vectors shared by the Python, C++ and Kotlin
  test suites.
- Signed Android release builds in CI, with signing keys supplied only through
  GitHub secrets.
- Coarse per-source rate limiting for the UDP driver and phone receivers.
- `uv.lock`, Ruff, mypy, pre-commit, a coverage floor and a `quality` CI job.
- Tag-driven GitHub Releases with Windows, Linux, Android, Python and driver
  assets, `SHA256SUMS` and a CycloneDX SBOM.
- `CHANGELOG.md`, `SECURITY.md`, `.editorconfig` and `.gitattributes`.

### Changed

- Camera negotiation now tries `1080p60`, `720p60`, `1080p30` and `720p30` in
  that order and never upscales.
- Runtime start, tracking start/stop and phone video toggling run off the Qt
  GUI thread, so the window stays responsive while the camera and MediaPipe
  initialise.
- The gamepad hotplug scan is rate-limited instead of reinitialising SDL on
  every poll when no pads are present.
- The pairing token is masked in the settings dialog unless explicitly shown.
- The package classifier is `Development Status :: 4 - Beta`, matching the
  project's vibe-coded disclaimer.
- Large modules were split: `ui/settings_dialog.py`, `config_validation.py`,
  `video_server.py`, `pose_geometry.py`, and test-only emulator tooling moved
  to `desktop/e2e/`.

### Fixed

- Malformed STATE input IDs no longer kill the driver-link receiver.
- Optional-dependency tests skip cleanly instead of failing when `cv2` or
  MediaPipe is missing.
- README and Android documentation now match the manifest's network and
  wake-lock permissions.
- Desktop startup smoke tests and packaged builds run against the locked
  dependency set.

## [1.0.0] - 2026-11-18

- First published board-tracking release: webcam marker/hand/body tracking,
  gamepad controllers, phone HMD streaming, native OpenVR driver, bundled
  Monado OpenXR runtime and portable Linux/Windows packages.

[1.2.0]: https://github.com/yeicor/openvr-cardboard/releases/tag/v1.2.0
[1.1.0]: https://github.com/yeicor/openvr-cardboard/releases/tag/v1.1.0
[1.0.0]: https://github.com/yeicor/openvr-cardboard/commit/d3bbdf0
