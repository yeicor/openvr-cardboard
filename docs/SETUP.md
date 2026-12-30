# Setup guide

This guide assumes a Linux or Windows PC with SteamVR and a webcam. The Android
phone app is optional; it needs a separate build step documented in
[`ANDROID.md`](ANDROID.md).

> The code and unit tests pass in this repository, but the full chain still
> needs validation on real hardware. Work through the checklist in order and
> keep the SteamVR log open when something does not appear.

## Portable packages

The CI-built Windows setup executable, Windows zip, Linux tar and AppImage
already contain the desktop application, every optional Python dependency, the
SteamVR driver and (on Linux) the pinned Monado OpenXR runtime. This avoids the
Python and CMake steps below.

- **Windows:** run `OpenVR-Cardboard-<version>-Setup.exe`. It installs under
  `Program Files\OpenVR Cardboard`, adds Start-menu and optional desktop
  shortcuts, and registers the SteamVR driver unless you clear the task.
  Uninstall through **Settings → Apps**; the bundled uninstaller removes the
  driver it registered.
- **Windows portable:** extract `openvrcardboard.zip`, run
  `openvrcardboard-install.exe`, then `openvrcardboard.exe`.
- **Linux portable:** extract `openvrcardboard.tar.gz`, run
  `./openvrcardboard-install`, then `./openvrcardboard`.
- **AppImage:** make it executable, run `./openvrcardboard-*.AppImage install`,
  then run the AppImage.

The portable installer auto-detects SteamVR, copies the bundled driver, backs
up any previous driver folder before replacing it, registers the bundled OpenXR
runtime and writes the Monado `remote` configuration. On Linux without SteamVR
it skips the driver and still registers OpenXR, which is sufficient for OpenXR
applications. Existing OpenXR/Monado files are backed up before being updated.
A driver folder at the destination that belongs to another application is left
untouched during a normal install; pass `--force` only after checking what is
there to back up and replace it.
`openvrcardboard-install status` shows the recorded and actual on-disk state,
including any foreign files left untouched.
`openvrcardboard-install uninstall` performs a full clean uninstall: it removes
the driver and generated files, restores the previous driver and OpenXR/Monado
configuration from backups, and deletes empty backup folders. If conflicting
files or backups remain it reports them; re-run with `--force` to replace those
conflicts after checking them. The desktop app exposes the same install, repair
and full clean uninstall actions under **Settings → Driver** (or **OpenXR**) **→
Open integration manager…**.

The installer only writes the SteamVR driver (and its backup under the
SteamVR directory), app-config files for integration state, the runtime
manifest and backups, and the user's OpenXR/Monado configuration. It does not
modify registry keys, environment variables or system-wide directories.

## Checklist

If you use a portable package, skip steps 1–3 and continue with the markers.

1. Build the native driver.
2. Install it under SteamVR's `drivers/` directory and restart SteamVR.
3. Install the desktop app in a Python virtual environment.
4. Print markers and mount them on the headset/controllers.
5. Calibrate the camera (recommended) and optionally build the Android app.
6. Start the desktop app and confirm the driver/phone status (approve the
   six-digit pairing code on both screens the first time a phone connects).
7. Start SteamVR and check that the virtual devices appear.

## 1. Prerequisites

| Component | Requirement |
| --- | --- |
| SteamVR | Installed and able to start |
| Python | 3.12 or newer (tested through 3.14) |
| Build tools | CMake 3.16+, a C++17 compiler, Ninja or Visual Studio 2022 (the same compiler builds the optional C tracking extension; without it the app uses the slower pure-Python fallback) |
| Webcam | 720p/60 or better; 1080p240 or 720p240 when the camera exposes it |
| Gamepads | Two Xbox-style pads for two-handed controller emulation |
| Phone | Android 8.0+, rotation-vector sensor, same Wi‑Fi/Ethernet or USB |
| ADB (optional) | Android SDK platform-tools on the PC for automatic USB discovery and `adb reverse` port forwarding |

Linux packages (Debian/Ubuntu names):

```bash
sudo apt install build-essential cmake ninja-build python3-venv python3-pip \
  libgl1 libgles2 libegl1 libegl-mesa0 libgl1-mesa-dri libglib2.0-0 \
  libvulkan-dev libvulkan1 mesa-vulkan-drivers libxkbcommon-x11-0 libxcb-cursor0 \
  libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 \
  libxcb-render-util0 libxcb-shape0 libxcb-xinerama0
```

Add your user to the `video` and `input` groups if the camera or gamepads are
not accessible, then log out and back in:

```bash
sudo usermod -aG video,input "$USER"
```

## 2. Build the driver

Linux/macOS:

```bash
cmake -S driver -B driver/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build driver/build -j4
ctest --test-dir driver/build --output-on-failure
```

Windows (PowerShell):

```powershell
cmake -S driver -B driver/build -G "Visual Studio 17 2022" -A x64
cmake --build driver/build --config Release
```

Output layout:

```text
driver/build/openvrcardboard/
├── driver.vrdrivermanifest
├── resources/
└── bin/
    ├── linux64/driver_openvrcardboard.so
    └── win64/driver_openvrcardboard.dll      (on Windows)
```

## 3. Install the driver into SteamVR

Use the helper:

```bash
python3 scripts/install_driver.py
# or choose the SteamVR root explicitly
python3 scripts/install_driver.py --steamvr "$HOME/.steam/steam/steamapps/common/SteamVR"
```

It looks in the usual Steam library locations, copies the assembled driver to
`<SteamVR>/drivers/openvrcardboard`, and moves any previous driver folder to
`<SteamVR>/.openvrcardboard-backups/` before replacing it. Add `--no-build` to reuse
an existing build and `--dry-run` to see paths without changing anything.

Manual install is just a folder copy:

| OS | Destination |
| --- | --- |
| Linux | `~/.steam/steam/steamapps/common/SteamVR/drivers/openvrcardboard` (or the `~/.local/share/Steam` equivalent) |
| Windows | `C:\Program Files (x86)\Steam\steamapps\common\SteamVR\drivers\openvrcardboard` |

The folder must contain `driver.vrdrivermanifest` directly. Restart SteamVR
after installing. The driver announces itself as `openvrcardboard`; no entry in
`steamvr.vrsettings` is required.

### Using a real headset

The default configuration creates a virtual HMD, which is what you want for a
phone-only headset. If you already have a real HMD and only want tracked
controllers/body trackers, disable **Create a virtual HMD** in
**Settings → Driver** (`driver.enable_virtual_hmd = false`) and set
`driver.tracker_count` to the number of generic trackers you need.

## 4. Install the desktop app

```bash
cd desktop
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[all]'
```

Windows:

```powershell
cd desktop
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -e ".[all]"
```

The install compiles the optional `openvrcardboard._native` C extension that
batches the EKF, projection and PnP scoring hot paths behind minimal Python
calls. If no C compiler is available, installation still succeeds and the app
uses the pure-Python/OpenCV fallback automatically.

The desktop window has three tabs: **Preview** (the live camera view with any
warnings or errors overlaid as compact rows with one-click solutions),
**Phone** (pairing, paired-phone management and video) and **Diagnostics**
(live status and logs). Start/Stop tracking and Settings sit in the top bar;
**More** contains save configuration, About OpenVR Cardboard and Quit. Settings
leads with Camera, Tracking and Phone, with the remaining sections under
**Advanced tuning**; calibration, board printing and the SteamVR/OpenXR
integration manager live in their related Settings pages.

On Linux/Windows it also attempts to build the optional
`openvrcardboard._cuda` extension from `desktop/openvrcardboard/_cuda.cu` with
`nvcc` when a CUDA toolkit and `libavcodec`/`libavutil` development files
(`pkg-config` for `libavcodec libavutil`) are available. That extension provides
the NVDEC phone-camera decoder and the single fused preprocessing kernel
(gray, area detection gray, preview BGR, MediaPipe RGB and brightness). If any
build prerequisite is missing, the extension is skipped with a warning and the
app uses the ffmpeg decoder; no feature is lost. To build it explicitly or make
a missing toolchain fatal:

```bash
cd desktop
OPENVRCARDBOARD_REQUIRE_CUDA=1 uv run --with setuptools \
  python setup.py build_ext --inplace --force
# optional overrides:
# OPENVRCARDBOARD_NVCC=/path/to/nvcc OPENVRCARDBOARD_CUDA_ARCH=sm_86
```

The default build targets `sm_75` with a `compute_75` PTX fallback, so it runs
on GTX 10-series and newer GPUs. At runtime,
`OPENVRCARDBOARD_DISABLE_CUDA=1` or `OPENVRCARDBOARD_DISABLE_GPU=1` forces the
ffmpeg CPU decoder, and `openvrcardboard --self-test` / the diagnostics UI report
whether the CUDA extension and GPU pipeline are active.

The extras are:

| Extra | Packages | Needed for |
| --- | --- | --- |
| `ui` | PySide6 6.10+ | Desktop window (headless works without it) |
| `tracking` | opencv-contrib-python 5, mediapipe 1.2+ Tasks | Boards, hands, body |
| `gamepad` | pygame-ce | Xbox controller input |
| `screen` | mss, jeepney | Capturing a desktop monitor for phone video (jeepney enables native KWin `ScreenShot2` capture on KDE Wayland) |
| `video` | imageio-ffmpeg | Static ffmpeg with NVENC and libx264 encoding |
| `all` | everything above | Normal desktop install |

The desktop app requires OpenCV 4.7 or newer at runtime for
`cv2.aruco.ArucoDetector`; the declared dependency is OpenCV 5 contrib, which
also provides the calibration helpers. Hand and body tracking use the MediaPipe
Tasks `HandLandmarker` and `PoseLandmarker`, not the removed
`mediapipe.solutions` API. The `.task` models are downloaded on first use into a
per-user cache; set `tracking.model_dir` to use pre-downloaded files, or set
`OPENVRCARDBOARD_MODEL_DIR` for a shared cache.

Board tracking uses OpenCV's CPU ArUco detector at full capture resolution.
It needs no GPU runtime: a 4×4-marker 1080p frame takes about 2.5 ms on a
modern desktop CPU, leaving ample headroom for MediaPipe.

Hardware video streaming uses an `ffmpeg` executable with NVIDIA NVENC support.
`imageio-ffmpeg` ships a static one, so `[all]` and the portable packages work
without a system install; `OPENVRCARDBOARD_FFMPEG` overrides the path. Without
an NVIDIA GPU or ffmpeg the app streams JPEG and everything else keeps working.
Set `phone.codec=h264` and `phone.encoder=x264` to use the CPU H.264 encoder
instead (useful on non-NVIDIA machines and to exercise Android hardware
decoding in CI); `auto` still keeps JPEG for non-GPU machines.
`openvrcardboard --self-test` reports the selected codec and ffmpeg path.

If MediaPipe has no wheel for your Python version, install the `ui`, `gamepad`,
`screen` and `video` extras without `tracking`, or use a supported Python
version. Marker tracking still needs OpenCV; hand/body tracking will report that
MediaPipe is unavailable.

Run:

```bash
openvrcardboard                 # Qt window
openvrcardboard --headless      # terminal only
openvrcardboard --no-start      # window + driver/phone links, camera stopped
openvrcardboard --video         # start phone video immediately
```

The configuration file is created at:

- Linux: `~/.config/openvrcardboard/config.json`
- Windows: `%APPDATA%\OpenVR Cardboard\config.json`

Use `openvrcardboard --print-config` to inspect the effective values and
`openvrcardboard --save-config` to write them.

### OpenXR integration

The portable installer or **Settings → OpenXR → Open integration manager…**
registers the bundled Monado runtime as the user's active OpenXR runtime and writes a
Monado `remote` configuration; the integration dialog backs up any existing
runtime registration first and restores it on uninstall. When
`openxr.enabled` is true — it is enabled automatically when
`phone.capture_source` is `openxr` — the desktop app starts the bundled
`monado-service` and stops it on exit. Other OpenXR applications launched while
the desktop app is running therefore see the same tracked head and controllers.
Set `openxr.manage_service` to `false` if another service already owns the
runtime.

Any installed OpenXR application can be launched from the integration
manager's **XR applications** card, which discovers standard desktop entries
that advertise `X-XR-Plugin=true`, or from the CLI:

```bash
openvrcardboard --list-xr-apps          # discover installed XR applications
openvrcardboard --launch-xr APP [args...]
openvrcardboard --launch-xr "/path/to/openxr-application --flag"
```

The CLI resolves an application ID/name or accepts any freeform command,
starts the desktop runtime when needed, and gives the application the same
runtime manifest, capture shim, Vulkan ICD, PRIME offload and capture settings.
The stable runtime copy is refreshed automatically from the bundled build on
startup, so upgraded shims and Monado wrappers take effect without reinstalling.

To send another OpenXR application's rendered eyes to the phone, start the
desktop app with `phone.capture_source` set to `openxr`; the generic launcher
above (or the packaged wrapper) sets everything up:

```bash
./openvrcardboard-openxr /path/to/openxr-application
# AppImage:
./openvrcardboard-*.AppImage openxr /path/to/openxr-application
```

The wrapper preloads the capture shim and points the OpenXR loader at the
bundled runtime.

Both marker boards are tracked independently, so holding one controller in each
hand gives two independent 6DoF controllers to any OpenXR application. Connect
one gamepad per hand for analog triggers, grips, sticks, trackpad clicks, face
buttons, system/menu buttons and per-hand haptics; face-button clicks also
present as A/B touch so applications that use touch modifiers work without
capacitive hardware.

The runtime is delivered prebuilt inside the AppImage and Linux portable
package; no compiler or build environment is needed. The integration manager
copies it to a stable app-owned directory, and `uv run openvrcardboard` source
checkouts find either that installed runtime or a developer build in
`out/openxr` automatically.

The package also bundles Monado's Boost-licensed `openxr-simple-example` as a
ready-to-run smoke test:

```bash
./openvrcardboard-demo
# AppImage:
./openvrcardboard-*.AppImage demo
```

On Linux the standalone `openxr-simple-example-<version>-linux-x86_64.tar.gz`
release asset provides the same demo with the portable Monado runtime outside
the app package. Both Linux demo launchers select the same Vulkan driver and
OpenGL vendor as the Monado service (including NVIDIA PRIME offload and NVIDIA
GLX on hybrid laptops) and preload the capture shim, so the demo window renders
correctly even when the desktop session defaults to the integrated GPU. On
Windows the demo is a separate CI-built ZIP and uses SteamVR as the OpenXR
runtime.

## 5. Boards and camera

### Generate and print a board

Each tracked device uses one rigid five-marker board: an 80 mm central marker
and four 40 mm markers at ±70 mm horizontally and ±26 mm vertically, giving a
200 × 112 mm plate with a 180 mm baseline. The fifteen codes come from the
project's custom 3×3 dictionary, whose larger modules survive distance and
motion blur better than a 4×4 or 5×5 tag at the same physical size. Packaged
builds include the same sheets in their `markers` folder. In the app, choose
**Settings → Boards → Print marker boards…**; for a source checkout or custom geometry:

```bash
python3 scripts/generate_markers.py
```

This writes `markers/boards.pdf` (preferred vector PDF, A4 portrait),
`markers/boards.html` (browser sheet, A4/Letter landscape), one PNG per marker,
and a `README.txt` with the exact geometry. Print either sheet at **100% /
actual size** (disable “fit to page”), measure the printed 100 mm ruler, and
cut along the dashed line. The default dictionary is `DICT_3X3_15`.

Default IDs:

| IDs | Device |
| --- | --- |
| 0–4 | HMD / phone holder (central 0; 1–4 are top-left, bottom-left, top-right, bottom-right) |
| 5–9 | left controller (central 5) |
| 10–14 | right controller (central 10) |

Body tracking is MediaPipe-only and does not use marker IDs, so there are no
body markers to print.

`tracking.hmd_marker_id`, `left_marker_id` and `right_marker_id` set the first
ID of each board; the next four IDs belong to that board. IDs must be disjoint
and inside the dictionary's range. The role order in the printed board is
central, top-left, bottom-left, top-right, bottom-right.

If you print a different physical board, update **Settings →
Boards** with the measured width, height, central and peripheral marker sizes
and the peripheral offsets. Measurement errors appear directly as depth and
orientation errors.

### Mounting

- Mount each board **flat and rigid**. A board that bends or wobbles produces a
  wobbling pose even with perfect corner detection.
- Matte paper or laser print; glossy tape can create reflections.
- Keep at least three markers visible, including the large central one. The
  board remains usable when one or two peripheral markers are occluded, but
  confidence drops and the reported uncertainty grows.
- Put the HMD board above or below the lenses so it does not cover the phone
  screen, and mount the controller boards on the top/front face.
- A board facing the camera has its printed face toward the camera. The default
  object rotation already accounts for this. If a device points the wrong way,
  change that board's `object_rotation` in Settings.
- If the board is not at the device origin, set `object_position` and
  `object_rotation`; the app composes the device pose from the calibrated
  board-to-object transform.

### Camera placement

- Put the camera near eye height, 0.8–2 m from the play area, with the whole
  area in view. The default pose is `(0, 1.5, −1.5)` looking at the origin.
- Avoid strong backlighting and direct sunlight on boards.
- The default capture mode is 1920×1080 at 240 FPS. The capture path starts
  at 1080p240, then 720p240, and walks down the shared 1080p120, 720p120, 1080p90, 720p90,
  1080p60, 720p60, 1080p30 and 720p30 ladder; it requests the pixel format
  before the resolution because many USB webcams only expose high rates in
  MJPG. If none of those modes is accepted, `camera.allow_mode_fallback` keeps
  whatever mode the camera negotiates and the status panel shows the actual
  size.
- On Linux, `MJPG` avoids many USB bandwidth limits. Set `camera.fourcc` to
  `MJPG`; use `camera.backend = "v4l2"` if auto-detection picks the wrong API.
- Set `camera.autofocus`, `auto_exposure`, `gain` and `auto_white_balance` in
  Settings → Camera. Manual focus and exposure are more stable once
  the scene is lit.
- ArUco detection always runs at capture resolution by default
  (`camera.marker_detection_width = 0`). At 2 m and a 65° horizontal FOV the
  40 mm peripheral markers are only about 33 px wide; a reduced-width copy
  loses them and the long baseline they provide.
- MediaPipe inference runs on a downscaled copy (`tracking.inference_width`,
  default 960 px) while boards still use the full-resolution frame.
- List cameras with `v4l2-ctl --list-devices` (Linux) or the Camera app
  (Windows). Change `camera.index` if the wrong one opens.
- On Linux the capture path requests two V4L2 buffers (`CAP_PROP_BUFFERSIZE=2`)
  and turns off `exposure_dynamic_framerate` so auto-exposure cannot stretch
  the exposure across frames and halve the frame rate. If another program
  changes that control, reset it with
  `v4l2-ctl -d /dev/video0 -c exposure_dynamic_framerate=0`.
- Some older UVC 1.00 webcams (notably Bison/SunplusIT `5986:211c`) stream
  successfully but never deliver frames (`DQBUF` times out) unless the kernel
  driver probes extra UVC fields. Persist the quirk with:
  ```bash
  echo 'options uvcvideo quirks=4' | sudo tee /etc/modprobe.d/60-openvrcardboard-uvcvideo.conf
  sudo modprobe -r uvcvideo && sudo modprobe uvcvideo
  cat /sys/module/uvcvideo/parameters/quirks   # should print 4
  ```
  Unplug/replug the camera or reboot if it stays busy. Only add this quirk when
  the camera opens without delivering frames; it applies to every UVC camera on
  the machine.

If the camera looks mirrored, enable `camera.mirror_preview`. Mirroring is
preview-only; tracking still uses the original frame. If the preview is mirrored
but controller movement is reversed, the camera is physically facing the player
from behind; move it in front or adjust `camera.rotation`.

#### Reading the preview overlay

The preview is refreshed at `ui.preview_fps` (30 Hz by default). Overlay
geometry is recorded in source-image coordinates and painted natively by the Qt
preview over the (optionally mirrored) camera image, so labels and lines stay
sharp at any camera or window resolution; glyphs stay upright when mirrored.
Tracking and driver output continue to use the unmirrored capture frame at full
rate.

| Colour | Meaning |
| --- | --- |
| Amber/orange axes | `RAW`: the current frame's unsmoothed board PnP detection and marker corners. |
| Cyan/blue axes | `DRIVER`: the actual smoothed, offset and predicted device pose published to the driver, extrapolated to the preview instant using the same wire velocity and the frame's adaptive `prediction_ms` horizon as OpenVR's `poseTimeOffset`. |
| Magenta axes, connector arrow and circle | `STRONG`: the raw detection and driver pose differ by at least 12 mm or 2.0°. The arrow connects the two central-marker anchors so a lag, offset or bad solve is immediately visible. |
| Dim blue-grey | The composed driver frame is stale (more than 0.5 s old); the overlay freezes its extrapolation and still reports the true frame age. |
| Dim red `X` | The device is lost (`LOST`) or its driver pose is invalid. |
| Green/red marker outlines | Inlier and outlier corners used by the planar board solve. |
| Blue-grey board outline | Board outline from the driver pose when available, otherwise the filtered EKF pose, otherwise the raw detection. |
| Green axes | Hands/body preview from MediaPipe (when enabled). |

The small legend in the top-left corner repeats the amber, cyan and magenta
keys plus the active prediction horizon. Each device label shows its source,
prediction horizon, raw-vs-driver position/angle delta and state. Check the
amber raw board overlay first when evaluating detection quality, then compare
the cyan or magenta pose for tracking lag, filtering or offsets. Before the
fusion worker publishes its first frame (for example right after startup), a
temporary RGB triad shows the filtered EKF pose next to the amber raw
detection. Phone, hand and body driver poses use the same cyan/magenta colours
even when no marker board is detected.

### Calibrate intrinsics

The default fallback assumes a 65° horizontal FOV. A real calibration makes marker
distance, controller scale and hand depth much more accurate, and only takes a
minute.

1. Print a chessboard with **9×6 inner corners** (10×7 squares) and 25 mm
   squares on A4/Letter landscape. Any board works if you enter its real
   geometry.
2. In the app choose **Settings → Camera → Calibrate camera…** (or use **Print
   calibration board…** there first). The wizard opens the configured camera and shows a
   live preview.
3. Show the whole board at the centre, near the corners, close up and tilted.
   The wizard captures automatically when the board is still and has moved to a
   new pose. The progress bar shows accepted views, and the guidance panel
   reports 3×3 image coverage, tilt directions and close/far scale spread so
   missing positions are obvious.
4. Collect at least 12 views, then press **Calibrate and save…**. The result is
   written to the path in `camera.calibration_file` (by default
   `camera_calibration.json` in the app config directory) and is used
   immediately, without restarting tracking. When more than three views are
   supplied, a gross outlier capture is ignored during the solve and called out
   in the summary so one blurry view cannot skew the intrinsics.

Recalibrate whenever the camera moves, the focus or zoom changes, or you change
the capture resolution. Calibration is available at any time; it does not
require restarting the app.

The same maths is available without the UI:

```bash
python3 scripts/calibrate_camera.py --camera 0 --width 1280 --height 720 \
  --cols 9 --rows 6 --square-mm 25 --output camera_calibration.json
```

Press SPACE for 15–20 clearly different views; q finishes. Copy the JSON to the
app config directory as `camera_calibration.json`, or set
`camera.calibration_file` to its absolute path. The app scales intrinsics to
the actual capture resolution automatically.

#### Calibrate the phone camera

Phone-camera intrinsics are stored per camera instead of in the local webcam
file, so switching phones or lenses never overwrites another device's profile.
Start the desktop with phone camera mode enabled, connect the Android app in
**Camera** mode with the desired **Rear** or **Front** lens selected, then
choose **Settings → Phone → Calibrate phone camera…** while the phone is streaming. The
wizard uses the running phone receiver, reports the detected camera name, and
stores the result under `phone:<device>:<camera_id>` in
`camera.phone_calibration_file` (default `phone_calibrations.json` in the app
config directory). Tracking restarts automatically after the dialog closes and
picks up the new calibration without rebuilding the runtime.

An uncalibrated phone uses a centered default pinhole model derived from the
horizontal FOV reported by the app (falling back to
`camera.horizontal_fov_deg`, default 65°), never the desktop webcam's
calibration file. A stored phone calibration takes precedence over that
default. Calibrate each phone and each rear and front lens separately; the
Android app reports the Camera2 ID so profiles remain distinct. Recalibrate
after changing the phone's focus, zoom or streamed resolution.

### Calibrate the board-to-object transform

Printing gives the board frame, but the tracked device origin is usually
elsewhere. Measure the board origin in the device frame (for example, the
controller grip origin or the HMD centre between the lenses) and enter the
translation in **Settings → Boards → Object offset**. Enter the
rotation as a quaternion if the board is not parallel to the device axes. The
default `[0, 1, 0, 0]` is a half-turn about Y, which maps the board's printed
`+Z` face onto the OpenVR device's forward `−Z` axis.

The transform does not need a special calibration target: mount the board
rigidly, measure its position with a ruler from the device origin, and verify
by moving the device while watching the debug axes. A wrong offset appears as a
constant translation or rotation of the virtual controller, not as jitter.

### Hands and body

Enable **MediaPipe hand tracking** or **MediaPipe body tracking** in
**Settings → Tracking**. Hand and body tracking use
the MediaPipe Tasks landmarkers and download their `.task` models on first use.
The hand model is fixed; the pose model can be `lite`, `full` (default) or
`heavy`. `tracking.mediapipe_delegate` defaults to `auto`: the GPU delegate is
tried first and inference falls back to CPU if the GPU delegate cannot start or
fails on its first frame. The status panel always shows the delegate actually
in use after inference (for example `CPU` when the LiteRT/WebGPU backend
rejects a tensor buffer on a particular GPU driver). Marker detection runs on
OpenCV CPU and is reported separately.

Inference runs on a downscaled copy (`tracking.inference_width`, default 960)
while markers keep the full-resolution frame. Hands work without markers.
Body tracking needs the player's full body in view, and the skeletons are
exposed as generic trackers for the roles in `tracking.tracker_roles`.

Pre-download models with `OPENVRCARDBOARD_MODEL_DIR` pointing at a directory of
`.task` files, or set `tracking.model_dir` in the configuration. Webcam frames
are processed locally and are not uploaded anywhere.

## 6. Gamepads

Connect one Xbox-style pad per hand. By default, pad index 0 drives the left
controller and index 1 the right. If the indices are reversed, swap
`gamepad.left_index` / `right_index` in Settings.

Linux notes:

- The kernel `xpad` driver is usually enough; `jstest /dev/input/js0` checks it.
- If pygame sees no pads, ensure `pygame` is installed in the same virtual
  environment and that the user can read `/dev/input/event*`.
- Bluetooth pads pair through the desktop's Bluetooth settings; reconnect after
  pairing.

Binding summary:

| Gamepad | Controller |
| --- | --- |
| Left stick | joystick / movement |
| Right stick | trackpad |
| Left/right trigger | analog trigger + click at threshold |
| Bumper | grip + grip click |
| A/B/X/Y | face buttons |
| D-pad | D-pad |
| Start/Back/Guide | system/menu/select |
| Stick clicks | joystick/trackpad click |

Rumble events from SteamVR are routed back to the matching pad when
`gamepad.rumble` is true. Set the trigger threshold (default 0.5) and stick
deadzone (default 0.12) in Settings.

## 7. Phone headset

Build and install the APK as described in [`ANDROID.md`](ANDROID.md). On the
desktop, leave **Settings → Phone → Allow phones to discover this desktop** and
**Set up USB automatically with adb reverse** enabled (both on by default), and
start the phone video server—`phone.video_enabled` and
`phone.stream_on_launch`, or press **Start phone video**. Then open the phone
app, choose **Headset**, and press **Start**.

The phone finds the desktop automatically. On Wi‑Fi or Ethernet it broadcasts a
discovery probe on UDP `39103` and lists every desktop that answers (normally
one, so it connects directly; a previously used desktop is preferred). Over USB
the phone probes loopback `127.0.0.1:39103`, which reaches the desktop through
the `adb reverse` bridge for the discovery, IMU, video and phone-camera ports.
USB automatic discovery needs `adb` on the desktop (found through `ADB`,
`ANDROID_HOME`/`ANDROID_SDK_ROOT`, the standard SDK path or `PATH`) and USB
debugging enabled on the phone. No IP address or port entry is needed.

On the first connection with a desktop, both screens show the same grouped
six-digit code: approve it with **Pair** on the phone dialog and with **Pair**
in the desktop's **Pair with phone** dialog. Confirming on both sides issues a
per-phone bearer token, remembered by the desktop in `phone_peers.json` and by
the phone under that desktop's identity. Later starts authenticate silently
without a code. The desktop's **Phone** page shows the paired-phone count and
has **Forget paired phones**; **Settings → Phone → Remembered phones** links
there. Only pair when the code matches on both screens.

`phone.capture_source` chooses the video shown by the phone: `test`, `screen`,
`camera`, `game`, `openxr` or `steamvr`. On KDE Wayland, `screen` uses KWin's
native `ScreenShot2` D-Bus API through `jeepney` (falling back to `busctl`, then
`mss` on X11 or other compositors). `steamvr` reads the live
left/right eye textures exported by the Linux driver's direct-mode component
into `/tmp/openvrcardboard-steamvr-frames-<uid>` (override with
`OVRC_STEAMVR_FRAME_PATH`), so production SteamVR runs unmodified and its
rendered scene can be streamed without a mirror window. Start SteamVR and a VR
title before starting phone video.

The phone then connects to the video WebSocket and starts the IMU stream. On
Wi‑Fi/Ethernet the IMU uses UDP `39101`; on USB it uses length-prefixed TCP on
`39101` because `adb reverse` cannot forward UDP. Manual mode is still present
in the phone app's **Manual host and ports** switch for Tailscale, routed
networks, broadcast-blocking routers or explicit port overrides; it exposes the
host, active-mode ports and sensor rate, and probes the control port (`39103`)
to use the same paired-token and six-digit pairing flow as automatic discovery.
The desktop's **Advanced connection (manual / Tailscale)** section exposes the
discovery port (`39103`) and service ports for the same cases.

For a phone-only HMD, mount the phone in a cardboard-style holder, put the HMD
board (IDs 0–4) on the holder facing the camera, and recenter after putting it
on. The desktop uses the board for position and the phone IMU for fast
rotation. On Android 17+ allow the **Nearby devices** prompt when starting,
otherwise discovery, pairing and streaming are blocked.

### Phone as the tracking camera

**Camera** mode in the Android app sends the selected **rear or front** camera
to the desktop, so the phone can replace the webcam while connected. In the
app choose **Camera** instead of **Headset**, then press **Start**; automatic
discovery/pairing reuses the same desktop and paired token as Headset mode, or
manual mode accepts the host and camera port (default `8766`) and uses the same
paired-token flow.
Only the active camera stays open: while fresh phone frames arrive (within
`phone.camera_timeout_s`, default 0.5 s) the tracking loop uses them and
releases the local camera, and when the phone stops the desktop reopens its
local camera in the background. There can be a short tracking gap while that
device opens; no desktop restart or extra setup step is needed.

The **CAMERA** row offers **Rear** and **Front**. Selecting a side resolves
that camera's Camera2 ID and loads its own cached **Resolution** and **FPS**
catalog, built from the selected camera's standard/high-speed sizes and frame
ranges, AE target FPS ranges and H.264 encoder limits; the two sides remember
their own last mode. The default selection is the best supported mode (the
shared ladder prefers 1920×1080 at 240 FPS, then 1280×720 at 240 FPS,
1080p120, 720p120, 1080p90, and so on).
Changing the rear/front selector, resolution or FPS while streaming restarts
the upload with the new camera/mode. The selected target is tried first, then
the ladder resumes at the closest supported lower-or-equal entry without ever
raising the resolution or frame rate above that target. The app uses Camera2
constrained high-speed capture when the device exposes it, and retries the
remaining ladder with a standard capture session if the HAL rejects the
high-speed mode. If the phone has no front camera the app reports that and
keeps the rear lens.

The desktop no longer configures phone-camera resolution or frame rate; its
**Settings → Phone** section keeps the discovery/USB toggles, paired-phone
controls, upload bitrate, fallback timeout and (under Advanced) the camera
port. Quality is the priority: `phone.camera_bitrate_mbps`
(default 40 Mbps) controls the phone upload, and `phone.bitrate_mbps` (default
40 Mbps) controls the desktop-to-phone headset stream. Raise either on USB or a
clean 5 GHz link. The phone reports its horizontal FOV, Camera2 ID and camera
name during the handshake; a **Settings → Phone → Calibrate phone camera…**
profile takes precedence over the FOV estimate and is stored per lens, so rear and front each
have their own calibration. Mount the phone close to where the webcam was,
because the configured camera position and rotation still define the
play-space origin. The desktop decodes the upload with the optional CUDA/NVDEC
extension when it was built and an NVIDIA GPU is available, fusing grayscale,
detection downscale, preview BGR, MediaPipe RGB and brightness into one kernel
launch and running an OpenCV-compatible ArUco detection/refinement pipeline on
the GPU; decoded planes and the marker region stay in pinned host memory for
zero-copy NumPy views. Full-resolution BGR is generated at `ui.preview_fps`
rather than every frame, and the MediaPipe RGB plane at
`tracking.mediapipe_max_fps` only while hands or body tracking is enabled, which
keeps GPU and PCIe bandwidth low at 1080p240+. When GPU marker data is absent
or malformed, or downscaled detection needs the existing full-resolution
sub-pixel pass, the CPU OpenCV path handles that step. Without the extension or
GPU it falls back to ffmpeg (5.1 or newer); the `[all]` install and portable
packages include ffmpeg, and camera mode falls back to the local webcam if no
decoder is available. Set `OPENVRCARDBOARD_DISABLE_CUDA=1` to compare against
or force the ffmpeg fallback.

Camera mode runs an Android foreground service (with an ongoing notification,
partial wake lock and high-performance Wi-Fi lock) so the phone can keep
uploading with the screen off or another app in the foreground; Headset mode
keeps the screen awake because you are viewing it. Tap **Stop**, switch back to
**Headset** or close the activity to stop the camera service.

USB is recommended for camera mode and for 1080p240, 720p240, 1080p120 or 720p120. With
USB debugging and the desktop's automatic `adb reverse` bridge, phone discovery
prefers the USB route and no address entry is needed. Alternatively enable
**USB tethering** and **USB tethering internet sharing** on the phone and enter
the tether interface's desktop address in manual mode (or allow broadcast
discovery over that interface). It avoids Wi‑Fi jitter and has ample bandwidth
for the 40–80 Mbps camera upload plus the headset stream. On Linux, `ip addr`
shows the tether interface (usually `usb0` or `enp0s20u1`); on Windows it
appears as a new Ethernet adapter. Keep the phone on the same subnet as that
adapter, or use the address the DHCP server hands to the desktop.

## 8. Configuration reference

Most fields are editable in the UI. The JSON file uses the same names grouped
by section. This release uses configuration version 8, which replaced the
fixed `tracking.pose_prediction_ms` horizon with the adaptive
`tracking.pose_prediction_strength` (0–100%). An older `config.json` is
migrated with a warning; removed or unknown keys fall back to defaults (the
new strength defaults to 100%) rather than preserving stale single-marker or
fixed-horizon settings. Paired phones are stored in
`phone_peers.json` next to `config.json` (stable `desktop_id`, `desktop_name`
and trusted peer tokens); **Forget paired phones** on the Phone page clears
that file's peers.
Configuration validation warns and disables discovery if
`phone.discovery_port` collides with `phone.imu_port`, `phone.video_port`,
`phone.camera_port`, or (while OpenXR is enabled) `openxr.capture_port`.

| Section | Key defaults | Notes |
| --- | --- | --- |
| `driver` | `udp_host 127.0.0.1`, `udp_port 39100`, `state_rate_hz 250` | Keep loopback unless you understand the risk |
| | `enable_virtual_hmd true`, `controller_profile vive_controller` | Profiles: `vive_controller`, `knuckles`, `oculus_touch` |
| | `tracker_count 6`, `pose_timeout_ms 1000` | Generic trackers and tracking-loss timeout |
| `camera` | `index 0`, `1920×1080`, `240 fps`, `fourcc MJPG` | Capture and marker settings; the shared ladder starts at 1080p240 |
| | `allow_mode_fallback true`, `verify_mode true` | Accept the camera's best supported mode |
| | `autofocus true`, `auto_exposure true`, `auto_white_balance true` | Manual control when disabled |
| | `auto_marker_control true`, `camera_aggressiveness 0.5`, `camera_target_brightness 0.52`, `camera_max_gain 64` | Marker-aware exposure/gain loop; disable for fully manual control |
| | `camera_timestamp_source auto`, `camera_timestamp_offset_ms 0` | `POS_MSEC`/read timestamp source and exposure-start correction |
| | `horizontal_fov_deg 65`, `calibration_file camera_calibration.json` | Local-camera intrinsics fallback/override |
| | `phone_calibration_file phone_calibrations.json` | Per-phone-camera profiles keyed by device and Camera2 ID |
| | `position [0,1.5,-1.5]`, `rotation [0,1,0,0]` | Camera pose in play space |
| | `dictionary DICT_3X3_15`, `marker_detection_width 0` | Board dictionary and full-resolution detection |
| | `marker_refine_pose true`, `max_reprojection_error 4.0` | LM refinement and outlier rejection threshold |
| | `calibration_board_cols 9`, `calibration_board_rows 6`, `calibration_square_mm 25` | Chessboard inner corners and square size |
| | `calibration_min_views 12`, `calibration_file camera_calibration.json` | Wizard threshold and intrinsics path |
| `tracking` | `markers_enabled true`, `hands_enabled false`, `body_enabled true` | Tracking sources |
| | `hmd_source auto`, `left_source auto`, `right_source auto` | Source priority |
| | `hmd_marker_id 0`, `left_marker_id 5`, `right_marker_id 10` | First (central) ID of each board |
| | `boards.hmd/left/right.width_m 0.200`, `height_m 0.112` | Printed board outline |
| | `boards.*.central_marker_m 0.080`, `peripheral_marker_m 0.040` | Marker edge lengths |
| | `boards.*.peripheral_x_m 0.070`, `peripheral_y_m 0.026` | Peripheral marker offsets from the board origin |
| | `boards.*.object_position [0,0,0]`, `object_rotation [0,1,0,0]` | Board-to-object transform |
| | `marker_offsets {}`, `marker_rotation_offsets {}` | Extra local translation and `x,y,z,w` quaternion applied to marker-sourced poses after the board transform |
| | `tracker_roles [waist, chest, left_foot, right_foot, left_shoulder, right_shoulder]` | MediaPipe body joints exposed as trackers; no marker IDs |
| | `pose_prediction_strength 100`, `marker_hold_s 0.22`, `marker_lost_s 1.0` | Driver-owned adaptive prediction strength (0–100%) and state timeouts |
| | `marker_reacquire_frames 3`, `marker_min_markers 3`, `marker_min_confidence 0.25` | Reacquisition and quality gates |
| | `marker_process_noise 1.0`, `marker_angular_noise 2.0`, `marker_exposure_s 0.005` | Filter tuning and rolling-shutter model |
| | `marker_adaptive_noise true`, `marker_static_noise_scale 0.2` | Quiet the filter while the board is still |
| | `marker_output_smoothing_hz 0` | Optional final One-Euro stage; 0 = off, adds latency when enabled |
| | `marker_lost_position_sigma_m 0.5`, `marker_lost_orientation_sigma_deg 30` | Uncertainty while lost |
| | `body_model full`, `mediapipe_delegate auto` | Pose model (`lite`, `full`, `heavy`) and GPU/CPU choice |
| | `model_dir ""`, `mediapipe_max_fps 30` | Task model cache and inference budget |
| | `inference_width 960`, `inference_height 0` | MediaPipe downscale; markers stay full-res |
| | `smoothing_min_cutoff 2.0`, `smoothing_beta 0.25` | One-Euro pose smoothing |
| | `orientation_cutoff 4.0` | Rotation filtering for MediaPipe poses |
| | `body_min_visibility 0.45`, `landmark_cutoff 6.0` | Body/hand landmark filtering |
| | `hand_inputs true`, `hand_trigger_pinch 0.35` | Pinch/grip controller input |
| | `pose_max_age_s 0.25`, `body_scale 1.0` | Freshness and body scaling |
| | `manual_hmd_position [0,1.65,0]`, `controller_offset_*` | Fallback poses |
| `phone` | `imu_port 39101`, `video_port 8765` | Phone link; IMU uses TCP on `39101` over USB. Pairing tokens are stored per phone in `phone_peers.json` |
| | `discovery_enabled true`, `discovery_port 39103`, `usb_bridge true` | UDP/TCP discovery and pairing responder, and automatic `adb reverse` forwards for USB; collision validation can disable discovery |
| | `camera_enabled true`, `camera_port 8766`, `camera_bitrate_mbps 40`, `camera_timeout_s 0.5` | Phone-as-webcam receiver, upload budget and local-camera fallback. Rear/front camera, resolution and FPS are selected on the phone |
| | `layout sbs`, `width 1200`, `height 1080` | Per-eye size; 2400×1080 side-by-side |
| | `fps 120`, `codec auto`, `encoder auto`, `bitrate_mbps 40`, `keyframe_interval_s 1.0` | Video budget and NVENC/CPU encoder choice |
| | `jpeg_quality 65` | JPEG fallback and non-GPU machines |
| | `lens.lens_separation_mm 63`, `lens.eye_screen_distance_mm 45` | Cardboard lens alignment sent to the phone |
| | `lens.fov_deg 90`, `distortion_k1/k2 0`, `overscan 0` | Distortion/overscan sent to the phone |
| | `capture_source test`, `test_pattern sbs` | `test`, `screen`, `camera`, `game`, `openxr`, `steamvr` |
| | `capture_monitor 1`, `camera_index 1` | Screen/camera sources |
| `openxr` | `enabled true`, `remote_port 4242`, `capture_port 39102` | Loopback Monado bridge |
| | `manage_service true`, `view_width 2400`, `view_height 1080`, `ipd_m 0.063` | Start/stop the bundled `monado-service` with the app |
| `gamepad` | `enabled true`, `left_index 0`, `right_index 1` | Pad assignment |
| | `deadzone 0.12`, `trigger_threshold 0.5`, `rumble true` | Input shaping |
| `ui` | `start_tracking_on_launch true`, `preview_fps 30`, `preview_width 1280` | Window behaviour |

The board-to-object transform is configured per board, for example:

```json
{
  "tracking": {
    "boards": {
      "left": {
        "object_position": [0.0, -0.04, 0.0],
        "object_rotation": [0.0, 0.7071, 0.0, 0.7071]
      }
    }
  }
}
```

`object_position` is in the tracked object frame and `object_rotation` maps the
board frame into the object frame. The board origin is the centre of the large
marker; `+X` is right, `+Y` is up and `+Z` points out of the printed face.

### Tracking comfort

The **Preview** page has two separate sliders that apply immediately without
restarting tracking: **Prediction strength** and **Movement smoothness**
(0–100%). Both are also available in **Settings → Tracking**; changes made on
the Preview page persist automatically. The **Board tracking preset** and the
advanced spin boxes set the same three board filter fields:

| Preset | Slider | Process noise | Rotation noise | Output smoothing |
| --- | ---: | ---: | ---: | ---: |
| Comfort | 100% | 0.5 | 1.0 | 6 Hz |
| Balanced | 50% | 1.0 | 2.0 | off |
| Responsive | 0% | 2.0 | 4.0 | off |

Intermediate slider positions interpolate the process/rotation noise, with
output smoothing fading in above 50%. Comfort is the recommended starting
point for users prone to motion sickness: it quiets the resting filter and
adds a small amount of final smoothing. Responsive is for fast games where a
little overshoot is preferable to lag. Selecting or editing board values
switches the preset to `Custom` and moves the smoothness slider back to the
nearest matching position.

Prediction is separate and independent: the desktop derives the single horizon
sent to the driver from the measured capture-to-tracking age plus one interval
of the actual processed pipeline frame rate, then scales it by
`tracking.pose_prediction_strength` (default 100%; `0%` sends poses exactly as
measured). Neither the board preset nor movement smoothness changes it. The
board filter itself should be tuned before adding output smoothing;
`marker_output_smoothing_hz` is deliberately off by default because it adds
latency.

`marker_adaptive_noise` keeps the configured process noise while the board
moves and scales the linear noise down to `marker_static_noise_scale` (default
0.2) when it is still. Set the scale to 1.0 to disable the reduction, or turn
the checkbox off when comparing fixed filter settings.

If the image is jittery, fix the mechanical setup first: rigid camera and board
mounts, short exposure, even lighting, a fresh calibration and a stable frame
rate matter more than any filter value. If the image instead feels laggy or
overshoots, lower `tracking.pose_prediction_strength` (for example to 50–70%);
`0%` is mainly for debugging because it increases perceived latency.
**Diagnostics** shows the active horizon, processed FPS and capture age.

## 9. First run

1. Start SteamVR (it may show “headset not found”; the desktop has not sent a
   pose yet).
2. Start `openvrcardboard`.
3. Confirm the header badge says **driver: connected** in the UI, or the
   headless log shows packets.
4. The camera preview should show detected markers with IDs and distances.
5. Open SteamVR's **Devices → Manage Trackers** or the dashboard to verify the
   HMD/controllers appear and move.
6. If you use a phone, start the phone app, tap **Start**, and confirm the same
   six-digit pairing code on both the phone and desktop dialogs if prompted.
   The phone connects automatically (the desktop status/log notes the found
   route) and you can check its IMU rate and video client count.

To check the phone video pipeline before SteamVR, a webcam or markers are
working, set `phone.capture_source` to `game`, press **Start phone video** and
start the phone app. The phone shows a head-tracked stereo flight scene driven
by its orientation; tilting the phone changes the view. The phone's status
pill shows the route/state, IMU rate and video statistics; the desktop's log
panel shows discovery/pairing events, phone IMU rate and video clients.

Expected status examples:

```text
camera 59.7 fps 1920x1080 | boards 3 (0 TRACKING, 5 TRACKING, 10 TRACKING) |
hands no | body no | phone 192.168.1.20 118.4 Hz |
driver connected (15234 packets) | video 1 clients, 89.6 fps
```

## 10. Development tests

Unit tests run directly once the app and driver are built:

```bash
cd desktop && python3 -m pytest -q
ctest --test-dir driver/build --output-on-failure
```

End-to-end tests run in Docker and need no SteamVR, camera or phone:

```bash
scripts/build-openxr-docker.sh        # portable Monado + loader + example + shim
scripts/run-e2e.sh desktop            # full Python suite + hardware-free E2E
scripts/run-e2e.sh android            # Kotlin tests + debug APK
scripts/run-e2e.sh emulator           # recorded OpenXR emulator E2E (needs KVM)
scripts/run-e2e.sh all
```

The desktop image bundles every optional dependency and a virtual X server, so
OpenCV/MediaPipe/pygame/mss and the Qt window can be exercised headlessly. The
emulator target boots Android, runs the real desktop app plus Monado's
`openxr-simple-example`, streams the live stereo eye views to the phone app and
writes both screen recordings to `artifacts/emulator-e2e/`. See
[`TESTING.md`](TESTING.md) for the test layers, artifact list and what remains
manual.

## 11. Troubleshooting

| Problem | Check |
| --- | --- |
| Driver never connects | Is the folder directly under `SteamVR/drivers/`? Does `bin/<platform>/driver_openvrcardboard.so/.dll` exist? Restart SteamVR. Check the SteamVR log for `openvrcardboard`. |
| `driver: waiting` forever | SteamVR not running, driver failed to load, or UDP `39100` blocked by a local firewall. |
| No camera | Index, permissions, another app using it, `camera.backend`, `MJPG` support. |
| Linux camera opens but delivers no frames / hangs on first frame | Old UVC 1.00 webcam needs `options uvcvideo quirks=4` (see Camera placement), then reload `uvcvideo` or reboot. |
| Linux camera runs at half frame rate with motion blur | Check `v4l2-ctl -d /dev/video0 -c exposure_dynamic_framerate=0` and `camera.auto_exposure`; camera control is disabled automatically when the webcam has no manual gain control. |
| Boards detected but jittery | Calibrate intrinsics, improve lighting, use a rigid flat mount, verify the printed board geometry, and check the debug overlay for outlier corners. |
| Board distance is wrong | The printed dimensions and marker sizes must match `tracking.boards.*`; measure the central marker and the 180 mm peripheral spacing. |
| Controllers point backwards | Change the board's `object_rotation` to a half-turn about Y. |
| Hands/body unavailable | MediaPipe needs Python 3.12+ and the `tracking` extra; check `openvrcardboard --self-test` and the model download log. |
| Gamepad not detected | pygame installed? Correct index? `/dev/input` permissions? Reconnect pad and wait 2 s. |
| Phone reports `No desktop found` | Desktop app running with **Allow phones to discover this desktop** enabled; phone and PC on the same Wi-Fi/Ethernet subnet; firewall allows UDP/TCP `39103`; router AP isolation off. For USB, `adb devices` shows `device` and `adb reverse --list` includes `tcp:39103`. Otherwise enable **Manual host and ports** for Tailscale/routed networks. |
| Pairing prompt missing or times out | Desktop approval dialog may be behind another window; another phone is pairing (`pair_busy`); the request was cancelled; or Android 17 **Nearby devices** permission is denied. |
| Pairing code/proof fails | Confirm the same six-digit code on both screens and retry. Use **Phone → Forget paired phones** if a stale trust entry is suspected; the phone then pairs again automatically. |
| Phone IMU not seen | LAN: PC/phone IP, UDP `39101`, firewall, AP isolation, same subnet. USB: `adb reverse --list` must list `tcp:39101` and the desktop USB bridge must be enabled; USB uses TCP-framed IMU. |
| Phone video not seen | TCP `8765` (or its USB reverse entry), pairing mismatch, server started, capture source/test pattern. |
| SteamVR app plays but phone stays black | Set `phone.capture_source` to `steamvr`, keep the desktop app running, start SteamVR and a VR app, and check that `/tmp/openvrcardboard-steamvr-frames-<uid>` exists. |
| Wayland screen capture fails | KDE Wayland uses KWin `ScreenShot2` via `jeepney` (or `busctl`); other compositors fall back to `mss`. |
| Phone camera not used | TCP `8766` (or its USB reverse entry), pairing mismatch, **Camera** mode and the desired Rear/Front lens selected, phone camera permission granted, firewall allows the tether/Wi-Fi interface. |
| Front camera missing | The phone may have no front Camera2 lens or it is already in use; the app reports it and keeps Rear. Each lens needs its own calibration profile if used for tracking. |
| Phone reports `USB TCP setup failed` | The `adb reverse` tunnel for `39101` is missing or USB debugging disconnected; enable the desktop USB bridge and check `adb reverse --list`. |
| Video lag | Use 5 GHz, lower `phone.fps`, `width/height` and JPEG quality. |
| Virtual HMD conflicts with a real headset | Disable `driver.enable_virtual_hmd`. |
| SteamVR crashes after install | Use **Settings → Driver → Open integration manager… → Remove integration** (or `openvrcardboard-install uninstall`) to restore the previous driver, and check that the driver architecture matches SteamVR (64-bit). |
| Portable app fails at startup | Run `openvrcardboard --self-test`; it reports which bundled stack failed to import. |
| OpenXR app sees no tracking | Is the desktop app running with `openxr.enabled`? Check `openvrcardboard-install status` and the `monado-service.log` next to the app config. |
| Linux demo window is blank or logs `GL_INVALID_FRAMEBUFFER_OPERATION` / `FBO incomplete: depth attachment incomplete` | Use the launcher from the current package (`openvrcardboard-demo` or `./openxr-example`), which selects the same Vulkan ICD and OpenGL vendor as the service (NVIDIA PRIME on hybrid laptops). Make sure an explicitly set `VK_DRIVER_FILES` points at the same GPU that OpenGL uses. |
| OpenXR app plays but the phone stays black | Launch it through `openvrcardboard-openxr`, set `phone.capture_source` to `openxr`, and check that port `39102` is free. |

Logs:

- Desktop: the UI log panel, or `openvrcardboard --log-level debug`.
- Driver/SteamVR: the SteamVR log (`vrserver.txt` under the Steam installation
  or `~/.steam/steam/logs`).
- Android: `adb logcat | grep -i openvrcardboard`.

## 12. Uninstall

In the desktop app, open **Settings → Driver → Open integration manager…** and press
**Remove integration** for a full clean uninstall. It removes the SteamVR
driver and OpenXR/Monado files added by OpenVR Cardboard, restores original
files from backups, and deletes the integration state and empty backup folders.
If unrelated files still conflict with the driver or OpenXR/Monado paths, they
are left untouched first; enable **Replace conflicting files** only after
checking them, then press **Remove integration** again to replace them from the
saved backups or remove them.

Portable package command line:

```bash
./openvrcardboard-install uninstall
./openvrcardboard-*.AppImage uninstall     # AppImage
openvrcardboard-install.exe uninstall        # Windows
```

This removes `<SteamVR>/drivers/openvrcardboard`, restores a previous driver
from `<SteamVR>/.openvrcardboard-backups/`, restores or deletes the active
OpenXR runtime and Monado configuration, and removes the integration state.
Conflicting files or backups left untouched are reported; pass `--force` to
replace them. Restart SteamVR afterwards.

Source install:

1. Remove `<SteamVR>/drivers/openvrcardboard` (or restore a backup from
   `<SteamVR>/.openvrcardboard-backups/`).
2. Remove `~/.config/openxr/1/active_runtime.json` if it points at the bundled
   Monado runtime and restore your previous runtime.
3. Delete the Python virtual environment and, if desired, the config directory
   (`~/.config/openvrcardboard` or `%APPDATA%\OpenVR Cardboard`).
4. Uninstall the phone APK normally.
