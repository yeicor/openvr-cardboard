# OpenVR Cardboard

Turn a webcam, a phone and ordinary gamepads into a PC VR setup for SteamVR and OpenXR.

![OpenVR Cardboard desktop preview](screenshots/preview.png)

| Phone | Diagnostics |
| --- | --- |
| ![Phone page](screenshots/phone.png) | ![Diagnostics page](screenshots/diagnostics.png) |
| **Camera settings** | **Tracking settings** |
| ![Camera settings](screenshots/camera_settings.png) | ![Tracking settings](screenshots/settings.png) |

A hobby project, written mostly with AI coding agents and tested through automated CI. It is not a commercial product; expect rough edges and treat the MIT license as the only warranty.

## Features

- **6DoF webcam tracking** — print three five-marker boards for the headset and hands, solved as rigid objects with a predictive error-state Kalman filter.
- **Hands and body tracking** — MediaPipe Tasks inference with GPU when available and a CPU fallback.
- **Gamepad controllers** — an Xbox-style pad per hand drives a virtual OpenVR controller with sticks, triggers, grip, buttons, D-pad and rumble.
- **Cardboard phone HMD** — an Android phone pairs with the desktop, streams IMU orientation at sensor rate, and displays PC-rendered stereo video. Phone rotation and board position are fused into a 6DoF headset.
- **Phone camera mode** — use the phone's rear or front camera as the tracking camera over Wi‑Fi or USB, with a persisted lens calibration per camera.
- **SteamVR driver and Linux OpenXR** — a native OpenVR driver creates virtual devices on Linux and Windows; Linux packages also include a Monado-based OpenXR runtime.
- **Guided calibration** — an in-app chessboard wizard for the webcam and phone camera, plus printable marker sheets.

## Downloads

Install the latest tagged build from [GitHub Releases](https://github.com/yeicor/openvr-cardboard/releases):

- **Windows** — `OpenVR-Cardboard-*-windows-x64-Setup.exe`
- **Linux** — `OpenVR-Cardboard-*-linux-x86_64.tar.gz` or `OpenVR-Cardboard-*-linux-x86_64.AppImage`
- **Android** — `OpenVR-Cardboard-*-android.apk`

No Python installation is needed for the packaged builds. Every push to `main` also produces untagged CI build artifacts under the **Actions** tab.

## Quickstart

### 1. Install the desktop app

- **Windows:** run the setup executable, keep **Install the SteamVR driver** selected, and finish the wizard. Install and start SteamVR once; set **SteamVR as the OpenXR runtime** in SteamVR's developer settings. Start **OpenVR Cardboard** from the Start menu.
- **Linux portable:** extract the archive, run `./openvrcardboard-install`, then run `./openvrcardboard`.
- **AppImage:** make it executable, run `./openvrcardboard-*.AppImage install`, then run the AppImage.

The integration installer backs up existing files and can be undone later. The same driver/OpenXR install, repair and uninstall actions are available under **Settings → Driver** or **Settings → OpenXR → Open integration manager…**.

### 2. Install the phone app

Install the Android APK from the releases. The phone acting as the **viewer** is required for the phone-headset setup: put it in a Cardboard-style holder with the headset board facing the tracking camera, then pair it with the desktop app on the same network (USB with `adb reverse` is recommended). The **Phone** page shows pairing, connected phones and video settings.

Using a phone as the tracking camera is **optional** and replaces the webcam. Phone cameras usually capture at much higher framerates than webcams, so if you have a secondary phone with a better camera, using it in **Camera** mode is recommended for a smoother tracking experience.

### 2. Print the marker boards and get your gamepad(s)

In the app, open **Settings → Boards → Print marker boards…**, or run `python scripts/generate_markers.py` from a source checkout. Print `boards.pdf` at **100% / actual size** (never “fit to page”), check the printed ruler, and mount each board flat and rigidly on its device.

| Marker IDs | Device |
| --- | --- |
| 0–4 | Headset / phone holder |
| 5–9 | Left hand controller |
| 10–14 | Right hand controller |

If you connect gamepads, they will emulate the buttons and joysticks of the VR controllers.

### 3. Calibrate the camera (recommended)

Open **Settings → Camera → Calibrate camera…** and show a printed 9×6 chessboard (25 mm squares); the page can print one. Move the board around the centre, edges, close up and at angles until at least 12 views are captured, then solve and save. Recalibrate whenever the camera moves, refocuses or changes resolution. Phone camera lenses are calibrated separately under **Settings → Phone → Calibrate phone camera…**.

### 4. Start tracking

Place the camera near eye height, with the whole play area in view and without strong backlighting. Press **Start tracking** and check that the preview shows marker IDs and distances and that the camera rate is reported.

On Linux, enable **Run the bundled OpenXR runtime (Monado)** in **Settings → OpenXR** if you want OpenXR apps without SteamVR. On Windows, keep SteamVR running.

### 5. Try the bundled OpenXR demo (optional)

Linux packages include a small OpenXR demo with colourful cubes and tracked controller blocks:

```bash
./openvrcardboard-demo                 # Linux portable
./openvrcardboard-*.AppImage demo      # AppImage
```

On Windows, use `openxr-simple-example-*-windows-x64.zip` from the releases or CI artifacts with SteamVR. Any SteamVR title works once the driver badge is green.

## Build from source

**Driver** (C++17, CMake, Ninja recommended):

```bash
cmake -S driver -B driver/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build driver/build -j4
ctest --test-dir driver/build --output-on-failure
python3 scripts/install_driver.py
```

**Desktop** (Python 3.12+):

```bash
cd desktop
python3 -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e '.[all]'
openvrcardboard
```

Useful command-line options:

```bash
openvrcardboard --self-test
openvrcardboard --no-start
openvrcardboard --headless
openvrcardboard --print-config
openvrcardboard --save-config
```

Settings normally live in `~/.config/openvrcardboard/config.json` on Linux and `%APPDATA%\OpenVR Cardboard\config.json` on Windows.

**Android app:**

```bash
scripts/run-e2e.sh android testDebugUnitTest assembleDebug
```

**Development checks:**

```bash
cd desktop
uv sync --locked --all-extras
uv run ruff check .
uv run mypy
uv run pytest -q --ignore=tests/test_performance.py
uv run pytest -q tests/test_performance.py
```

CI also builds release packages, tests the C++ driver, runs the Android tests and an OpenXR emulator end-to-end test, and refreshes the README screenshots from deterministic offscreen fixtures. Reproduction and benchmark scripts in `scripts/` are development tools, not required for normal use.

## Safety notes

- The SteamVR driver link is loopback-only by default and unauthenticated; keep `driver.udp_host` at `127.0.0.1`.
- Phone IMU, video and camera streams are plaintext on your LAN or USB link. Pair each phone and use a trusted network.
- Webcam and phone camera frames are processed locally and are not recorded unless you explicitly start a recording.

## License

MIT, except the vendored OpenVR header (BSD 3-Clause) and the bundled `openxr-simple-example` demo (Boost Software License 1.0). OpenVR and SteamVR are trademarks of Valve Corporation; Cardboard is a trademark of Google LLC. This project is independent and unaffiliated with Valve, Google or any headset vendor.
