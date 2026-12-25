# Android phone app

The Android app turns a phone into a wireless SteamVR headset or a phone
camera for the desktop:

- finds the desktop automatically over Wi‑Fi/Ethernet (UDP broadcast) or USB
  (`adb reverse` loopback TCP) on the discovery port (default `39103`), with a
  mutual six-digit pairing confirmation on first connection and a manual mode
  for custom addresses such as Tailscale,
- streams the rotation-vector, gyroscope and linear-acceleration sensors over
  UDP (default port `39101`), or over length-prefixed TCP on the same port
  when connected through the USB bridge,
- receives and displays the desktop's stereo video over WebSocket (default port
  `8765`), targeting 1200×1080 per eye (2400×1080 side-by-side) at 90 FPS.
  H.264/HEVC/AV1 are decoded by MediaCodec straight onto a display surface;
  JPEG remains the universal fallback with quality 65,
- reports the current display rotation so the desktop can compensate when the
  phone is turned 180° in its holder,
- in **Camera** mode, uploads the selected **rear or front** camera as H.264 to
  the desktop's tracking-camera socket (default port `8766`), with
  **Resolution** and **FPS** dropdowns populated from the standard/high-speed
  configurations that camera and the H.264 encoder actually support. The
  rear/front selector resolves a different Camera2 ID and loads that camera's
  own catalog, updating both dropdowns; the best supported mode is selected by
  default (preferring 1080p240, then 720p240, 1080p120 and the shared ladder) and
  unsupported modes fall back through the shared ladder. A camera-mode
  foreground service keeps the upload alive when the screen is off or another
  app is in front.

It is intentionally small: no analytics, no Google account. Camera mode runs
one foreground service (with a persistent notification) so Android keeps the
camera and network alive with the screen off or another app in front; headset
mode has no background service. The phone must be able to reach the desktop
while in use—on the same Wi‑Fi/Ethernet network, over USB with the desktop's
automatic `adb reverse` bridge, or through a manually entered
tether/Tailscale address.

## Requirements

- Android 8.0 (API 26) or newer.
- A phone with `TYPE_ROTATION_VECTOR` (almost every phone made since 2015).
- Android Studio (recommended) or a command-line Android SDK with:
  - Android SDK Platform 37.0 and Build-Tools 37.0.0,
  - JDK 17.
- Wi‑Fi with the phone and desktop on the same subnet, USB with the phone's
  USB debugging enabled and `adb` available on the desktop (the desktop app
  installs the reverse tunnels automatically), or USB tethering with internet
  sharing. 5 GHz or USB is strongly recommended because the video stream is
  bandwidth-heavy.
- On Android 17 or newer, allow the **Nearby devices** prompt. Android 17
  blocks local-network TCP and UDP for apps targeting API 37 until the
  `ACCESS_LOCAL_NETWORK` permission is granted; without it discovery, pairing
  and both headset and camera connections time out. The app requests the
  permission when it starts streaming and remembers the answer. Re-enable it
  under **Settings → Apps → OpenVR Cardboard → Permissions → Nearby devices**
  if streaming stops working after a denial.

The project uses Android Gradle Plugin 9.5.1, Gradle 9.9.1 and AGP 9's built-in
Kotlin support, so there is no separate `org.jetbrains.kotlin.android` plugin to
install or version. `compileSdk`/`targetSdk` are 37, `minSdk` is 26, and the app
version is `1.2.2` (`versionCode 6`).

## Build

### Android Studio

1. Open the `android/` directory as a project.
2. Let Gradle sync and download the Android Gradle Plugin.
3. Build → Build Bundle(s) / APK(s) → Build APK(s).
4. The debug APK is `android/app/build/outputs/apk/debug/app-debug.apk`.

### Command line

The Gradle wrapper is committed for Gradle 9.9.1. Point `android/local.properties`
(ignored by Git) at your SDK if it is not in the default location:

```properties
sdk.dir=/home/<user>/Projects/Android/Sdk
```

Then build:

```bash
cd android
./gradlew assembleDebug
```

### Release signing

Android only installs an update when it is signed by the same key as the
installed app. Release APKs therefore use one fixed keystore that is stored
only in GitHub Actions secrets:

| Secret | Contents |
| --- | --- |
| `ANDROID_KEYSTORE_BASE64` | base64 of the `.jks` keystore |
| `ANDROID_KEYSTORE_PASSWORD` | keystore password |
| `ANDROID_KEY_ALIAS` | release key alias |
| `ANDROID_KEY_PASSWORD` | key password |

Create the keystore once and back it up; losing it means existing installations
must be uninstalled before they can install a new signed build:

```bash
keytool -genkeypair -v -keystore release.jks -keyalg RSA -keysize 4096 \
  -validity 10000 -alias openvrcardboard
base64 -w0 release.jks   # paste into ANDROID_KEYSTORE_BASE64
```

The **Android signed release** workflow runs for tags and manual dispatches and
uploads `android-release-apk`. For a local signed build, point the four
`OVRC_ANDROID_*` environment variables at the keystore before running
`./gradlew assembleRelease`; without them the release APK is unsigned.

### Docker (no local Android SDK)

If Docker is available, the repository builds and tests the app in a pinned
image with JDK 17, Gradle 9.9.1 and Android SDK Platform 37.0 / Build-Tools
37.0.0:

```bash
../scripts/run-e2e.sh android
# or run specific Gradle tasks
../scripts/run-e2e.sh android testDebugUnitTest
```

The workspace is bind-mounted, so the debug APK appears at
`android/app/build/outputs/apk/debug/app-debug.apk` and the JVM protocol tests
run as part of the default `testDebugUnitTest assembleDebug` task list.

The same runner can execute the recorded Android emulator OpenXR E2E, which
installs the APK, starts the real desktop app and Monado's
`openxr-simple-example`, and records both screens:

```bash
../scripts/build-openxr.sh
../scripts/run-e2e.sh emulator
```

That target needs Docker, `/dev/kvm` and the OpenXR runtime; see
[`TESTING.md`](TESTING.md).

### Install it on a connected phone

```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

If you build on Windows, use `gradlew.bat assembleDebug` instead.

## Configure

Start the desktop app before the phone app. By default the phone finds the
desktop automatically; no IP address or port entry is needed.

### Automatic discovery and first-time pairing

1. Open the app, choose **Headset** or **Camera**, and tap **Start**.
2. The phone first probes USB (`127.0.0.1:39103`, reachable when the desktop's
   **Allow phones to discover this desktop** and **Set up USB automatically
   with adb reverse** options are enabled and USB debugging is on). If that
   fails it broadcasts a discovery probe on the LAN and lists every desktop
   that answers as `Name · USB` or `Name · address`. A previously used desktop
   is selected automatically; when several are found you pick one.
3. The phone authenticates with the token it saved for that desktop. On first
   use (or if the desktop no longer trusts the phone) a dialog on the phone
   shows the desktop name and a grouped six-digit code; confirm it with
   **Pair**. The desktop simultaneously shows the same code and phone name in
   a **Pair with phone** dialog; click **Pair** there. Confirm only if both
   screens show the same code.
4. After both sides approve, the desktop issues a per-phone token and the phone
   stores it under that desktop's identity. Future starts reconnect without a
   code. Use the desktop's **Settings → Phone → Remembered phones → Forget
   paired phones** or **Tools → Forget paired phones…** to revoke this when needed.
5. The phone connects to the video WebSocket (paired token in the query
   string) and starts the IMU stream—UDP on LAN/Wi‑Fi, or length-prefixed TCP
   over USB because `adb reverse` does not forward UDP.

The desktop must have **Settings → Phone → Allow phones to discover this
desktop** enabled (the default) and its confirmation dialog visible when a new
phone pairs. The desktop's **Set up USB automatically with adb reverse** option
(default on) periodically runs `adb reverse` for the discovery, IMU, video and
phone-camera ports and removes them when the runtime stops; it needs `adb` on
the desktop, either on `PATH`, via `ANDROID_HOME`/`ANDROID_SDK_ROOT`, in the
standard SDK location, or through the `ADB` environment variable.

### Manual mode

Turn on **Manual host and ports** for custom networks such as Tailscale, a
router that blocks broadcast, or an older desktop without discovery. The
advanced fields appear:

| Field | Default | Notes |
| --- | --- | --- |
| Desktop address | empty | Hostname/IP or WebSocket base URL, e.g. `192.168.1.20` or `100.x.y.z`; loopback addresses use TCP for IMU |
| IMU port | `39101` | Headset mode only; must match `phone.imu_port` |
| Video port | `8765` | Headset mode only; must match `phone.video_port` |
| Camera port | `8766` | Camera mode only; must match `phone.camera_port` |
| Sensor Hz | `120` | Headset mode only; 10–400 |
| Pairing token | empty | Legacy/manual shared token; must match `phone.token` if one is set. Paired tokens are managed automatically and do not need to be typed here |

Manual mode still uses the normal per-desktop paired token when one exists and
can still trigger the six-digit pairing flow; the typed token is only for older
desktops that use a fixed `phone.token`.

### Controls and status

| Control | Default | Notes |
| --- | --- | --- |
| Mode | Headset | **Headset** displays stereo video; **Camera** uploads the selected phone camera. Changing mode while connecting or streaming stops the current stream |
| Camera | Rear | Camera mode only: **Rear** or **Front** selector; changing it selects that camera's catalog (scanned on first use) and reloads its remembered Resolution/FPS choices |
| Resolution | best supported | Camera mode only; populated from the selected camera's standard and high-speed sizes intersected with its H.264 encoder limits; the shared ladder preference applies (1080p240 first) |
| FPS | best supported | Camera mode only; populated per resolution and selected camera from Camera2 AE/high-speed ranges and encoder limits; 240 is preferred when supported |
| Manual host and ports | off | Off: automatic discovery. On: shows the advanced fields above |

The status card uses a single-column layout with a desktop status line under
the mode toggle. In automatic mode it shows the remembered desktop and route
(`USB` or `Wi‑Fi/LAN`), or the discovery hint before the first connection; in
manual mode it shows the entered host. Once streaming is healthy the panel
hides itself and a compact status pill stays at the top with the same status
messages; tap the video or the pill to reopen it, and tap outside the card or
the close button to hide it again. The help text under the controls changes
between Headset and Camera modes.

On Android 17+, accept the **Nearby devices** permission prompt before starting;
discovery, pairing and streaming all need it. **Camera** mode additionally asks
for camera permission on first use.

In **Headset** mode the app starts the sensor listeners on a dedicated thread
(UDP `39101` for LAN, or length-prefixed TCP `39101` on USB/loopback), connects
to `ws://<desktop>:<video-port>/video?token=…`, sends a `hello` with the phone
model and screen size, reads the desktop's `welcome`, configures either
MediaCodec or the JPEG decoder for the announced codec, and displays the stereo
video full-screen.

For H.264, HEVC and AV1 the phone prefers a hardware-accelerated `MediaCodec`
decoder and configures it for realtime priority, a 90 Hz operating rate and the
API 30+ low-latency mode. The decoder renders into the display `Surface`, so
decoded frames never touch a `Bitmap` and are composed directly by the display
pipeline. It is driven from one worker thread, keeps at most three queued
frames, drops late non-keyframes when it falls behind, and lets a keyframe reset
a full queue. MediaCodec presentation timestamps come from the desktop's sender
timestamp rather than local arrival time, so decode scheduling cannot reorder
frames. It extracts SPS/PPS/VPS from the keyframe when the desktop did not send
`csd`. If the phone has no decoder for the negotiated codec, or the decoder
rejects the stream, the app sends `video_fallback` and switches to JPEG without
reconnecting. The recorded CI emulator test uses CPU `libx264` H.264, so this
MediaCodec path is exercised without an NVIDIA GPU; on a desktop with NVENC the
same path receives HEVC/AV1 instead.

The JPEG path uses one decode worker with a latest-frame queue: if decoding
falls behind, older frames are dropped instead of building latency. Bitmaps are
reused through a small pool, decoded as `RGB_565`, and released back to the
renderer after drawing. The activity asks for the highest refresh rate the
display reports and logs decode and display FPS separately, so a 90 FPS stream
can be checked against the panel's actual refresh rate. Smaller per-eye sizes,
a lower JPEG quality or a hardware codec are the first controls if the phone
cannot keep up.

## Camera mode

Choose **Camera** in the mode selector. The **CAMERA** row offers **Rear** and
**Front** buttons; choosing one resolves that Camera2 lens (`LENS_FACING_BACK`
or `LENS_FACING_FRONT`) and loads its own **Resolution** and **FPS** catalog.
Catalogs are cached per Camera2 ID: the selected camera is scanned on first
use by enumerating its `StreamConfigurationMap` standard sizes and minimum
frame durations, its high-speed video sizes and FPS ranges, the AE available
target FPS ranges, and every H.264 encoder's `VideoCapabilities`. Only
combinations that both that camera and an encoder support are listed. The
best supported mode is selected by default, preferring the shared
ladder (1920×1080 at 240 FPS, then 1280×720 at 240 FPS, 1080p120, 720p120,
1080p90, 720p90, and so on) and otherwise the highest supported
resolution/frame rate. Resolution and
FPS choices are remembered separately for the rear and front cameras, and the
last selected facing is restored on launch (falling back to **Rear** if `Front`
is no longer present). If the phone has no front camera, choosing **Front**
shows a message and keeps the rear camera.

Tap **Start** in automatic mode to discover/pair with the desktop as described
above, or enable manual mode and enter the host, camera port and token. The app
requests camera permission on first use, opens the selected camera and connects
to `ws://<desktop>:<camera-port>/camera?token=…`. Changing the rear/front
selector, resolution or FPS while a camera stream is running stops the current
upload and restarts it with the new camera/mode, reusing the resolved desktop
and token. The selected target is tried first; if it cannot be opened the app
walks the shared ladder from the closest lower-or-equal entry and finally
accepts the best mode the camera supports. A manual selection is never replaced
by a higher resolution or frame rate. The app uses a Camera2 constrained
high-speed session when the device only exposes the requested rate there. It
prefers a fixed high-speed range such as `[120, 120]` over a variable one such
as `[30, 120]`; if the HAL still rejects the high-speed session, the app
retries the remaining ladder with standard capture instead of reconnecting to
the same failing mode. The desktop's `camera_welcome` supplies the session id
and bitrate, so quality can be tuned from the desktop settings without editing
the phone; resolution, frame rate and camera facing are chosen entirely by the
phone and reported back in `camera_hello` (`camera_id` plus `camera_name` such
as `… rear camera` or `… front camera`).

The encoder runs in CBR (falling back to VBR if the encoder rejects CBR), keeps
one keyframe per second and sends Annex-B access units. Only the newest frames
are queued; when the socket falls behind, the queue is cleared and the app asks
the encoder for a keyframe so the desktop decoder never receives a broken
reference chain. The status line shows the Camera2 ID, selected resolution,
frame rate, bitrate and sensor rotation.

Camera mode also keeps streaming when the phone screen turns off or the app is
sent to the background. Starting the camera upload starts a foreground service
(`CameraService`, foreground type `camera`) with a low-importance ongoing
notification, a partial wake lock and a high-performance Wi-Fi lock; the
activity clears `FLAG_KEEP_SCREEN_ON` in Camera mode so the screen may sleep.
Android 13+ may hide the notification if `POST_NOTIFICATIONS` is denied, but
the foreground service still runs. Stopping the stream, switching to Headset
mode or destroying the activity stops the service and releases the wake and
Wi-Fi locks. Headset mode keeps the display awake because the viewer is looking
at it.

Camera and Headset modes share the same automatic discovery, paired desktop
identity, token and manual host/ports. Camera mode additionally remembers the
selected facing and its resolution/FPS per camera. Only the active camera stays
open: while the phone streams fresh frames, the desktop releases its local
camera; when the stream stops, the desktop reopens the local camera in the
background. Tap **Stop** or switch back to **Headset** to release the phone
camera and let the desktop fall back (with a short gap while the local device
opens).

The app reports its device name, Camera2 camera ID and a human-readable camera
name in the handshake, next to an approximate horizontal FOV derived from the
lens focal length and sensor size. The ID lets the desktop keep a separate
chessboard calibration per phone camera in `camera.phone_calibration_file`
(default `phone_calibrations.json`); a stored profile takes precedence over the
reported FOV. Run **Tools → Calibrate phone camera…** on the desktop while the
phone is streaming in Camera mode. Keep the phone near the webcam's position
and orientation; the configured `camera.position` and `camera.rotation` still
define where the tracking camera sits in play space.

For 1080p240, 720p240, 1080p120 or 720p120, connect over USB. With USB debugging enabled
and the desktop's `adb reverse` bridge running, automatic discovery selects the
USB route and forwards the camera WebSocket port, so no address is needed.
Alternatively enable **USB tethering** and **USB tethering internet sharing** on
the phone and enter the tether adapter's desktop address in manual mode (or
allow LAN broadcast discovery over the tether interface). Raise
`phone.camera_bitrate_mbps` (desktop **Settings → Phone**) to 60–80 Mbps when
the wired link allows it; 40 Mbps is the default. The headset stream has its
own `phone.bitrate_mbps` setting.

The settings panel hides 1.5 seconds after a clean start (2 seconds in Camera
mode). Tap the video to show it again; tap once more to hide it. The hardware
back button stops streaming and returns to the settings panel. A second back
press leaves the app.

In Headset mode the display stays awake while the activity is in front. In
Camera mode the display may turn off (the foreground service and wake locks
keep the upload running). The requested orientation is sensor landscape, so
flipping the phone 180° changes `Surface.ROTATION_*` between `1` and `3`; the
desktop uses that value to keep the view upright in Headset mode.

## Automated launch

The activity accepts intent extras so it can be driven by the emulator E2E or
by a phone automation script:

| Extra | Type | Effect |
| --- | --- | --- |
| `manual` | boolean | Force manual connection mode; on by default when `host` is supplied unless `manual=false` is passed explicitly |
| `host` | string | Manual desktop address or WebSocket base URL (implies manual mode; before the app resolves discovery) |
| `mode` | string | `headset` (default) or `webcam` |
| `imu_port` | int | Manual-mode IMU port |
| `video_port` | int | Manual-mode video WebSocket port |
| `camera_port` | int | Manual-mode phone camera WebSocket port |
| `camera_facing` | string | Camera-mode lens: `front` or `rear`/`back` (anything other than `front` selects rear) |
| `camera_id` | string | Camera2 camera ID; resolves its lens facing when `camera_facing` is absent |
| `camera_width` | int | Camera-mode resolution width (e.g. `1280`); mapped to the closest supported mode of the selected camera |
| `camera_height` | int | Camera-mode resolution height (e.g. `720`); mapped to the closest supported mode |
| `camera_fps` | int | Camera-mode frame rate (e.g. `60`); mapped to the best supported rate |
| `sensor_hz` | int | Requested sensor rate, 10–400 |
| `token` | string | Legacy/manual pairing token |
| `autostart` | boolean | Run the same action as tapping **Start** 600 ms after the activity opens |

Values are saved to shared preferences before autostart. Without `host` or
`manual=true`, autostart uses automatic discovery (and may show the desktop
chooser or six-digit pairing prompts if the device is not already paired).
Example manual launch:

```bash
adb shell am start -S -n dev.openvrcardboard.phone/.MainActivity \
  --es host 192.168.1.20 --ei imu_port 39101 --ei video_port 8765 \
  --ei sensor_hz 60 --es token my-token --ez autostart true
```

Automatic discovery launch (no host):

```bash
adb shell am start -S -n dev.openvrcardboard.phone/.MainActivity \
  --ez autostart true
```

Camera mode from an automation script (rear camera):

```bash
adb shell am start -S -n dev.openvrcardboard.phone/.MainActivity \
  --es mode webcam --es host 192.168.42.1 --ei camera_port 8766 \
  --ei camera_width 1280 --ei camera_height 720 --ei camera_fps 60 \
  --es token my-token --ez autostart true
```

Front camera with automatic discovery:

```bash
adb shell am start -S -n dev.openvrcardboard.phone/.MainActivity \
  --es mode webcam --es camera_facing front --ez autostart true
```

Logcat uses the tag `OpenVRCardboard`. A healthy session logs the IMU setup,
`Video connected`, the stream dimensions, and periodic decode/display FPS and
`displayed N video frames` lines. The emulator harness uses those lines,
together with screenshots, to prove that the game is actually being displayed.

## Desktop-side checklist

1. `phone.discovery_enabled` is true (default) and the phone and desktop are on
   the same LAN; for USB, `phone.usb_bridge` is true (default), `adb devices`
   shows the phone as `device`, and `adb reverse --list` shows `tcp:39103`,
   `tcp:39101`, `tcp:8765` and (when camera mode is enabled) `tcp:8766`.
   Enable `phone.video_enabled` and `phone.stream_on_launch`, or press
   **Start phone video** / use `--video`.
2. Firewall rules allow inbound UDP and TCP `39103` (discovery and pairing),
   UDP and TCP `39101` (IMU and clock sync), TCP `8765` (video) and TCP `8766`
   (phone camera) on the private network.
3. The router does not isolate wireless clients (AP isolation).
4. `phone.capture_source` is set to `game`, `screen`, `camera`, `test` or
   `openxr` as desired. `game` streams the built-in head-tracked stereo flight
   scene and is the easiest way to check the whole chain without SteamVR or a
   webcam. `openxr` forwards the eye textures of an OpenXR application launched
   through the packaged `openvrcardboard-openxr` wrapper. The test pattern is
   useful for diagnosing the link itself.
5. `phone.width`/`height` describe one eye for stereo, not the full panel. The
   defaults produce a 2400×1080 side-by-side frame at 90 FPS.

The desktop logs the phone's first `hello`, discovery/pairing events and the
video client count. If the phone reports no desktop, check `phone.discovery_port`
and the firewall before switching to manual mode. If the status stays at
*waiting for phone*, check the IP/route and IMU port first (over USB confirm
`adb reverse --list`); if video connects but no frame appears, check TCP `8765`
and the selected capture source.

## Notes and limitations

- First-time pairing requires approval on both screens and encrypts the issued
  token with the six-digit code, but stream traffic is still plaintext
  WebSocket, UDP or TCP. Use a trusted LAN, clear paired phones you no longer
  trust, and set `phone.token` if you also have devices that share it. TLS is
  not implemented because self-signed certificates on a phone require extra
  trust-store work; add a reverse proxy with a real certificate if the stream
  crosses an untrusted network. Paired tokens are stored unencrypted in the
  desktop's `phone_peers.json` and the phone's app preferences.
- The phone contributes orientation only. Position comes from markers, hands
  or the fixed manual HMD position on the desktop. This is why a marker on the
  headset gives a much better experience than phone IMU alone.
- The app sends sensor timestamps from `SystemClock.elapsedRealtimeNanos()`.
  Gyroscope and accelerometer samples are paired by `SensorEvent.timestamp`,
  and the rotation-vector event timestamp is used for the packet, so all three
  streams share one sensor clock. Over USB the same packets are sent inside
  4-byte big-endian length frames on TCP so `adb reverse` can forward them.
  The desktop estimates the phone-to-desktop offset and reorders one sample
  before rejecting stale or duplicate data; the `TIME_PING` exchange remains
  available for diagnostics and offset candidates and uses the same framing
  over TCP.
- The APK requests `INTERNET`, `ACCESS_NETWORK_STATE`, `ACCESS_WIFI_STATE`,
  `CAMERA`, `ACCESS_LOCAL_NETWORK`, `WAKE_LOCK`, `FOREGROUND_SERVICE`,
  `FOREGROUND_SERVICE_CAMERA` and `POST_NOTIFICATIONS`. The camera permission
  is requested only when you start **Camera** mode, and Android 17+ requests
  the **Nearby devices** permission before the first LAN stream; denying it
  leaves the status panel showing why the link cannot start. The app does not
  request microphone, location or storage permissions. Camera frames are
  uploaded only after you press Start and are not recorded by the app.

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| `No desktop found` | desktop app running with **Allow phones to discover this desktop** enabled, same Wi‑Fi/Ethernet subnet, router AP isolation off, firewall allows UDP/TCP `39103`; for USB confirm `adb devices` shows `device` and `adb reverse --list` lists `tcp:39103`; or use manual mode for Tailscale/custom networks |
| Pairing prompt never appears or times out | desktop app's approval dialog is hidden behind another window, another phone is already pairing (`pair_busy`), desktop confirmation was cancelled, or Android 17 **Nearby devices** permission is missing |
| `Pairing confirmation failed` | desktop identity changed or the response did not match the displayed code; retry, and use **Tools → Forget paired phones…** if the phone keeps offering a stale token |
| `No rotation-vector sensor on this phone` | phone lacks the sensor or it is disabled in a custom ROM |
| `UDP setup failed` | malformed host/port or no network route |
| `USB TCP setup failed` | manual host is loopback or USB mode was chosen but `adb reverse tcp:39101 tcp:39101` is missing; enable the desktop USB bridge, check USB debugging, and run `adb reverse --list` |
| `Video link failed` | wrong IP/port, desktop firewall, AP isolation, missing USB reverse entry for `8765`, or Android 17 **Nearby devices** permission denied |
| Video shows but is very dark | headset brightness / capture source; check the test pattern first |
| Tracking drifts sideways | phone IMU is orientation-only; add a marker or recenter |
| View is rotated | current display rotation is sent live; make sure the phone is not locked in a fixed orientation |
| Camera mode says permission denied | grant the camera permission in Android app settings, then Start again |
| **Front** shows `Front camera is not available` | the phone has no front-facing Camera2 lens, or the selected camera is in use; switch back to **Rear** |
| Rear/front camera switch restarts the stream | expected: the app closes the current upload and starts the selected camera with its own resolution/FPS choices |
| Camera stream connects but the desktop still uses the local camera | check TCP `8766`, token, **Camera** mode selected; the desktop switches after fresh frames and falls back after `phone.camera_timeout_s` without them |
| Phone camera calibration is not offered | update the Android app, connect in Camera mode and wait for frames; older apps do not report a camera ID, so the desktop keeps using the reported FOV. Rear and front lenses have separate calibration profiles |
| Camera mode drops frames | use USB via `adb reverse` or tethering, lower `phone.camera_bitrate_mbps`, or accept a lower camera frame rate; check `frames_skipped` in the desktop status |
| Camera stream stops with the screen off or app in background | keep the camera-mode foreground notification enabled and exclude the app from aggressive OEM battery restrictions; verify `CameraService` is running in Android app settings |
| Decode/display FPS below 90 | lower `phone.width`/`height`, lower `jpeg_quality`, use 5 GHz Wi-Fi, check that the panel actually offers a 90 Hz mode, and let `phone.codec=auto` use the hardware decoder |
| `Switching to JPEG` message | the phone has no decoder for the negotiated codec or its decoder rejected the stream; this is expected on older devices and reduces bandwidth/quality rather than breaking video |
