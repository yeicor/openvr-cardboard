# OpenVR Cardboard protocol v1

This document defines every wire format used by the project. The same
definitions exist in:

- `desktop/openvrcardboard/protocol.py`
- `driver/src/protocol.h`
- `android/app/src/main/java/dev/openvrcardboard/phone/Protocol.kt`

All multi-byte fields are **little-endian**. Floats are IEEE-754 binary32 and
doubles are IEEE-754 binary64. Quaternions are stored as `(x, y, z, w)`.
Positions are metres, velocities metres/second, angular velocities radians/second
and accelerations metres/second².

## 1. UDP ports

| Port | Direction | Purpose |
| --- | --- | --- |
| 39100 | desktop → driver, driver → desktop | tracked-device state, haptics, driver status |
| 39101 | phone → desktop, desktop → phone | phone IMU and clock synchronisation (UDP; TCP on USB) |
| 39102 | OpenXR app → desktop | captured eye textures, grabs and haptics |
| 39103 | phone ↔ desktop | automatic discovery, authentication and pairing (UDP and TCP) |
| 8765 | phone ← desktop (TCP/WebSocket) | stereo video frames and control messages |
| 8766 | phone → desktop (TCP/WebSocket) | phone camera frames and control messages |
| 4242 | desktop → Monado remote driver | OpenXR device poses |

The driver binds `39100` on loopback only. The desktop app sends state to
`127.0.0.1:39100`; the driver answers haptics to the source address of the most
recent state packet. The phone IMU receiver binds `39101` on all interfaces so
a phone on the same LAN can reach it, and also listens on TCP `39101` for
length-prefixed IMU packets when a phone reaches the desktop through an `adb
reverse` USB tunnel. The discovery responder binds UDP and TCP on the same
port `39103`; the desktop's USB bridge (`adb reverse`) maps the phone's
loopback ports `39103`, `39101`, `8765` and `8766` back to the desktop's
services, which is how USB discovery works without UDP. OpenXR capture keeps
its own port `39102`. The
OpenXR links are loopback-only: the desktop sends poses to Monado's `remote`
driver and the capture shim sends per-eye images back to the desktop app.

Ports are configurable in the desktop app (`phone.discovery_port`,
`phone.imu_port`, `phone.video_port`, `phone.camera_port`,
`openxr.capture_port`) and in the driver's `default.vrsettings`
(`openvrcardboard/udp_port`). The Android app uses the default discovery port
`39103` and has its own port fields in manual mode; those must match the
desktop app. Configuration validation warns and disables discovery when
`phone.discovery_port` collides with `phone.imu_port`, `phone.video_port` or
`phone.camera_port`, or with `openxr.capture_port` while OpenXR is enabled.

## 2. UDP header

Every UDP datagram begins with a 12-byte header:

| Offset | Size | Type | Field | Value |
| --- | --- | --- | --- | --- |
| 0 | 4 | bytes | magic | ASCII `OVRC` |
| 4 | 1 | uint8 | version | `1` |
| 5 | 1 | uint8 | type | packet type |
| 6 | 2 | uint16 | flags | reserved, `0` |
| 8 | 4 | uint32 | sequence | wraps at 2³² |

Packet types:

| Type | Name | Direction |
| --- | --- | --- |
| `0x01` | `STATE` | desktop → driver |
| `0x02` | `HAPTIC` | driver → desktop |
| `0x03` | `STATUS` | driver → desktop |
| `0x20` | `IMU` | phone → desktop |
| `0x21` | `TIME_PING` | phone → desktop |
| `0x22` | `TIME_PONG` | desktop → phone |

Datagrams with a wrong magic, an unknown version, a truncated payload or
trailing bytes are dropped without a reply. The fixed-size formats are exact:
STATE is sized by its counts, HAPTIC is 28 bytes, STATUS is 32 bytes, IMU is
64 or 80 bytes, TIME_PING is 20 or 36 bytes and TIME_PONG is 28 bytes. Drivers
must ignore packets from non-loopback addresses; the desktop app must ignore
phone packets whose size does not match.

## 3. STATE (`0x01`)

Sent by the desktop app at a configurable rate (default 250 Hz). Devices that
are absent from the packet keep their last pose until the driver's pose timeout
(default 1000 ms), after which they are reported as tracking-lost.

```
header                          12 bytes
double timestamp                8
uint8  device_count             1
uint8  reserved[3]              3
float  prediction_ms            4
device_count × DevicePose      56 each
uint8  input_count              1
uint8  reserved[3]              3
input_count × ControllerInput  36 each
```

`prediction_ms` is the horizon the desktop already wants the driver to apply.
It changes per frame: the desktop derives it from the measured
capture-to-tracking age plus one processed-frame interval, scaled by
`tracking.pose_prediction_strength` (0–100%; 0 sends exactly 0 ms), and clamps
it to 0…1000 ms. Receivers reject a non-finite timestamp or non-finite pose
or controller field and clamp a non-finite or out-of-range `prediction_ms` to
0…1000 ms. The driver maps it to
`poseTimeOffset` and never predicts a second time. State packets are also
sequence-numbered: a driver
must reject duplicate or older sequences from the same sender, using signed
32-bit comparison so wraparound is handled, and may reset the comparison when
the sender address changes.

### 3.1 DevicePose (56 bytes)

| Offset | Type | Field |
| --- | --- | --- |
| 0 | uint8 | device id |
| 1 | uint8 | flags |
| 2 | uint16 | reserved |
| 4 | float[3] | position x, y, z |
| 16 | float[4] | rotation x, y, z, w |
| 32 | float[3] | linear velocity |
| 44 | float[3] | angular velocity |

Device ids:

| Id | Device |
| --- | --- |
| `0` | HMD |
| `1` | left controller |
| `2` | right controller |
| `100 + n` | generic tracker *n* (0 ≤ n < 16) |

Flags:

| Bit | Name | Meaning |
| --- | --- | --- |
| 0 | `POSE_VALID` | pose may be used |
| 1 | `CONNECTED` | device is present |
| 2 | `ORIENTATION_ONLY` | position is synthesised / not tracked |

The driver accepts up to 16 device entries and 8 input entries. Additional
entries are ignored. Device ids may be repeated in successive packets but not
inside one packet.

### 3.2 ControllerInput (36 bytes)

| Offset | Type | Field |
| --- | --- | --- |
| 0 | uint8 | device id (`1` or `2`) |
| 1 | uint8[3] | reserved |
| 4 | uint32 | buttons bitmask |
| 8 | float | trigger 0…1 |
| 12 | float | grip 0…1 |
| 16 | float | joystick x −1…1 |
| 20 | float | joystick y −1…1 |
| 24 | float | trackpad x −1…1 |
| 28 | float | trackpad y −1…1 |
| 32 | float | reserved (0) |

Button bits:

| Bit | Button |
| --- | --- |
| 0 | trigger click |
| 1 | grip click |
| 2 | application menu |
| 3 | system |
| 4 | A |
| 5 | B |
| 6 | trackpad click |
| 7 | joystick click |
| 8 | trackpad touch |
| 9 | trigger touch |
| 10 | joystick touch |
| 11 | grip touch |
| 12 | X |
| 13 | Y |
| 14 | D-pad up |
| 15 | D-pad down |
| 16 | D-pad left |
| 17 | D-pad right |
| 18 | select |
| 19 | start |

## 4. HAPTIC (`0x02`)

The driver forwards SteamVR haptic events to the source of the last STATE packet.

```
header                  12 bytes
uint8  device_id         1
uint8  reserved[3]       3
float  amplitude         4
float  frequency_hz      4
float  duration_seconds  4
```

Total: 28 bytes. `device_id` is `1` or `2`. The desktop receiver drops packets
with another device id or with a non-finite amplitude, frequency or duration.
The desktop app may use valid events to drive gamepad rumble. Events with a
zero amplitude are ignored.

## 5. STATUS (`0x03`)

Sent by the driver once per second after it has received at least one STATE
packet, so the desktop app can display driver health.

```
header                  12 bytes
uint32 protocol_version  4
uint32 device_count      4
uint32 uptime_ms         4
uint32 state_packets     4
uint32 parse_errors      4
```

Total: 32 bytes.

## 6. IMU (`0x20`)

Sent by the Android app at sensor rate (default 120 Hz, configurable).

```
header                        12 bytes
double timestamp              8   phone elapsedRealtimeNanos / 1e9
float  quaternion[4]          16  x, y, z, w (TYPE_ROTATION_VECTOR)
float  gyroscope[3]           12  rad/s, device frame
float  linear_acceleration[3] 12  m/s², device frame, gravity removed
uint8  tail                   1   accuracy (bits 0–1) | screen rotation (bits 2–3)
uint8  reserved[3]            3
```

Total: 64 bytes, or 80 bytes with a pairing token. The desktop drops IMU
packets with any other length or with a non-finite timestamp or vector.

When the phone has a paired bearer token it appends a 16-byte authenticator
after the reserved bytes: the first 16 bytes of `SHA-256(token UTF-8)`. The
desktop keeps a `TokenRegistry` containing every token issued through pairing,
and accepts a packet when any registered token matches. When no phone has been
paired yet the registry is empty, so no authenticator is sent and the desktop
accepts the 64-byte form; once any token is registered, IMU packets whose
authenticator is missing or wrong are rejected.

### 6.1 TCP transport over USB

`adb reverse` only forwards TCP, so the desktop also listens on TCP `39101`
and the USB bridge maps the phone's loopback port `39101` to it. The phone selects TCP
instead of UDP when discovery reports the USB transport or when the host is a
loopback address (`127.0.0.1`, `localhost`, `::1`) in manual mode. Each packet
on the TCP stream is framed as a 4-byte **big-endian** unsigned length
followed by the exact UDP-format packet bytes (whose own header stays
little-endian). `TIME_PONG` replies use the same framing in the reverse
direction. Maximum accepted frame size is 4096 bytes; a malformed length
closes that client connection. Authentication is identical to UDP.

The quaternion describes the orientation of the phone in the Android world
frame. The desktop app removes the orientation captured at the last recenter
and maps the Android world frame (X east, Y north, Z up) to OpenVR play space
(X right, Y up, -Z forward) with a −90° rotation around X. The device axes stay
+X right, +Y up the screen and +Z out of the screen, matching OpenVR HMD axes.

Tail byte fields:

| Bits | Field | Meaning |
| --- | --- | --- |
| 0–1 | `accuracy` | `0` unreliable, `1` low, `2` medium, `3` high |
| 2–3 | `screen_rotation` | Android `Surface.ROTATION_*`: 0, 1 (+90° Z), 2 (180°), 3 (−90°) |
| 4–7 | reserved | `0` |

The screen rotation is applied around the phone's screen normal before the
recenter reference is removed. The phone must send the rotation of its current
display, not a fixed value. See `docs/ARCHITECTURE.md` for the recenter math.

## 7. Clock synchronisation

### TIME_PING (`0x21`), phone → desktop

```
header              12
double client_time   8    phone elapsedRealtimeNanos / 1e9
auth[16]            16    only when a pairing token is set
```

The authenticator is the same `SHA-256(token)` prefix as for IMU packets and
is checked against the same `TokenRegistry`. The desktop drops unauthenticated
pings without replying when a token is required; over TCP the ping and pong
packets are wrapped in the 4-byte length frames described in section 6.1.

### TIME_PONG (`0x22`), desktop → phone

```
header              12
double client_time   8    copied from the ping
double server_time   8    desktop monotonic seconds at reception
```

The phone computes `offset = server_time - (client_time + rtt / 2)` from a
number of samples and can use the median offset to stamp IMU packets in
desktop time. Ping and pong packets with non-finite timestamps or unexpected
lengths are ignored. The desktop does not depend on that: `PhoneImuReceiver` estimates
its own robust phone-to-desktop offset from the minimum observed one-way delay
and the `TIME_PING` candidates, converts every sensor timestamp to desktop
monotonic time, and buffers one sample for up to 20 ms to undo network
reordering. Samples that are stale, duplicated or older than the newest
accepted timestamp are discarded. A sender change resets the offset and
reorder state.

## 8. Phone video WebSocket

The desktop app hosts a WebSocket server (default `ws://0.0.0.0:8765/video`).
Only binary frames carry video. Text frames carry JSON control messages.

- The phone connects to `/video`, optionally with `?token=<pairing token>`.
  The desktop accepts any paired phone token from its `TokenRegistry`; when the
  registry is empty no token is required.
- The desktop immediately sends a `welcome` message describing the stream.
- Depending on `phone.codec`, the desktop sends JPEG frames, or H.264/HEVC/AV1
  access units encoded by NVIDIA NVENC. H.264 can instead run on the CPU
  through `libx264` when `phone.encoder` is `x264` (or when H.264 is requested
  and NVENC H.264 is unavailable). Without a usable encoder or ffmpeg it always
  uses JPEG, so CI and non-GPU machines keep working.
- Frames are dropped per client when the socket is backed up; the newest frame
  wins rather than queueing latency.
- The phone sends `hello` after the socket opens and may send `ping` or
  `video_fallback`.
- The desktop may request a sensor recenter with `recenter`, and announces a
  mid-stream codec change with `video_config`.

### 8.1 Binary video frame

```
offset 0   uint8  kind = 0x01
offset 1   uint8  layout (0 mono, 1 side-by-side, 2 top-bottom)
offset 2   uint16 width  (pixels, complete frame)
offset 4   uint16 height (pixels, complete frame)
offset 6   uint16 flags
offset 8   uint32 frame sequence
offset 12  double capture time (desktop monotonic seconds)
offset 20  payload
```

Total header: 20 bytes. `width` and `height` always describe the complete
encoded frame. Frames with an unknown layout, zero dimensions or a non-finite
timestamp are rejected. A mono layout means the phone duplicates the image to both eyes.
Side-by-side and top-bottom mean the full frame is already a stereo pair and
the phone displays it across the full panel (one eye per half). The desktop
configuration stores per-eye dimensions for stereo layouts and multiplies them
by two when it encodes the frame.

Flags:

| Bits | Field | Meaning |
| --- | --- | --- |
| 0–2 | codec | `0` JPEG, `1` HEVC, `2` AV1, `3` H.264 |
| 3 | `KEYFRAME` | payload starts an independent (key) frame |
| 4 | `CONFIG` | payload carries codec configuration, not a display frame |
| 5–15 | reserved | `0` |

JPEG payloads are ordinary baseline/progressive JPEG. H.264 and HEVC payloads
are Annex-B access units (start codes, SPS/PPS/VPS included in keyframes). AV1
uses IVF temporal units; the phone reconstructs the OBUs and the sequence
header. The desktop caches the most recent keyframe and sends it immediately
after `welcome`, so a phone that connects mid-stream can start decoding without
waiting for the next periodic keyframe.

### 8.2 Control JSON

Phone → desktop:

```json
{"type":"hello","protocol":2,"name":"Example Phone","width":2400,"height":1080,"sensor_hz":200}
{"type":"ping","t":123.456}
{"type":"stats","fps":58.2,"decode_ms":7.1}
{"type":"video_fallback","reason":"no av1 decoder on this phone"}
```

`video_fallback` asks the desktop to switch the whole session to JPEG. The
phone sends it when it has no MediaCodec decoder for the negotiated codec or
when its hardware decoder rejects the stream; the desktop then closes the
encoder, re-broadcasts a JPEG `video_config` and continues streaming. This keeps
low-end phones usable without reconnecting.

Desktop → phone:

```json
{"type":"welcome","protocol":2,"session":"a4f2","video":{"codec":"hevc","layout":"sbs","width":2400,"height":1080,"per_eye_width":1200,"per_eye_height":1080,"fps":120,"quality":65,"bitrate_mbps":40.0,"csd":"AAAA...","lens":{"lens_separation_mm":63.0,"eye_screen_distance_mm":45.0,"screen_width_mm":0.0,"screen_height_mm":0.0,"fov_deg":90.0,"distortion_k1":0.0,"distortion_k2":0.0,"chromatic_aberration":0.0,"image_scale":1.0,"eye_offset_x":0.0,"eye_offset_y":0.0,"overscan":0.0}}}
{"type":"video_config","codec":"jpeg","csd":""}
{"type":"pong","t":123.456}
{"type":"recenter"}
{"type":"error","message":"invalid pairing token"}
```

`width` and `height` are the complete stereo frame, while `per_eye_width` and
`per_eye_height` are the configured per-eye values. `csd` is base64
codec-specific data (H.264 SPS/PPS, HEVC VPS/SPS/PPS, or the AV1 sequence
header) and may be empty; `HardwareVideoDecoder` extracts parameter sets from
the first keyframe when needed. `lens` carries the Cardboard lens and panel
geometry so the phone can align the two eye images without rebuilding the app.

Unknown JSON fields and message types must be ignored for forward compatibility.

## 9. Phone camera WebSocket

The desktop app hosts a second WebSocket server (default
`ws://0.0.0.0:8766/camera`) for the Android app's **Camera** mode. The phone
captures its selected rear or front camera, encodes H.264 with MediaCodec and
uploads Annex-B access units. The desktop decodes them with the optional
CUDA/NVDEC + fused-kernel backend when available, otherwise with its bundled
ffmpeg decoder, and exposes decoded frames (including precomputed gray,
detection and inference planes) to the tracking loop. Only one phone is accepted
at a time; a new authenticated connection replaces the old one.

- The phone connects to `/camera`, optionally with `?token=<pairing token>`.
  The token is checked against the
  same `TokenRegistry` used for IMU and video (all paired phone tokens), and is
  unnecessary when the registry is empty.
- The desktop immediately sends `camera_welcome` with the preferred stream
  parameters and the configured bitrate.
- The phone replies with `camera_hello`, then starts sending binary frames.
- The desktop may send `camera_request_keyframe` when its decoder needs a new
  reference frame.

`camera_welcome` (desktop → phone):

```json
{"type":"camera_welcome","protocol":1,"session":"a4f2","codec":"h264","bitrate_mbps":40.0}
```

The phone chooses its camera (rear or front), resolution and frame rate
locally from the modes that selected camera and an H.264 encoder support. The
selected target is tried first, followed by the shared ladder (1080p240,
720p240, 1080p120, 720p120, 1080p90, 720p90, 1080p60, 720p60, 1080p30, 720p30) without
exceeding the selected resolution or frame rate; if none of those modes can
be opened it keeps the best available mode. Unknown fields in
`camera_welcome` must be ignored.

`camera_hello` (phone → desktop):

```json
{"type":"camera_hello","protocol":1,"name":"Example Phone","device":"Example Phone","camera_id":"0","camera_name":"Example Phone rear camera","width":1280,"height":720,"fps":120,"codec":"h264","rotation":90,"hfov_deg":66.5,"bitrate_mbps":40.0}
```

`bitrate_mbps` on the phone is advisory. `device` and `camera_id` identify the
Camera2 device and lens; together they form the stable calibration key
`phone:<device>:<camera_id>`. `camera_name` is a human-readable label used in
the calibration dialog (rear and front lenses report distinct names and ids,
for example `… rear camera` and `… front camera`). A hello without
`camera_id` keeps using the FOV estimate and cannot be calibrated per camera.
`hfov_deg` is optional; when
present and between 10° and 150° the desktop uses it to build the pinhole
camera model for marker and body tracking at the streamed resolution instead
of assuming the local webcam's calibration. A stored calibration for the
camera key takes precedence over `hfov_deg`. `camera_stats` messages are
accepted for logging, and `ping` is answered with `pong`.

### 9.1 Binary camera frame

```
offset 0   uint8   magic "O"
offset 1   uint8   magic "V"
offset 2   uint8   magic "R"
offset 3   uint8   magic "C"
offset 4   uint8   version = 1
offset 5   uint8   type = 0x30
offset 6   uint16  flags (bit 0 = keyframe)
offset 8   uint32  frame sequence
offset 12  double  capture time (Android elapsedRealtime seconds)
offset 20  uint32  width
offset 24  uint32  height
offset 28  bytes   Annex-B H.264 access unit
```

Total header: 28 bytes. The payload is one encoded access unit starting with
`00 00 00 01` (or `00 00 01`) start codes. Keyframes include SPS/PPS. The
desktop drops malformed headers (including non-finite timestamps), rejects
implausible dimensions and rebuilds the decoder when the resolution changes.
A zero capture time is accepted as an untimed sentinel, and unusable capture
times fall back to the frame arrival time. It requests a keyframe after a decode
error, so a lost reference frame does not permanently corrupt the picture.

### 9.2 Tracking integration

Only the active camera is kept open. `CameraRouter` serves a phone frame while
one arrived within `phone.camera_timeout_s` (default 0.5 s); while fresh phone
frames arrive it stops the local camera, releasing the USB/device resources it
holds. When the phone goes stale, the router reopens the local camera on a
background thread so the tracking loop is not blocked by device startup. There
is a short tracking gap while the local camera reopens; switching back to the
phone releases the local camera again. The router's statistics expose the
active source, phone connection state and dropped frame counts.

The desktop decodes the H.264 upload with the CUDA/NVDEC extension when
available (one fused preprocessing kernel into pinned zero-copy buffers) or
with ffmpeg in low-delay mode as the fallback. Both keep a small bounded FIFO
of decoded frames with sequence numbers. The tracking worker wakes on the next
sequence instead of polling the newest frame, so a network or MediaCodec burst
at 240 FPS is consumed in order without being conflated; if tracking falls far
behind, the oldest pending frames are discarded to keep latency bounded.
Marker corner preparation and PnP/EKF solving run as two pipelined stages, and
preview overlay scene recording and mirroring run on a separate worker so they
cannot stall tracking; the Qt preview paints the vector scene natively. The CUDA
path requests BGR only at `ui.preview_fps` and the
MediaPipe RGB plane only at `tracking.mediapipe_max_fps` while hands/body
tracking is enabled; gray, detection gray and brightness stay full-rate.

Phone intrinsics are resolved in this order: a stored calibration for the
reported `phone:<device>:<camera_id>` key (scaled to the streamed resolution),
then the reported `hfov_deg`, then the local camera model. Stored calibrations
live in `camera.phone_calibration_file` (default `phone_calibrations.json`) and
are written by **Settings → Phone → Calibrate phone camera…**.

## 10. Discovery and pairing

Discovery and pairing share port `39103`: UDP for LAN broadcast discovery and
TCP for discovery, token authentication and first-time pairing. All TCP
control messages are UTF-8 JSON objects terminated by a newline (`\n`), with a
16 KiB limit per line. Unknown message types receive an `error` reply.

### 10.1 Finding a desktop

LAN discovery (phone → desktop broadcast, UDP):

```json
{"type":"ovrc_discover","protocol":2,"phone_id":"<phone-id>"}
```

A responding desktop sends a `desktop_info` datagram back to the source:

```json
{"type":"desktop_info","protocol":2,"desktop_id":"<32-hex>","desktop_name":"Hostname","control_port":39103,"imu_port":39101,"video_port":8765,"camera_port":8766,"paired":false}
```

`paired` reports whether `phone_id` is already in the desktop's
`PairingStore`. Desktop and phone ids are persistent random identifiers
(desktop: 16 random bytes as hex, stored with its trusted peers; phone: a UUID
stored in SharedPreferences).

USB discovery uses the loopback path instead: the phone connects to
`127.0.0.1:39103` and sends the same probe as a JSON line with `type` set to
`discover`:

```json
{"type":"discover","phone_id":"<phone-id>"}
```

The reply is the same `desktop_info` object. The desktop's optional USB bridge
runs `adb reverse tcp:<port> tcp:<port>` for the discovery port, IMU port,
video port and (when phone camera mode is enabled) camera port on every
connected ADB device, re-applying missing mappings and removing them on
shutdown. ADB reverse supports TCP only, which is why the IMU transport also
has a TCP mode (section 6.1). The phone tries the USB probe first and otherwise
broadcasts the UDP probe on every non-loopback interface's broadcast address
and `255.255.255.255` until a reply arrives or its discovery timeout expires.
If a desktop is found over both paths, USB is preferred.

### 10.2 Token authentication

After discovery the phone sends its stored bearer token for that `desktop_id`
over TCP:

```json
{"type":"auth","phone_id":"<phone-id>","desktop_id":"<desktop-id>","nonce":"<hex>","proof":"<hex>"}
```

`nonce` is a random hex challenge. `proof` is the hex HMAC-SHA256 of
`ovrc-auth|<phone_id>|<desktop_id>|<nonce>` keyed with the token's UTF-8 bytes
(the same token used in WebSocket query strings and the IMU authenticator).
On success the desktop answers with `desktop_info` plus `"type":"auth_ok"`. If
the phone is unknown, the token is wrong, or the request is malformed, the
desktop answers:

```json
{"type":"pair_required","protocol":2,"desktop_id":"<desktop-id>","desktop_name":"Hostname","control_port":39103}
```

and the phone starts pairing. Failed authentication never reveals whether a
particular `phone_id` is known.

### 10.3 First-time pairing

The phone generates a fresh random six-digit code (leading zeroes preserved)
and a 16-byte random nonce, then asks the user to approve the desktop while
the desktop asks its user to compare the same grouped code:

```json
{"type":"pair_request","protocol":2,"phone_id":"<phone-id>","phone_name":"Phone model","desktop_id":"<desktop-id>","nonce":"<32-hex>","code":"123456"}
```

The desktop shows `phone_name` and the source address in a confirmation dialog
with the code split as `123 456`. Pairing is rejected unless the desktop user
clicks **Pair**; it returns `{"type":"pair_denied","message":"pairing declined"}`
when refused. A second request while one is awaiting approval returns
`pair_busy`. Pair requests are rate-limited per source address.

After approval the desktop generates a random bearer token (32 bytes, 64 hex
characters) and a second 16-byte nonce `nonce2`. It derives a one-time key with
PBKDF2-HMAC-SHA256 over the six-digit code using the raw bytes of the phone's
`nonce` as salt, 120,000 iterations and a 32-byte output. The token's UTF-8
bytes are XORed with a keystream formed by concatenating
`HMAC-SHA256(key, "ovrc-token|<nonce2>|<counter>")` for `counter` 0, 1, …;
the result is sent as hex. The response is:

```json
{"type":"pair_response","protocol":2,"desktop_id":"<desktop-id>","desktop_name":"Hostname","nonce":"<nonce2-hex>","token":"<cipher-hex>","proof":"<hex>"}
```

where `proof` is the hex HMAC-SHA256, keyed with the derived key, of
`ovrc-pair-response|<phone_id>|<desktop_id>|<nonce>|<nonce2>|<cipher_hex>`.
The phone verifies `proof` in constant time, decrypts the token, checks it is
1–256 characters, and returns its confirmation:

```json
{"type":"pair_confirm","proof":"<hex>"}
```

`proof` is the HMAC-SHA256 under the derived key of
`ovrc-pair-confirm|<phone_id>|<desktop_id>|<nonce>|<nonce2>`. Only after this
verification does the desktop persist the peer and add its token to the live
`TokenRegistry`. It answers:

```json
{"type":"pair_ok","protocol":2,"desktop_id":"<desktop-id>","desktop_name":"Hostname","control_port":39103,"imu_port":39101,"video_port":8765,"camera_port":8766,"paired":true}
```

Any invalid request, failed proof or lost connection yields `pair_denied` or
`error` and leaves the trusted-peer list unchanged. Approval has finite socket
and dialog timeouts so a silent peer cannot block pairing forever.

### 10.4 Peer storage and live tokens

The desktop keeps its `desktop_id`, `desktop_name` and trusted peers in
`phone_peers.json` next to `config.json`:

```json
{
  "version": 1,
  "desktop_id": "<32-hex>",
  "desktop_name": "Hostname",
  "peers": {
    "<phone-id>": {"token": "<token>", "name": "Phone model", "paired_at": 1700000000.0}
  }
}
```

The phone stores trusted desktops in SharedPreferences JSON keyed by
`desktop_id` with their name and token, plus its own `phone_id`. Re-pairing a
known `phone_id` replaces its token.

The desktop's `TokenRegistry` contains every paired peer token. It is shared
by the IMU receiver (UDP and TCP), the video WebSocket server and the
phone-camera WebSocket server, and is refreshed immediately when a pairing
completes or **Forget paired phones** clears the peer store. An empty registry
means no phone has been paired yet, so tokenless connections are accepted until
the first pairing.

The six-digit code protects the token while it travels over the LAN, and
requiring approval on both screens prevents a silently accepted pairing.
It is not a replacement for TLS: an attacker who records a pairing exchange
can attempt an offline search over the one million codes, and video/IMU
streams remain plaintext. Use pairing on trusted networks.

## 11. Configuration files

The desktop app writes `config.json` (see `desktop/openvrcardboard/config.py`). The
driver reads `openvrcardboard` keys from SteamVR's merged settings. The Android app
stores its settings in `SharedPreferences`.

Defaults shared by all components:

| Setting | Default |
| --- | --- |
| driver UDP port | 39100 |
| phone IMU UDP/TCP port | 39101 |
| phone discovery UDP/TCP port | 39103 |
| phone discovery and USB bridge | enabled (`discovery_enabled true`, `usb_bridge true`) |
| video WebSocket port | 8765 |
| phone camera WebSocket port | 8766 |
| phone camera bitrate | 40 Mbps |
| phone camera fallback timeout | 0.5 s |
| OpenXR remote-driver port | 4242 |
| OpenXR capture port | 39102 |
| state rate | 250 Hz |
| pose timeout | 1000 ms |
| video layout | `sbs` |
| video per-eye size | 1200 × 1080 |
| video FPS target | 120 |
| video codec | `auto` (HEVC NVENC, then AV1, H.264, JPEG) |
| video encoder | `auto` (NVENC, or CPU `x264` for explicit H.264) |
| video bitrate | 40 Mbps |
| keyframe interval | 1 s |
| JPEG quality (fallback) | 65 |
| Android sensor rate | 120 Hz |
| pairing proof work factor | PBKDF2-HMAC-SHA256, 120,000 iterations |
