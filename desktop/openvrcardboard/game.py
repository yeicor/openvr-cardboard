"""Built-in head-tracked stereo game used by the phone video pipeline.

The game is a small deterministic flight scene: rings rush toward the player,
stars stream past and a HUD reports score and speed. It is intentionally
dependency-free (NumPy + Pillow) and renders one view per eye, so the Android
app receives true stereo video rather than a duplicated mono frame.

The desktop passes a ``view_provider`` returning :class:`GameInput`. Phone
orientation is treated as relative to the first sample (auto-recenter), and a
left gamepad stick/trigger steers and boosts the flight. Without a phone or
gamepad the camera drifts gently so the scene is always alive.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .mathutil import inverse, multiply, normalize, to_euler_zyx_deg
from .video import VideoSource

Vec3 = tuple[float, float, float]


@dataclass(slots=True)
class GameInput:
    """Latest input snapshot consumed by the demo game."""

    orientation: Optional[np.ndarray] = None
    steer_x: float = 0.0
    steer_y: float = 0.0
    trigger: float = 0.0


def _clamped(value: float, low: float, high: float) -> float:
    """Clamp an axis value to *low..high*; non-finite samples yield neutral."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return low if number < low else high if number > high else number


def _finite_quaternion(value) -> Optional[np.ndarray]:
    """Return a normalized orientation, or ``None`` for malformed samples."""
    if value is None:
        return None
    try:
        raw = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError):
        return None
    if raw.size != 4 or not bool(np.all(np.isfinite(raw))):
        return None
    return normalize(raw)


def _font(size: int, bold: bool = False):
    candidates = [
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        ),
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
        if bold
        else "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_cached_text(
    draw: ImageDraw.ImageDraw,
    xy,
    text: str,
    font,
    fill,
    anchor: Optional[str],
    cache: OrderedDict,
) -> None:
    """Draw single-line text through a mask cache with exact Pillow blending.

    The HUD redraws the same static labels every frame and the same score and
    speed strings for both eyes; caching the rasterised glyph masks avoids
    re-running FreeType while ``draw_bitmap`` applies the identical ink blend.
    Unsupported font/text combinations fall back to ``draw.text`` unchanged.
    """
    if (
        not isinstance(font, ImageFont.FreeTypeFont)
        or draw.fontmode != "L"
        or not isinstance(text, str)
        or "\n" in text
    ):
        draw.text(xy, text, font=font, fill=fill, anchor=anchor)
        return
    try:
        ink, fill_ink = draw._getink(fill)
    except Exception:
        draw.text(xy, text, font=font, fill=fill, anchor=anchor)
        return
    if ink is None:
        draw.text(xy, text, font=font, fill=fill, anchor=anchor)
        return
    start = (math.modf(xy[0])[0], math.modf(xy[1])[0])
    key = (text, id(font), anchor, ink, start)
    entry = cache.get(key)
    if entry is None:
        mask, offset = font.getmask2(
            text,
            draw.fontmode,
            None,
            None,
            None,
            0,
            anchor or "la",
            ink,
            start,
            stroke_filled=True,
        )
        entry = (mask, offset)
        cache[key] = entry
        if len(cache) > 128:
            cache.popitem(last=False)
    else:
        cache.move_to_end(key)
    mask, offset = entry
    x = int(xy[0]) + offset[0]
    y = int(xy[1]) + offset[1]
    draw.draw.draw_bitmap((x, y), mask, ink)


def _project(
    x: float,
    y: float,
    z: float,
    cy: float,
    sy: float,
    cp: float,
    sp: float,
    eye_offset: float,
    width: int,
    height: int,
) -> Optional[tuple[float, float, float]]:
    """Rotate a world point into head space with precomputed trig and project it."""
    if z <= 0.25:
        return None
    x1 = x * cy - z * sy
    z1 = x * sy + z * cy
    y1 = y * cp - z1 * sp
    z2 = y * sp + z1 * cp
    if z2 <= 0.25:
        return None
    x1 -= eye_offset
    focal = width * 0.95
    return (
        width * 0.5 + x1 * focal / z2,
        height * 0.5 - y1 * focal / z2,
        z2,
    )


class StereoGameSource(VideoSource):
    """Render the demo flight game directly in the requested stereo layout."""

    name = "game"
    stereo = True
    __test__ = False

    STAR_COUNT = 70
    RING_COUNT = 9
    # Per-frame orientation blend at 60 FPS, converted to a frame-rate
    # independent rate below.
    ORIENTATION_BLEND_RATE = 0.18 * 60.0

    def __init__(
        self,
        layout: str = "sbs",
        width: int = 640,
        height: int = 360,
        view_provider: Optional[Callable[[], GameInput]] = None,
        seed: int = 20260101,
    ):
        self.layout = layout if layout in ("mono", "sbs", "top_bottom") else "sbs"
        self.width = max(160, int(width))
        self.height = max(90, int(height))
        self.view_provider = view_provider
        self._rng = np.random.default_rng(seed)
        self._font = _font(max(12, self.height // 22), bold=True)
        self._small = _font(max(9, self.height // 38))
        self._hud = _font(max(10, self.height // 30), bold=True)
        self._background = self._make_background()
        self._stars = self._make_stars()
        self._rings = self._make_rings()
        # Iterating Python floats avoids per-element NumPy scalar creation
        # while keeping the original float64 values and rotation math.
        self._star_rows = tuple(tuple(row) for row in self._stars.tolist())
        self._ring_rows = tuple(tuple(row) for row in self._rings.tolist())
        self._reference: Optional[np.ndarray] = None
        self._yaw = 0.0
        self._pitch = 0.0
        self._steer = np.zeros(2, dtype=np.float64)
        self._trigger = 0.0
        self._started = time.monotonic()
        self._last_read = self._started
        self._frames = 0
        self._text_masks: OrderedDict = OrderedDict()
        self._hud_panel = self._make_hud_panel()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def _make_background(self) -> Image.Image:
        width, height = self.width, self.height
        horizon = int(height * 0.46)
        rows = np.arange(height, dtype=np.float32)[:, None]
        t = np.clip(rows / max(1, horizon), 0.0, 1.0)
        top = np.array([8, 12, 38], dtype=np.float32)
        mid = np.array([38, 40, 92], dtype=np.float32)
        low = np.array([16, 10, 34], dtype=np.float32)
        sky = top + (mid - top) * t
        ground_t = np.clip((rows - horizon) / max(1, height - horizon), 0.0, 1.0)
        ground = low + (np.array([4, 3, 12], dtype=np.float32) - low) * ground_t
        colors = np.where(rows < horizon, sky, ground).astype(np.uint8)
        image = Image.fromarray(
            np.repeat(colors[:, None, :], width, axis=1), mode=None
        )
        draw = ImageDraw.Draw(image)
        # Sun and horizon glow.
        draw.ellipse(
            [width * 0.62, horizon - height * 0.16, width * 0.78, horizon + height * 0.02],
            fill=(255, 158, 66),
        )
        draw.rectangle([0, horizon, width, horizon + max(1, height // 180)], fill=(255, 196, 120))
        for band in range(3):
            y = horizon + int(height * (0.04 + band * 0.035))
            draw.line([(0, y), (width, y)], fill=(45, 38, 70), width=max(1, height // 240))
        return image

    def _make_hud_panel(self) -> Optional[Image.Image]:
        """Pre-render the static HUD banner when its labels fit inside.

        The banner background and two static labels never change, so pasting
        one opaque strip replaces a rectangle fill and two glyph blends per
        eye. Narrow frames that let a label spill outside the banner fall back
        to drawing the primitives live so clipping stays pixel-identical.
        """
        width, height = self.width, self.height
        margin = max(6, width // 64)
        panel_width = width - margin * 2 + 1
        panel_height = max(20, height // 10) + 1
        if panel_width <= 2 or panel_height <= 2:
            return None
        panel = Image.new("RGB", (panel_width, panel_height), (5, 8, 18))
        pdraw = ImageDraw.Draw(panel)
        labels = (
            ((margin, margin // 2), "OPENVR CARDBOARD  //  SKYWAY", self._hud, (120, 230, 255)),
            ((margin, height // 22), "DEMO FLIGHT", self._small, (190, 205, 230)),
        )
        for xy, text, font, fill in labels:
            try:
                x0, y0, x1, y1 = pdraw.textbbox(xy, text, font=font)
            except Exception:
                return None
            if x0 < 1 or y0 < 1 or x1 > panel_width - 1 or y1 > panel_height - 1:
                return None
            pdraw.text(xy, text, font=font, fill=fill)
        return panel

    def _make_stars(self) -> np.ndarray:
        count = self.STAR_COUNT
        return np.column_stack(
            [
                self._rng.uniform(-12.0, 12.0, count),
                self._rng.uniform(-7.0, 7.0, count),
                self._rng.uniform(1.0, 46.0, count),
                self._rng.uniform(0.35, 1.0, count),
            ]
        )

    def _make_rings(self) -> np.ndarray:
        count = self.RING_COUNT
        return np.column_stack(
            [
                self._rng.uniform(-2.8, 2.8, count),
                self._rng.uniform(-1.8, 1.8, count),
                self._rng.uniform(0.0, 42.0, count),
                self._rng.uniform(0.55, 1.0, count),
            ]
        )

    # ------------------------------------------------------------------
    # Source API
    # ------------------------------------------------------------------
    def open(self) -> None:
        self._started = time.monotonic()
        self._last_read = self._started
        self._frames = 0

    def close(self) -> None:
        pass

    def read(self) -> Image.Image:
        now = time.monotonic()
        elapsed = max(0.0, now - self._started)
        # Advance steering and orientation smoothing from the actual frame
        # interval so the response does not depend on the render frame rate.
        # The clamp absorbs startup spikes and keeps rapid back-to-back reads
        # moving at a bounded minimum cadence.
        delta = now - self._last_read
        if not math.isfinite(delta):
            delta = 0.0
        delta = min(0.1, max(1.0 / 240.0, delta))
        self._update_view(elapsed, delta)
        self._frames += 1

        if self.layout == "sbs":
            output = Image.new("RGB", (self.width * 2, self.height))
            output.paste(self._render_eye(-1.0, elapsed), (0, 0))
            output.paste(self._render_eye(1.0, elapsed), (self.width, 0))
        elif self.layout == "top_bottom":
            output = Image.new("RGB", (self.width, self.height * 2))
            output.paste(self._render_eye(-1.0, elapsed), (0, 0))
            output.paste(self._render_eye(1.0, elapsed), (0, self.height))
        else:
            output = self._render_eye(0.0, elapsed)
        self._last_read = now
        return output

    # ------------------------------------------------------------------
    # Input and rendering
    # ------------------------------------------------------------------
    def _update_view(self, elapsed: float, delta: float = 1.0 / 60.0) -> None:
        if self.view_provider is not None:
            try:
                game_input = self.view_provider()
            except Exception:
                game_input = None
            if game_input is not None:
                self._steer[0] = _clamped(game_input.steer_x, -1.0, 1.0)
                self._steer[1] = _clamped(game_input.steer_y, -1.0, 1.0)
                self._trigger = _clamped(game_input.trigger, 0.0, 1.0)
                quaternion = _finite_quaternion(game_input.orientation)
                if quaternion is not None:
                    if self._reference is None:
                        self._reference = quaternion
                    relative = multiply(inverse(self._reference), quaternion)
                    yaw, pitch, _roll = to_euler_zyx_deg(relative)
                    target_yaw = math.radians(max(-55.0, min(55.0, yaw)))
                    target_pitch = math.radians(max(-40.0, min(40.0, pitch)))
                    blend = min(1.0, self.ORIENTATION_BLEND_RATE * delta)
                    self._yaw += (target_yaw - self._yaw) * blend
                    self._pitch += (target_pitch - self._pitch) * blend

        if self._reference is None:
            self._yaw = 0.22 * math.sin(elapsed * 0.33) + self._steer[0] * 0.6
            self._pitch = 0.09 * math.sin(elapsed * 0.21) + self._steer[1] * 0.4
        else:
            self._yaw += self._steer[0] * 0.55 * delta
            self._pitch += self._steer[1] * 0.35 * delta

    def _render_eye(self, eye_sign: float, elapsed: float) -> Image.Image:
        width, height = self.width, self.height
        image = self._background.copy()
        draw = ImageDraw.Draw(image)
        # Use the underlying ImagingDraw methods with packed inks: the same
        # rasteriser and output as ImageDraw.ellipse/line/rectangle without
        # per-primitive Python wrapper overhead.
        ldraw = draw.draw
        pack_ink = ldraw.draw_ink
        yaw, pitch = self._yaw, self._pitch
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        eye_offset = eye_sign * 0.032
        speed = 5.0 + self._trigger * 7.0

        # Stars stream toward the camera; the modulo wraps each star.
        for x, y, z0, weight in self._star_rows:
            z = (z0 - elapsed * speed) % 46.0
            z = max(1.2, z)
            point = _project(
                x, y, z, cy, sy, cp, sp, eye_offset, width, height
            )
            if point is None:
                continue
            px, py, depth = point
            if not (-8 <= px <= width + 8 and -8 <= py <= height + 8):
                continue
            size = max(1, int(weight * 3.0 * min(1.0, 8.0 / depth)))
            shade = int(150 + 105 * min(1.0, 4.0 / depth))
            ldraw.draw_ellipse(
                [px - size, py - size, px + size, py + size],
                pack_ink((shade, shade, min(255, shade + 30))),
                1,
            )

        # Rings approach the player and wrap around.
        ring_total = 42.0
        for x, y, z0, weight in self._ring_rows:
            z = ring_total - ((elapsed * speed + z0) % ring_total)
            if z < 1.0:
                continue
            point = _project(
                x, y, z, cy, sy, cp, sp, eye_offset, width, height
            )
            if point is None:
                continue
            px, py, depth = point
            radius = max(2.0, width * 0.42 * weight / depth)
            if px + radius < 0 or px - radius > width or py + radius < 0 or py - radius > height:
                continue
            near = max(0.0, 1.0 - depth / 8.0)
            ink = pack_ink(
                (
                    int(70 + 185 * near),
                    int(200 + 55 * near),
                    int(255 - 120 * near),
                )
            )
            line_width = max(2, int(2 + 8 * near))
            ldraw.draw_ellipse(
                [px - radius, py - radius, px + radius, py + radius],
                ink,
                0,
                line_width,
            )
            # Cross ticks make the ring orientation readable.
            tick = max(2.0, radius * 0.18)
            ldraw.draw_lines(
                [(px, py - radius - tick), (px, py - radius + tick)],
                ink,
                line_width,
            )
            ldraw.draw_lines(
                [(px, py + radius - tick), (px, py + radius + tick)],
                ink,
                line_width,
            )

        self._draw_hud(draw, elapsed, image)
        return image

    def _draw_hud(
        self,
        draw: ImageDraw.ImageDraw,
        elapsed: float,
        image: Optional[Image.Image] = None,
    ) -> None:
        width, height = self.width, self.height
        margin = max(6, width // 64)
        ldraw = draw.draw
        pack_ink = ldraw.draw_ink
        cache = self._text_masks
        if self._hud_panel is not None and image is not None:
            image.paste(self._hud_panel, (margin, margin))
        else:
            ldraw.draw_rectangle(
                [margin, margin, width - margin, margin + max(20, height // 10)],
                pack_ink((5, 8, 18)),
                1,
            )
            _draw_cached_text(
                draw,
                (margin * 2, margin + margin // 2),
                "OPENVR CARDBOARD  //  SKYWAY",
                self._hud,
                (120, 230, 255),
                None,
                cache,
            )
            _draw_cached_text(
                draw,
                (margin * 2, margin + height // 22),
                "DEMO FLIGHT",
                self._small,
                (190, 205, 230),
                None,
                cache,
            )

        score = int(elapsed * 120.0)
        boost = int(self._trigger * 100)
        _draw_cached_text(
            draw,
            (margin * 2, height - margin - height // 14),
            f"SCORE {score:05d}",
            self._font,
            (255, 220, 90),
            None,
            cache,
        )
        _draw_cached_text(
            draw,
            (width // 2, height - margin - height // 15),
            f"SPEED {int(60 + self._trigger * 45)}  BOOST {boost:03d}",
            self._small,
            (150, 220, 255),
            "ma",
            cache,
        )

        # Center reticle.
        cx, cy = width // 2, height // 2
        arm = max(8, width // 40)
        white = pack_ink((255, 255, 255))
        ldraw.draw_lines([(cx - arm, cy), (cx + arm, cy)], white, 2)
        ldraw.draw_lines([(cx, cy - arm), (cx, cy + arm)], white, 2)
        ldraw.draw_ellipse(
            [cx - arm * 2, cy - arm * 2, cx + arm * 2, cy + arm * 2],
            pack_ink((90, 180, 220)),
            0,
            1,
        )

        # Subtle scanlines keep the image lively and make motion obvious.
        step = max(6, height // 36)
        for y in range(0, height, step):
            shade = 18 + int(10 * math.sin(elapsed * 2.0 + y))
            ldraw.draw_lines(
                [(0, y), (width, y)],
                pack_ink((shade, shade, min(255, shade + 16))),
                1,
            )
