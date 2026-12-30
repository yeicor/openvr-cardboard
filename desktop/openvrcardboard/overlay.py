"""Resolution-independent overlay geometry and recording helpers.

Camera overlays are recorded as vector primitives in source-image coordinates
(``OverlayScene`` / ``SceneCv2``) instead of being rasterised into the camera
pixels, so the desktop preview can paint them sharply with the native toolkit
at any camera or widget resolution.  Overlay geometry is still derived from
the short image side relative to a 720p design baseline: 720p and smaller use
scale 1.0, 1080p uses 1.5 and 4K uses 3.0, and text is kept inside the image
bounds so labels near an edge remain readable.  The OpenCV helpers and
``MirroredTextCv2`` remain available for direct CPU-rendered overlays.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import NamedTuple

import numpy as np

BASE_SHORT_SIDE = 720.0
MIN_OVERLAY_SCALE = 1.0
MAX_OVERLAY_SCALE = 3.0

# Overlay recording constructs many small NamedTuple ops per preview frame.
# Bypassing the generic namedtuple constructor and filling the tuple directly
# keeps the NamedTuple API intact while avoiding argument/default dispatch.
_TUPLE_NEW = tuple.__new__
_NDARRAY = np.ndarray

# Candidate ring offsets searched around a label anchor, in the original
# ring-by-ring order so placement decisions stay deterministic.
_LABEL_RING_OFFSETS: tuple[tuple[int, int], ...] = tuple(
    (i, j)
    for ring in range(1, 3)
    for i in range(-ring, ring + 1)
    for j in range(-ring, ring + 1)
    if max(abs(i), abs(j)) == ring
)

# OpenCV's getTextSize is a C++ call per string and was measurable in the
# preview profile (15 measurements per annotated frame).  Keep a small bounded
# cache keyed by text/font/scale/thickness; static legend and helper strings hit
# on every frame while dynamic labels still avoid repeated measurement within
# the same frame (layout + draw).  Plain dict FIFO eviction avoids per-hit LRU
# bookkeeping in this hot path.
_TEXT_SIZE_CACHE: dict[tuple, tuple[int, int, int]] = {}
_TEXT_SIZE_CACHE_MAX = 1024


@lru_cache(maxsize=32)
def overlay_scale(width: int, height: int) -> float:
    """Return the annotation scale for an image of ``width`` x ``height``."""
    shortest = min(int(width), int(height))
    if shortest <= 0:
        return MIN_OVERLAY_SCALE
    scale = shortest / BASE_SHORT_SIDE
    return max(MIN_OVERLAY_SCALE, min(MAX_OVERLAY_SCALE, scale))


@dataclass(frozen=True, slots=True)
class OverlayStyle:
    """Scaled drawing primitives for one preview frame."""

    scale: float
    width: int
    height: int

    @classmethod
    def for_frame(cls, frame) -> "OverlayStyle":
        try:
            shape = getattr(frame, "shape", None)
            height = int(shape[0]) if shape is not None and len(shape) >= 2 else 0
            width = int(shape[1]) if shape is not None and len(shape) >= 2 else 0
        except Exception:
            width = height = 0
        if width <= 0 or height <= 0:
            width, height = 1280, 720
        return cls(overlay_scale(width, height), width, height)

    def px(self, value: float, minimum: int = 1) -> int:
        """Scale a pixel length, rounding half up."""
        result = int(float(value) * self.scale + 0.5)
        return result if result >= minimum else minimum

    def font(self, base: float) -> float:
        """Scale a 720p font scale for this image."""
        return max(0.25, float(base) * self.scale)


def text_size(
    cv2,
    text: str,
    font_scale: float,
    thickness: int,
) -> tuple[int, int, int]:
    """Return ``(width, height, baseline)`` with a safe fallback."""
    if type(cv2) is SceneCv2:
        font = cv2.FONT_HERSHEY_SIMPLEX
        version = cv2.__version__
    else:
        font = int(getattr(cv2, "FONT_HERSHEY_SIMPLEX", 0))
        try:
            version = str(getattr(cv2, "__version__", ""))
        except Exception:
            version = ""
    # A recording proxy forwards cv2.__version__, so it shares measurements
    # with the real module; test doubles get their own short-lived backend key.
    backend = version if version else -id(cv2)
    if type(text) is not str:
        text = str(text)
    key = (
        backend,
        text,
        font,
        int(round(float(font_scale) * 10000.0)),
        int(thickness),
    )
    cache = _TEXT_SIZE_CACHE
    cached = cache.get(key)
    if cached is not None:
        return cached
    try:
        size, baseline = cv2.getTextSize(
            text,
            font,
            float(font_scale),
            int(thickness),
        )
        result = (int(size[0]), int(size[1]), int(baseline))
    except Exception:
        # Test doubles and exotic builds may not expose getTextSize.  Estimate
        # a conservative width so clamping still behaves reasonably.
        height = max(8, int(round(float(font_scale) * 30.0)))
        width = max(1, int(round(len(str(text)) * float(font_scale) * 12.0)))
        result = (width, height, max(2, height // 4))
    if len(cache) >= _TEXT_SIZE_CACHE_MAX:
        cache.pop(next(iter(cache)))
    cache[key] = result
    return result


def put_text(
    cv2,
    frame,
    text: str,
    origin: tuple[float, float],
    color,
    *,
    font_scale: float,
    thickness: int = 1,
    style: OverlayStyle | None = None,
    size: tuple[int, int, int] | None = None,
    margin: int | None = None,
) -> tuple[int, int]:
    """Draw left-baseline text, clamped inside ``frame``.

    Returns the final baseline position so callers can lay out subsequent
    lines relative to the glyph box rather than the requested anchor.  ``size``
    may supply previously measured ``(width, height, baseline)`` metrics so
    callers that already laid out the text do not measure it again.
    """
    if style is None:
        style = OverlayStyle.for_frame(frame)
    x, y = float(origin[0]), float(origin[1])
    if size is None:
        width, height, baseline = text_size(cv2, text, font_scale, thickness)
    else:
        width, height, baseline = size
    # OverlayStyle.px always enforces a minimum of one pixel.
    if margin is None:
        margin = style.px(1)
    # Inline Python's built-in min/max comparison order so NaN inputs clamp
    # exactly like the original bounds expressions without builtin calls.
    style_width = style.width
    style_height = style.height
    bound = style_width - width - margin
    max_x = bound if bound > margin else margin
    bound = style_height - margin
    upper = height + margin
    min_y = upper if upper < bound else bound
    bound = style_height - baseline - margin
    max_y = bound if bound > min_y else min_y
    clamped = x if x > margin else margin
    x = max_x if max_x < clamped else clamped
    clamped = y if y > min_y else min_y
    y = max_y if max_y < clamped else clamped
    ix, iy = round(x), round(y)
    if isinstance(cv2, SceneCv2):
        # Recording only needs the already measured width; skip a second
        # text_size lookup, the OpenCV font/line-type lookups and the generic
        # putText compatibility call.
        if type(text) is not str:
            text = str(text)
        cv2.scene.ops.append(
            _TUPLE_NEW(
                TextOp,
                (
                    text,
                    (float(ix), float(iy)),
                    float(font_scale),
                    _color(color),
                    int(thickness),
                    int(width),
                ),
            )
        )
        return ix, iy
    font = getattr(cv2, "FONT_HERSHEY_SIMPLEX", 0)
    line_type = getattr(cv2, "LINE_AA", 16)
    cv2.putText(
        frame,
        text,
        (ix, iy),
        font,
        float(font_scale),
        color,
        int(thickness),
        line_type,
    )
    return ix, iy


class LabelLine(NamedTuple):
    """One text row of an overlay label block."""

    text: str
    font_scale: float
    thickness: int
    color: tuple[int, int, int]
    dy: float = 0.0


@dataclass(slots=True)
class _LabelState:
    anchor: tuple[float, float]
    timestamp: float
    offset: tuple[float, float]


class LabelLayout:
    """Temporally stable, overlap-avoiding placement for overlay text.

    Labels are anchored in image coordinates and the marker/skeleton geometry
    is drawn independently.  This helper only places the text boxes: it
    low-pass filters each label's anchor so fast tracking changes move the
    text smoothly instead of teleporting, then tries a small set of nearby
    slots and keeps the previous slot unless another avoids an overlap.  The
    occupation list is reset once per preview frame by :meth:`begin_frame`;
    smoothed anchors and previous slots persist across frames by label key.
    """

    SMOOTHING_S = 0.18
    MAX_SPEED_PX = 900.0

    def __init__(self) -> None:
        self._states: dict[tuple, _LabelState] = {}
        self._occupied: list[tuple[float, float, float, float]] = []
        self._now = 0.0
        self._width = 0
        self._height = 0

    def clear(self) -> None:
        self._states.clear()
        self._occupied.clear()
        self._width = 0
        self._height = 0

    def begin_frame(
        self,
        now: float | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> None:
        if now is None:
            stamp = time.monotonic()
        else:
            try:
                stamp = float(now)
            except (TypeError, ValueError, OverflowError):
                stamp = float("nan")
            if not math.isfinite(stamp):
                stamp = time.monotonic()
        if width is not None and height is not None:
            new_width, new_height = int(width), int(height)
            if new_width > 0 and new_height > 0:
                if (
                    self._width > 0
                    and self._height > 0
                    and (new_width != self._width or new_height != self._height)
                ):
                    self._states.clear()
                self._width, self._height = new_width, new_height
        self._now = stamp
        self._occupied.clear()

    def reserve(self, left: float, top: float, right: float, bottom: float) -> None:
        self._occupied.append(
            (float(left), float(top), float(right), float(bottom))
        )

    def place_text(
        self,
        key: tuple,
        anchor: tuple[float, float],
        text: str,
        cv2,
        style: OverlayStyle,
        *,
        font_scale: float,
        thickness: int,
        now: float | None = None,
        gap: float | None = None,
    ) -> tuple[int, int]:
        """Place a single-line label and return its baseline origin."""
        origins = self.place_block(
            key,
            anchor,
            (LabelLine(str(text), float(font_scale), int(thickness), (0, 0, 0)),),
            cv2,
            style,
            now=now,
            gap=gap,
        )
        return origins[0]

    def place_block(
        self,
        key: tuple,
        anchor: tuple[float, float],
        lines: tuple[LabelLine, ...] | list[LabelLine],
        cv2,
        style: OverlayStyle,
        *,
        now: float | None = None,
        gap: float | None = None,
        sizes: list[tuple[int, int, int]] | None = None,
    ) -> list[tuple[int, int]]:
        """Place a group of text rows sharing one left edge and return origins.

        ``anchor`` is the requested left-baseline origin of the first row.
        All rows are shifted together when avoiding another label or the
        frame edge.  The returned origins are in the same order as ``lines``.
        """
        if not lines:
            return []
        if now is None:
            stamp = self._now
        else:
            try:
                stamp = float(now)
            except (TypeError, ValueError, OverflowError):
                stamp = float("nan")
            if not math.isfinite(stamp):
                stamp = self._now
        width = self._width or int(style.width)
        height = self._height or int(style.height)
        margin = max(1.0, float(style.px(1)))
        pad = max(1.0, float(style.px(2)))
        spacing = (
            max(pad, float(style.px(4))) if gap is None else max(0.0, float(gap))
        )
        if sizes is None:
            sizes = [
                text_size(cv2, line.text, line.font_scale, line.thickness)
                for line in lines
            ]
        first_line = lines[0]
        first_width, first_height, first_baseline = sizes[0]
        box_width = first_width
        box_top = first_line.dy - first_height
        box_bottom = first_line.dy + first_baseline
        for index in range(1, len(lines)):
            line = lines[index]
            width_value, height_value, baseline_value = sizes[index]
            if width_value > box_width:
                box_width = width_value
            top_value = line.dy - height_value
            if top_value < box_top:
                box_top = top_value
            bottom_value = line.dy + baseline_value
            if bottom_value > box_bottom:
                box_bottom = bottom_value
        box_height = max(1.0, float(box_bottom - box_top))

        state = self._states.get(key)
        raw_x = float(anchor[0])
        raw_y = float(anchor[1])
        if not math.isfinite(raw_x):
            raw_x = float(state.anchor[0]) if state is not None else margin
        if not math.isfinite(raw_y):
            raw_y = float(state.anchor[1]) if state is not None else margin
        if state is None:
            smooth_x, smooth_y = raw_x, raw_y
            previous_offset = (0.0, 0.0)
            state_stamp = stamp
        else:
            dt = stamp - state.timestamp
            if not math.isfinite(dt) or dt <= 0.0:
                smooth_x, smooth_y = state.anchor
                state_stamp = state.timestamp
            else:
                # Exponential smoothing plus a speed cap: small jitter is
                # damped while a large tracking jump is traversed gradually
                # instead of making the label jump across the image.
                dt_eff = min(dt, 0.25)
                alpha = 1.0 - math.exp(-dt_eff / self.SMOOTHING_S)
                target_x = state.anchor[0] + (raw_x - state.anchor[0]) * alpha
                target_y = state.anchor[1] + (raw_y - state.anchor[1]) * alpha
                step_x = target_x - state.anchor[0]
                step_y = target_y - state.anchor[1]
                step_length = math.hypot(step_x, step_y)
                max_step = (
                    self.MAX_SPEED_PX * max(0.25, float(style.scale)) * dt_eff
                )
                if step_length > max_step > 0.0:
                    factor = max_step / step_length
                    step_x *= factor
                    step_y *= factor
                smooth_x = state.anchor[0] + step_x
                smooth_y = state.anchor[1] + step_y
                state_stamp = stamp
            previous_offset = state.offset

        max_left = max(margin, width - box_width - margin)
        max_top = max(margin, height - box_height - margin)
        base_left = min(max(margin, smooth_x), max_left)
        base_top = min(max(margin, smooth_y + box_top), max_top)

        previous_x, previous_y = previous_offset
        occupied = self._occupied
        # Evaluate the retained slot first.  Most labels keep offset (0, 0)
        # without overlapping anything; accepting that slot immediately avoids
        # padding every occupied rectangle, computing the switch penalty,
        # building the ring-candidate list and running the search loop.
        left = base_left + previous_x
        if left < margin:
            left = margin
        elif left > max_left:
            left = max_left
        top = base_top + previous_y
        if top < margin:
            top = margin
        elif top > max_top:
            top = max_top
        right = left + box_width
        bottom = top + box_height
        overlap = 0.0
        for occ_left_edge, occ_top_edge, occ_right_edge, occ_bottom_edge in occupied:
            occ_left_edge -= pad
            occ_top_edge -= pad
            occ_right_edge += pad
            occ_bottom_edge += pad
            if right <= occ_left_edge or left >= occ_right_edge:
                continue
            if bottom <= occ_top_edge or top >= occ_bottom_edge:
                continue
            ix = (
                right if right < occ_right_edge else occ_right_edge
            ) - (left if left > occ_left_edge else occ_left_edge)
            iy = (
                bottom if bottom < occ_bottom_edge else occ_bottom_edge
            ) - (top if top > occ_top_edge else occ_top_edge)
            overlap += ix * iy
        if left == base_left and top == base_top:
            best_score = overlap * 1_000_000.0
        else:
            best_score = (
                overlap * 1_000_000.0
                + math.hypot(left - base_left, top - base_top)
            )
        best_offset = previous_offset
        best_left = left
        best_top = top
        best_rect = (left, top, right, bottom)

        if best_score > 1e-6:
            switch_penalty = max(24.0, float(style.px(18))) + 0.15 * min(
                float(box_width), 260.0 * max(0.25, float(style.scale))
            )
            padded_occupied = [
                (occ_left - pad, occ_top - pad, occ_right + pad, occ_bottom + pad)
                for occ_left, occ_top, occ_right, occ_bottom in occupied
            ]
            horizontal = max(1.0, box_width + spacing)
            vertical = max(1.0, box_height + spacing)
            # Search a small neighbourhood around the smoothed anchor.
            # Candidate offsets are expressed in whole label boxes so the
            # chosen slot is stable from frame to frame instead of drifting
            # continuously.
            small_step = max(spacing * 2.0, box_height * 0.5)
            # Ring offsets form a 5x5 grid around (0, 0), so the quantised
            # duplicate key is separable into one rounded x key per step_i and
            # one y key per step_j.  Precomputing those five keys avoids
            # rounding every candidate pair and building a seen set per frame.
            x_offsets = (
                -2.0 * horizontal,
                -horizontal,
                0.0,
                horizontal,
                2.0 * horizontal,
            )
            y_offsets = (
                -2.0 * vertical,
                -vertical,
                0.0,
                vertical,
                2.0 * vertical,
            )
            x_keys = (
                round(x_offsets[0] * 4.0),
                round(x_offsets[1] * 4.0),
                0,
                round(x_offsets[3] * 4.0),
                round(x_offsets[4] * 4.0),
            )
            y_keys = (
                round(y_offsets[0] * 4.0),
                round(y_offsets[1] * 4.0),
                0,
                round(y_offsets[3] * 4.0),
                round(y_offsets[4] * 4.0),
            )
            previous_key_x = round(previous_x * 4.0)
            previous_key_y = round(previous_y * 4.0)
            candidates: list[tuple[float, float]] = []
            if previous_key_x != 0 or previous_key_y != 0:
                candidates.append((0.0, 0.0))
            for step_i, step_j in _LABEL_RING_OFFSETS:
                index = step_i + 2
                y_index = step_j + 2
                if (
                    x_keys[index] == previous_key_x
                    and y_keys[y_index] == previous_key_y
                ):
                    continue
                candidates.append((x_offsets[index], y_offsets[y_index]))
            # Extra half-height nudges help when two blocks of different
            # heights overlap vertically without being a whole box apart.
            # Nudges all lie on x = 0, so only they can collide with the
            # centre column of the ring (or (0, 0)) under the quantised key.
            centre_column_y_keys = (
                0,
                y_keys[0],
                y_keys[1],
                y_keys[3],
                y_keys[4],
            )
            for oy in (
                small_step,
                -small_step,
                2.0 * small_step,
                -2.0 * small_step,
            ):
                oy_key = round(oy * 4.0)
                if (
                    previous_key_x == 0
                    and oy_key == previous_key_y
                ) or oy_key in centre_column_y_keys:
                    continue
                candidates.append((0.0, oy))

            hypot = math.hypot
            best_score_epsilon = best_score - 1e-6
            for ox, oy in candidates:
                left = base_left + ox
                if left < margin:
                    left = margin
                elif left > max_left:
                    left = max_left
                top = base_top + oy
                if top < margin:
                    top = margin
                elif top > max_top:
                    top = max_top
                dx = left - base_left
                dy = top - base_top
                switched = (
                    ox - previous_x > 0.25
                    or previous_x - ox > 0.25
                    or oy - previous_y > 0.25
                    or previous_y - oy > 0.25
                )
                # The best score can only be improved by a candidate whose
                # distance plus any switch penalty is already below the
                # current best.  Most candidates fail this lower-bound check,
                # so skip the occupied-rectangle loop and hypot entirely.
                margin_score = best_score_epsilon
                if switched:
                    margin_score -= switch_penalty
                if margin_score <= 0.0:
                    continue
                # Keep a tiny slack so float rounding in the squared
                # comparison can never reject a borderline improving slot.
                limit = margin_score * (1.0 + 1e-12) + 1e-12
                if dx * dx + dy * dy > limit * limit:
                    continue
                right = left + box_width
                bottom = top + box_height
                overlap = 0.0
                for occ_left_edge, occ_top_edge, occ_right_edge, occ_bottom_edge in padded_occupied:
                    if right <= occ_left_edge or left >= occ_right_edge:
                        continue
                    if bottom <= occ_top_edge or top >= occ_bottom_edge:
                        continue
                    ix = (
                        right if right < occ_right_edge else occ_right_edge
                    ) - (left if left > occ_left_edge else occ_left_edge)
                    iy = (
                        bottom if bottom < occ_bottom_edge else occ_bottom_edge
                    ) - (top if top > occ_top_edge else occ_top_edge)
                    overlap += ix * iy
                    # Any overlap already worth more than the current best
                    # score cannot improve it; stop scanning the remaining
                    # rectangles.
                    if overlap * 1_000_000.0 > best_score_epsilon:
                        overlap = -1.0
                        break
                if overlap < 0.0:
                    continue
                score = (
                    overlap * 1_000_000.0
                    + hypot(dx, dy)
                    + (switch_penalty if switched else 0.0)
                )
                if score < best_score_epsilon:
                    best_score = score
                    best_score_epsilon = score - 1e-6
                    best_offset = (ox, oy)
                    best_left = left
                    best_top = top
                    best_rect = (left, top, right, bottom)
                    # Every score is non-negative, so no later candidate can
                    # improve on an essentially free placement.
                    if best_score <= 1e-6:
                        break

        assert best_rect is not None
        self._occupied.append(best_rect)
        self._states[key] = _LabelState(
            (smooth_x, smooth_y),
            state_stamp,
            (float(best_offset[0]), float(best_offset[1])),
        )
        origin_y = best_top - box_top
        origin_x = best_left
        return [
            (
                round(origin_x),
                round(origin_y + line.dy),
            )
            for line in lines
        ]


class MirroredTextCv2:
    """Wrap ``cv2`` so overlay text stays readable through a horizontal flip.

    Shapes are drawn immediately onto the unmirrored frame. ``putText`` calls
    are queued instead and replayed after that frame has been flipped: glyphs
    keep their normal left-to-right orientation, while each text box is moved
    to its horizontally mirrored position. Create one queue per preview frame.
    """

    __slots__ = (
        "FONT_HERSHEY_SIMPLEX",
        "LINE_AA",
        "__version__",
        "_cv2",
        "_pending",
        "arrowedLine",
        "circle",
        "line",
        "polylines",
        "rectangle",
    )

    # ``BoardTracker._draw_legend`` uses this to build a cached legend patch
    # whose glyphs stay upright after the preview flip.
    mirrors_preview = True

    def __init__(self, cv2_module) -> None:
        self._cv2 = cv2_module
        self._pending: list[tuple] = []
        # Bind hot-path attributes directly so shape drawing does not bounce
        # through Python ``__getattr__`` for every OpenCV call.
        self.line = getattr(cv2_module, "line", None)
        self.circle = getattr(cv2_module, "circle", None)
        self.polylines = getattr(cv2_module, "polylines", None)
        self.rectangle = getattr(cv2_module, "rectangle", None)
        self.arrowedLine = getattr(cv2_module, "arrowedLine", None)
        self.FONT_HERSHEY_SIMPLEX = getattr(
            cv2_module, "FONT_HERSHEY_SIMPLEX", 0
        )
        self.LINE_AA = getattr(cv2_module, "LINE_AA", 16)
        self.__version__ = getattr(cv2_module, "__version__", "")

    @property
    def real_cv2(self):
        return self._cv2

    def __getattr__(self, name: str):
        return getattr(self._cv2, name)

    def putText(  # noqa: N802 - OpenCV API name
        self,
        image,
        text: str,
        org,
        font_face,
        font_scale,
        color,
        thickness: int = 1,
        line_type: int = 8,
        bottom_left_origin: bool = False,
    ) -> None:
        # ``image`` is intentionally dropped: replay draws into the already
        # flipped preview buffer rather than this unmirrored one.
        self._pending.append(
            (
                str(text),
                (float(org[0]), float(org[1])),
                font_face,
                float(font_scale),
                color,
                int(thickness),
                int(line_type),
                bool(bottom_left_origin),
            )
        )

    def replay(self, image) -> None:
        """Draw queued text upright at mirrored positions on ``image``."""
        if not self._pending:
            return
        cv2 = self._cv2
        width = int(image.shape[1])
        for (
            text,
            org,
            font_face,
            font_scale,
            color,
            thickness,
            line_type,
            bottom_left_origin,
        ) in self._pending:
            text_width, _height, _baseline = text_size(
                cv2, text, font_scale, thickness
            )
            x = width - 1.0 - org[0] - text_width
            cv2.putText(
                image,
                text,
                (int(round(x)), int(round(org[1]))),
                font_face,
                font_scale,
                color,
                thickness,
                line_type,
                bottom_left_origin,
            )
        self._pending.clear()


class LineOp(NamedTuple):
    """One anti-aliased line segment in source-image coordinates."""

    start: tuple[float, float]
    end: tuple[float, float]
    color: tuple[int, int, int]
    thickness: int
    arrow: bool = False
    tip_length: float = 0.1


class PolylineOp(NamedTuple):
    """One closed or open polyline in source-image coordinates."""

    points: tuple[tuple[float, float], ...]
    color: tuple[int, int, int]
    thickness: int
    closed: bool = False


class CircleOp(NamedTuple):
    """A filled or outlined circle."""

    center: tuple[float, float]
    radius: float
    color: tuple[int, int, int]
    thickness: int


class RectOp(NamedTuple):
    """An axis-aligned filled or outlined rectangle."""

    start: tuple[float, float]
    end: tuple[float, float]
    color: tuple[int, int, int]
    thickness: int


class TextOp(NamedTuple):
    """Text positioned with an OpenCV left-baseline origin."""

    text: str
    origin: tuple[float, float]
    font_scale: float
    color: tuple[int, int, int]
    thickness: int
    width: int


OverlayOp = LineOp | PolylineOp | CircleOp | RectOp | TextOp


@dataclass(slots=True)
class OverlayScene:
    """Resolution-independent vector annotations for one camera frame.

    Coordinates and sizes use the camera frame's pixel grid, exactly like the
    OpenCV overlay code they were recorded from.  The desktop preview paints
    the operations natively with QPainter scaled to the widget, so shapes and
    text remain sharp at every camera and window resolution.  ``mirrored``
    records that the preview image is horizontally flipped: the renderer
    mirrors geometry and keeps glyphs upright.
    """

    width: int
    height: int
    mirrored: bool = False
    ops: list[OverlayOp] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.ops)


def _point(value) -> tuple[float, float]:
    return (float(value[0]), float(value[1]))


def _color(value) -> tuple[int, int, int]:
    if type(value) is tuple and len(value) == 3:
        first, second, third = value
        if (
            type(first) is int
            and type(second) is int
            and type(third) is int
        ):
            return value
        return (int(first), int(second), int(third))
    if type(value) is tuple and len(value) == 1:
        channel = int(value[0])
        return (channel, channel, channel)
    if isinstance(value, (int, float)):
        channel = int(value)
        return (channel, channel, channel)
    values = tuple(value)
    if len(values) >= 3:
        return (int(values[0]), int(values[1]), int(values[2]))
    channel = int(values[0]) if values else 0
    return (channel, channel, channel)


def _polyline_points(group) -> tuple[tuple[float, float], ...]:
    if isinstance(group, _NDARRAY):
        # Tracker overlays hand corner quads here as small NumPy arrays; the
        # generic nested-sequence walk below spent a measurable share of the
        # marker recording path on hasattr checks and list conversion.  Four
        # point quads dominate, so flatten them in one C-level conversion and
        # build the tuples directly; float() keeps exact values (including
        # signed zero) for every NumPy dtype.
        shape = group.shape
        if shape == (4, 2):
            (
                x0,
                y0,
                x1,
                y1,
                x2,
                y2,
                x3,
                y3,
            ) = group.ravel().tolist()
            to_float = float
            return (
                (to_float(x0), to_float(y0)),
                (to_float(x1), to_float(y1)),
                (to_float(x2), to_float(y2)),
                (to_float(x3), to_float(y3)),
            )
        if len(shape) == 2 and shape[1] == 2:
            rows = group.tolist()
        else:
            # Preserve flattening for odd-shaped arrays (and always for 3D
            # corner groups), matching the previous reshape path exactly.
            rows = group.reshape(-1, 2).tolist()
        return tuple([(float(x), float(y)) for x, y in rows])
    if hasattr(group, "reshape"):
        reshaped = group.reshape(-1, 2)
        if hasattr(reshaped, "tolist"):
            rows = reshaped.tolist()
            return tuple([(float(row[0]), float(row[1])) for row in rows])
        group = reshaped
    if hasattr(group, "tolist"):
        group = group.tolist()
    points: list[tuple[float, float]] = []
    append = points.append
    for item in group:
        if hasattr(item, "tolist"):
            item = item.tolist()
        if (
            isinstance(item, (list, tuple))
            and item
            and isinstance(item[0], (list, tuple))
        ):
            for nested in item:
                append((float(nested[0]), float(nested[1])))
        else:
            append((float(item[0]), float(item[1])))
    return tuple(points)


class SceneCv2:
    """OpenCV-compatible drawing proxy that records primitives into a scene.

    The tracker ``draw`` methods call the small subset of ``cv2`` used by the
    overlay code.  Passing this proxy records the calls without touching the
    camera pixels; the Qt preview then re-renders them at the display's native
    resolution.  Measurement and constant attributes delegate to real OpenCV
    (when available) so text clamping and geometry match the cv2 path.
    """

    FONT_HERSHEY_SIMPLEX = 0
    LINE_AA = 16
    mirrors_preview = False

    def __init__(self, scene: OverlayScene, cv2_module=None) -> None:
        self.scene = scene
        self._cv2 = cv2_module
        if cv2_module is not None:
            self.FONT_HERSHEY_SIMPLEX = int(
                getattr(cv2_module, "FONT_HERSHEY_SIMPLEX", 0)
            )
            self.LINE_AA = int(getattr(cv2_module, "LINE_AA", 16))
            self.__version__ = str(getattr(cv2_module, "__version__", ""))
        else:
            self.__version__ = ""

    @property
    def real_cv2(self):
        return self._cv2

    def __getattr__(self, name: str):
        if self._cv2 is None:
            raise AttributeError(name)
        return getattr(self._cv2, name)

    def getTextSize(  # noqa: N802 - OpenCV API name
        self, text: str, font_face: int, font_scale: float, thickness: int
    ):
        if self._cv2 is not None:
            return self._cv2.getTextSize(
                str(text), int(font_face), float(font_scale), int(thickness)
            )
        height = max(8, int(round(float(font_scale) * 30.0)))
        width = max(1, int(round(len(str(text)) * float(font_scale) * 12.0)))
        return (width, height), max(2, height // 4)

    def line(  # noqa: N802 - OpenCV API name
        self,
        image,
        pt1,
        pt2,
        color,
        thickness: int = 1,
        line_type: int = 8,
        shift: int = 0,
    ) -> None:
        del image, line_type, shift
        self.scene.ops.append(
            _TUPLE_NEW(
                LineOp,
                (
                    (float(pt1[0]), float(pt1[1])),
                    (float(pt2[0]), float(pt2[1])),
                    _color(color),
                    int(thickness),
                    False,
                    0.1,
                ),
            )
        )

    def arrowedLine(  # noqa: N802 - OpenCV API name
        self,
        image,
        pt1,
        pt2,
        color,
        thickness: int = 1,
        line_type: int = 8,
        shift: int = 0,
        tipLength: float = 0.1,
    ) -> None:
        del image, line_type, shift
        self.scene.ops.append(
            _TUPLE_NEW(
                LineOp,
                (
                    (float(pt1[0]), float(pt1[1])),
                    (float(pt2[0]), float(pt2[1])),
                    _color(color),
                    int(thickness),
                    True,
                    float(tipLength),
                ),
            )
        )

    def circle(  # noqa: N802 - OpenCV API name
        self,
        image,
        center,
        radius,
        color,
        thickness: int = 1,
        line_type: int = 8,
        shift: int = 0,
    ) -> None:
        del image, line_type, shift
        self.scene.ops.append(
            _TUPLE_NEW(
                CircleOp,
                (
                    (float(center[0]), float(center[1])),
                    float(radius),
                    _color(color),
                    int(thickness),
                ),
            )
        )

    def rectangle(  # noqa: N802 - OpenCV API name
        self,
        image,
        pt1,
        pt2,
        color,
        thickness: int = 1,
        line_type: int = 8,
        shift: int = 0,
    ) -> None:
        del image, line_type, shift
        self.scene.ops.append(
            _TUPLE_NEW(
                RectOp,
                (
                    (float(pt1[0]), float(pt1[1])),
                    (float(pt2[0]), float(pt2[1])),
                    _color(color),
                    int(thickness),
                ),
            )
        )

    def polylines(  # noqa: N802 - OpenCV API name
        self,
        image,
        pts,
        isClosed: bool,
        color,
        thickness: int = 1,
        line_type: int = 8,
        shift: int = 0,
    ) -> None:
        del image, line_type, shift
        if not isinstance(pts, (list, tuple)):
            pts = [pts]
        color_value = _color(color)
        stroke = int(thickness)
        closed = bool(isClosed)
        ops = self.scene.ops
        append = ops.append
        for group in pts:
            points = _polyline_points(group)
            if len(points) >= 2:
                append(
                    _TUPLE_NEW(
                        PolylineOp,
                        (points, color_value, stroke, closed),
                    )
                )

    def putText(  # noqa: N802 - OpenCV API name
        self,
        image,
        text: str,
        org,
        font_face,
        font_scale,
        color,
        thickness: int = 1,
        line_type: int = 8,
        bottom_left_origin: bool = False,
    ) -> None:
        del image, line_type, bottom_left_origin
        text_value = str(text)
        scale = float(font_scale)
        stroke = int(thickness)
        width, _height, _baseline = text_size(
            self, text_value, scale, stroke
        )
        self.scene.ops.append(
            _TUPLE_NEW(
                TextOp,
                (
                    text_value,
                    (float(org[0]), float(org[1])),
                    scale,
                    _color(color),
                    stroke,
                    int(width),
                ),
            )
        )


__all__ = [
    "BASE_SHORT_SIDE",
    "MAX_OVERLAY_SCALE",
    "MIN_OVERLAY_SCALE",
    "CircleOp",
    "LabelLayout",
    "LabelLine",
    "LineOp",
    "MirroredTextCv2",
    "OverlayOp",
    "OverlayScene",
    "OverlayStyle",
    "PolylineOp",
    "RectOp",
    "SceneCv2",
    "TextOp",
    "overlay_scale",
    "put_text",
    "text_size",
]
