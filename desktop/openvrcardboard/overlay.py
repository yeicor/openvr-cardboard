"""Resolution-independent OpenCV overlay helpers.

Preview annotations are drawn into the camera image itself, which may be
1280x720 on one machine and 1920x1080 or 3840x2160 on another.  A fixed pixel
font size that is readable in one image becomes tiny or huge in another.  All
overlay geometry is therefore derived from the short image side relative to a
720p design baseline: 720p and smaller use scale 1.0, 1080p uses 1.5 and 4K
uses 3.0.  Text is kept inside the image bounds so labels near an edge remain
readable.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

BASE_SHORT_SIDE = 720.0
MIN_OVERLAY_SCALE = 1.0
MAX_OVERLAY_SCALE = 3.0

# OpenCV's getTextSize is a C++ call per string and was measurable in the
# preview profile (15 measurements per annotated frame).  Keep a small cache
# keyed by text/font/scale/thickness; static legend and helper strings hit on
# every frame while dynamic labels still avoid repeated measurement within the
# same frame (layout + draw).
_TEXT_SIZE_CACHE: dict[tuple, tuple[int, int, int]] = {}
_TEXT_SIZE_CACHE_MAX = 512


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
        return max(minimum, int(float(value) * self.scale + 0.5))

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
    font = int(getattr(cv2, "FONT_HERSHEY_SIMPLEX", 0))
    try:
        version = str(getattr(cv2, "__version__", ""))
    except Exception:
        version = ""
    # A recording proxy forwards cv2.__version__, so it shares measurements
    # with the real module; test doubles get their own short-lived backend key.
    backend = ("cv2", version) if version else ("duck", id(cv2))
    key = (
        backend,
        str(text),
        font,
        int(round(float(font_scale) * 10000.0)),
        int(thickness),
    )
    cached = _TEXT_SIZE_CACHE.get(key)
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
    if len(_TEXT_SIZE_CACHE) >= _TEXT_SIZE_CACHE_MAX:
        _TEXT_SIZE_CACHE.clear()
    _TEXT_SIZE_CACHE[key] = result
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
) -> tuple[int, int]:
    """Draw left-baseline text, clamped inside ``frame``.

    Returns the final baseline position so callers can lay out subsequent
    lines relative to the glyph box rather than the requested anchor.
    """
    if style is None:
        style = OverlayStyle.for_frame(frame)
    font = getattr(cv2, "FONT_HERSHEY_SIMPLEX", 0)
    line_type = getattr(cv2, "LINE_AA", 16)
    x, y = float(origin[0]), float(origin[1])
    width, height, baseline = text_size(cv2, text, font_scale, thickness)
    margin = max(1, style.px(1))
    max_x = max(margin, style.width - width - margin)
    min_y = min(style.height - margin, height + margin)
    max_y = max(min_y, style.height - baseline - margin)
    x = min(max(margin, x), max_x)
    y = min(max(min_y, y), max_y)
    ix, iy = int(round(x)), int(round(y))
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


__all__ = [
    "BASE_SHORT_SIDE",
    "MAX_OVERLAY_SCALE",
    "MIN_OVERLAY_SCALE",
    "MirroredTextCv2",
    "OverlayStyle",
    "overlay_scale",
    "put_text",
    "text_size",
]
