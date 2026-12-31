"""Webcam hand and full-body tracking using MediaPipe.

MediaPipe Hands gives 21 image landmarks per hand and MediaPipe Pose gives 33
body landmarks. The landmark geometry lives in
:mod:`openvrcardboard.pose_geometry`; this module owns the optional MediaPipe
dependency, the landmarker lifecycle and the tracker classes.

The MediaPipe dependency is optional and imported lazily.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np

from .calibration import CameraModel
from .filters import LandmarkSmoother, OneEuroFilter
from .mathutil import (
    OPTICAL_TO_VIEW,
    clamp,
    conjugate,
    multiply,
    normalize,
    to_matrix,
)
from .mediapipe_models import (
    HAND_LANDMARKER,
    ModelUnavailable,
    pose_model_spec,
    resolve_model,
)
from .overlay import LabelLayout, OverlayStyle, put_text
from .pose_geometry import (
    HAND_CONNECTIONS,
    HAND_WRIST,
    POSE_CONNECTIONS,
    BodyObservation,
    HandObservation,
    TrackingUnavailable,
    _body_depth,
    _pixels,
    body_joint_names,
    body_pose_from_landmarks,
    hand_inputs_from_landmarks,
    hand_model_points,
    hand_pose_from_landmarks,
    sanitize_body_scale,
    sanitize_position_offset,
)

LOGGER = logging.getLogger(__name__)

# Landmark geometry is re-exported so callers and tests can keep importing
# the tracking vocabulary from one module.
__all__ = [
    "BodyObservation",
    "HandObservation",
    "body_joint_names",
    "body_pose_from_landmarks",
    "hand_inputs_from_landmarks",
    "hand_model_points",
    "hand_pose_from_landmarks",
]

_TASKS_API = None


def _load_mediapipe():
    """Import MediaPipe once and require the Tasks API.

    Every tracker uses ``HandLandmarker``/``PoseLandmarker`` from
    ``mediapipe.tasks``.
    """
    global _TASKS_API
    if _TASKS_API is not None:
        return _TASKS_API
    try:
        import mediapipe as mp
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise TrackingUnavailable(
            "hand and body tracking need the 'mediapipe' package"
        ) from exc
    try:
        from mediapipe.tasks import python as tasks_python
        from mediapipe.tasks.python import vision
    except ImportError as exc:  # pragma: no cover - old/incomplete wheels
        raise TrackingUnavailable(
            "this MediaPipe build has no Tasks API; install mediapipe>=1.2.3"
        ) from exc
    _TASKS_API = (mp, tasks_python, vision)
    return _TASKS_API


def _finite_timestamp(value) -> Optional[float]:
    """Return *value* as a finite float timestamp, or None when unusable."""
    if value is None:
        return None
    try:
        stamp = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return stamp if math.isfinite(stamp) else None


def _visibility_value(value) -> float:
    """Return a finite landmark visibility, treating malformed values as hidden."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _video_timestamp(now: float, last_ms: int) -> int:
    """Return a strictly increasing millisecond timestamp for VIDEO mode."""
    try:
        value = int(round(float(now) * 1000.0))
    except (TypeError, ValueError, OverflowError):
        value = last_ms + 1
    if value <= last_ms:
        value = last_ms + 1
    return value


def _make_landmarker(create, requested: str, label: str):
    """Create a landmarker, trying the GPU delegate then CPU.

    ``auto`` prefers GPU but always falls back. An explicit ``gpu`` request
    also falls back so a missing OpenGL/Vulkan delegate never disables hand or
    body tracking; the actual delegate is reported by :meth:`status`.
    """
    order = ("gpu", "cpu") if str(requested).lower() in ("auto", "gpu") else ("cpu",)
    errors: list[str] = []
    for delegate in order:
        try:
            landmarker = create(delegate)
        except Exception as exc:  # MediaPipe raises generic runtime errors
            errors.append(f"{delegate}: {exc}")
            LOGGER.warning("MediaPipe %s %s delegate failed: %s", label, delegate, exc)
            continue
        if errors:
            LOGGER.warning("MediaPipe %s running on CPU after delegate fallback", label)
        return landmarker, delegate, errors
    raise TrackingUnavailable(
        f"MediaPipe {label} failed to start ({'; '.join(errors)})"
    )


def _normalised_points(landmarks) -> np.ndarray:
    return np.array([(point.x, point.y) for point in landmarks], dtype=np.float64)


def _rgb_image(frame_bgr, rgb=None) -> np.ndarray:
    """Return contiguous RGB bytes for MediaPipe.

    Hardware-decoded phone frames can carry a precomputed area-downscaled RGB
    plane from the fused CUDA kernel, avoiding a per-frame BGR->RGB copy and
    resize on the CPU.  All other camera sources keep the original path.
    """
    if rgb is not None:
        image = np.asarray(rgb)
        if image.ndim == 3 and image.shape[2] == 3:
            if not image.flags["C_CONTIGUOUS"]:
                image = np.ascontiguousarray(image)
            return image
    image = np.asarray(frame_bgr)
    converted = image[:, :, ::-1] if image.ndim == 3 else image
    if not converted.flags["C_CONTIGUOUS"]:
        converted = np.ascontiguousarray(converted)
    return converted


def _close_landmarker(landmarker, label: str) -> None:
    """Close a MediaPipe landmarker without leaving a poisonous __del__.

    A landmarker whose GPU graph failed can raise (or leave the native graph
    half-closed) when its handle is destroyed. MediaPipe's ``__del__`` then
    retries the same native close during garbage collection, which can block
    interpreter shutdown forever. Clearing the handle after a failed close
    makes the finalizer a no-op while the process keeps running on CPU.
    """
    try:
        landmarker.close()
    except Exception as exc:  # pragma: no cover - depends on GPU driver failures
        LOGGER.warning("failed to close MediaPipe %s: %s", label, exc)
        try:
            landmarker._handle = None
        except Exception:
            pass


class HandTracker:
    """MediaPipe HandLandmarker wrapper with play-space outputs."""

    def __init__(
        self,
        model: CameraModel,
        camera_position,
        camera_rotation,
        palm_width_m: float = 0.085,
        max_fps: int = 30,
        swap_hands: bool = False,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.5,
        landmark_cutoff: float = 6.0,
        landmark_beta: float = 0.6,
        delegate: str = "auto",
        model_path: Optional[str] = None,
        model_dir: Optional[str] = None,
    ):
        self.model = model
        self.camera_position = np.asarray(camera_position, dtype=np.float64).reshape(3)
        self.camera_rotation = normalize(camera_rotation)
        self.palm_width_m = max(0.03, float(palm_width_m))
        self._model_size = (int(model.width), int(model.height))
        self.max_fps = max(1, int(max_fps))
        self.swap_hands = bool(swap_hands)
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)
        self.delegate = str(delegate or "auto").lower()
        self.model_path = str(model_path) if model_path else ""
        self.model_dir = str(model_dir) if model_dir else ""
        self.landmark_cutoff = max(0.0, float(landmark_cutoff))
        self.landmark_beta = max(0.0, float(landmark_beta))
        self._landmarker = None
        self._delegate_used = ""
        self._last_timestamp_ms = 0
        self._last_time: Optional[float] = None
        self._last_result: dict[str, HandObservation] = {}
        self._landmark_filters: dict[str, LandmarkSmoother] = {}
        self._last_seen: dict[str, float] = {}
        self._label_layout = LabelLayout()
        self._inference_ms = 0.0
        self._inferences = 0
        self._error = ""

    def _ensure(self, force_cpu: bool = False) -> None:
        if self._landmarker is not None and not force_cpu:
            return
        if self._landmarker is not None:
            self._release_landmarker()
        if not self.model_path:
            try:
                self.model_path = str(
                    resolve_model(HAND_LANDMARKER, self.model_dir or None)
                )
            except ModelUnavailable as exc:
                self._error = str(exc)
                raise TrackingUnavailable(str(exc)) from exc
        mp, tasks_python, vision = _load_mediapipe()

        def create(kind: str):
            delegate = (
                tasks_python.BaseOptions.Delegate.GPU
                if kind == "gpu"
                else tasks_python.BaseOptions.Delegate.CPU
            )
            options = vision.HandLandmarkerOptions(
                base_options=tasks_python.BaseOptions(
                    model_asset_path=self.model_path, delegate=delegate
                ),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=self.min_detection_confidence,
                min_hand_presence_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            return vision.HandLandmarker.create_from_options(options)

        try:
            landmarker, delegate, errors = _make_landmarker(
                create, "cpu" if force_cpu else self.delegate, "hand landmarker"
            )
        except TrackingUnavailable as exc:
            self._error = str(exc)
            raise
        self._landmarker = landmarker
        self._delegate_used = delegate
        self._last_timestamp_ms = 0
        self._error = "; ".join(errors)
        LOGGER.info(
            "MediaPipe hand landmarker started (%s delegate, %s)",
            delegate,
            Path(self.model_path).name,
        )

    def process(
        self,
        frame_bgr,
        timestamp: Optional[float] = None,
        rgb=None,
        model: Optional[CameraModel] = None,
    ) -> dict[str, HandObservation]:
        stamp = _finite_timestamp(timestamp)
        now = time.monotonic() if stamp is None else stamp
        if (
            self.max_fps > 0
            and self._last_time is not None
            and now - self._last_time < 1.0 / self.max_fps
        ):
            return self._last_result
        self._ensure()
        active_model = self.model if model is None else model
        model_size = (int(active_model.width), int(active_model.height))
        if model_size != self._model_size:
            # Landmark smoothers operate in pixel space, so a source switch
            # that changes resolution must not blend coordinates from two
            # different intrinsic frames.
            self._landmark_filters.clear()
            self._last_seen.clear()
            self._model_size = model_size
        mp, _, _ = _load_mediapipe()
        rgb = _rgb_image(frame_bgr, rgb)
        stamp_ms = _video_timestamp(now, self._last_timestamp_ms)
        started = time.perf_counter()
        landmarker = self._landmarker
        assert landmarker is not None
        try:
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), stamp_ms
            )
        except Exception as exc:
            if self._delegate_used == "gpu":
                LOGGER.warning(
                    "MediaPipe hand GPU inference failed (%s); retrying on CPU", exc
                )
                try:
                    self._ensure(force_cpu=True)
                    landmarker = self._landmarker
                    assert landmarker is not None
                    stamp_ms = _video_timestamp(now, self._last_timestamp_ms)
                    result = landmarker.detect_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                        stamp_ms,
                    )
                except Exception as retry_exc:
                    self._error = f"hand inference failed: {retry_exc}"
                    LOGGER.debug("MediaPipe hands failed: %s", retry_exc)
                    return self._last_result
            else:
                self._error = f"hand inference failed: {exc}"
                LOGGER.debug("MediaPipe hands failed: %s", exc)
                return self._last_result
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._inference_ms = (
            elapsed_ms
            if self._inference_ms <= 0.0
            else 0.85 * self._inference_ms + 0.15 * elapsed_ms
        )
        self._inferences += 1
        self._last_timestamp_ms = stamp_ms
        self._error = ""

        output: dict[str, HandObservation] = {}
        self._last_time = now
        seen: set[str] = set()
        for landmarks, handedness in zip(
            result.hand_landmarks or [], result.handedness or []
        ):
            label = "right"
            confidence = 1.0
            try:
                category = handedness[0]
                name = getattr(category, "category_name", "") or getattr(
                    category, "display_name", ""
                )
                if name:
                    label = str(name).lower()
                confidence = float(category.score)
            except (AttributeError, IndexError, TypeError, ValueError, OverflowError):
                pass
            if self.swap_hands:
                label = "left" if label == "right" else "right"
            points = _normalised_points(landmarks)
            pixels = _pixels(points, active_model.width, active_model.height)
            smoother = self._landmark_filters.get(label)
            last_seen = self._last_seen.get(label)
            if smoother is None:
                smoother = LandmarkSmoother(
                    21,
                    2,
                    min_cutoff=self.landmark_cutoff,
                    beta=self.landmark_beta,
                )
                self._landmark_filters[label] = smoother
            elif last_seen is not None and now - last_seen > 1.0:
                smoother.reset()
            pixels = smoother.filter(pixels, now)
            observation = hand_pose_from_landmarks(
                pixels,
                active_model,
                self.camera_position,
                self.camera_rotation,
                self.palm_width_m,
                label,
            )
            if observation is None:
                continue
            observation.confidence = confidence
            observation.timestamp = now
            output[label] = observation
            self._last_seen[label] = now
            seen.add(label)
        for label in list(self._landmark_filters):
            last_seen = self._last_seen.get(label)
            if (
                label not in seen
                and last_seen is not None
                and now - last_seen > 1.0
            ):
                self._landmark_filters.pop(label, None)
                self._last_seen.pop(label, None)
        self._last_result = output
        return output

    def status(self) -> dict:
        return {
            "ready": self._landmarker is not None,
            "model": (
                Path(self.model_path).name
                if self.model_path
                else HAND_LANDMARKER.filename
            ),
            "requested_delegate": self.delegate,
            "delegate": self._delegate_used or self.delegate,
            "model_path": self.model_path,
            "inference_ms": round(self._inference_ms, 2),
            "inferences": self._inferences,
            "error": self._error,
        }

    def draw(
        self,
        frame_bgr,
        observations: dict[str, HandObservation],
        cv2_module=None,
        model: Optional[CameraModel] = None,
        *,
        now: Optional[float] = None,
        label_layout: Optional[LabelLayout] = None,
    ):
        if not observations:
            return frame_bgr
        if cv2_module is None:
            try:
                import cv2
            except ImportError:  # pragma: no cover
                return frame_bgr
        else:
            cv2 = cv2_module
        # Convert play-space points back to the optical camera frame once per
        # preview frame; the model, axes and detected landmark overlay all
        # share this camera transform.
        style = OverlayStyle.for_frame(frame_bgr)
        if label_layout is None:
            label_layout = self._label_layout
            label_now = _finite_timestamp(now)
            label_layout.begin_frame(
                time.monotonic() if label_now is None else label_now,
                style.width,
                style.height,
            )
        skeleton_thickness = style.px(2)
        joint_radius = max(1, style.px(3))
        dot_radius = max(1, style.px(1))
        label_thickness = max(2, style.px(2))
        q_camera = normalize(multiply(self.camera_rotation, OPTICAL_TO_VIEW))
        camera_inverse = to_matrix(conjugate(q_camera))
        pixel_model = self.model if model is None else model
        preview_model = pixel_model
        landmark_scale = np.ones(2, dtype=np.float64)
        try:
            height, width = np.asarray(frame_bgr).shape[:2]
            if width > 0 and height > 0:
                preview_model = pixel_model.scaled(width, height)
                landmark_scale = np.array(
                    [
                        width / max(1, pixel_model.width),
                        height / max(1, pixel_model.height),
                    ],
                    dtype=np.float64,
                )
        except Exception:
            pass
        for side, observation in observations.items():
            color = (80, 200, 255) if side == "left" else (255, 170, 80)
            raw_points = np.asarray(observation.landmarks, dtype=np.float64)
            if raw_points.ndim != 2 or raw_points.shape[0] < 21 or raw_points.shape[1] < 2:
                raw_points = np.full((21, 2), np.nan, dtype=np.float64)
            raw_points = raw_points[:21, :2] * landmark_scale
            valid_points = np.all(np.isfinite(raw_points), axis=1)
            points = np.zeros((21, 2), dtype=np.int32)
            if np.any(valid_points):
                points[valid_points] = np.rint(raw_points[valid_points]).astype(np.int32)
            draw_points = None
            label_anchor = None
            try:
                local = hand_model_points(
                    self.palm_width_m,
                    observation.grip,
                    observation.pinch,
                    observation.side or side,
                )
                rotation = to_matrix(observation.rotation)
                play_points = local @ rotation.T + observation.position
                projected = self._project_play_points(
                    play_points, camera_inverse, preview_model
                )
            except Exception:
                projected = None
            if projected is not None:
                draw_points = np.rint(projected).astype(np.int32)
                # Keep valid image landmarks visible as small dots beneath the
                # 3D model without duplicating the skeleton.
                for index in np.nonzero(valid_points)[0]:
                    if np.any(points[index] != 0):
                        cv2.circle(
                            frame_bgr,
                            tuple(points[index]),
                            dot_radius,
                            (230, 230, 230),
                            -1,
                        )
                for start, end in HAND_CONNECTIONS:
                    cv2.line(
                        frame_bgr,
                        tuple(draw_points[start]),
                        tuple(draw_points[end]),
                        color,
                        skeleton_thickness,
                    )
                for point in draw_points:
                    cv2.circle(
                        frame_bgr,
                        tuple(point),
                        joint_radius,
                        (255, 255, 255),
                        -1,
                    )
                # Local X/Y/Z axes anchored at the palm pose, mirroring the
                # board preview's RGB axis triad.
                axis_local = np.array(
                    [
                        [0.0, 0.0, 0.0],
                        [0.04, 0.0, 0.0],
                        [0.0, 0.04, 0.0],
                        [0.0, 0.0, 0.04],
                    ],
                    dtype=np.float64,
                )
                axis_play = axis_local @ rotation.T + observation.position
                axis_projected = self._project_play_points(
                    axis_play, camera_inverse, preview_model
                )
                if axis_projected is not None:
                    axes = [
                        tuple(int(round(value)) for value in point)
                        for point in axis_projected
                    ]
                    origin, x_tip, y_tip, z_tip = axes
                    cv2.line(
                        frame_bgr,
                        origin,
                        x_tip,
                        (40, 40, 240),
                        skeleton_thickness,
                        cv2.LINE_AA,
                    )
                    cv2.line(
                        frame_bgr,
                        origin,
                        y_tip,
                        (40, 220, 40),
                        skeleton_thickness,
                        cv2.LINE_AA,
                    )
                    cv2.line(
                        frame_bgr,
                        origin,
                        z_tip,
                        (240, 160, 40),
                        skeleton_thickness,
                        cv2.LINE_AA,
                    )
                    cv2.circle(
                        frame_bgr,
                        origin,
                        joint_radius,
                        (255, 255, 255),
                        -1,
                    )
                label_anchor = draw_points[HAND_WRIST] + np.array(
                    [0, style.px(18)]
                )
            else:
                # Fallback when the pose cannot be projected (for example a
                # degenerate pose): keep the raw 2D landmark overlay useful.
                draw_points = points
                for start, end in HAND_CONNECTIONS:
                    if not valid_points[start] or not valid_points[end]:
                        continue
                    cv2.line(
                        frame_bgr,
                        tuple(points[start]),
                        tuple(points[end]),
                        color,
                        skeleton_thickness,
                    )
                for index in np.nonzero(valid_points)[0]:
                    cv2.circle(
                        frame_bgr,
                        tuple(points[index]),
                        max(1, style.px(2)),
                        (255, 255, 255),
                        -1,
                    )
                if valid_points[HAND_WRIST]:
                    anchor = points[HAND_WRIST]
                elif np.any(valid_points):
                    anchor = points[int(np.nonzero(valid_points)[0][0])]
                else:
                    anchor = np.array([style.px(12), style.px(24)], dtype=np.int32)
                label_anchor = anchor + np.array([0, style.px(18)])
            label = (
                f"{side} pin {observation.pinch:.2f} "
                f"grip {observation.grip:.2f} d={observation.depth:.2f}m"
            )
            origin = label_layout.place_text(
                ("hand", str(side)),
                (float(label_anchor[0]), float(label_anchor[1])),
                label,
                cv2,
                style,
                font_scale=style.font(0.65),
                thickness=label_thickness,
                now=now,
            )
            put_text(
                cv2,
                frame_bgr,
                label,
                origin,
                (255, 255, 255),
                font_scale=style.font(0.65),
                thickness=label_thickness,
                style=style,
            )
        return frame_bgr

    def _project_play_points(
        self, positions, camera_inverse, model: Optional[CameraModel] = None
    ) -> Optional[np.ndarray]:
        try:
            projection_model = self.model if model is None else model
            points = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
            optical = (points - self.camera_position) @ camera_inverse.T
            if np.any(optical[:, 2] <= 1e-4):
                return None
            matrix = projection_model.matrix
            projected = np.empty((len(optical), 2), dtype=np.float64)
            projected[:, 0] = (
                matrix[0, 0] * optical[:, 0] / optical[:, 2] + matrix[0, 2]
            )
            projected[:, 1] = (
                matrix[1, 1] * optical[:, 1] / optical[:, 2] + matrix[1, 2]
            )
            if not np.all(np.isfinite(projected)):
                return None
            return projected
        except Exception:
            return None

    def _release_landmarker(self) -> None:
        landmarker = self._landmarker
        self._landmarker = None
        self._delegate_used = ""
        if landmarker is not None:
            _close_landmarker(landmarker, "hand landmarker")

    def close(self) -> None:
        self._release_landmarker()
        self._last_timestamp_ms = 0
        self._last_time = None
        self._last_result = {}
        self._landmark_filters.clear()
        self._last_seen.clear()


class BodyTracker:
    """MediaPipe PoseLandmarker wrapper producing sparse tracker poses."""

    def __init__(
        self,
        model: CameraModel,
        camera_position,
        camera_rotation,
        shoulder_width_m: float = 0.40,
        hip_width_m: float = 0.32,
        body_scale: float = 1.0,
        position_offset=(0.0, 0.0, 0.0),
        max_fps: int = 30,
        roles: Optional[list[str]] = None,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        pose_model: str = "full",
        min_visibility: float = 0.45,
        landmark_cutoff: float = 6.0,
        landmark_beta: float = 0.6,
        delegate: str = "auto",
        model_path: Optional[str] = None,
        model_dir: Optional[str] = None,
    ):
        self.model = model
        self.camera_position = np.asarray(camera_position, dtype=np.float64).reshape(3)
        self.camera_rotation = normalize(camera_rotation)
        self.shoulder_width_m = float(shoulder_width_m)
        self.hip_width_m = float(hip_width_m)
        self._model_size = (int(model.width), int(model.height))
        self.body_scale = sanitize_body_scale(body_scale)
        self.position_offset = tuple(
            float(v) for v in sanitize_position_offset(position_offset)
        )
        self.max_fps = max(1, int(max_fps))
        # None keeps every joint; an empty list disables body-driven trackers
        # while still reporting the body observation for HMD/controller
        # fallback. Expand user-facing roles such as "waist" to MediaPipe's
        # "hips" landmark.
        self.roles = body_joint_names(roles)
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)
        self.pose_model = str(pose_model or "full").lower()
        self._model_spec = pose_model_spec(self.pose_model)
        self.min_visibility = clamp(float(min_visibility), 0.0, 1.0)
        self.landmark_cutoff = max(0.0, float(landmark_cutoff))
        self.landmark_beta = max(0.0, float(landmark_beta))
        self.delegate = str(delegate or "auto").lower()
        self.model_path = str(model_path) if model_path else ""
        self.model_dir = str(model_dir) if model_dir else ""
        self._landmarker = None
        self._delegate_used = ""
        self._last_timestamp_ms = 0
        self._last_time: Optional[float] = None
        self._last_seen: Optional[float] = None
        self._last_result: Optional[BodyObservation] = None
        self._landmark_filter: Optional[LandmarkSmoother] = None
        self._inference_ms = 0.0
        self._inferences = 0
        self._error = ""
        self._label_layout = LabelLayout()
        self._depth_filter = OneEuroFilter(
            min_cutoff=max(1.0, self.landmark_cutoff * 0.4),
            beta=max(0.0, self.landmark_beta * 0.5),
        )

    def _ensure(self, force_cpu: bool = False) -> None:
        if self._landmarker is not None and not force_cpu:
            return
        if self._landmarker is not None:
            self._release_landmarker()
        if not self.model_path:
            try:
                self.model_path = str(
                    resolve_model(self._model_spec, self.model_dir or None)
                )
            except ModelUnavailable as exc:
                self._error = str(exc)
                raise TrackingUnavailable(str(exc)) from exc
        mp, tasks_python, vision = _load_mediapipe()

        def create(kind: str):
            delegate = (
                tasks_python.BaseOptions.Delegate.GPU
                if kind == "gpu"
                else tasks_python.BaseOptions.Delegate.CPU
            )
            options = vision.PoseLandmarkerOptions(
                base_options=tasks_python.BaseOptions(
                    model_asset_path=self.model_path, delegate=delegate
                ),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=self.min_detection_confidence,
                min_pose_presence_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
                output_segmentation_masks=False,
            )
            return vision.PoseLandmarker.create_from_options(options)

        try:
            landmarker, delegate, errors = _make_landmarker(
                create, "cpu" if force_cpu else self.delegate, "pose landmarker"
            )
        except TrackingUnavailable as exc:
            self._error = str(exc)
            raise
        self._landmarker = landmarker
        self._delegate_used = delegate
        self._last_timestamp_ms = 0
        self._error = "; ".join(errors)
        LOGGER.info(
            "MediaPipe pose landmarker started (%s delegate, %s)",
            delegate,
            Path(self.model_path).name,
        )

    def process(
        self,
        frame_bgr,
        timestamp: Optional[float] = None,
        rgb=None,
        model: Optional[CameraModel] = None,
    ) -> Optional[BodyObservation]:
        stamp = _finite_timestamp(timestamp)
        now = time.monotonic() if stamp is None else stamp
        if (
            self.max_fps > 0
            and self._last_time is not None
            and now - self._last_time < 1.0 / self.max_fps
        ):
            return self._last_result
        self._ensure()
        active_model = self.model if model is None else model
        model_size = (int(active_model.width), int(active_model.height))
        if model_size != self._model_size:
            self._landmark_filter = None
            self._depth_filter.reset()
            self._last_seen = None
            self._model_size = model_size
        mp, _, _ = _load_mediapipe()
        rgb = _rgb_image(frame_bgr, rgb)
        stamp_ms = _video_timestamp(now, self._last_timestamp_ms)
        started = time.perf_counter()
        landmarker = self._landmarker
        assert landmarker is not None
        try:
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), stamp_ms
            )
        except Exception as exc:
            if self._delegate_used == "gpu":
                LOGGER.warning(
                    "MediaPipe pose GPU inference failed (%s); retrying on CPU", exc
                )
                try:
                    self._ensure(force_cpu=True)
                    landmarker = self._landmarker
                    assert landmarker is not None
                    stamp_ms = _video_timestamp(now, self._last_timestamp_ms)
                    result = landmarker.detect_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                        stamp_ms,
                    )
                except Exception as retry_exc:
                    self._error = f"body inference failed: {retry_exc}"
                    LOGGER.debug("MediaPipe pose failed: %s", retry_exc)
                    return self._last_result
            else:
                self._error = f"body inference failed: {exc}"
                LOGGER.debug("MediaPipe pose failed: %s", exc)
                return self._last_result
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._inference_ms = (
            elapsed_ms
            if self._inference_ms <= 0.0
            else 0.85 * self._inference_ms + 0.15 * elapsed_ms
        )
        self._inferences += 1
        self._last_timestamp_ms = stamp_ms
        self._error = ""
        self._last_time = now
        if not result.pose_landmarks:
            self._last_result = None
            return None
        landmarks = result.pose_landmarks[0]
        points = _normalised_points(landmarks)
        visibility = np.array(
            [
                _visibility_value(getattr(point, "visibility", 1.0))
                for point in landmarks
            ],
            dtype=np.float64,
        )
        pixels = _pixels(points, active_model.width, active_model.height)
        if self._landmark_filter is None:
            self._landmark_filter = LandmarkSmoother(
                33,
                2,
                min_cutoff=self.landmark_cutoff,
                beta=self.landmark_beta,
            )
            self._depth_filter.reset()
        elif self._last_seen is not None and now - self._last_seen > 1.0:
            self._landmark_filter.reset()
            self._depth_filter.reset()
        pixels = self._landmark_filter.filter(
            pixels,
            now,
            weights=visibility,
            min_weight=self.min_visibility,
        )
        raw_depth = _body_depth(
            pixels,
            active_model,
            self.shoulder_width_m,
            self.hip_width_m,
            visibility=visibility,
            min_visibility=self.min_visibility,
        )
        if raw_depth is None:
            # No visible body width or torso allows a real depth estimate;
            # publishing the old fixed 2.5 m fallback invented a pose.
            self._last_result = None
            return None
        depth = self._depth_filter.filter(raw_depth, now)
        observation = body_pose_from_landmarks(
            pixels,
            active_model,
            self.camera_position,
            self.camera_rotation,
            self.shoulder_width_m,
            self.hip_width_m,
            self.body_scale,
            self.position_offset,
            self.roles,
            visibility=visibility,
            min_visibility=self.min_visibility,
            depth=depth,
        )
        self._last_seen = now
        if observation is not None:
            observation.confidence = float(np.mean(visibility)) if visibility.size else 0.0
            observation.timestamp = now
        self._last_result = observation
        return observation

    def status(self) -> dict:
        return {
            "ready": self._landmarker is not None,
            "model": (
                Path(self.model_path).name
                if self.model_path
                else self._model_spec.filename
            ),
            "variant": self.pose_model,
            "requested_delegate": self.delegate,
            "delegate": self._delegate_used or self.delegate,
            "model_path": self.model_path,
            "inference_ms": round(self._inference_ms, 2),
            "inferences": self._inferences,
            "error": self._error,
        }

    def draw(
        self,
        frame_bgr,
        observation: Optional[BodyObservation],
        cv2_module=None,
        model: Optional[CameraModel] = None,
        *,
        now: Optional[float] = None,
        label_layout: Optional[LabelLayout] = None,
    ):
        if observation is None:
            return frame_bgr
        if cv2_module is None:
            try:
                import cv2
            except ImportError:  # pragma: no cover
                return frame_bgr
        else:
            cv2 = cv2_module
        style = OverlayStyle.for_frame(frame_bgr)
        if label_layout is None:
            label_layout = self._label_layout
            label_now = _finite_timestamp(now)
            label_layout.begin_frame(
                time.monotonic() if label_now is None else label_now,
                style.width,
                style.height,
            )
        pixel_model = self.model if model is None else model
        points = np.asarray(observation.landmarks, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] < 2:
            points = np.zeros((0, 2), dtype=np.float64)
        else:
            points = points[:, :2].copy()
        try:
            height, width = np.asarray(frame_bgr).shape[:2]
            if width > 0 and height > 0 and (
                width != pixel_model.width or height != pixel_model.height
            ):
                points = points * np.array(
                    [
                        width / max(1, pixel_model.width),
                        height / max(1, pixel_model.height),
                    ],
                    dtype=np.float64,
                )
        except Exception:
            pass
        valid_points = np.all(np.isfinite(points), axis=1)
        pixel_points = np.zeros((points.shape[0], 2), dtype=np.int32)
        if np.any(valid_points):
            pixel_points[valid_points] = points[valid_points].astype(np.int32)
        skeleton_thickness = style.px(2)
        for start, end in POSE_CONNECTIONS:
            if (
                start >= len(pixel_points)
                or end >= len(pixel_points)
                or not valid_points[start]
                or not valid_points[end]
            ):
                continue
            cv2.line(
                frame_bgr,
                tuple(pixel_points[start]),
                tuple(pixel_points[end]),
                (90, 230, 140),
                skeleton_thickness,
            )
        joint_radius = max(1, style.px(2))
        for index in np.nonzero(valid_points)[0]:
            cv2.circle(
                frame_bgr, tuple(pixel_points[index]), joint_radius, (255, 255, 255), -1
            )
        origin = (
            style.px(8),
            max(style.px(18), style.height - style.px(12)),
        )
        label = f"body depth {observation.depth:.2f} m"
        origin = label_layout.place_text(
            ("body",),
            (float(origin[0]), float(origin[1])),
            label,
            cv2,
            style,
            font_scale=style.font(0.65),
            thickness=max(2, style.px(2)),
            now=now,
        )
        put_text(
            cv2,
            frame_bgr,
            label,
            origin,
            (220, 255, 220),
            font_scale=style.font(0.65),
            thickness=max(2, style.px(2)),
            style=style,
        )
        return frame_bgr

    def _release_landmarker(self) -> None:
        landmarker = self._landmarker
        self._landmarker = None
        self._delegate_used = ""
        if landmarker is not None:
            _close_landmarker(landmarker, "pose landmarker")

    def close(self) -> None:
        self._release_landmarker()
        self._last_timestamp_ms = 0
        self._last_time = None
        self._last_result = None
        self._landmark_filter = None
        self._depth_filter.reset()
        self._last_seen = None
