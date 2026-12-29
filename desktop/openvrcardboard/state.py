"""Thread-safe shared state between producers and the fusion worker.

Producers (camera/marker tracker, MediaPipe workers, phone IMU receiver and
gamepad polling thread) publish immutable snapshots. The 250 Hz fusion worker
and the UI read a consistent view without blocking the producers for long.
"""

from __future__ import annotations

import math
import threading
import time
from typing import TYPE_CHECKING, Callable, Optional

import numpy as np

from .markers import MarkerDetection
from .mathutil import clamp, normalize
from .pose_tracking import BodyObservation, HandObservation
from .protocol import Buttons, ControllerInput, DeviceId
from .tracking_state import ObjectPose
from .types import PhoneSample, Pose, RuntimeStatus, TrackingSnapshot

if TYPE_CHECKING:
    from .fusion import ComposedFrame

GRIP_CLICK_THRESHOLD = 0.6


class PreviewBundle(tuple):
    """Atomic preview snapshot with display-bake metadata.

    Behaves like the historical ``(image, display_image, scene, timestamp,
    sequence)`` tuple so existing unpacking and equality checks keep working;
    ``overlays_baked`` records whether ``display_image`` already contains the
    native vector overlays and must be blitted without repainting the scene.
    """

    overlays_baked: bool

    def __new__(
        cls,
        image,
        display_image,
        scene,
        timestamp: float,
        sequence: int,
        *,
        overlays_baked: bool = False,
    ) -> "PreviewBundle":
        bundle = super().__new__(
            cls,
            (image, display_image, scene, timestamp, sequence),
        )
        bundle.overlays_baked = bool(overlays_baked)
        return bundle


def _finite_float(value, default: float) -> float:
    """Return *value* as a finite float, or *default* when malformed."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _timestamp(value: Optional[float]) -> float:
    """Return a non-negative finite timestamp, falling back to monotonic time."""
    if value is None:
        return time.monotonic()
    stamp = _finite_float(value, -1.0)
    if stamp < 0.0:
        return time.monotonic()
    return stamp


def _pose(
    position, rotation, timestamp: float, source: str, orientation_only: bool = False
) -> Pose:
    return Pose(
        position=np.asarray(position, dtype=np.float64).reshape(3).copy(),
        rotation=normalize(rotation),
        timestamp=float(timestamp),
        valid=True,
        orientation_only=bool(orientation_only),
        source=source,
    )


class SharedState:
    """Latest observations from every producer."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._markers: dict[int, MarkerDetection] = {}
        self._marker_time = 0.0
        self._board_tracker = None
        self._hands: dict[str, HandObservation] = {}
        self._hand_time = 0.0
        self._hand_inputs_enabled = True
        self._hand_trigger_pinch = 0.35
        self._body: Optional[BodyObservation] = None
        self._body_time = 0.0
        self._phone: Optional[PhoneSample] = None
        self._phone_pose: Optional[Pose] = None
        self._gamepads: dict[int, ControllerInput] = {}
        self._gamepad_names: dict[int, str] = {}
        self._gamepad_time = 0.0
        self._preview: Optional[np.ndarray] = None
        self._preview_display: Optional[np.ndarray] = None
        self._preview_overlays_baked = False
        self._preview_scene = None
        self._preview_target: Optional[tuple[int, int]] = None
        self._preview_time = 0.0
        self._preview_sequence = 0
        self._preview_listeners: list[Callable[[], None]] = []
        # Written by the desktop window when the Preview page becomes
        # visible/hidden.  Read without a lock on every tracking frame, so it
        # is a plain bool assignment rather than a contended state lock.
        self._preview_enabled = True
        # Latest composed frame actually handed to the driver link.  The frame
        # is published by reference (it is immutable after composer.update) so
        # the 250 Hz fusion loop pays for one assignment, not a deep copy.
        self._driver_frame: Optional["ComposedFrame"] = None
        self._driver_frame_time = 0.0
        self._driver_prediction_ms = 0.0
        self._driver_frame_sequence = 0
        self._capture_age_ms = 0.0
        self._processed_fps = 0.0
        self._status = RuntimeStatus()
        self._recenter_requested = False
        self._recenter_count = 0

    # ------------------------------------------------------------------
    # Producers
    # ------------------------------------------------------------------
    def set_markers(
        self, detections: dict[int, MarkerDetection], timestamp: Optional[float] = None
    ) -> None:
        stamp = _timestamp(timestamp)
        with self._lock:
            self._markers = {int(key): value for key, value in detections.items()}
            self._marker_time = stamp
            self._status.marker_count = len(self._markers)

    def set_marker_tracker(self, tracker) -> None:
        """Attach the live board tracker so snapshots can sample it at 250 Hz.

        The board tracker is only asked for its state at the snapshot time;
        the configured prediction horizon belongs to the driver so it is never
        applied twice.
        """
        with self._lock:
            self._board_tracker = tracker

    def clear_markers(self) -> None:
        with self._lock:
            self._markers = {}
            self._marker_time = 0.0
            self._board_tracker = None
            self._status.marker_count = 0

    def marker_details(self) -> dict[str, dict]:
        """Per-board reprojection, state and uncertainty evidence."""
        with self._lock:
            tracker = self._board_tracker
            detections = dict(self._markers)
        result: dict[str, dict] = {
            str(int(marker_id)): {
                "position": [round(float(value), 5) for value in detection.position],
                "rotation": [round(float(value), 5) for value in detection.rotation],
                "reprojection_error": round(float(detection.reprojection_error), 4),
                "distance": round(float(detection.distance), 4),
                "valid": bool(detection.valid),
                "state": detection.state.value,
                "confidence": round(float(detection.confidence), 3),
                "marker_count": int(detection.marker_count),
                "board": detection.board,
            }
            for marker_id, detection in detections.items()
        }
        if tracker is not None:
            for marker_id, tracker_object in tracker.object_states().items():
                status = tracker_object.status()
                entry = result.setdefault(str(int(marker_id)), {})
                entry.update(status)
        return result

    def set_hands(
        self, observations: dict[str, HandObservation], timestamp: Optional[float] = None
    ) -> None:
        stamp = _timestamp(timestamp)
        with self._lock:
            self._hands = dict(observations)
            self._hand_time = stamp
            self._status.hands_visible = bool(observations)

    def clear_hands(self) -> None:
        with self._lock:
            self._hands = {}
            self._hand_time = 0.0
            self._status.hands_visible = False

    def set_hand_input_options(self, enabled: bool, trigger_pinch: float) -> None:
        threshold = _finite_float(trigger_pinch, 0.35)
        with self._lock:
            self._hand_inputs_enabled = bool(enabled)
            self._hand_trigger_pinch = clamp(threshold, 0.05, 0.95)

    def set_body(
        self, observation: Optional[BodyObservation], timestamp: Optional[float] = None
    ) -> None:
        stamp = _timestamp(timestamp)
        with self._lock:
            self._body = observation
            self._body_time = stamp
            self._status.body_visible = observation is not None

    def set_phone(self, sample: Optional[PhoneSample]) -> None:
        with self._lock:
            self._phone = sample.copy() if sample is not None else None

    def set_phone_pose(self, pose: Optional[Pose], *, copy: bool = True) -> None:
        with self._lock:
            if pose is None:
                self._phone_pose = None
            else:
                self._phone_pose = pose.copy() if copy else pose

    def set_gamepads(
        self,
        inputs: dict[int, ControllerInput],
        names: Optional[dict[int, str]] = None,
        timestamp: Optional[float] = None,
    ) -> None:
        stamp = _timestamp(timestamp)
        with self._lock:
            self._gamepads = {int(key): value for key, value in inputs.items()}
            if names is not None:
                self._gamepad_names = {
                    int(key): str(value) for key, value in names.items()
                }
            self._gamepad_time = stamp
            self._status.gamepads = [
                self._gamepad_names.get(int(key), f"gamepad {key}")
                for key in sorted(self._gamepads)
            ]

    def set_preview(
        self,
        image: Optional[np.ndarray],
        timestamp: Optional[float] = None,
        *,
        scene=None,
        display_image: Optional[np.ndarray] = None,
        overlays_baked: bool = False,
    ) -> None:
        stamp = _timestamp(timestamp)
        with self._lock:
            self._preview = image
            self._preview_display = display_image if image is not None else None
            self._preview_overlays_baked = bool(
                image is not None and display_image is not None and overlays_baked
            )
            self._preview_scene = scene if image is not None else None
            self._preview_time = stamp
            self._preview_sequence += 1
            listeners = tuple(self._preview_listeners)
        for listener in listeners:
            try:
                listener()
            except Exception:
                # A listener failure must never break preview production.
                pass

    def add_preview_listener(self, listener: Callable[[], None]) -> None:
        """Subscribe to preview publications; called outside the state lock."""
        with self._lock:
            if listener not in self._preview_listeners:
                self._preview_listeners.append(listener)

    def remove_preview_listener(self, listener: Callable[[], None]) -> None:
        with self._lock:
            try:
                self._preview_listeners.remove(listener)
            except ValueError:
                pass

    def set_driver_frame(
        self,
        frame: Optional["ComposedFrame"],
        timestamp: Optional[float] = None,
        prediction_ms: float = 0.0,
    ) -> None:
        """Publish the latest frame sent to the driver link.

        ``frame`` is treated as immutable after publication.  ``PoseComposer``
        creates a fresh frame on every tick, so storing the reference costs
        nothing at 250 Hz while giving the preview the exact poses, offsets,
        source selection and prediction horizon the driver receives.
        """
        stamp = _timestamp(timestamp)
        horizon = _finite_float(prediction_ms, 0.0)
        horizon = min(1000.0, max(0.0, horizon))
        with self._lock:
            self._driver_frame = frame
            self._driver_frame_time = stamp
            self._driver_prediction_ms = horizon
            self._driver_frame_sequence += 1

    def clear_driver_frame(self) -> None:
        with self._lock:
            self._driver_frame = None
            self._driver_frame_time = 0.0
            self._driver_prediction_ms = 0.0

    def driver_frame(self) -> Optional[tuple["ComposedFrame", float, float]]:
        """Return ``(frame, publish_time, prediction_ms)`` for preview use.

        The returned frame must be treated as read-only; its pose objects are
        shared with the fusion loop's latest publication.  Callers that need
        to mutate poses must copy them first (preview evaluation does).
        """
        with self._lock:
            if self._driver_frame is None:
                return None
            return (
                self._driver_frame,
                self._driver_frame_time,
                self._driver_prediction_ms,
            )

    # ------------------------------------------------------------------
    # Prediction timing
    # ------------------------------------------------------------------
    def set_tracking_timing(
        self, capture_age_ms: float, processed_fps: float
    ) -> None:
        """Publish the measured latency/rate inputs for adaptive prediction."""
        age = min(1000.0, max(0.0, _finite_float(capture_age_ms, 0.0)))
        fps = _finite_float(processed_fps, 0.0)
        if fps < 0.0:
            fps = 0.0
        with self._lock:
            self._capture_age_ms = age
            self._processed_fps = fps
            self._status.capture_age_ms = age
            self._status.processed_fps = fps

    def tracking_timing(self) -> tuple[float, float]:
        """Return ``(capture_age_ms, processed_fps)`` for the fusion worker."""
        with self._lock:
            return self._capture_age_ms, self._processed_fps

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------
    def set_status(self, **values) -> None:
        with self._lock:
            for key, value in values.items():
                if hasattr(self._status, key):
                    setattr(self._status, key, value)

    def add_note(self, note: str) -> None:
        with self._lock:
            if note and note not in self._status.notes:
                self._status.notes.append(note)
                del self._status.notes[:-12]

    def status(self) -> RuntimeStatus:
        with self._lock:
            return self._status.copy()

    # ------------------------------------------------------------------
    # Recenter
    # ------------------------------------------------------------------
    def request_recenter(self) -> None:
        with self._lock:
            self._recenter_requested = True
            self._recenter_count += 1

    def take_recenter(self) -> bool:
        with self._lock:
            requested = self._recenter_requested
            self._recenter_requested = False
            return requested

    @property
    def recenter_count(self) -> int:
        with self._lock:
            return self._recenter_count

    # ------------------------------------------------------------------
    # Consumers
    # ------------------------------------------------------------------
    def preview(self) -> tuple[Optional[np.ndarray], float, int]:
        with self._lock:
            return self._preview, self._preview_time, self._preview_sequence

    def preview_display(self):
        """Return ``(display_image, sequence)`` for the UI preview surface.

        The published ``preview`` image remains the full-resolution frame for
        recordings and API callers. ``display_image`` is an optional
        pre-downscaled BGRA copy produced off the GUI thread so the preview
        widget can blit it without a GUI-thread scale or format conversion.
        """
        with self._lock:
            return self._preview_display, self._preview_sequence

    def set_preview_target(
        self, width: Optional[int], height: Optional[int] = None
    ) -> None:
        """Record the Preview widget's drawable pixel size.

        The tracking preview worker scales the display copy to this exact
        size off the GUI thread, so painting the frame is a 1:1 blit instead
        of a smooth up/downscale on the GUI thread. Invalid sizes clear the
        hint and fall back to the configured preview width.
        """
        target: Optional[tuple[int, int]] = None
        try:
            target_width = int(width) if width is not None else 0
            target_height = int(height) if height is not None else 0
        except (TypeError, ValueError, OverflowError):
            target_width = target_height = 0
        if target_width > 0 and target_height > 0:
            target = (target_width, target_height)
        with self._lock:
            self._preview_target = target

    def preview_target(self) -> Optional[tuple[int, int]]:
        """Return the last preview widget size reported by the UI, if any."""
        with self._lock:
            return self._preview_target

    def preview_scene(self):
        """Return ``(scene, sequence)`` for the published preview frame."""
        with self._lock:
            return self._preview_scene, self._preview_sequence

    def preview_frame(self):
        """Return ``(image, scene, timestamp, sequence)`` atomically."""
        with self._lock:
            return (
                self._preview,
                self._preview_scene,
                self._preview_time,
                self._preview_sequence,
            )

    @property
    def preview_enabled(self) -> bool:
        """Whether a UI is currently consuming preview frames.

        Defaults to true so headless callers and API users keep receiving
        previews.  The desktop window turns it off while the Preview page is
        hidden or minimized so the tracking pipeline can skip mirroring,
        downscaling and overlay recording.
        """
        return self._preview_enabled

    def set_preview_enabled(self, enabled: bool) -> None:
        self._preview_enabled = bool(enabled)

    def preview_bundle(self):
        """Return everything needed to draw one preview frame atomically.

        The tuple is ``(image, display_image, scene, timestamp, sequence)``;
        the returned :class:`PreviewBundle` also carries ``overlays_baked``.
        Reading the full-resolution image, the pre-downscaled display copy,
        overlay bake state and overlay scene under one lock guarantees that a
        concurrent publication can never mix an image from one frame with the
        scene or downscaled copy from another.  It also replaces three
        separate lock acquisitions on every UI preview tick with one.
        """
        with self._lock:
            return PreviewBundle(
                self._preview,
                self._preview_display,
                self._preview_scene,
                self._preview_time,
                self._preview_sequence,
                overlays_baked=self._preview_overlays_baked,
            )

    def phone(self, *, copy: bool = True) -> Optional[PhoneSample]:
        with self._lock:
            if self._phone is None:
                return None
            return self._phone.copy() if copy else self._phone

    def game_inputs(self):
        """Return the phone quaternion and left-pad steering for the demo game."""
        with self._lock:
            orientation = (
                np.array(self._phone.quaternion, copy=True)
                if self._phone is not None
                else None
            )
            left = self._gamepads.get(int(DeviceId.LEFT))
            return (
                orientation,
                float(left.joystick_x) if left is not None else 0.0,
                float(left.joystick_y) if left is not None else 0.0,
                float(left.trigger) if left is not None else 0.0,
            )

    def snapshot(self, now: Optional[float] = None) -> TrackingSnapshot:
        return self._snapshot(now, for_composer=False)

    def _snapshot_for_composer(
        self, now: Optional[float] = None
    ) -> TrackingSnapshot:
        """Lightweight snapshot for ``PoseComposer.update`` in the fusion loop.

        The composer treats pose arrays as read-only and only needs
        ``phone_pose`` (never the raw phone sample).  Sharing the freshly
        published phone pose and wrapping live tracker poses without redundant
        array copies removes several small allocations per 250 Hz tick while
        keeping the public :meth:`snapshot` isolation guarantees unchanged.
        Each per-device Pose wrapper is still allocated by the composer so
        hybrid HMD composition cannot mutate a shared snapshot or tracker
        pose.
        """
        return self._snapshot(now, for_composer=True)

    def _snapshot(
        self, now: Optional[float], *, for_composer: bool
    ) -> TrackingSnapshot:
        stamp = _timestamp(now)
        with self._lock:
            board_tracker = self._board_tracker
            # When the live board tracker is attached, its predicted objects
            # replace the raw detections entirely, so skip copying that dict.
            detections = (
                dict(self._markers) if board_tracker is None else None
            )
            marker_time = self._marker_time
            hands_observations = dict(self._hands)
            hand_time = self._hand_time
            hand_inputs_enabled = self._hand_inputs_enabled
            hand_trigger_pinch = self._hand_trigger_pinch
            body_observation = self._body
            body_time = self._body_time
            if for_composer:
                phone = None
                phone_pose = self._phone_pose
            else:
                phone = self._phone.copy() if self._phone is not None else None
                phone_pose = (
                    self._phone_pose.copy() if self._phone_pose is not None else None
                )
            gamepads = dict(self._gamepads)
            gamepad_names = dict(self._gamepad_names)

        markers: dict[int, Pose] = {}
        tracked_objects: dict[int, ObjectPose] = {}
        if board_tracker is not None:
            # Predict outside the shared-state lock: the tracking thread takes
            # the tracker lock before publishing detections, so holding both in
            # the opposite order would deadlock. When the live board tracker is
            # attached its predicted objects supersede the raw detections, so
            # skip converting those detections entirely on this 250 Hz path.
            for marker_id, tracker_object in board_tracker.object_states().items():
                pose = tracker_object.pose_at(stamp)
                if pose is None:
                    continue
                key = int(marker_id)
                tracked_objects[key] = pose
                if not pose.valid:
                    continue
                if for_composer:
                    # The prediction arrays belong to this fresh tracker pose
                    # and the composer consumes them read-only synchronously.
                    markers[key] = Pose(
                        position=pose.position,
                        rotation=pose.rotation,
                        velocity=pose.velocity,
                        angular_velocity=pose.angular_velocity,
                        timestamp=float(pose.timestamp),
                        valid=True,
                        source="markers",
                    )
                else:
                    markers[key] = Pose(
                        position=np.array(pose.position, copy=True),
                        rotation=np.array(pose.rotation, copy=True),
                        velocity=np.array(pose.velocity, copy=True),
                        angular_velocity=np.array(pose.angular_velocity, copy=True),
                        timestamp=float(pose.timestamp),
                        valid=True,
                        source="markers",
                    )
        else:
            assert detections is not None
            markers = {
                marker_id: _pose(
                    detection.position,
                    detection.rotation,
                    marker_time,
                    "markers",
                )
                for marker_id, detection in detections.items()
                if detection.valid
            }

        hands: dict[int, Pose] = {}
        hand_inputs: dict[int, ControllerInput] = {}
        for side, observation in hands_observations.items():
            if not observation.valid:
                continue
            device_id = int(DeviceId.LEFT if side == "left" else DeviceId.RIGHT)
            hands[device_id] = _pose(
                observation.position,
                observation.rotation,
                hand_time,
                "hands",
            )
            if hand_inputs_enabled:
                hand_inputs[device_id] = self._hand_input(
                    device_id, observation, hand_trigger_pinch
                )
        body: dict[str, Pose] = {}
        if body_observation is not None and body_observation.valid:
            for role, position in body_observation.joints.items():
                rotation = body_observation.rotations.get(
                    role, (0.0, 0.0, 0.0, 1.0)
                )
                body[role] = _pose(position, rotation, body_time, "body")
        return TrackingSnapshot(
            markers=markers,
            tracked_objects=tracked_objects,
            hands=hands,
            hand_inputs=hand_inputs,
            body=body,
            phone=phone,
            phone_pose=phone_pose,
            gamepads=gamepads,
            gamepad_names=gamepad_names,
            _reuse_tracked_markers=for_composer,
        )

    def _hand_input(
        self, device_id: int, observation: HandObservation, trigger_pinch: float
    ) -> ControllerInput:
        pinch = clamp(_finite_float(observation.pinch, 0.0), 0.0, 1.0)
        grip = clamp(_finite_float(observation.grip, 0.0), 0.0, 1.0)
        buttons = Buttons(0)
        trigger = 0.0
        if pinch >= trigger_pinch:
            buttons |= Buttons.TRIGGER_CLICK
            trigger = pinch
        if grip >= GRIP_CLICK_THRESHOLD:
            buttons |= Buttons.GRIP_CLICK
        return ControllerInput(
            device_id=device_id,
            buttons=buttons,
            trigger=trigger,
            grip=grip,
        )
