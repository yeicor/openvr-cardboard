"""Physically motivated camera simulation on top of :class:`SyntheticScene`.

The deterministic renderer in :mod:`openvrcardboard.synthetic` draws an ideal
pinhole image.  Real cameras add a long chain of physical effects before a
frame reaches a marker detector:

* a finite shutter integrates the moving scene over the exposure interval
  (motion blur), and a rolling shutter reads rows at slightly different times;
* the lens convolves the image with a small point-spread function and shades
  the corners;
* the sensor converts linear light into photoelectrons, adds photon shot
  noise, read noise, photo-response non-uniformity (PRNU) and row noise,
  samples a Bayer colour filter array and quantises the result;
* exposure gain varies slightly like an auto-exposure controller, and
  artificial-light flicker can leave a rolling-shutter band.

This module keeps that simulation separate from ``SyntheticScene.render`` so
all existing deterministic tests and the production synthetic camera remain
unchanged.  Benchmarks can opt into :class:`SyntheticCamera` and compare both
detectors on the same degraded frames.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from .synthetic import SyntheticScene


@dataclass(slots=True)
class CameraPhysics:
    """Parameters for the physically motivated camera model."""

    fps: float = 60.0
    # 180-degree shutter is the usual video default.  ``exposure_s`` overrides
    # the automatic 0.5 / fps value when set to a positive number.
    exposure_s: float = 0.0
    shutter_samples: int = 7
    # Full-frame rolling-shutter readout duration.  A fraction of the frame
    # period matches typical CMOS sensors; zero disables row-dependent timing.
    rolling_shutter_fraction: float = 0.6
    # Lens point-spread sigma at 1080p, scaled with image width because the
    # same optics projects a fixed angle through more pixels at higher res.
    lens_blur_sigma_1080p_px: float = 0.55
    # Residual lens shading (cos^4 falloff partially corrected by the ISP).
    vignette_strength: float = 0.16
    # Sensor full-well capacity in photoelectrons at the configured exposure.
    full_well_electrons: float = 6500.0
    read_noise_electrons: float = 7.5
    dark_current_electrons: float = 2.0
    row_noise_electrons: float = 2.0
    prnu_rms: float = 0.009
    bit_depth: int = 12
    # Small auto-exposure / illumination drift and 100 Hz artificial lighting
    # flicker (integrated over each row's exposure window).
    auto_exposure_jitter: float = 0.018
    flicker_hz: float = 100.0
    flicker_fraction: float = 0.02
    exposure_gain: float = 0.88
    white_balance_rgb: tuple[float, float, float] = (1.025, 1.0, 0.975)
    noise_seed: int = 20261224

    def lens_blur_sigma_px(self, width: int) -> float:
        """Lens PSF sigma in pixels for an image of *width* pixels."""
        return max(0.0, float(self.lens_blur_sigma_1080p_px)) * (
            max(0.0, float(width)) / 1920.0
        )

    def to_dict(self, width: Optional[int] = None) -> dict:
        result = asdict(self)
        result["white_balance_rgb"] = list(self.white_balance_rgb)
        # Include the derived values so JSON reports are self-contained.
        result["effective_exposure_s"] = self.effective_exposure_s
        result["effective_rolling_shutter_s"] = self.effective_rolling_shutter_s
        result["effective_lens_blur_sigma_px_at_current_width"] = (
            self.lens_blur_sigma_px(int(width)) if width is not None else None
        )
        return result

    @property
    def effective_exposure_s(self) -> float:
        if self.exposure_s > 0.0:
            return float(self.exposure_s)
        return 0.5 / max(1e-6, float(self.fps))

    @property
    def effective_rolling_shutter_s(self) -> float:
        return max(0.0, float(self.rolling_shutter_fraction)) / max(
            1e-6, float(self.fps)
        )


# sRGB opto-electronic transfer function.  The synthetic renderer draws in an
# sRGB-like display space, so linearising before blur/noise lets us integrate
# light physically and gamma-encode the sensor output afterwards.
_SRGB_LUT = np.arange(256, dtype=np.float64) / 255.0
LINEAR_LUT = np.where(
    _SRGB_LUT <= 0.04045,
    _SRGB_LUT / 12.92,
    ((_SRGB_LUT + 0.055) / 1.055) ** 2.4,
).astype(np.float32)


def _srgb_encode_u8(linear: np.ndarray) -> np.ndarray:
    clipped = np.clip(linear, 0.0, 1.0)
    encoded = np.where(
        clipped <= 0.0031308,
        clipped * 12.92,
        1.055 * np.power(clipped, 1.0 / 2.4) - 0.055,
    )
    return np.clip(encoded * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


class SyntheticCamera:
    """Renders :class:`SyntheticScene` frames through a physical camera model."""

    def __init__(
        self,
        scene: SyntheticScene,
        physics: Optional[CameraPhysics] = None,
    ):
        self.scene = scene
        self.physics = physics or CameraPhysics()
        self.width = int(scene.width)
        self.height = int(scene.height)
        self._vignette = self._make_vignette()
        self._prnu = self._make_prnu()
        # 16-bit linear demosaic LUT: quantised sensor value -> sRGB byte.
        levels = (1 << max(8, min(16, int(self.physics.bit_depth)))) - 1
        digital = np.arange(65536, dtype=np.float32) / float(levels)
        self._gamma_lut = _srgb_encode_u8(digital)

    # ------------------------------------------------------------------
    # Fixed sensor maps
    # ------------------------------------------------------------------
    def _make_vignette(self) -> np.ndarray:
        strength = max(0.0, float(self.physics.vignette_strength))
        if strength <= 0.0:
            return np.ones((self.height, self.width), dtype=np.float32)
        y = np.linspace(-1.0, 1.0, self.height, dtype=np.float32)
        x = np.linspace(-1.0, 1.0, self.width, dtype=np.float32)
        r2 = (x[None, :] ** 2 + y[:, None] ** 2) * 0.5
        transmission = 1.0 - strength * r2
        return np.clip(transmission, 0.2, 1.0).astype(np.float32)

    def _make_prnu(self) -> np.ndarray:
        rms = max(0.0, float(self.physics.prnu_rms))
        if rms <= 0.0:
            return np.ones((self.height, self.width), dtype=np.float32)
        rng = np.random.default_rng(int(self.physics.noise_seed) ^ 0x50524E55)
        # Fixed photo-response non-uniformity is constant for every frame and
        # pixel, so it behaves like a real sensor's per-pixel gain map.
        return (
            1.0 + rng.standard_normal((self.height, self.width), dtype=np.float32) * rms
        ).astype(np.float32)

    # ------------------------------------------------------------------
    # Timing model
    # ------------------------------------------------------------------
    def _exposure_weights(self, elapsed: float):
        physics = self.physics
        exposure = max(0.0, physics.effective_exposure_s)
        readout = max(0.0, physics.effective_rolling_shutter_s)
        samples = max(1, int(physics.shutter_samples))
        if exposure <= 0.0 and readout <= 0.0:
            return [float(elapsed)], np.ones((1, self.height), dtype=np.float32)

        start = float(elapsed) - 0.5 * readout - 0.5 * exposure
        end = float(elapsed) + 0.5 * readout + 0.5 * exposure
        if samples == 1 or end <= start:
            times = [float(elapsed)]
            return times, np.ones((1, self.height), dtype=np.float32)
        times = list(np.linspace(start, end, samples, dtype=np.float64))
        # Piecewise-constant temporal cells approximate integration over each
        # row's exposure window.  With readout=0 every row gets the same
        # uniform shutter integration; with readout>0 rows sample later cells
        # progressively from top to bottom (rolling shutter skew + skew blur).
        boundaries = 0.5 * (np.asarray(times[:-1]) + np.asarray(times[1:]))
        cell_start = np.concatenate(([start], boundaries))
        cell_end = np.concatenate((boundaries, [end]))
        row_centers = float(elapsed) + (
            (np.arange(self.height, dtype=np.float64) + 0.5) / self.height - 0.5
        ) * readout
        if exposure <= 1e-12:
            row_start = row_centers
            row_end = row_centers + 1e-12
            duration = 1e-12
        else:
            row_start = row_centers - 0.5 * exposure
            row_end = row_centers + 0.5 * exposure
            duration = exposure
        weights = np.zeros((samples, self.height), dtype=np.float32)
        for k in range(samples):
            overlap = np.maximum(
                0.0,
                np.minimum(row_end, cell_end[k]) - np.maximum(row_start, cell_start[k]),
            )
            weights[k] = (overlap / duration).astype(np.float32)
        # Guard against floating point loss at sample edges.
        totals = weights.sum(axis=0)
        if np.any(totals <= 0.0):
            nearest = np.argmin(
                np.abs(
                    row_centers[None, :]
                    - np.asarray(times, dtype=np.float64)[:, None]
                ),
                axis=0,
            )
            for y in np.nonzero(totals <= 0.0)[0]:
                weights[nearest[y], y] = 1.0
            totals = weights.sum(axis=0)
        weights /= totals[None, :]
        return times, weights

    # ------------------------------------------------------------------
    # Imaging pipeline
    # ------------------------------------------------------------------
    def render(self, elapsed: float) -> np.ndarray:
        """Return one BGR frame seen through the simulated camera."""
        physics = self.physics
        cv2 = self.scene._cv()
        times, weights = self._exposure_weights(elapsed)
        linear = np.zeros((self.height, self.width, 3), dtype=np.float32)
        for sample_index, sample_time in enumerate(times):
            frame = self.scene.render(float(sample_time))
            sample_linear = LINEAR_LUT[frame]
            row_weights = weights[sample_index]
            if np.all(row_weights == row_weights[0]):
                linear += sample_linear * float(row_weights[0])
            else:
                # Only rows with nonzero weight for this temporal cell matter.
                active = np.nonzero(row_weights > 0.0)[0]
                if active.size:
                    for start, stop in _runs(active):
                        linear[start:stop] += (
                            sample_linear[start:stop]
                            * row_weights[start:stop, None, None]
                        )

        # Lens PSF.  Scale the angular blur with focal length in pixels so a
        # 4K frame uses the same physical lens as a 1080p frame.
        sigma = physics.lens_blur_sigma_px(self.width)
        if sigma >= 0.05:
            linear = cv2.GaussianBlur(
                linear,
                (0, 0),
                sigmaX=sigma,
                sigmaY=sigma,
                borderType=cv2.BORDER_REFLECT_101,
            )

        # Lens shading and exposure gain.  Auto exposure drifts slowly; LED or
        # mains flicker is integrated over each row's exposure window.
        t = float(elapsed)
        exposure_drift = 1.0
        if physics.auto_exposure_jitter > 0.0:
            exposure_drift += float(physics.auto_exposure_jitter) * (
                0.65 * math.sin(2.0 * math.pi * t / 2.7 + 0.4)
                + 0.35 * math.sin(2.0 * math.pi * t / 0.91 + 1.3)
            )
        flicker_hz = max(0.0, float(physics.flicker_hz))
        flicker_fraction = max(0.0, float(physics.flicker_fraction))
        row_gain = None
        if flicker_hz > 0.0 and flicker_fraction > 0.0:
            exposure = physics.effective_exposure_s
            readout = physics.effective_rolling_shutter_s
            row_time = t + (
                (np.arange(self.height, dtype=np.float32) + 0.5) / self.height - 0.5
            ) * readout
            # Mean of sin(2*pi*f*tau) over [t_row-T/2, t_row+T/2].
            if exposure > 1e-9:
                x = math.pi * flicker_hz * exposure
                attenuation = math.sin(x) / x if abs(x) > 1e-6 else 1.0
            else:
                attenuation = 1.0
            row_gain = 1.0 + flicker_fraction * attenuation * np.sin(
                2.0 * math.pi * flicker_hz * row_time
            ).astype(np.float32)
        gain = float(physics.exposure_gain) * exposure_drift
        sensor_light = linear * (gain * self._vignette)[:, :, None]
        if row_gain is not None:
            sensor_light *= row_gain[:, None, None]
        np.maximum(sensor_light, 0.0, out=sensor_light)

        # Bayer RGGB mosaic.  One photosite per pixel is much cheaper (and
        # more faithful) than adding independent noise to all three channels.
        frame_number = int(round(t * max(1.0, float(physics.fps))))
        rng = np.random.default_rng(
            (int(physics.noise_seed) + frame_number * 0x9E3779B1) & 0xFFFFFFFF
        )
        mosaic = np.empty((self.height, self.width), dtype=np.float32)
        # BGR channel order on disk: 0=B, 1=G, 2=R.
        mosaic[0::2, 0::2] = sensor_light[0::2, 0::2, 2]  # R
        mosaic[0::2, 1::2] = sensor_light[0::2, 1::2, 1]  # G
        mosaic[1::2, 0::2] = sensor_light[1::2, 0::2, 1]  # G
        mosaic[1::2, 1::2] = sensor_light[1::2, 1::2, 0]  # B
        del sensor_light, linear
        # White balance gains are applied per colour plane before photons are
        # counted, which is how analogue/digital channel gain behaves.
        wr, wg, wb = (float(v) for v in physics.white_balance_rgb)
        wb_map = np.ones((self.height, self.width), dtype=np.float32)
        wb_map[0::2, 0::2] = wr
        wb_map[0::2, 1::2] = wg
        wb_map[1::2, 0::2] = wg
        wb_map[1::2, 1::2] = wb
        mosaic *= wb_map
        del wb_map

        full_well = max(1.0, float(physics.full_well_electrons))
        electrons = np.maximum(mosaic, 0.0) * full_well
        electrons *= self._prnu
        # Photon shot noise: the number of collected electrons is Poisson.
        electrons = rng.poisson(electrons).astype(np.float32)
        if physics.dark_current_electrons > 0.0:
            electrons += rng.poisson(
                float(physics.dark_current_electrons), size=electrons.shape
            ).astype(np.float32)
        if physics.row_noise_electrons > 0.0:
            row_offsets = rng.normal(
                0.0,
                float(physics.row_noise_electrons),
                self.height,
            ).astype(np.float32)
            electrons += row_offsets[:, None]
        if physics.read_noise_electrons > 0.0:
            # Read noise is independent per photosite.
            electrons += rng.normal(
                0.0,
                float(physics.read_noise_electrons),
                (self.height, self.width),
            ).astype(np.float32)
        saturation = full_well * max(1.0, wr, wg, wb)
        levels = (1 << max(8, min(16, int(physics.bit_depth)))) - 1
        digital = np.clip(electrons / saturation, 0.0, 1.0) * float(levels)
        mosaic16 = np.rint(digital).astype(np.uint16)
        # OpenCV's BG/Bayer naming is relative to a BGGR 2x2 cell; our RGGB
        # top-left-R mosaic therefore uses COLOR_BayerBG2BGR (verified against
        # a synthetic impulse image).
        demosaiced = cv2.cvtColor(mosaic16, cv2.COLOR_BayerBG2BGR)
        return self._gamma_lut[demosaiced]


def _runs(indices: np.ndarray):
    """Yield half-open ``(start, stop)`` slices of consecutive integers."""
    if indices.size == 0:
        return
    start = int(indices[0])
    previous = start
    for value in indices[1:]:
        current = int(value)
        if current != previous + 1:
            yield start, previous + 1
            start = current
        previous = current
    yield start, previous + 1


def marker_ground_truth(
    scene: SyntheticScene,
    elapsed: float,
    margin_px: float = 2.0,
) -> dict[int, np.ndarray]:
    """Project visible marker corners at ``elapsed`` into image coordinates."""
    result: dict[int, np.ndarray] = {}
    poses = scene.object_poses(float(elapsed))
    width = int(scene.width)
    height = int(scene.height)
    for name, board in scene.boards.items():
        object_position, object_rotation = poses.get(name, (None, None))
        if object_position is None or object_rotation is None:
            continue
        for marker in board.markers:
            corners = scene._project_board_points(
                board,
                object_position,
                object_rotation,
                marker.object_points(),
            )
            if corners is None:
                continue
            if (
                corners[:, 0].min() < margin_px
                or corners[:, 0].max() > width - 1 - margin_px
                or corners[:, 1].min() < margin_px
                or corners[:, 1].max() > height - 1 - margin_px
            ):
                continue
            result[int(marker.marker_id)] = np.asarray(corners, dtype=np.float64)
    return result
