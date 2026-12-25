"""Unit coverage for the physically motivated synthetic camera model."""

from __future__ import annotations

import json

import numpy as np
import pytest

from openvrcardboard.boards import boards_from_config
from openvrcardboard.config import AppConfig
from openvrcardboard.synthetic import SyntheticScene

cv2 = pytest.importorskip("cv2")
if not hasattr(cv2, "aruco"):
    pytest.skip(
        "OpenCV aruco module is required for synthetic camera tests",
        allow_module_level=True,
    )

from openvrcardboard.synthetic_camera import (  # noqa: E402
    CameraPhysics,
    SyntheticCamera,
    marker_ground_truth,
)


@pytest.fixture(scope="module")
def scene():
    config = AppConfig()
    return SyntheticScene(
        640,
        480,
        dictionary=config.camera.dictionary,
        boards=boards_from_config(config.tracking),
    )


def test_camera_physics_to_dict_is_json_serialisable_with_derived_terms():
    physics = CameraPhysics(
        fps=120.0,
        exposure_s=0.004,
        rolling_shutter_fraction=0.5,
        white_balance_rgb=(1.1, 1.0, 0.9),
        noise_seed=17,
    )
    data = physics.to_dict()
    assert data["effective_exposure_s"] == pytest.approx(0.004)
    assert data["effective_rolling_shutter_s"] == pytest.approx(0.5 / 120.0)
    assert data["white_balance_rgb"] == [1.1, 1.0, 0.9]
    assert data["noise_seed"] == 17
    assert json.loads(json.dumps(data))["fps"] == 120.0

    auto = CameraPhysics(fps=50.0)
    assert auto.effective_exposure_s == pytest.approx(0.5 / 50.0)

    assert physics.lens_blur_sigma_px(1920) == pytest.approx(0.55)
    with_width = physics.to_dict(width=3840)
    assert with_width["effective_lens_blur_sigma_px_at_current_width"] == pytest.approx(
        physics.lens_blur_sigma_1080p_px * 2.0
    )
    assert physics.to_dict()["effective_lens_blur_sigma_px_at_current_width"] is None


def test_rolling_shutter_gives_each_row_normalised_time_weights(scene):
    physics = CameraPhysics(
        fps=100.0,
        exposure_s=0.004,
        rolling_shutter_fraction=0.5,
        shutter_samples=5,
    )
    camera = SyntheticCamera(scene, physics)
    times, weights = camera._exposure_weights(0.25)
    assert len(times) == 5
    assert weights.shape == (5, scene.height)
    assert np.allclose(weights.sum(axis=0), 1.0, atol=1e-5)
    # Progressive readout shifts the exposure window from top to bottom, so
    # the temporal cell weights cannot all be identical across rows.
    assert not np.allclose(weights[:, 0], weights[:, -1])
    assert np.max(np.abs(weights[:, 0] - weights[:, -1])) > 0.05

    global_shutter = SyntheticCamera(
        scene,
        CameraPhysics(
            fps=100.0,
            exposure_s=0.004,
            rolling_shutter_fraction=0.0,
            shutter_samples=5,
        ),
    )
    _, global_weights = global_shutter._exposure_weights(0.25)
    assert np.allclose(global_weights, global_weights[:, :1], atol=1e-5)


def test_synthetic_camera_render_is_deterministic_and_sensor_noise_is_seeded(scene):
    physics = CameraPhysics(fps=30.0, shutter_samples=3, noise_seed=99)
    first = SyntheticCamera(scene, physics)
    second = SyntheticCamera(scene, physics)
    frame = first.render(0.0)
    assert frame.shape == (scene.height, scene.width, 3)
    assert frame.dtype == np.uint8
    assert np.array_equal(frame, first.render(0.0))
    assert np.array_equal(frame, second.render(0.0))
    assert not np.array_equal(frame, first.render(1.0 / 30.0))

    other_seed = SyntheticCamera(
        scene, CameraPhysics(fps=30.0, shutter_samples=3, noise_seed=100)
    ).render(0.0)
    assert not np.array_equal(frame, other_seed)
    # The realistic camera must differ substantially from the ideal renderer.
    ideal = scene.render(0.0)
    assert np.abs(frame.astype(np.int16) - ideal.astype(np.int16)).mean() > 1.0


def test_dark_current_is_independent_per_photosite():
    class _BlackScene:
        width = 64
        height = 48

        def _cv(self):
            return cv2

        def render(self, elapsed):
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)

    physics = CameraPhysics(
        fps=30.0,
        exposure_s=0.001,
        shutter_samples=1,
        rolling_shutter_fraction=0.0,
        lens_blur_sigma_1080p_px=0.0,
        vignette_strength=0.0,
        read_noise_electrons=0.0,
        dark_current_electrons=40.0,
        row_noise_electrons=0.0,
        prnu_rms=0.0,
        auto_exposure_jitter=0.0,
        flicker_fraction=0.0,
        exposure_gain=0.0,
        white_balance_rgb=(1.0, 1.0, 1.0),
        noise_seed=123,
    )
    frame = SyntheticCamera(_BlackScene(), physics).render(0.0)
    # A single scalar Poisson draw would give every photosite the same dark
    # current; real dark current shot noise varies independently per pixel.
    assert float(frame[:, :, 1].std()) > 1.0

    physics.dark_current_electrons = 0.0
    clean = SyntheticCamera(_BlackScene(), physics).render(0.0)
    assert not clean.any()


def test_marker_ground_truth_projects_visible_markers(scene):
    truth = marker_ground_truth(scene, 0.0)
    assert truth
    assert {0, 5, 10} <= set(truth)
    for corners in truth.values():
        assert corners.shape == (4, 2)
        assert np.all(np.isfinite(corners))
        assert corners[:, 0].min() >= 2.0
        assert corners[:, 0].max() <= scene.width - 3.0
        assert corners[:, 1].min() >= 2.0
        assert corners[:, 1].max() <= scene.height - 3.0
    # A margin larger than the frame excludes every marker.
    assert marker_ground_truth(scene, 0.0, margin_px=float(scene.width)) == {}
