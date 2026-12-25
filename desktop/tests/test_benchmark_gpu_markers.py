"""Unit coverage for the GPU marker benchmark source/configuration helpers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _load_benchmark():
    spec = importlib.util.spec_from_file_location(
        "_benchmark_gpu_markers", SCRIPTS / "benchmark_gpu_markers.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


benchmark = _load_benchmark()


def _synthetic_args(profile: str) -> SimpleNamespace:
    return SimpleNamespace(
        video=None,
        images=None,
        webcam=None,
        width=320,
        height=240,
        frames=2,
        fps=30.0,
        camera_profile=profile,
        exposure_ms=4.0,
        shutter_samples=2,
        rolling_shutter_fraction=0.4,
        lens_blur=0.3,
        vignette=0.1,
        full_well=4000.0,
        read_noise=5.0,
        prnu=0.005,
        flicker_fraction=0.01,
        noise_seed=7,
        crf=30.0,
    )


@pytest.mark.parametrize("profile", ["realistic", "ideal"])
def test_load_source_covers_synthetic_camera_profiles(profile):
    if not benchmark.find_ffmpeg():
        pytest.skip("ffmpeg is required for the synthetic benchmark")
    source = benchmark._load_source(_synthetic_args(profile))
    assert source["width"] == 320
    assert source["height"] == 240
    assert source["codec"] == "h264"
    assert source["source_kind"] == "synthetic"
    assert source["description"].startswith(f"synthetic-{profile}")
    assert len(source["access_units"]) == 2
    assert len(source["truth"]) == 2
    expected_truth = benchmark.marker_ground_truth(
        benchmark.SyntheticScene(
            320,
            240,
            dictionary=benchmark.AppConfig().camera.dictionary,
            boards=benchmark.boards_from_config(benchmark.AppConfig().tracking),
        ),
        0.0,
    )
    assert set(source["truth"][0]) == set(expected_truth)
    for marker_id, expected in expected_truth.items():
        assert np.allclose(source["truth"][0][marker_id], expected)
    assert source["encoder"]["codec"] == "libx264"
    assert source["encoder"]["crf"] == 30.0
    assert source["encoder"]["fps"] == 30.0
    if profile == "realistic":
        physics = source["camera_physics"]
        assert physics is not None
        assert physics["fps"] == 30.0
        assert physics["exposure_s"] == pytest.approx(0.004)
        assert physics["shutter_samples"] == 2
        assert physics["rolling_shutter_fraction"] == pytest.approx(0.4)
        assert physics["noise_seed"] == 7
        assert physics["effective_exposure_s"] == pytest.approx(0.004)
        assert physics["effective_rolling_shutter_s"] == pytest.approx(0.4 / 30.0)
        assert physics["width"] == 320
        assert physics["height"] == 240
        expected_blur = 0.3 * 320 / 1920.0
        assert physics["lens_blur_sigma_px"] == pytest.approx(expected_blur)
        assert physics["effective_lens_blur_sigma_px_at_current_width"] == pytest.approx(
            expected_blur
        )
    else:
        assert source["camera_physics"] is None


def test_load_source_raw_hevc_respects_frame_limit(tmp_path):
    def aud_and_picture(seed: int) -> bytes:
        # Annex-B NAL headers: AUD (type 35) and IDR_W_RADL (type 19).  Only the
        # header bytes matter to the access-unit splitter.
        return (
            b"\x00\x00\x00\x01" + bytes([35 << 1, 1, 0x10])
            + b"\x00\x00\x00\x01" + bytes([19 << 1, 1, seed & 0xFF])
        )

    path = tmp_path / "clip.hevc"
    path.write_bytes(b"".join(aud_and_picture(index) for index in range(4)))
    args = SimpleNamespace(
        video=path, width=7680, height=4320, frames=3, random=False
    )
    source = benchmark._load_source(args)
    assert source["codec"] == "hevc"
    assert source["width"] == 7680
    assert source["height"] == 4320
    assert source["description"] == f"hevc:{path}"
    assert source["camera_physics"] is None
    assert source["truth"] is None
    assert len(source["access_units"]) == 3
    assert all(keyframe for _payload, keyframe in source["access_units"])
