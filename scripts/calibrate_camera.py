#!/usr/bin/env python3
"""Calibrate a webcam for marker tracking.

The app falls back to a 65° horizontal field-of-view estimate when no
calibration exists. A real chessboard calibration improves marker depth and
off-centre accuracy, especially for wide-angle webcams.

Usage:

    python scripts/calibrate_camera.py --camera 0 --width 1280 --height 720 \
        --cols 9 --rows 6 --square-mm 25

Print a chessboard with 9x6 **inner** corners (10x7 squares) or pass the right
counts for your board. Hold it in front of the camera, press SPACE for each
pose (at least 8, ideally 15–20), varying distance, tilt and image position.
Press q or Esc to finish. The resulting JSON can be copied to the app config
directory as ``camera_calibration.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DESKTOP_ROOT = REPO_ROOT / "desktop"
if str(DESKTOP_ROOT) not in sys.path:
    sys.path.insert(0, str(DESKTOP_ROOT))

from openvrcardboard.calibration import (  # noqa: E402
    calibrate_camera_views,
    detect_chessboard,
)


def load_cv2():
    try:
        import cv2
    except ImportError:
        raise SystemExit(
            "camera calibration needs opencv-contrib-python:\n"
            "  pip install opencv-contrib-python"
        )
    return cv2


def find_corners(
    cv2, gray, pattern: tuple[int, int], *, accurate: bool = False
):
    """Detect chessboard corners with the same detector as the desktop app.

    Live preview frames use the fast downscaled search; pressing SPACE
    re-detects the displayed frame at full resolution before storing the view,
    so aiming stays responsive without sacrificing calibration precision.
    """
    del cv2  # kept in the signature for callers of the historical helper
    corners = detect_chessboard(
        gray, pattern[0], pattern[1], accurate=accurate
    )
    return corners is not None, corners


def write_calibration(path: Path, width: int, height: int, matrix, distortion) -> Path:
    payload = {
        "width": int(width),
        "height": int(height),
        "camera_matrix": np.asarray(matrix, dtype=float).tolist(),
        "distortion_coefficients": np.asarray(distortion, dtype=float).reshape(-1).tolist(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            handle.write(json.dumps(payload, indent=2) + "\n")
        os.replace(temporary, path)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--cols", type=int, default=9, help="inner corners along width")
    parser.add_argument("--rows", type=int, default=6, help="inner corners along height")
    parser.add_argument("--square-mm", type=float, default=25.0)
    parser.add_argument("--samples", type=int, default=30, help="maximum accepted views")
    parser.add_argument(
        "--output",
        default="camera_calibration.json",
        help="output JSON path (default: ./camera_calibration.json)",
    )
    args = parser.parse_args(argv)

    if args.cols < 2 or args.rows < 2:
        raise SystemExit("--cols and --rows must be at least 2")
    if args.width <= 0 or args.height <= 0:
        raise SystemExit("--width and --height must be positive")
    if args.fps <= 0:
        raise SystemExit("--fps must be positive")
    if args.square_mm <= 0:
        raise SystemExit("--square-mm must be positive")
    if args.samples < 8:
        raise SystemExit("--samples must be at least 8")

    cv2 = load_cv2()
    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise SystemExit(f"could not open camera index {args.camera}")
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    capture.set(cv2.CAP_PROP_FPS, args.fps)

    pattern = (args.cols, args.rows)
    views: list[np.ndarray] = []
    frame_size = (0, 0)
    window = "OpenVR Cardboard camera calibration"
    print("SPACE: capture a view | q/Esc: finish | need at least 8 views")

    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                print("camera returned no frame", file=sys.stderr)
                break
            height, width = frame.shape[:2]
            frame_size = (width, height)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = find_corners(cv2, gray, pattern)
            preview = frame.copy()
            if found and corners is not None:
                cv2.drawChessboardCorners(preview, pattern, corners, found)
            cv2.putText(
                preview,
                f"views {len(views)}/{args.samples}  SPACE capture  q finish",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 120) if found else (0, 180, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == 32 and found and len(views) < args.samples:
                refined, refined_corners = find_corners(
                    cv2, gray, pattern, accurate=True
                )
                if not refined or refined_corners is None:
                    print(
                        "board moved while refining corners; hold still and "
                        "press SPACE again"
                    )
                    continue
                views.append(
                    np.asarray(refined_corners, dtype=np.float32).reshape(-1, 1, 2)
                )
                print(f"captured view {len(views)} at {width}x{height}")
                if len(views) >= args.samples:
                    break
    finally:
        capture.release()
        cv2.destroyAllWindows()

    if len(views) < 8:
        raise SystemExit(
            f"only {len(views)} views captured; at least 8 are needed "
            "(15–20 well-spread views are better)"
        )

    try:
        result = calibrate_camera_views(
            views,
            frame_size,
            args.cols,
            args.rows,
            args.square_mm,
        )
    except (cv2.error, ValueError, RuntimeError) as exc:
        raise SystemExit(
            f"camera calibration failed: {exc}; capture more varied views"
        ) from exc
    model, rms, errors = result
    rejected = tuple(getattr(result, "rejected_indices", ()))
    path = write_calibration(
        Path(args.output).expanduser(),
        frame_size[0],
        frame_size[1],
        model.matrix,
        model.distortion,
    )
    print(f"wrote {path}")
    print(f"reprojection RMS error: {rms:.3f} px")
    if errors.size:
        print(
            f"per-view error: mean {errors.mean():.2f} px, "
            f"worst {errors.max():.2f} px"
        )
    if rejected:
        noun = "view" if len(rejected) == 1 else "views"
        indices = ", ".join(str(index + 1) for index in rejected)
        print(f"ignored {len(rejected)} outlier {noun} from the solve ({indices})")
    if rms > 1.0:
        print("warning: RMS above 1 px; recapture with less blur and more varied views")
    print(
        "copy it to the app config directory as camera_calibration.json, or set "
        "camera.calibration_file to this absolute path"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
