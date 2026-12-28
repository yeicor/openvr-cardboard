from dataclasses import replace
from pathlib import Path

import pytest

from openvrcardboard.config import AppConfig
from openvrcardboard.printables import (
    PrintableError,
    generate_boards,
    generate_boards_pdf,
    generate_calibration_board,
)

cv2 = pytest.importorskip("cv2")
if not hasattr(cv2, "aruco"):
    pytest.skip("OpenCV aruco module is required for printable tests", allow_module_level=True)


def test_generate_boards_writes_printable_sheets(tmp_path: Path):
    from openvrcardboard.boards import boards_from_config

    config = AppConfig()
    boards = boards_from_config(config.tracking)
    sheet = generate_boards(
        tmp_path / "markers", boards, config.camera.dictionary, dpi=150
    )
    page = sheet.read_text(encoding="utf-8")
    assert "DICT_3X3_15" in page
    assert "200 × 112 mm" in page
    assert "central ID 0" in page
    assert "ID 14" in page
    pdf = tmp_path / "markers" / "boards.pdf"
    assert pdf.is_file()
    assert pdf.read_bytes().startswith(b"%PDF-")
    pngs = sorted(path.name for path in (tmp_path / "markers").glob("*.png"))
    assert len(pngs) == 15
    assert "hmd_id_000.png" in pngs
    assert "right_id_014.png" in pngs
    readme = (tmp_path / "markers" / "README.txt").read_text(encoding="utf-8")
    assert "A4 portrait" in readme
    assert "DICT_3X3_15" in readme


def test_board_generators_reject_marker_ids_outside_the_dictionary(tmp_path: Path):
    from openvrcardboard.boards import boards_from_config

    config = AppConfig()
    boards = boards_from_config(config.tracking)
    hmd = boards["hmd"]
    invalid_marker = replace(hmd.central, marker_id=99)
    boards["hmd"] = replace(
        hmd,
        markers=tuple(
            invalid_marker if marker is hmd.central else marker
            for marker in hmd.markers
        ),
    )
    with pytest.raises(PrintableError, match="marker ID 99 is outside"):
        generate_boards(tmp_path / "markers", boards, config.camera.dictionary)
    with pytest.raises(PrintableError, match="marker ID 99 is outside"):
        generate_boards_pdf(
            tmp_path / "markers" / "boards.pdf",
            boards,
            config.camera.dictionary,
        )


def test_generate_boards_pdf_rotates_nonstandard_boards_onto_portrait_pages(
    tmp_path: Path,
):
    from openvrcardboard.boards import boards_from_config

    config = AppConfig()
    boards = boards_from_config(config.tracking)
    hmd = boards["hmd"]
    boards["hmd"] = replace(hmd, width_m=0.25, height_m=0.12)
    pdf = generate_boards_pdf(
        tmp_path / "boards.pdf", boards, config.camera.dictionary
    )
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF-")
    assert b"/Count 3" in data
    assert b"0 1 -1 0 " in data


def test_generate_boards_pdf_reports_oversized_nonstandard_boards(tmp_path: Path):
    from openvrcardboard.boards import boards_from_config

    config = AppConfig()
    boards = boards_from_config(config.tracking)
    hmd = boards["hmd"]
    boards["hmd"] = replace(hmd, width_m=0.30, height_m=0.30)
    with pytest.raises(
        PrintableError,
        match="does not fit an A4 portrait page at actual size",
    ):
        generate_boards_pdf(
            tmp_path / "boards.pdf", boards, config.camera.dictionary
        )


def test_generate_calibration_board_uses_configured_geometry(tmp_path: Path):
    sheet = generate_calibration_board(tmp_path / "calibration")
    page = sheet.read_text(encoding="utf-8")
    assert "9 × 6 inner corners" in page
    assert 'width="250.000mm" height="175.000mm"' in page
    notes = (tmp_path / "calibration" / "CALIBRATION.txt").read_text(encoding="utf-8")
    assert "9 x 6" in notes
    assert "25.0 mm" in notes
    assert "A4/Letter landscape" in notes
