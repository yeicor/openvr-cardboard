"""Printable marker boards and calibration chessboards.

Both the desktop app and ``scripts/generate_markers.py`` use this module so the
HTML that users print is always generated from the same board geometry the
tracker expects.  Sheets are written in millimetres and must be printed at
100% / actual size.
"""

from __future__ import annotations

import html
import math
from pathlib import Path

from .aruco import get_dictionary, marker_image
from .boards import BoardSpec


class PrintableError(RuntimeError):
    """Raised when board generation needs a missing dependency or ID."""


_PDF_MM = 72.0 / 25.4
_PDF_PAGE_W_MM = 210.0
_PDF_PAGE_H_MM = 297.0


def _pdf_num(value: float) -> str:
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _pdf_text(text: str) -> str:
    cleaned = text.encode("ascii", "replace").decode("ascii")
    return cleaned.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class _PdfPage:
    """Minimal vector content stream builder for one A4 landscape page."""

    def __init__(self) -> None:
        self.ops: list[str] = []

    def rect(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        *,
        fill: str | None = None,
        stroke: str | None = None,
        line_width: float = 0.2,
        dash: tuple[float, float] | None = None,
    ) -> None:
        if fill is not None:
            self.ops.append(f"{fill} g")
        if stroke is not None:
            self.ops.append(f"{stroke} G")
            self.ops.append(f"{_pdf_num(line_width * _PDF_MM)} w")
            if dash is not None:
                self.ops.append(
                    f"[{_pdf_num(dash[0] * _PDF_MM)} "
                    f"{_pdf_num(dash[1] * _PDF_MM)}] 0 d"
                )
            op = "B" if fill is not None else "S"
            self.ops.append(
                f"{_pdf_num(x * _PDF_MM)} {_pdf_num(y * _PDF_MM)} "
                f"{_pdf_num(width * _PDF_MM)} {_pdf_num(height * _PDF_MM)} re {op}"
            )
            if dash is not None:
                self.ops.append("[] 0 d")
        elif fill is not None:
            self.ops.append(
                f"{_pdf_num(x * _PDF_MM)} {_pdf_num(y * _PDF_MM)} "
                f"{_pdf_num(width * _PDF_MM)} {_pdf_num(height * _PDF_MM)} re f"
            )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        line_width: float = 0.2,
        gray: float = 0.0,
    ) -> None:
        self.ops.append(f"{gray} G {_pdf_num(line_width * _PDF_MM)} w")
        self.ops.append(
            f"{_pdf_num(x1 * _PDF_MM)} {_pdf_num(y1 * _PDF_MM)} m "
            f"{_pdf_num(x2 * _PDF_MM)} {_pdf_num(y2 * _PDF_MM)} l S"
        )

    def text(
        self,
        x: float,
        y: float,
        text: str,
        size: float = 8.0,
        *,
        bold: bool = False,
        gray: float = 0.0,
        angle: float = 0.0,
    ) -> None:
        font = "F2" if bold else "F1"
        c = math.cos(math.radians(angle))
        s = math.sin(math.radians(angle))
        self.ops.append(
            f"BT /{font} {_pdf_num(size)} Tf {gray} g "
            f"{_pdf_num(c)} {_pdf_num(s)} {_pdf_num(-s)} {_pdf_num(c)} "
            f"{_pdf_num(x * _PDF_MM)} {_pdf_num(y * _PDF_MM)} Tm "
            f"({_pdf_text(text)}) Tj ET"
        )

    def transform(self, x: float, y: float, angle: float) -> None:
        c = math.cos(math.radians(angle))
        s = math.sin(math.radians(angle))
        self.ops.append("q")
        self.ops.append(
            f"{_pdf_num(c)} {_pdf_num(s)} {_pdf_num(-s)} {_pdf_num(c)} "
            f"{_pdf_num(x * _PDF_MM)} {_pdf_num(y * _PDF_MM)} cm"
        )

    def restore(self) -> None:
        self.ops.append("Q")


def _write_pdf(path: Path, pages: list[_PdfPage], title: str) -> Path:
    """Write uncompressed vector PDF pages with base-14 Helvetica text."""
    objects: list[bytes] = []

    def add(data: str | bytes) -> int:
        payload = data.encode("ascii") if isinstance(data, str) else data
        objects.append(payload)
        return len(objects)

    catalog_id = add("")
    pages_id = add("")
    regular_font = add(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    )
    bold_font = add(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"
    )
    page_ids: list[int] = []
    for page in pages:
        stream = ("\n".join(page.ops) + "\n").encode("ascii")
        content_id = add(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"endstream"
        )
        page_id = add(
            f"<< /Type /Page /Parent {pages_id} 0 R "
            f"/MediaBox [0 0 {_pdf_num(_PDF_PAGE_W_MM * _PDF_MM)} "
            f"{_pdf_num(_PDF_PAGE_H_MM * _PDF_MM)}] "
            f"/Resources << /Font << /F1 {regular_font} 0 R "
            f"/F2 {bold_font} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        )
        page_ids.append(page_id)
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>"
    ).encode("ascii")
    objects[catalog_id - 1] = (
        f"<< /Type /Catalog /Pages {pages_id} 0 R >>"
    ).encode("ascii")
    info_id = add(
        f"<< /Title ({_pdf_text(title)}) /Author (OpenVR Cardboard) "
        f"/Producer (OpenVR Cardboard) >>"
    )
    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for index, payload in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{index} 0 obj\n".encode("ascii"))
        output.extend(payload)
        output.extend(b"\nendobj\n")
    xref_offset = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R "
        f"/Info {info_id} 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode(
            "ascii"
        )
    )
    path.write_bytes(bytes(output))
    return path


def _dictionary_capacity(dictionary) -> int:
    capacity_bytes = getattr(dictionary, "bytesList", None)
    return int(capacity_bytes.shape[0]) if capacity_bytes is not None else 0


def _validate_marker_id(marker_id: int, dictionary_name: str, capacity: int) -> None:
    if marker_id < 0 or (capacity and marker_id >= capacity):
        raise PrintableError(
            f"marker ID {marker_id} is outside {dictionary_name} "
            f"(valid range 0-{capacity - 1})"
        )


def _marker_grid(cv2, dictionary, marker_id: int) -> list[list[bool]]:
    """Return the full marker grid (border included), True where white."""
    marker_cells = int(getattr(dictionary, "markerSize", 3)) + 2
    pixels = max(32, marker_cells * 10)
    image = marker_image(cv2, dictionary, int(marker_id), pixels)
    if getattr(image, "ndim", 2) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = image.shape[:2]
    grid: list[list[bool]] = []
    for row in range(marker_cells):
        y = min(height - 1, int((row + 0.5) * height / marker_cells))
        cells = []
        for col in range(marker_cells):
            x = min(width - 1, int((col + 0.5) * width / marker_cells))
            cells.append(bool(int(image[y, x]) > 127))
        grid.append(cells)
    return grid


def _draw_pdf_marker(
    page: _PdfPage,
    grid: list[list[bool]],
    cx: float,
    cy: float,
    size: float,
) -> None:
    half = size * 0.5
    cells = len(grid)
    module = size / cells
    page.rect(cx - half, cy - half, size, size, fill="0")
    for row, values in enumerate(grid):
        for col, white in enumerate(values):
            if not white:
                continue
            x = cx - half + col * module
            y_top = cy + half - row * module
            page.rect(x, y_top - module, module, module, fill="1")


def _draw_pdf_board(
    page: _PdfPage,
    board: BoardSpec,
    grids: dict[int, list[list[bool]]],
    center_x: float,
    center_y: float,
    angle: float,
) -> None:
    width = float(board.width_m) * 1000.0
    height = float(board.height_m) * 1000.0
    page.transform(center_x, center_y, angle)
    page.rect(-width * 0.5, -height * 0.5, width, height, fill="1")
    for marker in board.markers:
        _draw_pdf_marker(
            page,
            grids[int(marker.marker_id)],
            float(marker.center_x_m) * 1000.0,
            float(marker.center_y_m) * 1000.0,
            float(marker.size_m) * 1000.0,
        )
    page.rect(
        -width * 0.5,
        -height * 0.5,
        width,
        height,
        stroke="0.55",
        line_width=0.3,
        dash=(2.0, 1.5),
    )
    page.restore()


def _draw_top_arrow(page: _PdfPage, x: float, y_base: float) -> None:
    # Boards are upright on portrait pages, so printed TOP is page-up.
    y_tip = y_base + 8.0
    page.line(x, y_base, x, y_tip, line_width=0.35)
    page.line(x, y_tip, x - 1.6, y_tip - 3.0, line_width=0.35)
    page.line(x, y_tip, x + 1.6, y_tip - 3.0, line_width=0.35)
    page.text(x - 13.0, y_base + 1.0, "TOP", size=6.0, bold=True)


def _draw_ruler_vertical(
    page: _PdfPage, x: float, y_bottom: float, length: float = 100.0
) -> None:
    page.line(x, y_bottom, x, y_bottom + length, line_width=0.35)
    for index in range(11):
        y = y_bottom + index * 10.0
        tick = 3.0 if index % 5 == 0 else 1.8
        page.line(x - tick, y, x, y, line_width=0.35)
    page.text(
        x + 1.8,
        y_bottom + length * 0.5 - 10.0,
        "100 mm check",
        size=6.5,
        gray=0.2,
        angle=90,
    )


def _draw_ruler_horizontal(
    page: _PdfPage, x_left: float, y: float, length: float = 100.0
) -> None:
    page.line(x_left, y, x_left + length, y, line_width=0.35)
    for index in range(11):
        x = x_left + index * 10.0
        tick = 3.0 if index % 5 == 0 else 1.8
        page.line(x, y, x, y + tick, line_width=0.35)
    page.text(x_left, y + 4.0, "100 mm check", size=6.5, gray=0.2)


def _id_range_text(board: BoardSpec) -> str:
    ids = [int(marker.marker_id) for marker in board.markers]
    ordered = sorted(ids)
    if ordered and ordered == list(range(ordered[0], ordered[-1] + 1)):
        return f"IDs {ordered[0]}-{ordered[-1]}"
    return "IDs " + ",".join(str(value) for value in ids)


def _board_size_text(board: BoardSpec) -> str:
    central_mm = float(board.central.size_m) * 1000.0
    peripheral = [m for m in board.markers if m is not board.central]
    sizes = {round(float(marker.size_m) * 1000.0) for marker in peripheral}
    if len(sizes) == 1:
        peripheral_mm = next(iter(sizes))
        return f"{central_mm:.0f} + {len(peripheral)}x{peripheral_mm:.0f} mm"
    return f"central {central_mm:.0f} mm"


def _page_label_block(
    page: _PdfPage,
    x: float,
    y: float,
    board: BoardSpec,
) -> None:
    page.text(
        x,
        y,
        f"{board.name.upper()} board | {_id_range_text(board)} | "
        f"{_board_size_text(board)} | "
        f"{float(board.width_m) * 1000:.0f} x "
        f"{float(board.height_m) * 1000:.0f} mm",
        size=7.0,
        bold=True,
    )


def _standard_pdf_pages(
    boards: dict[str, BoardSpec],
    dictionary_name: str,
    grids: dict[int, list[list[bool]]],
) -> list[_PdfPage]:
    """Two-page portrait A4 layout for the three 200 x 112 mm boards."""
    items = list(boards.values())
    pages: list[_PdfPage] = []
    center_x = _PDF_PAGE_W_MM * 0.5

    # Page 1: first two boards upright, stacked vertically.
    page = _PdfPage()
    page.rect(0, 0, _PDF_PAGE_W_MM, _PDF_PAGE_H_MM, fill="1")
    top_center_y = 201.0
    bottom_center_y = 76.0
    _draw_pdf_board(page, items[0], grids, center_x, top_center_y, 0.0)
    _page_label_block(page, 7.0, 264.0, items[0])
    _draw_top_arrow(page, 198.0, 262.0)
    _draw_pdf_board(page, items[1], grids, center_x, bottom_center_y, 0.0)
    _page_label_block(page, 7.0, 139.0, items[1])
    _draw_top_arrow(page, 198.0, 134.0)
    page.text(
        7.0, 286.0, "OpenVR Cardboard - marker boards", size=12.0, bold=True
    )
    page.text(
        7.0,
        279.0,
        f"{dictionary_name} | Page 1 / 2 | A4 portrait | print at 100% / actual size",
        size=7.0,
    )
    _draw_ruler_horizontal(page, 10.0, 7.0, 100.0)
    pages.append(page)

    # Page 2: third board on top and the full geometry/instruction panel.
    page = _PdfPage()
    page.rect(0, 0, _PDF_PAGE_W_MM, _PDF_PAGE_H_MM, fill="1")
    page.text(
        7.0, 286.0, "OpenVR Cardboard - definitive marker boards", size=12.0, bold=True
    )
    page.text(
        7.0,
        279.0,
        f"{dictionary_name} | Page 2 / 2 | A4 portrait | print at 100% / actual size",
        size=7.0,
    )
    top_center_y = 198.0
    _draw_pdf_board(page, items[2], grids, center_x, top_center_y, 0.0)
    _page_label_block(page, 7.0, 261.0, items[2])
    _draw_top_arrow(page, 198.0, 256.0)

    tx = 9.0
    first = items[0]
    cut_w = float(first.width_m) * 1000.0
    cut_h = float(first.height_m) * 1000.0
    central_mm = float(first.central.size_m) * 1000.0
    central_ids = " / ".join(str(int(b.central.marker_id)) for b in items)
    peripheral = [m for m in first.markers if m is not first.central]
    peripheral_sizes = {
        round(float(marker.size_m) * 1000.0) for marker in peripheral
    }
    peripheral_mm = (
        f"{len(peripheral)} x {next(iter(peripheral_sizes)):.0f} x "
        f"{next(iter(peripheral_sizes)):.0f} mm each"
        if len(peripheral_sizes) == 1
        else f"{len(peripheral)} markers (see board geometry)"
    )
    px = max((abs(float(m.center_x_m)) * 1000.0 for m in peripheral), default=0.0)
    py = max((abs(float(m.center_y_m)) * 1000.0 for m in peripheral), default=0.0)
    marker_min_x = min(
        float(m.center_x_m) * 1000.0 - float(m.size_m) * 500.0
        for m in first.markers
    )
    marker_max_x = max(
        float(m.center_x_m) * 1000.0 + float(m.size_m) * 500.0
        for m in first.markers
    )
    marker_min_y = min(
        float(m.center_y_m) * 1000.0 - float(m.size_m) * 500.0
        for m in first.markers
    )
    marker_max_y = max(
        float(m.center_y_m) * 1000.0 + float(m.size_m) * 500.0
        for m in first.markers
    )
    border_x = min(
        cut_w * 0.5 + marker_min_x, cut_w * 0.5 - marker_max_x
    )
    border_y = min(
        cut_h * 0.5 + marker_min_y, cut_h * 0.5 - marker_max_y
    )
    if abs(border_x - border_y) < 0.05:
        border_text = f"White border to cut line: {border_x:.0f} mm all sides"
    else:
        border_text = (
            f"White border to cut line: {border_x:.0f} mm sides, "
            f"{border_y:.0f} mm top/bottom"
        )
    p_sizes = [float(m.size_m) * 1000.0 for m in peripheral]
    p_size = sum(p_sizes) / max(1, len(p_sizes))
    horizontal_gap = px - central_mm * 0.5 - p_size * 0.5
    vertical_gap = (
        2.0 * py - p_size if peripheral else 0.0
    )
    role_parts = []
    for index, marker in enumerate(first.markers):
        if marker is first.central:
            continue
        vertical = "top" if float(marker.center_y_m) > 0.0 else "bottom"
        horizontal = "left" if float(marker.center_x_m) < 0.0 else "right"
        role_parts.append(f"n+{index} {vertical}-{horizontal}")
    roles_lines = []
    for start in range(0, len(role_parts), 3):
        roles_lines.append("Roles: " + ", ".join(role_parts[start : start + 3]))
    if not roles_lines:
        roles_lines = ["Roles: central marker only"]
    board_lines = []
    for page_number in (1, 2):
        page_boards = items[:2] if page_number == 1 else items[2:]
        for item in page_boards:
            board_lines.append(
                f"{item.name.upper()} (page {page_number}): central "
                f"{item.primary_id}, {_id_range_text(item)}"
            )

    content: list[tuple[str, bool]] = [
        ("Board geometry (exact printed size)", True),
        (f"Cut size: {cut_w:.0f} x {cut_h:.0f} mm", False),
        (
            f"Central marker: {central_mm:.0f} x {central_mm:.0f} mm "
            f"(ID {central_ids})",
            False,
        ),
        (f"Peripheral markers: {peripheral_mm}", False),
        (
            f"Peripheral centres: (+/-{px:.0f}, +/-{py:.0f}) mm from centre",
            False,
        ),
        *[(line, False) for line in roles_lines],
        (border_text, False),
        (
            f"Gaps: {vertical_gap:.0f} mm between peripheral pairs; "
            f"{horizontal_gap:.0f} mm",
            False,
        ),
        ("        from central marker edge to periphery", False),
        ("", False),
        ("Boards and IDs", True),
        *[(line, False) for line in board_lines],
        ("", False),
        ("Printing and mounting", True),
        ("Print at 100% / actual size on A4 portrait;", False),
        ("disable fit-to-page scaling.", False),
        ("Measure the 100 mm ruler before cutting.", False),
        ("Cut along dashed lines; keep the white border", False),
        ("inside the cut line. Mount flat and rigid.", False),
        ("All boards are upright on these sheets;", False),
        ("the TOP arrow marks the board's printed top (+Y).", False),
    ]
    y = 132.0
    for line, bold in content:
        if line:
            page.text(tx, y, line, size=7.8 if bold else 7.2, bold=bold)
            y -= 4.2
        else:
            y -= 3.0
    _draw_ruler_horizontal(page, 10.0, 8.0, 100.0)
    pages.append(page)
    return pages


def _fallback_pdf_pages(
    boards: dict[str, BoardSpec],
    dictionary_name: str,
    grids: dict[int, list[list[bool]]],
) -> list[_PdfPage]:
    """One board per page for non-default board dimensions or counts."""
    pages: list[_PdfPage] = []
    min_margin = 5.0
    for board in boards.values():
        width = float(board.width_m) * 1000.0
        height = float(board.height_m) * 1000.0
        candidates = [
            (width <= _PDF_PAGE_W_MM - 2 * min_margin
             and height <= _PDF_PAGE_H_MM - 2 * min_margin, 0.0, width, height),
            (height <= _PDF_PAGE_W_MM - 2 * min_margin
             and width <= _PDF_PAGE_H_MM - 2 * min_margin, 90.0, height, width),
        ]
        chosen = next((item for item in candidates if item[0]), None)
        if chosen is None:
            raise PrintableError(
                f"board {board.name!r} ({width:.0f} x {height:.0f} mm) "
                "does not fit an A4 landscape page at actual size"
            )
        _, angle, footprint_w, footprint_h = chosen
        if angle == 90.0 and footprint_w > footprint_h:
            chosen = next(
                (item for item in candidates[1:] if item[0]), chosen
            )
        _, angle, footprint_w, footprint_h = chosen
        page = _PdfPage()
        page.rect(0, 0, _PDF_PAGE_W_MM, _PDF_PAGE_H_MM, fill="1")
        _draw_pdf_board(
            page,
            board,
            grids,
            _PDF_PAGE_W_MM * 0.5,
            _PDF_PAGE_H_MM * 0.5,
            angle,
        )
        page.text(
            6.0,
            _PDF_PAGE_H_MM - 8.0,
            f"{board.name.upper()} - {_id_range_text(board)} - "
            f"{dictionary_name}",
            size=8.0,
            bold=True,
        )
        pages.append(page)
    return pages


def _write_marker_pdf(
    path: Path,
    boards: dict[str, BoardSpec],
    dictionary_name: str,
    cv2,
    dictionary,
) -> Path:
    capacity = _dictionary_capacity(dictionary)
    grids: dict[int, list[list[bool]]] = {}
    for board in boards.values():
        for marker in board.markers:
            marker_id = int(marker.marker_id)
            _validate_marker_id(marker_id, dictionary_name, capacity)
            if marker_id not in grids:
                grids[marker_id] = _marker_grid(cv2, dictionary, marker_id)
    standard = (
        len(boards) == 3
        and all(
            abs(float(board.width_m) - 0.200) < 1e-6
            and abs(float(board.height_m) - 0.112) < 1e-6
            for board in boards.values()
        )
    )
    pages = (
        _standard_pdf_pages(boards, dictionary_name, grids)
        if standard
        else _fallback_pdf_pages(boards, dictionary_name, grids)
    )
    return _write_pdf(
        path,
        pages,
        f"OpenVR Cardboard - definitive marker boards ({dictionary_name})",
    )


def generate_boards_pdf(
    output: Path | str,
    boards: dict[str, BoardSpec],
    dictionary_name: str,
) -> Path:
    """Write the vector marker-board PDF (A4 portrait for the default set)."""
    cv2 = load_cv2()
    try:
        dictionary = get_dictionary(cv2, dictionary_name)
    except ValueError as exc:
        raise PrintableError(str(exc)) from exc
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    return _write_marker_pdf(path, boards, dictionary_name, cv2, dictionary)


def load_cv2():
    try:
        import cv2
    except ImportError as exc:
        raise PrintableError(
            "board generation needs opencv-contrib-python:\n"
            "  pip install opencv-contrib-python"
        ) from exc
    if not hasattr(cv2, "aruco"):
        raise PrintableError(
            "this OpenCV build has no aruco module; install opencv-contrib-python"
        )
    return cv2


def _layout(
    board: BoardSpec, quiet_margin_mm: float
) -> tuple[float, float, dict[int, tuple[float, float, float]]]:
    """Return cut size and per-marker ``(left, top, size)`` in millimetres."""
    markers = list(board.markers)
    extents = []
    for marker in markers:
        half = float(marker.size_m) * 500.0
        extents.append(
            (
                float(marker.center_x_m) * 1000.0 - half,
                float(marker.center_x_m) * 1000.0 + half,
                float(marker.center_y_m) * 1000.0 - half,
                float(marker.center_y_m) * 1000.0 + half,
            )
        )
    min_x = min(item[0] for item in extents)
    max_x = max(item[1] for item in extents)
    min_y = min(item[2] for item in extents)
    max_y = max(item[3] for item in extents)
    content_width = max_x - min_x
    content_height = max_y - min_y
    if len(markers) == 1:
        module_mm = max(float(markers[0].size_m) * 1000.0, 1.0) / 7.0
        pad = max(6.0, module_mm)
        cut_width = content_width + 2.0 * pad
        cut_height = content_height + 2.0 * pad
    else:
        cut_width = float(board.width_m) * 1000.0
        cut_height = float(board.height_m) * 1000.0
    left_origin = (cut_width - content_width) * 0.5
    top_origin = (cut_height - content_height) * 0.5
    positions = {}
    for marker, extent in zip(markers, extents):
        size = float(marker.size_m) * 1000.0
        positions[int(marker.marker_id)] = (
            quiet_margin_mm + left_origin + (extent[0] - min_x),
            quiet_margin_mm + top_origin + (max_y - extent[3]),
            size,
        )
    return cut_width, cut_height, positions


def _board_sheet(
    board: BoardSpec,
    dictionary_name: str,
    files: dict[int, str],
    margin_mm: float = 0.0,
) -> str:
    cut_width_mm, cut_height_mm, positions = _layout(board, margin_mm)
    width_mm = cut_width_mm + 2.0 * margin_mm
    height_mm = cut_height_mm + 2.0 * margin_mm
    markers = "".join(
        f'<img class="marker" '
        f'style="left:{positions[int(marker.marker_id)][0]:.3f}mm;'
        f'top:{positions[int(marker.marker_id)][1]:.3f}mm;'
        f'width:{positions[int(marker.marker_id)][2]:.3f}mm;'
        f'height:{positions[int(marker.marker_id)][2]:.3f}mm" '
        f'src="{html.escape(files[marker.marker_id])}" '
        f'alt="marker {marker.marker_id}">'
        for marker in board.markers
    )
    mapping = ", ".join(
        f"{marker.role}{'' if marker.role == 'central' else f' {index}'}: "
        f"ID {marker.marker_id} ({float(marker.size_m) * 1000.0:.0f} mm)"
        for index, marker in enumerate(board.markers)
        if marker.role != "central"
    )
    central = board.central
    return f"""
<section class="sheet">
  <header>
    <h1>{html.escape(board.name.upper())} board</h1>
    <p class="meta">{html.escape(dictionary_name)} · central ID {central.marker_id}
      · cut size {cut_width_mm:.0f} × {cut_height_mm:.0f} mm
      · sheet {width_mm:.0f} × {height_mm:.0f} mm</p>
  </header>
  <div class="top-label">TOP ↑</div>
  <div class="board" style="width:{width_mm:.3f}mm;height:{height_mm:.3f}mm">
    <div class="cut" style="inset:{margin_mm:.3f}mm"></div>
    {markers}
  </div>
  <div class="ruler" style="width:100mm"><span>100 mm check</span></div>
  <p class="ids">
    Cut along the dashed outline. Marker IDs:
    centre ID {central.marker_id} ({float(central.size_m) * 1000.0:.0f} mm);
    {mapping}.
  </p>
  <p class="ids">Mount this board flat and rigid on the
    {html.escape(board.name)} device. Do not fold or trim inside the outline.</p>
</section>
"""


def generate_boards(
    output: Path,
    boards: dict[str, BoardSpec],
    dictionary_name: str,
    dpi: int = 300,
    quiet_margin_mm: float = 8.0,
) -> Path:
    """Write one PNG per marker plus a print-ready ``boards.html``."""
    if int(dpi) < 72:
        raise PrintableError("DPI must be at least 72")
    cv2 = load_cv2()
    try:
        dictionary = get_dictionary(cv2, dictionary_name)
    except ValueError as exc:
        raise PrintableError(str(exc)) from exc
    capacity = _dictionary_capacity(dictionary)

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    files: dict[int, str] = {}
    for board in boards.values():
        for marker in board.markers:
            marker_id = int(marker.marker_id)
            _validate_marker_id(marker_id, dictionary_name, capacity)
            size_mm = float(marker.size_m) * 1000.0
            pixels = max(64, int(math.ceil(size_mm / 25.4 * dpi)))
            image = marker_image(cv2, dictionary, marker_id, pixels)
            filename = f"{board.name}_id_{marker_id:03d}.png"
            if not cv2.imwrite(str(output / filename), image):
                raise PrintableError(f"could not write {output / filename}")
            files[marker_id] = filename

    sheets = "".join(
        _board_sheet(board, dictionary_name, files, quiet_margin_mm)
        for board in boards.values()
    )
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>OpenVR Cardboard board sheets</title>
<style>
  @page {{ size: A4 landscape; margin: 10mm; }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: #fff; color: #111;
    font-family: system-ui, sans-serif;
  }}
  .sheet {{
    page-break-after: always; break-after: page;
    padding-top: 2mm;
  }}
  .sheet:last-child {{ page-break-after: auto; break-after: auto; }}
  header {{ margin: 0 0 7mm; }}
  h1 {{ font-size: 17pt; margin: 0 0 2mm; letter-spacing: 0.02em; }}
  .meta {{ font-size: 10pt; margin: 0; color: #333; }}
  .top-label {{
    width: 200mm; max-width: 100%; text-align: center;
    font-size: 9pt; letter-spacing: 0.2em; margin: 0 0 2mm;
  }}
  .board {{
    position: relative; margin: 0 auto; background: #fff;
  }}
  .cut {{
    position: absolute; border: 0.3mm dashed #777;
    pointer-events: none;
  }}
  .marker {{
    position: absolute; display: block;
    image-rendering: pixelated; background: #fff;
  }}
  .ruler {{
    height: 4mm; margin: 8mm auto 3mm;
    border-bottom: 0.35mm solid #111;
    background-image: repeating-linear-gradient(
      to right, #111 0 0.25mm, transparent 0.25mm 10mm
    );
    background-size: 100% 2.5mm; background-repeat: no-repeat;
    background-position: left bottom;
  }}
  .ruler span {{ font-size: 7pt; color: #444; }}
  .ids {{ font-size: 9pt; line-height: 1.4; margin: 2mm 0 0; }}
</style>
</head>
<body>
{sheets}
</body>
</html>
"""
    sheet = output / "boards.html"
    sheet.write_text(page, encoding="utf-8")
    _write_marker_pdf(
        output / "boards.pdf", boards, dictionary_name, cv2, dictionary
    )

    lines = [
        "OpenVR Cardboard marker boards",
        f"Dictionary: {dictionary_name}",
        "",
        "Print boards.pdf (preferred vector, A4 portrait) or boards.html",
        "(A4/Letter landscape) at 100% / actual size on white paper. Disable",
        "'fit to page', 'shrink to fit' and borderless scaling. Measure the",
        "printed 100 mm ruler with a real ruler before cutting. Cut along the",
        "dashed line and keep the white border outside the board.",
        "",
    ]
    for board in boards.values():
        lines.append(
            f"{board.name.upper()}: {float(board.width_m) * 1000:.0f} x "
            f"{float(board.height_m) * 1000:.0f} mm, IDs "
            + ", ".join(str(marker.marker_id) for marker in board.markers)
        )
        for marker in board.markers:
            lines.append(
                f"  ID {marker.marker_id:3d}  {float(marker.size_m) * 1000:5.0f} mm  "
                f"centre ({float(marker.center_x_m) * 1000:+.0f}, "
                f"{float(marker.center_y_m) * 1000:+.0f}) mm  {marker.role}"
            )
    lines += [
        "",
        "The board origin is the centre marker; +X is right and +Y is up on",
        "the printed face. The board mounting offset and rotation are set in",
        "the desktop application under Settings -> Tracking -> Boards.",
    ]
    (output / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sheet


def generate_calibration_board(
    output: Path,
    cols: int = 9,
    rows: int = 6,
    square_mm: float = 25.0,
    margin_mm: float = 0.0,
) -> Path:
    """Write a print-ready chessboard with ``cols × rows`` inner corners.

    Print at 100% / actual size, then measure one square with a ruler.  The
    calibration wizard expects inner corners, so the printed board has one
    extra square in each direction.
    """
    cols = max(3, int(cols))
    rows = max(3, int(rows))
    square = max(5.0, float(square_mm))
    margin = max(0.0, float(margin_mm))
    squares_x = cols + 1
    squares_y = rows + 1
    board_w = squares_x * square
    board_h = squares_y * square
    sheet_w = board_w + 2.0 * margin
    sheet_h = board_h + 2.0 * margin

    rects = []
    for row in range(squares_y):
        for col in range(squares_x):
            if (row + col) % 2 == 0:
                continue
            rects.append(
                f'<rect x="{margin + col * square:.3f}" '
                f'y="{margin + row * square:.3f}" '
                f'width="{square:.3f}" height="{square:.3f}" fill="#000"/>'
            )
    cells = "\n    ".join(rects)
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>OpenVR Cardboard calibration chessboard</title>
<style>
  @page {{ size: A4 landscape; margin: 5mm; }}
  body {{ margin: 0; background: #fff; color: #111; font-family: system-ui, sans-serif; }}
  h1 {{ font-size: 16pt; margin: 0 0 2mm; }}
  p {{ font-size: 10pt; margin: 0 0 4mm; }}
  svg {{ display: block; }}
</style>
</head>
<body>
<h1>OpenVR Cardboard calibration board</h1>
<p>{cols} × {rows} inner corners · {square:.1f} mm squares ·
   board {board_w:.0f} × {board_h:.0f} mm. Print at 100% / actual size on
   A4/Letter landscape and measure one square before using it.</p>
<svg xmlns="http://www.w3.org/2000/svg"
     width="{sheet_w:.3f}mm" height="{sheet_h:.3f}mm"
     viewBox="0 0 {sheet_w:.3f} {sheet_h:.3f}">
    <rect x="0" y="0" width="{sheet_w:.3f}" height="{sheet_h:.3f}" fill="#fff"/>
    {cells}
</svg>
</body>
</html>
"""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    sheet = output / "calibration-board.html"
    sheet.write_text(page, encoding="utf-8")
    (output / "CALIBRATION.txt").write_text(
        "OpenVR Cardboard calibration board\n"
        f"Inner corners: {cols} x {rows}\n"
        f"Square size: {square:.1f} mm\n"
        f"Printed board: {board_w:.1f} x {board_h:.1f} mm\n\n"
        "Print calibration-board.html at 100% / actual size on A4/Letter "
        "landscape. Measure one square with a ruler; if it is not the size above, "
        "adjust the printer scale before calibrating. Use the same square size in "
        "the calibration dialog.\n",
        encoding="utf-8",
    )
    return sheet
