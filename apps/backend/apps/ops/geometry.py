"""Site grid geometry: cell centres, drone footprints and where a frame cell lands on the grid.

Conventions (the same as apps/web/src/components/siteGrid.ts): column grows east, row grows
north, cell (0, 0) is the south west corner at the grid origin. A drone looks straight down with
the top of its image to the north, so image row 0 is the northern edge of its footprint.

A drone's footprint is ``ground_width_m`` wide (from altitude and horizontal field of view) and
keeps the frame's aspect ratio. Its density and risk grids (16 x 9 zones of 120 px at 1920 x
1080) then cover the footprint in equal blocks; with the default camera of the seed every zone is
exactly one 5 m cell.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import constants as C

METRES_PER_DEGREE_LAT = 110_574.0


def metres_per_degree_lon(lat: float) -> float:
    return 111_320.0 * math.cos(math.radians(lat))


def ground_to_lat_lon(origin: tuple[float, float], east_m: float, north_m: float) -> dict:
    lat0, lon0 = origin
    return {"lat": round(lat0 + north_m / METRES_PER_DEGREE_LAT, 7),
            "lon": round(lon0 + east_m / metres_per_degree_lon(lat0), 7)}


def cell_centre(origin: tuple[float, float], col: int, row: int,
                size_m: float = C.CELL_SIZE_M) -> dict:
    return ground_to_lat_lon(origin, (col + 0.5) * size_m, (row + 0.5) * size_m)


def ground_width_m(altitude_m: float, hfov_deg: float) -> float:
    return 2 * altitude_m * math.tan(math.radians(hfov_deg) / 2)


def altitude_for_width(width_m: float, hfov_deg: float) -> float:
    """The altitude at which a camera with this field of view sees ``width_m`` of ground."""
    return width_m / (2 * math.tan(math.radians(hfov_deg) / 2))


@dataclass(frozen=True)
class Footprint:
    """The cells a drone sees: ``cols`` x ``rows`` cells from the south west cell ``(col0, row0)``.

    ``cols`` and ``rows`` are the footprint in cells (rounded); cells outside the grid are cut.
    """

    col0: int
    row0: int
    cols: int
    rows: int

    def cells(self, grid_cols: int = C.GRID_COLS, grid_rows: int = C.GRID_ROWS) -> list[str]:
        return [C.cell_id(c, r) for r in range(self.row0, self.row0 + self.rows)
                for c in range(self.col0, self.col0 + self.cols)
                if 0 <= c < grid_cols and 0 <= r < grid_rows]

    def centre_m(self, size_m: float = C.CELL_SIZE_M) -> tuple[float, float]:
        return ((self.col0 + self.cols / 2) * size_m, (self.row0 + self.rows / 2) * size_m)

    def frame_cell(self, col: int, row: int, grid_shape: tuple[int, int]) -> tuple[int, int]:
        """The ``(row, col)`` of a frame grid of ``grid_shape`` (rows, cols) that covers site
        cell ``(col, row)``, which must lie in this footprint."""
        g_rows, g_cols = grid_shape
        x = (col - self.col0 + 0.5) / self.cols  # 0 west .. 1 east
        y = (self.row0 + self.rows - row - 0.5) / self.rows  # 0 north (image top) .. 1 south
        return min(g_rows - 1, int(y * g_rows)), min(g_cols - 1, int(x * g_cols))


def footprint_size(altitude_m: float, hfov_deg: float, frame_size: tuple[int, int] = (1920, 1080),
                   size_m: float = C.CELL_SIZE_M) -> tuple[int, int]:
    """``(cols, rows)`` of a footprint in cells."""
    width = ground_width_m(altitude_m, hfov_deg)
    height = width * frame_size[1] / frame_size[0]
    return max(1, round(width / size_m)), max(1, round(height / size_m))


def footprint_at(centre_col: float, centre_row: float, cols: int, rows: int,
                 grid_cols: int = C.GRID_COLS, grid_rows: int = C.GRID_ROWS) -> Footprint:
    """A footprint centred on a cell position, moved inside the grid where it fits."""
    col0 = round(centre_col - cols / 2)
    row0 = round(centre_row - rows / 2)
    col0 = max(0, min(col0, grid_cols - cols)) if cols <= grid_cols else 0
    row0 = max(0, min(row0, grid_rows - rows)) if rows <= grid_rows else 0
    return Footprint(col0, row0, cols, rows)


def zone_centre(cell_ids: list[str]) -> tuple[float, float]:
    """The cell nearest the centroid of a zone (zones may be made of several rectangles)."""
    pos = [p for p in (C.parse_cell_id(c) for c in cell_ids) if p]
    if not pos:
        return C.GRID_COLS / 2, C.GRID_ROWS / 2
    cx = sum(p[0] for p in pos) / len(pos)
    cy = sum(p[1] for p in pos) / len(pos)
    best = min(pos, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
    return best[0] + 0.5, best[1] + 0.5


def line_cells(a: tuple[int, int], b: tuple[int, int]) -> list[str]:
    """The cells on the straight line from cell ``a`` to cell ``b`` (Bresenham), both included."""
    (x0, y0), (x1, y1) = a, b
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
    err = dx + dy
    out = []
    while True:
        out.append(C.cell_id(x0, y0))
        if (x0, y0) == (x1, y1):
            return out
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def neighbours(col: int, row: int, grid_cols: int = C.GRID_COLS,
               grid_rows: int = C.GRID_ROWS) -> list[tuple[int, int]]:
    return [(col + dc, row + dr) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
            if (dc or dr) and 0 <= col + dc < grid_cols and 0 <= row + dr < grid_rows]
