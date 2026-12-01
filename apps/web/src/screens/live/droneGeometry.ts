import { CELL_SIZE_M, formatCellId, parseCellId } from '@/domain/parameters'
import { groundToLatLon } from '@/components/siteGrid'

/**
 * A drone is placed on the map from the cells it is currently observing,
 * not from its `pose` latitude and longitude.
 *
 * The map is a `CRS.Simple` metre space laid over the site plan, while
 * `pose` is geographic. Deriving the marker from `footprintCells` keeps
 * the icon exactly over the cells the drone is actually writing to, so the
 * picture cannot drift from the data.
 *
 * Returns null when the drone has no footprint (one in transit that has
 * not acquired ground), because placing it somewhere would be inventing a
 * position (FR3.5).
 */
export function footprintCentroid(footprintCells: string[]): [number, number] | null {
  let sumX = 0
  let sumY = 0
  let n = 0
  for (const cellId of footprintCells) {
    const parsed = parseCellId(cellId)
    if (!parsed) continue
    sumX += (parsed.col + 0.5) * CELL_SIZE_M
    sumY += (parsed.row + 0.5) * CELL_SIZE_M
    n += 1
  }
  if (n === 0) return null
  return groundToLatLon(sumX / n, sumY / n)
}

/**
 * The outline of a footprint as line segments: every cell edge that is not shared with another
 * cell of the same footprint. Drawing all cell corners as one polygon would zigzag across the
 * footprint, so only the boundary is drawn.
 */
export function footprintBoundary(footprintCells: string[]): [[number, number], [number, number]][] {
  const inside = new Set<string>()
  const cells: { col: number; row: number }[] = []
  for (const cellId of footprintCells) {
    const parsed = parseCellId(cellId)
    if (!parsed || inside.has(cellId)) continue
    inside.add(cellId)
    cells.push(parsed)
  }
  const has = (col: number, row: number) =>
    col >= 0 && row >= 0 && inside.has(formatCellId(col, row))
  const at = (col: number, row: number) => groundToLatLon(col * CELL_SIZE_M, row * CELL_SIZE_M)
  const segments: [[number, number], [number, number]][] = []
  for (const { col, row } of cells) {
    if (!has(col, row - 1)) segments.push([at(col, row), at(col + 1, row)])
    if (!has(col, row + 1)) segments.push([at(col, row + 1), at(col + 1, row + 1)])
    if (!has(col - 1, row)) segments.push([at(col, row), at(col, row + 1)])
    if (!has(col + 1, row)) segments.push([at(col + 1, row), at(col + 1, row + 1)])
  }
  return segments
}
