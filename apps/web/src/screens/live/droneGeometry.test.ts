import { describe, expect, it } from 'vitest'
import { footprintBoundary } from './droneGeometry'
import { formatCellId } from '@/domain/parameters'

function cells(cols: number, rows: number, col0 = 0, row0 = 0): string[] {
  const out: string[] = []
  for (let r = row0; r < row0 + rows; r++) for (let c = col0; c < col0 + cols; c++) out.push(formatCellId(c, r))
  return out
}

describe('footprintBoundary', () => {
  it('draws only the outer edges of a block of cells', () => {
    // a 16 x 9 block has 2 * (16 + 9) outer edges and no inner ones
    expect(footprintBoundary(cells(16, 9, 10, 20))).toHaveLength(50)
  })

  it('outlines one cell with its four sides', () => {
    expect(footprintBoundary(cells(1, 1))).toHaveLength(4)
  })

  it('keeps two cells that only touch at a corner as two outlines', () => {
    expect(footprintBoundary([formatCellId(0, 0), formatCellId(1, 1)])).toHaveLength(8)
  })

  it('is empty without cells and ignores bad ids', () => {
    expect(footprintBoundary([])).toEqual([])
    expect(footprintBoundary(['not_a_cell'])).toEqual([])
  })
})
