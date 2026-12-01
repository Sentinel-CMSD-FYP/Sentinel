import { FRESH_MAX_AGE_MS, STALE_MAX_AGE_MS, SUMMARY_RATE_HZ } from '@/domain/parameters'
import { GAP_CELL } from '@/domain/cellObservation'
import { OBSERVATION_STATE } from '@/domain/constants'
import type { CellObservation, DroneUpdate, ZoneUpdate } from '@/domain/types'

export interface Feed {
  cells: Record<string, CellObservation>
  zones: Record<string, ZoneUpdate>
  drones: Record<string, DroneUpdate>
}

/** One late tick is jitter; beyond this much silence the last values are no longer current. */
export const SILENCE_STALE_MS = FRESH_MAX_AGE_MS + 1000 / SUMMARY_RATE_HZ

function mapValues<T>(record: Record<string, T>, f: (value: T) => T): Record<string, T> {
  return Object.fromEntries(Object.entries(record).map(([key, value]) => [key, f(value)]))
}

function ageCell(cell: CellObservation, silenceMs: number): CellObservation {
  if (cell.observationState === OBSERVATION_STATE.GAP) return cell
  const before = cell.observationState === OBSERVATION_STATE.STALE ? cell.ageMs : 0
  const ageMs = before + silenceMs
  if (ageMs >= STALE_MAX_AGE_MS) return GAP_CELL
  return {
    observationState: OBSERVATION_STATE.STALE,
    densityPerSqM: cell.densityPerSqM,
    flow: null,
    risk: null,
    ageMs,
  }
}

function ageZone(zone: ZoneUpdate, silenceMs: number): ZoneUpdate {
  const { observed, notEnoughDwell, stale, gap, total } = zone.coverage
  const gone = silenceMs >= STALE_MAX_AGE_MS
  const coverage = gone
    ? { observed: 0, notEnoughDwell: 0, stale: 0, gap: total, total }
    : { observed: 0, notEnoughDwell: 0, stale: observed + notEnoughDwell + stale, gap, total }
  return { ...zone, risk: null, peakCellId: null, coverage }
}

/**
 * What the last feed still supports after `silenceMs` without a new one (SRS 2.3 and 2.7).
 *
 * The server ages cells while it can speak. When the connection drops or the engine stalls
 * nothing arrives at all, and without this the map would keep showing the last values as
 * current. Always computed from the last feed, never from an already aged one.
 */
export function ageFeed(feed: Feed, silenceMs: number): Feed {
  if (silenceMs < SILENCE_STALE_MS) return feed
  return {
    cells: mapValues(feed.cells, (cell) => ageCell(cell, silenceMs)),
    zones: mapValues(feed.zones, (zone) => ageZone(zone, silenceMs)),
    drones:
      silenceMs >= STALE_MAX_AGE_MS
        ? mapValues(feed.drones, (drone) => ({ ...drone, link: 'OFFLINE' as const }))
        : feed.drones,
  }
}
