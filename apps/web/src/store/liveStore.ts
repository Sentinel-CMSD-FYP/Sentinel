import { create } from 'zustand'
import { useShallow } from 'zustand/react/shallow'
import { CONNECTION_STATE, type ConnectionState } from '@/domain/constants'
import { GAP_CELL, toCellObservation } from '@/domain/cellObservation'
import type {
  Alert,
  CellObservation,
  CellUpdate,
  DroneUpdate,
  LiveChannel,
  LiveMessage,
  SuggestionOption,
  Unsubscribe,
  ZoneUpdate,
} from '@/domain/types'
import { getSentinelClient } from './clientRegistry'
import { ageFeed, type Feed } from './ageFeed'

export interface LiveState {
  cells: Record<string, CellObservation>
  zones: Record<string, ZoneUpdate>
  drones: Record<string, DroneUpdate>
  alerts: Record<string, Alert>
  suggestions: Record<string, SuggestionOption>
  connectionState: ConnectionState
}

/**
 * The push-driven cell, zone, drone, alert and suggestion state, CLAUDE.md
 * "Live means live". `create` is intentionally not exported: the only way
 * to change this state is `connectLiveStore`'s subscription below. Every
 * other consumer reads through the selector hooks at the bottom of this
 * file, never through a raw `setState`.
 */
const useLiveStoreInternal = create<LiveState>(() => ({
  cells: {},
  zones: {},
  drones: {},
  alerts: {},
  suggestions: {},
  connectionState: CONNECTION_STATE.CONNECTING,
}))

let unsubscribers: Unsubscribe[] = []

function safeToCellObservation(update: CellUpdate): CellObservation {
  try {
    return toCellObservation(update)
  } catch (err) {
    // A malformed tick must never render as a guess. Log it and show the
    // cell as GAP, which is always an honest thing to display.
    console.error(`Malformed cell update for ${update.cellId}, showing as GAP.`, err)
    return GAP_CELL
  }
}

/** The cells, zones and drones exactly as last received, and when cells last arrived. The
 * store shows them aged (`ageFeed`) while the feed is silent. */
let fed: Feed = { cells: {}, zones: {}, drones: {} }
let lastCellsAt: number | null = null
let ageTimer: ReturnType<typeof setInterval> | null = null

function show(next: Partial<Feed>): void {
  fed = { ...fed, ...next }
  useLiveStoreInternal.setState(next)
}

function applyMessage(msg: LiveMessage): void {
  switch (msg.type) {
    case 'snapshot': {
      const cells: Record<string, CellObservation> = {}
      for (const cell of msg.payload.cells) cells[cell.cellId] = safeToCellObservation(cell)
      const zones: Record<string, ZoneUpdate> = {}
      for (const zone of msg.payload.zones) zones[zone.zoneId] = zone
      const drones: Record<string, DroneUpdate> = {}
      for (const drone of msg.payload.drones) drones[drone.droneId] = drone
      lastCellsAt = Date.now()
      show({ cells, zones, drones })
      // The server repeats every open alert after a snapshot; one that cleared while the
      // connection was down must not stay on screen as open.
      useLiveStoreInternal.setState({ alerts: {}, suggestions: {} })
      return
    }
    case 'cell.batch': {
      const cells = { ...fed.cells }
      for (const cell of msg.payload) cells[cell.cellId] = safeToCellObservation(cell)
      lastCellsAt = Date.now()
      // zones and drones too: they may still be showing their aged form
      show({ cells, zones: fed.zones, drones: fed.drones })
      return
    }
    case 'zone.update': {
      show({ zones: { ...fed.zones, [msg.payload.zoneId]: msg.payload } })
      return
    }
    case 'drone.update': {
      show({ drones: { ...fed.drones, [msg.payload.droneId]: msg.payload } })
      return
    }
    case 'alert.raised':
    case 'alert.updated':
    case 'alert.cleared': {
      useLiveStoreInternal.setState((state) => ({
        alerts: { ...state.alerts, [msg.payload.alertId]: msg.payload },
      }))
      return
    }
    case 'suggestion.created':
    case 'suggestion.updated': {
      useLiveStoreInternal.setState((state) => {
        const suggestions = { ...state.suggestions }
        for (const suggestion of msg.payload) suggestions[suggestion.suggestionId] = suggestion
        return { suggestions }
      })
      return
    }
    case 'outcome.updated':
      // Outcomes are fetched through getOutcome/querySuggestions on demand
      // (S09, S18); they are not accumulated in this store.
      return
    case 'health.update':
      // System health has its own surface, S15; not part of this store.
      return
  }
}

const LIVE_CHANNELS: LiveChannel[] = [
  'CELLS',
  'ZONES',
  'DRONES',
  'ALERTS',
  'SUGGESTIONS',
  'OUTCOMES',
  'HEALTH',
]

/**
 * Starts the one subscription allowed to write to this store. Call once at
 * the application root, after `setSentinelClient`. Modelled as a push
 * stream the store subscribes to, matching the real backend's Django
 * Channels WebSocket rather than a snapshot polled by components.
 */
export function connectLiveStore(options: { ageSilentFeed?: boolean } = {}): void {
  disconnectLiveStore()
  const client = getSentinelClient()
  unsubscribers = LIVE_CHANNELS.map((channel) => client.subscribe(channel, applyMessage))
  useLiveStoreInternal.setState({ connectionState: client.connectionState() })
  if (options.ageSilentFeed) {
    ageTimer = setInterval(() => {
      if (lastCellsAt === null) return
      const aged = ageFeed(fed, Date.now() - lastCellsAt)
      if (aged !== fed) useLiveStoreInternal.setState(aged)
    }, 1000)
  }
}

/** Forgets everything received, so the next person to sign in starts from nothing. */
export function resetLiveState(): void {
  fed = { cells: {}, zones: {}, drones: {} }
  lastCellsAt = null
  useLiveStoreInternal.setState({ ...fed, alerts: {}, suggestions: {} })
}

export function disconnectLiveStore(): void {
  for (const unsubscribe of unsubscribers) unsubscribe()
  unsubscribers = []
  if (ageTimer) clearInterval(ageTimer)
  ageTimer = null
}

export function setConnectionState(connectionState: ConnectionState): void {
  useLiveStoreInternal.setState({ connectionState })
}

/* ------------------------------------------------------------------ */
/* Selector hooks, the only supported way to read this store.          */
/* ------------------------------------------------------------------ */

/** A cell not yet known to the store has never been observed, which is
 * exactly what GAP means, so it is the honest default, never `undefined`. */
export function useCell(cellId: string): CellObservation {
  return useLiveStoreInternal((s) => s.cells[cellId] ?? GAP_CELL)
}

/**
 * The whole cell map, keyed by cell id.
 *
 * An identity selector on purpose. `useSyncExternalStore` calls the
 * snapshot function on every render and only bails out when the result is
 * referentially equal to the last, so a selector that allocates, notably
 * `Object.entries`, which builds a fresh tuple per entry, reports a change
 * that never happened and loops until React throws. `s.cells` is replaced
 * only when the feed actually changes it, so returning it directly is both
 * correct and free.
 */
export function useCellsById(): Readonly<Record<string, CellObservation>> {
  return useLiveStoreInternal((s) => s.cells)
}

export function useZone(zoneId: string): ZoneUpdate | undefined {
  return useLiveStoreInternal((s) => s.zones[zoneId])
}

export function useZones(): ZoneUpdate[] {
  return useLiveStoreInternal(useShallow((s) => Object.values(s.zones)))
}

export function useDrone(droneId: string): DroneUpdate | undefined {
  return useLiveStoreInternal((s) => s.drones[droneId])
}

export function useDrones(): DroneUpdate[] {
  return useLiveStoreInternal(useShallow((s) => Object.values(s.drones)))
}

export function useAlert(alertId: string): Alert | undefined {
  return useLiveStoreInternal((s) => s.alerts[alertId])
}

export function useConnectionState(): ConnectionState {
  return useLiveStoreInternal((s) => s.connectionState)
}

export function useAlerts(): Alert[] {
  return useLiveStoreInternal(useShallow((s) => Object.values(s.alerts)))
}

export function useSuggestions(): SuggestionOption[] {
  return useLiveStoreInternal(useShallow((s) => Object.values(s.suggestions)))
}

/**
 * Calls `listener` when the set of drones that cover ground changes, that is when footage starts
 * or stops on a drone. Zones are derived from the footage a drone runs (decision 0036), so the
 * site configuration is read again then.
 */
export function onCoverageChange(listener: () => void): () => void {
  let last = ''
  return useLiveStoreInternal.subscribe((state) => {
    const signature = Object.values(state.drones)
      .map((d) => `${d.droneId}:${d.footprintCells.length > 0 ? 1 : 0}`)
      .sort()
      .join('|')
    if (signature === last) return
    last = signature
    listener()
  })
}
