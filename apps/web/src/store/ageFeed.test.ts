import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { renderHook } from '@testing-library/react'
import { ageFeed } from './ageFeed'
import { connectLiveStore, disconnectLiveStore, resetLiveState, useAlerts, useCell } from './liveStore'
import { resetSentinelClientForTests, setSentinelClient } from './clientRegistry'
import type { SentinelClient } from '@/client/SentinelClient'
import type { LiveMessage } from '@/domain/types'

const OBSERVED = {
  observationState: 'OBSERVED' as const,
  densityPerSqM: 1,
  flow: null,
  risk: { score: 0.2, band: 'NORMAL' as const },
  dwellMs: 40_000,
}
const ZONE = {
  zoneId: 'zone-a',
  ts: '',
  risk: { score: 0.2, band: 'NORMAL' as const },
  coverage: { observed: 2, notEnoughDwell: 1, stale: 0, gap: 1, total: 4 },
  peakCellId: 'C-000-000',
}

describe('ageFeed', () => {
  const feed = { cells: { a: OBSERVED }, zones: { 'zone-a': ZONE }, drones: {} }

  it('leaves a feed alone while it is current', () => {
    expect(ageFeed(feed, 2000)).toBe(feed)
  })

  it('turns observed cells stale and withdraws the zone score', () => {
    const aged = ageFeed(feed, 4000)
    expect(aged.cells.a).toMatchObject({ observationState: 'STALE', risk: null, ageMs: 4000 })
    expect(aged.zones['zone-a'].risk).toBeNull()
    expect(aged.zones['zone-a'].coverage).toMatchObject({ observed: 0, stale: 3, gap: 1 })
  })

  it('turns everything into a gap after ten seconds', () => {
    const aged = ageFeed(feed, 10_000)
    expect(aged.cells.a.observationState).toBe('GAP')
    expect(aged.zones['zone-a'].coverage).toMatchObject({ stale: 0, gap: 4 })
  })
})

describe('live store on a silent feed', () => {
  const handlers: Array<(msg: LiveMessage) => void> = []
  beforeEach(() => {
    vi.useFakeTimers()
    handlers.length = 0
    resetSentinelClientForTests()
    setSentinelClient({
      subscribe: (_: string, handler: (msg: LiveMessage) => void) => {
        handlers.push(handler)
        return () => undefined
      },
      connectionState: () => 'LIVE',
    } as unknown as SentinelClient)
    connectLiveStore({ ageSilentFeed: true })
  })
  afterEach(() => {
    disconnectLiveStore()
    resetLiveState()
    vi.useRealTimers()
  })

  const cell = { cellId: 'C-000-000', ts: '', ageMs: 0, observedBy: [], ...OBSERVED }
  const alert = { alertId: 'A-1' }

  it('ages cells when messages stop and restores them when they return', () => {
    handlers[0]({ type: 'cell.batch', payload: [cell] } as unknown as LiveMessage)
    const { result, rerender } = renderHook(() => useCell('C-000-000'))
    vi.advanceTimersByTime(5000)
    rerender()
    expect(result.current.observationState).toBe('STALE')
    vi.advanceTimersByTime(6000)
    rerender()
    expect(result.current.observationState).toBe('GAP')
    handlers[0]({ type: 'cell.batch', payload: [cell] } as unknown as LiveMessage)
    rerender()
    expect(result.current.observationState).toBe('OBSERVED')
  })

  it('drops alerts a new snapshot does not repeat', () => {
    handlers[0]({ type: 'alert.raised', payload: alert } as unknown as LiveMessage)
    const { result, rerender } = renderHook(() => useAlerts())
    rerender()
    expect(result.current).toHaveLength(1)
    handlers[0]({ type: 'snapshot', payload: { cells: [], zones: [], drones: [] } } as unknown as LiveMessage)
    rerender()
    expect(result.current).toHaveLength(0)
  })
})
