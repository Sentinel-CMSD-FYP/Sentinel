import { useEffect, useState } from 'react'
import type { Drone, FootageClip } from '@/domain/types'
import { getSentinelClient } from '@/store'
import { presetPlan } from './footageLabels'

type Outcome = { droneId: string; clipId: string; error: string | null }

/**
 * One click for the demo: the four real drone videos on drones D-01 to D-04, or every drone back
 * on its seeded clip. Each drone is set through the same request as its own Footage source panel,
 * so each change gets its own audit entry. Only roles that may assign a drone see it.
 */
export default function FootagePreset({ droneIds }: { droneIds: readonly string[] }) {
  const [library, setLibrary] = useState<FootageClip[] | null>(null)
  const [busy, setBusy] = useState<'real' | 'reset' | null>(null)
  const [outcome, setOutcome] = useState<Outcome[] | null>(null)

  useEffect(() => {
    let cancelled = false
    getSentinelClient()
      .getFootage()
      .then((list) => {
        if (!cancelled) setLibrary(list)
      })
      .catch(() => {
        if (!cancelled) setLibrary([])
      })
    return () => {
      cancelled = true
    }
  }, [])

  const plan = presetPlan(droneIds, library ?? [])

  const apply = async (kind: 'real' | 'reset') => {
    setBusy(kind)
    setOutcome(null)
    const steps =
      kind === 'real' ? plan : droneIds.map((droneId) => ({ droneId, clipId: 'its own clip' }))
    const results: Outcome[] = []
    // One drone at a time: each restart frees its stream before the next one starts.
    for (const step of steps) {
      const request = kind === 'real' ? { clipId: step.clipId } : ({ reset: true } as const)
      try {
        const drone: Drone = await getSentinelClient().setDroneSource(step.droneId, request)
        results.push({ droneId: drone.droneId, clipId: step.clipId, error: null })
      } catch (err) {
        results.push({
          droneId: step.droneId,
          clipId: step.clipId,
          error: err instanceof Error ? err.message : 'The source could not be changed.',
        })
      }
    }
    setOutcome(results)
    setBusy(null)
  }

  const button =
    'rounded border border-border px-2 py-1 text-xs hover:bg-surface-sunken disabled:opacity-50 focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent'
  const missing = library !== null && plan.length < 4

  return (
    <section aria-labelledby="preset-heading" className="mt-3 rounded border border-border p-3">
      <h2 id="preset-heading" className="text-sm font-semibold">
        Footage preset
      </h2>
      <p className="mt-1 text-xs text-ink-muted">
        Replays the four real drone videos on D-01 to D-04 (real01 to real04), or puts every drone
        back on its own clip. Each drone restarts its stream and flies to its zone again.
      </p>
      <div className="mt-2 flex flex-wrap gap-2">
        <button
          type="button"
          className={button}
          disabled={busy !== null || plan.length === 0}
          onClick={() => void apply('real')}
        >
          {busy === 'real' ? 'Starting the four videos' : 'Run the four real videos'}
        </button>
        <button
          type="button"
          className={button}
          disabled={busy !== null || droneIds.length === 0}
          onClick={() => void apply('reset')}
        >
          {busy === 'reset' ? 'Resetting' : 'Reset all drones'}
        </button>
      </div>
      {missing ? (
        <p className="mt-2 text-xs text-ink-muted">
          Only {plan.length} of the four videos are in the footage library on the GPU machine.
        </p>
      ) : null}
      {outcome ? (
        <ul role="status" className="mt-2 space-y-0.5 text-xs">
          {outcome.map((o) => (
            <li key={o.droneId} className={o.error ? 'text-risk-critical' : ''}>
              {o.droneId}: {o.error ? `not changed, ${o.error}` : `now replaying ${o.clipId}`}
            </li>
          ))}
        </ul>
      ) : null}
    </section>
  )
}
