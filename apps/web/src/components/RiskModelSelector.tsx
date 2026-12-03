import { useEffect, useState } from 'react'
import { CAPABILITY, hasCapability } from '@/auth/permissions'
import type { RiskModelId, RiskModelState } from '@/domain/types'
import { getSentinelClient, useConfigStore, useCurrentRole } from '@/store'

/**
 * Chooses which model drives the risk score, the bands and the alerts for the whole site. The
 * rule is the validated default. Models G and F are experimental, off until someone turns them on,
 * and every alert says which model raised it. The scores of all three stay visible on each zone
 * panel, so switching never hides what the others say.
 */
export default function RiskModelSelector({ className = '' }: { className?: string }) {
  const role = useCurrentRole()
  const siteId = useConfigStore((s) => s.site?.id ?? '')
  const [state, setState] = useState<RiskModelState | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (!siteId) return
    let cancelled = false
    getSentinelClient()
      .getRiskModel(siteId)
      .then((s) => {
        if (!cancelled) setState(s)
      })
      .catch(() => {
        if (!cancelled) setState(null)
      })
    return () => {
      cancelled = true
    }
  }, [siteId])

  if (!state) return null
  const canSet = role !== null && hasCapability(role, CAPABILITY.SET_RISK_MODEL)

  async function choose(id: RiskModelId) {
    if (!canSet || busy || id === state?.active) return
    setBusy(true)
    setError(null)
    try {
      setState(await getSentinelClient().setRiskModel(siteId, id))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The risk model could not be changed.')
    } finally {
      setBusy(false)
    }
  }

  const active = state.models.find((m) => m.id === state.active)
  return (
    <section aria-label="Risk model" className={`rounded border border-border bg-surface-raised p-2 text-xs ${className}`}>
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-semibold">Risk model</span>
        <div role="radiogroup" aria-label="Risk model" className="flex gap-1">
          {state.models.map((m) => (
            <button
              key={m.id}
              type="button"
              role="radio"
              aria-checked={state.active === m.id}
              disabled={!canSet || busy || !m.available}
              title={m.available ? m.description : `${m.name} is not installed on the server.`}
              onClick={() => void choose(m.id)}
              className={`rounded border px-2 py-1 disabled:opacity-50 focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent ${
                state.active === m.id ? 'border-accent bg-accent/10 font-medium' : 'border-border hover:bg-surface-sunken'
              }`}
            >
              {m.name}
              {m.experimental ? ' (experimental)' : ''}
            </button>
          ))}
        </div>
      </div>
      <p className="mt-1 text-ink-muted">
        {active?.experimental
          ? `${active.name} is on and drives the map, the bands and the alerts. It has not matched the rule on accuracy yet. ${active.description}`
          : 'The rule is on: density over the critical density. Models G and F can be turned on to compare them; they are off by default.'}
        {canSet ? '' : ' Coordinators and administrators can change this.'}
      </p>
      {error ? (
        <p role="alert" className="mt-1">
          {error}
        </p>
      ) : null}
    </section>
  )
}
