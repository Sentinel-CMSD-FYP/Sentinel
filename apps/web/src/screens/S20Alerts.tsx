import { useMemo, useState } from 'react'
import { ConnectionBanner } from '@/components'
import { CONNECTION_STATE } from '@/domain/constants'
import { getSentinelClient, useAlerts, useCellsById, useConfigStore, useConnectionState, useCurrentRole, useSuggestions, useZones } from '@/store'
import { CAPABILITY, hasCapability } from '@/auth/permissions'
import AlertRail from './live/AlertRail'
import ZoneStrip from './live/ZoneStrip'
import { summariseZones } from './live/zoneSummary'
import RiskModelSelector from '@/components/RiskModelSelector'
import ConfirmSuggestion from '@/dialogs/ConfirmSuggestion'
import DismissSuggestion from '@/dialogs/DismissSuggestion'

/**
 * The alerts, the zone risk pie chart, the zone strip and the suggestions on one page. On a phone
 * the Live map shows only the maps, so everything else a coordinator watches lives here.
 */
export default function S20Alerts() {
  const role = useCurrentRole()
  const alerts = useAlerts()
  const suggestions = useSuggestions()
  const zoneUpdates = useZones()
  const cellsById = useCellsById()
  const connectionState = useConnectionState()
  const configuredZones = useConfigStore((s) => s.zones)
  const [confirming, setConfirming] = useState<string | null>(null)
  const [dismissing, setDismissing] = useState<string | null>(null)
  const [toast, setToast] = useState<string | null>(null)

  const zoneUpdatesById = useMemo(() => Object.fromEntries(zoneUpdates.map((z) => [z.zoneId, z])), [zoneUpdates])
  const zoneSummaries = useMemo(
    () => summariseZones(configuredZones, zoneUpdatesById, cellsById),
    [configuredZones, zoneUpdatesById, cellsById],
  )
  const zoneNamesById = useMemo(() => Object.fromEntries(configuredZones.map((z) => [z.zoneId, z.name])), [configuredZones])

  if (!role) return null
  const canOpenZoneDetail = hasCapability(role, CAPABILITY.VIEW_HISTORY_AND_REPLAY)

  return (
    <div className="flex h-full min-h-0 flex-col overflow-y-auto">
      <ConnectionBanner state={connectionState} />
      <header className="border-b border-border px-4 py-3">
        <h1 className="text-xl font-semibold">Alerts</h1>
      </header>
      <RiskModelSelector className="m-3" />
      <ZoneStrip zones={zoneSummaries} linkToDetail={canOpenZoneDetail} />
      <h2 className="border-y border-border px-3 py-2 text-xs font-semibold tracking-wide uppercase">
        Alerts ({alerts.length})
      </h2>
      <AlertRail
        alerts={alerts}
        suggestions={suggestions}
        zoneNamesById={zoneNamesById}
        role={role}
        offline={connectionState === CONNECTION_STATE.DISCONNECTED}
        onAcknowledge={(alertId) => {
          void getSentinelClient().acknowledgeAlert(alertId)
        }}
        onConfirmSuggestion={setConfirming}
        onDismissSuggestion={setDismissing}
      />
      {toast ? (
        <p role="status" className="shrink-0 border-t border-border bg-surface-raised px-4 py-2 text-xs">
          {toast}
        </p>
      ) : null}
      <ConfirmSuggestion
        suggestion={suggestions.find((s) => s.suggestionId === confirming) ?? null}
        onClose={() => setConfirming(null)}
        onConfirmed={setToast}
      />
      <DismissSuggestion
        suggestion={suggestions.find((s) => s.suggestionId === dismissing) ?? null}
        onClose={() => setDismissing(null)}
        onDismissed={setToast}
      />
    </div>
  )
}
