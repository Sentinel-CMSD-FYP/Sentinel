import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { ConnectionBanner, MapLegend, StateChip } from '@/components'
import { CONNECTION_STATE } from '@/domain/constants'
import type { RiskModelId } from '@/domain/types'
import { useFleetIdentity } from '@/hooks/useFleetIdentity'
import {
  getSentinelClient,
  useAlerts,
  useCellsById,
  useConfigStore,
  useConnectionState,
  useCurrentRole,
  useDrones,
  useSuggestions,
  useZones,
} from '@/store'
import AlertRail from './live/AlertRail'
import LiveEmptyState from './live/LiveEmptyState'
import FootprintMap from './fleet/FootprintMap'
import RiskModelSelector from '@/components/RiskModelSelector'
import ZoneStrip from './live/ZoneStrip'
import { summariseZones } from './live/zoneSummary'
import CellInspector from '@/dialogs/CellInspector'
import ConfirmSuggestion from '@/dialogs/ConfirmSuggestion'
import DismissSuggestion from '@/dialogs/DismissSuggestion'
import { CAPABILITY, hasCapability } from '@/auth/permissions'

/**
 * design.md S02: the live site map, and the screen the proposal defence
 * opens on.
 *
 * Composition only: every value on screen arrives through a store selector
 * fed by the 1 Hz push feed, and nothing here generates, polls or smooths
 * data. Cell appearance is decided in `CellLayer` (C02) alone, so this
 * screen cannot invent a treatment, and zone risk always travels with its
 * coverage through `ZoneStrip`.
 */
function ModelScores({ update }: { update: { riskModels?: Partial<Record<RiskModelId, number | null>> } | undefined }) {
  const m = update?.riskModels
  if (!m || (m.g == null && m.f == null)) return null
  const fmt = (v: number | null | undefined) => (v == null ? 'none' : v.toFixed(2))
  return (
    <p className="border-b border-border px-2 py-1 text-xs tabular-nums" title="Peak score of the zone from each model">
      Rule {fmt(m.rule)}, G {fmt(m.g)}, F {fmt(m.f)}
    </p>
  )
}

export default function S02LiveMap() {
  const role = useCurrentRole()
  const cellsById = useCellsById()
  const zoneUpdates = useZones()
  const drones = useDrones()
  const alerts = useAlerts()
  const suggestions = useSuggestions()
  const connectionState = useConnectionState()
  const identityById = useFleetIdentity()
  const configuredZones = useConfigStore((s) => s.zones)

  const [inspectedCellId, setInspectedCellId] = useState<string | null>(null)
  // Open by default on mobile: a coordinator on the ground must not have to
  // open something to find out an alert is live. Desktop shows the rail
  // regardless, so this state only affects the mobile bottom sheet.
  // FR7.7: confirming is a deliberate human step, so acting on an option
  // opens D02 rather than calling the client from the rail card.
  const [confirming, setConfirming] = useState<string | null>(null)
  const [dismissing, setDismissing] = useState<string | null>(null)
  const [toast, setToast] = useState<string | null>(null)
  const offline = connectionState === CONNECTION_STATE.DISCONNECTED

  const zoneUpdatesById = useMemo(
    () => Object.fromEntries(zoneUpdates.map((z) => [z.zoneId, z])),
    [zoneUpdates],
  )

  const zoneSummaries = useMemo(
    () => summariseZones(configuredZones, zoneUpdatesById, cellsById),
    [configuredZones, zoneUpdatesById, cellsById],
  )

  const zoneNamesById = useMemo(
    () => Object.fromEntries(configuredZones.map((z) => [z.zoneId, z.name])),
    [configuredZones],
  )

  if (!role) return null

  const canOpenZoneDetail = hasCapability(role, CAPABILITY.VIEW_HISTORY_AND_REPLAY)
  const openAlertCount = alerts.length
  const canAssign = hasCapability(role, CAPABILITY.ASSIGN_DRONE)
  // Nothing exists on the map until a video runs: a drone with a footprint is one that has footage.
  const running = drones.some((d) => d.footprintCells.length > 0)
  const runningDrones = [...drones].filter((d) => d.footprintCells.length > 0).sort((a, b) => a.droneId.localeCompare(b.droneId))
  const idleDroneId = [...drones].sort((a, b) => a.droneId.localeCompare(b.droneId)).find((d) => d.footprintCells.length === 0)?.droneId ?? null

  const rail = (
    <AlertRail
      alerts={alerts}
      suggestions={suggestions}
      zoneNamesById={zoneNamesById}
      role={role}
      offline={offline}
      onAcknowledge={(alertId) => {
        void getSentinelClient().acknowledgeAlert(alertId)
      }}
      onConfirmSuggestion={setConfirming}
      onDismissSuggestion={setDismissing}
    />
  )

  return (
    <div className="flex h-full min-h-0 flex-col">
      <ConnectionBanner state={connectionState} />

      <div className="flex min-h-0 flex-1">
        <div className="flex min-w-0 flex-1 flex-col">
          {/* A floor on the map height for mobile: with the zone strip above
              and the alert sheet open below, an unbounded flex child would
              shrink to a sliver on a short phone. Below the floor the page
              scrolls instead. */}
          <div className="relative min-h-0 flex-1 overflow-y-auto p-3">
            <RiskModelSelector className="mb-3" />
            {!running ? <LiveEmptyState canAssign={canAssign} droneId={idleDroneId} /> : (
              <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
                {runningDrones.map((drone) => {
                  const identity = identityById.get(drone.droneId)
                  const zoneName = identity?.assignedZoneId ? (zoneNamesById[identity.assignedZoneId] ?? identity.assignedZoneId) : null
                  return (
                    <figure key={drone.droneId} className="rounded border border-border">
                      <figcaption className="flex flex-wrap items-center justify-between gap-2 border-b border-border px-2 py-1.5">
                        <span className="text-sm font-medium leading-tight">
                          {zoneName ? `${zoneName}, ` : ''}
                          <Link to={`/fleet/${drone.droneId}`} className="underline">{drone.droneId}</Link>
                        </span>
                        <StateChip kind="droneState" value={drone.state} />
                      </figcaption>
                      <ModelScores update={identity?.assignedZoneId ? zoneUpdatesById[identity.assignedZoneId] : undefined} />
                      <FootprintMap
                        footprintCells={drone.footprintCells}
                        cellsById={cellsById}
                        className="h-64 w-full"
                        padCells={1}
                        clipId={identity?.sourceClipId ?? null}
                        onCellClick={setInspectedCellId}
                      />
                    </figure>
                  )
                })}
              </div>
            )}
            {running ? <MapLegend /> : null}
          </div>

          <div className="hidden max-h-[34vh] shrink-0 overflow-y-auto border-t border-border md:block">
            <ZoneStrip zones={zoneSummaries} linkToDetail={canOpenZoneDetail} />
          </div>
        </div>

        {/* Desktop: a persistent 360px rail. A coordinator must never have
            to open something to find out an alert is live. */}
        <aside className="hidden w-[360px] shrink-0 overflow-y-auto border-l border-border md:block">
          <h2 className="border-b border-border px-3 py-2 text-xs font-semibold tracking-wide uppercase">
            Alerts ({openAlertCount})
          </h2>
          {rail}
        </aside>
      </div>

      {toast ? (
        <p role="status" className="shrink-0 border-t border-border bg-surface-raised px-4 py-2 text-xs">
          {toast}
        </p>
      ) : null}

      <CellInspector cellId={inspectedCellId} onClose={() => setInspectedCellId(null)} />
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
