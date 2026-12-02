import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import AppShell from '@/shell/AppShell'
import RequireRole from '@/routes/RequireRole'
import { CAPABILITY, hasCapability } from '@/auth/permissions'
import LandingRedirect from '@/routes/LandingRedirect'
import { ROUTE_DEFS } from '@/routes/routeConfig'
import S01Login from '@/screens/S01Login'
import S16NotPermitted from '@/screens/S16NotPermitted'
import { MockSentinelClient } from '@/mock/MockSentinelClient'
import { SEED_SITE_ID } from '@/mock/seed'
import { HttpSentinelClient } from '@/http/HttpSentinelClient'
import { resolveBackendConfig } from '@/http/backendConfig'
import { getSentinelClient, setSentinelClient } from '@/store/clientRegistry'
import { connectLiveStore, onCoverageChange, resetLiveState, setConnectionState } from '@/store/liveStore'
import { useConfigStore } from '@/store/configStore'
import { useSessionStore } from '@/store/sessionStore'
import { setDemoHarness } from '@/demo/harness'
import { PLAYBACK_SPEEDS, SCENARIOS } from '@/mock/scenarios'

/**
 * Composition root: the one place in the app that knows which SentinelClient is in use. It
 * registers the client the store layer talks to, starts the push feed, and hydrates
 * `configStore` (site, grid, zones, exits, thresholds) through the SentinelClient interface
 * (srs.md 3.5), so both clients hydrate it the same way.
 *
 * `VITE_BACKEND=mock` runs the self contained proposal defence demo; anything else (the
 * default) talks to the Django backend (apps/backend, apps.ops) at `VITE_API_BASE`.
 */
function hydrateConfig(siteId: string): void {
  // The IT role reads no site configuration (SRS 2.4), so it does not ask for it.
  const role = useSessionStore.getState().role
  if (role && !hasCapability(role, CAPABILITY.VIEW_LIVE_MAP)) return
  const client = getSentinelClient()
  const config = useConfigStore.getState()
  // Anything that fails to load just stays empty.
  const quiet = () => undefined
  client
    .getSiteState(siteId)
    .then((siteState) => {
      config.setSite(siteState.site)
      config.setGrid(siteState.grid)
    })
    .catch(quiet)
  client.getZones(siteId).then(config.setZones).catch(quiet)
  client.getExits(siteId).then(config.setExits).catch(quiet)
  client.getThresholds(siteId).then(config.setThresholds).catch(quiet)
}

function bootstrapMockBackend(): void {
  const client = new MockSentinelClient()
  setSentinelClient(client)
  hydrateConfig(SEED_SITE_ID)

  // srs.md Appendix B: the demo harness is scaffolding, so it is wired
  // here at the composition root rather than exposed on the client
  // contract. Delete the mock layer and nothing registers, which is
  // exactly what D14 then reports.
  setDemoHarness({
    controller: client.getPlaybackController(),
    scenarios: SCENARIOS.map((s) => ({ id: s.id, label: s.label, description: s.description })),
    speeds: PLAYBACK_SPEEDS,
  })

  connectLiveStore()
}

function bootstrapHttpBackend(apiBase: string, siteId: string): void {
  const client = new HttpSentinelClient({
    apiBase,
    siteId,
    onConnectionState: setConnectionState,
    onSessionExpired: () =>
      useSessionStore.setState({ status: 'error', error: 'Your session has expired. Sign in again.' }),
  })
  setSentinelClient(client)
  // The backend ages cells while it can speak; this covers a dropped or silent feed.
  connectLiveStore({ ageSilentFeed: true })
  // Zones come from the footage that runs, so the configuration is read again when coverage changes.
  onCoverageChange(() => {
    if (useSessionStore.getState().status === 'authenticated') hydrateConfig(siteId)
  })
  // The backend answers only a signed in user, so the configuration is read after sign in.
  useSessionStore.subscribe((state, previous) => {
    if (state.status === 'authenticated' && previous.status !== 'authenticated') hydrateConfig(siteId)
    if (state.status === 'idle' && previous.status !== 'idle') {
      resetLiveState()
      if (previous.status === 'authenticated') void client.logout()
    }
  })
  // A reload of the tab keeps the user signed in (an expired token ends in D12 as usual).
  const restored = client.restoreSession()
  if (restored) {
    useSessionStore.setState({ user: restored.user, role: restored.user.role, status: 'authenticated', error: null })
  }
}

const backend = resolveBackendConfig()
if (backend.kind === 'mock') bootstrapMockBackend()
else bootstrapHttpBackend(backend.apiBase, backend.siteId)

/**
 * All 19 screens, S01 to S19 (design.md Section 4). S01 and S16 sit
 * outside the authenticated shell: a login page has no nav to render, and
 * "not permitted" must render for a role the shell itself might reject.
 * Every other screen is role-gated by `RequireRole`, reading from the one
 * permission-derived list in `routeConfig.tsx`.
 */
function App() {
  return (
    <BrowserRouter basename={import.meta.env.BASE_URL}>
      <Routes>
        <Route path="/login" element={<S01Login />} />
        <Route path="/403" element={<S16NotPermitted />} />

        <Route element={<AppShell />}>
          <Route path="/" element={<LandingRedirect />} />
          {ROUTE_DEFS.map(({ screenId, path, roles, element }) => (
            <Route
              key={screenId}
              path={path}
              element={<RequireRole roles={roles}>{element}</RequireRole>}
            />
          ))}
        </Route>

        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  )
}

export default App
