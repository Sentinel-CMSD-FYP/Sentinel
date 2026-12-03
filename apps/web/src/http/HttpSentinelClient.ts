import type { ConnectionState, SentinelClient } from '@/client/SentinelClient'
import { CONNECTION_STATE } from '@/domain/constants'
import type {
  Alert,
  AlertQuery,
  AnalyticsSummary,
  AuditEntry,
  AuditQuery,
  Cell,
  CellAttributes,
  CellSample,
  Credentials,
  Drone,
  Exit,
  ExitInput,
  Grid,
  GridConfig,
  HistoryEvent,
  HistoryQuery,
  LiveChannel,
  LiveMessage,
  Outcome,
  Page,
  ProposalDecision,
  ReplayFrame,
  RoleDefinition,
  Session,
  Site,
  SitePlanInput,
  SiteState,
  SetupProposal,
  SuggestionListItem,
  SuggestionOption,
  SuggestionQuery,
  SystemHealth,
  RiskModelId,
  RiskModelState,
  ThresholdSet,
  TimeRange,
  Unsubscribe,
  User,
  UserInput,
  Zone,
  ZoneInput,
  ZoneSample,
  ZoneTarget,
  FootageClip,
  DroneSourceRequest,
} from '@/domain/types'

/** The SRS 3.4 error, as the backend sends it. */
export class SentinelHttpError extends Error {
  readonly code: string
  readonly field?: string
  readonly requestId: string
  readonly status: number

  constructor(status: number, code: string, message: string, requestId: string, field?: string) {
    super(message)
    this.status = status
    this.code = code
    this.field = field
    this.requestId = requestId
  }
}

/** Which channel each pushed message type belongs to (SRS 3.2). */
const CHANNEL_OF: Record<LiveMessage['type'], LiveChannel> = {
  snapshot: 'CELLS',
  'cell.batch': 'CELLS',
  'zone.update': 'ZONES',
  'drone.update': 'DRONES',
  'alert.raised': 'ALERTS',
  'alert.updated': 'ALERTS',
  'alert.cleared': 'ALERTS',
  'suggestion.created': 'SUGGESTIONS',
  'suggestion.updated': 'SUGGESTIONS',
  'outcome.updated': 'OUTCOMES',
  'health.update': 'HEALTH',
}

/** The session survives a reload of the tab (not the closing of it): sessionStorage. */
const SESSION_KEY = 'sentinel.session'

function storeSession(session: Session | null): void {
  try {
    if (session) window.sessionStorage.setItem(SESSION_KEY, JSON.stringify(session))
    else window.sessionStorage.removeItem(SESSION_KEY)
  } catch {
    // Storage may be refused (private mode); the session then lasts until a reload.
  }
}

function loadSession(): Session | null {
  try {
    const raw = window.sessionStorage.getItem(SESSION_KEY)
    const session = raw ? (JSON.parse(raw) as Session) : null
    return session?.accessToken && session.user ? session : null
  } catch {
    return null
  }
}

/** Ticks come once a second; this long without any message means the feed is degraded. */
const QUIET_MS = 3500
const RECONNECT_MAX_MS = 10_000
/** A socket this long without any message is dead even if it still looks open (a tunnel or a
 * network that dropped silently), so it is replaced. */
const DEAD_MS = 15_000
/** No request may leave a button waiting for ever. */
const REQUEST_TIMEOUT_MS = 30_000
/** A video upload and its conversion on the server may take minutes. */
const UPLOAD_TIMEOUT_MS = 600_000

type Renewal = 'renewed' | 'refused' | 'unreachable'

const unreachable = () =>
  new SentinelHttpError(0, 'NETWORK', 'The Sentinel server cannot be reached.', 'none')

export interface HttpClientOptions {
  /** Backend origin, empty for the page's own origin. */
  apiBase: string
  siteId: string
  fetchImpl?: typeof fetch
  webSocketImpl?: typeof WebSocket
  /** Called when the session cannot be renewed and the user must sign in again. */
  onSessionExpired?: () => void
  onConnectionState?: (state: ConnectionState) => void
}

type Query = Record<string, string | number | undefined | null>

/**
 * The real SentinelClient: the Django backend's REST API (SRS 3.1) and its WebSocket
 * (SRS 3.2). Views never see it; they go through the store layer as with the mock.
 *
 * The WebSocket opens after sign in (it needs the access token) and reopens by itself with a
 * fresh snapshot after any drop. Subscriptions made before sign in are kept and sent when it
 * opens.
 */
export class HttpSentinelClient implements SentinelClient {
  private readonly opts: HttpClientOptions
  private readonly fetchImpl: typeof fetch
  private session: Session | null = null
  private refreshing: Promise<Renewal> | null = null
  private readonly handlers: Record<LiveChannel, Set<(msg: LiveMessage) => void>> = {
    CELLS: new Set(),
    ZONES: new Set(),
    DRONES: new Set(),
    ALERTS: new Set(),
    SUGGESTIONS: new Set(),
    OUTCOMES: new Set(),
    HEALTH: new Set(),
  }
  private socket: WebSocket | null = null
  private state: ConnectionState = CONNECTION_STATE.CONNECTING
  private reconnectDelay = 1000
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null
  private quietTimer: ReturnType<typeof setTimeout> | null = null
  private deadTimer: ReturnType<typeof setTimeout> | null = null
  private closedOnPurpose = false

  constructor(opts: HttpClientOptions) {
    this.opts = opts
    this.fetchImpl = opts.fetchImpl ?? ((input, init) => fetch(input, init))
  }

  /* ---------------------------------------------------------------- HTTP */

  private url(path: string, query?: Query): string {
    const qs = new URLSearchParams()
    for (const [k, v] of Object.entries(query ?? {})) {
      if (v !== undefined && v !== null && v !== '') qs.set(k, String(v))
    }
    const tail = qs.toString()
    return `${this.opts.apiBase}/api/v1${path}${tail ? `?${tail}` : ''}`
  }

  private async request<T>(method: string, path: string, opts: { query?: Query; body?: unknown; auth?: boolean } = {}): Promise<T> {
    const send = () => {
      const headers: Record<string, string> = {
        Accept: 'application/json',
        // A free ngrok tunnel shows a warning page to browsers unless this header is sent.
        'ngrok-skip-browser-warning': '1',
      }
      // A form (an upload) gets its multipart boundary from the browser, so no content type here.
      const isForm = opts.body instanceof FormData
      if (opts.body !== undefined && !isForm) headers['Content-Type'] = 'application/json'
      if (opts.auth !== false && this.session) headers.Authorization = `Bearer ${this.session.accessToken}`
      return this.fetchImpl(this.url(path, opts.query), {
        method,
        headers,
        body: opts.body === undefined ? undefined : isForm ? (opts.body as FormData) : JSON.stringify(opts.body),
        signal: AbortSignal.timeout(isForm ? UPLOAD_TIMEOUT_MS : REQUEST_TIMEOUT_MS),
      })
    }
    const attempt = () => send().catch(() => Promise.reject(unreachable()))
    let response = await attempt()
    if (response.status === 401 && opts.auth !== false && this.session) {
      const renewal = await this.renew()
      // The server went away between the two calls: the session may well still be good.
      if (renewal === 'unreachable') throw unreachable()
      if (renewal === 'renewed') response = await attempt()
    }
    if (response.status === 204) return undefined as T
    const text = await response.text()
    let data: unknown
    try {
      data = text ? JSON.parse(text) : null
    } catch {
      data = null
    }
    if (!response.ok) {
      const err = (data as { error?: { code?: string; message?: string; requestId?: string; field?: string } } | null)?.error
      if (response.status === 401 && opts.auth !== false) this.expire()
      throw new SentinelHttpError(
        response.status,
        err?.code ?? `HTTP_${response.status}`,
        err?.message ?? `The server answered ${response.status}.`,
        err?.requestId ?? 'none',
        err?.field,
      )
    }
    return data as T
  }

  private renew(): Promise<Renewal> {
    if (!this.session) return Promise.resolve('refused')
    if (!this.refreshing) {
      const refreshToken = this.session.refreshToken
      this.refreshing = this.request<Session>('POST', '/auth/refresh', { body: { refreshToken }, auth: false })
        .then((session): Renewal => {
          this.session = session
          storeSession(session)
          return 'renewed'
        })
        .catch((err: unknown): Renewal =>
          err instanceof SentinelHttpError && (err.status === 401 || err.status === 403) ? 'refused' : 'unreachable',
        )
        .finally(() => {
          this.refreshing = null
        })
    }
    return this.refreshing
  }

  private expire(): void {
    this.closeSocket()
    this.session = null
    storeSession(null)
    this.setState(CONNECTION_STATE.DISCONNECTED)
    this.opts.onSessionExpired?.()
  }

  private site(siteId?: string): string {
    return encodeURIComponent(siteId || this.opts.siteId)
  }

  /* ---------------------------------------------------------------- auth */

  async login(credentials: Credentials): Promise<Session> {
    const session = await this.request<Session>('POST', '/auth/login', { body: credentials, auth: false })
    this.session = session
    storeSession(session)
    this.openSocket()
    return session
  }

  /** The session of this tab from before a reload, live again; null when there is none. Not
   * part of the contract: the composition root calls it once at start up. */
  restoreSession(): Session | null {
    const session = loadSession()
    if (!session) return null
    this.session = session
    this.openSocket()
    return session
  }

  /** Ends the session here and on the server; not part of the contract. */
  async logout(): Promise<void> {
    const had = this.session !== null
    this.closeSocket()
    if (had) await this.request('POST', '/auth/logout').catch(() => undefined)
    this.session = null
    storeSession(null)
    this.setState(CONNECTION_STATE.CONNECTING)
  }

  /* ---------------------------------------------------------------- live and history */

  getSiteState(siteId: string): Promise<SiteState> {
    return this.request('GET', `/sites/${this.site(siteId)}/state`)
  }

  getCellHistory(cellId: string, range: TimeRange): Promise<CellSample[]> {
    return this.request('GET', `/cells/${encodeURIComponent(cellId)}/history`, { query: { ...range } })
  }

  getZoneHistory(siteId: string, range: TimeRange, stepMs?: number): Promise<ZoneSample[]> {
    return this.request('GET', `/sites/${this.site(siteId)}/zones/history`, { query: { ...range, step: stepMs } })
  }

  getDrones(siteId: string): Promise<Drone[]> {
    return this.request('GET', `/sites/${this.site(siteId)}/drones`)
  }

  assignDrone(droneId: string, target: ZoneTarget): Promise<Drone> {
    return this.request('PATCH', `/drones/${encodeURIComponent(droneId)}/assignment`, { body: target })
  }

  getFootage(): Promise<FootageClip[]> {
    return this.request('GET', '/footage')
  }

  async getFootageVideo(clipId: string): Promise<Blob> {
    const headers: Record<string, string> = { 'ngrok-skip-browser-warning': '1' }
    if (this.session) headers.Authorization = `Bearer ${this.session.accessToken}`
    const response = await this.fetchImpl(this.url(`/footage/${encodeURIComponent(clipId)}/video`), { headers }).catch(
      () => Promise.reject(unreachable()),
    )
    if (!response.ok) throw new SentinelHttpError(response.status, 'NOT_FOUND', 'The footage could not be loaded.', 'clipId')
    return response.blob()
  }

  setDroneSource(droneId: string, request: DroneSourceRequest): Promise<Drone> {
    const path = `/drones/${encodeURIComponent(droneId)}/source`
    if (!('file' in request)) return this.request('POST', path, { body: request })
    const form = new FormData()
    form.append('file', request.file)
    if (request.name) form.append('name', request.name)
    if (request.altitudeM !== undefined) form.append('altitude_m', String(request.altitudeM))
    if (request.fovDeg !== undefined) form.append('fov_deg', String(request.fovDeg))
    if (request.altitudeM !== undefined && request.fovDeg !== undefined) form.append('altitude_source', 'stated')
    return this.request('POST', path, { body: form })
  }

  queryAlerts(query: AlertQuery): Promise<Page<Alert>> {
    return this.request('GET', '/alerts', { query: { ...query } })
  }

  acknowledgeAlert(alertId: string): Promise<Alert> {
    return this.request('POST', `/alerts/${encodeURIComponent(alertId)}/acknowledge`)
  }

  getSuggestions(alertId: string): Promise<SuggestionOption[]> {
    return this.request('GET', `/alerts/${encodeURIComponent(alertId)}/suggestions`)
  }

  confirmSuggestion(suggestionId: string): Promise<SuggestionOption> {
    return this.request('POST', `/suggestions/${encodeURIComponent(suggestionId)}/confirm`)
  }

  dismissSuggestion(suggestionId: string, reason?: string): Promise<SuggestionOption> {
    return this.request('POST', `/suggestions/${encodeURIComponent(suggestionId)}/dismiss`, {
      body: reason ? { reason } : {},
    })
  }

  getOutcome(suggestionId: string): Promise<Outcome> {
    return this.request('GET', `/suggestions/${encodeURIComponent(suggestionId)}/outcome`)
  }

  querySuggestions(query: SuggestionQuery): Promise<Page<SuggestionListItem>> {
    return this.request('GET', '/suggestions', { query: { ...query } })
  }

  queryHistory(query: HistoryQuery): Promise<Page<HistoryEvent>> {
    return this.request('GET', '/history/events', { query: { ...query } })
  }

  getReplayFrames(siteId: string, range: TimeRange, stepMs: number): Promise<ReplayFrame[]> {
    return this.request('GET', `/sites/${this.site(siteId)}/replay`, { query: { ...range, step: stepMs } })
  }

  getHealth(): Promise<SystemHealth> {
    return this.request('GET', '/health')
  }

  getAnalytics(siteId: string, range: TimeRange): Promise<AnalyticsSummary> {
    return this.request('GET', `/sites/${this.site(siteId)}/analytics`, { query: { ...range } })
  }

  /* ---------------------------------------------------------------- configuration */

  putSitePlan(siteId: string, plan: SitePlanInput): Promise<Site> {
    return this.request('PUT', `/sites/${this.site(siteId)}/plan`, { body: plan })
  }

  putGrid(siteId: string, grid: GridConfig): Promise<Grid> {
    return this.request('PUT', `/sites/${this.site(siteId)}/grid`, { body: grid })
  }

  getSetupProposals(siteId: string): Promise<SetupProposal[]> {
    return this.request('GET', `/sites/${this.site(siteId)}/setup/proposals`)
  }

  resolveSetupProposal(id: string, decision: ProposalDecision): Promise<SetupProposal> {
    const verb = decision.decision === 'ACCEPT' ? 'accept' : 'reject'
    return this.request('POST', `/sites/${this.site()}/setup/proposals/${encodeURIComponent(id)}/${verb}`, {
      body: decision,
    })
  }

  patchCellAttributes(siteId: string, cellId: string, attrs: CellAttributes): Promise<Cell> {
    return this.request('PATCH', `/sites/${this.site(siteId)}/cells/${encodeURIComponent(cellId)}/attributes`, {
      body: attrs,
    })
  }

  getZones(siteId: string): Promise<Zone[]> {
    return this.request('GET', `/sites/${this.site(siteId)}/zones`)
  }

  getExits(siteId: string): Promise<Exit[]> {
    return this.request('GET', `/sites/${this.site(siteId)}/exits`)
  }

  getRiskModel(siteId: string): Promise<RiskModelState> {
    return this.request('GET', `/sites/${this.site(siteId)}/risk-model`)
  }

  setRiskModel(siteId: string, model: RiskModelId): Promise<RiskModelState> {
    return this.request('PUT', `/sites/${this.site(siteId)}/risk-model`, { body: { model } })
  }

  getThresholds(siteId: string): Promise<ThresholdSet[]> {
    return this.request('GET', `/sites/${this.site(siteId)}/thresholds`)
  }

  putExits(siteId: string, exits: ExitInput[]): Promise<Exit[]> {
    return this.request('PUT', `/sites/${this.site(siteId)}/exits`, { body: exits })
  }

  saveZone(siteId: string, zone: ZoneInput): Promise<Zone> {
    return this.request('POST', `/sites/${this.site(siteId)}/zones`, { body: zone })
  }

  async deleteZone(siteId: string, zoneId: string): Promise<void> {
    await this.request('DELETE', `/sites/${this.site(siteId)}/zones/${encodeURIComponent(zoneId)}`)
  }

  putThresholds(siteId: string, thresholds: ThresholdSet): Promise<ThresholdSet> {
    return this.request('PUT', `/sites/${this.site(siteId)}/thresholds`, { body: thresholds })
  }

  /* ---------------------------------------------------------------- accounts and audit */

  getUsers(): Promise<User[]> {
    return this.request('GET', '/users')
  }

  saveUser(user: UserInput): Promise<User> {
    if (user.userId) return this.request('PATCH', `/users/${encodeURIComponent(user.userId)}`, { body: user })
    return this.request('POST', '/users', { body: user })
  }

  deactivateUser(userId: string): Promise<User> {
    return this.request('DELETE', `/users/${encodeURIComponent(userId)}`)
  }

  getRoles(): Promise<RoleDefinition[]> {
    return this.request('GET', '/roles')
  }

  queryAuditLog(query: AuditQuery): Promise<Page<AuditEntry>> {
    return this.request('GET', '/audit-log', { query: { ...query } })
  }

  /* ---------------------------------------------------------------- push */

  subscribe(channel: LiveChannel, handler: (msg: LiveMessage) => void): Unsubscribe {
    const set = this.handlers[channel]
    const first = set.size === 0
    set.add(handler)
    if (first) this.sendSubscription('subscribe', [channel])
    return () => {
      set.delete(handler)
      if (set.size === 0) this.sendSubscription('unsubscribe', [channel])
    }
  }

  connectionState(): ConnectionState {
    return this.state
  }

  private setState(next: ConnectionState): void {
    if (next === this.state) return
    this.state = next
    this.opts.onConnectionState?.(next)
  }

  private wsUrl(): string {
    const base = this.opts.apiBase || window.location.origin
    const ws = base.replace(/^http/, 'ws')
    const token = encodeURIComponent(this.session?.accessToken ?? '')
    return `${ws}/ws/v1/sites/${this.site()}/live/?token=${token}`
  }

  private openSocket(): void {
    if (!this.session) return
    this.closeSocket()
    this.closedOnPurpose = false
    const Impl = this.opts.webSocketImpl ?? WebSocket
    const socket = new Impl(this.wsUrl())
    this.socket = socket
    this.setState(CONNECTION_STATE.CONNECTING)
    socket.onopen = () => {
      this.reconnectDelay = 1000
      const channels = (Object.keys(this.handlers) as LiveChannel[]).filter((c) => this.handlers[c].size > 0)
      socket.send(JSON.stringify({ type: 'subscribe', channels }))
      this.setState(CONNECTION_STATE.LIVE)
      this.armQuietTimer()
      this.armDeadTimer()
    }
    socket.onmessage = (event) => {
      let msg: LiveMessage | { type: 'pong' }
      try {
        msg = JSON.parse(String(event.data))
      } catch {
        return
      }
      this.setState(CONNECTION_STATE.LIVE)
      this.armQuietTimer()
      this.armDeadTimer()
      if (msg.type === 'pong') return
      const channel = CHANNEL_OF[msg.type]
      if (!channel) return
      for (const handler of this.handlers[channel]) handler(msg)
    }
    socket.onclose = (event) => {
      if (this.socket !== socket) return
      this.socket = null
      this.clearQuietTimer()
      this.clearDeadTimer()
      if (this.closedOnPurpose) return
      this.setState(CONNECTION_STATE.DISCONNECTED)
      if (event.code === 4401) {
        void this.renew().then((renewal) => (renewal === 'refused' ? this.expire() : this.scheduleReconnect()))
        return
      }
      this.scheduleReconnect()
    }
  }

  private scheduleReconnect(): void {
    if (this.reconnectTimer || !this.session) return
    const delay = this.reconnectDelay
    this.reconnectDelay = Math.min(RECONNECT_MAX_MS, this.reconnectDelay * 2)
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null
      this.openSocket()
    }, delay)
  }

  private closeSocket(): void {
    this.closedOnPurpose = true
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer)
    this.reconnectTimer = null
    this.clearQuietTimer()
    this.clearDeadTimer()
    const socket = this.socket
    this.socket = null
    if (socket && socket.readyState <= 1) socket.close(1000)
  }

  private armQuietTimer(): void {
    this.clearQuietTimer()
    this.quietTimer = setTimeout(() => this.setState(CONNECTION_STATE.DEGRADED), QUIET_MS)
  }

  private clearQuietTimer(): void {
    if (this.quietTimer) clearTimeout(this.quietTimer)
    this.quietTimer = null
  }

  private armDeadTimer(): void {
    this.clearDeadTimer()
    this.deadTimer = setTimeout(() => {
      const socket = this.socket
      if (!socket) return
      // A dead connection may take minutes to report its own close, so it is dropped first.
      this.socket = null
      this.clearQuietTimer()
      socket.close(1000)
      this.setState(CONNECTION_STATE.DISCONNECTED)
      this.scheduleReconnect()
    }, DEAD_MS)
  }

  private clearDeadTimer(): void {
    if (this.deadTimer) clearTimeout(this.deadTimer)
    this.deadTimer = null
  }

  private sendSubscription(type: 'subscribe' | 'unsubscribe', channels: LiveChannel[]): void {
    if (this.socket && this.socket.readyState === 1) this.socket.send(JSON.stringify({ type, channels }))
  }
}
