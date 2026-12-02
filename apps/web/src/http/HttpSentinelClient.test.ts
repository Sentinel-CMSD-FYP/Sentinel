import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { HttpSentinelClient, SentinelHttpError } from './HttpSentinelClient'
import { normaliseBase, resolveBackendConfig } from './backendConfig'
import type { LiveMessage } from '@/domain/types'

type Call = { url: string; init: RequestInit }

function json(status: number, body: unknown): Response {
  return new Response(body === undefined ? null : JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

const SESSION = {
  user: { userId: 'a.rahman', username: 'a.rahman', role: 'COORDINATOR', active: true, createdAt: '', lastLoginAt: null },
  accessToken: 'access-1',
  refreshToken: 'refresh-1',
  expiresAt: '',
}

class FakeSocket {
  static last: FakeSocket | null = null
  readyState = 0
  sent: string[] = []
  onopen: (() => void) | null = null
  onmessage: ((e: { data: string }) => void) | null = null
  onclose: ((e: { code: number }) => void) | null = null
  constructor(public url: string) {
    FakeSocket.last = this
  }
  send(data: string) {
    this.sent.push(data)
  }
  close(code = 1000) {
    this.readyState = 3
    this.onclose?.({ code })
  }
  open() {
    this.readyState = 1
    this.onopen?.()
  }
  push(msg: unknown) {
    this.onmessage?.({ data: JSON.stringify(msg) })
  }
}

function makeClient(responses: Array<(call: Call) => Response>, extra = {}) {
  const calls: Call[] = []
  const fetchImpl = vi.fn(async (url: RequestInfo | URL, init?: RequestInit) => {
    const call = { url: String(url), init: init ?? {} }
    calls.push(call)
    const next = responses.shift()
    if (!next) throw new Error(`unexpected request ${call.url}`)
    return next(call)
  })
  const client = new HttpSentinelClient({
    apiBase: 'https://gpu.example.org',
    siteId: 'site-01',
    fetchImpl: fetchImpl as unknown as typeof fetch,
    webSocketImpl: FakeSocket as unknown as typeof WebSocket,
    ...extra,
  })
  return { client, calls }
}

describe('HttpSentinelClient', () => {
  beforeEach(() => {
    FakeSocket.last = null
    vi.useFakeTimers()
  })
  afterEach(() => vi.useRealTimers())

  it('signs in, then sends the token on every request', async () => {
    const { client, calls } = makeClient([() => json(200, SESSION), () => json(200, [])])
    await client.login({ username: 'a.rahman', password: 'sentinel' })
    await client.getZones('site-01')
    expect(calls[0].url).toBe('https://gpu.example.org/api/v1/auth/login')
    expect(calls[0].init.method).toBe('POST')
    expect(calls[1].url).toBe('https://gpu.example.org/api/v1/sites/site-01/zones')
    expect((calls[1].init.headers as Record<string, string>).Authorization).toBe('Bearer access-1')
  })

  it('turns the error envelope into an error with its code', async () => {
    const { client } = makeClient([
      () => json(401, { error: { code: 'INVALID_CREDENTIALS', message: 'Invalid username or password.', requestId: 'r1', field: 'password' } }),
    ])
    const err = await client.login({ username: 'x', password: 'y' }).catch((e) => e)
    expect(err).toBeInstanceOf(SentinelHttpError)
    expect(err.code).toBe('INVALID_CREDENTIALS')
    expect(err.message).toBe('Invalid username or password.')
    expect(err.field).toBe('password')
  })

  it('renews an expired access token once and retries', async () => {
    const { client, calls } = makeClient([
      () => json(200, SESSION),
      () => json(401, { error: { code: 'TOKEN_EXPIRED', message: 'expired', requestId: 'r' } }),
      () => json(200, { ...SESSION, accessToken: 'access-2' }),
      () => json(200, { items: [], total: 0, page: 1, pageSize: 20 }),
    ])
    await client.login({ username: 'a.rahman', password: 'sentinel' })
    const page = await client.queryAlerts({ zoneId: 'zone-b', page: 2 })
    expect(page.total).toBe(0)
    expect(calls[2].url).toContain('/auth/refresh')
    expect(calls[3].url).toBe('https://gpu.example.org/api/v1/alerts?zoneId=zone-b&page=2')
    expect((calls[3].init.headers as Record<string, string>).Authorization).toBe('Bearer access-2')
  })

  it('reports an expired session when renewal fails', async () => {
    const onSessionExpired = vi.fn()
    const { client } = makeClient(
      [
        () => json(200, SESSION),
        () => json(401, { error: { code: 'TOKEN_EXPIRED', message: 'expired', requestId: 'r' } }),
        () => json(401, { error: { code: 'TOKEN_EXPIRED', message: 'expired', requestId: 'r' } }),
        () => json(401, { error: { code: 'UNAUTHENTICATED', message: 'Sign in', requestId: 'r' } }),
      ],
      { onSessionExpired },
    )
    await client.login({ username: 'a.rahman', password: 'sentinel' })
    await expect(client.getHealth()).rejects.toThrow()
    expect(onSessionExpired).toHaveBeenCalled()
    expect(client.connectionState()).toBe('DISCONNECTED')
  })

  it('opens the live socket after sign in and routes pushed messages by channel', async () => {
    const states: string[] = []
    const { client } = makeClient([() => json(200, SESSION)], { onConnectionState: (s: string) => states.push(s) })
    const cells: LiveMessage[] = []
    const zones: LiveMessage[] = []
    client.subscribe('CELLS', (m) => cells.push(m))
    client.subscribe('ZONES', (m) => zones.push(m))
    expect(FakeSocket.last).toBeNull()
    await client.login({ username: 'a.rahman', password: 'sentinel' })
    const socket = FakeSocket.last as FakeSocket
    expect(socket.url).toBe('wss://gpu.example.org/ws/v1/sites/site-01/live/?token=access-1')
    socket.open()
    expect(JSON.parse(socket.sent[0])).toEqual({ type: 'subscribe', channels: ['CELLS', 'ZONES'] })
    expect(client.connectionState()).toBe('LIVE')
    socket.push({ type: 'snapshot', payload: { cells: [] } })
    socket.push({ type: 'zone.update', payload: { zoneId: 'zone-a' } })
    socket.push({ type: 'pong' })
    expect(cells.map((m) => m.type)).toEqual(['snapshot'])
    expect(zones.map((m) => m.type)).toEqual(['zone.update'])
    vi.advanceTimersByTime(4000)
    expect(client.connectionState()).toBe('DEGRADED')
    expect(states).toContain('LIVE')
  })

  it('reconnects after a drop and asks for a fresh snapshot', async () => {
    const { client } = makeClient([() => json(200, SESSION)])
    client.subscribe('CELLS', () => undefined)
    await client.login({ username: 'a.rahman', password: 'sentinel' })
    const first = FakeSocket.last as FakeSocket
    first.open()
    first.onclose?.({ code: 1006 })
    expect(client.connectionState()).toBe('DISCONNECTED')
    vi.advanceTimersByTime(1000)
    const second = FakeSocket.last as FakeSocket
    expect(second).not.toBe(first)
    second.open()
    expect(JSON.parse(second.sent[0]).channels).toEqual(['CELLS'])
  })

  it('keeps the session of the tab across a reload, and forgets it on logout', async () => {
    window.sessionStorage.clear()
    const { client } = makeClient([() => json(200, SESSION), () => json(204, undefined)])
    await client.login({ username: 'a.rahman', password: 'sentinel' })
    const again = makeClient([]).client
    expect(again.restoreSession()?.user.userId).toBe('a.rahman')
    expect((FakeSocket.last as FakeSocket).url).toContain('token=access-1')
    await client.logout()
    expect(makeClient([]).client.restoreSession()).toBeNull()
  })

  it('sets a drone source as JSON for a clip and as a multipart form for an upload', async () => {
    const { client, calls } = makeClient([
      () => json(200, SESSION),
      () => json(200, []),
      () => json(200, {}),
      () => json(200, {}),
    ])
    await client.login({ username: 's.iqbal', password: 'sentinel' })
    await client.getFootage()
    await client.setDroneSource('D-02', { clipId: 'plaza' })
    const file = new File([new Uint8Array([1, 2, 3])], 'my clip.mp4', { type: 'video/mp4' })
    await client.setDroneSource('D-02', { file, name: 'Plaza', altitudeM: 80, fovDeg: 70 })
    const [, library, clip, upload] = calls
    expect(library.url).toBe('https://gpu.example.org/api/v1/footage')
    expect(clip.url).toBe('https://gpu.example.org/api/v1/drones/D-02/source')
    expect(clip.init.method).toBe('POST')
    expect(JSON.parse(String(clip.init.body))).toEqual({ clipId: 'plaza' })
    // the browser sets the multipart boundary, so no content type may be forced
    expect((upload.init.headers as Record<string, string>)['Content-Type']).toBeUndefined()
    const form = upload.init.body as FormData
    expect(form).toBeInstanceOf(FormData)
    expect((form.get('file') as File).name).toBe('my clip.mp4')
    expect([form.get('name'), form.get('altitude_m'), form.get('fov_deg'), form.get('altitude_source')]).toEqual([
      'Plaza',
      '80',
      '70',
      'stated',
    ])
  })

  it('maps the contract methods onto the SRS paths', async () => {
    const { client, calls } = makeClient([
      () => json(200, SESSION),
      () => json(200, {}),
      () => json(200, {}),
      () => json(200, {}),
      () => json(204, undefined),
      () => json(200, {}),
    ])
    await client.login({ username: 's.iqbal', password: 'sentinel' })
    await client.assignDrone('D-02', { zoneId: 'zone-c' })
    await client.resolveSetupProposal('P-1', { decision: 'REJECT' })
    await client.saveUser({ userId: 'u1', username: 'u1', role: 'IT' })
    await client.deleteZone('site-01', 'zone-c')
    await client.getReplayFrames('site-01', { from: 'a', to: 'b' }, 5000)
    expect(calls.slice(1).map((c) => `${c.init.method} ${c.url.replace('https://gpu.example.org/api/v1', '')}`)).toEqual([
      'PATCH /drones/D-02/assignment',
      'POST /sites/site-01/setup/proposals/P-1/reject',
      'PATCH /users/u1',
      'DELETE /sites/site-01/zones/zone-c',
      'GET /sites/site-01/replay?from=a&to=b&step=5000',
    ])
  })
})

describe('resolveBackendConfig', () => {
  beforeEach(() => window.localStorage.clear())

  it('defaults to the http backend on the page origin', () => {
    expect(resolveBackendConfig({}, '')).toEqual({ kind: 'http', apiBase: '', siteId: 'site-01' })
  })

  it('takes the build time address and the mock switch', () => {
    const cfg = resolveBackendConfig({ VITE_BACKEND: 'mock', VITE_API_BASE: 'https://a.example/' }, '')
    expect(cfg).toEqual({ kind: 'mock', apiBase: 'https://a.example', siteId: 'site-01' })
  })

  it('remembers an address given with ?api= until it is cleared', () => {
    expect(resolveBackendConfig({ VITE_API_BASE: 'https://build.example' }, '?api=https://tunnel.example').apiBase).toBe(
      'https://tunnel.example',
    )
    expect(resolveBackendConfig({ VITE_API_BASE: 'https://build.example' }, '').apiBase).toBe('https://tunnel.example')
    expect(resolveBackendConfig({ VITE_API_BASE: 'https://build.example' }, '?api=').apiBase).toBe('https://build.example')
  })

  it('strips trailing slashes', () => {
    expect(normaliseBase(' https://x.example// ')).toBe('https://x.example')
  })
})

describe('HttpSentinelClient on a bad connection', () => {
  beforeEach(() => {
    FakeSocket.last = null
    vi.useFakeTimers()
  })
  afterEach(() => vi.useRealTimers())

  it('replaces a socket that has gone silent', async () => {
    const { client } = makeClient([() => json(200, SESSION)])
    await client.login({ username: 'a.rahman', password: 'sentinel' })
    const first = FakeSocket.last!
    first.open()
    vi.advanceTimersByTime(14_000)
    expect(FakeSocket.last).toBe(first)
    vi.advanceTimersByTime(2_000) // the dead timer, then the first reconnect delay
    expect(first.readyState).toBe(3)
    expect(FakeSocket.last).not.toBe(first)
  })

  it('keeps the session when it cannot be renewed because the server is unreachable', async () => {
    const onSessionExpired = vi.fn()
    const { client } = makeClient(
      [
        () => json(200, SESSION),
        () => json(401, { error: { code: 'TOKEN_EXPIRED', message: 'Expired.', requestId: 'r' } }),
        () => {
          throw new TypeError('offline')
        },
      ],
      { onSessionExpired },
    )
    await client.login({ username: 'a.rahman', password: 'sentinel' })
    const err = await client.getZones('site-01').catch((e) => e)
    expect(err.code).toBe('NETWORK')
    expect(onSessionExpired).not.toHaveBeenCalled()
  })
})
