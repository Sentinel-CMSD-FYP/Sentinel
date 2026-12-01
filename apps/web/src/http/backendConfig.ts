/**
 * Where the backend is, decided once at start up.
 *
 * `VITE_BACKEND` picks the implementation: `http` (the Django backend, the default) or `mock`
 * (the self contained proposal defence demo). `VITE_API_BASE` is the backend origin, for
 * example `https://sentinel.example.ngrok.app`; empty means the page's own origin, which is
 * what the Vite dev server proxy gives locally.
 *
 * The tunnel address of a GPU PC can change, so it can also be set at run time without a
 * rebuild: open the site once with `?api=https://new.address` and it is remembered in this
 * browser (`?api=` with nothing after it forgets it again).
 */

const STORAGE_KEY = 'sentinel.apiBase'

export type BackendKind = 'http' | 'mock'

export interface BackendConfig {
  kind: BackendKind
  apiBase: string
  siteId: string
}

function readStored(): string | null {
  try {
    return window.localStorage.getItem(STORAGE_KEY)
  } catch {
    return null
  }
}

function writeStored(value: string | null): void {
  try {
    if (value) window.localStorage.setItem(STORAGE_KEY, value)
    else window.localStorage.removeItem(STORAGE_KEY)
  } catch {
    // Private windows may refuse storage; the build time value still applies.
  }
}

export function normaliseBase(value: string): string {
  return value.trim().replace(/\/+$/, '')
}

export function resolveBackendConfig(
  env: Record<string, string | undefined> = import.meta.env,
  search: string = typeof window === 'undefined' ? '' : window.location.search,
): BackendConfig {
  const kind: BackendKind = env.VITE_BACKEND === 'mock' ? 'mock' : 'http'
  const params = new URLSearchParams(search)
  if (params.has('api')) {
    const fromQuery = normaliseBase(params.get('api') ?? '')
    writeStored(fromQuery || null)
  }
  const apiBase = normaliseBase(readStored() ?? env.VITE_API_BASE ?? '')
  return { kind, apiBase, siteId: env.VITE_SITE_ID || 'site-01' }
}
