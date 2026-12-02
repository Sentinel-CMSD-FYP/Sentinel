import { useCallback, useEffect, useRef, useState } from 'react'
import type { Drone, FootageClip } from '@/domain/types'
import { getSentinelClient, useConfigStore } from '@/store'
import { cameraLabel, describeClip, sourceStatusLabel } from './footageLabels'

const POLL_MS = 3000

/**
 * The video a drone replays. It sets the source of one drone, from the footage library on the GPU
 * machine or from an uploaded video; the backend restarts that drone's stream, so density, flow
 * and risk come from the new footage. Only roles that may assign a drone see it.
 */
export default function FootageSource({ droneId }: { droneId: string }) {
  const siteId = useConfigStore((s) => s.site?.id ?? '')
  const [library, setLibrary] = useState<FootageClip[]>([])
  const [libraryError, setLibraryError] = useState<string | null>(null)
  const [drone, setDrone] = useState<Drone | null>(null)
  const [chosen, setChosen] = useState('')
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [done, setDone] = useState<string | null>(null)
  const [file, setFile] = useState<File | null>(null)
  const [name, setName] = useState('')
  const [altitude, setAltitude] = useState('')
  const [fov, setFov] = useState('')
  const fileInput = useRef<HTMLInputElement>(null)

  const loadLibrary = useCallback(
    () =>
      getSentinelClient()
        .getFootage()
        .then((list) => {
          setLibrary(list)
          setLibraryError(null)
        })
        .catch(() => setLibraryError('The footage library could not be read.')),
    [],
  )

  useEffect(() => {
    let cancelled = false
    getSentinelClient()
      .getFootage()
      .then((list) => {
        if (!cancelled) setLibrary(list)
      })
      .catch(() => {
        if (!cancelled) setLibraryError('The footage library could not be read.')
      })
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    if (!siteId) return
    let cancelled = false
    const refresh = () =>
      getSentinelClient()
        .getDrones(siteId)
        .then((list) => {
          if (cancelled) return
          const found = list.find((d) => d.droneId === droneId) ?? null
          setDrone(found)
          // the stream is up: the "starting its stream" line would now be stale
          if (found?.source?.state === 'running') setDone(null)
        })
        // The next poll tries again; the status line keeps its last value.
        .catch(() => undefined)
    void refresh()
    const id = window.setInterval(() => void refresh(), POLL_MS)
    return () => {
      cancelled = true
      window.clearInterval(id)
    }
  }, [siteId, droneId])

  const current = library.find((c) => c.clipId === drone?.sourceClipId)
  const status = sourceStatusLabel(drone?.source)
  const cameraGiven = altitude.trim() !== '' || fov.trim() !== ''
  const cameraComplete = altitude.trim() !== '' && fov.trim() !== ''
  const cameraValid = !cameraGiven || (cameraComplete && Number(altitude) > 0 && Number(fov) > 0 && Number(fov) < 180)

  const run = async (label: string, action: () => Promise<Drone>) => {
    setBusy(label)
    setError(null)
    setDone(null)
    try {
      const updated = await action()
      setDrone(updated)
      setDone('The drone is starting its stream on the new footage.')
      await loadLibrary()
      return true
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The source could not be changed.')
      return false
    } finally {
      setBusy(null)
    }
  }

  const applyChosen = () => run('use', () => getSentinelClient().setDroneSource(droneId, { clipId: chosen }))
  const reset = () => run('reset', () => getSentinelClient().setDroneSource(droneId, { reset: true }))
  const upload = async () => {
    if (!file) return
    const ok = await run('upload', () =>
      getSentinelClient().setDroneSource(droneId, {
        file,
        name: name.trim() || undefined,
        altitudeM: cameraComplete ? Number(altitude) : undefined,
        fovDeg: cameraComplete ? Number(fov) : undefined,
      }),
    )
    if (ok) {
      setFile(null)
      setName('')
      if (fileInput.current) fileInput.current.value = ''
    }
  }

  const button =
    'rounded border border-border px-2 py-1 text-xs hover:bg-surface-sunken disabled:opacity-50 focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent'
  const field = 'mt-0.5 w-full rounded border border-border bg-surface px-2 py-1 text-sm'

  return (
    <section aria-labelledby="footage-heading" className="rounded border border-border p-3">
      <h2 id="footage-heading" className="mb-2 text-lg font-semibold">
        Footage source
      </h2>
      <dl>
        <div className="flex justify-between gap-3 border-b border-border py-1.5">
          <dt className="text-xs text-ink-muted">Replaying</dt>
          <dd className="text-right text-xs">{current ? current.name : (drone?.sourceClipId ?? 'Unknown')}</dd>
        </div>
        <div className="flex justify-between gap-3 border-b border-border py-1.5">
          <dt className="text-xs text-ink-muted">Stream</dt>
          <dd role="status" className={`text-right text-xs ${status.failed ? 'text-risk-critical' : ''}`}>
            {status.text}
          </dd>
        </div>
        <div className="flex justify-between gap-3 py-1.5">
          <dt className="text-xs text-ink-muted">Camera</dt>
          <dd className="text-right text-xs">{cameraLabel(current)}</dd>
        </div>
      </dl>

      <div className="mt-3">
        <label htmlFor="footage-library" className="mb-1 block text-sm font-medium">
          Footage library
        </label>
        <div className="flex gap-2">
          <select
            id="footage-library"
            value={chosen}
            onChange={(event) => setChosen(event.target.value)}
            className="min-w-0 flex-1 rounded border border-border bg-surface px-2 py-1 text-sm outline-none focus:border-accent"
          >
            <option value="">{library.length === 0 ? 'The library is empty' : 'Choose footage'}</option>
            {library.map((clip) => (
              <option key={clip.clipId} value={clip.clipId}>
                {describeClip(clip, library)}
              </option>
            ))}
          </select>
          <button type="button" className={button} disabled={!chosen || busy !== null} onClick={() => void applyChosen()}>
            {busy === 'use' ? 'Starting...' : 'Use this footage'}
          </button>
        </div>
        {libraryError ? (
          <p role="alert" className="mt-1 text-xs text-risk-critical">
            {libraryError}
          </p>
        ) : null}
      </div>

      <div className="mt-3 border-t border-border pt-3">
        <label htmlFor="footage-file" className="mb-1 block text-sm font-medium">
          Upload a video
        </label>
        <input
          id="footage-file"
          ref={fileInput}
          type="file"
          accept="video/*,.mp4,.mov,.mkv,.avi,.webm,.m4v"
          onChange={(event) => setFile(event.target.files?.[0] ?? null)}
          className="block w-full text-xs"
        />
        <div className="mt-2 grid grid-cols-3 gap-2">
          <label className="text-xs">
            Name
            <input value={name} onChange={(e) => setName(e.target.value)} placeholder="Optional" className={field} />
          </label>
          <label className="text-xs">
            Altitude (m)
            <input
              value={altitude}
              onChange={(e) => setAltitude(e.target.value)}
              inputMode="decimal"
              placeholder="Optional"
              className={field}
            />
          </label>
          <label className="text-xs">
            Field of view (degrees)
            <input
              value={fov}
              onChange={(e) => setFov(e.target.value)}
              inputMode="decimal"
              placeholder="Optional"
              className={field}
            />
          </label>
        </div>
        <p className="mt-1 text-xs text-ink-muted">
          Give both camera fields or neither. Without them the camera stays assumed. A video is limited in size and to
          ten minutes, and it loops. The upload is logged in the audit log.
        </p>
        {!cameraValid ? (
          <p role="alert" className="mt-1 text-xs text-risk-critical">
            Give the altitude and the horizontal field of view together, as positive numbers (field of view under 180).
          </p>
        ) : null}
        <button
          type="button"
          className={`${button} mt-2`}
          disabled={!file || !cameraValid || busy !== null}
          onClick={() => void upload()}
        >
          {busy === 'upload' ? 'Uploading and converting...' : 'Upload and use'}
        </button>
      </div>

      <div className="mt-3 flex items-center justify-between gap-2 border-t border-border pt-3">
        <p className="text-xs text-ink-muted">Reset stops this drone's footage. The drone then has no video and no zone.</p>
        <button type="button" className={button} disabled={busy !== null} onClick={() => void reset()}>
          {busy === 'reset' ? 'Resetting...' : 'Reset to no footage'}
        </button>
      </div>

      {error ? (
        <p role="alert" className="mt-2 text-xs text-risk-critical">
          {error}
        </p>
      ) : null}
      {done && !error ? <p className="mt-2 text-xs text-ink-muted">{done}</p> : null}
    </section>
  )
}
