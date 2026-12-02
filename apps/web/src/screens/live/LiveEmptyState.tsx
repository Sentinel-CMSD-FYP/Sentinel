import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import type { FootageClip } from '@/domain/types'
import { getSentinelClient } from '@/store'

export interface LiveEmptyStateProps {
  /** Whether this role may give a drone footage (administrator and drone operator). */
  canAssign: boolean
  /** The drone that takes the footage: the first one without any. */
  droneId: string | null
}

/**
 * Phase 7 (decision 0036): until a video runs, the Live map shows nothing but this card. No venue,
 * zones, grid, imagery or alerts exist before footage, so there is nothing else to draw. The
 * card offers the two ways to start: import a video, or run one of the four sample videos.
 */
export default function LiveEmptyState({ canAssign, droneId }: LiveEmptyStateProps) {
  const [samples, setSamples] = useState<FootageClip[] | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!canAssign) return
    let cancelled = false
    getSentinelClient()
      .getFootage()
      .then((list) => {
        if (!cancelled) setSamples(list.filter((c) => c.sample))
      })
      .catch(() => {
        if (!cancelled) setSamples([])
      })
    return () => {
      cancelled = true
    }
  }, [canAssign])

  const run = async (clip: FootageClip) => {
    if (!droneId) return
    setBusy(clip.clipId)
    setError(null)
    try {
      await getSentinelClient().setDroneSource(droneId, { clipId: clip.clipId })
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The video could not be started.')
    } finally {
      setBusy(null)
    }
  }

  const button =
    'rounded border border-border px-3 py-1.5 text-sm hover:bg-surface-sunken disabled:opacity-50 focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent'

  return (
    <div className="absolute inset-0 z-[500] flex items-center justify-center bg-surface-sunken p-4">
      <section
        aria-labelledby="live-empty-heading"
        className="w-full max-w-md rounded border border-border bg-surface-raised p-5 text-center"
      >
        <h2 id="live-empty-heading" className="text-base font-semibold">
          No footage is running
        </h2>
        <p className="mt-2 text-sm text-ink-muted">
          Please import a video to run Sentinel over it, or select one of the four sample videos to see how Sentinel
          runs.
        </p>
        {canAssign ? (
          <>
            <div className="mt-4 flex justify-center">
              <Link to={droneId ? `/fleet/${droneId}` : '/fleet'} className={button}>
                Import a video
              </Link>
            </div>
            <div className="mt-3 flex flex-wrap justify-center gap-2" aria-label="Sample videos">
              {(samples ?? []).map((clip) => (
                <button
                  key={clip.clipId}
                  type="button"
                  className={button}
                  disabled={busy !== null || !droneId}
                  onClick={() => void run(clip)}
                >
                  {busy === clip.clipId ? `Starting ${clip.name}` : `Run ${clip.name}`}
                </button>
              ))}
            </div>
            {samples !== null && samples.length === 0 ? (
              <p className="mt-2 text-xs text-ink-muted">The sample videos are not in the footage library on this machine.</p>
            ) : null}
            {error ? (
              <p role="alert" className="mt-2 text-xs text-risk-critical">
                {error}
              </p>
            ) : null}
          </>
        ) : (
          <p className="mt-3 text-xs text-ink-muted">
            Your role cannot start footage. Ask an administrator or a drone operator to import a video or run a sample.
          </p>
        )}
      </section>
    </div>
  )
}
