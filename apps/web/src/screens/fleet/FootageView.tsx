import { useEffect, useState } from 'react'
import { resolveBackendConfig } from '@/http/backendConfig'

type Props = {
  clipId: string | null
  clipName: string
  estimatedPeople: number | null
}

/**
 * The real footage a drone replays, played in a loop next to the numbers the models read from it.
 * The clip comes from the backend's clip library (the same file the drone's stream reads). It is
 * fetched with the tunnel header so a free ngrok tunnel does not answer with its warning page.
 * The player is muted and has no controls that upload anything; nothing is sent back.
 */
export default function FootageView(props: Props) {
  // Keyed by the clip, so a new clip starts with a fresh loading state.
  return <Player key={props.clipId ?? 'none'} {...props} />
}

function Player({ clipId, clipName, estimatedPeople }: Props) {
  const [url, setUrl] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!clipId) return
    const controller = new AbortController()
    let objectUrl: string | null = null
    const base = resolveBackendConfig().apiBase
    fetch(`${base}/api/v1/clips/${encodeURIComponent(clipId)}/video`, {
      signal: controller.signal,
      headers: { 'ngrok-skip-browser-warning': '1' },
    })
      .then((res) => {
        if (!res.ok) throw new Error(`The server answered ${res.status}.`)
        return res.blob()
      })
      .then((blob) => {
        objectUrl = URL.createObjectURL(blob)
        setUrl(objectUrl)
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return
        setError(err instanceof Error ? err.message : 'The footage could not be loaded.')
      })
    return () => {
      controller.abort()
      if (objectUrl) URL.revokeObjectURL(objectUrl)
    }
  }, [clipId])

  return (
    <section aria-labelledby="footage-view-heading" className="lg:col-span-2">
      <h2 id="footage-view-heading" className="mb-2 text-lg font-semibold">
        Footage
      </h2>
      {!clipId ? (
        <p className="text-sm text-ink-muted">This drone has no footage assigned.</p>
      ) : error ? (
        <p role="alert" className="text-sm text-ink-muted">
          The footage could not be loaded. {error}
        </p>
      ) : !url ? (
        <p className="text-sm text-ink-muted">Loading the footage.</p>
      ) : (
        <div className="relative max-w-3xl overflow-hidden rounded border border-border bg-black">
          <video
            src={url}
            autoPlay
            loop
            muted
            playsInline
            controls
            aria-label={`Footage replayed by this drone: ${clipName}`}
            className="max-h-[28rem] w-full object-contain"
          />
          <div className="absolute top-2 left-2 rounded bg-black/70 px-2 py-1 text-xs text-white">
            {clipName}
            {estimatedPeople === null ? '' : `. Estimated people ${estimatedPeople.toLocaleString()}`}
          </div>
        </div>
      )}
      <p className="mt-2 text-xs text-ink-muted">
        This is the video the drone's models read. The video loops; the numbers beside it are the live
        readings of the same footage.
      </p>
    </section>
  )
}
