import { useEffect, useState } from 'react'
import { AlertTriangle, X } from 'lucide-react'

function serverMessage(reason: unknown): string | null {
  const error = reason as { status?: unknown; message?: unknown } | null
  return typeof error?.status === 'number' && typeof error.message === 'string' ? error.message : null
}

/**
 * The last line of defence for a button that talks to the server: an action
 * nobody else handled must not fail silently. Shows the server's own plain
 * message, which says what to do, until the person closes it.
 */
export default function ActionError() {
  const [message, setMessage] = useState<string | null>(null)

  useEffect(() => {
    const onRejection = (event: PromiseRejectionEvent) => {
      const text = serverMessage(event.reason)
      if (text === null) return
      event.preventDefault()
      setMessage(text)
    }
    window.addEventListener('unhandledrejection', onRejection)
    return () => window.removeEventListener('unhandledrejection', onRejection)
  }, [])

  if (message === null) return null

  return (
    <div
      role="alert"
      className="fixed right-4 bottom-20 left-4 z-[1100] flex items-start gap-2 rounded border border-risk-critical bg-surface-raised p-3 text-sm shadow-lg md:bottom-4 md:left-auto md:w-96"
    >
      <AlertTriangle className="mt-0.5 size-4 shrink-0 text-risk-critical" aria-hidden="true" />
      <p className="min-w-0 flex-1">
        <span className="font-medium">That did not work. </span>
        {message}
      </p>
      <button
        type="button"
        onClick={() => setMessage(null)}
        aria-label="Close this message"
        className="-m-1 rounded p-1 text-ink-muted hover:text-ink focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent"
      >
        <X className="size-4" aria-hidden="true" />
      </button>
    </div>
  )
}
