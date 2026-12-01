import { useEffect, useRef, useState } from 'react'
import { ALERT_STATUS, RISK_BAND } from '@/domain/constants'
import type { Alert } from '@/domain/types'

const MUTED_KEY = 'sentinel.muted'

function readMuted(): boolean {
  try {
    return window.localStorage.getItem(MUTED_KEY) === '1'
  } catch {
    return false
  }
}

/** Two short beeps. A browser refuses sound before the first click on the page; the sign in
 * click is that click. */
function playTone(): void {
  if (typeof AudioContext === 'undefined') return
  const audio = new AudioContext()
  for (const start of [0, 0.3]) {
    const oscillator = audio.createOscillator()
    const gain = audio.createGain()
    oscillator.frequency.value = 880
    gain.gain.value = 0.15
    oscillator.connect(gain).connect(audio.destination)
    oscillator.start(audio.currentTime + start)
    oscillator.stop(audio.currentTime + start + 0.18)
  }
  window.setTimeout(() => void audio.close(), 800)
}

function notify(alert: Alert, onView: (alertId: string) => void): void {
  if (typeof Notification === 'undefined' || Notification.permission !== 'granted' || !document.hidden) return
  try {
    const note = new Notification(`Sentinel: ${alert.band.toLowerCase()} risk`, {
      body: `Risk ${alert.score.toFixed(2)} at cell ${alert.cellId}`,
      tag: alert.alertId,
    })
    note.onclick = () => {
      window.focus()
      onView(alert.alertId)
    }
  } catch {
    // Some phone browsers allow notifications only from a service worker; the on screen
    // notice and the tone still reach the person.
  }
}

/**
 * FR5: how a new elevated or critical alert reaches someone who is not looking at it, a tone
 * and a browser notification, once per alert. The mute choice is remembered in this browser.
 */
export function useAlertSignals(alerts: Alert[], onView: (alertId: string) => void) {
  const [muted, setMutedState] = useState(readMuted)
  const seen = useRef(new Set<string>())

  useEffect(() => {
    const fresh = alerts.filter(
      (alert) =>
        !seen.current.has(alert.alertId) &&
        alert.status === ALERT_STATUS.OPEN &&
        (alert.band === RISK_BAND.ELEVATED || alert.band === RISK_BAND.CRITICAL),
    )
    if (fresh.length === 0) return
    for (const alert of fresh) {
      seen.current.add(alert.alertId)
      notify(alert, onView)
    }
    if (!muted) playTone()
  }, [alerts, muted, onView])

  const setMuted = (next: boolean) => {
    setMutedState(next)
    try {
      window.localStorage.setItem(MUTED_KEY, next ? '1' : '0')
    } catch {
      // Private mode: the choice lasts until a reload.
    }
  }

  return { muted, setMuted }
}
