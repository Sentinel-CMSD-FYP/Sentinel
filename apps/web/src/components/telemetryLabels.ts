/**
 * Drone telemetry the backend may not have. Replayed footage (DroneCrowd) carries no flight
 * log, so battery and registration come back as null; the UI says so instead of showing a
 * number nobody measured.
 */
export const NO_TELEMETRY = 'No telemetry'

export function batteryLabel(batteryPct: number | null): string {
  return batteryPct === null ? NO_TELEMETRY : `${batteryPct}%`
}
