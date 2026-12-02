import type { Drone, FootageClip } from '@/domain/types'

/** What the stream supervisor reports for the drone's source, in words. */
export function sourceStatusLabel(source: Drone['source']): { text: string; failed: boolean } {
  if (!source || !source.state) return { text: 'No status yet', failed: false }
  if (source.state === 'failed') {
    return { text: `Failed: ${source.error ?? 'no reason given'}`, failed: true }
  }
  if (source.state === 'running') return { text: 'Running', failed: false }
  return { text: source.stage ? `Starting (${source.stage})` : 'Starting', failed: false }
}

export function cameraLabel(clip: FootageClip | undefined): string {
  if (!clip) return 'Camera unknown'
  const camera = clip.camera
  const measured = (camera?.scale_fits?.length ?? 0) > 0
  const stated = camera?.altitude_m !== undefined && camera.altitude_source !== 'assumed'
  if (camera && stated) {
    const how = camera.altitude_source === 'stated' ? 'stated' : 'assumed'
    return `Camera ${how}: ${camera.altitude_m} m, ${camera.hfov_deg} degrees`
  }
  if (measured) return 'Ground scale measured from the people and vehicles in the video'
  if (!camera || camera.altitude_m === undefined) {
    return 'No camera stated: the drone keeps its current camera, which is assumed'
  }
  return `Camera assumed: ${camera.altitude_m} m, ${camera.hfov_deg} degrees`
}

/** The four real drone videos and the drones that replay them in the preset. */
export const REAL_FOOTAGE_PRESET: readonly { droneId: string; clipId: string }[] = [
  { droneId: 'D-01', clipId: 'real01' },
  { droneId: 'D-02', clipId: 'real02' },
  { droneId: 'D-03', clipId: 'real03' },
  { droneId: 'D-04', clipId: 'real04' },
]

/** The preset pairs whose drone exists and whose clip is in the library, in preset order. */
export function presetPlan(
  droneIds: readonly string[],
  library: readonly FootageClip[],
): { droneId: string; clipId: string }[] {
  const clips = new Set(library.map((c) => c.clipId))
  const drones = new Set(droneIds)
  return REAL_FOOTAGE_PRESET.filter((p) => drones.has(p.droneId) && clips.has(p.clipId))
}

/**
 * One line for a clip. When another clip of the library has the same name (several recordings of
 * a live source do), the clip id is added so two entries are never indistinguishable.
 */
export function describeClip(clip: FootageClip, library: readonly FootageClip[] = []): string {
  const length = clip.durationS === null ? '' : `, ${clip.durationS} s`
  const twin = library.some((other) => other.clipId !== clip.clipId && other.name === clip.name)
  return `${clip.name}${twin ? `, ${clip.clipId}` : ''} (${clip.frameSize[0]} x ${clip.frameSize[1]}${length})`
}
