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
  if (!clip.camera) return 'No camera stated: the drone keeps its current camera, which is assumed'
  const how = clip.camera.altitude_source === 'stated' ? 'stated' : 'assumed'
  return `Camera ${how}: ${clip.camera.altitude_m} m, ${clip.camera.hfov_deg} degrees`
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
