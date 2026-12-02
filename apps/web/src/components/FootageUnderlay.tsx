import { useEffect } from 'react'
import L from 'leaflet'
import { useMap } from 'react-leaflet'
import type { LatLngBoundsLiteral } from 'leaflet'
import { getSentinelClient } from '@/store'

const PANE = 'footagePane'

/** One object URL per clip for the whole session, so every map that shows the clip shares one download. */
const urlByClip = new Map<string, Promise<string>>()

function footageUrl(clipId: string): Promise<string> {
  let url = urlByClip.get(clipId)
  if (!url) {
    url = getSentinelClient()
      .getFootageVideo(clipId)
      .then((blob) => URL.createObjectURL(blob))
    url.catch(() => urlByClip.delete(clipId))
    urlByClip.set(clipId, url)
  }
  return url
}

export interface FootageUnderlayProps {
  clipId: string | null
  /** The ground the footage covers, which is the drone's footprint. */
  bounds: LatLngBoundsLiteral | undefined
}

/**
 * The real footage of a drone, drawn on the map under the cell layer, stretched over the footprint
 * the frame covers. The preview loops muted; the cells above it are the live readings of the same
 * footage, so the overlay sits on the video it was measured from. Must be a child of `SiteMap`.
 */
export default function FootageUnderlay({ clipId, bounds }: FootageUnderlayProps) {
  const map = useMap()
  const key = bounds ? JSON.stringify(bounds) : ''

  useEffect(() => {
    if (!clipId || !bounds) return
    let cancelled = false
    let layer: L.VideoOverlay | null = null
    if (!map.getPane(PANE)) {
      const pane = map.createPane(PANE)
      pane.style.zIndex = '350'
    }
    footageUrl(clipId)
      .then((url) => {
        if (cancelled) return
        layer = L.videoOverlay(url, bounds, { autoplay: true, loop: true, muted: true, playsInline: true, pane: PANE, interactive: false })
        layer.addTo(map)
        const video = layer.getElement()
        if (video) void video.play().catch(() => undefined)
      })
      .catch(() => undefined)
    return () => {
      cancelled = true
      layer?.remove()
    }
    // bounds is compared by value through key.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, clipId, key])

  return null
}
