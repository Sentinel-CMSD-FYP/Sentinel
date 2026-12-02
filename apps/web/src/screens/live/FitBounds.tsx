import { useEffect } from 'react'
import type { LatLngBoundsLiteral } from 'leaflet'
import { useMap } from 'react-leaflet'

/** Frames the map on `bounds` whenever they change (the ground the running footage covers). */
export default function FitBounds({ bounds }: { bounds: LatLngBoundsLiteral | null }) {
  const map = useMap()
  useEffect(() => {
    if (!bounds) return
    map.invalidateSize()
    map.fitBounds(bounds, { animate: false, maxZoom: 19 })
  }, [map, bounds])
  return null
}
