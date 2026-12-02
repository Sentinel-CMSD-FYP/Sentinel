import { type ReactNode } from 'react'
import type { LatLngBoundsLiteral } from 'leaflet'
import { MapContainer } from 'react-leaflet'
import 'leaflet/dist/leaflet.css'
import { siteBounds, type GroundExtentM } from './siteGrid'

export interface SiteMapProps {
  groundExtentM: GroundExtentM
  /** The layer set, `CellLayer`, drone markers, the zone overlay, a route
   * overlay, passed as children so `S02`, replay (`S10`), setup (`S11`,
   * `S12`) and per-drone (`S07`) views each choose their own layers over
   * the same map without forking it (design.md C01). */
  children?: ReactNode
  className?: string
  /** Opens the map framed on a smaller area than the whole site, for
   * surfaces about one place rather than the environment as a whole:
   * `S04` crops to the alerting cell and its neighbourhood, `S07` to a
   * drone's footprint. Panning out to the rest of the site still works. */
  focusBounds?: LatLngBoundsLiteral
}

/**
 * design.md C01. The ground the system reasons about: the cell grid and every other layer drawn in
 * a local metre frame, on a plain background.
 *
 * Replayed footage has no position on Earth, so no satellite imagery or place name is drawn
 * (decision 0036). Leaflet still projects the grid, so cell, zone and drone layers keep one
 * shared mapping through `siteGrid`.
 */
export default function SiteMap({ groundExtentM, children, className, focusBounds }: SiteMapProps) {
  const bounds = siteBounds(groundExtentM)

  return (
    <div className={className ?? 'size-full'}>
      <MapContainer
        bounds={focusBounds ?? bounds}
        maxBounds={bounds}
        maxBoundsViscosity={0.5}
        minZoom={15}
        maxZoom={22}
        zoomSnap={0.25}
        attributionControl={false}
        className="size-full bg-surface-sunken"
      >
        {children}
      </MapContainer>
    </div>
  )
}
