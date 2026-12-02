import { useEffect, useMemo, useState } from 'react'
import type { Drone } from '@/domain/types'
import { getSentinelClient, useConfigStore } from '@/store'

/** The drones' identity fields that do not change tick to tick (label, zone, clip), by drone id. */
export function useFleetIdentity(): Map<string, Drone> {
  const siteId = useConfigStore((s) => s.site?.id ?? '')
  const [fleet, setFleet] = useState<Drone[]>([])
  useEffect(() => {
    if (!siteId) return
    let cancelled = false
    const load = () =>
      getSentinelClient()
        .getDrones(siteId)
        .then((list) => {
          if (!cancelled) setFleet(list)
        })
        .catch(() => {
          if (!cancelled) setFleet([])
        })
    void load()
    const timer = window.setInterval(() => void load(), 15000)
    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [siteId])
  return useMemo(() => new Map(fleet.map((d) => [d.droneId, d])), [fleet])
}
