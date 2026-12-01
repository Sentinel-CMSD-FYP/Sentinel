import { useState } from 'react'
import { NavLink, useLocation } from 'react-router-dom'
import {
  Map,
  LineChart,
  Plane,
  History,
  Lightbulb,
  BarChart3,
  PlayCircle,
  Settings,
  Users,
  ScrollText,
  HeartPulse,
  ShieldCheck,
  Ellipsis,
  type LucideIcon,
} from 'lucide-react'
import { navEntriesForRole, type NavEntry } from '@/auth/permissions'
import type { Role } from '@/domain/constants'

const ICON_BY_NAV_ID: Record<string, LucideIcon> = {
  live: Map,
  timeline: LineChart,
  fleet: Plane,
  history: History,
  suggestions: Lightbulb,
  analytics: BarChart3,
  replay: PlayCircle,
  config: Settings,
  accounts: Users,
  audit: ScrollText,
  health: HeartPulse,
  roles: ShieldCheck,
}

/** The mobile bar holds five slots. A role with more screens gets four and a "More" slot. */
const MOBILE_SLOTS = 5

function NavItem({ entry, className = '', onClick }: { entry: NavEntry; className?: string; onClick?: () => void }) {
  const Icon = ICON_BY_NAV_ID[entry.id] ?? Map
  return (
    <NavLink
      to={entry.route}
      onClick={onClick}
      className={({ isActive }) =>
        [
          'flex flex-col items-center gap-1 rounded px-2 py-1.5 text-xs',
          'md:flex-row md:justify-start md:gap-3 md:px-3 md:py-2 md:text-sm',
          isActive ? 'bg-surface-raised font-medium text-accent' : 'text-ink-muted hover:text-ink',
          className,
        ].join(' ')
      }
    >
      <Icon className="size-5 md:size-4" aria-hidden="true" />
      <span>{entry.label}</span>
    </NavLink>
  )
}

/**
 * design.md 3.1: a 200px labelled rail on desktop, a bottom bar within
 * thumb reach on mobile, adapting at the single 768px breakpoint
 * (Tailwind's default `md:`). Both render the same role-filtered entry
 * list, so neither can drift from the permission matrix. Screens that do
 * not fit the mobile bar open from its "More" slot, so every screen the
 * role may reach is reachable on a phone.
 */
export default function Nav({ role }: { role: Role }) {
  const entries = navEntriesForRole(role)
  const [moreOpen, setMoreOpen] = useState(false)
  const { pathname } = useLocation()
  const shown = entries.length > MOBILE_SLOTS ? MOBILE_SLOTS - 1 : entries.length
  const rest = entries.slice(shown)
  const restActive = rest.some((entry) => pathname.startsWith(entry.route))

  return (
    <nav
      aria-label="Primary"
      onKeyDown={(event) => {
        if (event.key === 'Escape') setMoreOpen(false)
      }}
      className="relative flex shrink-0 justify-around border-t border-border bg-surface-raised p-1 md:w-[200px] md:flex-col md:justify-start md:gap-1 md:overflow-y-auto md:border-t-0 md:border-r md:p-3"
    >
      {entries.map((entry, index) => (
        <NavItem
          key={entry.id}
          entry={entry}
          className={index < shown ? '' : 'max-md:hidden'}
          onClick={() => setMoreOpen(false)}
        />
      ))}
      {rest.length > 0 ? (
        <button
          type="button"
          onClick={() => setMoreOpen((open) => !open)}
          aria-expanded={moreOpen}
          className={`flex flex-col items-center gap-1 rounded px-2 py-1.5 text-xs md:hidden ${
            restActive || moreOpen ? 'font-medium text-accent' : 'text-ink-muted'
          }`}
        >
          <Ellipsis className="size-5" aria-hidden="true" />
          <span>More</span>
        </button>
      ) : null}
      {moreOpen && rest.length > 0 ? (
        <div className="absolute right-0 bottom-full left-0 z-[1000] grid grid-cols-4 gap-1 border-t border-border bg-surface-raised p-2 shadow-lg md:hidden">
          {rest.map((entry) => (
            <NavItem key={entry.id} entry={entry} onClick={() => setMoreOpen(false)} />
          ))}
        </div>
      ) : null}
    </nav>
  )
}
