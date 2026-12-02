import { NavLink } from 'react-router-dom'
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
  Bell,
  type LucideIcon,
} from 'lucide-react'
import { navEntriesForRole, type NavEntry } from '@/auth/permissions'
import type { Role } from '@/domain/constants'

const ICON_BY_NAV_ID: Record<string, LucideIcon> = {
  live: Map,
  alerts: Bell,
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

function NavItem({ entry, className = '', onClick }: { entry: NavEntry; className?: string; onClick?: () => void }) {
  const Icon = ICON_BY_NAV_ID[entry.id] ?? Map
  return (
    <NavLink
      to={entry.route}
      onClick={onClick}
      className={({ isActive }) =>
        [
          'flex items-center justify-start gap-3 rounded px-3 py-2 text-sm',
          isActive ? 'bg-surface-raised font-medium text-accent' : 'text-ink-muted hover:text-ink',
          className,
        ].join(' ')
      }
    >
      <Icon className="size-4" aria-hidden="true" />
      <span>{entry.label}</span>
    </NavLink>
  )
}

/**
 * design.md 3.1: a 200px labelled rail on desktop. On a phone the same list is a drawer under the
 * top bar, opened by the menu button; a tap on the dimmed area outside it closes it. Both render
 * the same role filtered entry list, so neither can drift from the permission matrix.
 */
export default function Nav({ role, open = false, onClose }: { role: Role; open?: boolean; onClose?: () => void }) {
  const entries = navEntriesForRole(role)

  return (
    <>
      {open ? (
        <button
          type="button"
          aria-label="Close the menu"
          onClick={onClose}
          className="fixed inset-x-0 top-14 bottom-0 z-[1050] bg-black/40 md:hidden"
        />
      ) : null}
      <nav
        aria-label="Primary"
        onKeyDown={(event) => {
          if (event.key === 'Escape') onClose?.()
        }}
        className={`fixed top-14 bottom-0 left-0 z-[1100] flex w-64 flex-col gap-1 overflow-y-auto border-r border-border bg-surface-raised p-3 shadow-lg transition-transform md:static md:w-[200px] md:translate-x-0 md:shadow-none ${
          open ? 'translate-x-0' : 'max-md:-translate-x-full max-md:invisible'
        }`}
      >
        {entries.map((entry) => (
          <NavItem key={entry.id} entry={entry} onClick={onClose} />
        ))}
      </nav>
    </>
  )
}
