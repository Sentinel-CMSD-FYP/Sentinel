import { useState } from 'react'
import { Bell, Download, Menu, Moon, Sun, LogOut, User as UserIcon } from 'lucide-react'
import { useSessionStore } from '@/store'
import { useClock } from '@/hooks/useClock'
import { useTheme } from '@/hooks/useTheme'

/** Top bar, present on every screen: the menu button on a phone, the name, the site clock, the theme and the user menu. */
export interface TopBarProps {
  onOpenNotifications?: () => void
  onOpenInstall?: () => void
  menuOpen?: boolean
  onToggleMenu?: () => void
}

export default function TopBar({ onOpenNotifications, onOpenInstall, menuOpen = false, onToggleMenu }: TopBarProps) {
  const clock = useClock()
  const { theme, toggleTheme } = useTheme()
  const user = useSessionStore((s) => s.user)
  const logout = useSessionStore((s) => s.logout)
  const [userMenuOpen, setUserMenuOpen] = useState(false)

  return (
    <header className="flex h-14 shrink-0 items-center justify-between gap-2 border-b border-border bg-surface-raised px-3 md:px-4">
      <div className="flex min-w-0 items-center gap-3">
        <button
          type="button"
          onClick={onToggleMenu}
          aria-label="Menu"
          aria-expanded={menuOpen}
          className="rounded border border-border p-1.5 hover:bg-surface focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent md:hidden"
        >
          <Menu className="size-4" aria-hidden="true" />
        </button>
        <span className="truncate text-base font-semibold">Sentinel</span>
      </div>

      <div className="flex shrink-0 items-center gap-2 md:gap-4">
        <span className="hidden text-xs text-ink-muted md:inline" suppressHydrationWarning>
          {clock.toLocaleTimeString()}
        </span>

        <button
          type="button"
          onClick={toggleTheme}
          aria-label={theme === 'dark' ? 'Switch to the light theme' : 'Switch to the dark theme'}
          title={theme === 'dark' ? 'Light theme' : 'Dark theme'}
          className="rounded border border-border p-1.5 hover:bg-surface focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent"
        >
          {theme === 'dark' ? (
            <Sun className="size-4" aria-hidden="true" />
          ) : (
            <Moon className="size-4" aria-hidden="true" />
          )}
        </button>

        <div className="relative">
          <button
            type="button"
            onClick={() => setUserMenuOpen((open) => !open)}
            aria-haspopup="menu"
            aria-expanded={userMenuOpen}
            className="flex items-center gap-2 rounded border border-border px-2 py-1 text-xs"
          >
            <UserIcon className="size-4" aria-hidden="true" />
            <span className="sr-only md:not-sr-only">{user?.username ?? 'Guest'}</span>
          </button>

          {userMenuOpen && (
            <div
              role="menu"
              className="absolute right-0 z-10 mt-1 w-44 rounded border border-border bg-surface-raised p-1 shadow-lg"
            >
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setUserMenuOpen(false)
                  onOpenNotifications?.()
                }}
                className="flex w-full items-center gap-2 rounded px-2 py-1.5 text-left text-sm hover:bg-surface"
              >
                <Bell className="size-4" aria-hidden="true" />
                Alert notifications
              </button>
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setUserMenuOpen(false)
                  onOpenInstall?.()
                }}
                className="flex w-full items-center gap-2 rounded px-2 py-1.5 text-left text-sm hover:bg-surface"
              >
                <Download className="size-4" aria-hidden="true" />
                Install Sentinel
              </button>
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setUserMenuOpen(false)
                  logout()
                }}
                className="flex w-full items-center gap-2 rounded px-2 py-1.5 text-left text-sm hover:bg-surface"
              >
                <LogOut className="size-4" aria-hidden="true" />
                Sign out
              </button>
            </div>
          )}
        </div>
      </div>
    </header>
  )
}
