import { useCallback, useEffect, useState } from 'react'
import { useSessionStore } from '@/store'

export type ThemeName = 'dark' | 'light'

const KEY_PREFIX = 'sentinel-theme:'
const LAST_USER_KEY = 'sentinel-theme-last-user'

function readStoredTheme(username: string | undefined): ThemeName {
  if (typeof window === 'undefined') return 'light'
  const stored = username ? window.localStorage.getItem(KEY_PREFIX + username) : null
  return stored === 'dark' ? 'dark' : 'light'
}

/**
 * Light is the default. A user's pick is remembered on this machine under their username, so it is
 * the same at every sign in of that user; `index.html` applies the last user's theme before the
 * first paint so the page does not flash.
 */
export function useTheme(): { theme: ThemeName; toggleTheme: () => void } {
  const username = useSessionStore((s) => s.user?.username)
  const [picked, setPicked] = useState<{ username: string | undefined; theme: ThemeName }>(() => ({
    username,
    theme: readStoredTheme(username),
  }))
  // A different user signing in on this machine gets their own stored theme (light if none).
  const theme = picked.username === username ? picked.theme : readStoredTheme(username)

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
    if (username) {
      window.localStorage.setItem(KEY_PREFIX + username, theme)
      window.localStorage.setItem(LAST_USER_KEY, username)
    }
  }, [theme, username])

  const toggleTheme = useCallback(() => {
    setPicked({ username, theme: theme === 'dark' ? 'light' : 'dark' })
  }, [username, theme])

  return { theme, toggleTheme }
}
