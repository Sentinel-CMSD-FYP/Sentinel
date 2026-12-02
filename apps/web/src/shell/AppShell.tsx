import { useCallback, useState } from 'react'
import { Navigate, Outlet, useNavigate } from 'react-router-dom'
import Nav from './Nav'
import TopBar from './TopBar'
import { getSentinelClient, useAlerts, useCurrentRole, useSessionStore } from '@/store'
import AlertToast from '@/dialogs/AlertToast'
import InstallApp from '@/dialogs/InstallApp'
import NotificationPermission from '@/dialogs/NotificationPermission'
import SessionExpired from '@/dialogs/SessionExpired'
import ActionError from '@/components/ActionError'
import { canInstall, installApp } from './installPrompt'
import { useAlertSignals } from './useAlertSignals'

/**
 * design.md 3.1. The nav is the left rail on desktop and a drawer opened from the top bar on a
 * phone (single 768px breakpoint), from one component.
 *
 * Wraps every authenticated route. Reads the role itself from the one
 * session object rather than taking it as a prop, so no route has to
 * thread it through.
 */
export default function AppShell() {
  const role = useCurrentRole()
  const status = useSessionStore((s) => s.status)
  const logout = useSessionStore((s) => s.logout)
  const alerts = useAlerts()
  const navigate = useNavigate()

  const [notificationsOpen, setNotificationsOpen] = useState(false)
  const [installOpen, setInstallOpen] = useState(false)
  const [menuOpen, setMenuOpen] = useState(false)
  const viewAlert = useCallback((alertId: string) => void navigate(`/live/alerts/${alertId}`), [navigate])
  const { muted, setMuted } = useAlertSignals(alerts, viewAlert)

  if (!role) {
    return <Navigate to="/login" replace />
  }

  return (
    <div className="flex h-dvh flex-row bg-surface text-ink">
      <Nav role={role} open={menuOpen} onClose={() => setMenuOpen(false)} />
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <TopBar
          menuOpen={menuOpen}
          onToggleMenu={() => setMenuOpen((v) => !v)}
          onOpenNotifications={() => setNotificationsOpen(true)}
          onOpenInstall={() => setInstallOpen(true)}
        />
        <main className="min-h-0 flex-1 overflow-auto">
          <Outlet />
        </main>
      </div>

      {/* D05 sits at the shell so an alert reaches a coordinator on
          whatever screen they happen to be on, not only the live map. */}
      <AlertToast
        alerts={alerts}
        onView={viewAlert}
        onAcknowledge={(alertId) => void getSentinelClient().acknowledgeAlert(alertId)}
      />

      <NotificationPermission
        open={notificationsOpen}
        muted={muted}
        onMutedChange={setMuted}
        onClose={() => setNotificationsOpen(false)}
      />

      <InstallApp
        open={installOpen}
        canInstall={canInstall()}
        onInstall={() => {
          setInstallOpen(false)
          void installApp()
        }}
        onDismiss={() => setInstallOpen(false)}
      />

      <ActionError />

      {/* D12. Not dismissable: everything behind it is stale by
          definition, so the only way out is signing in again. */}
      <SessionExpired
        open={status === 'error'}
        onSignInAgain={() => {
          logout()
          navigate('/login', { replace: true })
        }}
      />
    </div>
  )
}
