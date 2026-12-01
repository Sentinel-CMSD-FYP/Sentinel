/** The browser offers installation once, early, through `beforeinstallprompt`; it is kept
 * here so the "Install Sentinel" menu item can use it later. */
interface InstallPromptEvent extends Event {
  prompt: () => Promise<unknown>
}

let offered: InstallPromptEvent | null = null

if (typeof window !== 'undefined') {
  window.addEventListener('beforeinstallprompt', (event) => {
    event.preventDefault()
    offered = event as InstallPromptEvent
  })
}

export function canInstall(): boolean {
  return offered !== null
}

export async function installApp(): Promise<void> {
  const event = offered
  offered = null // a prompt can be used once
  await event?.prompt()
}
