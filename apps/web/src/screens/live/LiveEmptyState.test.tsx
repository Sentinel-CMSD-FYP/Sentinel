import { afterEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import LiveEmptyState from './LiveEmptyState'
import { resetSentinelClientForTests, setSentinelClient } from '@/store'
import type { SentinelClient } from '@/client/SentinelClient'
import type { Drone, FootageClip } from '@/domain/types'

function clip(clipId: string, sample: boolean): FootageClip {
  return { clipId, name: clipId, fps: 25, frameSize: [1920, 1080], frames: 250, durationS: 10, camera: null, sample }
}

function setup(canAssign: boolean, library: FootageClip[]) {
  const setDroneSource = vi.fn(async (droneId: string) => ({ droneId }) as Drone)
  setSentinelClient({ getFootage: vi.fn(async () => library), setDroneSource } as unknown as SentinelClient)
  render(
    <MemoryRouter>
      <LiveEmptyState canAssign={canAssign} droneId="D-01" />
    </MemoryRouter>,
  )
  return setDroneSource
}

afterEach(() => resetSentinelClientForTests())

describe('LiveEmptyState', () => {
  it('says what to do and offers the import page and the sample videos', async () => {
    const setDroneSource = setup(true, [clip('real01', true), clip('upload_x', false), clip('real02', true)])
    expect(screen.getByText(/Please import a video to run Sentinel over it, or select one of the four sample videos/)).toBeTruthy()
    expect(screen.getByRole('link', { name: 'Import a video' }).getAttribute('href')).toBe('/fleet/D-01')
    const run = await screen.findByRole('button', { name: 'Run real01' })
    expect(screen.queryByRole('button', { name: 'Run upload_x' })).toBeNull()
    fireEvent.click(run)
    await waitFor(() => expect(setDroneSource).toHaveBeenCalledWith('D-01', { clipId: 'real01' }))
  })

  it('tells a role that cannot start footage who can, and offers no action', () => {
    setup(false, [])
    expect(screen.getByText(/Ask an administrator or a drone operator/)).toBeTruthy()
    expect(screen.queryByRole('button')).toBeNull()
  })

  it('says so when the sample videos are not on the machine', async () => {
    setup(true, [])
    expect(await screen.findByText(/sample videos are not in the footage library/)).toBeTruthy()
  })
})
