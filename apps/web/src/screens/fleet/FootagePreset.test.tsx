import { afterEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import FootagePreset from './FootagePreset'
import { cameraLabel, presetPlan } from './footageLabels'
import { resetSentinelClientForTests, setSentinelClient } from '@/store'
import type { SentinelClient } from '@/client/SentinelClient'
import type { Drone, FootageClip } from '@/domain/types'

function clip(clipId: string, camera: FootageClip['camera'] = null): FootageClip {
  return { clipId, name: clipId, fps: 25, frameSize: [1920, 1080], frames: 250, durationS: 10, camera }
}

const DRONES = ['D-01', 'D-02', 'D-03', 'D-04']
const REAL = ['real01', 'real02', 'real03', 'real04'].map((id) => clip(id))

function setup(library: FootageClip[], fail: string | null = null) {
  const setDroneSource = vi.fn(async (droneId: string) => {
    if (droneId === fail) throw new Error('the stream did not start')
    return { droneId } as Drone
  })
  setSentinelClient({ getFootage: vi.fn(async () => library), setDroneSource } as unknown as SentinelClient)
  render(<FootagePreset droneIds={DRONES} />)
  return setDroneSource
}

afterEach(() => resetSentinelClientForTests())

describe('presetPlan', () => {
  it('pairs D-01 to D-04 with real01 to real04 and skips what is missing', () => {
    expect(presetPlan(DRONES, REAL).map((p) => `${p.droneId}=${p.clipId}`)).toEqual([
      'D-01=real01',
      'D-02=real02',
      'D-03=real03',
      'D-04=real04',
    ])
    expect(presetPlan(['D-01', 'D-02'], [clip('real02'), clip('seq011')])).toEqual([{ droneId: 'D-02', clipId: 'real02' }])
  })
})

describe('cameraLabel with a measured ground scale', () => {
  it('says the scale was measured, and keeps a stated camera first', () => {
    expect(cameraLabel(clip('real02', { scale_fits: [{}] }))).toMatch(/measured from the people and vehicles/)
    expect(cameraLabel(clip('x', { altitude_m: 40, hfov_deg: 80, altitude_source: 'stated', scale_fits: [{}] }))).toBe(
      'Camera stated: 40 m, 80 degrees',
    )
    expect(cameraLabel(clip('x', { altitude_m: 55, hfov_deg: 84, altitude_source: 'assumed' }))).toBe(
      'Camera assumed: 55 m, 84 degrees',
    )
  })
})

describe('FootagePreset', () => {
  it('sets each drone to its real video, one request per drone', async () => {
    const setDroneSource = setup(REAL)
    const run = await screen.findByRole('button', { name: 'Run the four sample videos' })
    await waitFor(() => expect(run).toBeEnabled())
    fireEvent.click(run)
    await screen.findByText('D-04: now replaying real04')
    expect(setDroneSource.mock.calls).toEqual([
      ['D-01', { clipId: 'real01' }],
      ['D-02', { clipId: 'real02' }],
      ['D-03', { clipId: 'real03' }],
      ['D-04', { clipId: 'real04' }],
    ])
  })

  it('resets every drone and reports a drone that failed', async () => {
    const setDroneSource = setup(REAL, 'D-03')
    fireEvent.click(await screen.findByRole('button', { name: 'Reset all drones' }))
    await screen.findByText(/D-03: not changed, the stream did not start/)
    expect(setDroneSource).toHaveBeenCalledTimes(4)
    expect(setDroneSource.mock.calls[0]).toEqual(['D-01', { reset: true }])
  })

  it('says when videos are missing from the library', async () => {
    setup([clip('real01')])
    await screen.findByText('Only 1 of the four videos are in the footage library on the GPU machine.')
  })
})
