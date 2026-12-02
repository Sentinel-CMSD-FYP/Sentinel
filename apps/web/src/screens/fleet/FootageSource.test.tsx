import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import FootageSource from './FootageSource'
import { cameraLabel, describeClip, sourceStatusLabel } from './footageLabels'
import { resetSentinelClientForTests, setSentinelClient, useConfigStore } from '@/store'
import type { SentinelClient } from '@/client/SentinelClient'
import type { Drone, DroneSourceRequest, FootageClip, Site } from '@/domain/types'

const PLAZA: FootageClip = {
  clipId: 'plaza',
  name: 'Plaza at noon',
  fps: 25,
  frameSize: [1920, 1080],
  frames: 250,
  durationS: 10,
  camera: { altitude_m: 80, hfov_deg: 70, altitude_source: 'stated' },
}
const BARE: FootageClip = { ...PLAZA, clipId: 'bare', name: 'Bare clip', camera: null }

function drone(over: Partial<Drone> = {}): Drone {
  return {
    droneId: 'D-02',
    label: 'Drone 2',
    assignedZoneId: 'zone-a',
    sourceClipId: 'seq011',
    source: { state: 'running', stage: 'live', error: null },
    ...over,
  } as Drone
}

function setup(over: { drone?: Drone; library?: FootageClip[]; setDroneSource?: SentinelClient['setDroneSource'] } = {}) {
  const setDroneSource = vi.fn(over.setDroneSource ?? (async () => drone({ sourceClipId: 'plaza' })))
  const client = {
    getDrones: vi.fn(async () => [over.drone ?? drone()]),
    getFootage: vi.fn(async () => over.library ?? [PLAZA, BARE]),
    setDroneSource,
  } as unknown as SentinelClient
  setSentinelClient(client)
  useConfigStore.setState({ site: { id: 'site-01' } as Site })
  render(<FootageSource droneId="D-02" />)
  return { setDroneSource }
}

beforeEach(() => resetSentinelClientForTests())
afterEach(() => useConfigStore.setState({ site: null }))

describe('labels', () => {
  it('says what the stream is doing, with the failure reason', () => {
    expect(sourceStatusLabel(undefined).text).toBe('No status yet')
    expect(sourceStatusLabel({ state: 'running', stage: 'live', error: null })).toEqual({ text: 'Running', failed: false })
    expect(sourceStatusLabel({ state: 'queued', stage: 'waiting for the GPU', error: null }).text).toBe(
      'Starting (waiting for the GPU)',
    )
    expect(sourceStatusLabel({ state: 'failed', stage: 'failed', error: 'no frames' })).toEqual({
      text: 'Failed: no frames',
      failed: true,
    })
  })

  it('adds the clip id only where two clips share a name', () => {
    const twin: FootageClip = { ...PLAZA, clipId: 'plaza_copy' }
    expect(describeClip(PLAZA, [PLAZA, BARE])).toBe('Plaza at noon (1920 x 1080, 10 s)')
    expect(describeClip(PLAZA, [PLAZA, twin])).toBe('Plaza at noon, plaza (1920 x 1080, 10 s)')
    expect(describeClip(twin, [PLAZA, twin])).toBe('Plaza at noon, plaza_copy (1920 x 1080, 10 s)')
  })

  it('flags an assumed camera instead of presenting it as measured', () => {
    expect(cameraLabel(PLAZA)).toBe('Camera stated: 80 m, 70 degrees')
    expect(cameraLabel(BARE)).toMatch(/assumed/)
    expect(cameraLabel(undefined)).toBe('Camera unknown')
  })
})

describe('FootageSource panel', () => {
  it('shows the library and the status of the drone source', async () => {
    setup({ drone: drone({ sourceClipId: 'plaza' }) })
    expect(await screen.findByText('Plaza at noon', { selector: 'dd' })).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('Running')
    expect(screen.getByText('Camera stated: 80 m, 70 degrees')).toBeInTheDocument()
    expect(screen.getByRole('option', { name: /Bare clip \(1920 x 1080, 10 s\)/ })).toBeInTheDocument()
  })

  it('shows a failed stream in words', async () => {
    setup({ drone: drone({ source: { state: 'failed', stage: 'failed', error: 'the video has no frames' } }) })
    expect(await screen.findByText('Failed: the video has no frames')).toBeInTheDocument()
  })

  it('assigns the chosen library clip and says the stream is restarting', async () => {
    const { setDroneSource } = setup()
    const use = screen.getByRole('button', { name: 'Use this footage' })
    expect(use).toBeDisabled()
    await screen.findByRole('option', { name: /Plaza at noon/ })
    fireEvent.change(screen.getByLabelText('Footage library'), { target: { value: 'plaza' } })
    fireEvent.click(use)
    await waitFor(() => expect(setDroneSource).toHaveBeenCalledWith('D-02', { clipId: 'plaza' }))
    expect(await screen.findByText(/starting its stream on the new footage/)).toBeInTheDocument()
  })

  it('drops the starting line once a poll shows the stream running', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    try {
      setup()
      await screen.findByRole('option', { name: /Plaza at noon/ })
      fireEvent.click(screen.getByRole('button', { name: 'Reset to the seeded clip' }))
      expect(await screen.findByText(/starting its stream/)).toBeInTheDocument()
      await vi.advanceTimersByTimeAsync(3500)
      await waitFor(() => expect(screen.queryByText(/starting its stream/)).not.toBeInTheDocument())
    } finally {
      vi.useRealTimers()
    }
  })

  it('resets to the seeded clip', async () => {
    const { setDroneSource } = setup()
    fireEvent.click(screen.getByRole('button', { name: 'Reset to the seeded clip' }))
    await waitFor(() => expect(setDroneSource).toHaveBeenCalledWith('D-02', { reset: true }))
  })

  it('shows the server message when the change is refused', async () => {
    setup({
      setDroneSource: async () => {
        throw new Error('The video is longer than 10 minutes.')
      },
    })
    fireEvent.click(screen.getByRole('button', { name: 'Reset to the seeded clip' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('The video is longer than 10 minutes.')
  })

  it('uploads a video with a stated camera, and refuses half a camera', async () => {
    const { setDroneSource } = setup()
    const upload = screen.getByRole('button', { name: 'Upload and use' })
    expect(upload).toBeDisabled()
    const file = new File(['x'], 'a.mp4', { type: 'video/mp4' })
    fireEvent.change(screen.getByLabelText('Upload a video'), { target: { files: [file] } })
    expect(upload).toBeEnabled()
    fireEvent.change(screen.getByLabelText(/Altitude/), { target: { value: '90' } })
    expect(upload).toBeDisabled()
    expect(screen.getByRole('alert')).toHaveTextContent(/together/)
    fireEvent.change(screen.getByLabelText(/Field of view/), { target: { value: '84' } })
    fireEvent.change(screen.getByLabelText('Name'), { target: { value: ' Gate ' } })
    fireEvent.click(upload)
    await waitFor(() => expect(setDroneSource).toHaveBeenCalledTimes(1))
    const [id, request] = setDroneSource.mock.calls[0] as [string, DroneSourceRequest]
    expect(id).toBe('D-02')
    expect(request).toEqual({ file, name: 'Gate', altitudeM: 90, fovDeg: 84 })
  })
})
