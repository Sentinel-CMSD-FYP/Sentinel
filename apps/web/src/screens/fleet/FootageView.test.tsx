import { render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import FootageView from './FootageView'
import * as store from '@/store'

describe('FootageView', () => {
  afterEach(() => vi.restoreAllMocks())

  it('says so when the drone has no footage', () => {
    render(<FootageView clipId={null} clipName="" estimatedPeople={null} />)
    expect(screen.getByText('This drone has no footage assigned.')).toBeTruthy()
  })

  it('plays the clip with the people estimate', async () => {
    vi.spyOn(store, 'getSentinelClient').mockReturnValue({ getFootageVideo: async () => new Blob(['x']) } as never)
    URL.createObjectURL = vi.fn(() => 'blob:clip')
    URL.revokeObjectURL = vi.fn()
    render(<FootageView clipId="real01" clipName="real01" estimatedPeople={592} />)
    await waitFor(() => expect(screen.getByLabelText(/Footage replayed by this drone/)).toBeTruthy())
    expect(screen.getByText(/Estimated people 592/)).toBeTruthy()
  })

  it('shows an error when the clip is missing', async () => {
    vi.spyOn(store, 'getSentinelClient').mockReturnValue({ getFootageVideo: async () => Promise.reject(new Error('404 missing')) } as never)
    render(<FootageView clipId="gone" clipName="gone" estimatedPeople={null} />)
    await waitFor(() => expect(screen.getByRole('alert').textContent).toMatch(/404/))
  })
})
