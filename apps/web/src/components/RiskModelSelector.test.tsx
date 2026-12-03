import { afterEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import RiskModelSelector from './RiskModelSelector'
import * as store from '@/store'
import { ROLE } from '@/domain/constants'
import type { RiskModelState } from '@/domain/types'

const state = (active: 'rule' | 'g' | 'f'): RiskModelState => ({
  active,
  models: [
    { id: 'rule', name: 'Rule', experimental: false, description: 'd', available: true },
    { id: 'g', name: 'Model G', experimental: true, description: 'd', available: true },
    { id: 'f', name: 'Model F', experimental: true, description: 'd', available: false },
  ],
})

function setup(role: string) {
  const setRiskModel = vi.fn(async () => state('g'))
  vi.spyOn(store, 'getSentinelClient').mockReturnValue({ getRiskModel: async () => state('rule'), setRiskModel } as never)
  vi.spyOn(store, 'useCurrentRole').mockReturnValue(role as never)
  vi.spyOn(store, 'useConfigStore').mockImplementation(((sel: (s: unknown) => unknown) => sel({ site: { id: 'site-01' } })) as never)
  return setRiskModel
}

describe('RiskModelSelector', () => {
  afterEach(() => vi.restoreAllMocks())

  it('shows the rule on and the models off by default, and turns G on for a coordinator', async () => {
    const setRiskModel = setup(ROLE.COORDINATOR)
    render(<RiskModelSelector />)
    const rule = await screen.findByRole('radio', { name: 'Rule' })
    expect(rule).toHaveAttribute('aria-checked', 'true')
    expect(screen.getByRole('radio', { name: 'Model G (experimental)' })).toHaveAttribute('aria-checked', 'false')
    expect(screen.getByRole('radio', { name: 'Model F (experimental)' })).toBeDisabled()
    fireEvent.click(screen.getByRole('radio', { name: 'Model G (experimental)' }))
    await waitFor(() => expect(setRiskModel).toHaveBeenCalledWith('site-01', 'g'))
    expect(await screen.findByText(/Model G is on and drives/)).toBeInTheDocument()
  })

  it('is read only for a role that cannot change it', async () => {
    setup(ROLE.DRONE_OPERATOR)
    render(<RiskModelSelector />)
    expect(await screen.findByRole('radio', { name: 'Model G (experimental)' })).toBeDisabled()
  })
})
