import { describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import Nav from './Nav'
import { navEntriesForRole } from '@/auth/permissions'
import { ROLE } from '@/domain/constants'

describe('Nav as a drawer on a phone', () => {
  it('lists every screen the role may reach', () => {
    render(
      <MemoryRouter>
        <Nav role={ROLE.ADMINISTRATOR} open />
      </MemoryRouter>,
    )
    for (const e of navEntriesForRole(ROLE.ADMINISTRATOR)) {
      expect(screen.getByRole('link', { name: e.label })).toBeInTheDocument()
    }
    expect(screen.getByRole('link', { name: 'Alerts' })).toBeInTheDocument()
  })

  it('closes on a tap outside it and on picking a screen', () => {
    const onClose = vi.fn()
    render(
      <MemoryRouter>
        <Nav role={ROLE.ADMINISTRATOR} open onClose={onClose} />
      </MemoryRouter>,
    )
    fireEvent.click(screen.getByRole('button', { name: 'Close the menu' }))
    expect(onClose).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByRole('link', { name: 'Audit log' }))
    expect(onClose).toHaveBeenCalledTimes(2)
  })

  it('has no tap catcher while closed', () => {
    render(
      <MemoryRouter>
        <Nav role={ROLE.IT} />
      </MemoryRouter>,
    )
    expect(screen.queryByRole('button', { name: 'Close the menu' })).not.toBeInTheDocument()
  })
})
