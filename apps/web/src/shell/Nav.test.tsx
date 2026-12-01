import { describe, expect, it } from 'vitest'
import { fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import Nav from './Nav'
import { navEntriesForRole } from '@/auth/permissions'
import { ROLE } from '@/domain/constants'

describe('Nav on a phone', () => {
  it('opens every screen that does not fit the bar from More', () => {
    render(
      <MemoryRouter>
        <Nav role={ROLE.ADMINISTRATOR} />
      </MemoryRouter>,
    )
    const entries = navEntriesForRole(ROLE.ADMINISTRATOR)
    const hidden = entries.filter((e) =>
      screen.getByRole('link', { name: e.label }).className.includes('max-md:hidden'),
    )
    expect(hidden).toHaveLength(entries.length - 4)
    fireEvent.click(screen.getByRole('button', { name: 'More' }))
    for (const e of hidden) expect(screen.getAllByRole('link', { name: e.label })).toHaveLength(2)
    fireEvent.click(screen.getAllByRole('link', { name: 'Audit log' })[1])
    expect(screen.getAllByRole('link', { name: 'Audit log' })).toHaveLength(1)
  })

  it('needs no More slot for a role with few screens', () => {
    render(
      <MemoryRouter>
        <Nav role={ROLE.IT} />
      </MemoryRouter>,
    )
    expect(screen.queryByRole('button', { name: 'More' })).not.toBeInTheDocument()
  })
})
