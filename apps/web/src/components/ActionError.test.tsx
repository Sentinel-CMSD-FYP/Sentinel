import { describe, expect, it } from 'vitest'
import { act, fireEvent, render, screen } from '@testing-library/react'
import ActionError from './ActionError'

function reject(reason: unknown) {
  const event = new Event('unhandledrejection', { cancelable: true })
  Object.assign(event, { reason })
  act(() => {
    window.dispatchEvent(event)
  })
}

describe('ActionError', () => {
  it('shows the server message of an action nobody handled, until it is closed', () => {
    render(<ActionError />)
    reject(Object.assign(new Error('Cells already belong to zone-a.'), { status: 409 }))
    expect(screen.getByRole('alert')).toHaveTextContent('Cells already belong to zone-a.')
    fireEvent.click(screen.getByRole('button', { name: 'Close this message' }))
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('leaves programming errors to the console', () => {
    render(<ActionError />)
    reject(new TypeError('x is not a function'))
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })
})
