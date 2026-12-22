import { describe, it, expect, afterEach } from 'vitest'
import { render, screen } from '@testing-library/react'
import React from 'react'
import { i18next } from '../i18n/all'
import zh from '../i18n/locales/zh-CN.json'
import type { Card } from '../api/cards'
import { OwnerActionNoticeBody } from './kindBodies'

function card(facts: Record<string, unknown>): Card {
  return { id: 'cc_1', kind: 'owner.action', params: { facts }, changes: [] } as unknown as Card
}

describe('OwnerActionNoticeBody', () => {
  afterEach(async () => { await i18next.changeLanguage('en') })

  it('renders the attach sentence by its id in the dashboard language', async () => {
    await i18next.changeLanguage('zh-CN')
    render(<OwnerActionNoticeBody card={card({ notice_id: 'attach_key_notice', user: 'builder' })} disabled={false} />)
    const want = zh.components.changeCards.owner_action_notice.attach_key_notice.replace('{{user}}', 'builder')
    expect(screen.getByTestId('owner-action-notice').textContent).toBe(want)
  })

  it('renders the plain sentence in English by default', () => {
    render(<OwnerActionNoticeBody card={card({ notice_id: 'attach_notice', user: 'builder' })} disabled={false} />)
    expect(screen.getByTestId('owner-action-notice').textContent).toBe(
      "A pod there runs as builder and can read and change that user's files.",
    )
  })

  it('shows nothing for an id it does not know or no user', () => {
    const { container } = render(
      <>
        <OwnerActionNoticeBody card={card({ notice_id: 'other', user: 'builder' })} disabled={false} />
        <OwnerActionNoticeBody card={card({ notice_id: 'attach_notice' })} disabled={false} />
      </>,
    )
    expect(container.textContent).toBe('')
  })
})
