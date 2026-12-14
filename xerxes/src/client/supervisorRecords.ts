// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { SupervisorConfirmation, SupervisorMessage } from './hubParsers.js'
import { clip } from './wireSchema.js'

/** XERXES action cards in the conversation timeline (open cards vs settled event lines). Browser-safe. */

export const isOpenCard = (card: Pick<SupervisorConfirmation, 'state'>): boolean => card.state === 'pending' || card.state === 'confirming'

export function recordLine(card: SupervisorConfirmation, fallbackAt: string): SupervisorMessage {
  const what = clip(`${card.tool}: ${card.summary}`, 220)
  const text = card.state === 'failed' ? `XERXES failed: ${what}${card.message ? ` (${clip(card.message, 160)})` : ''}`
    : card.state === 'cancelled' ? `Cancelled: ${what}`
    : card.state === 'expired' ? `Expired: ${what}`
    : card.auto === true ? `XERXES did: ${what}` : `Confirmed: ${what}`
  return { id: `card:${card.id}`, role: 'system', text, at: card.createdAt ?? fallbackAt, source: 'text' }
}

export function withRecords(messages: readonly SupervisorMessage[], records: readonly SupervisorConfirmation[]): readonly SupervisorMessage[] {
  if (records.length === 0) return messages
  // A legacy action with no date must never follow the latest user message.
  const notices = new Map<string, string>()
  const settled = new Set(records.filter(r => r.state === 'confirmed' || r.state === 'cancelled').map(r => r.id))
  const transcript = messages.filter(m => {
    if (m.role !== 'system' || !m.causalMessageId || !settled.has(m.causalMessageId)) return true
    if (!/^(?:Done: |Autopilot did: |Cancelled by )/.test(m.text)) return true
    notices.set(m.causalMessageId, m.at)
    return false
  })
  const undated = new Date(0).toISOString()
  return [...transcript, ...records.map(card => recordLine(card, notices.get(card.id) ?? undated))]
    .map((message, index) => ({ message, index, ms: Date.parse(message.at) }))
    .sort((a, b) => (a.ms - b.ms) || a.index - b.index)
    .map(entry => entry.message)
}

export const splitCards = (cards: readonly SupervisorConfirmation[]): { readonly open: readonly SupervisorConfirmation[]; readonly records: readonly SupervisorConfirmation[] } =>
  ({ open: cards.filter(isOpenCard), records: cards.filter(c => !isOpenCard(c)) })
