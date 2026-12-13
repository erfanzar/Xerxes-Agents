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
  const fallback = messages.at(-1)?.at ?? new Date(0).toISOString()
  return [...messages, ...records.map(card => recordLine(card, fallback))]
    .map((message, index) => ({ message, index, ms: Date.parse(message.at) }))
    .sort((a, b) => (a.ms - b.ms) || a.index - b.index)
    .map(entry => entry.message)
}

export const splitCards = (cards: readonly SupervisorConfirmation[]): { readonly open: readonly SupervisorConfirmation[]; readonly records: readonly SupervisorConfirmation[] } =>
  ({ open: cards.filter(isOpenCard), records: cards.filter(c => !isOpenCard(c)) })
