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

// Older shared threads emitted receipts without action IDs. Match only a complete
// generated receipt, once, near its action. A clipped command alone is ambiguous.
function legacyReceipt(card: SupervisorConfirmation): string | undefined {
  if (!card.auto || !card.createdAt) return undefined
  if (card.state === 'confirmed' && card.confirmedBy) return `Autopilot did: ${card.summary} (on behalf of ${card.confirmedBy})`
  if (card.state === 'failed') return `Autopilot needs you: this was not done: ${card.summary} ${card.message ?? ''}`.trim()
  return undefined
}

export function withRecords(messages: readonly SupervisorMessage[], records: readonly SupervisorConfirmation[]): readonly SupervisorMessage[] {
  if (records.length === 0) return messages
  const remaining = new Map(records.map(card => [card.id, card]))
  const legacy = new Map<string, SupervisorConfirmation[]>()
  const linked = new Set(messages.filter(m => m.role === 'system').map(m => m.causalMessageId))
  for (const card of records) {
    const receipt = legacyReceipt(card)
    if (!receipt || linked.has(card.id)) continue
    const candidates = legacy.get(receipt) ?? []
    candidates.push(card)
    legacy.set(receipt, candidates)
  }
  const transcript = messages.map(m => {
    if (m.role !== 'system') return m
    const card = m.causalMessageId ? remaining.get(m.causalMessageId) : legacy.get(m.text)?.find(c => {
      const age = Date.parse(m.at) - Date.parse(c.createdAt!)
      return remaining.has(c.id) && age >= 0 && age <= 60_000
    })
    if (!card) return m
    const unknown = /^(?:Outcome unknown: |Autopilot needs you: the outcome is unknown: )/.test(m.text)
    const matches = (card.state === 'confirmed' && /^(?:Done: |Autopilot did: )/.test(m.text))
      || (card.state === 'cancelled' && m.text.startsWith('Cancelled by '))
      || (card.state === 'failed' && (unknown || /^(?:Not done: |Autopilot needs you: this was not done: )/.test(m.text)))
    if (!matches) return m
    remaining.delete(card.id)
    const line = recordLine(card, m.at)
    // Keep the receipt's exact place among messages sharing its timestamp.
    return { ...line, at: m.at, ...(unknown ? { text: `Outcome unknown: ${card.summary} ${card.message ?? ''}`.trim() } : {}) }
  })
  const undated = new Date(0).toISOString()
  return [...transcript, ...Array.from(remaining.values(), card => recordLine(card, undated))]
    .map((message, index) => ({ message, index, ms: Date.parse(message.at) }))
    .sort((a, b) => (a.ms - b.ms) || a.index - b.index)
    .map(entry => entry.message)
}

export const splitCards = (cards: readonly SupervisorConfirmation[]): { readonly open: readonly SupervisorConfirmation[]; readonly records: readonly SupervisorConfirmation[] } =>
  ({ open: cards.filter(isOpenCard), records: cards.filter(c => !isOpenCard(c)) })
