// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Browser-pure transcript replay filters & wake/harness classifiers (`types: []` safe).
 * Shared across Desktop (`transcriptContent.ts`/`blocks.ts`), OpenTUI (`gatewayAdapter.ts`), and Mobile (`sessionFold.ts`).
 */

const TURN_CONTEXT_RE = /^\s*<turn-context>[\s\S]*?<\/turn-context>\s*/
const LEGACY_RETRY_RE = /^Continue\. Your previous reply was cut off by an error \(/
const STEER_PREFIX_RE = /^\[(?:mid-turn steer from user|steer from [^\]\r\n]+?(?: saved for next turn)?)\](?:\r?\n|$)/
const HARNESS_ORIGINS = new Set(['goal', 'monitor', 'schedule', 'harness', 'system'])
const SWARM_WAKE_RE = /^(?:Immortals|Swarm) (?:board #\d+|worker error)\b/
const SWARM_BOARD_WAKE_RE = /^(?:Immortals|Swarm) board #(\d+)\s*\((@[^)]+)\)\s*$/
const SWARM_ERROR_WAKE_RE = /^(?:Immortals|Swarm) worker error\s*\((@[^)]+)\)\s*$/
const LEGACY_BOARD_WAKE_RE = /^\[board\] the latest message is #\d+/
const LEGACY_BOARD_DETAIL_RE = /^\[board\] the latest message is #\d+[^\n]*New board message #(\d+) from (@[^\s]+)/

export function withoutTurnContext(text: string): string {
  return text.replace(TURN_CONTEXT_RE, '')
}

export function harnessOriginOf(origin: unknown): string | undefined {
  return typeof origin === 'string' && HARNESS_ORIGINS.has(origin) ? origin : undefined
}

export function isLegacyHarnessPrompt(text: string): boolean {
  const head = text.trimStart()
  if (/^Goal round \d+\/(?:\d+|unlimited) — /.test(head)) return true
  const body = head.startsWith('<system-reminder>') ? head.slice('<system-reminder>'.length).trimStart() : head
  return /^\[(?:sub-agent events|restored context|tools now available|files changed outside this session|todo list|Workspace guard|Objective gate)\]/.test(body)
}

export function isInternalSwarmWakeText(text: string): boolean {
  const trimmed = text.trim()
  return SWARM_WAKE_RE.test(trimmed) || LEGACY_BOARD_WAKE_RE.test(trimmed)
}

export function formatInternalWakeNotice(text: string): string {
  const trimmed = text.trim()
  const board = SWARM_BOARD_WAKE_RE.exec(trimmed)
  if (board) return `Immortals · #${board[1]} from ${board[2]}`
  const err = SWARM_ERROR_WAKE_RE.exec(trimmed)
  if (err) return `Immortals · worker error from ${err[1]}`
  const legacy = LEGACY_BOARD_DETAIL_RE.exec(trimmed)
  if (legacy) return `Immortals · #${legacy[1]} from ${legacy[2]}`
  return trimmed
}

/** Who a stored `user` message is from: a person, another agent or wake-up (a note), or Xerxes reminding itself (not shown). */
export function userMessageKind(origin: unknown, text: string): 'person' | 'note' | 'hidden' {
  if (origin === 'agent' || isInternalSwarmWakeText(text)) return 'note'
  return harnessOriginOf(origin) !== undefined || isLegacyHarnessPrompt(text) ? 'hidden' : 'person'
}

function shownUserText(text: string): string {
  const clean = withoutTurnContext(text)
  return LEGACY_RETRY_RE.test(clean) ? 'Continue' : clean
}

function withoutSteerPrefix(text: string): string {
  return text.replace(STEER_PREFIX_RE, '')
}

export function transcriptContent(message: Readonly<Record<string, unknown>>): unknown {
  if (message.role !== 'user') return message.content
  let shownOverride: string | undefined
  for (const shown of [message.text, message.displayText]) {
    if (typeof shown === 'string' && shown.trim()) { shownOverride = shownUserText(shown); break }
  }
  if (Array.isArray(message.content)) {
    const hasMedia = message.content.some(part => part && typeof part === 'object' && (part as { type?: unknown }).type !== 'text')
    if (hasMedia) {
      let replaced = false
      const mapped = message.content.map(part => {
        if (part && typeof part === 'object' && typeof (part as { text?: unknown }).text === 'string') {
          if (shownOverride !== undefined && !replaced) { replaced = true; return { ...part, text: shownOverride } }
          return { ...part, text: withoutSteerPrefix(shownUserText((part as { text: string }).text)) }
        }
        return part
      })
      return shownOverride !== undefined && !replaced ? [{ type: 'text', text: shownOverride }, ...mapped] : mapped
    }
    if (shownOverride !== undefined) return shownOverride
    return message.content.map(part =>
      part && typeof part === 'object' && typeof (part as { text?: unknown }).text === 'string'
        ? { ...part, text: withoutSteerPrefix(shownUserText((part as { text: string }).text)) }
        : part,
    )
  }
  if (shownOverride !== undefined) return shownOverride
  return typeof message.content === 'string' ? withoutSteerPrefix(shownUserText(message.content)) : message.content
}
