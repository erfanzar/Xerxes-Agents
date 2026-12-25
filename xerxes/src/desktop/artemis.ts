// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { LookScope } from './screenLookShared.js'
import { commandPhrase } from './wake.js'

export type ActivityStatus = 'waiting' | 'working' | 'failed'
export type ActivityFilter = 'all' | ActivityStatus
export type LocalIntent =
  | { kind: 'list'; filter: ActivityFilter }
  | { kind: 'open'; index: number }
  | { kind: 'guide'; target: string }
  | { kind: 'navigate'; page: 'settings' | 'voice' | 'superagent' | 'new-task' | 'learned' }
  | { kind: 'stop' | 'stop-task' }

export type WorkspaceAction = Extract<LocalIntent, { kind: 'navigate' | 'guide' }> | { kind: 'voice'; requestId: string } | { kind: 'stop-task'; sessionId: string }

export function workspaceAction(raw: unknown): WorkspaceAction | null {
  if (!raw || typeof raw !== 'object' || !('kind' in raw)) return null
  if (raw.kind === 'voice' && 'requestId' in raw && typeof raw.requestId === 'string' && /^[a-f0-9-]{36}$/u.test(raw.requestId)) return { kind: 'voice', requestId: raw.requestId }
  if (raw.kind === 'guide' && 'target' in raw && typeof raw.target === 'string' && raw.target.length <= 200) return { kind: 'guide', target: raw.target }
  if (raw.kind === 'stop-task' && 'sessionId' in raw && typeof raw.sessionId === 'string' && /^[a-zA-Z0-9_-]{1,256}$/u.test(raw.sessionId)) return { kind: 'stop-task', sessionId: raw.sessionId }
  if (raw.kind === 'navigate' && 'page' in raw) {
    const { page } = raw
    if (page === 'settings' || page === 'voice' || page === 'superagent' || page === 'new-task' || page === 'learned') return { kind: 'navigate', page }
  }
  return null
}

/** Interpretation is deliberately finite: no fuzzy matching, approvals, or free-form tool calls. */
export function artemisIntent(words: string): LocalIntent | undefined {
  if (words.length > 200) return undefined
  const text = commandPhrase(words)
  if (/^(?:status|what(?:'s| is) (?:going on|happening)|what are (?:my |the )?(?:agents|tasks) doing|(?:list|show)(?: me)?(?: my| all)? (?:agents|tasks))$/u.test(text)) return { kind: 'list', filter: 'all' }
  if (/^(?:(?:show me )?what (?:needs (?:me|my attention|(?:my )?approval)|(?:is|requires) waiting)|what(?:'s| is) waiting(?: (?:on|for) me)?|(?:show|list)(?: me)?(?: my| pending)? (?:approvals|requests|blocked tasks)|(?:pending )?approvals)$/u.test(text)) return { kind: 'list', filter: 'waiting' }
  if (/^(?:what(?:'s| is) (?:running|working)|(?:show|list)(?: me)? (?:active|running) (?:tasks|agents))$/u.test(text)) return { kind: 'list', filter: 'working' }
  if (/^(?:what failed|(?:show|list)(?: me)? (?:failures|failed (?:tasks|agents)))$/u.test(text)) return { kind: 'list', filter: 'failed' }
  if (/^(?:stop|cancel)(?: (?:artemis|superagent|the current turn))?$/u.test(text)) return { kind: 'stop' }
  if (/^(?:stop|cancel) (?:this|the current|my current) task$/u.test(text)) return { kind: 'stop-task' }
  if (/^(?:open|show)(?: me)? (?:the )?settings$/u.test(text)) return { kind: 'navigate', page: 'settings' }
  if (/^(?:open|show) voice settings$/u.test(text)) return { kind: 'navigate', page: 'voice' }
  if (/^(?:open|show|go to) (?:xerxes|superagent)$/u.test(text)) return { kind: 'navigate', page: 'superagent' }
  if (/^(?:(?:start|open|create) (?:a )?)?new (?:thread|task|chat)$/u.test(text)) return { kind: 'navigate', page: 'new-task' }
  if (/^(?:show|open|review) (?:my )?learned skills$/u.test(text)) return { kind: 'navigate', page: 'learned' }
  const guide = /^(?:show me where(?: to| i can)?|where (?:do i|can i|is)|point (?:me )?to|guide me to) (.+)$/u.exec(text)
  if (guide?.[1]) return { kind: 'guide', target: guide[1].replace(/^the /u, '') }
  const open = /^open (?:the )?(?:(?:task|number) )?(first|second|third|fourth|fifth|one|two|three|four|five|[1-9]\d?)(?: one| task)?$/u.exec(text)?.[1]
  if (open) {
    const number = ['first', 'second', 'third', 'fourth', 'fifth', 'one', 'two', 'three', 'four', 'five'].indexOf(open)
    return { kind: 'open', index: number < 0 ? Number(open) - 1 : number % 5 }
  }
  return undefined
}

export type PanelRequest = { kind: 'refresh' | 'stop' | 'voice' | 'close' } | { kind: 'open'; index: number } | { kind: 'submit'; text: string; scope?: LookScope }
export interface ActivityView {
  readonly counts: Record<ActivityStatus | 'unavailable', number>
  readonly rows: readonly { readonly label: string; readonly title: string; readonly status: ActivityStatus }[]
  readonly filter: ActivityFilter
}
export interface PanelReply { readonly message: string; readonly activity?: ActivityView; readonly error?: boolean }
export type PanelBridge = (request: PanelRequest) => Promise<PanelReply>
export const isLookScope = (value: unknown): value is LookScope => value === 'window' || value === 'region' || value === 'display'
export const PANEL_CHANNEL = 'artemis:request'
export function parsePanelRequest(value: unknown): PanelRequest | null {
  if (!value || typeof value !== 'object' || !('kind' in value)) return null
  const { kind } = value
  if (kind === 'refresh' || kind === 'stop' || kind === 'voice' || kind === 'close') return { kind }
  if (kind === 'open' && 'index' in value && typeof value.index === 'number' && Number.isInteger(value.index) && value.index >= 0 && value.index < 100) return { kind, index: value.index }
  if (kind !== 'submit' || !('text' in value) || typeof value.text !== 'string' || value.text.length > 4000 || !value.text.trim() || /[\0-\x08\x0b-\x1f]/u.test(value.text)) return null
  const text = value.text.trim()
  if (!('scope' in value)) return { kind, text }
  return isLookScope(value.scope) ? { kind, text, scope: value.scope } : null
}

export const SHORTCUTS = ['CmdOrCtrl+Shift+A', 'CmdOrCtrl+Shift+B', 'CmdOrCtrl+Shift+K', 'CmdOrCtrl+Alt+Space', 'Alt+Space', 'off'] as const
export interface ShortcutState { readonly active: string; readonly error?: string }
