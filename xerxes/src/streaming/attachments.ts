// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { messageText, type ChatMessage } from '../types/messages.js'

export type ContextInjection =
  | { readonly events: readonly string[]; readonly kind: 'agent_events' }
  | { readonly kind: 'compaction_rehydration'; readonly text: string }
  | { readonly kind: 'deferred_tools'; readonly names: readonly string[] }
  | { readonly kind: 'external_file_changes'; readonly paths: readonly string[] }
  | { readonly kind: 'todo_reminder'; readonly text: string }

export type ContextInjectionKind = ContextInjection['kind']
export const MAX_INJECTION_CHARACTERS = 16_000
export const MAX_TURN_INJECTION_CHARACTERS = 48_000
export const MIN_INJECTION_CHARACTERS = 512

interface InjectionSpec { readonly heading: string; readonly maxPerTurn: number; readonly wrapInReminder: boolean }

const INJECTION_SPECS: Readonly<Record<ContextInjectionKind, InjectionSpec>> = {
  agent_events: { heading: '[sub-agent events]', maxPerTurn: 24, wrapInReminder: false },
  compaction_rehydration: { heading: '[restored context]', maxPerTurn: 2, wrapInReminder: true },
  deferred_tools: { heading: '[tools now available]', maxPerTurn: 8, wrapInReminder: true },
  external_file_changes: { heading: '[files changed outside this session]', maxPerTurn: 12, wrapInReminder: true },
  todo_reminder: { heading: '[todo list]', maxPerTurn: 6, wrapInReminder: true },
}
const INJECTION_KINDS = Object.keys(INJECTION_SPECS) as ContextInjectionKind[]

export type InjectionSkipReason = 'duplicate' | 'empty' | 'kind_throttled' | 'turn_budget'
export type InjectionPlan =
  | { readonly message: ChatMessage; readonly status: 'ready'; readonly text: string; readonly truncated: boolean }
  | { readonly reason: InjectionSkipReason; readonly status: 'skipped' }

export interface InjectionUsage {
  readonly characters: number
  readonly counts: ReadonlyMap<ContextInjectionKind, number>
  readonly rendered: ReadonlySet<string>
}

export function injectionSignature(kind: ContextInjectionKind): string {
  const spec = INJECTION_SPECS[kind]
  return spec.wrapInReminder ? `<system-reminder kind="${kind}">` : spec.heading
}

export function scanInjections(messages: readonly ChatMessage[]): InjectionUsage {
  const counts = new Map<ContextInjectionKind, number>()
  const rendered = new Set<string>()
  let characters = 0
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const message = messages[i]
    if (!message || message.role !== 'user') continue
    const text = messageText(message)
    const kind = INJECTION_KINDS.find(k => text.startsWith(injectionSignature(k)))
    if (kind === undefined) break
    counts.set(kind, (counts.get(kind) ?? 0) + 1)
    rendered.add(text)
    characters += text.length
  }
  return { characters, counts, rendered }
}

export function planInjection(messages: readonly ChatMessage[], injection: ContextInjection): InjectionPlan {
  const body = injectionBody(injection)
  if (!body) return { reason: 'empty', status: 'skipped' }
  const spec = INJECTION_SPECS[injection.kind]
  const usage = scanInjections(messages)
  if ((usage.counts.get(injection.kind) ?? 0) >= spec.maxPerTurn) return { reason: 'kind_throttled', status: 'skipped' }
  const remaining = MAX_TURN_INJECTION_CHARACTERS - usage.characters
  if (remaining < MIN_INJECTION_CHARACTERS) return { reason: 'turn_budget', status: 'skipped' }
  const limit = Math.min(MAX_INJECTION_CHARACTERS, remaining)
  const truncated = body.length > limit
  const boundedText = truncated
    ? (() => {
        const notice = `\n[injection truncated: ${body.length - limit} characters dropped]`
        return body.slice(0, Math.max(0, limit - notice.length)) + notice
      })()
    : body
  const inner = `${spec.heading}\n${boundedText}`
  const text = spec.wrapInReminder ? `<system-reminder kind="${injection.kind}">\n${inner}\n</system-reminder>` : inner
  if (usage.rendered.has(text)) return { reason: 'duplicate', status: 'skipped' }
  return { message: { role: 'user', content: text, origin: 'harness' }, status: 'ready', text, truncated }
}

export function appendInjection(messages: ChatMessage[], injection: ContextInjection): InjectionPlan {
  const plan = planInjection(messages, injection)
  if (plan.status === 'ready') messages.push(plan.message)
  return plan
}

function injectionBody(injection: ContextInjection): string {
  switch (injection.kind) {
    case 'agent_events': return joinLines(injection.events)
    case 'deferred_tools': return joinLines(injection.names)
    case 'external_file_changes': return joinLines(injection.paths)
    case 'compaction_rehydration':
    case 'todo_reminder': return injection.text.trim()
  }
}

const joinLines = (values: readonly string[]): string => values.map(v => v.trim()).filter(Boolean).join('\n')
