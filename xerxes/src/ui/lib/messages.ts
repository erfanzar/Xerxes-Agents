// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { MAX_HISTORY } from '../config/limits.js'
import type { Msg, Role } from '../types.js'
import { appendToolShelfMessage, type TrailDetailVisibility, trailHasRenderableContent, trailHasVisibleContent } from './liveProgress.js'

const COMPACTION_NOTICE_RE = /^(?:Auto-compacted\b|Compacted\s+\d+\s+message|Conversation compacted\b|Context compacted\b)/
const COMPACTION_FAIL_RE = /\b(?:fail(?:ed|ure)?|error|could not|unable|aborted|cancelled|canceled)\b/i
const COMPACTION_GENERIC_RE = /^(?:Compaction ended\.?|Conversation compacted)$/i

const isCompactionDivider = (msg: Msg | undefined): boolean =>
  Boolean(msg) && (msg!.kind === 'compaction' || (msg!.role === 'system' && !msg!.kind && COMPACTION_NOTICE_RE.test(msg!.text.trim()) && !COMPACTION_FAIL_RE.test(msg!.text.trim())))

export const appendTranscriptMessage = (prev: Msg[], msg: Msg): Msg[] => {
  if (isCompactionDivider(msg)) {
    const normalized: Msg = msg.kind === 'compaction' ? msg : { ...msg, kind: 'compaction' }
    const last = prev.at(-1)
    if (isCompactionDivider(last)) {
      const chosen = !COMPACTION_GENERIC_RE.test(normalized.text.trim()) || COMPACTION_GENERIC_RE.test(last!.text.trim())
        ? normalized : { ...last!, kind: 'compaction' as const }
      return [...prev.slice(0, -1), chosen]
    }
    return [...prev, normalized]
  }
  return appendToolShelfMessage(prev, msg)
}

export const capTranscriptHistory = (items: Msg[], max = MAX_HISTORY): Msg[] => {
  const limit = Number.isFinite(max) ? Math.max(1, Math.floor(max)) : MAX_HISTORY
  if (items.length <= limit) return items
  return items[0]?.kind === 'intro' ? (limit === 1 ? [items[0]] : [items[0], ...items.slice(-(limit - 1))]) : items.slice(-limit)
}

export const removeTranscriptMessage = (prev: readonly Msg[], target: Msg): Msg[] => prev.filter(m => m !== target)

export const promoteSlashToUserMessage = (prev: readonly Msg[], command: string): Msg[] => {
  for (let i = prev.length - 1; i >= 0; i -= 1) {
    if (prev[i]?.kind === 'slash' && prev[i]!.text === command) {
      const next = [...prev]; next[i] = { role: 'user', text: command }; return next
    }
  }
  return [...prev, { role: 'user', text: command }]
}

export const hasTranscriptContent = (items: readonly Msg[]): boolean =>
  items.some(i => i.kind !== 'config' && i.kind !== 'intro' && i.kind !== 'slash' && (i.kind !== 'trail' || trailHasRenderableContent(i)))

export const visibleTranscriptMessages = (items: readonly Msg[]): Msg[] => {
  const renderable = (i: Msg) => i.kind !== 'trail' || trailHasRenderableContent(i)
  return hasTranscriptContent(items)
    ? items.filter(i => i.kind !== 'intro' && renderable(i))
    : items.filter(i => i.kind !== 'config' && i.kind !== 'slash' && renderable(i))
}

export const visibleTranscriptDetails = (items: readonly Msg[], visibility: TrailDetailVisibility): Msg[] =>
  items.filter(i => i.kind !== 'trail' || trailHasVisibleContent(i, visibility))

export const upsert = (prev: Msg[], role: Role, text: string): Msg[] =>
  prev.at(-1)?.role === role ? [...prev.slice(0, -1), { role, text }] : [...prev, { role, text }]
