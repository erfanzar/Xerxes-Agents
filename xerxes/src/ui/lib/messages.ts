// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { MAX_HISTORY } from '../config/limits.js'
import type { Msg, Role } from '../types.js'

import {
  appendToolShelfMessage,
  type TrailDetailVisibility,
  trailHasRenderableContent,
  trailHasVisibleContent
} from './liveProgress.js'

const COMPACTION_NOTICE_RE = /^(?:Auto-compacted\b|Compacted\s+\d+\s+message|Conversation compacted\b|Context compacted\b)/
const COMPACTION_FAIL_RE = /\b(?:fail(?:ed|ure)?|error|could not|unable|aborted|cancelled|canceled)\b/i
const COMPACTION_GENERIC_RE = /^(?:Compaction ended\.?|Conversation compacted)$/i

function isCompactionDivider(msg: Msg | undefined): boolean {
  if (!msg) return false
  if (msg.kind === 'compaction') return true
  if (msg.role !== 'system' || msg.kind) return false
  const text = msg.text.trim()
  return COMPACTION_NOTICE_RE.test(text) && !COMPACTION_FAIL_RE.test(text)
}

export const appendTranscriptMessage = (prev: Msg[], msg: Msg): Msg[] => {
  if (isCompactionDivider(msg)) {
    const normalized: Msg = msg.kind === 'compaction' ? msg : { ...msg, kind: 'compaction' }
    const last = prev[prev.length - 1]
    if (isCompactionDivider(last)) {
      // Collapse back-to-back compaction notices (e.g. status_update "Compaction ended."
      // followed by the richer "Auto-compacted N message(s)..." notification or /compact
      // RPC summary) into a single hairline divider, preferring the richer text.
      const prevText = last!.text.trim()
      const nextText = normalized.text.trim()
      const chosen = !COMPACTION_GENERIC_RE.test(nextText) || COMPACTION_GENERIC_RE.test(prevText)
        ? normalized
        : { ...last!, kind: 'compaction' as const }
      return [...prev.slice(0, -1), chosen]
    }
    return [...prev, normalized]
  }
  return appendToolShelfMessage(prev, msg)
}

/** Bound local rendering work while preserving the session metadata row. */
export const capTranscriptHistory = (items: Msg[], max = MAX_HISTORY): Msg[] => {
  const limit = Number.isFinite(max) ? Math.max(1, Math.floor(max)) : MAX_HISTORY

  if (items.length <= limit) {
    return items
  }

  if (items[0]?.kind === 'intro') {
    return limit === 1 ? [items[0]] : [items[0], ...items.slice(-(limit - 1))]
  }

  return items.slice(-limit)
}

/** Roll back one optimistic row without deleting an older equal-text turn. */
export const removeTranscriptMessage = (prev: readonly Msg[], target: Msg): Msg[] =>
  prev.filter(message => message !== target)

/**
 * Native skill slash commands submit their model turn inside the daemon. Turn
 * the optimistic slash bookkeeping row into the authored user row without
 * duplicating it; direct handler calls still receive one visible user row.
 */
export const promoteSlashToUserMessage = (prev: readonly Msg[], command: string): Msg[] => {
  for (let index = prev.length - 1; index >= 0; index -= 1) {
    const item = prev[index]

    if (item?.kind === 'slash' && item.text === command) {
      const next = [...prev]

      next[index] = { role: 'user', text: command }

      return next
    }
  }

  return [...prev, { role: 'user', text: command }]
}

/**
 * The intro is a startup-only screen. Keep it in local session state for
 * metadata refreshes, but omit it as soon as the transcript has real content.
 * A slash row only records a local command dispatch, while a config row is a
 * successful local preference change. Neither is conversation content on its
 * own, so opening a picker or selecting a model must leave the startup screen
 * intact until the user actually starts a turn.
 */
export const hasTranscriptContent = (items: readonly Msg[]): boolean =>
  items.some(
    item =>
      item.kind !== 'config' &&
      item.kind !== 'intro' &&
      item.kind !== 'slash' &&
      (item.kind !== 'trail' || trailHasRenderableContent(item))
  )

export const visibleTranscriptMessages = (items: readonly Msg[]): Msg[] => {
  const renderable = (item: Msg) => item.kind !== 'trail' || trailHasRenderableContent(item)

  if (!hasTranscriptContent(items)) {
    return items.filter(item => item.kind !== 'config' && item.kind !== 'slash' && renderable(item))
  }

  return items.filter(item => item.kind !== 'intro' && renderable(item))
}

/** Remove detail trails that are invisible in the current /details mode. */
export const visibleTranscriptDetails = (items: readonly Msg[], visibility: TrailDetailVisibility): Msg[] =>
  items.filter(item => item.kind !== 'trail' || trailHasVisibleContent(item, visibility))

export const upsert = (prev: Msg[], role: Role, text: string): Msg[] =>
  prev.at(-1)?.role === role ? [...prev.slice(0, -1), { role, text }] : [...prev, { role, text }]
