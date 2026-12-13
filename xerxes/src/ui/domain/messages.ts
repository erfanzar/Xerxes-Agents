// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { turnOutcomeReason } from '../../types/turnOutcome.js'
import { LONG_MSG } from '../config/limits.js'
import { withoutTurnContext } from '../gatewayAdapter.js'
import { buildToolTrailLine, fmtK } from '../lib/text.js'
import { summarizeToolStartDisplay } from '../lib/toolStartDisplay.js'
import type { Msg, SessionInfo } from '../types.js'

interface ImageMeta { height?: number; token_estimate?: number; width?: number }
interface TranscriptRow { context?: string; duration_s?: number; error?: string; name?: string; outcome?: unknown; role?: string; text?: string; thinking?: string }

export const introMsg = (info: SessionInfo): Msg => ({ info, kind: 'intro', role: 'system', text: '' })

export const imageTokenMeta = (info?: ImageMeta | null) => {
  const { width, height, token_estimate: t } = info ?? {}
  return [width && height ? `${width}x${height}` : '', (t ?? 0) > 0 ? `~${fmtK(t!)} tok` : ''].filter(Boolean).join(' · ')
}

export const attachedImageNotice = (info?: ({ name?: string } & ImageMeta) | null) => {
  const meta = imageTokenMeta(info)
  return `${info?.name ? `📎 Attached image: ${info.name}` : '📎 Attached image'}${meta ? ` · ${meta}` : ''}`
}

export const userDisplay = (text: string) => {
  if (text.length <= LONG_MSG) return text
  const first = text.split('\n')[0]?.trim() ?? ''
  const words = first.split(/\s+/).filter(Boolean)
  const prefix = (words.length > 1 ? words.slice(0, 4).join(' ') : first).slice(0, 80)
  return `${prefix || '(message)'} [long message]`
}

export const toTranscriptMessages = (rows: unknown): Msg[] => {
  if (!Array.isArray(rows)) return []
  const out: Msg[] = []
  let pending: string[] = []
  const flush = () => { if (pending.length) { out.push({ kind: 'trail', role: 'system', text: '', tools: pending }); pending = [] } }

  for (const row of rows) {
    if (!row || typeof row !== 'object') continue
    const { context, duration_s, error, name, role, text, thinking, outcome } = row as TranscriptRow
    const reason = turnOutcomeReason(outcome)
    if (reason) { flush(); out.push({ kind: 'outcome', role: 'assistant', text: '', outcome: reason }); continue }
    if (role === 'tool') {
      if (!name && !context && !error) continue
      const toolName = name ?? 'tool'
      pending.push(buildToolTrailLine(toolName, summarizeToolStartDisplay(toolName, context ?? '').context, Boolean(error), error || undefined, duration_s))
      continue
    }
    if (typeof text !== 'string' || !text.trim()) continue
    if (role === 'assistant') {
      out.push({ role, text, ...(typeof thinking === 'string' && thinking.trim() ? { thinking } : {}), ...(pending.length ? { tools: pending } : {}) })
      pending = []
    } else if (role === 'user' || role === 'system') {
      const displayText = role === 'user' ? withoutTurnContext(text) : text
      if (!displayText.trim()) continue
      flush()
      out.push({ role, text: displayText })
    }
  }
  flush()
  return out
}

export const fmtDuration = (ms: number) => {
  const t = Math.max(0, Math.floor(ms / 1000)), h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60
  return h > 0 ? `${h}h ${m}m` : m > 0 ? `${m}m ${s}s` : `${s}s`
}
