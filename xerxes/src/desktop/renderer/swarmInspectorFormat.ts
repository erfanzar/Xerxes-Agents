// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { clip, isPlainObject } from '../../client/wireSchema.js'

export interface CleanedInspectorPrompt { readonly text: string; readonly isSystemWake: boolean }
export interface FormattedInspectorToolResult {
  readonly summary: string; readonly body: string; readonly collapsible: boolean; readonly isJson: boolean
}

const LEADING_AGY_TIMESTAMPS_RE = /^(?:\s*(?:Created|Completed)\s+At:\s*[^\r\n]*(?:\r?\n|$))+/i

export const stripAgyToolTimestampBoilerplate = (raw: string): string =>
  raw.replace(LEADING_AGY_TIMESTAMPS_RE, '').trim()

export function stripInspectorSystemEnvelope(raw: string): CleanedInspectorPrompt {
  const trimmed = raw.trim()
  if (!trimmed) return { text: '', isSystemWake: false }
  let text = trimmed
  const hadSystemTag = /^<SYSTEM_MESSAGE>/i.test(text)
  if (hadSystemTag) {
    const closed = /^<SYSTEM_MESSAGE>\s*([\s\S]*?)\s*<\/SYSTEM_MESSAGE>$/i.exec(text)
    text = (closed ? closed[1] ?? '' : text.replace(/^<SYSTEM_MESSAGE>\s*/i, '').replace(/\s*<\/SYSTEM_MESSAGE>\s*$/i, '')).trim()
    const idx = text.indexOf('content=')
    if (idx >= 0 && /^\[Message\]/i.test(text)) text = text.slice(idx + 8).trim()
  }
  if (/^<USER_REQUEST>/i.test(text)) {
    const closed = /^<USER_REQUEST>\s*([\s\S]*?)\s*<\/USER_REQUEST>$/i.exec(text)
    text = (closed ? closed[1] ?? '' : text.replace(/^<USER_REQUEST>\s*/i, '').replace(/\s*<\/USER_REQUEST>\s*$/i, '')).trim()
  }
  return {
    text,
    isSystemWake: hadSystemTag || /^\[(?:board|swarm)\]\s/i.test(text) || /^The following is a <SYSTEM_MESSAGE>/i.test(trimmed),
  }
}

function tryParseJson(value: string): unknown {
  const t = value.trim()
  if (!t || (t[0] !== '{' && t[0] !== '[')) return undefined
  try { return JSON.parse(t) as unknown } catch { return undefined }
}

const clipInline = (text: string, max: number): string => clip(text.replace(/\s+/g, ' ').trim(), max)

export function formatInspectorToolResult(toolName: string | undefined, rawText: string): FormattedInspectorToolResult {
  const cleaned = stripAgyToolTimestampBoilerplate(rawText)
  if (!cleaned) return { summary: '(empty output)', body: '', collapsible: false, isJson: false }
  const tool = (toolName ?? '').trim().toLowerCase()
  const parsed = tryParseJson(cleaned)
  const obj = isPlainObject(parsed) ? parsed : null

  if (obj && (tool === 'read_board' || tool === 'swarm_read' || Array.isArray(obj.messages))) {
    const messages = Array.isArray(obj.messages) ? obj.messages : []
    const head = typeof obj.head === 'number' ? obj.head : undefined
    if (messages.length === 0) {
      return { summary: head !== undefined ? `No new board messages · head #${head}` : 'No new board messages', body: '', collapsible: false, isJson: false }
    }
    const lines = messages.flatMap(raw => {
      if (!isPlainObject(raw)) return []
      const seq = typeof raw.seq === 'number' || typeof raw.seq === 'string' ? `#${raw.seq}` : ''
      const agent = typeof raw.agent === 'string' && raw.agent ? `@${raw.agent}` : ''
      const text = typeof raw.text === 'string' ? raw.text.trim() : ''
      const header = [seq, agent].filter(Boolean).join(' ')
      return [header ? `${header}: ${text}` : text]
    })
    const first = isPlainObject(messages[0]) ? messages[0] : null
    const seqPart = messages.length === 1 && first && (typeof first.seq === 'number' || typeof first.seq === 'string')
      ? ` (#${first.seq}${typeof first.agent === 'string' && first.agent ? ` from @${first.agent}` : ''})`
      : ''
    const summary = `Read ${messages.length} board message${messages.length === 1 ? '' : 's'}${seqPart}${head !== undefined ? ` · head #${head}` : ''}`
    return { summary, body: lines.join('\n\n'), collapsible: true, isJson: false }
  }

  if (obj && (tool === 'post_board' || tool === 'swarm_post')) {
    const seq = obj.seq ?? obj.message_seq
    if (typeof seq === 'number' || typeof seq === 'string') {
      return { summary: `Posted #${seq}`, body: JSON.stringify(obj, null, 2), collapsible: false, isJson: true }
    }
  }

  if (parsed !== undefined) {
    const pretty = JSON.stringify(parsed, null, 2)
    const keys = obj ? Object.keys(obj) : []
    const summary = obj
      ? typeof obj.message === 'string' && obj.message.trim() ? clipInline(obj.message, 120)
        : typeof obj.status === 'string' && obj.status.trim() ? `status: ${obj.status}`
          : keys.length > 0 ? `{ ${keys.slice(0, 4).join(', ')}${keys.length > 4 ? ', …' : ''} }` : '{}'
      : Array.isArray(parsed) ? `${parsed.length} item${parsed.length === 1 ? '' : 's'}` : clipInline(cleaned, 120)
    return { summary, body: pretty, collapsible: pretty.length > 140 || pretty.includes('\n'), isJson: true }
  }

  const collapsible = cleaned.length > 260 || cleaned.split(/\r?\n/).length > 4
  return { summary: collapsible ? clipInline(cleaned, 120) : cleaned, body: cleaned, collapsible, isJson: false }
}

export function formatInspectorToolArgs(rawArgs: string): string {
  const trimmed = rawArgs.trim()
  if (!trimmed) return ''
  const parsed = tryParseJson(trimmed)
  return parsed !== undefined ? JSON.stringify(parsed, null, 2) : trimmed
}
