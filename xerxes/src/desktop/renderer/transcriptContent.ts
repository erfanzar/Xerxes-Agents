// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

const TURN_CONTEXT = /^\s*<turn-context>[\s\S]*?<\/turn-context>\s*/
const LEGACY_RETRY = /^Continue\. Your previous reply was cut off by an error \(/
const STEER_PREFIX = /^\[(?:mid-turn steer from user|steer from [^\]\r\n]+?(?: saved for next turn)?)\](?:\r?\n|$)/

export const withoutTurnContext = (text: string): string => text.replace(TURN_CONTEXT, '')

export function isLegacyHarnessPrompt(text: string): boolean {
  const head = text.trimStart()
  if (/^Goal round \d+\/(?:\d+|unlimited) — /.test(head)) return true
  const body = head.startsWith('<system-reminder>') ? head.slice(17).trimStart() : head
  return /^\[(?:sub-agent events|restored context|tools now available|files changed outside this session|todo list|Workspace guard|Objective gate)\]/.test(body)
}

const shownUserText = (t: string): string => { const c = withoutTurnContext(t); return LEGACY_RETRY.test(c) ? 'Continue' : c }
const cleanUser = (t: string): string => shownUserText(t).replace(STEER_PREFIX, '')

// A literal "[image omitted: …]" in a user's prompt is still ordinary text.
export function deferredImageRef(part: unknown): string | undefined {
  if (!part || typeof part !== 'object') return undefined
  const { type, xerxes_image_ref: ref } = part as Record<string, unknown>
  return type === 'text' && typeof ref === 'string' && /^[1-9]\d{0,7}-[a-f0-9]{64}$/.test(ref) ? ref : undefined
}

export function transcriptContent(message: Record<string, unknown>): unknown {
  if (message.role !== 'user') return message.content
  let override: string | undefined
  for (const s of [message.text, message.displayText]) { if (typeof s === 'string' && s.trim()) { override = shownUserText(s); break } }
  if (Array.isArray(message.content)) {
    const hasMedia = message.content.some(p => p && typeof p === 'object' && ((p as { type?: unknown }).type !== 'text' || deferredImageRef(p)))
    if (hasMedia) {
      let replaced = false
      const mapped = message.content.map(p => {
        if (deferredImageRef(p)) return p
        if (p && typeof p === 'object' && typeof (p as { text?: unknown }).text === 'string') {
          if (override !== undefined && !replaced) { replaced = true; return { ...p, text: override } }
          return { ...p, text: cleanUser((p as { text: string }).text) }
        }
        return p
      })
      return override !== undefined && !replaced ? [{ type: 'text', text: override }, ...mapped] : mapped
    }
    if (override !== undefined) return override
    return message.content.map(p => (p && typeof p === 'object' && typeof (p as { text?: unknown }).text === 'string' ? { ...p, text: cleanUser((p as { text: string }).text) } : p))
  }
  if (override !== undefined) return override
  return typeof message.content === 'string' ? cleanUser(message.content) : message.content
}
