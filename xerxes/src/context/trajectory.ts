// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { safePrefixEnd, safeSuffixStart } from './failureSalientPreview.js'
import { firstText, hasFailureFlag, isRecord, stableJson } from './shared.js'

export interface TrajectoryMessage {
  readonly role?: string; readonly content?: unknown; readonly tool_calls?: unknown
  readonly tool_call_id?: unknown; readonly is_error?: unknown; readonly isError?: unknown
  readonly status?: unknown; readonly ok?: unknown
}
export type TrajectoryStep =
  | { readonly type: 'user'; readonly text: string }
  | { readonly type: 'assistant'; readonly text: string }
  | { readonly type: 'action'; readonly tool: string; readonly callId: string; readonly args: string; readonly pinnedChars?: number }
  | { readonly type: 'observation'; readonly callId: string; readonly text: string; readonly originalChars: number; readonly clipped: boolean }
  | { readonly type: 'error'; readonly callId?: string; readonly text: string }
export interface TrajectoryRenderOptions {
  readonly maxChars?: number; readonly maxObservationChars?: number
  readonly maxArgumentChars?: number; readonly maxErrorChars?: number
}

const safeJson = (v: unknown): string => stableJson(v, x => `[unserializable value: ${String(x)}]`)
const renderCallId = (id: string | undefined): string => (id ? ` call_id=${safeJson(id)}` : '')

export function trajectorySteps(messages: readonly TrajectoryMessage[]): TrajectoryStep[] {
  if (!Array.isArray(messages)) throw new TypeError('trajectory messages must be an array')
  const steps: TrajectoryStep[] = []
  for (let i = 0; i < messages.length; i += 1) {
    const m = messages[i]
    if (!isRecord(m)) throw new TypeError(`trajectory message ${i} must be an object`)
    if (m.role !== undefined && typeof m.role !== 'string') throw new TypeError(`trajectory message ${i} role must be a string`)
    if (m.role === 'tool' || m.role === 'error') { steps.push(resultStep(m, firstText(m.tool_call_id), m.role === 'error')); continue }
    const start = steps.length
    const parts = Array.isArray(m.content) ? m.content : [m.content]
    let text: string[] = []
    const flush = () => { if (text.length) { steps.push(textStep(m.role, text.join('\n'))); text = [] } }
    for (const p of parts) {
      if (isRecord(p) && p.type === 'tool_use') { flush(); steps.push(actionStep(p)) }
      else if (isRecord(p) && p.type === 'tool_result') { flush(); steps.push(resultStep(p, firstText(p.tool_use_id, p.tool_call_id))) }
      else if (p !== undefined) text.push(contentText(p))
    }
    flush()
    if (m.tool_calls != null) {
      if (Array.isArray(m.tool_calls)) steps.push(...m.tool_calls.map(actionStep))
      else steps.push(textStep(m.role, `tool_calls=${safeJson(m.tool_calls)}`))
    }
    if (steps.length === start) steps.push(textStep(m.role, ''))
  }
  return steps
}

export function renderTrajectory(messages: readonly TrajectoryMessage[], options: TrajectoryRenderOptions = {}): string {
  const steps = trajectorySteps(messages)
  const resultIds = new Set<string>()
  for (const s of steps) if ((s.type === 'observation' || s.type === 'error') && s.callId) resultIds.add(s.callId)
  const obsChars = options.maxObservationChars ?? 2_000
  const rendered = steps.map(s => {
    if (s.type === 'user') return `[USER] ${s.text}`
    if (s.type === 'assistant') return `[ASSISTANT] ${s.text}`
    if (s.type === 'action') {
      // Path-like arguments render first and are never clipped; the clip budget applies to what follows them.
      const argChars = options.maxArgumentChars ?? 200
      const p = previewText(s.args, s.pinnedChars && Number.isFinite(argChars) && argChars > 0 ? s.pinnedChars + argChars : argChars, 'argument')
      return `[ACTION] ${s.tool}(${p.text})${renderCallId(s.callId)}${!s.callId || !resultIds.has(s.callId) ? ' (no result in this slice)' : ''}${p.note}`
    }
    const p = previewText(s.text, s.type === 'error' ? options.maxErrorChars ?? obsChars : obsChars, 'observation')
    return `[${s.type === 'error' ? 'ERROR' : 'OBSERVATION'}]${renderCallId(s.callId)} ${p.text}${p.note}`
  })
  return clipTranscript(rendered, options.maxChars)
}

const textStep = (role: unknown, text: string): TrajectoryStep =>
  role === 'assistant' ? { type: 'assistant', text } : { type: 'user', text: role === undefined || role === 'user' ? text : `[source role=${safeJson(role)}] ${text}` }

function actionStep(call: unknown): TrajectoryStep {
  if (!isRecord(call)) return { type: 'action', tool: 'unknown_tool', callId: '', args: safeJson(call) }
  const fn = isRecord(call.function) ? call.function : undefined
  const tool = firstText(fn?.name, call.name, call.tool_name)
  const rawArgs = [fn?.arguments, call.arguments, call.input, call.args].find(v => v !== undefined)
  let args = !tool ? safeJson(call) : ''
  let pinnedChars = 0
  if (tool && rawArgs !== undefined) {
    let value: unknown = rawArgs; let parsed = typeof rawArgs !== 'string'
    if (typeof rawArgs === 'string') { try { value = JSON.parse(rawArgs); parsed = true } catch { args = rawArgs } }
    if (parsed) ({ args, pinnedChars } = renderArgs(value))
  }
  return { type: 'action', tool: tool || 'unknown_tool', callId: firstText(call.id, call.tool_call_id), args, ...(pinnedChars > 0 ? { pinnedChars } : {}) }
}

const PATH_ARG_KEYS = new Set([
  'file_path', 'path', 'paths', 'notebook_path', 'output_path', 'destination', 'source', 'repo_path',
  'cwd', 'workdir', 'directory', 'directory_path', 'url', 'feed_url',
])
const MAX_PINNED_ARG_CHARS = 1_000

/** Stable JSON with path-like keys first; reports how many leading chars those keys occupy. */
function renderArgs(value: unknown): { args: string; pinnedChars: number } {
  if (!isRecord(value)) return { args: safeJson(value), pinnedChars: 0 }
  const keys = Object.keys(value).sort()
  const isPinned = (k: string) => PATH_ARG_KEYS.has(k) && (typeof value[k] === 'string' || Array.isArray(value[k])) && safeJson(value[k]).length <= MAX_PINNED_ARG_CHARS
  const pinned = keys.filter(isPinned)
  if (!pinned.length) return { args: safeJson(value), pinnedChars: 0 }
  const entry = (k: string) => `${JSON.stringify(k)}:${safeJson(value[k])}`
  const head = `{${pinned.map(entry).join(',')}`
  const rest = keys.filter(k => !isPinned(k) && value[k] !== undefined)
  return { args: rest.length ? `${head},${rest.map(entry).join(',')}}` : `${head}}`, pinnedChars: head.length + 1 }
}

function resultStep(result: Record<string, unknown>, callId: string, forceError = false): TrajectoryStep {
  const text = contentText(result.content)
  if (forceError || hasFailureFlag(result) || (isRecord(result.content) && hasFailureFlag(result.content)) || text.trimStart().startsWith('Tool execution failed:') || jsonFailed(text)) {
    return { type: 'error', ...(callId ? { callId } : {}), text }
  }
  return { type: 'observation', callId, text, originalChars: text.length, clipped: false }
}

function jsonFailed(text: string): boolean {
  try { const p: unknown = JSON.parse(text); return isRecord(p) && hasFailureFlag(p) } catch { return false }
}

function contentText(c: unknown): string {
  if (typeof c === 'string') return c
  if (c === undefined) return ''
  if (Array.isArray(c)) return c.map(contentText).join('\n')
  if (isRecord(c)) {
    if (c.type === 'image' || c.type === 'image_url' || c.type === 'input_image') return '[image omitted]'
    if (typeof c.text === 'string' && (c.type === 'text' || c.type === 'input_text' || Object.keys(c).length === 1)) return c.text
  }
  return safeJson(c)
}

function previewText(text: string, maxChars: number, kind: 'argument' | 'observation'): { readonly text: string; readonly note: string } {
  if (!Number.isFinite(maxChars) || maxChars <= 0 || text.length <= maxChars) return { text, note: '' }
  const end = safePrefixEnd(text, Math.floor(maxChars))
  const note = kind === 'argument'
    ? `[argument preview clipped by the renderer: showing ${end} of ${text.length} chars; original arguments unchanged]`
    : `[preview clipped by the renderer: showing ${end} of ${text.length} chars; the tool's real output was not clipped by the renderer]`
  return { text: text.slice(0, end), note: `\n${note}` }
}

function clipTranscript(steps: readonly string[], maxChars: number | undefined): string {
  const text = steps.join('\n')
  if (maxChars === undefined || !Number.isFinite(maxChars) || maxChars <= 0 || text.length <= maxChars) return text
  const spans: Array<{ start: number; end: number }> = []
  let off = 0
  for (const s of steps) { spans.push({ start: off, end: off + s.length }); off += s.length + 1 }
  let avail = Math.max(2, Math.floor(maxChars))
  for (;;) {
    const headEnd = safePrefixEnd(text, Math.ceil(avail / 2))
    const tailStart = safeSuffixStart(text, text.length - Math.floor(avail / 2))
    let whole = 0; let partial = 0
    for (const sp of spans) {
      if (sp.start >= headEnd && sp.end <= tailStart) whole += 1
      else if (sp.start < tailStart && sp.end > headEnd) partial += 1
    }
    const marker = `\n[transcript truncated by the renderer: omitted ${tailStart - headEnd} of ${text.length} chars; ${whole} whole steps omitted, ${partial} steps partially clipped of ${steps.length} total; partial steps are renderer previews, not incomplete tool output]\n`
    const clipped = text.slice(0, headEnd) + marker + text.slice(tailStart)
    if (clipped.length <= maxChars || avail <= 2) return clipped
    avail = Math.max(2, avail - Math.ceil(clipped.length - maxChars))
  }
}
