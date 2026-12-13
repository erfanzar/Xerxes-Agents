// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Browser-pure tool formatting, truncated-JSON arg recovery, and structured diff utilities (`types: []` safe). */

import { clip, compactObj, isPlainObject, str, trimStr } from './wireSchema.js'

export interface StructuredDiffPayload { readonly path: string; readonly oldText?: string; readonly newText?: string }

export type ToolContentBlock =
  | { readonly type: 'text'; readonly text: string }
  | { readonly type: 'image'; readonly data: string; readonly mime_type: string; readonly uri?: string }
  | { readonly type: 'audio'; readonly data: string; readonly mime_type: string }
  | { readonly type: 'resource'; readonly uri: string; readonly mime_type?: string; readonly text?: string; readonly blob?: string }
  | { readonly type: 'resource_link'; readonly uri: string; readonly name?: string; readonly title?: string; readonly description?: string; readonly mime_type?: string }
  | { readonly type: 'terminal'; readonly terminal_id: string }

export const MAX_TOOL_DETAIL_CHARS = 65_536
const EDIT_TOOLS = new Set(['fileedittool', 'editfile', 'writefile', 'appendfile'])
const JSON_ESCAPES: Readonly<Record<string, string>> = { '"': '"', '\\': '\\', '/': '/', n: '\n', r: '\r', t: '\t', b: '\b', f: '\f' }

export const normalizeToolName = (name: unknown): string =>
  typeof name === 'string' ? (name.split(/[.:/]/).pop() ?? name).trim().toLowerCase().replace(/[\s_-]+/g, '') : ''

export const isEditTool = (name: unknown): boolean => EDIT_TOOLS.has(normalizeToolName(name))

export function toolVerbOf(name: unknown): string {
  const raw = typeof name === 'string' ? name : ''
  const tail = (raw.split(/[.:]/).pop() ?? raw).replace(/tool$/i, '')
  return tail.replace(/([a-z0-9])([A-Z])/g, '$1 $2').toLowerCase().trim() || raw.toLowerCase()
}

export function humanToolName(name: string): string {
  const tail = (name.split(/[.:]/).pop() ?? name).replace(/Tool$/, '').replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/[_-]+/g, ' ').trim()
  return tail ? tail.charAt(0).toUpperCase() + tail.slice(1).toLowerCase() : 'Tool'
}

export function formatDurationMs(ms: number | undefined): string {
  if (ms === undefined || !Number.isFinite(ms) || ms < 0) return ''
  if (ms < 1000) return `${Math.round(ms)}ms`
  const s = ms / 1000
  if (s < 10) return `${s.toFixed(1)}s`
  if (s < 60) return `${Math.round(s)}s`
  const whole = Math.round(s)
  return `${Math.floor(whole / 60)}m ${String(whole % 60).padStart(2, '0')}s`
}

export const capToolDetail = (value: string, limit = MAX_TOOL_DETAIL_CHARS): string =>
  value.length <= limit ? value : `${value.slice(0, limit)}\n… (truncated, ${Math.max(1, Math.round(value.length / 1024))} KB total)`

export function parseTruncatedJsonObject(raw: string): Record<string, unknown> {
  const out: Record<string, unknown> = {}, len = raw.length
  let i = 0
  const skipWs = (): void => { while (i < len && /\s/.test(raw[i]!)) i += 1 }
  skipWs()
  if (raw[i] !== '{') return out
  i += 1
  const readStr = (allowPartial: boolean): string | null => {
    if (raw[i] !== '"') return null
    i += 1
    let acc = ''
    while (i < len) {
      const ch = raw[i]!
      if (ch === '"') { i += 1; return acc }
      if (ch === '\\') {
        if (i + 1 >= len) { i = len; return allowPartial ? acc : null }
        const esc = raw[i + 1]!
        if (esc === 'u' && i + 5 < len && /^[0-9a-fA-F]{4}$/.test(raw.slice(i + 2, i + 6))) {
          acc += String.fromCharCode(parseInt(raw.slice(i + 2, i + 6), 16)); i += 6; continue
        }
        acc += JSON_ESCAPES[esc] ?? esc; i += 2; continue
      }
      acc += ch; i += 1
    }
    return allowPartial ? acc.replace(/…$/, '').trimEnd() : null
  }
  const skipNested = (): boolean => {
    let depth = 0, inStr = false
    while (i < len) {
      const ch = raw[i]!
      if (inStr) { i += ch === '\\' ? 2 : 1; if (ch === '"') inStr = false; continue }
      if (ch === '"') { inStr = true; i += 1; continue }
      if (ch === '{' || ch === '[') depth += 1
      else if (ch === '}' || ch === ']') { if (--depth === 0) { i += 1; return true } }
      i += 1
    }
    return false
  }
  while (i < len) {
    skipWs()
    if (i >= len || raw[i] === '}') break
    if (raw[i] === ',') { i += 1; continue }
    const key = readStr(false)
    if (key === null) break
    skipWs()
    if (raw[i] !== ':') break
    i += 1; skipWs()
    if (i >= len) break
    const ch = raw[i]!
    if (ch === '"') { const v = readStr(true); if (v) out[key] = v }
    else if (raw.startsWith('true', i)) { out[key] = true; i += 4 }
    else if (raw.startsWith('false', i)) { out[key] = false; i += 5 }
    else if (raw.startsWith('null', i)) { out[key] = null; i += 4 }
    else if (ch === '-' || (ch >= '0' && ch <= '9')) {
      const s = i
      while (i < len && /[0-9eE.+\-]/.test(raw[i]!)) i += 1
      const n = Number(raw.slice(s, i))
      if (Number.isFinite(n)) out[key] = n
    } else if (ch === '{' || ch === '[') { if (!skipNested()) break }
    else break
  }
  return out
}

export function parseToolArgs(args: unknown): Record<string, unknown> {
  if (typeof args === 'string') {
    const trimmed = args.trim()
    if (!trimmed) return {}
    try { const parsed = JSON.parse(trimmed) as unknown; if (isPlainObject(parsed)) return parsed }
    catch { if (trimmed.startsWith('{')) return parseTruncatedJsonObject(trimmed) }
    return {}
  }
  return isPlainObject(args) ? args : {}
}

export const splitDiffLines = (text: string): string[] => (text ? text.replace(/\r\n/g, '\n').replace(/\n$/, '').split('\n') : [])

export function trimmedChangedLines(before: string, after: string, contextLines = 0): { readonly before: readonly string[]; readonly after: readonly string[] } {
  const a = splitDiffLines(before), b = splitDiffLines(after)
  let prefix = 0, suffix = 0
  const maxPrefix = Math.min(a.length, b.length)
  while (prefix < maxPrefix && a[prefix] === b[prefix]) prefix += 1
  if (prefix === a.length && prefix === b.length) return { before: [], after: [] }
  const maxSuffix = Math.min(a.length - prefix, b.length - prefix)
  while (suffix < maxSuffix && a[a.length - 1 - suffix] === b[b.length - 1 - suffix]) suffix += 1
  const ctx = Math.max(0, Math.floor(contextLines)), start = Math.max(0, prefix - ctx)
  return { before: a.slice(start, Math.min(a.length, a.length - suffix + ctx)), after: b.slice(start, Math.min(b.length, b.length - suffix + ctx)) }
}

export function parseStructuredDiff(value: unknown): StructuredDiffPayload | null {
  if (!isPlainObject(value)) return null
  const path = trimStr(value.path) ?? ''
  const oldText = typeof value.old_text === 'string' ? value.old_text : typeof value.oldText === 'string' ? value.oldText : undefined
  const newText = typeof value.new_text === 'string' ? value.new_text : typeof value.newText === 'string' ? value.newText : undefined
  return !path && oldText === undefined && newText === undefined ? null : { path, ...compactObj({ oldText, newText }) }
}

export function parseStructuredDiffs(diffsValue: unknown, singleDiffValue?: unknown): readonly StructuredDiffPayload[] {
  const out: StructuredDiffPayload[] = []
  if (Array.isArray(diffsValue)) for (const e of diffsValue) { const p = parseStructuredDiff(e); if (p) out.push(p) }
  if (out.length === 0 && singleDiffValue !== undefined) { const s = parseStructuredDiff(singleDiffValue); if (s) out.push(s) }
  return out
}

export function firstLocationPath(locations: unknown): string {
  if (!Array.isArray(locations)) return ''
  for (const e of locations) if (isPlainObject(e)) { const p = trimStr(e.path); if (p) return p }
  return ''
}

export function parseToolContentBlocks(value: unknown): readonly ToolContentBlock[] {
  if (!Array.isArray(value)) return []
  const out: ToolContentBlock[] = []
  const mime = (src: Record<string, unknown>) => trimStr(src.mime_type) ?? trimStr(src.mimeType)
  for (const raw of value) {
    if (!isPlainObject(raw)) continue
    const type = (trimStr(raw.type) ?? '').toLowerCase()
    if (type === 'text' && typeof raw.text === 'string') out.push({ type: 'text', text: raw.text })
    else if (type === 'image' || type === 'audio') {
      const data = str(raw.data) ?? '', mimeType = mime(raw) ?? ''
      if (data && mimeType) out.push(type === 'image' ? { type, data, mime_type: mimeType, ...compactObj({ uri: trimStr(raw.uri) }) } : { type, data, mime_type: mimeType })
    } else if (type === 'resource') {
      const n = isPlainObject(raw.resource) ? raw.resource : raw, uri = trimStr(n.uri)
      if (uri) out.push({ type, uri, ...compactObj({ mime_type: mime(n), text: typeof n.text === 'string' ? n.text : undefined, blob: typeof n.blob === 'string' ? n.blob : undefined }) })
    } else if (type === 'resource_link') {
      const uri = trimStr(raw.uri)
      if (uri) out.push({ type, uri, ...compactObj({ name: trimStr(raw.name), title: trimStr(raw.title), description: trimStr(raw.description), mime_type: mime(raw) }) })
    } else if (type === 'terminal') {
      const terminal_id = trimStr(raw.terminal_id) ?? trimStr(raw.terminalId)
      if (terminal_id) out.push({ type, terminal_id })
    }
  }
  return out
}

export function editStatsOf(name: unknown, args: unknown, structuredDiff?: unknown, locations?: unknown): { readonly path: string; readonly adds: number; readonly dels: number; readonly isNew: boolean } | null {
  const parsedDiff = parseStructuredDiff(structuredDiff)
  if (!isEditTool(name) && !parsedDiff) return null
  const parsed = parseToolArgs(args)
  const path = trimStr(parsed.file_path) ?? trimStr(parsed.path) ?? trimStr(parsed.Path) ?? parsedDiff?.path ?? firstLocationPath(locations)
  if (!path) return null
  const pickStr = (keys: readonly string[]) => { for (const k of keys) if (typeof parsed[k] === 'string') return parsed[k] as string; return undefined }
  const argOld = pickStr(['old_string', 'Target', 'old_text', 'oldText']), argNew = pickStr(['new_string', 'Replacement', 'new_text', 'newText', 'content', 'Content'])
  const hasArg = argOld !== undefined || argNew !== undefined
  const oldText = hasArg ? argOld : parsedDiff?.oldText, newText = hasArg ? argNew : parsedDiff?.newText
  const isNew = normalizeToolName(name) === 'writefile' && (typeof parsed.edit_mode === 'string' ? parsed.edit_mode : 'search_replace') !== 'search_replace' ? true : !oldText
  if (!hasArg && parsedDiff && !isNew && typeof oldText === 'string' && typeof newText === 'string') {
    const span = trimmedChangedLines(oldText, newText, 0)
    return { path, adds: span.after.length, dels: span.before.length, isNew: false }
  }
  return { path, adds: typeof newText === 'string' && newText.length ? splitDiffLines(newText).length : 0, dels: isNew ? 0 : (typeof oldText === 'string' && oldText.length ? splitDiffLines(oldText).length : 0), isNew }
}

export function toolFailureText(payload: Readonly<Record<string, unknown>>, output = ''): string {
  if (typeof payload.error === 'string' && payload.error) return payload.error
  if (payload.permitted === false) return output || 'Tool permission denied'
  return output.startsWith('Tool execution failed:') ? output : ''
}

export function compactScalarArgs(record: Readonly<Record<string, unknown>>, maxEntries = 3, maxLine = 120): string {
  const parts: string[] = []
  for (const [key, value] of Object.entries(record)) {
    if (typeof value !== 'string' && typeof value !== 'number' && typeof value !== 'boolean') continue
    const text = String(value).replace(/\s+/g, ' ').trim()
    if (!text) continue
    parts.push(`${key}=${clip(text, 40)}`)
    if (parts.length >= maxEntries) break
  }
  return clip(parts.join(' '), maxLine)
}
