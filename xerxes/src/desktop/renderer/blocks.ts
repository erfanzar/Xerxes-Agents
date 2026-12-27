// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readMadeFiles, type MadeFile } from '../../client/madeFiles.js'
import { readSentToCloud } from '../../client/sentToCloud.js'
import { reflectionNotice, type ReflectionNotice } from './learning.js'
import { deferredImageRef, isLegacyHarnessPrompt, transcriptContent } from './transcriptContent.js'
import { harnessOriginOf, type AgentMember, type Block, type QueueItem, type ToolContentBlock, type ToolDiffEntry, type ToolItem, type TranscriptImage } from './types.js'

interface ToolRun { readonly kind: 'tools'; readonly order: string[]; readonly seen: Set<string> }
interface TextRun { readonly kind: 'text'; text: string }
interface ThinkingRun { readonly kind: 'thinking'; text: string }
type NoticeRun = Omit<Extract<Block, { kind: 'notice' }>, 'id'>
interface ReflectionRun { readonly kind: 'reflection'; readonly reflection: ReflectionNotice }
type Run = ToolRun | TextRun | ThinkingRun | NoticeRun | ReflectionRun

export const MAX_TOOL_DETAIL_CHARS = 65_536

const isRecord = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === 'object' && !Array.isArray(v)
const nonEmptyStr = (v: unknown): string => (typeof v === 'string' && v.trim() ? v.trim() : '')
const strOr = (v: unknown): string => (typeof v === 'string' ? v : '')

export function noticeText(message: string): string {
  if (!message.includes('/runs')) return message.trim()
  return message.split('\n').filter(l => !/^\s*\/runs\s+inspect\s+\S+\s*$/.test(l)).join('\n').trim() || message.trim()
}

function dur(ms: unknown): string {
  if (typeof ms !== 'number' || !Number.isFinite(ms)) return ''
  return ms >= 10_000 ? `${Math.round(ms / 1000)}s` : `${(ms / 1000).toFixed(1)}s`
}

const verbCache = new Map<string, string>()
function verbOf(name: unknown): string {
  const raw = strOr(name)
  if (!raw) return ''
  const cached = verbCache.get(raw)
  if (cached !== undefined) return cached
  const out = (raw.split(/[.:]/).pop() ?? raw).replace(/tool$/i, '').replace(/([a-z0-9])([A-Z])/g, '$1 $2').toLowerCase().trim() || raw.toLowerCase()
  if (verbCache.size < 128) verbCache.set(raw, out)
  return out
}

const ARG_KEYS = ['file_path', 'path', 'Path', 'cmd', 'command', 'CommandLine', 'toolSummary', 'pattern', 'Pattern', 'query', 'Query', 'url', 'skill', 'name']

export function capToolDetail(value: string, limit = MAX_TOOL_DETAIL_CHARS): string {
  return value.length <= limit ? value : `${value.slice(0, limit)}\n… (truncated, ${Math.max(1, Math.round(value.length / 1024))} KB total)`
}

function detailOf(value: unknown, preParsedJson?: unknown): string {
  if (typeof value === 'string') {
    const trimmed = value.trim()
    if (!trimmed) return ''
    if (value.length > MAX_TOOL_DETAIL_CHARS) return capToolDetail(value)
    if (preParsedJson !== undefined) return capToolDetail(JSON.stringify(preParsedJson, null, 2))
    const first = trimmed.charCodeAt(0)
    if (first === 123 || first === 91) { try { return capToolDetail(JSON.stringify(JSON.parse(trimmed) as unknown, null, 2)) } catch { return capToolDetail(value) } }
    return capToolDetail(value)
  }
  if (value === undefined || value === null) return ''
  try { return capToolDetail(JSON.stringify(value, null, 2)) } catch { return capToolDetail(String(value)) }
}

function argOfParsed(rawArgs: unknown, parsed: Readonly<Record<string, unknown>>, structuredDiff?: StructuredDiffPayload | null, locations?: unknown): string {
  const clip = (s: string): string => (s.length > 72 ? `${s.slice(0, 69)}…` : s)
  const cronExpr = nonEmptyStr(parsed.CronExpression) || nonEmptyStr(parsed.cron_expression)
  const durSec = typeof parsed.DurationSeconds === 'number' && Number.isFinite(parsed.DurationSeconds) ? parsed.DurationSeconds
    : typeof parsed.duration_seconds === 'number' && Number.isFinite(parsed.duration_seconds) ? parsed.duration_seconds : null
  if (cronExpr || durSec !== null) {
    const timing = cronExpr || `in ${durSec}s`, prompt = nonEmptyStr(parsed.Prompt) || nonEmptyStr(parsed.prompt)
    return clip(prompt ? `${timing} · ${prompt}` : timing)
  }
  for (let i = 0; i < ARG_KEYS.length; i += 1) { const v = parsed[ARG_KEYS[i]!]; if (typeof v === 'string' && v.trim()) return clip(v) }
  if (structuredDiff?.path) return clip(structuredDiff.path)
  const locPath = firstLocationPath(locations)
  if (locPath) return clip(locPath)
  for (const k in parsed) { const v = parsed[k]; if (typeof v === 'string' && v.trim()) return clip(v); break }
  if (typeof rawArgs === 'string') { const t = rawArgs.trim(); if (t && t.charCodeAt(0) !== 123 && t.charCodeAt(0) !== 91) return clip(t) }
  return ''
}

export function userTextOf(payload: Readonly<Record<string, unknown>>): string { return strOr(payload.user_input) }

const SWARM_WAKE_PATTERN = /^(?:Immortals|Swarm) (?:board #\d+|worker error)\b/
const SWARM_BOARD_WAKE_DETAIL = /^(?:Immortals|Swarm) board #(\d+)\s*\((@[^)]+)\)\s*$/
const SWARM_ERROR_WAKE_DETAIL = /^(?:Immortals|Swarm) worker error\s*\((@[^)]+)\)\s*$/
const LEGACY_BOARD_WAKE_PATTERN = /^\[board\] the latest message is #\d+/
const LEGACY_BOARD_WAKE_DETAIL = /^\[board\] the latest message is #\d+[^\n]*New board message #(\d+) from (@[^\s]+)/

export function isInternalSwarmWakeText(text: string): boolean {
  const t = text.trim()
  return SWARM_WAKE_PATTERN.test(t) || LEGACY_BOARD_WAKE_PATTERN.test(t)
}

export function formatInternalWakeNotice(text: string): string {
  const t = text.trim()
  const b = SWARM_BOARD_WAKE_DETAIL.exec(t)
  if (b) return `Immortals · #${b[1]} from ${b[2]}`
  const e = SWARM_ERROR_WAKE_DETAIL.exec(t)
  if (e) return `Immortals · worker error from ${e[1]}`
  const l = LEGACY_BOARD_WAKE_DETAIL.exec(t)
  return l ? `Immortals · #${l[1]} from ${l[2]}` : t
}

const normToolCache = new Map<string, string>()
export function normalizeToolName(name: unknown): string {
  if (typeof name !== 'string' || !name) return ''
  const cached = normToolCache.get(name)
  if (cached !== undefined) return cached
  const out = (name.split(/[.:/]/).pop() ?? name).trim().toLowerCase().replace(/[\s_-]+/g, '')
  if (normToolCache.size < 128) normToolCache.set(name, out)
  return out
}

export interface StructuredDiffPayload { readonly path: string; readonly oldText?: string; readonly newText?: string }

export function parseStructuredDiff(value: unknown): StructuredDiffPayload | null {
  if (!isRecord(value)) return null
  const path = nonEmptyStr(value.path)
  const oldText = typeof value.old_text === 'string' ? value.old_text : typeof value.oldText === 'string' ? value.oldText : undefined
  const newText = typeof value.new_text === 'string' ? value.new_text : typeof value.newText === 'string' ? value.newText : undefined
  if (!path && oldText === undefined && newText === undefined) return null
  return { path, ...(oldText !== undefined ? { oldText } : {}), ...(newText !== undefined ? { newText } : {}) }
}

const EMPTY_DIFFS: readonly StructuredDiffPayload[] = []

export function parseStructuredDiffs(diffsValue: unknown, singleDiffValue?: unknown): readonly StructuredDiffPayload[] {
  if (diffsValue === undefined && singleDiffValue === undefined) return EMPTY_DIFFS
  const out: StructuredDiffPayload[] = []
  if (Array.isArray(diffsValue)) for (let i = 0; i < diffsValue.length; i += 1) { const p = parseStructuredDiff(diffsValue[i]); if (p) out.push(p) }
  if (out.length === 0 && singleDiffValue !== undefined) { const s = parseStructuredDiff(singleDiffValue); if (s) out.push(s) }
  return out
}

const EMPTY_CONTENT_BLOCKS: readonly ToolContentBlock[] = []

export function parseToolContentBlocks(value: unknown): readonly ToolContentBlock[] {
  if (!Array.isArray(value) || value.length === 0) return EMPTY_CONTENT_BLOCKS
  const out: ToolContentBlock[] = []
  const mime = (r: Record<string, unknown>) => nonEmptyStr(r.mime_type) || nonEmptyStr(r.mimeType)
  for (let i = 0; i < value.length; i += 1) {
    const raw = value[i]
    if (!isRecord(raw)) continue
    const type = nonEmptyStr(raw.type).toLowerCase()
    if (type === 'text' && typeof raw.text === 'string') out.push({ type: 'text', text: raw.text })
    else if (type === 'image' || type === 'audio') {
      const data = strOr(raw.data), mimeType = mime(raw), uri = type === 'image' ? nonEmptyStr(raw.uri) : ''
      if (data && mimeType) out.push(type === 'image' ? { type: 'image', data, mime_type: mimeType, ...(uri ? { uri } : {}) } : { type: 'audio', data, mime_type: mimeType })
    } else if (type === 'resource') {
      const nested = isRecord(raw.resource) ? raw.resource : raw, uri = nonEmptyStr(nested.uri), mimeType = mime(nested)
      if (uri) out.push({ type: 'resource', uri, ...(mimeType ? { mime_type: mimeType } : {}), ...(typeof nested.text === 'string' ? { text: nested.text } : {}), ...(typeof nested.blob === 'string' ? { blob: nested.blob } : {}) })
    } else if (type === 'resource_link') {
      const uri = nonEmptyStr(raw.uri)
      if (!uri) continue
      const name = nonEmptyStr(raw.name), title = nonEmptyStr(raw.title), desc = nonEmptyStr(raw.description), mimeType = mime(raw)
      out.push({ type: 'resource_link', uri, ...(name ? { name } : {}), ...(title ? { title } : {}), ...(desc ? { description: desc } : {}), ...(mimeType ? { mime_type: mimeType } : {}) })
    } else if (type === 'terminal') {
      const terminalId = nonEmptyStr(raw.terminal_id) || nonEmptyStr(raw.terminalId)
      if (terminalId) out.push({ type: 'terminal', terminal_id: terminalId })
    }
  }
  return out
}

function splitDiffLines(text: string): string[] {
  if (!text) return []
  const norm = text.includes('\r') ? text.replace(/\r\n/g, '\n') : text
  return (norm.endsWith('\n') ? norm.slice(0, -1) : norm).split('\n')
}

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

function toToolDiffEntries(diffs: readonly StructuredDiffPayload[]): readonly ToolDiffEntry[] {
  return diffs.map(e => {
    let adds = 0, dels = 0
    if (e.oldText && e.newText) { const span = trimmedChangedLines(e.oldText, e.newText, 0); adds = span.after.length; dels = span.before.length }
    else { adds = e.newText ? splitDiffLines(e.newText).length : 0; dels = e.oldText ? splitDiffLines(e.oldText).length : 0 }
    return { adds, dels, ...(e.path ? { path: e.path } : {}), ...(e.oldText !== undefined ? { old_text: e.oldText } : {}), ...(e.newText !== undefined ? { new_text: e.newText } : {}) }
  })
}

export function firstLocationPath(locations: unknown): string {
  if (!Array.isArray(locations)) return ''
  for (let i = 0; i < locations.length; i += 1) { const e = locations[i]; if (isRecord(e)) { const p = nonEmptyStr(e.path); if (p) return p } }
  return ''
}

const EDIT_TOOLS = new Set(['fileedittool', 'editfile', 'writefile', 'appendfile'])
export function isEditTool(name: unknown): boolean { return EDIT_TOOLS.has(normalizeToolName(name)) }

const ESC_MAP: Record<string, string> = { '"': '"', '\\': '\\', '/': '/', n: '\n', r: '\r', t: '\t', b: '\b', f: '\f' }

function parseTruncatedJsonObject(raw: string): Record<string, unknown> {
  const out: Record<string, unknown> = {}, len = raw.length
  let i = 0
  const skipWs = (): void => { while (i < len && raw.charCodeAt(i) <= 32) i += 1 }
  skipWs()
  if (raw.charCodeAt(i) !== 123) return out
  i += 1
  const readString = (allowUnterminated: boolean): string | null => {
    if (raw.charCodeAt(i) !== 34) return null
    i += 1
    let acc = ''
    while (i < len) {
      const ch = raw[i]!
      if (ch === '"') { i += 1; return acc }
      if (ch === '\\') {
        if (i + 1 >= len) { i = len; return allowUnterminated ? acc : null }
        const esc = raw[i + 1]!
        if (esc === 'u' && i + 5 < len && /^[0-9a-fA-F]{4}$/.test(raw.slice(i + 2, i + 6))) { acc += String.fromCharCode(parseInt(raw.slice(i + 2, i + 6), 16)); i += 6; continue }
        acc += ESC_MAP[esc] ?? esc; i += 2; continue
      }
      acc += ch; i += 1
    }
    return allowUnterminated ? acc.replace(/…$/, '').trimEnd() : null
  }
  const skipNested = (): boolean => {
    let depth = 0, inStr = false
    while (i < len) {
      const ch = raw[i]!
      if (inStr) { i += ch === '\\' ? 2 : 1; if (ch === '"') inStr = false; continue }
      if (ch === '"') { inStr = true; i += 1; continue }
      if (ch === '{' || ch === '[') depth += 1
      else if (ch === '}' || ch === ']') { depth -= 1; if (depth === 0) { i += 1; return true } }
      i += 1
    }
    return false
  }
  while (i < len) {
    skipWs()
    if (i >= len || raw[i] === '}') break
    if (raw[i] === ',') { i += 1; continue }
    const key = readString(false)
    if (key === null) break
    skipWs()
    if (raw[i] !== ':') break
    i += 1; skipWs()
    if (i >= len) break
    const ch = raw[i]!
    if (ch === '"') { const val = readString(true); if (val) out[key] = val }
    else if (raw.startsWith('true', i)) { out[key] = true; i += 4 }
    else if (raw.startsWith('false', i)) { out[key] = false; i += 5 }
    else if (raw.startsWith('null', i)) { out[key] = null; i += 4 }
    else if (ch === '-' || (ch >= '0' && ch <= '9')) {
      const start = i
      while (i < len && /[0-9eE.+\-]/.test(raw[i]!)) i += 1
      const num = Number(raw.slice(start, i))
      if (Number.isFinite(num)) out[key] = num
    } else if (ch === '{' || ch === '[') { if (!skipNested()) break }
    else break
  }
  return out
}

const EMPTY_ARGS: Record<string, unknown> = {}

function parseArgsOnce(args: unknown): { readonly args: Record<string, unknown>; readonly jsonValue?: unknown } {
  if (typeof args === 'string') {
    const t = args.trim()
    if (!t) return { args: EMPTY_ARGS }
    const c0 = t.charCodeAt(0)
    if (c0 === 123 || c0 === 91) {
      try { const p = JSON.parse(t) as unknown; return isRecord(p) ? { args: p, jsonValue: p } : { args: EMPTY_ARGS, jsonValue: p } }
      catch { return { args: c0 === 123 ? parseTruncatedJsonObject(t) : EMPTY_ARGS } }
    }
    return { args: EMPTY_ARGS }
  }
  return isRecord(args) ? { args } : { args: EMPTY_ARGS }
}

export function parseArgs(args: unknown): Record<string, unknown> { return parseArgsOnce(args).args }

function firstStringField(record: Readonly<Record<string, unknown>>, keys: readonly string[]): string | undefined {
  for (let i = 0; i < keys.length; i += 1) { const v = record[keys[i]!]; if (typeof v === 'string') return v }
  return undefined
}

export type EditStats = { path: string; adds: number; dels: number; isNew: boolean }

function editStatsFromParsed(name: unknown, parsed: Readonly<Record<string, unknown>>, parsedDiff: StructuredDiffPayload | null, locations?: unknown): EditStats | null {
  if (!isEditTool(name) && !parsedDiff) return null
  const path = nonEmptyStr(parsed.file_path) || nonEmptyStr(parsed.path) || nonEmptyStr(parsed.Path) || parsedDiff?.path || firstLocationPath(locations)
  if (!path) return null
  const argOld = firstStringField(parsed, ['old_string', 'Target', 'old_text', 'oldText'])
  const argNew = firstStringField(parsed, ['new_string', 'Replacement', 'new_text', 'newText', 'content', 'Content'])
  const hasArgText = argOld !== undefined || argNew !== undefined
  const oldText = hasArgText ? argOld : parsedDiff?.oldText, newText = hasArgText ? argNew : parsedDiff?.newText
  const mode = typeof parsed.edit_mode === 'string' ? parsed.edit_mode : 'search_replace'
  const isNew = normalizeToolName(name) === 'writefile' && mode !== 'search_replace' ? true : !oldText
  if (!hasArgText && parsedDiff && !isNew && typeof oldText === 'string' && typeof newText === 'string') {
    const span = trimmedChangedLines(oldText, newText, 0)
    return { path, adds: span.after.length, dels: span.before.length, isNew: false }
  }
  return {
    path, isNew,
    adds: typeof newText === 'string' && newText.length ? splitDiffLines(newText).length : 0,
    dels: isNew ? 0 : (typeof oldText === 'string' && oldText.length ? splitDiffLines(oldText).length : 0),
  }
}

export function editStatsOf(name: unknown, args: unknown, structuredDiff?: unknown, locations?: unknown): EditStats | null {
  const parsedDiff = parseStructuredDiff(structuredDiff)
  return isEditTool(name) || parsedDiff ? editStatsFromParsed(name, parseArgs(args), parsedDiff, locations) : null
}

export function isAgentRunNotice(payload: Readonly<Record<string, unknown>>): boolean {
  return payload.title === 'Run finished' && typeof payload.body === 'string' && /^agent (succeeded|failed|cancelled|interrupted):/.test(payload.body)
}

const CONTROL_STATE_NOTICE_PATTERNS: readonly RegExp[] = [
  /^Model set to .+$/i, /^Agents:\s*`?(?:off|auto|eager)`?\.?$/i, /^Thinking(?:\s+effort\s+set\s+to)?:\s*`?[^`\n]+`?\.?$/i,
  /^Permission mode:\s*`?(?:accept-all|auto|manual|plan)`?\.?$/i, /^YOLO mode (?:ON|OFF)\.?$/i,
  /^Switched to provider profile\s+`?[^`\n]+`?\.?$/i, /^provider\s+`?[^`\n]+`?\s+(?:saved and activated|deleted)\.?$/i,
]

export function isControlStateNotice(payload: Readonly<Record<string, unknown>>): boolean {
  const sev = String(payload.severity ?? payload.level ?? 'info').toLowerCase()
  if (sev.includes('error') || sev.includes('fatal') || sev.includes('warn')) return false
  const t = (strOr(payload.body) || strOr(payload.message)).trim()
  return Boolean(t) && !t.includes('\n') && CONTROL_STATE_NOTICE_PATTERNS.some(p => p.test(t))
}

export interface ToolPushMeta {
  readonly id: string; readonly args: Readonly<Record<string, unknown>>; readonly diffs: readonly StructuredDiffPayload[]
  readonly stats: EditStats | null; readonly error: string; readonly output: string
}

const UNANSWERED_TOOL = 'Turn ended before a tool result was received'

export class BlockBuilder {
  private blocks: Block[] = []
  private blocksExposed = false
  private batchMode = false
  private seq = 1
  private runs: Run[] = []
  private runIds = new WeakMap<Run, number>()
  private settledRunBlocks = new WeakMap<Run, Block>()
  private cachedSnapshot: readonly Block[] | null = null
  private cachedSnapshotActive: boolean | null = null
  private tools = new Map<string, ToolItem>()
  private toolRunById = new Map<string, ToolRun>()
  private committedTools = new Map<string, { index: number }>()
  private agentsCard: Extract<Block, { kind: 'agents' }> | null = null
  private agentsAnchor: Run | null = null

  setBatchMode(enabled: boolean): void { this.batchMode = enabled }
  private invalidateSnapshot(): void { this.cachedSnapshot = null; this.cachedSnapshotActive = null }
  private nextId(): number { return this.seq++ }
  private ensureMutableBlocks(): Block[] {
    if (this.blocksExposed && !this.batchMode) { this.blocks = this.blocks.slice(); this.blocksExposed = false }
    return this.blocks
  }
  private appendBlock(block: Block): void { this.ensureMutableBlocks().push(block) }

  pushAgents(members: readonly AgentMember[]): void {
    if (members.length === 0 && !this.agentsCard) return
    this.invalidateSnapshot()
    if (this.agentsCard) {
      this.agentsCard = { kind: 'agents', id: this.agentsCard.id, members }
      const committed = this.blocks.findIndex(b => b.id === this.agentsCard!.id)
      if (committed >= 0) this.ensureMutableBlocks()[committed] = this.agentsCard
      return
    }
    this.agentsCard = { kind: 'agents', id: this.nextId(), members }
    this.agentsAnchor = this.runs[this.runs.length - 1] ?? null
  }

  private agentsBlock(): Block | null {
    const card = this.agentsCard
    return !card || this.blocks.some(b => b.id === card.id) ? null : card
  }

  private openRun(kind: 'tools' | 'text' | 'thinking'): Run {
    const last = this.runs[this.runs.length - 1]
    if (last && last.kind === kind) return last
    const run: Run = kind === 'tools' ? { kind: 'tools', order: [], seen: new Set<string>() } : { kind, text: '' }
    this.runIds.set(run, this.nextId())
    this.runs.push(run)
    return run
  }

  private recordToolInRun(run: Run, id: string): void {
    if (run.kind !== 'tools') return
    if (!run.seen.has(id)) { run.seen.add(id); run.order.push(id) }
    this.toolRunById.set(id, run)
  }

  private indexRunningTools(blocks: readonly Block[]): void {
    for (let index = 0; index < blocks.length; index++) {
      const b = blocks[index]!
      if (b.kind !== 'tools' || !b.running) continue
      for (const item of b.items) {
        if (item.state === 'working' && !this.tools.has(item.id)) { this.tools.set(item.id, item); this.committedTools.set(item.id, { index }) }
      }
    }
  }

  private removeCommittedBlock(index: number): void {
    this.blocks = [...this.blocks.slice(0, index), ...this.blocks.slice(index + 1)]
    this.blocksExposed = false
    for (const [id, loc] of this.committedTools) {
      if (loc.index === index) { this.committedTools.delete(id); this.tools.delete(id) }
      else if (loc.index > index) loc.index--
    }
    this.invalidateSnapshot()
  }

  /** Stored history is finalized before we know which calls the live turn still owns. */
  resumeUnansweredTool(index: number | undefined, id: string): boolean {
    if (index === undefined) return false
    const block = this.blocks[index]
    if (block?.kind !== 'tools') return false
    const item = block.items.find(i => i.id === id)
    if (item?.state !== 'failed' || item.error !== UNANSWERED_TOOL) return false
    this.tools.set(id, { ...item, state: 'working', error: '' })
    this.committedTools.set(id, { index })
    this.refreshCommittedTools(index)
    this.invalidateSnapshot()
    return true
  }

  private refreshCommittedTools(index: number): void {
    const block = this.blocks[index]
    if (block?.kind !== 'tools') return
    const items = block.items.map(item => this.committedTools.get(item.id)?.index === index ? this.tools.get(item.id) ?? item : item)
    this.ensureMutableBlocks()[index] = { ...block, items, running: items.some(i => i.state === 'working') }
  }

  private applyToolEvent(mode: 'call' | 'update' | 'result', payload: Readonly<Record<string, unknown>>): ToolPushMeta | undefined {
    const id = mode === 'call' ? (strOr(payload.id) || strOr(payload.tool_call_id) || `t${this.seq++}`) : (strOr(payload.tool_call_id) || strOr(payload.id))
    if (mode === 'update' && !id) return undefined
    const existing = mode === 'call' ? undefined : this.tools.get(id)
    const parsedDiffs = parseStructuredDiffs(payload.diffs, payload.diff), structuredDiff = parsedDiffs[0] ?? null
    const diffEntries = parsedDiffs.length > 0 ? toToolDiffEntries(parsedDiffs) : existing?.diffs
    const incomingBlocks = parseToolContentBlocks(payload.content_blocks ?? payload.contentBlocks)
    const contentBlocks = incomingBlocks.length > 0 ? incomingBlocks : existing?.contentBlocks
    const toolName = existing?.name || strOr(payload.name)
    const title = nonEmptyStr(payload.title) || existing?.title, kind = nonEmptyStr(payload.kind) || existing?.kind

    const rawArgs = mode === 'update' ? (payload.inputs !== undefined ? payload.inputs : payload.arguments) : mode === 'call' ? (payload.arguments ?? payload.inputs) : payload.arguments
    const parsedArgsWrap = rawArgs !== undefined ? parseArgsOnce(rawArgs) : null
    const parsedArgs = parsedArgsWrap ? parsedArgsWrap.args : EMPTY_ARGS
    const inputDetail = rawArgs !== undefined ? detailOf(rawArgs, parsedArgsWrap?.jsonValue) : ''
    const input = mode === 'call' ? inputDetail : mode === 'update' ? (inputDetail || existing?.input || '') : (existing?.input || inputDetail)

    const rawOut = mode === 'result' ? (payload.return_value ?? payload.result ?? payload.output) : (payload.output ?? payload.result)
    const nextOut = rawOut !== undefined ? detailOf(rawOut) : ''
    const output = mode === 'call' ? nextOut : (nextOut || existing?.output || '')

    const needStats = (mode === 'call' || structuredDiff !== null || !existing?.diff) && (structuredDiff !== null || isEditTool(toolName))
    const statsArgs = needStats ? (rawArgs !== undefined ? parsedArgs : (mode !== 'call' && input ? parseArgs(input) : EMPTY_ARGS)) : EMPTY_ARGS
    const stats = needStats ? editStatsFromParsed(toolName, statsArgs, structuredDiff, payload.locations) : null

    const totalAdds = diffEntries && diffEntries.length > 1 ? diffEntries.reduce((s, e) => s + (e.adds ?? 0), 0) : stats?.adds
    const totalDels = diffEntries && diffEntries.length > 1 ? diffEntries.reduce((s, e) => s + (e.dels ?? 0), 0) : stats?.dels
    const mergedDiff = structuredDiff
      ? { adds: totalAdds ?? existing?.diff?.adds ?? 0, dels: totalDels ?? existing?.diff?.dels ?? 0, ...(structuredDiff.path ? { path: structuredDiff.path } : {}), ...(structuredDiff.oldText !== undefined ? { old_text: structuredDiff.oldText } : {}), ...(structuredDiff.newText !== undefined ? { new_text: structuredDiff.newText } : {}) }
      : existing?.diff ?? (totalAdds !== undefined && totalDels !== undefined ? { adds: totalAdds, dels: totalDels } : undefined)

    const resolvedPath = mode === 'call' ? (stats?.path || '')
      : mode === 'update' ? (structuredDiff?.path || firstLocationPath(payload.locations) || stats?.path || existing?.path || '')
      : (existing?.path || stats?.path || structuredDiff?.path || firstLocationPath(payload.locations) || '')

    const error = mode === 'result' ? toolFailureText(payload, output) : (existing?.error ?? '')
    let state: ToolItem['state'] = 'working'
    if (mode === 'result') state = error ? 'failed' : 'done'
    else if (mode === 'update') {
      const rs = nonEmptyStr(payload.status).toLowerCase()
      state = rs === 'failed' || rs === 'error' ? 'failed' : rs === 'completed' || rs === 'done' ? 'done' : (existing?.state === 'done' || existing?.state === 'failed' ? existing.state : 'working')
    }
    const argVal = argOfParsed(rawArgs, parsedArgs, structuredDiff, payload.locations) || title || ''
    const arg = mode === 'call' ? argVal : mode === 'update' ? (argVal || existing?.arg || '') : (existing?.arg || argVal)

    const item: ToolItem = {
      id, verb: existing?.verb ?? verbOf(mode === 'update' ? toolName : payload.name), arg,
      dur: mode === 'result' ? dur(payload.duration_ms) : (existing?.dur ?? ''), state, name: toolName, input, output,
      ...(title ? { title } : {}), ...(kind ? { kind } : {}), ...(error ? { error } : {}), ...(resolvedPath ? { path: resolvedPath } : {}),
      ...(mergedDiff ? { diff: mergedDiff } : {}), ...(diffEntries && diffEntries.length > 0 ? { diffs: diffEntries } : {}),
      ...(contentBlocks && contentBlocks.length > 0 ? { contentBlocks } : {}),
    }
    if (mode === 'call' && this.tools.get(id)?.state !== 'working') this.committedTools.delete(id)
    this.tools.set(id, item)
    const committed = this.committedTools.get(id), owner = this.toolRunById.get(id)
    if (committed) this.refreshCommittedTools(committed.index)
    else if (owner) this.settledRunBlocks.delete(owner)
    else { const run = this.openRun('tools'); this.recordToolInRun(run, id); this.settledRunBlocks.delete(run) }
    this.invalidateSnapshot()
    return { id, args: parsedArgs, diffs: parsedDiffs, stats, error, output }
  }

  push(type: string, payload: Readonly<Record<string, unknown>>): ToolPushMeta | undefined {
    switch (type) {
      case 'turn_begin': {
        const text = (strOr(payload.user_input) || strOr(payload.text)).trim()
        if (text && (payload.origin === 'agent' || payload.origin === 'monitor' || isInternalSwarmWakeText(text))) this.pushNotice(formatInternalWakeNotice(text))
        return undefined
      }
      case 'text_part': {
        let delta = strOr(payload.text)
        if (!delta && Array.isArray(payload.content_blocks ?? payload.contentBlocks)) {
          const summaries: string[] = []
          for (const b of parseToolContentBlocks(payload.content_blocks ?? payload.contentBlocks)) {
            if (b.type === 'text' && b.text) summaries.push(b.text)
            else if (b.type === 'resource_link' && b.uri) summaries.push(`[${b.name || b.uri}](${b.uri})`)
            else if (b.type === 'resource' && b.text) summaries.push(b.text)
            else if (b.type === 'image' && b.uri) summaries.push(`![image](${b.uri})`)
          }
          delta = summaries.join('\n')
        }
        if (delta) { const run = this.openRun('text'); if (run.kind === 'text') { run.text += delta; this.settledRunBlocks.delete(run); this.invalidateSnapshot() } }
        return undefined
      }
      case 'think_part': {
        const delta = strOr(payload.think) || strOr(payload.text)
        if (delta) { const run = this.openRun('thinking'); if (run.kind === 'thinking') { run.text += delta; this.settledRunBlocks.delete(run); this.invalidateSnapshot() } }
        return undefined
      }
      case 'tool_call': return this.applyToolEvent('call', payload)
      case 'tool_update': return this.applyToolEvent('update', payload)
      case 'tool_result': return this.applyToolEvent('result', payload)
      case 'notification': {
        if (payload.category === 'reflection' && payload.type === 'proposal') {
          const reflection = reflectionNotice(payload.reflection)
          if (reflection) {
            if (this.blocks.some(b => b.kind === 'reflection' && b.reflection.id === reflection.id) || this.runs.some(r => r.kind === 'reflection' && r.reflection.id === reflection.id)) return undefined
            const run: ReflectionRun = { kind: 'reflection', reflection }, id = this.nextId()
            if (this.runs.length) { this.runIds.set(run, id); this.runs.push(run) } else this.appendBlock({ ...run, id })
            this.invalidateSnapshot()
            return undefined
          }
        }
        if (payload.category === 'history') {
          const replay = isRecord(payload.payload) ? payload.payload : EMPTY_ARGS, body = strOr(payload.body)
          if (payload.type === 'replay_tool') {
            const id = `replay-${this.nextId()}`
            this.push('tool_call', { id, name: replay.name, arguments: replay.context })
            this.push('tool_result', {
              tool_call_id: id, name: replay.name, duration_ms: replay.duration_ms,
              result: 'History preview only. Original output is not included in this replay.',
              ...(replay.ok === false ? { error: strOr(replay.preview) || 'Tool execution failed.' } : {}),
            })
            return undefined
          }
          if (payload.type === 'replay_user') { this.pushUser(body.replace(/^✨\s?/, '')); return undefined }
          if (payload.type === 'replay_assistant') {
            this.finalize()
            if (nonEmptyStr(replay.thinking)) this.push('think_part', { think: replay.thinking })
            this.push('text_part', { text: body }); this.finalize(); return undefined
          }
          if (payload.type === 'resumed') { this.finalize(); return undefined }
        }
        const message = strOr(payload.body) || strOr(payload.message)
        if (!message || isAgentRunNotice(payload) || isControlStateNotice(payload)) return undefined
        const sev = String(payload.severity ?? payload.level ?? 'info').toLowerCase()
        this.appendNoticeRun({ kind: 'notice', error: sev.includes('error') || sev.includes('fatal'), text: noticeText(message) })
        return undefined
      }
      default: return undefined
    }
  }

  private appendNoticeRun(notice: NoticeRun): void {
    const id = this.nextId()
    if (this.runs.length) { this.runIds.set(notice, id); this.runs.push(notice) } else this.appendBlock({ ...notice, id })
    this.invalidateSnapshot()
  }

  pushPlanDecision(planDecision: 'continue' | 'revise', feedback: string): void {
    this.appendNoticeRun({ kind: 'notice', error: false, planDecision, text: feedback })
  }

  pushNotice(text: string, error = false): number {
    this.commitRuns(false)
    const clean = noticeText(text), last = this.blocks[this.blocks.length - 1]
    if (last && last.kind === 'notice' && last.text === clean && last.error === error) return last.id
    const id = this.nextId()
    this.appendBlock({ kind: 'notice', id, error, text: clean })
    this.invalidateSnapshot()
    return id
  }

  pushUser(text: string, contextSummary = false, images: readonly TranscriptImage[] = [], messageIndex?: number): number {
    return this.appendUser(text, images, { ...(contextSummary ? { contextSummary: true } : {}), ...(messageIndex !== undefined ? { messageIndex } : {}) })
  }

  pushFollowUp(text: string, images: readonly string[] = []): number {
    return this.appendUser(text, images, { followUp: true })
  }

  pushUnsent(item: QueueItem): void {
    const images = item.images?.map(img => `data:${img.mediaType};base64,${img.data}`) ?? []
    this.appendUser(item.text, images, { followUp: true, unsent: item })
  }

  private appendUser(text: string, images: readonly TranscriptImage[], meta: { contextSummary?: boolean; followUp?: boolean; messageIndex?: number; unsent?: QueueItem }): number {
    if (!meta.contextSummary && images.length === 0 && isInternalSwarmWakeText(text)) return this.pushNotice(formatInternalWakeNotice(text))
    this.commitRuns(false)
    const id = this.nextId()
    this.appendBlock({ kind: 'user', id, text, ...meta, ...(images.length ? { images } : {}) })
    this.invalidateSnapshot()
    return id
  }

  setUserImages(blockId: number, images: readonly TranscriptImage[]): boolean {
    if (images.length === 0) return false
    const idx = this.blocks.findIndex(b => b.id === blockId && b.kind === 'user')
    const existing = idx >= 0 ? this.blocks[idx] : undefined
    if (!existing || existing.kind !== 'user') return false
    this.ensureMutableBlocks()[idx] = { ...existing, images }
    this.invalidateSnapshot()
    return true
  }

  removeBlockById(blockId: number): boolean {
    const idx = this.blocks.findIndex(b => b.id === blockId)
    if (idx < 0) return false
    this.removeCommittedBlock(idx)
    return true
  }

  rollbackUser(text: string, withinTrailingUsers = false): void {
    for (let i = this.blocks.length - 1; i >= 0; i -= 1) {
      const b = this.blocks[i]!
      if (b.kind === 'user') { if (b.text === text) { this.removeCommittedBlock(i); return } if (!withinTrailingUsers) return }
      else if (withinTrailingUsers) return
    }
  }

  pushCheckpoint(turn: number, totals: { adds: number; dels: number }): void {
    if (totals.adds === 0 && totals.dels === 0) return
    this.appendBlock({ kind: 'checkpoint', id: this.nextId(), turn, adds: totals.adds, dels: totals.dels })
    this.invalidateSnapshot()
  }

  /** The documents the reply made, shown under it. */
  pushFiles(value: unknown): readonly MadeFile[] {
    const files = readMadeFiles(value)
    if (files.length) { this.finalize(); this.appendBlock({ kind: 'files', id: this.nextId(), files }); this.invalidateSnapshot() }
    return files
  }

  /** What the cloud model got from private files during the reply, shown under it. */
  pushSent(value: unknown): void {
    const sent = readSentToCloud(value)
    if (sent.length) { this.finalize(); this.appendBlock({ kind: 'sent', id: this.nextId(), sent }); this.invalidateSnapshot() }
  }

  snapshot(turnActive: boolean): readonly Block[] {
    if (this.cachedSnapshot !== null && this.cachedSnapshotActive === turnActive) return this.cachedSnapshot
    if (!turnActive) { this.blocksExposed = true; this.cachedSnapshot = this.blocks; this.cachedSnapshotActive = false; return this.blocks }
    const tail = this.runs.length - 1, live: Block[] = new Array(this.runs.length)
    for (let i = 0; i < this.runs.length; i += 1) {
      const run = this.runs[i]!
      if (i < tail) {
        let settled = this.settledRunBlocks.get(run)
        if (!settled) { settled = this.runBlock(run, false); this.settledRunBlocks.set(run, settled) }
        live[i] = settled
      } else live[i] = this.runBlock(run, true)
    }
    const card = this.agentsBlock()
    if (card) { const at = this.agentsAnchor ? this.runs.indexOf(this.agentsAnchor) : -1; live.splice(at >= 0 ? at + 1 : live.length, 0, card) }
    if (live.length === 0) { this.blocksExposed = true; this.cachedSnapshot = this.blocks; this.cachedSnapshotActive = true; return this.blocks }
    const result = this.blocks.concat(live)
    this.cachedSnapshot = result; this.cachedSnapshotActive = true
    return result
  }

  private runBlock(run: Run, streaming: boolean): Block {
    const id = this.runIds.get(run)!
    if (run.kind === 'notice' || run.kind === 'reflection') return { ...run, id }
    if (run.kind === 'tools') {
      const items: ToolItem[] = []
      let running = false
      for (let i = 0; i < run.order.length; i += 1) { const t = this.tools.get(run.order[i]!); if (t) { items.push(t); if (t.state === 'working') running = true } }
      return { kind: 'tools', id, items, running }
    }
    return run.kind === 'thinking' ? { kind: 'thinking', id, text: run.text, streaming } : { kind: 'agent', id, text: run.text, streaming }
  }

  finalize(): void { this.commitRuns(true) }

  private commitRuns(ended: boolean): void {
    let mutated = false
    if (ended) {
      const unfinished = new Set<number>()
      for (const [id, tool] of this.tools) {
        if (tool.state === 'working') {
          this.tools.set(id, { ...tool, state: 'failed', error: UNANSWERED_TOOL })
          const loc = this.committedTools.get(id)
          if (loc) unfinished.add(loc.index)
          mutated = true
        }
      }
      for (const index of unfinished) this.refreshCommittedTools(index)
    }
    if (this.runs.length > 0) {
      const target = this.ensureMutableBlocks()
      for (let i = 0; i < this.runs.length; i += 1) {
        const run = this.runs[i]!
        const block = !ended && this.settledRunBlocks.get(run) ? this.settledRunBlocks.get(run)! : this.runBlock(run, false)
        if (!ended && block.kind === 'tools') { const idx = target.length; for (const item of block.items) this.committedTools.set(item.id, { index: idx }) }
        target.push((block.kind === 'thinking' || block.kind === 'agent') && block.streaming ? { ...block, streaming: false } : block)
        if (run === this.agentsAnchor) { const card = this.agentsBlock(); if (card) target.push(card) }
      }
      this.runs = []; this.toolRunById.clear(); mutated = true
    }
    if (ended) { if (this.tools.size > 0) { this.tools.clear(); mutated = true } this.committedTools.clear() }
    const card = ended ? this.agentsBlock() : null
    if (card) { this.appendBlock(card); mutated = true }
    if (mutated) this.invalidateSnapshot()
  }

  closeAgentsCard(): void { this.agentsCard = null; this.agentsAnchor = null }

  reset(blocks: Block[] = []): void {
    this.blocks = blocks; this.blocksExposed = false
    for (let i = 0; i < blocks.length; i += 1) if (blocks[i]!.id >= this.seq) this.seq = blocks[i]!.id + 1
    this.runs = []; this.tools.clear(); this.toolRunById.clear(); this.committedTools.clear()
    this.indexRunningTools(blocks); this.agentsCard = null; this.agentsAnchor = null
    this.invalidateSnapshot()
  }

  prepend(blocks: Block[]): void {
    this.blocks = blocks.concat(this.blocks); this.blocksExposed = false
    for (const loc of this.committedTools.values()) loc.index += blocks.length
    this.indexRunningTools(blocks); this.invalidateSnapshot()
  }

  all(): readonly Block[] { this.finalize(); this.blocksExposed = true; return this.blocks }
  some(predicate: (block: Block) => boolean): boolean { return this.snapshot(true).some(predicate) }
}

export interface StoredHydration { readonly executions?: unknown; readonly thinking?: unknown; readonly live?: boolean }

export function toolFailureText(payload: Readonly<Record<string, unknown>>, output = detailOf(payload.return_value ?? payload.result ?? payload.output)): string {
  return typeof payload.error === 'string' && payload.error ? payload.error
    : payload.permitted === false ? output || 'Tool permission denied'
    : output.startsWith('Tool execution failed:') ? output : ''
}

function storedMetaFields(stored: Record<string, unknown> | null | undefined): Record<string, unknown> {
  if (!stored) return EMPTY_ARGS
  return {
    ...(typeof stored.title === 'string' && stored.title ? { title: stored.title } : {}),
    ...(typeof stored.kind === 'string' && stored.kind ? { kind: stored.kind } : {}),
    ...(stored.diff !== undefined ? { diff: stored.diff } : {}), ...(stored.diffs !== undefined ? { diffs: stored.diffs } : {}),
    ...(stored.content_blocks !== undefined ? { content_blocks: stored.content_blocks } : {}), ...(stored.locations !== undefined ? { locations: stored.locations } : {}),
  }
}

function storedResultFields(stored: Record<string, unknown> | null | undefined): Record<string, unknown> {
  if (!stored) return EMPTY_ARGS
  return {
    ...storedMetaFields(stored),
    ...(typeof stored.artifact_id === 'string' && stored.artifact_id ? { artifact_id: stored.artifact_id } : {}),
    ...(typeof stored.durationMs === 'number' ? { duration_ms: stored.durationMs } : {}),
    // Without its own result the refusal is in the tool message, where `toolFailureText` finds it.
    ...(stored.permitted === false ? typeof stored.result === 'string' ? { error: stored.result } : { permitted: false } : {}),
    ...(typeof stored.error === 'string' && stored.error ? { error: stored.error } : {}),
  }
}

export function blocksFromStoredMessages(messages: unknown, hydration: StoredHydration = {}): Block[] {
  if (!Array.isArray(messages) || messages.length === 0) return []
  const builder = new BlockBuilder()
  builder.setBatchMode(true)
  const executions = Array.isArray(hydration.executions) ? hydration.executions : []
  const thinking = Array.isArray(hydration.thinking) ? hydration.thinking : []
  const executionsById = new Map<string, Record<string, unknown>>()
  for (let i = 0; i < executions.length; i += 1) { const e = executions[i]; if (isRecord(e) && typeof e.toolCallId === 'string') executionsById.set(e.toolCallId, e) }

  const hasLaterText = new Uint8Array(messages.length)
  let seenText = 0
  for (let j = messages.length - 1; j >= 0; j -= 1) {
    hasLaterText[j] = seenText
    const candidate = messages[j]
    if (!candidate || typeof candidate !== 'object') continue
    const rec = candidate as Record<string, unknown>
    if (rec.role === 'user') seenText = 0
    else if (rec.role === 'assistant') {
      const c = transcriptContent(rec)
      if ((typeof c === 'string' && c.trim().length > 0) || (Array.isArray(c) && c.some(p => isRecord(p) && typeof p.text === 'string' && p.text.trim().length > 0))) seenText = 1
    }
  }

  const calls = new Map<string, Record<string, unknown>>()
  let executionIndex = 0, assistantIndex = 0, deferredFinalAssistantText: string | null = null
  const flushDeferredText = (): void => { if (deferredFinalAssistantText !== null) { builder.push('text_part', { text: deferredFinalAssistantText }); deferredFinalAssistantText = null } }

  for (let msgIndex = 0; msgIndex < messages.length; msgIndex += 1) {
    const message = messages[msgIndex]
    if (!message || typeof message !== 'object') continue
    const record = message as Record<string, unknown>, role = strOr(record.role)

    if (role === 'tool') {
      const id = strOr(record.tool_call_id), execution = id ? executionsById.get(id) : executions[executionIndex]
      const stored = isRecord(execution) ? execution : null
      if (id && calls.has(id)) {
        const call = calls.get(id)!
        builder.push('tool_result', { tool_call_id: id, name: call.name, result: record.content ?? stored?.result, duration_ms: stored?.durationMs, ...storedResultFields(stored) })
      } else if (stored) {
        const execId = strOr(stored.toolCallId) || `stored-${executionIndex}`
        builder.push('tool_call', { id: execId, name: stored.name, arguments: stored.inputs ?? stored.arguments, ...storedMetaFields(stored) })
        builder.push('tool_result', { tool_call_id: execId, name: stored.name, result: record.content ?? stored.result, ...storedResultFields(stored) })
      }
      executionIndex += 1; continue
    }
    flushDeferredText()
    if (record.made_files !== undefined) { builder.pushFiles(record.made_files); continue }
    if (record.sent_to_cloud !== undefined) { builder.pushSent(record.sent_to_cloud); continue }

    const turnThinking = role === 'assistant' ? (nonEmptyStr(record.thinking) ? (record.thinking as string) : thinking[assistantIndex]) : undefined
    if (role === 'assistant') assistantIndex += 1
    if (typeof turnThinking === 'string' && turnThinking.trim()) builder.push('think_part', { think: turnThinking })

    const emitCalls = (): void => {
      if (role !== 'assistant' || !Array.isArray(record.tool_calls)) return
      for (let c = 0; c < record.tool_calls.length; c += 1) {
        const rawCall = record.tool_calls[c]
        if (!isRecord(rawCall) || typeof rawCall.id !== 'string' || !isRecord(rawCall.function)) continue
        const call = rawCall.function
        calls.set(rawCall.id, call)
        builder.push('tool_call', { id: rawCall.id, name: call.name, arguments: call.arguments, ...storedMetaFields(executionsById.get(rawCall.id)) })
      }
    }

    const content = transcriptContent(record)
    if (typeof content === 'string') {
      if (!content.trim()) { emitCalls(); continue }
      if (role === 'user' && (record.origin === 'agent' || isInternalSwarmWakeText(content))) { builder.pushNotice(formatInternalWakeNotice(content)); emitCalls(); continue }
      if (role === 'user' && (harnessOriginOf(record.origin) || isLegacyHarnessPrompt(content))) { emitCalls(); continue }
      if (role === 'user') builder.pushUser(content, record.xerxes_compaction_summary === true, [], msgIndex)
      else if (role === 'assistant') {
        if (Array.isArray(record.tool_calls) && record.tool_calls.length > 0 && hasLaterText[msgIndex] === 0) { emitCalls(); deferredFinalAssistantText = content; continue }
        builder.push('text_part', { text: content })
      } else if (role !== 'system') builder.push('think_part', { think: content })
      emitCalls(); continue
    }
    if (!Array.isArray(content)) { emitCalls(); continue }

    const userParts: string[] = [], userImages: TranscriptImage[] = [], deferredParts: string[] = []
    const deferArrayAssistantText = role === 'assistant' && !content.some(p => isRecord(p) && p.type === 'tool_use')
      && Array.isArray(record.tool_calls) && record.tool_calls.length > 0 && hasLaterText[msgIndex] === 0
    for (let pi = 0; pi < content.length; pi += 1) {
      const part = content[pi]
      if (!isRecord(part)) continue
      const ref = role === 'user' ? deferredImageRef(part) : undefined
      if (ref) { userImages.push({ ref }); continue }
      if (role === 'user' && part.type === 'image_url' && isRecord(part.image_url) && typeof part.image_url.url === 'string' && /^(data:image\/|https?:\/\/)/.test(part.image_url.url)) { userImages.push(part.image_url.url); continue }
      if (part.type === 'tool_use') { builder.push('tool_call', { id: strOr(part.id) || `stored-use-${executionIndex++}`, name: part.name, arguments: part.input ?? part.arguments }); continue }
      if (part.type === 'tool_result') {
        builder.push('tool_result', {
          tool_call_id: strOr(part.tool_use_id) || strOr(part.id), result: part.content ?? part.result,
          ...(part.is_error === true ? { error: detailOf(part.content) || 'Tool execution failed' } : {}),
          ...(strOr(part.error) ? { error: part.error } : {}),
        })
        continue
      }
      const think = strOr(part.think) || strOr(part.thinking), text = strOr(part.text)
      if (think) builder.push('think_part', { think })
      if (text) { if (role === 'user') userParts.push(text); else if (deferArrayAssistantText) deferredParts.push(text); else builder.push('text_part', { text }) }
    }
    if (userParts.length || userImages.length) {
      const joined = userParts.join('\n')
      if (record.origin === 'agent' || isInternalSwarmWakeText(joined)) { if (joined.trim()) builder.pushNotice(formatInternalWakeNotice(joined)) }
      else if (!harnessOriginOf(record.origin)) builder.pushUser(joined, record.xerxes_compaction_summary === true, userImages, msgIndex)
    }
    emitCalls()
    if (deferredParts.length > 0) deferredFinalAssistantText = deferredParts.join('')
  }
  flushDeferredText()
  builder.setBatchMode(false)
  return hydration.live ? [...builder.snapshot(true)] : (builder.all() as Block[])
}
