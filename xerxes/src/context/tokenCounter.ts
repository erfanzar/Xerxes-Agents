// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { PROVIDER_OMITTED_MESSAGE_FIELDS } from '../types/messages.js'
import { screenshotParts } from './screenshotSuperseder.js'
import { isRecord, lruGet, lruSet } from './shared.js'

export type TokenCountInput = string | readonly Record<string, unknown>[]
export interface TokenTextStats {
  readonly len: number; readonly lex: number; readonly cjk: number
  readonly ncLen: number; readonly ncLex: number; readonly images: number
}
export interface SmartTokenCounterOptions { readonly model?: string; readonly provider?: string }

const TOKENS_PER_IMAGE = 1_600
const IMAGE_PLACEHOLDER = '[image]'
const CJK_RE = /[\u3000-\u303f\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]/gu
const CJK_TEST_RE = /[\u3000-\u303f\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]/u
const LEXICAL_RE = /\p{L}+[\p{L}\p{N}_-]*|\p{N}+|[^\s\p{L}\p{N}]+/gu
const MAX_COUNTER_POOL = 32

interface RecordSnap {
  readonly record: Readonly<Record<string, unknown>>
  readonly keys: readonly string[]
  readonly vals: readonly unknown[]
}
interface ArraySnap { readonly array: readonly unknown[]; readonly items: readonly unknown[] }
interface MsgCacheEntry extends RecordSnap {
  readonly hasRole: boolean; readonly hasContent: boolean
  readonly nested: readonly (RecordSnap | ArraySnap)[]
  readonly stats: TokenTextStats
}

const msgStatsCache = new WeakMap<object, MsgCacheEntry>()
const counterPool = new Map<string, SmartTokenCounter>()

export class ProviderTokenCounter {
  static countTokensForProvider(input: TokenCountInput, provider?: string, model?: string): number {
    const resolved = provider ?? (model ? this.detectProvider(model) : undefined)
    if (typeof input === 'string') {
      const base = estimateTextTokens(input)
      return resolved === 'google' ? Math.ceil(base * 1.1) : base
    }
    if (!input.length) return 0
    let len = input.length - 1; let lex = 0; let cjk = 0; let ncLen = len; let ncLex = 0; let images = 0
    for (let i = 0; i < input.length; i += 1) {
      const s = messageTokenStats(input[i]!)
      len += s.len; lex += s.lex; cjk += s.cjk; ncLen += s.ncLen; ncLex += s.ncLex; images += s.images
    }
    return tokensFromStats(len, lex, cjk, ncLen, ncLex, images, resolved)
  }

  static detectProvider(model: string): string | undefined {
    const slash = model.indexOf('/')
    return slash > 0 ? model.slice(0, slash).toLowerCase() : undefined
  }

  static messagesToText(messages: readonly Record<string, unknown>[]): string {
    return messages.map(messageToText).join('\n')
  }
}

export class SmartTokenCounter {
  readonly model: string | undefined
  readonly provider: string | undefined

  constructor(options: SmartTokenCounterOptions = {}) {
    this.model = options.model
    this.provider = options.provider ?? (options.model ? ProviderTokenCounter.detectProvider(options.model) : undefined)
  }

  countRemainingCapacity(input: TokenCountInput, maxTokens: number): number { return Math.max(0, maxTokens - this.countTokens(input)) }
  countTokens(input: TokenCountInput): number { return ProviderTokenCounter.countTokensForProvider(input, this.provider, this.model) }
  estimateCompressionRatio(original: string, compressed: string): number {
    const orig = this.countTokens(original)
    return orig === 0 ? 0 : 1 - this.countTokens(compressed) / orig
  }
}

export function pooledTokenCounter(model: string): SmartTokenCounter {
  const cached = lruGet(counterPool, model, MAX_COUNTER_POOL)
  if (cached) return cached
  const counter = new SmartTokenCounter({ model })
  lruSet(counterPool, model, counter, MAX_COUNTER_POOL)
  return counter
}

export function tokensFromStats(
  len: number, lex: number, cjk: number, ncLen: number, ncLex: number, images: number, provider: string | undefined,
): number {
  let base = 0
  if (len > 0) {
    const baseline = Math.max(1, lex, Math.ceil(len / 4))
    base = cjk === 0 ? baseline : Math.max(baseline, Math.ceil(cjk * 0.75) + (ncLen === 0 ? 0 : Math.max(1, ncLex, Math.ceil(ncLen / 4))))
  }
  return (provider === 'google' ? Math.ceil(base * 1.1) : base) + images * TOKENS_PER_IMAGE
}

export function computeTextStats(text: string, images = 0): TokenTextStats {
  const len = text.length
  if (!len) return { len: 0, lex: 0, cjk: 0, ncLen: 0, ncLex: 0, images }
  const ascii = countAsciiLexicalTokens(text)
  if (ascii >= 0) return { len, lex: ascii, cjk: 0, ncLen: len, ncLex: ascii, images }
  const lex = countMatches(LEXICAL_RE, text)
  if (!CJK_TEST_RE.test(text)) return { len, lex, cjk: 0, ncLen: len, ncLex: lex, images }
  const cjk = countMatches(CJK_RE, text)
  const nonCjk = text.replace(CJK_RE, '')
  const ncAscii = countAsciiLexicalTokens(nonCjk)
  return { len, lex, cjk, ncLen: nonCjk.length, ncLex: ncAscii >= 0 ? ncAscii : countMatches(LEXICAL_RE, nonCjk), images }
}

/** Longest stretch of counting allowed between two turns of the event loop. */
const WARM_SLICE_MS = 5

/** Count a loaded chat in short slices, so the first status of a very long one is ready without a pause. */
export async function warmMessageTokenStats(messages: readonly Readonly<Record<string, unknown>>[]): Promise<void> {
  let until = performance.now() + WARM_SLICE_MS
  for (const message of messages) {
    messageTokenStats(message)
    if (performance.now() < until) continue
    await new Promise<void>(resume => { setImmediate(resume) })
    until = performance.now() + WARM_SLICE_MS
  }
}

export function messageTokenStats(message: Readonly<Record<string, unknown>>, previous?: object): TokenTextStats {
  const cached = msgStatsCache.get(message)
  if (cached && isMsgCacheValid(cached)) return cached.stats
  // Session hydration rebuilds the top-level messages on every turn. An aligned
  // old snapshot is only a candidate: validate the new root and all descendants
  // just as for an in-place edit, then bind it to the new root (not the old one).
  if (!cached && previous) {
    const candidate = msgStatsCache.get(previous)
    if (candidate && plainRecord(message) && isMsgCacheValid(candidate, message)) {
      msgStatsCache.set(message, { ...candidate, record: message })
      return candidate.stats
    }
  }
  const stats = computeTextStats(messageToText(message), countImageParts(message))
  const entry = buildCacheEntry(message, stats)
  if (entry) msgStatsCache.set(message, entry)
  else if (cached) msgStatsCache.delete(message)
  return stats
}

type Shape = 'message' | 'call' | 'function' | 'part' | 'scalarFields'
type Nested = (RecordSnap | ArraySnap)[]

// Only cache bounded, plain message shapes. The parent records each child's identity;
// the flat list separately verifies its contents, including JSON property order.
function snapshotRecord(record: Readonly<Record<string, unknown>>, shape: Shape, nested: Nested): RecordSnap | undefined {
  if (!plainRecord(record)) return undefined
  // role and content are read directly on messages, not only via enumeration.
  if (shape === 'message' && (!enumerableOrAbsent(record, 'role') || !enumerableOrAbsent(record, 'content'))) return undefined
  const keys: string[] = [], vals: unknown[] = []
  const snap = { record, keys, vals }
  if (shape !== 'message') nested.push(snap)
  for (const key in record) {
    if (!Object.hasOwn(record, key)) continue
    if (keys.length >= 16) return undefined
    const field = Object.getOwnPropertyDescriptor(record, key)
    if (!field || !('value' in field)) return undefined
    const value: unknown = field.value
    keys.push(key); vals.push(value)
    if (value === null || typeof value !== 'object') {
      if (typeof value === 'function') return undefined
      continue
    }
    if (shape === 'message' && Array.isArray(value)) {
      if (key !== 'tool_calls' && key !== 'content' && key !== 'added_tool_names') return undefined
      if (!plainArray(value) || value.length > (key === 'content' ? 16 : 24)) return undefined
      const items: unknown[] = []
      nested.push({ array: value, items })
      for (let i = 0; i < value.length; i++) {
        const element = Object.getOwnPropertyDescriptor(value, i)
        if (!element || !('value' in element)) return undefined
        const item: unknown = element.value
        if (key === 'added_tool_names') {
          if (typeof item !== 'string') return undefined
        } else {
          if (!isRecord(item) || !snapshotRecord(item, key === 'tool_calls' ? 'call' : 'part', nested)) return undefined
        }
        items.push(item)
      }
    } else if (shape === 'call' && key === 'function') {
      if (!isRecord(value) || !snapshotRecord(value, 'function', nested)) return undefined
    } else if ((shape === 'function' && key === 'arguments') || (shape === 'part' && key === 'image_url')) {
      if (!isRecord(value) || !snapshotRecord(value, 'scalarFields', nested)) return undefined
    } else return undefined
  }
  return snap
}

function enumerableOrAbsent(record: Readonly<Record<string, unknown>>, key: string): boolean {
  return !(key in record) || Object.prototype.propertyIsEnumerable.call(record, key)
}

function plainRecord(record: Readonly<Record<string, unknown>>): boolean {
  const proto = Object.getPrototypeOf(record)
  // Image detection reads `type` even when JSON would omit it.
  return (proto === Object.prototype || proto === null) && !('toJSON' in record) && enumerableOrAbsent(record, 'type')
}

function plainArray(array: readonly unknown[]): boolean {
  return Object.getPrototypeOf(array) === Array.prototype && !('type' in array) && !Object.hasOwn(array, 'map')
}

function buildCacheEntry(message: Readonly<Record<string, unknown>>, stats: TokenTextStats): MsgCacheEntry | undefined {
  const nested: Nested = []
  const root = snapshotRecord(message, 'message', nested)
  return root && { ...root, hasRole: 'role' in message, hasContent: 'content' in message, nested, stats }
}

function matchesRecord(snap: RecordSnap, record = snap.record): boolean {
  const { keys, vals } = snap
  let n = 0
  for (const key in record) {
    if (!Object.hasOwn(record, key)) continue
    const field = Object.getOwnPropertyDescriptor(record, key)
    if (key !== keys[n] || !field || !('value' in field) || !Object.is(field.value, vals[n])) return false
    n++
  }
  return n === keys.length
}

function isMsgCacheValid(entry: MsgCacheEntry, record = entry.record): boolean {
  if ((!entry.hasRole && 'role' in record) || (!entry.hasContent && 'content' in record) || !enumerableOrAbsent(record, 'type')) return false
  if (!matchesRecord(entry, record)) return false
  if (!entry.nested.length) return true
  for (const snap of entry.nested) {
    if ('array' in snap) {
      const { array, items } = snap
      if (!plainArray(array) || array.length !== items.length) return false
      for (let i = 0; i < items.length; i++) {
        const element = Object.getOwnPropertyDescriptor(array, i)
        if (!element || !('value' in element) || element.value !== items[i]) return false
      }
    } else if (!plainRecord(snap.record) || !matchesRecord(snap)) return false
  }
  return true
}

/**
 * Harness-only message fields that no provider converter puts on the wire
 * (see PROVIDER_OMITTED_MESSAGE_FIELDS and messageToOpenAi). Counting them
 * inflated the context estimate and pulled compaction forward.
 */
export const HARNESS_ONLY_MESSAGE_FIELDS: ReadonlySet<string> = new Set([
  ...PROVIDER_OMITTED_MESSAGE_FIELDS,
  'xerxes_compaction_summary', 'displayText', 'origin', 'added_tool_names', 'argumentsError',
])

function messageToText(m: Readonly<Record<string, unknown>>): string {
  let out = `${typeof m.role === 'string' ? m.role : ''}: ${contentToText(m.content)}`
  for (const key in m) {
    if (!Object.hasOwn(m, key) || key === 'role' || key === 'content' || HARNESS_ONLY_MESSAGE_FIELDS.has(key)) continue
    const v = m[key]
    if (v == null) continue
    const s = contentToText(v)
    if (s) out += ` ${key}=${s}`
  }
  return out
}

const isImagePart = (v: unknown): boolean => isRecord(v) && (v.type === 'image_url' || v.type === 'image' || v.type === 'input_image')

function countImageParts(v: unknown): number {
  if (typeof v === 'string') return screenshotParts(v)?.images.length ?? 0
  if (isImagePart(v)) return 1
  if (Array.isArray(v)) { let t = 0; for (let i = 0; i < v.length; i += 1) t += countImageParts(v[i]); return t }
  if (!v || typeof v !== 'object') return 0
  let t = 0
  for (const k in v as Record<string, unknown>) if (Object.hasOwn(v, k)) t += countImageParts((v as Record<string, unknown>)[k])
  return t
}

function contentToText(v: unknown): string {
  if (typeof v === 'string') {
    const shot = screenshotParts(v)
    return shot ? `${shot.text} ${Array.from({ length: shot.images.length }, () => IMAGE_PLACEHOLDER).join(' ')}`.trim() : v
  }
  if (isImagePart(v)) return IMAGE_PLACEHOLDER
  if (Array.isArray(v)) return v.map(contentToText).join(' ')
  return v == null ? '' : JSON.stringify(v, (_k, item: unknown) => (isImagePart(item) ? IMAGE_PLACEHOLDER : item))
}

function countAsciiLexicalTokens(text: string): number {
  const len = text.length; let i = 0; let count = 0
  while (i < len) {
    const c = text.charCodeAt(i)
    if (c >= 128) return -1
    if (c === 32 || (c >= 9 && c <= 13)) { i += 1; continue }
    count += 1; i += 1
    if ((c >= 65 && c <= 90) || (c >= 97 && c <= 122)) {
      while (i < len) { const n = text.charCodeAt(i); if (n >= 128) return -1; if ((n >= 65 && n <= 90) || (n >= 97 && n <= 122) || (n >= 48 && n <= 57) || n === 95 || n === 45) i += 1; else break }
    } else if (c >= 48 && c <= 57) {
      while (i < len) { const n = text.charCodeAt(i); if (n >= 128) return -1; if (n >= 48 && n <= 57) i += 1; else break }
    } else {
      while (i < len) { const n = text.charCodeAt(i); if (n >= 128) return -1; if (n === 32 || (n >= 9 && n <= 13) || (n >= 65 && n <= 90) || (n >= 97 && n <= 122) || (n >= 48 && n <= 57)) break; i += 1 }
    }
  }
  return count
}

function countMatches(re: RegExp, text: string): number {
  re.lastIndex = 0; let count = 0
  while (re.exec(text) !== null) count += 1
  return count
}

export function estimateTextTokens(text: string): number {
  if (!text) return 0
  const s = computeTextStats(text)
  return tokensFromStats(s.len, s.lex, s.cjk, s.ncLen, s.ncLex, 0, undefined)
}
