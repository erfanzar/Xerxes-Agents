// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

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

interface TcSnap { readonly c: Record<string, unknown>; readonly id: unknown; readonly name: unknown; readonly fn: Record<string, unknown> | undefined; readonly fnName: unknown; readonly fnArgs: unknown }
interface PartSnap { readonly p: Record<string, unknown>; readonly type: unknown; readonly text: unknown; readonly img: Record<string, unknown> | undefined; readonly url: unknown }
interface MsgCacheEntry {
  readonly keys: readonly string[]; readonly vals: readonly unknown[]
  readonly tc: readonly TcSnap[] | null; readonly parts: readonly PartSnap[] | null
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

export function messageTokenStats(message: Readonly<Record<string, unknown>>): TokenTextStats {
  const cached = msgStatsCache.get(message)
  if (cached && isMsgCacheValid(message, cached)) return cached.stats
  const stats = computeTextStats(messageToText(message), countImageParts(message))
  const entry = buildCacheEntry(message, stats)
  if (entry) msgStatsCache.set(message, entry)
  return stats
}

const isPrim = (v: unknown): boolean => v === null || typeof v !== 'object'

function buildCacheEntry(m: Readonly<Record<string, unknown>>, stats: TokenTextStats): MsgCacheEntry | undefined {
  const keys: string[] = []; const vals: unknown[] = []
  let tc: TcSnap[] | null = null; let parts: PartSnap[] | null = null
  for (const k in m) {
    if (!Object.hasOwn(m, k)) continue
    if (keys.length >= 16) return undefined
    const v = m[k]; keys.push(k); vals.push(v)
    if (isPrim(v)) continue
    if (k === 'tool_calls' && Array.isArray(v) && v.length <= 24) {
      tc = []
      for (let i = 0; i < v.length; i += 1) {
        const c = v[i]
        if (!isRecord(c) || !isPrim(c.id) || !isPrim(c.name) || !isPrim(c.type)) return undefined
        for (const ck in c) if (Object.hasOwn(c, ck) && ck !== 'id' && ck !== 'type' && ck !== 'name' && ck !== 'function') return undefined
        const fn = c.function === undefined ? undefined : isRecord(c.function) ? c.function : null
        if (fn === null) return undefined
        if (fn) {
          if (!isPrim(fn.name) || !isPrim(fn.arguments)) return undefined
          for (const fk in fn) if (Object.hasOwn(fn, fk) && fk !== 'name' && fk !== 'arguments') return undefined
        }
        tc.push({ c, id: c.id, name: c.name, fn, fnName: fn?.name, fnArgs: fn?.arguments })
      }
    } else if (k === 'content' && Array.isArray(v) && v.length <= 16) {
      parts = []
      for (let i = 0; i < v.length; i += 1) {
        const p = v[i]
        if (!isRecord(p) || !isPrim(p.type) || !isPrim(p.text)) return undefined
        for (const pk in p) if (Object.hasOwn(p, pk) && pk !== 'type' && pk !== 'text' && pk !== 'image_url') return undefined
        const img = p.image_url === undefined ? undefined : isRecord(p.image_url) ? p.image_url : null
        if (img === null) return undefined
        if (img) {
          if (!isPrim(img.url)) return undefined
          for (const ik in img) if (Object.hasOwn(img, ik) && ik !== 'url') return undefined
        }
        parts.push({ p, type: p.type, text: p.text, img, url: img?.url })
      }
    } else return undefined
  }
  return { keys, vals, tc, parts, stats }
}

function isMsgCacheValid(m: Readonly<Record<string, unknown>>, e: MsgCacheEntry): boolean {
  const { keys, vals, tc, parts } = e
  let n = 0
  for (const k in m) {
    if (!Object.hasOwn(m, k)) continue
    if (n >= keys.length || k !== keys[n] || m[k] !== vals[n]) return false
    n += 1
  }
  if (n !== keys.length) return false
  if (tc !== null) {
    const arr = m.tool_calls as readonly Record<string, unknown>[]
    if (arr.length !== tc.length) return false
    for (let i = 0; i < tc.length; i += 1) {
      const s = tc[i]!; const c = arr[i]!
      if (c !== s.c || c.id !== s.id || c.name !== s.name || c.function !== s.fn) return false
      if (s.fn !== undefined && (s.fn.name !== s.fnName || s.fn.arguments !== s.fnArgs)) return false
    }
  }
  if (parts !== null) {
    const arr = m.content as readonly Record<string, unknown>[]
    if (arr.length !== parts.length) return false
    for (let i = 0; i < parts.length; i += 1) {
      const s = parts[i]!; const p = arr[i]!
      if (p !== s.p || p.type !== s.type || p.text !== s.text || p.image_url !== s.img) return false
      if (s.img !== undefined && s.img.url !== s.url) return false
    }
  }
  return true
}

function messageToText(m: Readonly<Record<string, unknown>>): string {
  let out = `${typeof m.role === 'string' ? m.role : ''}: ${contentToText(m.content)}`
  for (const key in m) {
    if (!Object.hasOwn(m, key) || key === 'role' || key === 'content') continue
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
