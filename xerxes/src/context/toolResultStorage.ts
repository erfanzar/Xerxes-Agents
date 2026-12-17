// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdirSync, readdirSync, readFileSync, statSync, unlinkSync, writeFileSync } from 'node:fs'
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'

import { lruGet, lruSet, nonNegInt, positiveInt } from './shared.js'

export const DEFAULT_TOOL_RESULT_INLINE_LIMIT_CHARS = 16_000
export const TOOL_RESULT_INLINE_BUDGET_CAP_CHARS = 100_000
const TOOL_RESULT_INLINE_WINDOW_SHARE = 0.15
const TOOL_RESULT_CHARS_PER_TOKEN = 4
export const DEFAULT_TOOL_RESULT_LRU_SIZE = 32
/** Suggested cap for callers that opt in to count-based pruning; live session stores never prune by count. */
export const DEFAULT_TOOL_RESULT_MAX_STORED_RESULTS = 100
export const TOOL_RESULT_REFERENCE_PREFIX = '[tool-result-ref:'
export const TOOL_RESULT_REFERENCE_SUFFIX = ']'

export interface ToolResultStoredFile { readonly modifiedAt: number; readonly name: string }
export interface ToolResultStorageFileSystem {
  exists(path: string): boolean; list(directory: string): readonly ToolResultStoredFile[]
  makeDirectory(directory: string): void; read(path: string): string
  remove(path: string): void; write(path: string, content: string): void
}
export interface ToolResultStorageOptions {
  readonly fileSystem?: ToolResultStorageFileSystem; readonly inlineLimit?: number
  readonly lruSize?: number; readonly maxStoredResults?: number; readonly sessionId?: string
}

export class ToolResultStorage {
  static readonly REF_PREFIX = TOOL_RESULT_REFERENCE_PREFIX
  static readonly REF_SUFFIX = TOOL_RESULT_REFERENCE_SUFFIX

  readonly directory: string; readonly inlineLimit: number
  private readonly cache = new Map<string, unknown>()
  private readonly fileSystem: ToolResultStorageFileSystem
  private readonly lruSize: number; private readonly maxStoredResults: number | undefined

  constructor(baseDirectory: string, options: ToolResultStorageOptions = {}) {
    if (!baseDirectory) throw new TypeError('baseDirectory must be non-empty')
    const sessionId = options.sessionId ?? 'default'
    if (!sessionId) throw new TypeError('sessionId must be non-empty')
    const base = resolve(baseDirectory)
    const directory = resolve(base, sessionId)
    const rel = relative(base, directory)
    if (!rel || rel === '..' || rel.startsWith(`..${sep}`) || isAbsolute(rel)) {
      throw new TypeError('sessionId must identify a directory within baseDirectory')
    }
    this.inlineLimit = nonNegInt(options.inlineLimit ?? DEFAULT_TOOL_RESULT_INLINE_LIMIT_CHARS, 'inlineLimit', TypeError)
    this.lruSize = positiveInt(options.lruSize ?? DEFAULT_TOOL_RESULT_LRU_SIZE, 'lruSize', TypeError)
    // Count-based pruning is opt-in: a live session's transcript keeps `<persisted-output path=…>` envelopes that
    // point at these files, so deleting them by count would break later reads. Stale session directories are
    // reclaimed by age and total size in storageHygiene, only for sessions that are not loaded.
    this.maxStoredResults = options.maxStoredResults === undefined ? undefined : positiveInt(options.maxStoredResults, 'maxStoredResults', TypeError)
    this.fileSystem = options.fileSystem ?? nodeFileSystem
    this.directory = directory
    this.fileSystem.makeDirectory(this.directory)
  }

  maybeStore(toolName: string, content: unknown): unknown {
    if (!toolName) throw new TypeError('toolName must be non-empty')
    const payload = serializeToolResultPayload(content)
    if (payload.length <= this.inlineLimit) return content
    const size = unicodeLength(payload)
    if (size <= this.inlineLimit) return content
    const digest = sha1Short(payload)
    const id = `${toolName}_${digest}`
    const path = this.pathFor(id)
    if (!this.fileSystem.exists(path)) {
      if (this.maxStoredResults !== undefined) this.prune(this.maxStoredResults - 1)
      this.fileSystem.write(path, payload)
    }
    lruSet(this.cache, id, content, this.lruSize)
    return `${TOOL_RESULT_REFERENCE_PREFIX}${id}:${size}:${digest}${TOOL_RESULT_REFERENCE_SUFFIX}`
  }

  fetch(referenceOrId: string): unknown | undefined {
    if (typeof referenceOrId !== 'string') return undefined
    const id = ToolResultStorage.parseRef(referenceOrId) ?? referenceOrId
    if (this.cache.has(id)) return lruGet(this.cache, id)
    const path = this.pathFor(id)
    if (!this.fileSystem.exists(path)) return undefined
    const raw = this.fileSystem.read(path)
    let value: unknown = raw
    try { value = JSON.parse(raw) as unknown } catch { /* raw string */ }
    lruSet(this.cache, id, value, this.lruSize)
    return value
  }

  listRefs(): string[] {
    return this.fileSystem.list(this.directory).filter(f => f.name.endsWith('.json')).map(f => f.name.slice(0, -5)).sort()
  }

  prune(keep = 100): number {
    const bounded = nonNegInt(keep, 'keep', TypeError)
    const files = this.fileSystem.list(this.directory).filter(f => f.name.endsWith('.json'))
    if (files.length <= bounded) return 0
    files.sort((a, b) => b.modifiedAt - a.modifiedAt || a.name.localeCompare(b.name))
    let removed = 0
    for (let i = bounded; i < files.length; i += 1) {
      const name = files[i]!.name
      try {
        this.fileSystem.remove(join(this.directory, name))
        this.cache.delete(name.slice(0, -5))
        removed += 1
      } catch (err) {
        if (!(typeof err === 'object' && err !== null && 'code' in err && err.code === 'ENOENT')) throw err
      }
    }
    return removed
  }

  static isRef(value: unknown): value is string {
    return typeof value === 'string' && value.startsWith(TOOL_RESULT_REFERENCE_PREFIX) && value.endsWith(TOOL_RESULT_REFERENCE_SUFFIX)
  }

  static parseRef(value: string): string | undefined {
    return ToolResultStorage.isRef(value)
      ? value.slice(TOOL_RESULT_REFERENCE_PREFIX.length, -TOOL_RESULT_REFERENCE_SUFFIX.length).split(':', 1)[0]
      : undefined
  }

  pathFor(referenceId: string): string {
    if (!referenceId || referenceId.includes('/') || referenceId.includes('\\')) {
      throw new TypeError('tool-result reference ID must not contain a path separator')
    }
    return join(this.directory, `${referenceId}.json`)
  }
}

/** Inline budget for one tool result: about 15% of the model context window in characters,
 * never below the 16k floor (also used when the window is unknown) and never above the cap. */
export function toolResultInlineBudgetChars(contextWindowTokens: number | undefined): number {
  if (contextWindowTokens === undefined || !Number.isFinite(contextWindowTokens) || contextWindowTokens <= 0) return DEFAULT_TOOL_RESULT_INLINE_LIMIT_CHARS
  const scaled = Math.floor(contextWindowTokens * TOOL_RESULT_INLINE_WINDOW_SHARE * TOOL_RESULT_CHARS_PER_TOKEN)
  return Math.min(TOOL_RESULT_INLINE_BUDGET_CAP_CHARS, Math.max(DEFAULT_TOOL_RESULT_INLINE_LIMIT_CHARS, scaled))
}

export function serializeToolResultPayload(content: unknown): string {
  if (typeof content === 'string') return content
  try { return JSON.stringify(content) ?? String(content) } catch { return String(content) }
}

export const sha1Short = (content: string): string => new Bun.CryptoHasher('sha1').update(content).digest('hex').slice(0, 12)

function unicodeLength(value: string): number {
  let count = value.length
  for (let i = 0; i < value.length - 1; i += 1) {
    const c = value.charCodeAt(i)
    if (c >= 0xd800 && c <= 0xdbff) {
      const next = value.charCodeAt(i + 1)
      if (next >= 0xdc00 && next <= 0xdfff) { count -= 1; i += 1 }
    }
  }
  return count
}

interface DirCacheEntry { dirMtimeMs: number; dirIno: number; readonly files: Map<string, number> }
const dirCache = new Map<string, DirCacheEntry>()
const MAX_DIR_CACHE = 32

function syncDirCache(directory: string): DirCacheEntry | undefined {
  let st: { mtimeMs: number; ino: number }
  try { st = statSync(directory) } catch { dirCache.delete(directory); return undefined }
  const cached = lruGet(dirCache, directory, MAX_DIR_CACHE)
  if (cached && cached.dirMtimeMs === st.mtimeMs && cached.dirIno === st.ino) return cached
  const files = new Map<string, number>()
  for (const e of readdirSync(directory, { withFileTypes: true })) {
    if (e.isFile()) try { files.set(e.name, statSync(join(directory, e.name)).mtimeMs) } catch { /* gone */ }
  }
  const fresh: DirCacheEntry = { dirMtimeMs: st.mtimeMs, dirIno: st.ino, files }
  lruSet(dirCache, directory, fresh, MAX_DIR_CACHE)
  return fresh
}

function touchDir(path: string, addFile: boolean): void {
  const dir = dirname(path)
  const cached = dirCache.get(dir)
  if (!cached) return
  try {
    if (addFile) cached.files.set(basename(path), statSync(path).mtimeMs)
    else cached.files.delete(basename(path))
    const st = statSync(dir)
    cached.dirMtimeMs = st.mtimeMs; cached.dirIno = st.ino
  } catch { dirCache.delete(dir) }
}

const nodeFileSystem: ToolResultStorageFileSystem = {
  exists: path => syncDirCache(dirname(path))?.files.has(basename(path)) ?? false,
  list(directory) {
    const entry = syncDirCache(directory)
    if (!entry) return []
    const out: ToolResultStoredFile[] = []
    for (const [name, modifiedAt] of entry.files) out.push({ name, modifiedAt })
    return out
  },
  makeDirectory: directory => { if (!syncDirCache(directory)) mkdirSync(directory, { recursive: true }) },
  read: path => readFileSync(path, 'utf8'),
  remove: path => { unlinkSync(path); touchDir(path, false) },
  write: (path, content) => { writeFileSync(path, content, 'utf8'); touchDir(path, true) },
}
