// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { statSync } from 'node:fs'
import { dirname } from 'node:path'

import { isRecord, stableJson } from '../core/parse.js'

export const CACHEABLE_TOOL_NAMES = Object.freeze(['ReadFile', 'GlobTool', 'GrepTool', 'ListDir'] as const)

export type ToolCacheInput = Readonly<Record<string, unknown>>
export type ToolCacheExecutor = (toolName: string, toolInput: ToolCacheInput) => string | Promise<string>
export type CachedToolCacheExecutor = (toolName: string, toolInput: ToolCacheInput) => Promise<string>
export type ToolCacheFileStat = (path: string) => ToolCacheFileMetadata | undefined
export interface ToolCacheFileMetadata { readonly mtimeMs: number; readonly size: number }
export interface ToolOutputCacheOptions { readonly fileStat?: ToolCacheFileStat; readonly maxEntryBytes?: number; readonly maxEntries?: number; readonly monotonicNow?: () => number; readonly ttlSeconds?: number }
export interface ToolCacheInvalidationOptions { readonly filePath?: string; readonly toolName?: string }
export interface ToolOutputCacheStats { readonly hitRate: number; readonly hits: number; readonly misses: number; readonly size: number }

export class ToolOutputCacheError extends Error {
  constructor(message: string) { super(message); this.name = 'ToolOutputCacheError' }
}

interface CacheEntry { readonly filePaths: readonly string[]; readonly insertedAt: number; readonly result: string; readonly toolName: string }

const CACHEABLE_TOOLS = new Set<string>(CACHEABLE_TOOL_NAMES)
const DEFAULT_MAX_ENTRIES = 200, DEFAULT_MAX_ENTRY_BYTES = 256 * 1_024, DEFAULT_TTL_SECONDS = 300

/** Bounded LRU cache for output from explicitly allowlisted read-only tools. */
export class ToolOutputCache {
  private readonly entries = new Map<string, CacheEntry>()
  private readonly fileStat: ToolCacheFileStat
  private readonly maxEntries: number
  private readonly maxEntryBytes: number
  private readonly monotonicNow: () => number
  private readonly ttlSeconds: number
  private hits = 0
  private misses = 0

  constructor(options: ToolOutputCacheOptions = {}) {
    this.maxEntries = requirePositiveInteger(options.maxEntries ?? DEFAULT_MAX_ENTRIES, 'maxEntries')
    this.maxEntryBytes = requirePositiveInteger(options.maxEntryBytes ?? DEFAULT_MAX_ENTRY_BYTES, 'maxEntryBytes')
    this.ttlSeconds = requireNonNegativeFinite(options.ttlSeconds ?? DEFAULT_TTL_SECONDS, 'ttlSeconds')
    this.monotonicNow = options.monotonicNow ?? (() => performance.now() / 1_000)
    this.fileStat = options.fileStat ?? defaultFileStat
  }

  get hitRate(): number { const total = this.hits + this.misses; return total === 0 ? 0 : this.hits / total }
  get size(): number { return this.entries.size }
  get stats(): ToolOutputCacheStats { return Object.freeze({ hitRate: this.hitRate, hits: this.hits, misses: this.misses, size: this.size }) }

  get(toolName: string, toolInput: ToolCacheInput): string | undefined {
    if (!isCacheableTool(toolName)) return undefined
    const key = this.makeKey(toolName, toolInput).key, entry = this.entries.get(key)
    if (!entry || this.now() - entry.insertedAt > this.ttlSeconds) {
      if (entry) this.entries.delete(key)
      this.misses += 1
      return undefined
    }
    this.entries.delete(key); this.entries.set(key, entry); this.hits += 1
    return entry.result
  }

  put(toolName: string, toolInput: ToolCacheInput, result: string): void {
    if (!isCacheableTool(toolName)) return
    if (typeof result !== 'string') throw new ToolOutputCacheError('tool cache result must be a string')
    if (Buffer.byteLength(result, 'utf8') > this.maxEntryBytes) return
    const cacheKey = this.makeKey(toolName, toolInput)
    this.entries.delete(cacheKey.key)
    this.entries.set(cacheKey.key, { filePaths: cacheKey.filePaths, insertedAt: this.now(), result, toolName })
    while (this.entries.size > this.maxEntries) { const oldest = this.entries.keys().next().value; if (oldest === undefined) return; this.entries.delete(oldest) }
  }

  invalidate(options: ToolCacheInvalidationOptions = {}): number {
    if (options.toolName === undefined && options.filePath === undefined) { const n = this.entries.size; this.entries.clear(); return n }
    if (options.filePath !== undefined) requireNonEmpty(options.filePath, 'filePath')
    if (options.toolName !== undefined) requireNonEmpty(options.toolName, 'toolName')
    let removed = 0
    for (const [key, entry] of this.entries) {
      if ((options.toolName !== undefined && entry.toolName !== options.toolName) || (options.filePath !== undefined && !entry.filePaths.includes(options.filePath))) continue
      this.entries.delete(key); removed += 1
    }
    return removed
  }

  wrap(executor: ToolCacheExecutor): CachedToolCacheExecutor {
    if (typeof executor !== 'function') throw new ToolOutputCacheError('tool cache executor must be a function')
    return async (toolName, toolInput) => {
      const cached = this.get(toolName, toolInput)
      if (cached !== undefined) return cached
      const result = await executor(toolName, toolInput)
      this.put(toolName, toolInput, result)
      return result
    }
  }

  private makeKey(toolName: string, toolInput: ToolCacheInput): { readonly filePaths: readonly string[]; readonly key: string } {
    const filePaths = extractToolFilePaths(toolInput)
    const sig = filePaths.length === 0 ? 'no-files' : filePaths.map(path => {
      try {
        const meta = this.fileStat(path)
        return meta ? `${requireNonNegativeFinite(meta.mtimeMs, 'file mtimeMs')}:${requireNonNegativeFinite(meta.size, 'file size')}` : 'missing'
      } catch { return 'missing' }
    }).join('|')
    return { filePaths, key: `${toolCacheContentKey(toolName, toolInput)}:${sig}` }
  }

  private now(): number { return requireNonNegativeFinite(this.monotonicNow(), 'monotonicNow result') }
}

/** Extract dependency paths used for mtime/size cache invalidation. */
export function extractToolFilePaths(toolInput: ToolCacheInput): string[] {
  requireInput(toolInput)
  const paths: string[] = []
  for (const key of ['file_path', 'path', 'directory', 'dir']) if (typeof toolInput[key] === 'string') paths.push(toolInput[key])
  if (typeof toolInput.pattern === 'string' && toolInput.pattern.includes('/')) paths.push(dirname(toolInput.pattern))
  return paths
}

/** Deterministic 16-character SHA-256 digest for a tool name and JSON-like input. */
export function toolCacheContentKey(toolName: string, toolInput: ToolCacheInput): string {
  requireNonEmpty(toolName, 'toolName'); requireInput(toolInput)
  return new Bun.CryptoHasher('sha256').update(stableJson({ input: toolInput, tool: toolName })).digest('hex').slice(0, 16)
}

const defaultFileStat = (path: string): ToolCacheFileMetadata | undefined => { try { const d = statSync(path); return { mtimeMs: d.mtimeMs, size: d.size } } catch { return undefined } }
const isCacheableTool = (name: string): boolean => typeof name === 'string' && CACHEABLE_TOOLS.has(name)
const requireNonEmpty = (v: unknown, name: string): void => { if (typeof v !== 'string' || !v) throw new ToolOutputCacheError(`${name} must be a non-empty string`) }
function requireInput(value: unknown): asserts value is ToolCacheInput { if (!isRecord(value)) throw new ToolOutputCacheError('toolInput must be an object') }
const requireNonNegativeFinite = (v: number, name: string): number => { if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) throw new ToolOutputCacheError(`${name} must be a non-negative finite number`); return v }
const requirePositiveInteger = (v: number, name: string): number => { if (!Number.isInteger(v) || v < 1) throw new ToolOutputCacheError(`${name} must be a positive integer`); return v }
