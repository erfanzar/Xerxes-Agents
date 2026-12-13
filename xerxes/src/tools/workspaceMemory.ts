// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, readFile, rename, rm } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { isMissingFileError } from '../core/atomicFs.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import type { ToolDefinition } from '../types/toolCalls.js'
import { optionalInteger, requiredString } from './inputs.js'
import { WorkspacePathResolver } from './pathSafety.js'
import { sInt, sStr, toolDef } from './schemaKit.js'

export type WorkspaceMemoryKind = 'memory' | 'user'
export interface WorkspaceMemoryStoreOptions { readonly paths?: WorkspacePathResolver; readonly workspaceRoot?: string }
export interface WorkspaceMemoryEntry { readonly content: string; readonly id: number }
export interface WorkspaceMemoryToolsOptions extends WorkspaceMemoryStoreOptions { readonly store?: WorkspaceMemoryStore }

interface Failure { readonly error: string; readonly ok: false }
type MutationResult = { readonly content: string; readonly id: number; readonly ok: true } | Failure

const failure = (error: string): Failure => ({ ok: false, error })
const cleanLine = (content: string): string | Failure => {
  const cleaned = content.trim()
  if (!cleaned) return failure('content required')
  return /[\r\n]/.test(cleaned) ? failure('content must be a single line') : cleaned
}

/** Line-oriented workspace notes (MEMORY.md / USER.md) with per-kind lock and atomic rename. */
export class WorkspaceMemoryStore {
  readonly paths: WorkspacePathResolver
  private readonly locks = new Map<WorkspaceMemoryKind, Promise<void>>()

  constructor(options: WorkspaceMemoryStoreOptions = {}) {
    this.paths = options.paths ?? new WorkspacePathResolver(options.workspaceRoot)
  }

  async add(kind: WorkspaceMemoryKind, content: string): Promise<MutationResult> {
    const cleaned = cleanLine(content)
    if (typeof cleaned !== 'string') return cleaned
    return this.withLock(kind, async () => {
      const lines = await this.readLines(kind)
      lines.push(cleaned)
      await this.writeLines(kind, lines)
      return { ok: true, id: lines.length, content: cleaned }
    })
  }

  async list(kind: WorkspaceMemoryKind, limit?: number): Promise<{ readonly items: readonly WorkspaceMemoryEntry[]; readonly ok: true }> {
    const entries = (await this.readLines(kind)).map((content, i) => ({ id: i + 1, content }))
    return { ok: true, items: limit === undefined ? entries : entries.slice(-validateLimit(limit)) }
  }

  async remove(kind: WorkspaceMemoryKind, entryId: number): Promise<MutationResult> {
    return this.withLock(kind, async () => {
      const lines = await this.readLines(kind)
      if (!hasEntry(lines, entryId)) return failure(`id ${entryId} not found`)
      const [content] = lines.splice(entryId - 1, 1)
      await this.writeLines(kind, lines)
      return { ok: true, id: entryId, content: content ?? '' }
    })
  }

  async replace(kind: WorkspaceMemoryKind, entryId: number, content: string): Promise<MutationResult> {
    const cleaned = cleanLine(content)
    if (typeof cleaned !== 'string') return cleaned
    return this.withLock(kind, async () => {
      const lines = await this.readLines(kind)
      if (!hasEntry(lines, entryId)) return failure(`id ${entryId} not found`)
      lines[entryId - 1] = cleaned
      await this.writeLines(kind, lines)
      return { ok: true, id: entryId, content: cleaned }
    })
  }

  private async readLines(kind: WorkspaceMemoryKind): Promise<string[]> {
    const target = await this.paths.resolve(kind === 'memory' ? 'MEMORY.md' : 'USER.md')
    try { return (await readFile(target, 'utf8')).split(/\r?\n/).filter(l => Boolean(l.trim())) }
    catch (error) { if (isMissingFileError(error)) return []; throw error }
  }

  private async writeLines(kind: WorkspaceMemoryKind, lines: readonly string[]): Promise<void> {
    const target = await this.paths.resolve(kind === 'memory' ? 'MEMORY.md' : 'USER.md')
    await mkdir(dirname(target), { recursive: true })
    const temporary = join(dirname(target), `.${kind}.${crypto.randomUUID()}.tmp`)
    try {
      await Bun.write(temporary, lines.length ? `${lines.join('\n')}\n` : '')
      await rename(await this.paths.recheck(temporary), await this.paths.recheck(target))
    } finally { await rm(temporary, { force: true }) }
  }

  private async withLock<T>(kind: WorkspaceMemoryKind, operation: () => Promise<T>): Promise<T> {
    const previous = this.locks.get(kind) ?? Promise.resolve()
    let release: (() => void) | undefined
    const current = new Promise<void>(r => { release = r })
    this.locks.set(kind, current)
    await previous
    try { return await operation() }
    finally { release?.(); if (this.locks.get(kind) === current) this.locks.delete(kind) }
  }
}

const kindDefs = (p: string, file: string) => [
  toolDef(`${p}_add`, `Add one line to workspace ${file}.`, { content: sStr() }, ['content']),
  toolDef(`${p}_list`, `List line entries in workspace ${file}.`, { limit: sInt(undefined, { minimum: 1 }) }),
  toolDef(`${p}_replace`, `Replace one 1-based line in workspace ${file}.`, { entry_id: sInt(undefined, { minimum: 1 }), content: sStr() }, ['entry_id', 'content']),
  toolDef(`${p}_remove`, `Remove one 1-based line in workspace ${file}.`, { entry_id: sInt(undefined, { minimum: 1 }) }, ['entry_id']),
] as const

export const [MEMORY_ADD_DEFINITION, MEMORY_LIST_DEFINITION, MEMORY_REPLACE_DEFINITION, MEMORY_REMOVE_DEFINITION] = kindDefs('memory', 'MEMORY.md')
export const [USER_ADD_DEFINITION, USER_LIST_DEFINITION, USER_REPLACE_DEFINITION, USER_REMOVE_DEFINITION] = kindDefs('user', 'USER.md')

export const WORKSPACE_MEMORY_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  MEMORY_ADD_DEFINITION, MEMORY_LIST_DEFINITION, MEMORY_REPLACE_DEFINITION, MEMORY_REMOVE_DEFINITION,
  USER_ADD_DEFINITION, USER_LIST_DEFINITION, USER_REPLACE_DEFINITION, USER_REMOVE_DEFINITION,
]

export function registerWorkspaceMemoryTools(registry: ToolRegistry, options: WorkspaceMemoryToolsOptions = {}): WorkspaceMemoryStore {
  const store = options.store ?? new WorkspaceMemoryStore(options)
  for (const [kind, add, list, replace, remove] of [
    ['memory', MEMORY_ADD_DEFINITION, MEMORY_LIST_DEFINITION, MEMORY_REPLACE_DEFINITION, MEMORY_REMOVE_DEFINITION],
    ['user', USER_ADD_DEFINITION, USER_LIST_DEFINITION, USER_REPLACE_DEFINITION, USER_REMOVE_DEFINITION],
  ] as const) {
    registry.register(add, i => store.add(kind, requiredString(i, 'content')))
    registry.register(list, i => store.list(kind, i.limit === undefined ? undefined : validateLimit(optionalInteger(i, 'limit', 1))))
    registry.register(replace, i => store.replace(kind, validateLimit(optionalInteger(i, 'entry_id', 0)), requiredString(i, 'content')))
    registry.register(remove, i => store.remove(kind, validateLimit(optionalInteger(i, 'entry_id', 0))))
  }
  return store
}

function validateLimit(value: number): number {
  if (!Number.isInteger(value) || value < 1) throw new Error('entry_id and limit must be positive integers')
  return value
}
const hasEntry = (lines: readonly string[], id: number): boolean => Number.isInteger(id) && id >= 1 && id <= lines.length
