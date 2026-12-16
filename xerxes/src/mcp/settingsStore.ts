// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, randomUUID } from 'node:crypto'
import { closeSync, constants, fsyncSync, linkSync, openSync, renameSync, unlinkSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'

import { isAlreadyExistsError } from '../core/atomicFs.js'
import { isRecord } from '../core/parse.js'
import { extraMcpFields, parseMcpConfigDocument, parseMcpServerConfig } from './config.js'
import { readMcpDocument } from './document.js'
import { MCPManager } from './manager.js'
import type { MCPServerConfig } from './types.js'

const sha256 = (s: string) => createHash('sha256').update(s).digest('hex')
const MISSING_REVISION = sha256('xerxes:mcp:missing')

export interface McpSettingsSnapshot {
  readonly revision: string
  readonly servers: readonly MCPServerConfig[]
  readonly warnings?: readonly string[]
}

// Patch exactly one original entry. Keep the document shape, wrapper metadata,
// unrelated entries and extension fields that the transport parser does not own.
function updatedDocument(source: string | undefined, name: string, config?: MCPServerConfig): string {
  const doc: unknown = source === undefined ? { servers: [] } : JSON.parse(source)
  const list: unknown[] | undefined = Array.isArray(doc) ? doc : isRecord(doc) && Array.isArray(doc.servers) ? doc.servers : undefined
  const merge = (previous: unknown, next: MCPServerConfig) => {
    const raw = isRecord(previous) ? previous : {}
    return { ...extraMcpFields(raw), ...next,
      ...(next.clientInfo && isRecord(raw.clientInfo) ? { clientInfo: { ...raw.clientInfo, ...next.clientInfo } } : {}) }
  }
  if (list) {
    const index = list.findIndex(row => isRecord(row) && typeof row.name === 'string' && row.name.trim() === name)
    if (!config) list.splice(index, 1)
    else if (index < 0) list.push(config)
    else list[index] = merge(list[index], config)
  } else if (isRecord(doc)) {
    const key = Object.keys(doc).find(k => k.trim() === name) ?? name
    if (!config) delete doc[key]
    else {
      const { name: _name, ...entry } = merge(doc[key], config)
      Object.defineProperty(doc, key, { value: entry, enumerable: true })
    }
  } else throw new Error('Invalid MCP settings document')
  return JSON.stringify(doc, null, 2) + '\n'
}

export class McpSettingsStore {
  constructor(readonly path: string) {}

  read(): McpSettingsSnapshot {
    return this.snapshot(readMcpDocument(this.path, true))
  }

  private snapshot(source: string | undefined): McpSettingsSnapshot {
    if (source === undefined) return { revision: MISSING_REVISION, servers: [] }
    const parsed = parseMcpConfigDocument(source, this.path)
    if (parsed.warnings.length) throw new Error('MCP settings contain invalid entries; repair the file before editing settings')
    if (new Set(parsed.servers.map(s => s.name)).size !== parsed.servers.length) throw new Error('MCP settings contain duplicate names; repair the file before editing settings')
    return { revision: sha256(source), servers: parsed.servers }
  }

  replace(value: unknown, revision: string, create = false): McpSettingsSnapshot {
    const parsed = parseMcpServerConfig(value)
    if (!parsed.ok) throw new TypeError(parsed.error)
    return this.commit(parsed.config.name, revision, create, parsed.config)
  }

  remove(name: string, revision: string): McpSettingsSnapshot {
    return this.commit(name, revision, false)
  }

  private commit(name: string, revision: string, create: boolean, config?: MCPServerConfig): McpSettingsSnapshot {
    if (!/^[a-f0-9]{64}$/.test(revision)) throw new Error('Invalid MCP settings revision')
    const lockPath = `${this.path}.settings-lock`
    let lock: number
    try { lock = openSync(lockPath, 'wx', 0o600) }
    catch (error) {
      if (isAlreadyExistsError(error)) throw new Error('MCP settings are locked by another edit or an interrupted writer; inspect the settings lock before retrying')
      throw error
    }
    const temp = join(dirname(this.path), `.mcp-settings-${randomUUID()}.tmp`)
    let tempExists = false
    let committed: { revision: string; servers: readonly MCPServerConfig[]; warnings?: string[] } | undefined
    try {
      writeFileSync(lock, JSON.stringify({ pid: process.pid, createdAt: Date.now() }))
      fsyncSync(lock)
      const original = readMcpDocument(this.path, true)
      const current = this.snapshot(original)
      if (current.revision !== revision) throw new Error('MCP settings changed; reload before saving')
      const exists = current.servers.some(s => s.name === name)
      if (create ? exists : !exists) throw new Error(create ? 'MCP server name already exists' : 'MCP server is not in this settings file; reload before saving')
      const source = updatedDocument(original, name, config)
      const { servers } = this.snapshot(source)
      if (Buffer.byteLength(source) > 1_048_576) throw new Error('MCP settings exceed 1 MiB')
      const fd = openSync(temp, 'wx', 0o600)
      tempExists = true
      try { writeFileSync(fd, source); fsyncSync(fd) } finally { closeSync(fd) }
      if (this.read().revision !== revision) throw new Error('MCP settings changed during save; reload before saving')
      const result = { revision: sha256(source), servers }
      if (revision === MISSING_REVISION) linkSync(temp, this.path)
      else renameSync(temp, this.path)
      committed = result
      tempExists = revision === MISSING_REVISION
      let dir: number | undefined
      try { dir = openSync(dirname(this.path), constants.O_RDONLY); fsyncSync(dir) }
      catch { committed.warnings = ['MCP settings saved, but directory synchronization failed; crash durability is uncertain'] }
      finally { if (dir !== undefined) try { closeSync(dir) } catch { (committed.warnings ??= []).push('MCP settings directory handle cleanup failed') } }
      return committed
    } finally {
      const cleanupErrors: string[] = []
      try { closeSync(lock) } catch { cleanupErrors.push('lock handle') }
      try { if (tempExists) unlinkSync(temp) } catch { cleanupErrors.push('temporary file') }
      try { unlinkSync(lockPath) } catch { cleanupErrors.push('settings lock') }
      if (cleanupErrors.length) {
        const warning = `MCP settings cleanup failed for ${cleanupErrors.join(', ')}; inspect before retrying`
        if (committed) (committed.warnings ??= []).push(warning); else throw new Error(warning)
      }
    }
  }
}

export async function replaceMcpSettings(
  manager: MCPManager | readonly MCPManager[], store: McpSettingsStore, value: unknown, revision: string, signal?: AbortSignal, create = false,
  beforeCommit?: () => void,
): Promise<McpSettingsSnapshot> {
  const parsed = parseMcpServerConfig(value)
  if (!parsed.ok) throw new TypeError(parsed.error)
  return commitMcpSettings(manager, store, { kind: create ? 'create' : 'upsert', config: parsed.config }, revision, signal, beforeCommit)
}

export function removeMcpSettings(
  manager: MCPManager | readonly MCPManager[], store: McpSettingsStore, name: string, revision: string, signal?: AbortSignal,
  beforeCommit?: () => void,
): Promise<McpSettingsSnapshot> {
  return commitMcpSettings(manager, store, { kind: 'remove', name }, revision, signal, beforeCommit)
}

async function commitMcpSettings(
  manager: MCPManager | readonly MCPManager[], store: McpSettingsStore,
  change: { kind: 'remove'; name: string } | { kind: 'create' | 'upsert'; config: MCPServerConfig },
  revision: string, signal?: AbortSignal, beforeCommit?: () => void,
): Promise<McpSettingsSnapshot> {
  const settings = store.read()
  if (settings.revision !== revision) throw new Error('MCP settings changed; reload before saving')
  const name = change.kind === 'remove' ? change.name : change.config.name
  const exists = settings.servers.some(s => s.name === name), create = change.kind === 'create'
  if (create ? exists : !exists) throw new Error(create ? 'MCP server name already exists' : 'MCP server is not in this settings file')
  const managers = manager instanceof MCPManager ? [manager] : manager
  let saved: McpSettingsSnapshot | undefined
  await MCPManager.stageSettings(managers, change, signal, () => {
    beforeCommit?.()
    saved = change.kind === 'remove' ? store.remove(name, revision) : store.replace(change.config, revision, create)
  }, true)
  if (!saved) throw new Error('MCP settings were not committed')
  return saved
}
