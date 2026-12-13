// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, randomUUID } from 'node:crypto'
import { closeSync, constants, fsyncSync, linkSync, openSync, renameSync, unlinkSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'

import { isAlreadyExistsError } from '../core/atomicFs.js'
import { parseMcpConfigDocument, parseMcpServerConfig } from './config.js'
import { readMcpDocument } from './document.js'
import type { MCPManager } from './manager.js'
import type { MCPServerConfig } from './types.js'

const sha256 = (s: string) => createHash('sha256').update(s).digest('hex')
const MISSING_REVISION = sha256('xerxes:mcp:missing')

export interface McpSettingsSnapshot {
  readonly revision: string
  readonly servers: readonly MCPServerConfig[]
  readonly warnings?: readonly string[]
}

export class McpSettingsStore {
  constructor(readonly path: string) {}

  read(): McpSettingsSnapshot {
    const source = readMcpDocument(this.path, true)
    if (source === undefined) return { revision: MISSING_REVISION, servers: [] }
    const parsed = parseMcpConfigDocument(source, this.path)
    if (parsed.warnings.length) throw new Error('MCP settings contain invalid entries; repair the file before editing settings')
    if (new Set(parsed.servers.map(s => s.name)).size !== parsed.servers.length) throw new Error('MCP settings contain duplicate names; repair the file before editing settings')
    return { revision: sha256(source), servers: parsed.servers }
  }

  replace(value: unknown, revision: string, create = false): McpSettingsSnapshot {
    const parsed = parseMcpServerConfig(value)
    if (!parsed.ok) throw new TypeError(parsed.error)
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
      const current = this.read()
      if (current.revision !== revision) throw new Error('MCP settings changed; reload before saving')
      const exists = current.servers.some(s => s.name === parsed.config.name)
      if (create ? exists : !exists) throw new Error(create ? 'MCP server name already exists' : 'MCP server is not in this settings file; reload before saving')
      const servers = create ? [...current.servers, parsed.config] : current.servers.map(s => s.name === parsed.config.name ? parsed.config : s)
      const source = `${JSON.stringify({ servers }, null, 2)}\n`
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
  manager: MCPManager, store: McpSettingsStore, value: unknown, revision: string, signal?: AbortSignal, create = false,
): Promise<McpSettingsSnapshot> {
  const parsed = parseMcpServerConfig(value)
  if (!parsed.ok) throw new TypeError(parsed.error)
  const settings = store.read()
  if (settings.revision !== revision) throw new Error('MCP settings changed; reload before saving')
  const exists = settings.servers.some(s => s.name === parsed.config.name)
  if (create ? exists : !exists) throw new Error(create ? 'MCP server name already exists' : 'MCP server is not in this settings file')
  let saved: McpSettingsSnapshot | undefined
  await (create ? manager.createServer : manager.replaceServer).call(manager, parsed.config, signal, () => {
    saved = store.replace(parsed.config, revision, create)
    return undefined
  })
  if (!saved) throw new Error('MCP settings were not committed')
  return saved
}
