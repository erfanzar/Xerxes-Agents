// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'
import { canManageMcpName, maskedMcpStatus } from './configured.js'
import { MCPCandidateConnectionError, type MCPManager } from './manager.js'
import { removeMcpSettings, replaceMcpSettings, type McpSettingsStore } from './settingsStore.js'
import type { MCPServerConfig } from './types.js'

type Params = Record<string, unknown>
const stale = { ok: false, error: 'MCP settings changed; reload before saving' }
const conflict = { ok: false, error: 'MCP name conflicts with a project or runtime registration' }
const invalid = { ok: false, error: 'Invalid MCP settings. Check the server fields and try again.' }

export function readMcpSettings(store: McpSettingsStore, manager: MCPManager, editName: unknown) {
  const current = store.read()
  return {
    ok: true, source: store.path, revision: current.revision,
    servers: current.servers.map(server => ({
      name: server.name, enabled: server.enabled !== false, transport: server.transport ?? 'stdio',
      timeout_ms: server.timeoutMs ?? null, configured_fields: Object.keys(server).filter(k => k !== 'name'),
      state: maskedMcpStatus(manager.status(server.name)),
      // Launch strings can themselves be credentials (including positional
      // arguments and URL path segments). Only send presence and key names.
      ...(server.name === editName ? {
        allow_private_network: server.allowPrivateNetwork === true,
        env_keys: Object.keys(server.env ?? {}), header_keys: Object.keys(server.headers ?? {}),
      } : {}),
    })),
  }
}

// The terminal still sends whole env/headers replacements. Desktop patches
// individual keys so retaining a value never requires a round trip through JS.
function patchServer(name: string, existing: MCPServerConfig | undefined, changes: Params, secrets: unknown): Params | undefined {
  if ('name' in changes) return undefined
  const next: Params = { ...existing, ...changes, name }
  for (const [field, value] of Object.entries(changes)) if (value === null) delete next[field]
  if (secrets === undefined) return next
  if (!existing || !isRecord(secrets)) return undefined
  for (const [field, patch] of Object.entries(secrets)) {
    if ((field !== 'env' && field !== 'headers') || field in changes || !isRecord(patch)) return undefined
    const values = new Map(Object.entries(existing[field] ?? {}))
    for (const [key, value] of Object.entries(patch)) {
      if (!key || key === '__proto__') return undefined
      if (value === null) values.delete(key)
      else if (typeof value === 'string') values.set(key, value)
      else return undefined
    }
    if (field === 'headers' && new Set([...values.keys()].map(k => k.toLowerCase())).size !== values.size) return undefined
    if (values.size) next[field] = Object.fromEntries(values)
    else delete next[field]
  }
  return next
}

export async function saveMcpSettings(
  store: McpSettingsStore, manager: MCPManager, params: Params, signal: AbortSignal,
  activeManagers: () => ReadonlySet<MCPManager>, refresh: () => void,
) {
  const { name, revision, changes, secret_changes: secrets } = params
  const create = params.create === true, remove = params.remove === true
  if (typeof name !== 'string' || !name || name !== name.trim() || typeof revision !== 'string' ||
      (params.create !== undefined && typeof params.create !== 'boolean') ||
      (params.remove !== undefined && typeof params.remove !== 'boolean')) return invalid
  if (remove && (create || changes !== undefined || secrets !== undefined)) return invalid
  const current = store.read()
  if (current.revision !== revision) return stale
  const existing = current.servers.find(s => s.name === name)
  if (create ? !!existing : !existing) return { ok: false, error: create ? 'MCP server name already exists' : 'MCP server is not in the user settings file' }
  const targets = activeManagers()
  const checkTargets = () => {
    const active = activeManagers()
    if (!active.has(manager) || targets.size !== active.size || [...targets].some(m => !active.has(m))) throw stale
    if ([...targets].some(m => !canManageMcpName(m, store.path, name, create))) throw conflict
  }
  const next = isRecord(changes) && patchServer(name, existing, changes, secrets)
  if (!remove && !next) return invalid
  try {
    checkTargets()
    const saved = remove
      ? await removeMcpSettings([...targets], store, name, revision, signal, checkTargets)
      : await replaceMcpSettings([...targets], store, next, revision, signal, create, checkTargets)
    const warnings = [...saved.warnings ?? []]
    if ([...targets].some(m => m.lastFailure(name)?.operation === 'disconnect')) warnings.push('Previous MCP client cleanup failed')
    try { refresh() } catch { warnings.push('Settings saved, but tool inventory refresh failed; restart the daemon') }
    return { ok: true, revision: saved.revision, warnings, server: maskedMcpStatus(manager.status(name)) }
  } catch (error) {
    if (error === stale) return stale
    if (error === conflict) return conflict
    if (error instanceof MCPCandidateConnectionError) return { ok: false, code: 'mcp_candidate_failed', error: error.message }
    if (error instanceof TypeError) return invalid
    if (error instanceof Error && error.message.startsWith('MCP settings changed')) return stale
    return { ok: false, error: 'MCP settings were not saved. Check file permissions, size and the settings lock.' }
  }
}
