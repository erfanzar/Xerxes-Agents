// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isPlainObject } from '../../client/wireSchema.js'
import type { McpServerStatus } from './types.js'

export interface McpConfigRow extends McpServerStatus {
  readonly name: string
  readonly source?: 'user' | 'project' | 'runtime'
  readonly conflict?: boolean
  readonly shadowsProject?: boolean
  readonly saved: boolean
  readonly enabled: boolean
  readonly live: boolean
  readonly pending: boolean
}

export interface McpConfigSnapshot {
  readonly revision?: string
  readonly path: string | null
  readonly warnings: readonly string[]
  readonly reloadBlocked: boolean
  readonly hasManager: boolean
  readonly legacy?: true
  readonly rows: readonly McpConfigRow[]
}

const count = (value: unknown): number => typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : 0
const status = (row: Record<string, unknown>): McpServerStatus => ({
  connected: row.connected === true, tools: count(row.tools), resources: count(row.resources), prompts: count(row.prompts),
  // Never retain raw command output, config keys/values, URLs or server errors.
})

const printable = (value: unknown, max: number): value is string =>
  typeof value === 'string' && value.trim().length > 0 && value.length <= max && !/[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]/.test(value)

export function parseMcpConfigSnapshot(result: Record<string, unknown>): McpConfigSnapshot | null {
  if (!('reload_blocked' in result) && !('warnings' in result)) return null // Older daemon exposed only manager state.
  if (typeof result.reload_blocked !== 'boolean' || typeof result.configured !== 'boolean' || !Array.isArray(result.warnings) || !isPlainObject(result.servers)) throw new Error('Invalid MCP configuration status')
  const rows: McpConfigRow[] = []
  for (const [name, row] of Object.entries(result.servers)) {
    if (!isPlainObject(row) || [row.configured, row.enabled, row.live, row.pending].some(flag => typeof flag !== 'boolean')) throw new Error('Invalid MCP server status')
    if (!printable(name, 128)) continue
    const source = row.source
    rows.push({ name, ...(source === 'user' || source === 'project' || source === 'runtime' ? { source } : {}),
      ...(row.conflict === true ? { conflict: true } : {}), ...(row.shadows_project === true ? { shadowsProject: true } : {}),
      saved: row.configured === true, enabled: row.enabled === true, live: row.live === true, pending: row.pending === true, ...status(row) })
  }
  // Only accept the daemon's display-safe path and redacted diagnostics, not raw server errors.
  const path = result.config_path
  const warnings = result.warnings.slice(0, 20).map(value => printable(value, 500) ? value : 'Check mcp.json for invalid settings, then refresh.')
  if (rows.length !== Object.keys(result.servers).length) warnings.push('Check mcp.json for invalid server names, then refresh.')
  const revision = result.settings_revision
  return { path: printable(path, 1024) ? path : null, warnings, reloadBlocked: result.reload_blocked, hasManager: result.configured, rows,
    ...(typeof revision === 'string' && /^[a-f0-9]{64}$/.test(revision) ? { revision } : {}) }
}

export function parseLegacyMcpStatus(raw: unknown): Record<string, McpServerStatus> {
  if (!isPlainObject(raw)) throw new Error('Invalid MCP server status')
  return Object.fromEntries(Object.entries(raw).flatMap(([name, row]) =>
    printable(name, 128) && isPlainObject(row) ? [[name, status(row)]] : []))
}

export function legacyMcpConfig(settings: Record<string, unknown> | null, runtime: Record<string, McpServerStatus>): McpConfigSnapshot {
  const live = new Map(Object.entries(runtime)), rows: McpConfigRow[] = [], warnings: string[] = []
  let path: string | null = null
  if (settings?.ok === true && Array.isArray(settings.servers)) {
    const source = settings.source
    if (printable(source, 1024)) path = source.replace(/^\/(?:Users|home)\/[^/]+(?=\/\.xerxes\/mcp\.json$)/, '~')
    const seen = new Set<string>()
    for (const row of settings.servers) {
      if (!isPlainObject(row) || !printable(row.name, 128) || seen.has(row.name) || typeof row.enabled !== 'boolean') {
        if (!warnings.length) warnings.push('Some MCP entries could not be read. Check the server names and settings in mcp.json, then refresh.')
        continue
      }
      seen.add(row.name)
      const state = live.get(row.name)
      rows.push({ name: row.name, saved: true, enabled: row.enabled, live: !!state, pending: false, ...(state ?? status({})) })
      live.delete(row.name)
    }
  } else {
    warnings.push('Could not read saved MCP settings. Check the daemon host’s mcp.json for valid JSON, server entries and read permissions, then refresh.')
  }
  for (const [name, state] of live) rows.push({ name, saved: false, enabled: true, live: true, pending: false, ...state })
  return { path, warnings, reloadBlocked: true, hasManager: false, legacy: true, rows }
}
