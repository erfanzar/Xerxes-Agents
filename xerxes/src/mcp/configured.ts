// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'
import { homedir } from 'node:os'
import { join, sep } from 'node:path'

import { loadMcpConfig } from './config.js'
import type { MCPManager, MCPServerStatus } from './manager.js'
import type { McpSettingsStore } from './settingsStore.js'
import type { MCPServerConfig } from './types.js'

export interface ConfiguredMcpOptions {
  readonly home: string
  readonly workspace: string
  readonly allowWorkspace: boolean
  readonly report: (message: string) => void
  readonly onConnected?: (name: string) => void
}

// Keep the daemon's exact startup trust decision, never a caller-supplied project path.
const sources = new WeakMap<MCPManager, { path: string; projectPath: string; allowWorkspace: boolean }>()

function readConfiguration(manager?: MCPManager, settingsPath?: string, store?: McpSettingsStore) {
  const source = manager && sources.get(manager)
  const path = source?.path ?? settingsPath
  const servers = new Map<string, MCPServerConfig>(), warnings: string[] = []
  const projectNames = new Set<string>(), shadowed = new Set<string>()
  let revision: string | undefined, blocked = false
  const warn = (message: string, fatal = true) => {
    blocked ||= fatal
    if (warnings.length < 20 && !warnings.includes(message)) warnings.push(message)
  }
  const read = (file: string, project: boolean) => {
    let saved: readonly MCPServerConfig[] | undefined
    if (!project && store && store.path === file) {
      try {
        const snapshot = store.read()
        revision = snapshot.revision
        saved = snapshot.servers
      } catch {
        warn('Cannot edit user mcp.json. Check the file format, permissions and links, then refresh.', false)
      }
    }
    const loaded = saved ? { servers: saved, warnings: [] } : loadMcpConfig(file, project ? 'workspace/.mcp.json' : 'user mcp.json', true, !project)
    for (const warning of loaded.warnings) warn(project ? `Project: ${warning}` : warning)
    const seen = new Set<string>()
    for (const config of loaded.servers) {
      if (seen.has(config.name)) {
        warn(`${project ? 'Project' : 'User'} MCP file contains duplicate names; keep only one entry per name.`)
        continue
      }
      seen.add(config.name)
      if (servers.has(config.name)) {
        shadowed.add(config.name)
        warn('Project server ignored — a higher-priority user registration with that name exists.', false)
        continue
      }
      if (manager?.status(config.name) && !manager.isFileRegistration(config.name)) {
        warn('A saved name conflicts with a non-file registration. Resolve the name conflict before reconnecting.')
      }
      if (project) projectNames.add(config.name)
      servers.set(config.name, config)
    }
  }
  if (path) read(path, false)
  if (source?.allowWorkspace) read(source.projectPath, true)
  else if (source && existsSync(source.projectPath)) warn('Project .mcp.json found but workspace config is not trusted — ignored.', false)
  return { path, servers, warnings, blocked, revision, projectNames, shadowed }
}

export async function startConfiguredMcpServers(manager: MCPManager, options: ConfiguredMcpOptions): Promise<void> {
  sources.set(manager, { path: join(options.home, 'mcp.json'), projectPath: join(options.workspace, '.mcp.json'), allowWorkspace: options.allowWorkspace })
  const { servers, warnings, projectNames } = readConfiguration(manager)
  warnings.forEach(options.report)
  await Promise.all([...servers.values()].map(async s => {
    if (await manager.addServer(s, projectNames.has(s.name) ? 'project' : true)) options.onConnected?.(s.name)
    else if (s.enabled !== false) options.report(`server '${s.name}' not connected; check registration and connection settings`)
  }))
}

// Preserve the startup trust decision. A new user entry must never take the name
// of a project server, including one added to disk since the last reload.
export function canManageMcpName(manager: MCPManager, path: string, name: string, create: boolean): boolean {
  const source = sources.get(manager)
  if (source && source.path !== path) return false
  if (manager.status(name) && (create || manager.fileSource(name) !== 'user')) return false
  return !create || !source?.allowWorkspace || !loadMcpConfig(source.projectPath, 'workspace/.mcp.json', true, false).servers.some(s => s.name === name)
}

// The gallery merges manual names case-insensitively. Apply the same rule to
// live and newly added project registrations without altering manual MCP semantics.
export function canUseHostedMcpName(manager: MCPManager, path: string, id: string): boolean {
  const source = sources.get(manager)
  if (source && source.path !== path) return false
  if (manager.listConfiguredServers().some(name => name.toLowerCase() === id)) return false
  return !source?.allowWorkspace || !loadMcpConfig(source.projectPath, 'workspace/.mcp.json', true, false).servers.some(s => s.name.toLowerCase() === id)
}

// Transport exceptions may contain arbitrary text (including launch arguments).
export function maskedMcpStatus(status: MCPServerStatus | undefined) {
  if (!status) return null
  return status.lastError ? { ...status, lastError: 'MCP operation failed; check server settings and connection.' } : status
}

export function mcpDiskStatus(manager?: MCPManager, store?: McpSettingsStore, unavailable?: string) {
  const { path, servers, warnings, blocked, revision, projectNames, shadowed } = readConfiguration(manager, store?.path, store)
  if (unavailable) warnings.push(unavailable)
  if (!manager) warnings.push('Native MCP manager unavailable. Open the workspace before reconnecting.')
  const names = new Set([...servers.keys(), ...(manager?.listConfiguredServers() ?? [])])
  const home = homedir() + sep
  return {
    ...(revision && manager && !unavailable ? { settings_revision: revision } : {}),
    ok: true, configured: !!manager, warnings, reload_blocked: blocked || !manager || !!unavailable,
    ...(path ? { config_path: path.startsWith(home) ? `~${sep}${path.slice(home.length)}` : path } : {}),
    servers: Object.fromEntries([...names].map(name => {
      const config = servers.get(name), status = maskedMcpStatus(manager?.status(name))
      const connected = status?.connected ?? false, enabled = config ? config.enabled !== false : status?.state !== 'disabled'
      return [name, {
        connected, state: status?.state ?? (connected ? 'connected' : enabled ? 'disconnected' : 'disabled'),
        tools: status?.tools ?? 0, resources: status?.resources ?? 0, prompts: status?.prompts ?? 0,
        ...(status?.lastError ? { lastError: status.lastError } : {}),
        source: config ? (projectNames.has(name) ? 'project' : 'user') : manager?.fileSource(name) ?? 'runtime',
        ...(shadowed.has(name) ? { shadows_project: true } : {}),
        ...(status && config && manager?.fileSource(name) !== (projectNames.has(name) ? 'project' : 'user') ? { conflict: true } : {}),
        configured: !!config, live: !!status, enabled,
        pending: config ? !manager?.matchesConfiguration(config) : !!manager?.isFileRegistration(name),
      }]
    })),
  }
}

export async function reloadConfiguredMcpServers(manager: MCPManager, settingsPath?: string) {
  const { path, servers, warnings, blocked, projectNames } = readConfiguration(manager, settingsPath)
  const results: Array<{ name: string; reconnected: boolean }> = []
  if (blocked) return { ok: false, warnings, servers: results, error: 'Fix the MCP configuration before reconnecting. No registrations changed.' }
  if (!path) {
    // Embedded hosts without file backing retain the original retry behavior.
    for (const name of manager.listConfiguredServers()) {
      if (manager.status(name)?.state !== 'disabled') results.push({ name, reconnected: await manager.reconnect(name) })
    }
  } else {
    for (const name of manager.listConfiguredServers()) {
      if (manager.isFileRegistration(name) && !servers.has(name)) await manager.removeServer(name)
    }
    for (const config of servers.values()) {
      const { name } = config
      let reconnected = false
      try {
        // Stage replacements before retiring the working client. New servers use
        // addServer so a failed first attempt stays visible and can be retried.
        const source = projectNames.has(name) ? 'project' : true
        reconnected = manager.status(name) ? await manager.replaceServer(config, undefined, undefined, source) : await manager.addServer(config, source)
      } catch { /* never expose candidate errors */ }
      if (config.enabled !== false || manager.status(name)?.state !== 'disabled') results.push({ name, reconnected })
    }
  }
  const ok = results.every(r => r.reconnected)
  return { ok, servers: results, warnings, ...(!ok ? { error: 'One or more MCP servers failed to reconnect. Check server settings.' } : {}) }
}
