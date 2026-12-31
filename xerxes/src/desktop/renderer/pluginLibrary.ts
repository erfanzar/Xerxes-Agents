// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { MCP_CONNECTORS, type ConnectorStage, type McpConnector } from '../../client/mcpConnectorCatalog.js'
import { record, records, text, type RpcRecord } from './desktopRpc.js'
import type { GoogleMcpStatus } from './GoogleMcpCatalog.js'
import type { McpConfigRow } from './mcpStatus.js'
import type { Snapshot } from './store.js'

export type Destination = 'skills' | 'tools' | 'hooks' | 'learned' | 'plugins' | 'mcp' | 'google' | 'creator'
export type Filter = 'All' | 'Connectors' | 'Skills'
export type ConnectorAction = { action: 'status' } | { action: 'cancel' | 'disconnect'; id: string }
  | { action: 'connect' | 'reconnect'; id: string; key?: string; client_id?: string; readonly?: boolean }
export interface Connection {
  id: string
  state: 'connected' | 'disconnected' | 'expired' | 'failed' | 'pending' | 'disabled'
  stage?: ConnectorStage
  installed: boolean
  tools: string[]
  error?: string
  readonly?: boolean
}

export const stateLabel = {
  connected: 'Connected', disconnected: 'Disconnected', expired: 'Sign-in expired', failed: 'Connection failed',
  pending: 'Connecting…', disabled: 'Disabled',
}

export function connectorAccess(snap: Snapshot, vscode: boolean): string {
  if (snap.connection !== 'online') return 'Offline — reconnect to manage plugins'
  if (snap.navigating || snap.acpConnecting) return 'Switching sessions…'
  const binding = snap.acpBinding ?? snap.savedAcpBinding
  if (vscode || snap.storageScope !== '' || (binding && binding.transport !== 'native')) return 'Manage connections in a local Xerxes Desktop chat'
  return ''
}

/** Take the password once, but leave a client ID, which is public, for the next try. Resetting the whole form here would also drop a user's read-only choice on retry. */
export function connectAction(connector: McpConnector, installed: boolean, field: Pick<HTMLInputElement, 'value'> | null, readOnly: boolean): ConnectorAction | null {
  const typed = field?.value.trim() ?? '', key = connector.auth === 'key' ? typed : '', client = connector.app ? typed : ''
  if (field && !connector.app) field.value = ''
  if ((connector.auth === 'key' || connector.app) && !installed && !typed) return null
  return { action: installed ? 'reconnect' : 'connect', id: connector.id,
    ...(key ? { key } : {}), ...(client ? { client_id: client } : {}), ...(connector.readonlyUrl ? { readonly: readOnly } : {}) }
}

export function parseConnections(value: unknown): Connection[] {
  const result = record(value), seen = new Set<string>()
  if (result.ok !== true) throw new Error(text(result.error) || 'Could not check connections')
  return records(result.connections).map(row => {
    const { id, installed, state, stage, tools, error, readonly } = row
    if (typeof id !== 'string' || !id || seen.has(id) || typeof installed !== 'boolean' ||
      (state !== 'connected' && state !== 'disconnected' && state !== 'expired' && state !== 'failed' && state !== 'pending' && state !== 'disabled') ||
      (stage !== undefined && (state !== 'pending' || (stage !== 'preparing' && stage !== 'consent' && stage !== 'exchange' && stage !== 'discovery' && stage !== 'saving'))) ||
      !Array.isArray(tools) || !tools.every((t): t is string => typeof t === 'string' && t.trim().length > 0) ||
      (state === 'connected' && (!installed || !tools.length)) ||
      (error !== undefined && typeof error !== 'string') || (readonly !== undefined && typeof readonly !== 'boolean')) {
      throw new Error('Invalid connector status. Update the local runtime and retry.')
    }
    seen.add(id)
    return { id, installed, state, tools, ...(stage ? { stage } : {}), ...(error ? { error } : {}), ...(readonly === undefined ? {} : { readonly }) }
  })
}

/** A user action can supersede an in-flight poll, never another mutation. */
export function connectorRequests(call: (params: ConnectorAction) => Promise<unknown>, current: () => boolean, update: (rows: Connection[]) => void) {
  let revision = 0, writing = false
  return {
    async run(params: ConnectorAction): Promise<void> {
      if (!current() || writing) return
      const request = ++revision, secret = 'key' in params && params.key
      writing = params.action !== 'status'
      try {
        const result = await call(params)
        if (request !== revision || !current()) return
        const rows = parseConnections(result)
        if (secret) for (const row of rows) {
          if (row.error?.includes(secret)) row.error = 'Check your API key and try again'
        }
        update(rows)
      } catch (error) {
        if (request !== revision || !current()) return
        if (secret) throw new Error('Check your API key and try again')
        throw error
      } finally { if (request === revision) writing = false }
    },
  }
}

interface Row {
  id: string
  name: string
  description: string
  category: string
  meta: string
  installed: boolean
  action: string
  keywords?: readonly string[]
  state?: Connection['state']
}
export type PluginRow = Row & (
  | { kind: 'connector'; target: 'hosted'; connector: McpConnector; connection: Connection | undefined }
  | { kind: 'connector'; target: 'google' | 'mcp' }
  | { kind: 'plugin'; target: 'plugins' }
  | { kind: 'skill'; target: 'skill'; skill: RpcRecord }
  /** A skill that can be downloaded. */
  | { kind: 'skill'; target: 'catalog'; url: string }
)

const googleServices = [
  { id: 'gmail', name: 'Gmail', description: 'Read mail and compose messages', category: 'Communication' },
  { id: 'calendar', name: 'Google Calendar', description: 'Manage events on your primary calendar', category: 'Productivity' },
] as const

export function toolCount(n: number): string { return `${n} ${n === 1 ? 'tool' : 'tools'}` }

export function libraryRows({ connections, google, plugins, servers, skills, catalog = [] }: {
  catalog?: readonly RpcRecord[]
  connections: readonly Connection[]; google: GoogleMcpStatus | null; plugins: readonly RpcRecord[]
  servers: readonly McpConfigRow[]; skills: readonly RpcRecord[]
}): PluginRow[] {
  const rows: PluginRow[] = []
  const byId = new Map(connections.map(c => [c.id, c]))
  // A manually configured server owns its ID, even if it is disabled or a stale hosted grant exists.
  const manualIds = new Set(servers.map(server => server.name.toLowerCase()))
  for (const connector of MCP_CONNECTORS) {
    const { id, name, category, description, provider, auth, aliases } = connector
    if (manualIds.has(id)) continue
    const connection = byId.get(id), state = connection?.state
    const authLabel = auth === 'key' ? 'API key' : auth === 'oauth' ? 'OAuth' : 'No sign-in'
    rows.push({ id, name, category, description, kind: 'connector', target: 'hosted', connector, connection,
      installed: !!connection?.installed || state === 'pending' || state === 'failed', keywords: [provider, ...(aliases ?? [])],
      ...(state ? { state } : {}), meta: state === 'pending' && auth !== 'oauth' ? 'Connecting…'
        : state ? stateLabel[state] + (connection?.readonly ? ' · Read-only' : '') : `${category} · ${authLabel}`,
      action: state === 'pending' ? 'View' : state === 'failed' ? 'Retry' : connection?.installed ? 'Manage' : 'Connect' })
  }
  // Keep the built-ins visible alongside featured services without representing them as hosted MCP servers.
  const builtins = googleServices.map((service): PluginRow => {
    const state = google?.pending === service.id ? 'pending' : google?.[service.id]
    const installed = !!state && state !== 'disconnected'
    return { ...service, kind: 'connector', target: 'google', installed, ...(state ? { state } : {}),
      meta: `Built-in · ${state && installed ? stateLabel[state] : google?.configured ? 'Google sign-in' : 'Google setup'}`,
      action: installed ? 'Manage' : google?.configured ? 'Sign in' : 'Set up' }
  })
  rows.splice(2, 0, ...builtins)
  for (const server of servers) {
    const listing = MCP_CONNECTORS.find(c => c.id === server.name.toLowerCase())
    const state = !server.enabled ? 'disabled' : server.connected ? 'connected' : 'disconnected'
    rows.push({ id: server.name, name: listing?.name ?? server.name, kind: 'connector', target: 'mcp', installed: true, category: 'Custom MCP',
      keywords: listing ? [server.name, listing.provider, ...(listing.aliases ?? [])] : [],
      description: `${server.source === 'project' ? 'Project' : 'Custom'} MCP server · ${toolCount(server.tools)}`,
      state, meta: server.pending ? 'Reload required' : stateLabel[state], action: 'Manage' })
  }
  for (const plugin of plugins) {
    const name = text(plugin.name)
    if (!name) continue
    const meta = text(plugin.loadError) ? 'Failed to load' : plugin.trusted === false ? 'Untrusted' : plugin.enabled === false ? 'Disabled' : plugin.stale === true ? 'Reload available' : 'Installed'
    rows.push({ id: name, name, kind: 'plugin', target: 'plugins', installed: true, category: 'Local plugins',
      description: text(plugin.description) || 'Local plugin', meta, action: 'Manage' })
  }
  for (const skill of skills) {
    const name = text(skill.name)
    if (!name) continue
    const tags = Array.isArray(skill.tags) ? skill.tags.map(text).filter(Boolean) : []
    rows.push({ id: name, name, kind: 'skill', target: 'skill', skill, installed: false, category: 'Skills', keywords: tags,
      description: text(skill.description) || `/skill ${name}`, meta: skill.platform_supported === false ? 'Unsupported on this host' : tags.slice(0, 2).join(' · ') || 'Skill', action: 'View' })
  }
  for (const entry of catalog) {
    const name = text(entry.name)
    if (!name || entry.installed === true || skills.some(skill => skill.name === name)) continue
    rows.push({ id: name, name: text(entry.title) || name, kind: 'skill', target: 'catalog', installed: false, category: text(entry.category) || 'Skills', keywords: [name, text(entry.repo)],
      description: text(entry.description), meta: [text(entry.repo), text(entry.license)].filter(Boolean).join(' · '), url: text(entry.url), action: 'Install' })
  }
  return rows
}

export function matchPlugins(rows: readonly PluginRow[], query: string, filter: Filter, category: string): PluginRow[] {
  const needle = query.trim().toLowerCase()
  return rows.filter(r => (filter === 'All' || r.kind === (filter === 'Skills' ? 'skill' : 'connector')) &&
    (!category || category === r.category) && (!needle || [r.name, r.description, r.meta, r.category, ...r.keywords ?? []].join(' ').toLowerCase().includes(needle)))
}
