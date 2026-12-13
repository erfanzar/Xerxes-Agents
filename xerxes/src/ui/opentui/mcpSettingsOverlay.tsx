// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import type { Theme } from '../theme.js'
import { ServerSettingsOverlay, type ServerSettingsSpec } from './overlayKit.js'

interface McpServer { name: string; enabled: boolean; transport: string; timeout_ms: number | null; configured_fields: string[] }
const TRANSPORTS = ['stdio', 'sse', 'streamable_http'] as const
const PLAIN = new Set(['enabled', 'transport', 'timeoutMs'])
const SPEC: Omit<ServerSettingsSpec<McpServer>, 't' | 'rpc'> = {
  createdField: 2, getMethod: 'mcp.settings.get', saveMethod: 'mcp.settings.save',
  unavailableMessage: 'MCP gateway unavailable', loadError: 'Could not load MCP settings', saveError: 'Could not save MCP settings',
  savingLabel: 'Connecting and saving…', savedMessage: 'Saved. Connected tools refreshed.',
  title: 'Configuration · MCP servers', subtitle: 'Connect tools and services to your agent.',
  emptyTitle: 'No MCP servers configured', emptyDesc: 'Add a server to make its tools available.',
  newPrompt: 'Name the new MCP server', createdMessage: 'Enter a command, or change transport and enter a URL. Ctrl+S connects and saves.',
  hintLine: 'Existing launch and credential values stay hidden. Blank input keeps the saved value. Delete removes a field.',
  fields: ['enabled', 'transport', 'command', 'args', 'url', 'timeoutMs', 'env', 'headers'],
  labels: ['Enabled', 'Transport', 'Command', 'Arguments (JSON array)', 'URL', 'Timeout (milliseconds)', 'Environment (JSON object)', 'Headers (JSON object)'],
  multilineFields: ['args', 'headers', 'env'], jsonArrayFields: ['args'], jsonObjectFields: ['env', 'headers'],
  onClose: () => patchOverlayState({ mcpSettings: false }),
  compactCheck: (_s, term) => term.height < 26,
  makeNewServer: name => ({ name, enabled: true, transport: 'stdio', timeout_ms: null, configured_fields: [] }),
  formatValue: (s, k, d) => k in d ? (d[k] === null ? '(remove)' : PLAIN.has(k) ? String(d[k]) : '(replacement entered)') : k === 'enabled' ? String(s.enabled) : k === 'transport' ? s.transport : k === 'timeoutMs' ? String(s.timeout_ms ?? 'default') : '(keep saved value)',
  onToggleField: (s, k, d) => k === 'enabled' ? { ...d, enabled: !(typeof d.enabled === 'boolean' ? d.enabled : s.enabled) } : k === 'transport' ? { ...d, transport: TRANSPORTS[(TRANSPORTS.indexOf(String(d.transport ?? s.transport) as (typeof TRANSPORTS)[number]) + 1) % 3] } : null,
  buildSaveParams: ({ server, revision, creating, draft }) => ({ name: server.name, revision, changes: draft, ...(creating ? { create: true } : {}) }),
  applySaved: ({ prev, result, server, selected, creating, draft }) => {
    const list = creating ? [...prev.servers, server] : prev.servers, idx = creating ? list.length - 1 : selected
    return { selected: idx, settings: { ...prev, revision: result.revision, servers: list.map((s, i) => i !== idx ? s : { ...s, enabled: 'enabled' in draft ? draft.enabled !== false : s.enabled, transport: 'transport' in draft ? String(draft.transport ?? 'stdio') : s.transport, timeout_ms: 'timeoutMs' in draft ? (typeof draft.timeoutMs === 'number' ? draft.timeoutMs : null) : s.timeout_ms }) } }
  },
}

export function McpSettingsOverlay({ t }: { t: Theme }) {
  const gateway = useOptionalGateway()
  return <ServerSettingsOverlay<McpServer> {...SPEC} rpc={gateway?.rpc as ServerSettingsSpec<McpServer>['rpc']} t={t} />
}
