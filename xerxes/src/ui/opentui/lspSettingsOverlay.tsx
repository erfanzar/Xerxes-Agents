// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import type { Theme } from '../theme.js'
import { ServerSettingsOverlay, type ServerSettingsSpec } from './overlayKit.js'
import { overlayPanelSize } from './overlayLayout.js'

interface LspServer { name: string; enabled: boolean; languageId: string; extensions: string[]; timeoutMs: number; configuredFields: string[] }
const PLAIN = new Set(['enabled', 'languageId', 'extensions', 'timeoutMs'])
const SPEC: Omit<ServerSettingsSpec<LspServer>, 't' | 'rpc'> = {
  allowRemove: true, createdField: 1, getMethod: 'lsp.settings.get', saveMethod: 'lsp.settings.save',
  unavailableMessage: 'LSP gateway unavailable', loadError: 'Could not load LSP settings', saveError: 'Could not save LSP settings',
  savingLabel: 'Applying settings…', savedMessage: 'Saved. Settings applied; tools refreshed.',
  title: 'Configuration · LSP servers', subtitle: 'Language intelligence for your project.',
  emptyTitle: 'No LSP servers configured', emptyDesc: 'Add a language server for diagnostics and navigation.',
  newPrompt: 'Name the new LSP server', createdMessage: 'Enter language ID, file suffixes and command. Ctrl+S saves and applies.',
  hintLine: 'Existing launch and credential values stay hidden. Blank input keeps the saved value. Delete removes optional fields.',
  fields: ['enabled', 'languageId', 'extensions', 'command', 'args', 'timeoutMs', 'env'],
  labels: ['Enabled', 'Language ID', 'File suffixes (JSON array)', 'Command', 'Arguments (JSON array)', 'Timeout (milliseconds)', 'Environment (JSON object)'],
  multilineFields: ['args', 'extensions', 'env'], jsonArrayFields: ['extensions', 'args'], jsonObjectFields: ['env'], optionalDeleteFields: ['args', 'env', 'timeoutMs'],
  onClose: () => patchOverlayState({ lspSettings: false }),
  compactCheck: (_s, term) => { const p = overlayPanelSize(term, { maxWidth: 108, minWidth: 32, maxHeight: 36 }); return p.width < 60 || p.height < 24 },
  makeNewServer: name => ({ name, enabled: true, languageId: '', extensions: [], timeoutMs: 30000, configuredFields: [] }),
  formatValue: (s, k, d) => k in d ? (d[k] === null ? '(remove)' : PLAIN.has(k) ? String(d[k]) : '(replacement entered)') : k === 'enabled' ? String(s.enabled) : k === 'languageId' ? s.languageId : k === 'extensions' ? s.extensions.join(', ') : k === 'timeoutMs' ? String(s.timeoutMs) : '(keep saved value)',
  onToggleField: (s, k, d) => k === 'enabled' ? { ...d, enabled: !(typeof d.enabled === 'boolean' ? d.enabled : s.enabled) } : null,
  buildSaveParams: ({ server, revision, creating, remove, draft }) => ({ name: server.name, revision, action: remove ? 'remove' : creating ? 'create' : 'update', ...(!remove ? { changes: draft } : {}) }),
  applySaved: ({ result, server }) => { const servers = result.servers ?? []; return { settings: { ok: true, revision: result.revision, servers }, selected: Math.max(0, servers.findIndex(r => r.name === server.name)) } },
}

export function LspSettingsOverlay({ t }: { t: Theme }) {
  const gateway = useOptionalGateway()
  return <ServerSettingsOverlay<LspServer> {...SPEC} rpc={gateway?.rpc as ServerSettingsSpec<LspServer>['rpc']} t={t} />
}
