// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { isRecord } from '../core/parse.js'
import { parseLspConfig, type LspServerConfig } from './config.js'
import type { LspManager } from './manager.js'
import type { LspSettingsSnapshot, LspSettingsStore } from './settingsStore.js'

export interface LspSettingsView { readonly revision: string; readonly servers: readonly { readonly name: string; readonly enabled: boolean; readonly languageId: string; readonly extensions: readonly string[]; readonly timeoutMs: number; readonly configuredFields: readonly string[] }[]; readonly warnings: readonly string[] }
const REQ_KEYS = new Set(['name', 'revision', 'action', 'changes']), EDIT_KEYS = new Set(['enabled', 'command', 'args', 'env', 'languageId', 'extensions', 'timeoutMs'])

/** The editor can replace secret-bearing fields without reading their saved values. */
export function lspSettingsView(snapshot: LspSettingsSnapshot): LspSettingsView {
  return { revision: snapshot.revision, warnings: [...snapshot.warnings ?? []], servers: snapshot.servers.map(s => ({ name: s.name, enabled: s.enabled, languageId: s.languageId, extensions: [...s.extensions], timeoutMs: s.timeoutMs ?? 30_000, configuredFields: ['command', ...(s.args !== undefined ? ['args'] : []), ...(s.env !== undefined ? ['env'] : [])] })) }
}
/** Pure preparation: validate the entire candidate before changing disk or live hosts. */
export function prepareLspSettingsEdit(snapshot: LspSettingsSnapshot, request: unknown): readonly LspServerConfig[] {
  if (!isRecord(request) || Object.keys(request).some(k => !REQ_KEYS.has(k))) throw new Error('Invalid LSP settings request')
  if (typeof request.revision !== 'string' || request.revision !== snapshot.revision) throw new Error('LSP settings changed; reload before saving')
  if (typeof request.name !== 'string' || !request.name.trim() || request.name !== request.name.trim() || request.name.length > 128 || request.name.includes('\0')) throw new Error('LSP server name required')
  if (request.action !== 'create' && request.action !== 'update' && request.action !== 'remove') throw new Error('LSP settings action must be create, update or remove')
  const existing = snapshot.servers.find(s => s.name === request.name)
  if (request.action === 'create' ? !!existing : !existing) throw new Error(request.action === 'create' ? 'LSP server name already exists' : 'LSP server is not configured')
  if (request.action === 'remove') { if (request.changes !== undefined) throw new Error('Remove does not accept field changes'); return parseLspConfig({ servers: snapshot.servers.filter(s => s.name !== request.name) }) }
  if (!isRecord(request.changes) || Object.keys(request.changes).some(k => !EDIT_KEYS.has(k))) throw new Error('Invalid LSP settings fields; names cannot be changed')
  const candidate: Record<string, unknown> = { ...existing, name: request.name }
  for (const [k, v] of Object.entries(request.changes)) { if (v === null && (k === 'args' || k === 'env' || k === 'timeoutMs')) delete candidate[k]; else candidate[k] = v }
  return parseLspConfig({ servers: request.action === 'create' ? [...snapshot.servers, candidate] : snapshot.servers.map(s => s.name === request.name ? candidate : s) })
}
/** Persist and publish one validated edit, returning only masked client data. */
export async function saveLspSettings(manager: LspManager, store: LspSettingsStore, request: unknown, signal?: AbortSignal): Promise<LspSettingsView> {
  const previous = store.read(), servers = prepareLspSettingsEdit(previous, request)
  let saved: LspSettingsSnapshot | undefined
  await manager.reconfigure({ servers }, () => { saved = store.save({ servers }, previous.revision); return undefined }, signal)
  if (!saved) throw new Error('LSP settings were not committed')
  return lspSettingsView(saved)
}
