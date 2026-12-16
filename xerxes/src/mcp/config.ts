// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'
import { readMcpDocument } from './document.js'
import type { MCPServerConfig, MCPTransport } from './types.js'

export interface McpLoadedConfig { readonly servers: readonly MCPServerConfig[]; readonly warnings: readonly string[] }

const KNOWN_FIELDS = new Set([
  'name', 'command', 'args', 'env', 'transport', 'url', 'headers', 'enabled',
  'allowPrivateNetwork', 'timeoutMs', 'protocolVersion', 'clientInfo', 'clientCapabilities',
])
// Opaque user-file metadata is retained on disk, never passed to a transport.
export function extraMcpFields(entry: Record<string, unknown>): Record<string, unknown> {
  return Object.fromEntries(Object.entries(entry).filter(([key]) => !KNOWN_FIELDS.has(key)))
}

const text = (v: unknown): string => (typeof v === 'string' ? v.trim() : '')

export function loadMcpConfig(path: string, diagnosticPath = path, maskNames = false, userFile = true): McpLoadedConfig {
  let source: string | undefined
  try { source = readMcpDocument(path) }
  catch { return { servers: [], warnings: [`mcp.json at ${diagnosticPath} could not be read; use a readable regular UTF-8 file of at most 1 MiB`] } }
  return source === undefined ? { servers: [], warnings: [] } : parseMcpConfigDocument(source, diagnosticPath, maskNames, userFile)
}

export function parseMcpConfigDocument(source: string, path: string, maskNames = false, userFile = true): McpLoadedConfig {
  let parsed: unknown
  try { parsed = JSON.parse(source) }
  catch { return { servers: [], warnings: [`mcp.json at ${path} could not be read or is not valid JSON; check file access and JSON syntax`] } }
  const entries: unknown[] = Array.isArray(parsed) ? parsed
    : isRecord(parsed) && Array.isArray(parsed.servers) ? parsed.servers
    : isRecord(parsed) ? Object.entries(parsed).map(([name, cfg]) => ({ ...(isRecord(cfg) ? cfg : { __invalid: cfg }), name }))
    : []
  if (!Array.isArray(parsed) && !isRecord(parsed)) return { servers: [], warnings: [`mcp.json at ${path} is neither a server list nor a map`] }
  const servers: MCPServerConfig[] = [], warnings: string[] = []
  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i]
    if (!isRecord(entry)) { warnings.push(`mcp.json server #${i + 1} is not an object — skipped`); continue }
    const name = text(entry.name)
    if (!name) { warnings.push(`mcp.json server #${i + 1} has no name — skipped`); continue }
    // Keep strict validation for project files, incoming patches and ambiguous enable flags.
    const input = userFile && !Object.keys(entry).some(k => /^(?:enable|enabled|disable|disabled)$/i.test(k) && k !== 'enabled')
      ? Object.fromEntries(Object.entries(entry).filter(([key]) => KNOWN_FIELDS.has(key))) : entry
    const result = parseMcpServerConfig(input)
    if (!result.ok) warnings.push(`mcp.json server ${maskNames ? `#${i + 1}` : `'${name.slice(0, 128).replace(/[\x00-\x1f\x7f]/g, '?')}'`}: ${result.error} — skipped`)
    else servers.push(result.config)
  }
  return { servers, warnings }
}

export function parseMcpServerConfig(value: unknown): { ok: true; config: MCPServerConfig } | { ok: false; error: string } {
  const fail = (error: string) => ({ ok: false as const, error })
  if (!isRecord(value)) return fail('expected a server object')
  const name = text(value.name)
  if (!name || name.length > 128 || /[\x00-\x1f\x7f]/.test(name)) return fail('name must be 1–128 printable characters')
  if (Object.keys(value).some(k => !KNOWN_FIELDS.has(k))) return fail('unknown setting; check the documented MCP configuration fields')
  const config: {
    name: string; command?: string; args?: string[]; env?: Record<string, string>; transport?: MCPTransport
    url?: string; headers?: Record<string, string>; enabled?: boolean; allowPrivateNetwork?: boolean
    timeoutMs?: number; protocolVersion?: string; clientInfo?: { name: string; version: string }; clientCapabilities?: Record<string, unknown>
  } = { name }
  for (const f of ['enabled', 'allowPrivateNetwork'] as const) {
    if (value[f] !== undefined) { if (typeof value[f] !== 'boolean') return fail(`${f} must be a boolean`); config[f] = value[f] }
  }
  for (const f of ['command', 'url', 'protocolVersion'] as const) {
    if (value[f] !== undefined) {
      if (typeof value[f] !== 'string' || !value[f].trim() || value[f].includes('\0')) return fail(`${f} must be a nonempty string without NUL characters`)
      config[f] = value[f]
    }
  }
  if (value.transport !== undefined) {
    if (value.transport !== 'stdio' && value.transport !== 'sse' && value.transport !== 'streamable_http') return fail('transport must be stdio, sse or streamable_http')
    config.transport = value.transport
  }
  if ((config.transport ?? 'stdio') === 'stdio') {
    if (!config.command) return fail('stdio requires command; for a URL set transport to sse or streamable_http')
    if (config.url) return fail('stdio cannot also specify url')
  } else {
    if (!config.url || config.command) return fail('HTTP transport requires url and cannot specify command')
    try {
      const u = new URL(config.url)
      if (!['http:', 'https:'].includes(u.protocol) || u.username || u.password) return fail('url must be HTTP(S) without embedded credentials; use headers for authentication')
    } catch { return fail('url must be an absolute HTTP(S) endpoint') }
  }
  if (value.args !== undefined) {
    if (!Array.isArray(value.args) || !value.args.every((a): a is string => typeof a === 'string' && !a.includes('\0'))) return fail('args must be an array of strings without NUL characters')
    config.args = [...value.args]
  }
  for (const f of ['env', 'headers'] as const) {
    const rec = value[f]
    if (rec === undefined) continue
    if (!isRecord(rec)) return fail(`${f} must be an object of string values`)
    const out: Record<string, string> = Object.create(null)
    for (const [k, item] of Object.entries(rec)) {
      if (!k || k.includes('\0') || typeof item !== 'string' || item.includes('\0')) return fail(`${f} must contain nonempty keys and string values without NUL characters`)
      if (f === 'env' && k.includes('=')) return fail('env keys cannot contain equals signs')
      out[k] = item
    }
    config[f] = { ...out }
    if (f === 'headers') { try { new Headers(out) } catch { return fail('headers contain an invalid HTTP header name or value') } }
  }
  if (value.timeoutMs !== undefined) {
    if (typeof value.timeoutMs !== 'number' || !Number.isFinite(value.timeoutMs) || value.timeoutMs <= 0 || value.timeoutMs > 2_147_483_647) {
      return fail('timeoutMs must be positive and within the native timer range')
    }
    config.timeoutMs = value.timeoutMs
  }
  if (value.clientInfo !== undefined) {
    if (!isRecord(value.clientInfo) || !text(value.clientInfo.name) || !text(value.clientInfo.version)) return fail('clientInfo requires string name and version')
    config.clientInfo = { name: text(value.clientInfo.name), version: text(value.clientInfo.version) }
  }
  if (value.clientCapabilities !== undefined) {
    if (!isRecord(value.clientCapabilities)) return fail('clientCapabilities must be an object')
    config.clientCapabilities = { ...value.clientCapabilities }
  }
  return { ok: true, config }
}
