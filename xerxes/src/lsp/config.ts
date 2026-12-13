// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { isRecord } from '../core/parse.js'
import type { LspHostOptions } from './host.js'

export interface LspServerConfig extends Omit<LspHostOptions, 'cwd' | 'connectionFactory'> { readonly name: string; readonly extensions: readonly string[]; readonly enabled: boolean }
const FIELDS = new Set(['name', 'command', 'args', 'env', 'languageId', 'extensions', 'enabled', 'timeoutMs'])
const text = (v: unknown, max: number): v is string => typeof v === 'string' && v.trim().length > 0 && v.length <= max && !v.includes('\0')

/** User-owned executable configuration. Never load this from an untrusted workspace implicitly. */
export function parseLspConfig(value: unknown): readonly LspServerConfig[] {
  if (!isRecord(value) || Object.keys(value).some(k => k !== 'servers') || !Array.isArray(value.servers) || value.servers.length > 32) throw new Error('LSP configuration requires a servers array with at most 32 entries')
  const names = new Set<string>(), extensions = new Set<string>()
  return value.servers.map((s): LspServerConfig => {
    if (!isRecord(s) || Object.keys(s).some(k => !FIELDS.has(k))) throw new Error('Invalid LSP server fields')
    if (!text(s.name, 128) || names.has(s.name) || s.name !== s.name.trim()) throw new Error('LSP server names must be unique nonempty strings')
    names.add(s.name)
    if (!text(s.command, 4096) || !text(s.languageId, 128)) throw new Error('LSP server requires command and languageId')
    if (s.enabled !== undefined && typeof s.enabled !== 'boolean') throw new Error('LSP enabled must be boolean')
    const enabled = s.enabled !== false
    if (!Array.isArray(s.extensions) || !s.extensions.length || s.extensions.length > 64 || !s.extensions.every(e => typeof e === 'string' && /^\.[a-zA-Z0-9][a-zA-Z0-9._+-]{0,63}$/.test(e))) throw new Error('LSP extensions must be nonempty dot-prefixed file suffixes')
    const suffixes = s.extensions as string[]
    if (enabled) for (const ext of suffixes) { if (extensions.has(ext)) throw new Error('Only one enabled LSP server may own each file suffix'); extensions.add(ext) }
    if (s.args !== undefined && (!Array.isArray(s.args) || s.args.length > 128 || !s.args.every(a => typeof a === 'string' && a.length <= 8192 && !a.includes('\0')))) throw new Error('LSP args must be a bounded string array')
    if (s.env !== undefined && (!isRecord(s.env) || Object.keys(s.env).length > 128 || !Object.entries(s.env).every(([k, v]) => /^[A-Za-z_][A-Za-z0-9_]*$/.test(k) && typeof v === 'string' && v.length <= 8192 && !v.includes('\0')))) throw new Error('LSP env must contain valid environment variable strings')
    if (s.timeoutMs !== undefined && (!Number.isSafeInteger(s.timeoutMs) || (s.timeoutMs as number) < 1 || (s.timeoutMs as number) > 120_000)) throw new Error('LSP timeoutMs must be 1–120000')
    return { name: s.name, command: s.command, languageId: s.languageId, extensions: [...suffixes], enabled, ...(s.args !== undefined ? { args: [...s.args as string[]] } : {}), ...(s.env !== undefined ? { env: { ...s.env as Record<string, string> } } : {}), ...(s.timeoutMs !== undefined ? { timeoutMs: s.timeoutMs as number } : {}) }
  })
}
