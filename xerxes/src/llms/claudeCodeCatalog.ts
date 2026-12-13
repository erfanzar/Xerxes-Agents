// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError } from '../core/errors.js'
import { isRecord, optionalString } from '../core/parse.js'
import { assertNotLocalOnly } from '../runtime/localOnly.js'
import { claudeCodeEnvironment, resolveClaudeCode } from './claudeCode.js'
import { REASONING_ON, type ReasoningLevelSet } from './reasoningLevels.js'

export interface ClaudeCodeModelInfo {
  readonly value: string; readonly resolvedModel?: string; readonly displayName: string; readonly description?: string
  readonly effortLevels: readonly string[]; readonly adaptiveThinking: boolean; readonly contextLimit?: number
}
export interface ClaudeCodeCatalogOptions {
  readonly environment?: Readonly<Record<string, string | undefined>>; readonly executable?: string; readonly timeoutMs?: number
  readonly initialize?: (argv: readonly string[], env: Record<string, string>) => Promise<unknown>
}

const rec = (v: unknown): Record<string, unknown> => (isRecord(v) ? v : {})

export function parseClaudeCodeModels(value: unknown): ClaudeCodeModelInfo[] {
  if (!Array.isArray(value)) return []
  const models: ClaudeCodeModelInfo[] = []
  for (const item of value) {
    const e = rec(item), alias = optionalString(e.value)
    if (!alias) continue
    const resolvedModel = optionalString(e.resolvedModel), description = optionalString(e.description)
    const levels = Array.isArray(e.supportedEffortLevels) ? e.supportedEffortLevels.filter((l): l is string => typeof l === 'string' && l.trim() !== '') : []
    const contextLimit = [alias, resolvedModel].some(n => n && /\[1m\]/i.test(n)) ? 1_000_000 : undefined
    models.push({
      value: alias, ...(resolvedModel ? { resolvedModel } : {}), displayName: optionalString(e.displayName) ?? alias,
      ...(description ? { description } : {}), effortLevels: e.supportsEffort === true ? levels : [],
      adaptiveThinking: e.supportsAdaptiveThinking === true, ...(contextLimit ? { contextLimit } : {}),
    })
  }
  return models
}

async function initializeThroughCli(argv: readonly string[], env: Record<string, string>, timeoutMs: number): Promise<unknown> {
  const child = Bun.spawn([...argv], { env, stdin: 'pipe', stdout: 'pipe', stderr: 'ignore' })
  const timer = setTimeout(() => child.kill(), timeoutMs)
  timer.unref?.()
  try {
    child.stdin.write(`${JSON.stringify({ type: 'control_request', request_id: 'xerxes-models', request: { subtype: 'initialize' } })}\n`)
    child.stdin.flush()
    const reader = child.stdout.getReader(), decoder = new TextDecoder()
    let buffer = ''
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      for (let nl = buffer.indexOf('\n'); nl >= 0; nl = buffer.indexOf('\n')) {
        const line = buffer.slice(0, nl); buffer = buffer.slice(nl + 1)
        let ev: Record<string, unknown>
        try { ev = rec(JSON.parse(line)) } catch { continue }
        if (ev.type !== 'control_response') continue
        const res = rec(ev.response)
        if (res.subtype === 'error') throw new Error(optionalString(res.error) ?? 'Claude Code refused the model list request.')
        return res.response ?? res
      }
    }
    throw new Error('Claude Code closed before listing its models.')
  } finally { clearTimeout(timer); child.kill() }
}

export async function discoverClaudeCodeModels(options: ClaudeCodeCatalogOptions = {}): Promise<ClaudeCodeModelInfo[]> {
  assertNotLocalOnly('asking Claude Code for its models')
  const envIn = options.environment ?? process.env
  const executable = options.executable ?? await resolveClaudeCode(envIn)
  const argv = [executable, '-p', '--input-format', 'stream-json', '--output-format', 'stream-json', '--verbose', '--no-session-persistence', '--tools', '', '--setting-sources', '', '--strict-mcp-config']
  const response = await (options.initialize ?? ((a, e) => initializeThroughCli(a, e, options.timeoutMs ?? 20_000)))(argv, claudeCodeEnvironment(envIn))
  const models = parseClaudeCodeModels(rec(response).models)
  if (!models.length) throw new ConfigurationError('claude-code', "Claude Code reported no models for this sign-in. Run 'claude' and check /model.")
  return models
}

export class ClaudeCodeCatalog {
  private models: readonly ClaudeCodeModelInfo[] = []
  private fetchedAt = 0
  private inflight: Promise<readonly ClaudeCodeModelInfo[]> | undefined
  constructor(private readonly discover: () => Promise<ClaudeCodeModelInfo[]> = () => discoverClaudeCodeModels(), private readonly ttlMs = 30 * 60_000, private readonly now: () => number = Date.now) {}
  peek(): readonly ClaudeCodeModelInfo[] { return this.models }
  find(model: string): ClaudeCodeModelInfo | undefined {
    const alias = model.trim().replace(/^claude[-_]code\//i, ''), base = (n: string) => n.replace(/\[[^\]]*\]$/, '')
    return this.models.find(e => e.value === alias) ?? this.models.find(e => e.resolvedModel === alias) ?? this.models.find(e => base(e.value) === alias)
  }
  async load(refresh = false): Promise<readonly ClaudeCodeModelInfo[]> {
    if (!refresh && this.models.length && this.now() - this.fetchedAt < this.ttlMs) return this.models
    this.inflight ??= this.discover().then(m => { this.models = m; this.fetchedAt = this.now(); return m }).finally(() => { this.inflight = undefined })
    try { return await this.inflight } catch (error) { if (this.models.length) return this.models; throw error }
  }
}

export const claudeCodeCatalog = new ClaudeCodeCatalog()

export function claudeCodeReasoningLevels(entry: ClaudeCodeModelInfo | undefined): ReasoningLevelSet {
  if (!entry) return { defaultEffort: undefined, levels: [], shape: 'inherent', source: 'fallback', provenance: 'provider_fallback', canDisable: false }
  if (entry.effortLevels.length) return { defaultEffort: undefined, levels: entry.effortLevels.map(effort => ({ effort })), shape: 'effort', source: 'provider', provenance: 'provider_reported', canDisable: !entry.adaptiveThinking }
  return entry.adaptiveThinking
    ? { defaultEffort: undefined, levels: [], shape: 'inherent', source: 'provider', provenance: 'provider_reported', canDisable: false }
    : { defaultEffort: undefined, levels: [{ effort: REASONING_ON }], shape: 'toggle', source: 'provider', provenance: 'provider_reported', canDisable: true }
}
