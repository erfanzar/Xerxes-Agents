// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFileSync, statSync } from 'node:fs'
import { stat } from 'node:fs/promises'

import { errorMessage, isRecord } from '../core/parse.js'
import { AGENT_HOOK_POINTS, agentHookCallback, isAgentHookEvent, type AgentHookEvent } from './agentHooks.js'
import { HOOK_POINTS, type HookCallback, type HookPayload, type HookPoint } from './hooks.js'

export interface ShellHookSpec {
  readonly command: string; readonly matcher?: string; readonly timeout_ms?: number
  /** Set for hooks in Claude Code's nested format. They use its input and output, see agentHooks.ts. */
  readonly event?: AgentHookEvent
  /** Do not wait for it. */
  readonly background?: boolean
  /** Only in chats that use this skill. */
  readonly whenSkill?: string
  readonly environment?: Readonly<Record<string, string>>
}
export type ShellHookMap = Partial<Record<HookPoint, readonly ShellHookSpec[]>>
export interface ShellHookConfigLoad { readonly sources: readonly string[]; readonly errors: readonly string[]; readonly hooks: ShellHookMap }
export interface ShellHookRunnerOptions { readonly cwd?: string; readonly run?: ShellHookExecutor }
export type ShellHookExecutor = (command: string, input: string, timeoutMs: number, environment?: Readonly<Record<string, string>>) => Promise<{ readonly code: number; readonly stderr: string; readonly stdout: string }>

export class ShellHookExecutionError extends Error {
  constructor(message: string, readonly kind: 'timeout' | 'exit', readonly exitCode?: number) { super(message); this.name = 'ShellHookExecutionError' }
}

const EVENT_ALIASES: Readonly<Record<string, HookPoint>> = {
  PostToolUse: 'after_tool_call', PreCompact: 'on_compact', PreToolUse: 'tool_permission_check',
  SessionEnd: 'on_session_end', SessionStart: 'on_session_start', Stop: 'on_turn_end', UserPromptSubmit: 'on_turn_start',
}
const VALID_EVENTS = [...HOOK_POINTS, ...Object.keys(EVENT_ALIASES)].join(', ')
const MUTATION_FIELDS: Readonly<Partial<Record<HookPoint, string>>> = { after_tool_call: 'result', before_tool_call: 'arguments', tool_result_persist: 'result' }
export const DEFAULT_TIMEOUT_MS = 60_000
const MAX_HOOK_OUTPUT_BYTES = 64 * 1024, MAX_CONFIG_CACHE = 64

interface CachedSection { readonly sig: string; readonly hooks: ShellHookMap; readonly error?: string }
const configCache = new Map<string, CachedSection>()

const configPaths = (dir: string, stem: string): string[] => ['yaml', 'yml', 'json'].map(ext => `${dir}/${stem}.${ext}`)

interface ConfigSection { readonly origin: string; readonly paths: readonly string[] }
/** In each section the first file that exists is used. Sections add up. */
function configSections(options: { readonly allowWorkspace: boolean; readonly home: string; readonly workspaceRoot?: string }): ConfigSection[] {
  const root = options.allowWorkspace ? options.workspaceRoot : undefined
  return [
    { origin: 'user config', paths: configPaths(options.home, 'config') },
    { origin: 'user hooks', paths: configPaths(options.home, 'hooks') },
    ...(root === undefined ? [] : [
      { origin: 'workspace config', paths: configPaths(root, 'xerxes') },
      { origin: 'workspace hooks', paths: configPaths(`${root}/.xerxes`, 'hooks') },
      { origin: 'workspace Claude Code settings', paths: [`${root}/.claude/settings.json`] },
      { origin: 'workspace Claude Code settings', paths: [`${root}/.claude/settings.local.json`] },
    ]),
  ]
}
const statSig = (s: { mtimeMs: number; ctimeMs: number; size: number; ino: number }): string => `${s.mtimeMs}:${s.ctimeMs}:${s.size}:${s.ino}`

function parseSectionText(path: string, text: string, origin: string, sig: string): CachedSection {
  let doc: unknown
  try { doc = path.endsWith('.json') ? JSON.parse(text) : Bun.YAML.parse(text) }
  catch (error) { return { sig, hooks: {}, error: `${origin}: could not parse ${path}: ${errorMessage(error)}` } }
  if (!isRecord(doc)) return { sig, hooks: {} }
  // One bad entry must not switch the others off.
  const problems: string[] = []
  const hooks = parseShellHookConfig(doc.hooks, `${origin} (${path})`, message => problems.push(message))
  return { sig, hooks, ...(problems.length ? { error: problems.join('\n') } : {}) }
}

function storeCached(key: string, entry: CachedSection): CachedSection {
  configCache.delete(key); configCache.set(key, entry)
  if (configCache.size > MAX_CONFIG_CACHE) configCache.delete(configCache.keys().next().value!)
  return entry
}

function mergeMaps(base: ShellHookMap, extra: ShellHookMap): ShellHookMap {
  const merged: ShellHookMap = { ...base }
  for (const point of HOOK_POINTS) {
    const known = merged[point] ?? []
    // The same Claude Code hook in two files runs once, as it does there.
    const add = (extra[point] ?? []).filter(spec => !spec.event || !known.some(k => k.event === spec.event && k.command === spec.command && k.matcher === spec.matcher))
    if (add.length) merged[point] = [...known, ...add]
  }
  return merged
}

/** Load shell hooks from user config and, only when explicitly trusted, workspace config. */
export async function loadShellHookConfig(options: { readonly allowWorkspace: boolean; readonly home: string; readonly workspaceRoot?: string }): Promise<ShellHookConfigLoad> {
  const errors: string[] = [], sources: string[] = []
  const readSection = async (paths: readonly string[], origin: string): Promise<ShellHookMap> => {
    for (const path of paths) {
      let sig: string; try { sig = statSig(await stat(path)) } catch { continue }
      sources.push(path)
      const key = `${origin}\0${path}`, hit = configCache.get(key)
      let parsed = hit?.sig === sig ? hit : undefined
      if (!parsed) {
        let text: string; try { text = await Bun.file(path).text() } catch { continue }
        parsed = storeCached(key, parseSectionText(path, text, origin, sig))
      }
      if (parsed.error) errors.push(parsed.error)
      return parsed.hooks
    }
    return {}
  }
  let merged: ShellHookMap = {}
  for (const section of configSections(options)) merged = mergeMaps(merged, await readSection(section.paths, section.origin))
  return { errors: Object.freeze(errors), sources: Object.freeze(sources), hooks: merged }
}

/** Synchronous variant for daemon startup. */
export function loadShellHookConfigSync(options: { readonly allowWorkspace: boolean; readonly home: string; readonly workspaceRoot?: string }): ShellHookConfigLoad {
  const errors: string[] = [], sources: string[] = []
  const readSection = (paths: readonly string[], origin: string): ShellHookMap => {
    for (const path of paths) {
      let sig: string; try { sig = statSig(statSync(path)) } catch { continue }
      sources.push(path)
      const key = `${origin}\0${path}`, hit = configCache.get(key)
      let parsed = hit?.sig === sig ? hit : undefined
      if (!parsed) {
        let text: string; try { text = readFileSync(path, 'utf8') } catch { continue }
        parsed = storeCached(key, parseSectionText(path, text, origin, sig))
      }
      if (parsed.error) errors.push(parsed.error)
      return parsed.hooks
    }
    return {}
  }
  let merged: ShellHookMap = {}
  for (const section of configSections(options)) merged = mergeMaps(merged, readSection(section.paths, section.origin))
  return { errors: Object.freeze(errors), sources: Object.freeze(sources), hooks: merged }
}

/** Without `onProblem` the first problem is thrown. With it, the entry is left out and the rest is still used. */
export function parseShellHookConfig(raw: unknown, origin: string, onProblem?: (message: string) => void): ShellHookMap {
  const attempt = (work: () => void): void => {
    if (!onProblem) { work(); return }
    try { work() } catch (error) { onProblem(errorMessage(error)) }
  }
  const map: ShellHookMap = {}
  if (raw === undefined || raw === null) return map
  attempt(() => {
    if (!isRecord(raw)) throw new Error(`${origin}: hooks must be a map of event name to hook list`)
    for (const [event, list] of Object.entries(raw)) attempt(() => {
      const nested = Array.isArray(list) && list.some(entry => isRecord(entry) && Array.isArray(entry.hooks))
      if (nested && !isAgentHookEvent(event) && !(HOOK_POINTS as readonly string[]).includes(event)) throw new Error(`${origin}: Xerxes has no '${event}' event, so these hooks do not run`)
      const point = resolveHookPoint(event, origin)
      if (!Array.isArray(list)) throw new Error(`${origin}: hooks.${event} must be a list of {command, matcher?, timeout_ms?}`)
      list.forEach((entry, i) => attempt(() => {
        const path = `${origin}: hooks.${event}[${i}]`
        if (!isRecord(entry) || !Array.isArray(entry.hooks)) { map[point] = [...(map[point] ?? []), parseSpec(entry, path)]; return }
        if (!isAgentHookEvent(event)) throw new Error(`${path}: a nested hooks list needs a Claude Code event such as PostToolUse`)
        const agentPoint = AGENT_HOOK_POINTS[event]
        entry.hooks.forEach((hook, j) => attempt(() => { map[agentPoint] = [...(map[agentPoint] ?? []), parseAgentSpec(event, entry.matcher, hook, `${path}.hooks[${j}]`)] }))
      }))
    })
  })
  return map
}

function parseAgentSpec(event: AgentHookEvent, matcher: unknown, raw: unknown, path: string): ShellHookSpec {
  if (!isRecord(raw)) throw new Error(`${path} must be an object with a command`)
  if (raw.type !== undefined && raw.type !== 'command') throw new Error(`${path}: hooks of type '${String(raw.type)}' are not supported, only 'command'`)
  if (raw.if !== undefined) throw new Error(`${path}: the 'if' condition is not supported, so this hook does not run. Use a matcher.`)
  if (raw.timeout !== undefined && (typeof raw.timeout !== 'number' || !Number.isFinite(raw.timeout) || raw.timeout <= 0)) throw new Error(`${path}.timeout must be a positive number of seconds`)
  // '*' means every tool, but is not a regular expression.
  const spec = parseSpec({ command: raw.command, ...(matcher === undefined || matcher === '*' || matcher === '' ? {} : { matcher }) }, path)
  return { ...spec, event, ...(raw.timeout === undefined ? {} : { timeout_ms: Math.ceil(raw.timeout * 1000) }), ...(raw.async === true ? { background: true } : {}) }
}

export function resolveHookPoint(event: string, origin: string): HookPoint {
  if ((HOOK_POINTS as readonly string[]).includes(event)) return event as HookPoint
  const alias = EVENT_ALIASES[event]
  if (alias) return alias
  if (isAgentHookEvent(event)) return AGENT_HOOK_POINTS[event]
  throw new Error(`${origin}: unknown hook event '${event}' — valid events: ${VALID_EVENTS}`)
}

function parseSpec(raw: unknown, path: string): ShellHookSpec {
  if (!isRecord(raw)) throw new Error(`${path} must be an object with a command`)
  if (typeof raw.command !== 'string' || !raw.command.trim()) throw new Error(`${path}.command must be a non-empty string`)
  if (raw.matcher !== undefined) {
    if (typeof raw.matcher !== 'string') throw new Error(`${path}.matcher must be a string regex`)
    try { new RegExp(raw.matcher) } catch (error) { throw new Error(`${path}.matcher is not a valid regex: ${errorMessage(error)}`) }
  }
  if (raw.timeout_ms !== undefined && (typeof raw.timeout_ms !== 'number' || !Number.isFinite(raw.timeout_ms) || raw.timeout_ms <= 0)) throw new Error(`${path}.timeout_ms must be a positive number`)
  return { command: raw.command.trim(), ...(raw.matcher === undefined ? {} : { matcher: raw.matcher }), ...(raw.timeout_ms === undefined ? {} : { timeout_ms: Math.trunc(raw.timeout_ms) }) }
}

export function registerShellHooks(runner: { register(point: HookPoint, callback: HookCallback): void }, hooks: ShellHookMap, options: ShellHookRunnerOptions = {}): number {
  const execute = options.run ?? defaultShellHookExecutor(options.cwd); let count = 0
  const root = options.cwd ?? process.cwd()
  for (const point of HOOK_POINTS) for (const spec of hooks[point] ?? []) {
    runner.register(point, spec.event ? agentHookCallback(spec.event, spec, { root, execute, timeoutMs: DEFAULT_TIMEOUT_MS }) : shellHookCallback(point, spec, execute))
    count += 1
  }
  return count
}

/** The tool a payload is about. Permission checks call it `toolName`, the other tool hooks `name`. */
export const hookToolName = (payload: HookPayload): string => (typeof payload.toolName === 'string' ? payload.toolName : typeof payload.name === 'string' ? payload.name : '')

function shellHookCallback(point: HookPoint, spec: ShellHookSpec, execute: ShellHookExecutor): HookCallback {
  const matcher = spec.matcher === undefined ? undefined : new RegExp(spec.matcher)
  return async (payload: HookPayload) => {
    if (matcher && !matcher.test(hookToolName(payload))) return point === 'tool_permission_check' ? { allow: true, source: 'shell_hook' } : undefined
    const { code, stdout, stderr } = await execute(spec.command, JSON.stringify({ hook_point: point, ...payload, effects: undefined }), spec.timeout_ms ?? DEFAULT_TIMEOUT_MS)
    if (point === 'tool_permission_check') {
      if (code === 2) return { allow: false, reason: stderr.trim() || `denied by hook: ${spec.command}`, source: 'shell_hook' }
      if (code !== 0) throw new ShellHookExecutionError(`permission hook '${spec.command}' exited ${code}: ${stderr.trim() || 'no output'}`, 'exit', code)
      const verdict = parseJsonObject(stdout)
      return verdict && typeof verdict.allow === 'boolean' ? { allow: verdict.allow, ...(typeof verdict.reason === 'string' ? { reason: verdict.reason } : {}), source: 'shell_hook' } : { allow: true, source: 'shell_hook' }
    }
    if (code !== 0) throw new ShellHookExecutionError(`hook '${spec.command}' exited ${code}: ${stderr.trim() || 'no output'}`, 'exit', code)
    const field = MUTATION_FIELDS[point]
    if (field !== undefined) { const body = parseJsonObject(stdout); if (body && field in body) return body[field] }
    return undefined
  }
}

function parseJsonObject(stdout: string): Record<string, unknown> | undefined {
  const trimmed = stdout.trim()
  if (!trimmed.startsWith('{')) return undefined
  try { const parsed: unknown = JSON.parse(trimmed); return isRecord(parsed) ? parsed : undefined } catch { return undefined }
}

function defaultShellHookExecutor(cwd?: string): ShellHookExecutor {
  return async (command, input, timeoutMs, environment) => {
    const grouped = process.platform !== 'win32'
    const proc = Bun.spawn(grouped ? ['/bin/sh', '-c', command] : ['cmd.exe', '/d', '/s', '/c', command], { cwd: cwd ?? process.cwd(), ...(environment ? { env: { ...process.env, ...environment } } : {}), stdin: 'pipe', stdout: 'pipe', stderr: 'pipe', ...(grouped ? { detached: true } : {}) })
    const readers = [proc.stdout.getReader(), proc.stderr.getReader()]
    const readCapped = async (reader: ReadableStreamDefaultReader<Uint8Array>): Promise<string> => {
      const chunks: Uint8Array[] = []; let total = 0
      try {
        for (;;) {
          const { done, value } = await reader.read(); if (done) break
          const rem = MAX_HOOK_OUTPUT_BYTES - total; if (rem <= 0) continue
          const chunk = value.subarray(0, rem); chunks.push(chunk); total += chunk.byteLength
        }
        const bytes = new Uint8Array(total); let offset = 0
        for (const c of chunks) { bytes.set(c, offset); offset += c.byteLength }
        return new TextDecoder().decode(bytes)
      } finally { reader.releaseLock() }
    }
    const errors: string[] = []
    const signal = (name: 'SIGTERM' | 'SIGKILL') => {
      try { grouped ? process.kill(-proc.pid, name) : proc.kill(name) }
      catch (e) { if ((e as NodeJS.ErrnoException).code !== 'ESRCH') errors.push(String(e)) }
    }
    let timedOut = false, timer: ReturnType<typeof setTimeout> | undefined
    const timeout = new Promise<never>((_res, rej) => {
      timer = setTimeout(() => {
        timedOut = true; signal('SIGTERM')
        setTimeout(() => { signal('SIGKILL'); for (const r of readers) void r.cancel().catch(() => undefined); rej(new ShellHookExecutionError(`hook timed out after ${timeoutMs}ms${errors.length ? `; cleanup: ${errors.join('; ')}` : ''}`, 'timeout')) }, 200)
      }, timeoutMs)
    })
    try {
      const fed = (async () => { await proc.stdin.write(input); await proc.stdin.end() })().catch((e: unknown) => { if ((e as NodeJS.ErrnoException).code !== 'EPIPE') throw e })
      const result = Promise.all([readCapped(readers[0]!), readCapped(readers[1]!), proc.exited, fed]).then(([stdout, stderr, code]) => (timedOut ? timeout : { code, stderr, stdout }))
      return await Promise.race([result, timeout])
    } catch (error) {
      if (!timedOut) { signal('SIGKILL'); for (const r of readers) void r.cancel().catch(() => undefined) }
      throw error
    } finally { clearTimeout(timer) }
  }
}
