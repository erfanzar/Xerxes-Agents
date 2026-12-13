// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFileSync, statSync } from 'node:fs'
import { stat } from 'node:fs/promises'

import { errorMessage, isRecord } from '../core/parse.js'
import { HOOK_POINTS, type HookCallback, type HookPayload, type HookPoint } from './hooks.js'

export interface ShellHookSpec { readonly command: string; readonly matcher?: string; readonly timeout_ms?: number }
export type ShellHookMap = Partial<Record<HookPoint, readonly ShellHookSpec[]>>
export interface ShellHookConfigLoad { readonly sources: readonly string[]; readonly errors: readonly string[]; readonly hooks: ShellHookMap }
export interface ShellHookRunnerOptions { readonly cwd?: string; readonly run?: ShellHookExecutor }
export type ShellHookExecutor = (command: string, input: string, timeoutMs: number) => Promise<{ readonly code: number; readonly stderr: string; readonly stdout: string }>

export class ShellHookExecutionError extends Error {
  constructor(message: string, readonly kind: 'timeout' | 'exit', readonly exitCode?: number) { super(message); this.name = 'ShellHookExecutionError' }
}

const EVENT_ALIASES: Readonly<Record<string, HookPoint>> = {
  PostToolUse: 'after_tool_call', PreCompact: 'on_compact', PreToolUse: 'tool_permission_check',
  SessionEnd: 'on_session_end', SessionStart: 'on_session_start', Stop: 'on_turn_end', UserPromptSubmit: 'on_turn_start',
}
const VALID_EVENTS = [...HOOK_POINTS, ...Object.keys(EVENT_ALIASES)].join(', ')
const MUTATION_FIELDS: Readonly<Partial<Record<HookPoint, string>>> = { after_tool_call: 'result', before_tool_call: 'arguments', tool_result_persist: 'result' }
const DEFAULT_TIMEOUT_MS = 60_000, MAX_HOOK_OUTPUT_BYTES = 64 * 1024, MAX_CONFIG_CACHE = 64

interface CachedSection { readonly sig: string; readonly hooks: ShellHookMap; readonly error?: string }
const configCache = new Map<string, CachedSection>()

const configPaths = (dir: string, stem: string): string[] => ['yaml', 'yml', 'json'].map(ext => `${dir}/${stem}.${ext}`)
const statSig = (s: { mtimeMs: number; ctimeMs: number; size: number; ino: number }): string => `${s.mtimeMs}:${s.ctimeMs}:${s.size}:${s.ino}`

function parseSectionText(path: string, text: string, origin: string, sig: string): CachedSection {
  let doc: unknown
  try { doc = path.endsWith('.json') ? JSON.parse(text) : Bun.YAML.parse(text) }
  catch (error) { return { sig, hooks: {}, error: `${origin}: could not parse ${path}: ${errorMessage(error)}` } }
  if (!isRecord(doc)) return { sig, hooks: {} }
  try { return { sig, hooks: parseShellHookConfig(doc.hooks, `${origin} (${path})`) } }
  catch (error) { return { sig, hooks: {}, error: errorMessage(error) } }
}

function storeCached(key: string, entry: CachedSection): CachedSection {
  configCache.delete(key); configCache.set(key, entry)
  if (configCache.size > MAX_CONFIG_CACHE) configCache.delete(configCache.keys().next().value!)
  return entry
}

function mergeMaps(base: ShellHookMap, extra: ShellHookMap): ShellHookMap {
  const merged: ShellHookMap = { ...base }
  for (const point of HOOK_POINTS) { const add = extra[point]; if (add?.length) merged[point] = [...(merged[point] ?? []), ...add] }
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
  let merged = await readSection(configPaths(options.home, 'config'), 'user config')
  if (options.allowWorkspace && options.workspaceRoot !== undefined) merged = mergeMaps(merged, await readSection(configPaths(options.workspaceRoot, 'xerxes'), 'workspace config'))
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
  let merged = readSection(configPaths(options.home, 'config'), 'user config')
  if (options.allowWorkspace && options.workspaceRoot !== undefined) merged = mergeMaps(merged, readSection(configPaths(options.workspaceRoot, 'xerxes'), 'workspace config'))
  return { errors: Object.freeze(errors), sources: Object.freeze(sources), hooks: merged }
}

export function parseShellHookConfig(raw: unknown, origin: string): ShellHookMap {
  if (raw === undefined || raw === null) return {}
  if (!isRecord(raw)) throw new Error(`${origin}: hooks must be a map of event name to hook list`)
  const map: ShellHookMap = {}
  for (const [event, list] of Object.entries(raw)) {
    const point = resolveHookPoint(event, origin)
    if (!Array.isArray(list)) throw new Error(`${origin}: hooks.${event} must be a list of {command, matcher?, timeout_ms?}`)
    map[point] = [...(map[point] ?? []), ...list.map((e, i) => parseSpec(e, `${origin}: hooks.${event}[${i}]`))]
  }
  return map
}

export function resolveHookPoint(event: string, origin: string): HookPoint {
  if ((HOOK_POINTS as readonly string[]).includes(event)) return event as HookPoint
  const alias = EVENT_ALIASES[event]
  if (alias) return alias
  throw new Error(`${origin}: unknown hook event '${event}' — valid events: ${VALID_EVENTS}`)
}

function parseSpec(raw: unknown, path: string): ShellHookSpec {
  if (!isRecord(raw)) throw new Error(`${path} must be an object with a command`)
  if (typeof raw.command !== 'string' || !raw.command.trim()) throw new Error(`${path}.command must be a non-empty string`)
  if (raw.matcher !== undefined) { if (typeof raw.matcher !== 'string') throw new Error(`${path}.matcher must be a string regex`); new RegExp(raw.matcher) }
  if (raw.timeout_ms !== undefined && (typeof raw.timeout_ms !== 'number' || !Number.isFinite(raw.timeout_ms) || raw.timeout_ms <= 0)) throw new Error(`${path}.timeout_ms must be a positive number`)
  return { command: raw.command.trim(), ...(raw.matcher === undefined ? {} : { matcher: raw.matcher }), ...(raw.timeout_ms === undefined ? {} : { timeout_ms: Math.trunc(raw.timeout_ms) }) }
}

export function registerShellHooks(runner: { register(point: HookPoint, callback: HookCallback): void }, hooks: ShellHookMap, options: ShellHookRunnerOptions = {}): number {
  const execute = options.run ?? defaultShellHookExecutor(options.cwd); let count = 0
  for (const point of HOOK_POINTS) for (const spec of hooks[point] ?? []) { runner.register(point, shellHookCallback(point, spec, execute)); count += 1 }
  return count
}

function shellHookCallback(point: HookPoint, spec: ShellHookSpec, execute: ShellHookExecutor): HookCallback {
  const matcher = spec.matcher === undefined ? undefined : new RegExp(spec.matcher)
  return async (payload: HookPayload) => {
    if (matcher && !matcher.test(typeof payload.toolName === 'string' ? payload.toolName : '')) return point === 'tool_permission_check' ? { allow: true, source: 'shell_hook' } : undefined
    const { code, stdout, stderr } = await execute(spec.command, JSON.stringify({ hook_point: point, ...payload }), spec.timeout_ms ?? DEFAULT_TIMEOUT_MS)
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
  return async (command, input, timeoutMs) => {
    const grouped = process.platform !== 'win32'
    const proc = Bun.spawn(grouped ? ['/bin/sh', '-c', command] : ['cmd.exe', '/d', '/s', '/c', command], { cwd: cwd ?? process.cwd(), stdin: 'pipe', stdout: 'pipe', stderr: 'pipe', ...(grouped ? { detached: true } : {}) })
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
