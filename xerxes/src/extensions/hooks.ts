// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage, isRecord } from '../core/parse.js'

export const HOOK_POINTS = [
  'before_tool_call', 'tool_permission_check', 'after_tool_call', 'after_tool_failure', 'tool_result_persist',
  'bootstrap_files', 'on_turn_start', 'on_stop', 'on_turn_end', 'on_loop_warning',
  'on_error', 'on_session_start', 'on_session_end', 'on_compact',
] as const

export type HookPoint = (typeof HOOK_POINTS)[number]
/** What hooks want from the turn, beyond a changed value. The turn loop makes one of these for each dispatch and reads it afterwards. */
export interface HookEffects {
  /** Text for the model. */
  readonly context: string[]
  /** Reasons to keep working instead of ending the turn. Read at `on_stop`. */
  readonly continueWith: string[]
  /** Ask the user before running the tool, even if it would run without asking. */
  ask?: string
  /** Do not run the tool, or do not send the prompt. */
  denial?: string
  /** End the turn. */
  stop?: string
}
export const createHookEffects = (): HookEffects => ({ context: [], continueWith: [] })

export type HookPayload = Record<string, unknown>
export const hookEffects = (payload: HookPayload): HookEffects | undefined => payload.effects as HookEffects | undefined
const MAX_PENDING_SESSION_STARTS = 256
export type HookCallback = (payload: HookPayload) => unknown | Promise<unknown>
export const TOOL_PERMISSION_HOOK = 'tool_permission_check'
const MUTATION_HOOKS = new Set<HookPoint>(['before_tool_call', 'after_tool_call', 'tool_result_persist'])
const FAIL_CLOSED_HOOKS = new Set<HookPoint>([TOOL_PERMISSION_HOOK])

export interface HookRegistrationOptions { readonly once?: boolean; readonly timeoutMs?: number }
export interface HookFailureEvent { readonly error: unknown; readonly message: string; readonly point: HookPoint; readonly timedOut: boolean }
export interface HookRunnerOptions { readonly defaultTimeoutMs?: number; readonly onFailure?: (event: HookFailureEvent) => void }
export interface ToolPermissionVerdict { readonly allow: boolean; readonly reason?: string; readonly source?: string }
export interface ToolPermissionDecision { readonly allowed: boolean; readonly denials: readonly ToolPermissionVerdict[]; readonly reason: string }
interface RegisteredHook { readonly callback: HookCallback; readonly once: boolean; readonly timeoutMs: number | undefined }

class HookTimeoutError extends Error {
  constructor(point: HookPoint, timeoutMs: number) { super(`hook '${point}' timed out after ${timeoutMs}ms`); this.name = 'HookTimeoutError' }
}

function validateTimeout(value: number | undefined, field: string): number | undefined {
  if (value !== undefined && (typeof value !== 'number' || !Number.isFinite(value) || value <= 0)) {
    throw new RangeError(`HookRunner ${field} must be a positive finite number`)
  }
  return value
}

/** Safe hook dispatcher: observer failures are isolated; fail-closed hooks emit denials. */
export class HookRunner {
  private readonly sessionStarts = new Map<string, Promise<HookEffects>>()
  private readonly defaultTimeoutMs: number | undefined
  private readonly hooks = new Map<HookPoint, RegisteredHook[]>(HOOK_POINTS.map(point => [point, []]))
  private readonly onFailure: ((event: HookFailureEvent) => void) | undefined

  constructor(options: HookRunnerOptions = {}) {
    this.defaultTimeoutMs = validateTimeout(options.defaultTimeoutMs, 'defaultTimeoutMs')
    this.onFailure = options.onFailure
  }

  clear(point?: HookPoint): void {
    if (point) { this.hooks.set(point, []); return }
    for (const p of HOOK_POINTS) this.hooks.set(p, [])
  }

  hasHooks(point: HookPoint): boolean { return (this.hooks.get(point)?.length ?? 0) > 0 }

  register(point: HookPoint, callback: HookCallback, options: HookRegistrationOptions = {}): void {
    const callbacks = this.hooks.get(point)
    if (!callbacks) throw new Error(`Unknown hook point '${point}'. Valid: ${HOOK_POINTS.join(', ')}`)
    callbacks.push({ callback, once: options.once === true, timeoutMs: validateTimeout(options.timeoutMs, 'timeoutMs') })
  }

  async run(point: HookPoint, payload: HookPayload = {}): Promise<unknown> {
    const live = this.hooks.get(point), snapshot = live ? [...live] : []
    const isMutation = MUTATION_HOOKS.has(point), failClosed = FAIL_CLOSED_HOOKS.has(point)
    const key = point === 'before_tool_call' ? 'arguments' : 'result'
    let threaded = isMutation ? payload[key] : undefined
    const results: unknown[] = []
    for (const entry of snapshot) {
      if (live && !live.includes(entry)) continue
      if (entry.once && live) { const idx = live.indexOf(entry); if (idx >= 0) live.splice(idx, 1) }
      try {
        const result = await this.invokeEntry(point, entry, payload)
        if (isMutation) { if (result !== undefined && result !== null) { threaded = result; payload[key] = threaded } }
        else if (result !== undefined && result !== null) results.push(result)
        else if (failClosed) results.push(undefined)
      } catch (error) {
        this.handleFailure(point, error)
        if (!isMutation && failClosed) results.push({ allow: false, source: point, reason: `permission hook failed: ${errorMessage(error)}` })
      }
    }
    return isMutation ? threaded : results
  }

  /** Run the session's start hooks now, without making the caller wait. What they say goes to the first turn. */
  startSession(sessionId: string, payload: HookPayload): void {
    if (!this.hasHooks('on_session_start')) return
    const effects = createHookEffects()
    this.sessionStarts.set(sessionId, this.run('on_session_start', { ...payload, session_id: sessionId, effects }).then(() => effects, () => effects))
    if (this.sessionStarts.size > MAX_PENDING_SESSION_STARTS) this.sessionStarts.delete(this.sessionStarts.keys().next().value!)
  }

  /** What the start hooks said. Only the first call for a session gets it. */
  async takeSessionStart(sessionId: string): Promise<HookEffects | undefined> {
    const started = this.sessionStarts.get(sessionId)
    this.sessionStarts.delete(sessionId)
    return started
  }

  runAsync(point: HookPoint, payload: HookPayload = {}): Promise<unknown> { return this.run(point, payload) }

  unregister(point: HookPoint, callback: HookCallback): boolean {
    const callbacks = this.hooks.get(point)
    const idx = callbacks ? callbacks.findIndex(e => e.callback === callback) : -1
    if (idx < 0) return false
    callbacks!.splice(idx, 1)
    return true
  }

  private async invokeEntry(point: HookPoint, entry: RegisteredHook, payload: HookPayload): Promise<unknown> {
    const timeoutMs = entry.timeoutMs ?? this.defaultTimeoutMs
    if (timeoutMs === undefined) return entry.callback(payload)
    let timer: ReturnType<typeof setTimeout> | undefined
    const pending = Promise.resolve().then(() => entry.callback(payload))
    void pending.catch(() => undefined)
    try {
      return await Promise.race([
        pending,
        new Promise<never>((_res, rej) => { timer = setTimeout(() => rej(new HookTimeoutError(point, timeoutMs)), timeoutMs); timer.unref?.() }),
      ])
    } finally { if (timer !== undefined) clearTimeout(timer) }
  }

  private handleFailure(point: HookPoint, error: unknown): void {
    const message = errorMessage(error)
    console.error(`Hook '${point}' callback failed: ${message}`)
    if (!this.onFailure) return
    try { this.onFailure({ point, error, message, timedOut: error instanceof HookTimeoutError }) } catch { /* isolate */ }
  }
}

/** Ask every registered permission hook whether a tool call may run (fail-closed on throw or non-verdict). */
export async function resolveToolPermission(hooks: HookRunner, input: { readonly arguments?: HookPayload; readonly toolName: string }): Promise<ToolPermissionDecision> {
  const results = await hooks.run(TOOL_PERMISSION_HOOK, { toolName: input.toolName, arguments: input.arguments ?? {} })
  const denials: ToolPermissionVerdict[] = []
  for (const r of Array.isArray(results) ? results : [results]) {
    if (!isRecord(r) || typeof r.allow !== 'boolean') {
      denials.push({ allow: false, source: TOOL_PERMISSION_HOOK, reason: `a ${TOOL_PERMISSION_HOOK} hook returned a value that is not a permission verdict` })
    } else if (!r.allow) {
      denials.push({ allow: false, ...(typeof r.reason === 'string' ? { reason: r.reason } : {}), ...(typeof r.source === 'string' ? { source: r.source } : {}) })
    }
  }
  const first = denials[0]
  return { denials, allowed: first === undefined, reason: first === undefined ? '' : first.reason?.trim() || `tool '${input.toolName}' denied by a permission hook` }
}
