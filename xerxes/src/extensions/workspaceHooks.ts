// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { resolve } from 'node:path'

import { isRecord } from '../core/parse.js'
import { agentHookActive, agentHookMatches, agentMatcherAccepts, agentToolNames, type AgentHookEvent } from './agentHooks.js'
import { hookEffects, HookRunner } from './hooks.js'
import { hookKey, readAutoHooks, type AutoHookOptions, type AutoHooks } from './autoHooks.js'
import { DEFAULT_TIMEOUT_MS, hookToolName, loadShellHookConfigSync, parseShellHookConfig, registerShellHooks, resolveHookPoint, ShellHookExecutionError, type ShellHookConfigLoad, type ShellHookSpec } from './shellHooks.js'

export interface WorkspaceHookInspection {
  readonly recent: readonly WorkspaceHookResult[]; readonly workspace: string; readonly workspaceTrusted: boolean
  readonly loadedAt: string; readonly sources: readonly string[]; readonly errors: readonly string[]
  readonly hooks: readonly { event: string; command: string; matcher: string | null; timeoutMs: number; blocking: boolean; agentEvent?: AgentHookEvent }[]
}
export interface WorkspaceHookResult {
  readonly failureKind?: 'timeout' | 'exit' | 'execution'; readonly exitCode?: number; readonly hookIndex: number
  readonly event: string; readonly status: 'completed' | 'denied' | 'failed'; readonly at: string; readonly durationMs: number
}

const inspections = new WeakMap<HookRunner, WorkspaceHookInspection>()
export const inspectWorkspaceHooks = (runner: HookRunner): WorkspaceHookInspection | undefined => inspections.get(runner)

export function workspaceHookFailures(inspection: WorkspaceHookInspection, event?: string) {
  const point = event === undefined ? undefined : resolveHookPoint(event, 'Hook failures')
  const results = inspection.recent.filter(r => r.status !== 'completed' && (point === undefined || r.event === point)).slice().reverse()
  return { event: point ?? null, retainedExecutions: inspection.recent.length, failed: results.filter(r => r.status === 'failed').length, denied: results.filter(r => r.status === 'denied').length, results }
}

/** Selection preview only: never executes shell commands or predicts their verdicts. */
export function previewWorkspaceHooks(inspection: WorkspaceHookInspection, event: string, toolName = '') {
  const point = resolveHookPoint(event, 'Hook preview')
  if (toolName.length > 512 || /[\r\n\0]/.test(toolName)) throw new Error('Preview tool name must be at most 512 characters without line breaks')
  const hooks = inspection.hooks.filter(h => h.event === point).map((h, i) => ({ ...h, index: i + 1, matches: h.matcher === null || (h.agentEvent ? agentMatcherAccepts(h.matcher, agentToolNames(toolName)) : new RegExp(h.matcher).test(toolName)) }))
  return { event: point, toolName, executed: false as const, hooks, matched: hooks.filter(h => h.matches).length }
}

/** Each workspace gets its own trusted configuration and shell cwd (bounded LRU of 32). */
export interface WorkspaceHookRunners { (cwd: string): HookRunner; /** Read the configuration again for every workspace. */ reload(): void }

const AUTO_CHECK_MS = 5_000

/** Hooks in the configuration win, so one that is set up twice runs once. */
function withAutoHooks(loaded: ShellHookConfigLoad, auto: AutoHooks): ShellHookConfigLoad {
  const known = new Set(Object.values(loaded.hooks).flat().flatMap(spec => (spec.event ? [hookKey(spec.event, spec.command)] : [])))
  const hooks: Record<string, readonly ShellHookSpec[]> = { ...loaded.hooks }
  for (const { event, matcher, command, hook, state, skill, whenUsed, folder } of auto.hooks) {
    if (state !== 'on' || known.has(hookKey(event, command))) continue
    const parsed = parseShellHookConfig({ [event]: [{ ...(matcher ? { matcher } : {}), hooks: [hook] }] }, 'hook')
    for (const [point, specs] of Object.entries(parsed)) hooks[point] = [...(hooks[point] ?? []), ...specs.map(spec => ({
      ...spec, ...(whenUsed && skill !== undefined ? { whenSkill: skill } : {}),
      // The names skills use for their own folder in commands.
      ...(folder === undefined ? {} : { environment: { CLAUDE_PLUGIN_ROOT: folder, CLAUDE_SKILL_DIR: folder } }),
    }))]
  }
  return { sources: [...loaded.sources, ...auto.sources], errors: [...loaded.errors, ...auto.errors], hooks }
}

export function workspaceShellHooks(options: {
  readonly home: string; readonly allowWorkspace: boolean; readonly reportError: (message: string) => void
  /** Also run what installed skills and the user's own apps set up. */
  readonly auto?: AutoHookOptions
}): WorkspaceHookRunners {
  const runners = new Map<string, HookRunner>()
  let auto: AutoHooks | undefined, autoText = '', checkedAt = 0
  /** A skill can be installed or removed at any time, also outside Xerxes. */
  const refreshAuto = (): void => {
    if (!options.auto || (auto && Date.now() - checkedAt < AUTO_CHECK_MS)) return
    checkedAt = Date.now()
    const next = readAutoHooks(options.auto), text = JSON.stringify(next)
    if (text === autoText) return
    auto = next; autoText = text
    runners.clear()
  }
  const forWorkspace = (cwd: string): HookRunner => {
    refreshAuto()
    const root = resolve(cwd), existing = runners.get(root)
    if (existing) { runners.delete(root); runners.set(root, existing); return existing }
    const configured = loadShellHookConfigSync({ home: options.home, allowWorkspace: options.allowWorkspace, workspaceRoot: root })
    const loaded = auto ? withAutoHooks(configured, auto) : configured
    for (const error of loaded.errors) options.reportError(error)
    const runner = new HookRunner(), recent: WorkspaceHookResult[] = [], registered = new Map<string, number>()
    registerShellHooks({
      register(point, callback) {
        const index = registered.get(point) ?? 0; registered.set(point, index + 1)
        const spec = loaded.hooks[point]?.[index], matcherRe = spec?.matcher === undefined || spec.event ? undefined : new RegExp(spec.matcher)
        runner.register(point, async payload => {
          if (spec?.event ? !agentHookMatches(spec.event, spec.matcher, payload) || !agentHookActive(spec, payload) : matcherRe && !matcherRe.test(hookToolName(payload))) return callback(payload)
          const start = performance.now(); let status: WorkspaceHookResult['status'] = 'failed', failureKind: WorkspaceHookResult['failureKind'], exitCode: number | undefined
          try {
            const result = await callback(payload)
            status = hookEffects(payload)?.denial || (point === 'tool_permission_check' && isRecord(result) && result.allow === false) ? 'denied' : 'completed'
            return result
          } catch (error) {
            failureKind = error instanceof ShellHookExecutionError ? error.kind : 'execution'
            exitCode = error instanceof ShellHookExecutionError ? error.exitCode : undefined
            throw error
          } finally {
            recent.push(Object.freeze({ event: point, hookIndex: index + 1, status, at: new Date().toISOString(), durationMs: Math.max(0, Math.round(performance.now() - start)), ...(failureKind ? { failureKind } : {}), ...(exitCode === undefined ? {} : { exitCode }) }))
            if (recent.length > 100) recent.shift()
          }
        })
      },
    }, loaded.hooks, { cwd: root })
    inspections.set(runner, Object.freeze({
      workspace: root, workspaceTrusted: options.allowWorkspace, loadedAt: new Date().toISOString(), sources: loaded.sources, errors: loaded.errors,
      get recent() { return Object.freeze([...recent]) },
      hooks: Object.freeze(Object.entries(loaded.hooks).flatMap(([event, specs]) => specs.map(s => Object.freeze({ event, command: s.command, matcher: s.matcher ?? null, timeoutMs: s.timeout_ms ?? DEFAULT_TIMEOUT_MS, blocking: event === 'tool_permission_check' || s.event === 'PreToolUse' || s.event === 'UserPromptSubmit', ...(s.event ? { agentEvent: s.event } : {}) })))),
    }))
    runners.set(root, runner); if (runners.size > 32) runners.delete(runners.keys().next().value!)
    return runner
  }
  return Object.assign(forWorkspace, { reload: () => { checkedAt = 0; autoText = ''; auto = undefined; runners.clear() } })
}
