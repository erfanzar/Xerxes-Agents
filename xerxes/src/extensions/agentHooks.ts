// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Hooks written for Claude Code's protocol: nested `{matcher, hooks: [{type, command, timeout}]}` entries,
 * snake_case JSON on stdin, and exit code 2 or a JSON object on stdout as the answer.
 */

import { resolve } from 'node:path'

import { isRecord } from '../core/parse.js'
import { hookEffects, type HookCallback, type HookEffects, type HookPayload, type HookPoint } from './hooks.js'
import { skillInUse } from './skillUse.js'
import { ShellHookExecutionError, type ShellHookExecutor, type ShellHookSpec } from './shellHooks.js'

/** Where each supported event runs. Events that share a point are told apart by the payload. */
export const AGENT_HOOK_POINTS = {
  PreToolUse: 'before_tool_call', PostToolUse: 'after_tool_call', PostToolUseFailure: 'after_tool_failure',
  UserPromptSubmit: 'on_turn_start', SubagentStart: 'on_turn_start', Stop: 'on_stop', SubagentStop: 'on_stop',
  SessionStart: 'on_session_start', SessionEnd: 'on_session_end', PreCompact: 'on_compact',
} as const satisfies Readonly<Record<string, HookPoint>>
export type AgentHookEvent = keyof typeof AGENT_HOOK_POINTS

const MAX_FEEDBACK_CHARACTERS = 10_000
const MAX_PATCH_FILES = 20
const TOOL_EVENTS: ReadonlySet<AgentHookEvent> = new Set(['PreToolUse', 'PostToolUse', 'PostToolUseFailure'])
/** Plain text from these is meant for the model. From the others only JSON or exit code 2 is. */
const TEXT_EVENTS: ReadonlySet<AgentHookEvent> = new Set(['SessionStart', 'UserPromptSubmit', 'SubagentStart'])
const PERMISSION_MODES: Readonly<Record<string, string>> = { 'accept-all': 'bypassPermissions', auto: 'auto', manual: 'default', plan: 'plan' }

const TOOL_NAMES: Readonly<Record<string, readonly string[]>> = {
  ReadFile: ['Read'], WriteFile: ['Write'], AppendFile: ['Write'], FileEditTool: ['Edit', 'MultiEdit'], ApplyPatchTool: ['Edit', 'MultiEdit'],
  NotebookEditTool: ['NotebookEdit'], GlobTool: ['Glob'], GrepTool: ['Grep'], ListDir: ['LS'], exec_command: ['Bash'],
  WebScraper: ['WebFetch'], DuckDuckGoSearch: ['WebSearch'], GoogleSearch: ['WebSearch'], AgentTool: ['Task', 'Agent'], SpawnAgents: ['Task', 'Agent'],
  SkillTool: ['Skill'], TodoWriteTool: ['TodoWrite'], AskUserQuestionTool: ['AskUserQuestion'], ExitPlanModeTool: ['ExitPlanMode'],
}
const FILE_FIELDS = ['file_path', 'notebook_path'] as const

export const isAgentHookEvent = (event: string): event is AgentHookEvent => Object.hasOwn(AGENT_HOOK_POINTS, event)

/** Every name a hook may use for this tool, the Xerxes name first. */
export const agentToolNames = (name: string): readonly string[] => [name, ...(TOOL_NAMES[name] ?? [])]

/** `Edit|Write` lists whole names. Anything with other characters is a regular expression. */
export function agentMatcherAccepts(matcher: string | undefined, names: readonly string[]): boolean {
  if (matcher === undefined || matcher === '' || matcher === '*') return true
  if (/^[\w\s,|-]+$/.test(matcher)) {
    const listed = matcher.split(/[|,]/).map(name => name.trim())
    return names.some(name => listed.includes(name))
  }
  const pattern = new RegExp(matcher)
  return names.some(name => pattern.test(name))
}

const text = (value: unknown): string => (typeof value === 'string' ? value : '')
const record = (value: unknown): Record<string, unknown> => (isRecord(value) ? value : {})
const quoted = (word: string): string => (/^[\w@%+=:,./-]+$/.test(word) ? word : `'${word.replaceAll("'", `'\\''`)}'`)

/** The files a V4A or unified diff changes. */
export function patchedFiles(patch: string): string[] {
  const files = new Set<string>()
  for (const line of patch.split('\n')) {
    const file = /^\*\*\* (?:Add|Update) File: (.+)$/.exec(line)?.[1] ?? /^\*\*\* Move to: (.+)$/.exec(line)?.[1] ?? /^\+\+\+ (?:b\/)?([^\t\r]+)/.exec(line)?.[1]
    if (file && file.trim() !== '/dev/null') files.add(file.trim())
    if (files.size >= MAX_PATCH_FILES) break
  }
  return [...files]
}

/** One entry per call the hook has to see. A patch counts as one edit for each file it changes. */
function toolInputs(name: string, input: Record<string, unknown>, root: string): Record<string, unknown>[] {
  if (name === 'exec_command') {
    const args = Array.isArray(input.args) ? input.args.map(String) : []
    return [{ ...input, command: [text(input.cmd), ...args].map(quoted).join(' '), ...(typeof input.timeout_ms === 'number' ? { timeout: input.timeout_ms } : {}) }]
  }
  if (name === 'ApplyPatchTool') {
    const files = patchedFiles(text(input.patch))
    if (files.length) return files.map(file => ({ ...input, file_path: resolve(root, file) }))
  }
  if (name === 'SkillTool') return [{ ...input, skill: input.skill_name }]
  const mapped = { ...input }
  for (const field of FILE_FIELDS) if (typeof mapped[field] === 'string' && mapped[field]) mapped[field] = resolve(root, mapped[field])
  return [mapped]
}

/** Apply `updatedInput` to the original arguments. Fields that were only translated for the hook stay as they were. */
function updatedArguments(name: string, original: Record<string, unknown>, sent: Record<string, unknown>, updated: Record<string, unknown>): Record<string, unknown> {
  const result = { ...original }
  for (const [key, value] of Object.entries(updated)) {
    if (JSON.stringify(value) === JSON.stringify(sent[key])) continue
    if (name === 'exec_command' && key === 'command') Object.assign(result, { cmd: '/bin/sh', args: ['-c', text(value)] })
    else if (name === 'exec_command' && key === 'timeout') result.timeout_ms = value
    else if (name === 'SkillTool' && key === 'skill') result.skill_name = value
    else result[key] = value
  }
  return result
}

function toolResponse(name: string, payload: HookPayload, input: Record<string, unknown>): Record<string, unknown> {
  const result = text(payload.result)
  if (name === 'exec_command') return { stdout: result, stderr: '', interrupted: false }
  return { success: true, ...(input.file_path === undefined ? {} : { filePath: input.file_path }), result }
}

function eventFields(event: AgentHookEvent, payload: HookPayload): Record<string, unknown> {
  switch (event) {
    case 'UserPromptSubmit': return { prompt: text(payload.promptText) }
    case 'SessionStart': return { source: payload.resumed === true ? 'resume' : 'startup', ...(payload.model ? { model: payload.model } : {}) }
    case 'SessionEnd': return { reason: text(payload.reason) || 'other' }
    case 'PreCompact': return { trigger: payload.trigger === 'manual' ? 'manual' : 'auto', custom_instructions: '' }
    case 'Stop': case 'SubagentStop': return { stop_hook_active: payload.stopHookActive === true, last_assistant_message: text(payload.lastAssistantMessage) }
    default: return {}
  }
}

/** Main and helper agents share the hook points, but Claude Code has separate events for them. */
function appliesTo(event: AgentHookEvent, payload: HookPayload): boolean {
  if (event === 'UserPromptSubmit') return payload.subagent !== true && payload.userAuthored === true
  if (event === 'Stop' || event === 'SessionStart') return payload.subagent !== true
  // A tool can answer with an error instead of failing. Its hooks are told about the failure.
  if (event === 'PostToolUse') return payload.failed !== true
  if (event === 'SubagentStart' || event === 'SubagentStop') return payload.subagent === true
  return true
}

function matcherSubject(event: AgentHookEvent, payload: HookPayload): readonly string[] | undefined {
  if (TOOL_EVENTS.has(event)) return agentToolNames(text(payload.name) || text(payload.toolName))
  const fields = eventFields(event, payload)
  const subject = fields.source ?? fields.trigger ?? fields.reason ?? (event.startsWith('Subagent') ? payload.agentId : undefined)
  return typeof subject === 'string' ? [subject] : undefined
}

/** Whether this hook runs for the payload. Also used to preview hooks without running them. */
export function agentHookMatches(event: AgentHookEvent, matcher: string | undefined, payload: HookPayload): boolean {
  if (!appliesTo(event, payload)) return false
  const subject = matcherSubject(event, payload)
  return subject === undefined || agentMatcherAccepts(matcher, subject)
}

function parseAnswer(stdout: string): Record<string, unknown> | undefined {
  const trimmed = stdout.trim()
  if (!trimmed.startsWith('{')) return undefined
  try { return record(JSON.parse(trimmed)) } catch { return undefined }
}

const bounded = (value: string): string => {
  const trimmed = value.trim()
  return trimmed.length <= MAX_FEEDBACK_CHARACTERS ? trimmed : `${trimmed.slice(0, MAX_FEEDBACK_CHARACTERS)}\n[Hook output was cut here]`
}

function addFeedback(effects: HookEffects, event: AgentHookEvent, message: string): void {
  const feedback = bounded(message)
  if (!feedback) return
  if (event === 'Stop' || event === 'SubagentStop') effects.continueWith.push(feedback)
  else effects.context.push(feedback)
}

/** Read the hook's answer into the effects. Returns changed tool input, if there is any. */
function applyAnswer(event: AgentHookEvent, spec: ShellHookSpec, output: { code: number; stdout: string; stderr: string }, effects: HookEffects): Record<string, unknown> | undefined {
  const { code, stdout, stderr } = output
  const refuses = event === 'PreToolUse' || event === 'UserPromptSubmit'
  if (code === 2) {
    const reason = bounded(stderr) || `Blocked by the hook: ${spec.command}`
    if (refuses) effects.denial ??= reason
    else addFeedback(effects, event, reason)
    return undefined
  }
  if (code !== 0) throw new ShellHookExecutionError(`hook '${spec.command}' exited ${code}: ${stderr.trim() || 'no output'}`, 'exit', code)
  const answer = parseAnswer(stdout)
  if (!answer) {
    if (TEXT_EVENTS.has(event)) addFeedback(effects, event, stdout)
    return undefined
  }
  const specific = record(answer.hookSpecificOutput), reason = text(answer.reason)
  const decision = text(specific.permissionDecision) || (answer.decision === 'block' ? 'deny' : '')
  if (answer.continue === false) effects.stop ??= text(answer.stopReason) || 'A hook ended this turn.'
  if (refuses) {
    const why = bounded(text(specific.permissionDecisionReason) || reason)
    if (decision === 'deny' || answer.continue === false) effects.denial ??= why || text(answer.stopReason) || `Blocked by the hook: ${spec.command}`
    // 'allow' is not used: a hook can make Xerxes stricter, never more permissive.
    else if (decision === 'ask') effects.ask ??= why || 'A hook asks for your approval.'
  } else if (decision === 'deny' && answer.continue !== false) addFeedback(effects, event, reason || `The hook reported a problem: ${spec.command}`)
  if (answer.continue !== false) addFeedback(effects, event, text(specific.additionalContext))
  return event === 'PreToolUse' && isRecord(specific.updatedInput) ? specific.updatedInput : undefined
}

/** A hook from a skill's `SKILL.md` waits until the chat uses the skill. */
export const agentHookActive = (spec: ShellHookSpec, payload: HookPayload): boolean => spec.whenSkill === undefined || skillInUse(text(payload.sessionId) || text(payload.session_id), spec.whenSkill)

export function agentHookCallback(event: AgentHookEvent, spec: ShellHookSpec, options: { readonly root: string; readonly execute: ShellHookExecutor; readonly timeoutMs: number }): HookCallback {
  const environment = { ...spec.environment, CLAUDE_PROJECT_DIR: options.root, XERXES_PROJECT_DIR: options.root }
  return async (payload: HookPayload) => {
    const effects = hookEffects(payload)
    if (!agentHookMatches(event, spec.matcher, payload) || !agentHookActive(spec, payload)) return undefined
    const name = text(payload.name), original = record(payload.arguments)
    const base = {
      session_id: text(payload.sessionId) || text(payload.session_id), cwd: text(payload.cwd) || options.root, hook_event_name: event,
      permission_mode: PERMISSION_MODES[text(payload.permissionMode)] ?? 'default',
      ...(payload.subagent === true && payload.agentId ? { agent_id: payload.agentId, agent_type: payload.agentId } : {}),
    }
    const run = (input: Record<string, unknown>) => options.execute(spec.command, JSON.stringify({ ...base, ...input }), spec.timeout_ms ?? options.timeoutMs, environment)
    if (spec.background) {
      void run(TOOL_EVENTS.has(event) ? { tool_name: agentToolNames(name)[1] ?? name, tool_input: original } : eventFields(event, payload)).catch(() => undefined)
      return undefined
    }
    if (!TOOL_EVENTS.has(event)) {
      const output = await run(eventFields(event, payload))
      if (effects) applyAnswer(event, spec, output, effects)
      return undefined
    }
    let changed: Record<string, unknown> | undefined
    try {
      for (const input of toolInputs(name, original, options.root)) {
        const output = await run({
          tool_name: agentToolNames(name)[1] ?? name, tool_input: input, tool_use_id: text(payload.toolCallId),
          ...(event === 'PostToolUse' ? { tool_response: toolResponse(name, payload, input) } : {}),
          ...(event === 'PostToolUseFailure' ? { error: text(payload.result), is_interrupt: false } : {}),
        })
        const updated = effects ? applyAnswer(event, spec, output, effects) : undefined
        if (updated) changed = updatedArguments(name, changed ?? original, input, updated)
        if (effects?.denial) return undefined
      }
    } catch (error) {
      // A check that did not finish has not allowed anything.
      if (event === 'PreToolUse' && effects) effects.denial ??= `A hook that checks this tool failed, so the tool did not run: ${error instanceof Error ? error.message : String(error)}`
      throw error
    }
    return changed
  }
}
