// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { str } from './wireSchema.js'

export type TaskStatus = 'idle' | 'working' | 'needs_you' | 'failed' | 'unknown'
export type TaskActivity = { readonly kind: 'none' } | { readonly kind: 'thinking' } | { readonly kind: 'tool'; readonly name: string } | { readonly kind: 'agents'; readonly waiting: number }
export type ToolFamily = 'command' | 'read' | 'edit' | 'search' | 'web' | 'wait' | 'agents' | 'plan' | 'other'
export type ToolOrbState = 'working' | 'searching' | 'shaping' | 'connecting' | 'solving'
export interface TodoItem { readonly content: string; readonly status: 'pending' | 'in_progress' | 'completed' }
export interface AgentRow { readonly id: string; readonly name: string; readonly title: string; readonly status: string; readonly model?: string; readonly startedAt?: string; readonly updatedAt?: string; readonly toolCalls?: number; readonly summary?: string; readonly error?: string }
export interface AgentStep { readonly kind: 'text' | 'thinking' | 'tool' | 'notice'; readonly text?: string; readonly name?: string; readonly args?: string; readonly output?: string; readonly state?: 'working' | 'done' | 'error' }

export const NO_ACTIVITY: TaskActivity = Object.freeze({ kind: 'none' as const })
const THINKING: TaskActivity = Object.freeze({ kind: 'thinking' as const })

const WORKING_STATES = new Set(['working', 'running', 'busy', 'streaming'])
const WAITING_STATES = new Set(['waiting', 'waiting_permission', 'waiting_question'])
export function taskStatusOf(value: unknown): TaskStatus {
  if (value === 'idle' || value === 'failed' || value === 'needs_you' || value === 'unknown') return value
  if (typeof value === 'string' && WORKING_STATES.has(value)) return 'working'
  if (typeof value === 'string' && WAITING_STATES.has(value)) return 'needs_you'
  return 'unknown'
}

const FAMILIES: ReadonlyArray<readonly [ToolFamily, RegExp]> = [
  ['command', /^(exec_?command|check_?command|bash|shell|run_?command|pty_\w+|kill_?command)$/],
  ['edit', /^(file_?edit|edit|write_?file|append_?file|notebook_?edit|multi_?edit|apply_?patch)$/],
  ['read', /^(read_?file|read|list_?dir|ls|view)$/],
  ['search', /^(grep|glob|search|find|lsp|tool_?search|search_?history)$/],
  ['web', /^(web_?scraper|web_?fetch|web_?search|google_?search|duck_?duck_?go_?search|api_?client|url_?analyzer|rss_?reader|browser\w*)$/],
  ['wait', /^(await_?agents)$/],
  ['agents', /^(agent|spawn_?agents|workflow|task_?create|handoff|send_?message|check_?agent_?messages|peek_?agent|task_?(get|list|output|stop|update)|reset_?agent)$/],
  ['plan', /^(todo_?write|plan|enter_?plan_?mode|exit_?plan_?mode)$/],
]

export const toolBaseName = (name: string): string =>
  (name.split(/[.:]/).pop() ?? name).replace(/Tool$/, '').replace(/([a-z0-9])([A-Z])/g, '$1_$2').replace(/[\s-]+/g, '_').toLowerCase()

export function toolFamily(name: string): ToolFamily {
  const tail = toolBaseName(name)
  for (const [family, pattern] of FAMILIES) if (pattern.test(tail)) return family
  return 'other'
}

const ORB_BY_FAMILY: Readonly<Record<ToolFamily, ToolOrbState>> = {
  read: 'searching', search: 'searching', web: 'searching', edit: 'shaping', wait: 'connecting', agents: 'connecting', plan: 'solving', command: 'working', other: 'working',
}
const PHRASE_BY_FAMILY: Readonly<Partial<Record<ToolFamily, string>>> = {
  command: 'Running a command', edit: 'Editing files', read: 'Reading files', search: 'Searching the code',
  web: 'Searching the web', wait: 'Waiting on agents', agents: 'Working with agents', plan: 'Updating the plan',
}

export const toolOrbState = (name: string): ToolOrbState => ORB_BY_FAMILY[toolFamily(name)]

export function toolPhrase(name: string): string {
  const fixed = PHRASE_BY_FAMILY[toolFamily(name)]
  if (fixed) return fixed
  const tail = (name.split(/[.:]/).pop() ?? name).replace(/Tool$/, '').replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/[_-]+/g, ' ').trim().toLowerCase()
  return tail ? `Using ${tail}` : 'Working'
}

export function activityAfter(type: string, payload: Readonly<Record<string, unknown>>, current: TaskActivity, activeAgents = 0): TaskActivity {
  if (type === 'think_part') return current.kind === 'thinking' ? current : THINKING
  if (type === 'tool_call') {
    const name = str(payload.name) ?? 'tool'
    return toolFamily(name) === 'wait' ? { kind: 'agents', waiting: activeAgents } : { kind: 'tool', name }
  }
  if (type === 'tool_result' || type === 'text_part' || type === 'turn_begin' || type === 'turn_end' || type === 'turn_error' || type === 'error') {
    return current.kind === 'none' ? current : NO_ACTIVITY
  }
  return current
}
