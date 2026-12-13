// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { toolBaseName, toolFamily, type ToolFamily } from '../../client/taskTypes.js'
import { compactScalarArgs, formatDurationMs, humanToolName } from '../../client/toolFormat.js'
import { clip, isPlainObject } from '../../client/wireSchema.js'

export { formatDurationMs as formatDuration, humanToolName }
export type ToolRunState = 'working' | 'done' | 'error'
export type AgentTone = 'busy' | 'done' | 'problem' | 'calm'
export interface ToolDiff { readonly path: string; readonly before: string; readonly after: string }
export interface ToolView { readonly name: string; readonly summary: string; readonly state: ToolRunState; readonly args?: string | undefined; readonly output?: string | undefined; readonly diff?: ToolDiff | undefined; readonly durationMs?: number | undefined }

export const OUTPUT_PREVIEW_LINES = 20

const ICONS: Readonly<Record<ToolFamily, string>> = { command: '$', read: '≡', edit: '±', search: '⌕', web: '↗', wait: '…', agents: '⧉', plan: '☐', other: '•' }
const VERBS: Readonly<Partial<Record<ToolFamily, readonly [string, string]>>> = {
  command: ['Running', 'Ran'], read: ['Reading', 'Read'], edit: ['Editing', 'Edited'], search: ['Searching', 'Searched'],
  web: ['Fetching', 'Fetched'], wait: ['Waiting on agents', 'Waited on agents'], plan: ['Updating the plan', 'Updated the plan'],
}
const BASE_VERBS: Readonly<Record<string, readonly [string, string]>> = {
  check_command: ['Checking a command', 'Checked a command'], kill_command: ['Stopping a command', 'Stopped a command'],
  pty_open: ['Opening a terminal', 'Opened a terminal'], pty_write: ['Typing in a terminal', 'Typed in a terminal'],
  pty_close: ['Closing a terminal', 'Closed a terminal'], pty_list: ['Listing terminals', 'Listed terminals'],
}

export const toolIcon = (name: string): string => ICONS[toolFamily(name)]
export function toolVerb(name: string, state: ToolRunState): string {
  const v = BASE_VERBS[toolBaseName(name)] ?? VERBS[toolFamily(name)]
  return v === undefined ? humanToolName(name) : state === 'working' ? v[0] : v[1]
}

const firstLine = (text: string): string => (text.split('\n').find(l => l.trim() !== '') ?? '').trim()

export function argsObject(args: string | undefined): Readonly<Record<string, unknown>> | undefined {
  const text = args?.trim()
  if (!text?.startsWith('{')) return undefined
  try { const parsed: unknown = JSON.parse(text); return isPlainObject(parsed) ? parsed : undefined } catch { return undefined }
}

export function toolTarget(tool: ToolView): string {
  if (tool.diff?.path) return tool.diff.path
  const record = argsObject(tool.args)
  if (toolFamily(tool.name) === 'command' && record === undefined && tool.args?.trim()) return firstLine(tool.args)
  return tool.summary !== '' ? tool.summary : record === undefined ? '' : compactScalarArgs(record)
}

export function outputPreview(text: string, expanded: boolean, limit = OUTPUT_PREVIEW_LINES): { readonly text: string; readonly lines: number; readonly clipped: boolean } {
  const lines = text.split('\n')
  return expanded || lines.length <= limit ? { text, lines: lines.length, clipped: false } : { text: lines.slice(0, limit).join('\n'), lines: lines.length, clipped: true }
}

const RECOMMENDED = /\s*\(\s*recommended\s*\)\s*/i
export function optionLabel(option: string): { readonly label: string; readonly recommended: boolean } {
  if (!RECOMMENDED.test(option)) return { label: option, recommended: false }
  const label = option.replace(RECOMMENDED, ' ').replace(/\s+/g, ' ').trim()
  return { label: label === '' ? option : label, recommended: true }
}

const STATUS_GROUPS: readonly (readonly [readonly string[], AgentTone, string, boolean])[] = [
  [['running', 'working', 'streaming', 'starting'], 'busy', 'Running', true],
  [['queued', 'pending', 'waiting'], 'busy', 'Queued', true],
  [['completed', 'done', 'finished', 'succeeded'], 'done', 'Done', false],
  [['failed', 'error', 'errored'], 'problem', 'Failed', false],
  [['cancelled', 'canceled', 'stopped'], 'calm', 'Stopped', false],
  [['interrupted'], 'problem', 'Interrupted', false],
]
const STATUS_MAP = new Map(STATUS_GROUPS.flatMap(([keys, tone, label, active]) => keys.map(k => [k, { tone, label, active }] as const)))

export function agentStatus(status: string): { readonly tone: AgentTone; readonly label: string; readonly active: boolean } {
  const value = status.trim().toLowerCase()
  return STATUS_MAP.get(value) ?? { tone: 'calm', label: value === '' ? 'Unknown' : value.charAt(0).toUpperCase() + value.slice(1), active: false }
}

export function argsSummary(args: string | undefined): string {
  if (args === undefined) return ''
  const record = argsObject(args)
  return record !== undefined ? compactScalarArgs(record) : clip(firstLine(args), 120)
}
