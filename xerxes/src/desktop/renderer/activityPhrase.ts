// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Plain-language live and settled phrases for tool activity groups and approval headers. */

import { parseToolArgs } from '../../client/toolFormat.js'
import { commandGist } from './commandGist.js'
import type { Block, ToolItem } from './types.js'

type Family = 'command' | 'read' | 'edit' | 'search' | 'web' | 'workflow' | 'spawn' | 'message' | 'wait' | 'agents' | 'plan' | 'other'

const FAMILIES: ReadonlyArray<readonly [Family, RegExp]> = [
  ['command', /^(exec_?command|check_?command|bash|shell|run_?command|pty_\w+|read_?terminal_?output|kill_?command)$/],
  ['edit', /^(file_?edit|edit|write_?file|append_?file|notebook_?edit|multi_?edit|apply_?patch)$/],
  ['read', /^(read_?file|read|list_?dir|ls|view)$/],
  ['search', /^(grep|glob|search|find|lsp|tool_?search|search_?history)$/],
  ['web', /^(web_?scraper|web_?fetch|web_?search|google_?search|duck_?duck_?go_?search|api_?client|url_?analyzer|rss_?reader|browser\w*)$/],
  ['workflow', /^workflow$/],
  ['spawn', /^(agent|spawn_?agents|task_?create|handoff)$/],
  ['message', /^(send_?message)$/],
  ['wait', /^(await_?agents)$/],
  ['agents', /^(check_?agent_?messages|peek_?agent|task_?(get|list|output|stop|update)|reset_?agent)$/],
  ['plan', /^(todo_?write|plan|enter_?plan_?mode|exit_?plan_?mode)$/],
]

const normalizedToolName = (name: string): string => (name.split(/[.:]/).pop() ?? name).replace(/Tool$/, '').replace(/([a-z0-9])([A-Z])/g, '$1_$2').replace(/[\s-]+/g, '_').toLowerCase()

function familyOf(name: string): Family {
  const tail = normalizedToolName(name)
  for (const [f, re] of FAMILIES) if (re.test(tail)) return f
  return 'other'
}

const clip = (text: string, max = 56): string => { const f = text.replace(/\s+/g, ' ').trim(); return f.length > max ? `${f.slice(0, max - 1)}…` : f }
const basename = (p: string): string => p.replace(/[\\/]+$/, '').split(/[\\/]/).pop() || p

const ORB_BY_FAMILY: Partial<Record<Family, 'searching' | 'shaping' | 'connecting' | 'solving'>> = {
  read: 'searching', search: 'searching', web: 'searching', edit: 'shaping',
  workflow: 'connecting', spawn: 'connecting', message: 'connecting', wait: 'connecting', agents: 'connecting', plan: 'solving',
}
export const toolOrbState = (item: Pick<ToolItem, 'name' | 'verb'>): 'working' | 'searching' | 'shaping' | 'connecting' | 'solving' =>
  ORB_BY_FAMILY[familyOf(item.name || item.verb)] ?? 'working'

function readableArgOf(raw: string, keys: readonly string[]): string {
  const t = raw.trim()
  if (!t) return ''
  if (!t.startsWith('{') && !t.startsWith('[')) return t
  const parsed = parseToolArgs(t)
  for (const k of keys) { const v = parsed[k]; if (typeof v === 'string' && v.trim()) return v.trim() }
  for (const v of Object.values(parsed)) if (typeof v === 'string' && v.trim()) return v.trim()
  return ''
}

function commandLabelOf(item: Pick<ToolItem, 'arg'> & { readonly input?: string }): string {
  const parsed = item.input ? parseToolArgs(item.input) : {}
  const summary = typeof parsed.toolSummary === 'string' && parsed.toolSummary.trim() ? parsed.toolSummary.trim() : ''
  const rawCmd = (['CommandLine', 'command', 'cmd'].map(k => parsed[k]).find((v): v is string => typeof v === 'string' && Boolean(v.trim()))?.trim())
    || readableArgOf(item.arg, ['CommandLine', 'command', 'cmd', 'toolSummary'])
  const gist = rawCmd ? commandGist(rawCmd) : ''
  return Boolean(gist) && gist.split(/\s+/).every(tok => /^[A-Z_][A-Z0-9_]*=/.test(tok)) && summary ? summary : (gist || summary)
}

export function toolPhrase(item: Pick<ToolItem, 'name' | 'verb' | 'arg' | 'path'> & { readonly input?: string }): string {
  const cleanArg = readableArgOf(item.arg, ['file_path', 'path', 'Path', 'query', 'Query', 'pattern', 'Pattern', 'url', 'Prompt', 'prompt', 'toolSummary'])
  const target = item.path || cleanArg
  switch (familyOf(item.name || item.verb)) {
    case 'command': { const l = commandLabelOf(item); return l ? `Running ${clip(l)}` : 'Running a command' }
    case 'edit': return target ? `Editing ${basename(target)}` : 'Editing a file'
    case 'read': return target ? `Reading ${basename(target)}` : 'Reading files'
    case 'search': return cleanArg ? `Searching for ${clip(cleanArg, 40)}` : 'Searching the code'
    case 'web': return cleanArg ? `Looking up ${clip(cleanArg, 44)}` : 'Searching the web'
    case 'workflow': return 'Running a workflow'
    case 'spawn': return 'Spawning agents'
    case 'message': return cleanArg ? `Messaging ${clip(cleanArg, 32)}` : 'Messaging an agent'
    case 'wait': return 'Waiting on agents'
    case 'agents': return 'Checking on agents'
    case 'plan': return 'Updating the plan'
    default: { const l = (item.verb || item.name).replace(/[_-]+/g, ' ').trim(); return l ? `Using ${l}` : 'Working' }
  }
}

export function thinkingHeadingOf(text: string): string | undefined {
  let heading: string | undefined
  for (const m of text.matchAll(/^[ \t]*\*\*([^*\n]{3,80}?)\*\*[ \t]*$/gm)) heading = m[1]!.trim()
  return heading || undefined
}

export function liveActivityPhrase(blocks: readonly Block[]): string {
  const running = blocks.flatMap(b => (b.kind === 'tools' ? b.items : [])).findLast(i => i.state === 'working')
  if (running) return toolPhrase(running)
  const last = blocks.at(-1)
  if (last?.kind === 'thinking' && last.streaming) return thinkingHeadingOf(last.text) ?? 'Thinking'
  const working = blocks.reduce((n, b) => n + (b.kind === 'agents' ? b.members.filter(m => m.status === 'working' || m.status === 'running').length : 0), 0)
  return working > 0 ? `Waiting on ${working} agent${working === 1 ? '' : 's'}` : 'Thinking'
}

const PAST: Record<Family, (n: number) => string> = {
  command: n => `ran ${n} command${n === 1 ? '' : 's'}`,
  edit: n => `edited ${n} file${n === 1 ? '' : 's'}`,
  read: n => `read ${n} file${n === 1 ? '' : 's'}`,
  search: n => `ran ${n} search${n === 1 ? '' : 'es'}`,
  web: n => `made ${n} web lookup${n === 1 ? '' : 's'}`,
  workflow: n => (n === 1 ? 'ran a workflow' : `ran ${n} workflows`),
  spawn: n => (n === 1 ? 'started an agent' : `started ${n} agents`),
  message: n => `sent ${n} message${n === 1 ? '' : 's'}`,
  wait: () => 'waited on agents', agents: () => 'checked on agents', plan: () => 'updated the plan',
  other: n => `used ${n} other tool${n === 1 ? '' : 's'}`,
}

export function activitySummary(blocks: readonly Block[]): string {
  const tools = blocks.flatMap(b => (b.kind === 'tools' ? b.items : [])).map((item, i) => ({ item, key: String(i) }))
  if (tools.length === 0) {
    const spawned = blocks.reduce((n, b) => n + (b.kind === 'agents' ? b.members.length : 0), 0)
    if (spawned > 0) return spawned === 1 ? 'Started an agent' : `Started ${spawned} agents`
    if (blocks.some(b => b.kind === 'thinking')) return 'Thought it through'
    return blocks.some(b => b.kind === 'notice' && b.error) ? 'Runtime error' : 'Runtime notice'
  }
  const counts = new Map<Family, Set<string>>(), calls = new Map<Family, number>()
  let spawnedByCalls = 0
  for (const { item, key } of tools) {
    const family = familyOf(item.name || item.verb)
    if (family === 'spawn') spawnedByCalls += Number(/^(\d+) agents?\b/.exec(item.arg)?.[1] ?? 1)
    calls.set(family, (calls.get(family) ?? 0) + 1)
    const bucket = counts.get(family) ?? new Set<string>()
    bucket.add(family === 'edit' || family === 'read' ? (item.path || item.arg || key) : key)
    counts.set(family, bucket)
  }
  const members = blocks.reduce((n, b) => n + (b.kind === 'agents' ? b.members.length : 0), 0)
  const ranked = [...counts.entries()]
    .map(([f, ids]) => [f, f === 'spawn' ? Math.max(ids.size, members, spawnedByCalls) : ids.size] as const)
    .sort((a, b) => (a[0] === 'other' ? 1 : b[0] === 'other' ? -1 : b[1] - a[1]))
  const shown = ranked.slice(0, 3).map(([f, c]) => {
    const made = calls.get(f) ?? c
    return PAST[f](c) + ((f === 'read' || f === 'edit') && made >= 10 && made >= c * 5 ? ` ${made.toLocaleString('en-US')} times` : '')
  })
  const rest = ranked.slice(3).reduce((n, [, c]) => n + c, 0)
  if (rest > 0) shown.push(`${rest} more`)
  const sentence = shown.length > 1 ? `${shown.slice(0, -1).join(', ')} and ${shown.at(-1)}` : shown[0]!
  return sentence[0]!.toUpperCase() + sentence.slice(1)
}

const APPROVAL_TITLES: Partial<Record<Family, string>> = {
  command: 'Run this command?', edit: 'Change this file?', read: 'Read this file?', search: 'Search the workspace?',
  web: 'Reach the network?', workflow: 'Run a workflow?', spawn: 'Start agents?', message: 'Send this message?', plan: 'Update the plan?',
}

export function approvalTitle(name: string): string {
  if (/^tool_?search$/.test(normalizedToolName(name))) return 'Look up available tools?'
  const fixed = APPROVAL_TITLES[familyOf(name)]
  if (fixed) return fixed
  const label = (name.split(/[.:]/).pop() ?? name).replace(/Tool$/, '').replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/[_-]+/g, ' ').trim().toLowerCase()
  return label ? `Allow ${label}?` : 'Allow this action?'
}
