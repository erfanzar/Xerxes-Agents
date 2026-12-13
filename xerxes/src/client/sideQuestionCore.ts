// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Browser-pure `/btw` / `/side` ephemeral side-question state reducer & formatters (`types: []` safe). */

import { clip, compactObj, isPlainObject, str, trimStr } from './wireSchema.js'
import type { SideQuestionToolEvent, SideQuestionTurn } from './wireTypes.js'

export type { SideQuestionToolEvent, SideQuestionTurn }
export type SideQuestionSlashAction = { readonly kind: 'open' } | { readonly kind: 'ask'; readonly question: string; readonly model?: string }

const MAX_SIDE_QUESTION_TOOLS = 24
const TOOL_VERBS: Readonly<Record<string, string>> = {
  readfile: 'Read', read: 'Read', viewfile: 'Read', clientviewfile: 'Read',
  grep: 'Grep', ripgrep: 'Grep', grepsearch: 'Grep', search: 'Grep', searchfiles: 'Grep',
  glob: 'Find', findfiles: 'Find', findbyname: 'Find', find: 'Find',
  fileoutline: 'Outline', outline: 'Outline', viewfileoutline: 'Outline',
  listdir: 'List', ls: 'List', list: 'List', lsp: 'LSP',
  webfetch: 'Fetch', readurlcontent: 'Fetch', websearch: 'Search', searchweb: 'Search',
  managetask: 'Tasks', runcommand: 'Command', command: 'Command', execcommand: 'Command',
}

export function parseSideQuestionSlashCommand(input: string): SideQuestionSlashAction | null {
  const match = /^\/(?:btw|side)(?:\s+([\s\S]*))?$/i.exec(input.trim())
  if (!match) return null
  let rest = (match[1] ?? '').trim()
  if (!rest) return { kind: 'open' }
  let model: string | undefined
  const m = /^(?:--model|-m)\s+(\S+)(?:\s+([\s\S]*))?$/i.exec(rest)
  if (m) { model = trimStr(m[1]); rest = (m[2] ?? '').trim() }
  if (!rest) return { kind: 'open' }
  return model ? { kind: 'ask', question: rest, model } : { kind: 'ask', question: rest }
}

export function parseSideQuestionToolPayload(payload: Readonly<Record<string, unknown>>): SideQuestionToolEvent | null {
  const nested = isPlainObject(payload.tool) ? payload.tool : null
  const name = trimStr(nested?.name) ?? trimStr(payload.tool_name) ?? trimStr(payload.name)
  if (!name) return null
  const rawStatus = str(nested?.status) ?? str(payload.status) ?? 'running'
  return {
    name, status: rawStatus === 'done' || rawStatus === 'error' ? rawStatus : 'running',
    ...compactObj({ target: trimStr(nested?.target) ?? trimStr(payload.target) }),
  }
}

export function mergeSideQuestionTool(existing: readonly SideQuestionToolEvent[] | undefined, incoming: SideQuestionToolEvent): readonly SideQuestionToolEvent[] {
  const list = existing ? existing.slice() : [], incomingTarget = incoming.target ?? ''
  for (let i = list.length - 1; i >= 0; i -= 1) {
    const item = list[i]!
    if (item.name === incoming.name && (item.target ?? '') === incomingTarget && item.status === 'running') { list[i] = incoming; return list }
  }
  list.push(incoming)
  return list.length > MAX_SIDE_QUESTION_TOOLS ? list.slice(list.length - MAX_SIDE_QUESTION_TOOLS) : list
}

export function settleSideQuestionTools(tools: readonly SideQuestionToolEvent[] | undefined, terminal: 'done' | 'error' = 'done'): readonly SideQuestionToolEvent[] | undefined {
  if (!tools?.length) return tools
  let changed = false
  const next = tools.map(t => (t.status === 'running' ? ((changed = true), { ...t, status: terminal }) : t))
  return changed ? next : tools
}

export function formatSideQuestionToolLabel(tool: SideQuestionToolEvent): { readonly verb: string; readonly target?: string } {
  const tail = (tool.name.split(/[.:/]/).pop() ?? tool.name).trim()
  const lower = tail.toLowerCase().replace(/tool$/i, '').replace(/[_-]+/g, '')
  const clean = tail.replace(/Tool$/i, '').replace(/[_-]+/g, ' ').trim()
  const verb = TOOL_VERBS[lower] ?? (clean ? clean[0]!.toUpperCase() + clean.slice(1) : 'Tool')
  const rawTarget = tool.target?.trim() ?? ''
  if (!rawTarget) return { verb }
  const norm = (v: string) => v.toLowerCase().replace(/[\s_-]+/g, '')
  if (norm(rawTarget) === norm(tail) || norm(rawTarget) === norm(verb) || norm(rawTarget) === lower) return { verb }
  const display = (rawTarget.includes('/') || rawTarget.includes('\\')) && !/\s/.test(rawTarget)
    ? (rawTarget.replaceAll('\\', '/').split('/').filter(Boolean).at(-1) ?? rawTarget) : rawTarget
  return { verb, target: clip(display, 36) }
}

export function applyBtwEventPayload(
  turns: readonly SideQuestionTurn[],
  payload: Readonly<Record<string, unknown>>,
): { readonly turns: readonly SideQuestionTurn[]; readonly streaming: boolean; readonly error: string | null } | null {
  const requestId = trimStr(payload.request_id), kind = str(payload.kind)
  if (!requestId || (kind !== 'begin' && kind !== 'delta' && kind !== 'tool' && kind !== 'end' && kind !== 'error')) return null
  const question = typeof payload.question === 'string' ? payload.question : ''
  const delta = typeof payload.delta === 'string' ? payload.delta : ''
  const answer = typeof payload.answer === 'string' ? payload.answer : ''
  const model = typeof payload.model === 'string' ? payload.model : ''
  const errorText = typeof payload.error === 'string' ? payload.error : ''
  const toolEvent = kind === 'tool' ? parseSideQuestionToolPayload(payload) : null
  if (kind === 'tool' && !toolEvent) return null
  const idx = turns.findIndex(t => t.requestId === requestId), next = turns.slice()
  const base: SideQuestionTurn = idx >= 0 ? next[idx]! : { requestId, question: question || 'Side question', answer: '', model, status: 'streaming' }
  let updated: SideQuestionTurn
  if (kind === 'begin') updated = { ...base, ...(question ? { question } : {}), ...(model ? { model } : {}), status: 'streaming' }
  else if (kind === 'delta') updated = { ...base, answer: base.answer + delta, ...(model ? { model } : {}), status: 'streaming' }
  else if (kind === 'tool' && toolEvent) updated = { ...base, ...(question ? { question } : {}), ...(model ? { model } : {}), tools: mergeSideQuestionTool(base.tools, toolEvent), status: 'streaming' }
  else if (kind === 'end') updated = { ...base, question: question || base.question, answer: answer || base.answer, model: model || base.model, status: 'done', ...compactObj({ tools: settleSideQuestionTools(base.tools, 'done') }) }
  else updated = { ...base, question: question || base.question, model: model || base.model, status: 'error', error: errorText || 'Side question failed', ...compactObj({ tools: settleSideQuestionTools(base.tools, 'error') }) }
  if (idx >= 0) next[idx] = updated
  else next.push(updated)
  return { turns: next, streaming: next.some(t => t.status === 'streaming'), error: kind === 'error' ? (errorText || 'Side question failed') : null }
}
