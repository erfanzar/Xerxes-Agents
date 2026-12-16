// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import {
  isSwarmSidecarHref, mergeSwarmMessages, parseSwarmActivity as parseSwarmMemberActivity,
  parseSwarmMember as parseClientSwarmMember, summarizeSwarmMembers as swarmMemberCounts,
  SWARM_MESSAGE_MEMORY_CAP,
} from '../../client/swarmCore.js'
import { arr, compactObj, isPlainObject, mapFiltered, num, oneOfOrUndefined, str, trimStr } from '../../client/wireSchema.js'
import type {
  SwarmBoardMessage, SwarmChannelSnapshot, SwarmEventPayload, SwarmMemberActivitySnapshot,
  SwarmMemberCounts, SwarmMemberRole, SwarmMemberSnapshot, SwarmMemberState,
  SwarmOverviewSnapshot, SwarmStatusSnapshot, SwarmWorkerToolActivity, SwarmWorkspaceMode,
} from '../../client/wireTypes.js'

export const IMMORTALS_BOARD_ACTION = '[Open the Immortals UI](sidecar://immortals/board/?auto_open=false)'

export {
  isSwarmSidecarHref, mergeSwarmMessages, parseSwarmMemberActivity, swarmMemberCounts, SWARM_MESSAGE_MEMORY_CAP,
}
export type {
  SwarmBoardMessage, SwarmChannelSnapshot, SwarmEventPayload, SwarmMemberActivitySnapshot,
  SwarmMemberCounts, SwarmMemberRole, SwarmMemberSnapshot, SwarmMemberState,
  SwarmOverviewSnapshot, SwarmStatusSnapshot, SwarmWorkerToolActivity, SwarmWorkspaceMode,
}

export interface SwarmInspectMessage {
  readonly index: number; readonly role: 'user' | 'assistant' | 'tool'; readonly text: string
  readonly tool_name?: string
  readonly tool_calls?: ReadonlyArray<{ readonly id: string; readonly name: string; readonly args_preview: string }>
}
export interface SwarmMemberInspectResult {
  readonly session_id: string; readonly member: SwarmMemberSnapshot; readonly conversation_id: string
  readonly activity: SwarmMemberActivitySnapshot; readonly messages: readonly SwarmInspectMessage[]; readonly total_messages: number
}
export interface SwarmBoardSnapshot { readonly head: number; readonly messages: readonly SwarmBoardMessage[] }
export type SwarmTextToken =
  | { readonly kind: 'text'; readonly raw: string }
  | { readonly kind: 'code'; readonly raw: string; readonly code: string }
  | { readonly kind: 'bold' | 'italic' | 'strike'; readonly raw: string; readonly text: string }
  | { readonly kind: 'done' | 'stall' | 'broadcast'; readonly raw: string }
  | { readonly kind: 'channel_mention'; readonly raw: string; readonly channel: string }
  | { readonly kind: 'mention'; readonly raw: string; readonly name: string }
  | { readonly kind: 'seq_ref'; readonly raw: string; readonly seq: number }
export type SwarmMessageBlock =
  | { readonly kind: 'heading'; readonly level: 1 | 2 | 3 | 4 | 5 | 6; readonly text: string }
  | { readonly kind: 'paragraph' | 'quote'; readonly text: string }
  | { readonly kind: 'list'; readonly items: readonly string[] }
  | { readonly kind: 'ordered_list'; readonly start: number; readonly items: readonly string[] }
  | { readonly kind: 'code'; readonly language: string; readonly code: string }
  | { readonly kind: 'hr' }
  | { readonly kind: 'table'; readonly headers: readonly string[]; readonly rows: readonly (readonly string[])[] }
export type SwarmMemberFilter = 'all' | 'active' | 'waiting' | 'retired'
export interface SwarmMessagePreview {
  readonly foldable: boolean; readonly preview: string; readonly totalLines: number; readonly displayLines: number; readonly totalChars: number
}
export type SwarmSlashAction =
  | { readonly kind: 'open_board' }
  | { readonly kind: 'kill'; readonly target: string }
  | { readonly kind: 'daemon_slash'; readonly command: string }
  | { readonly kind: 'activate_task'; readonly task: string }
export interface SwarmMentionCandidate { readonly name: string; readonly role: SwarmMemberRole | 'broadcast'; readonly detail: string }

export const SWARM_MESSAGE_FOLD_LINES = 6
export const SWARM_MESSAGE_FOLD_CHARS = 420
export const SWARM_MESSAGE_PREVIEW_LINES = 5
export const SWARM_MESSAGE_PREVIEW_CHARS = 380

const STATES = new Set<string>(['waiting', 'working', 'stopped', 'killed'])
const intNonNeg = (v: unknown): number => Math.max(0, Math.trunc(num(v) ?? 0))
const strList = (v: unknown): readonly string[] => arr(v).filter((e): e is string => typeof e === 'string' && e.length > 0)

export function parseSwarmOverview(value: unknown): SwarmOverviewSnapshot | null {
  if (!isPlainObject(value)) return null
  const markdown = str(value.markdown) ?? '', summary = str(value.summary) ?? ''
  if (!markdown && !summary) return null
  return { markdown, ...compactObj({ summary: summary || undefined, updated_at: str(value.updated_at) || undefined, author: str(value.author) || undefined }) }
}

export function parseSwarmChannel(value: unknown): SwarmChannelSnapshot | null {
  if (!isPlainObject(value)) return null
  const name = trimStr(value.name)
  if (!name) return null
  return { name, topic: str(value.topic) ?? '', created_by: str(value.created_by) || 'coordinator', archived: value.archived === true, subscriber_count: intNonNeg(value.subscriber_count) }
}

export function parseSwarmMember(value: unknown): SwarmMemberSnapshot | null {
  const m = parseClientSwarmMember(value)
  if (!m) return null
  const v = value as Record<string, unknown>
  // Older runtimes resend the previous turn's failure until a retry finishes.
  const { error, ...member } = m
  return {
    ...member,
    model_display_name: str(v.model_display_name) || m.model,
    channels: m.channels.length > 0 ? m.channels : ['main'],
    killed: m.state === 'killed',
    last_read_seq: intNonNeg(v.last_read_seq),
    ...compactObj({
      parked_since: num(v.parked_since) !== undefined ? intNonNeg(v.parked_since) : undefined,
      last_post_seq: num(v.last_post_seq) !== undefined ? intNonNeg(v.last_post_seq) : undefined,
      current_activity: str(v.current_activity) || undefined,
      last_post_time: str(v.last_post_time) || undefined,
      error: m.state === 'working' ? undefined : error,
    }),
  }
}

export function parseSwarmStatus(value: unknown): SwarmStatusSnapshot | null {
  if (!isPlainObject(value) || value.ok === false || value.kind === 'error') return null
  if (typeof value.active !== 'boolean' && !Array.isArray(value.members) && typeof value.head !== 'number') return null
  const members = mapFiltered(value.members, i => parseSwarmMember(i) ?? undefined)
  const channels = mapFiltered(value.channels, i => parseSwarmChannel(i) ?? undefined)
  return {
    active: typeof value.active === 'boolean' ? value.active : members.some(m => m.role !== 'coordinator'),
    session_id: str(value.session_id) ?? '',
    title: str(value.title) ?? '',
    board: 'local',
    open_board: str(value.open_board) || IMMORTALS_BOARD_ACTION,
    head: intNonNeg(value.head),
    overview: parseSwarmOverview(value.overview),
    channels,
    members,
  }
}

export function parseSwarmMessage(value: unknown): SwarmBoardMessage | null {
  if (!isPlainObject(value)) return null
  const seq = num(value.seq), agent = trimStr(value.agent)
  if (seq === undefined || seq < 1 || !agent) return null
  return {
    seq: Math.trunc(seq), agent, channel: trimStr(value.channel) || 'main', text: str(value.text) ?? '',
    mentions: strList(value.mentions), channel_mentions: strList(value.channel_mentions),
    broadcast: value.broadcast === true, time: str(value.time) ?? '',
  }
}

export function parseSwarmBoard(value: unknown): SwarmBoardSnapshot | null {
  if (!isPlainObject(value) || value.ok === false || value.kind === 'error') return null
  if (!Array.isArray(value.messages) && typeof value.head !== 'number') return null
  const messages = mapFiltered(value.messages, i => parseSwarmMessage(i) ?? undefined)
  const maxSeq = messages.reduce((m, r) => Math.max(m, r.seq), 0)
  return { head: Math.max(maxSeq, Math.trunc(num(value.head) ?? 0)), messages: mergeSwarmMessages([], messages) }
}

export function parseSwarmMemberInspect(value: unknown): SwarmMemberInspectResult | null {
  if (!isPlainObject(value) || value.ok === false || value.kind === 'error') return null
  const member = parseSwarmMember(value.member)
  if (!member) return null
  const activity = parseSwarmMemberActivity(value.activity) ?? { phase: 'idle', active_tools: [], recent_tools: [] }
  const messages = mapFiltered<SwarmInspectMessage>(value.messages, (raw, idx) => {
    if (!isPlainObject(raw)) return undefined
    const role = raw.role
    if (role !== 'user' && role !== 'assistant' && role !== 'tool') return undefined
    const toolCalls = Array.isArray(raw.tool_calls)
      ? mapFiltered(raw.tool_calls, c => isPlainObject(c) && str(c.name) ? { id: str(c.id) || str(c.name)!, name: str(c.name)!, args_preview: str(c.args_preview) ?? '' } : undefined)
      : undefined
    return {
      index: Math.max(0, Math.trunc(num(raw.index) ?? idx)), role, text: str(raw.text) ?? '',
      ...compactObj({ tool_name: str(raw.tool_name) || undefined, tool_calls: toolCalls?.length ? toolCalls : undefined }),
    }
  })
  const sid = str(value.session_id) ?? ''
  return {
    session_id: sid, member, conversation_id: str(value.conversation_id) || `${sid}:swarm:${member.name}`,
    activity, messages, total_messages: Math.max(messages.length, Math.trunc(num(value.total_messages) ?? messages.length)),
  }
}

export function parseSwarmEvent(value: unknown): SwarmEventPayload | null {
  if (!isPlainObject(value)) return null
  const status = parseSwarmStatus(value.status) ?? undefined
  const message = parseSwarmMessage(value.message) ?? undefined
  const member = parseSwarmMember(value.member) ?? undefined
  const activity = parseSwarmMemberActivity(value.activity) ?? undefined
  return {
    session_id: str(value.session_id) || status?.session_id || '',
    kind: str(value.kind) || 'updated',
    head: Math.max(0, Math.trunc(num(value.head) ?? status?.head ?? message?.seq ?? 0)),
    ...compactObj({
      status, message, member, activity,
      member_name: trimStr(value.member_name) || trimStr(value.name) || member?.name,
      member_state: oneOfOrUndefined<SwarmMemberState>(value.member_state, STATES),
      current_activity: (str(value.current_activity) || activity?.summary) || undefined,
    }),
  }
}

export function applySwarmStatusDelta(current: SwarmStatusSnapshot, event: SwarmEventPayload): SwarmStatusSnapshot {
  const nextHead = Math.max(current.head, event.head)
  const targetName = event.member?.name ?? event.member_name
  let members = current.members, changed = false
  if (event.member) {
    const idx = current.members.findIndex(m => m.name === event.member!.name)
    if (idx >= 0) {
      const p = current.members[idx]!, n = event.member
      if (p.state !== n.state || p.killed !== n.killed || p.current_activity !== n.current_activity
        || p.last_read_seq !== n.last_read_seq || p.last_post_seq !== n.last_post_seq || p.model !== n.model || p.error !== n.error) {
        const copy = current.members.slice(); copy[idx] = n; members = copy; changed = true
      }
    } else { members = [...current.members, event.member]; changed = true }
  } else if (targetName && (event.current_activity !== undefined || event.member_state !== undefined)) {
    const idx = current.members.findIndex(m => m.name === targetName)
    if (idx >= 0) {
      const p = current.members[idx]!, nextActivity = event.current_activity ?? p.current_activity, nextState = event.member_state ?? p.state
      if (p.current_activity !== nextActivity || p.state !== nextState) {
        const copy = current.members.slice()
        const { error, ...member } = p
        copy[idx] = { ...member, state: nextState, killed: nextState === 'killed',
          ...(nextState !== 'working' && error ? { error } : {}),
          ...(nextActivity ? { current_activity: nextActivity } : {}) }
        members = copy; changed = true
      }
    }
  }
  return !changed && nextHead === current.head ? current : { ...current, head: nextHead, members }
}

export function swarmChannelsOf(status: SwarmStatusSnapshot | null | undefined, messages: readonly SwarmBoardMessage[] = []): readonly SwarmChannelSnapshot[] {
  const byName = new Map<string, SwarmChannelSnapshot>([[
    'main',
    { name: 'main', topic: 'Shared Immortals board', created_by: 'coordinator', archived: false, subscriber_count: status ? status.members.filter(m => !m.killed).length : 0 },
  ]])
  for (const ch of status?.channels ?? []) byName.set(ch.name, ch)
  for (const msg of messages) {
    if (!byName.has(msg.channel)) byName.set(msg.channel, { name: msg.channel, topic: '', created_by: 'coordinator', archived: false, subscriber_count: 0 })
  }
  const main = byName.get('main')!
  return [main, ...[...byName.values()].filter(c => c.name !== 'main').sort((a, b) => Number(a.archived) - Number(b.archived) || a.name.localeCompare(b.name))]
}

const statePriority = (m: SwarmMemberSnapshot): number => (m.killed || m.state === 'killed' ? 3 : m.state === 'working' ? 0 : m.state === 'waiting' ? 1 : 2)
const rolePriority = (r: SwarmMemberRole): number => (r === 'coordinator' ? 0 : r === 'worker' ? 1 : r === 'narrator' ? 2 : 3)

export function sortSwarmMembers(members: readonly SwarmMemberSnapshot[]): readonly SwarmMemberSnapshot[] {
  const cmp = (a: SwarmMemberSnapshot, b: SwarmMemberSnapshot): number =>
    (a.role === 'coordinator' ? -1 : 0) - (b.role === 'coordinator' ? -1 : 0)
    || Number(a.killed || a.state === 'killed') - Number(b.killed || b.state === 'killed')
    || statePriority(a) - statePriority(b) || rolePriority(a.role) - rolePriority(b.role) || a.name.localeCompare(b.name)
  const byName = new Map(members.map(m => [m.name, m] as const))
  const childrenOf = new Map<string, SwarmMemberSnapshot[]>(), roots: SwarmMemberSnapshot[] = []
  for (const m of members) {
    const p = m.added_by ? byName.get(m.added_by) : undefined
    if (p && m.added_by !== 'coordinator' && m.added_by !== m.name && Boolean(m.killed || m.state === 'killed') === Boolean(p.killed || p.state === 'killed')) {
      const list = childrenOf.get(p.name) ?? []; list.push(m); childrenOf.set(p.name, list)
    } else roots.push(m)
  }
  roots.sort(cmp); for (const l of childrenOf.values()) l.sort(cmp)
  const out: SwarmMemberSnapshot[] = [], visited = new Set<string>()
  const visit = (m: SwarmMemberSnapshot): void => {
    if (visited.has(m.name)) return
    visited.add(m.name); out.push(m)
    for (const c of childrenOf.get(m.name) ?? []) visit(c)
  }
  for (const r of roots) visit(r)
  for (const m of [...members].sort(cmp)) visit(m)
  return out
}

const TOKEN_BOUNDARY_BEFORE = /[\s([{"',;:<>]/, UNDERSCORE_BEFORE = /[\s([{"']/, UNDERSCORE_AFTER = /[\s)\]}"'.,;:!?]/
const SWARM_BASE_PARTS = ['(`[^`\\n]+`)', '(\\[(?:done|stall)\\])', '(@#[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}\\b)', '(@all\\b)', '(@[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}\\b)', '(#[1-9]\\d*\\b)'] as const
const tokenPatternCache = new Map<string, RegExp>()

function swarmTokenPattern(bold: boolean, italic: boolean, strike: boolean): RegExp {
  const key = `${bold ? 1 : 0}${italic ? 1 : 0}${strike ? 1 : 0}`
  let re = tokenPatternCache.get(key)
  if (!re) {
    const parts: string[] = [SWARM_BASE_PARTS[0]]
    if (bold) parts.push('(\\*\\*[^\\s*\\n](?:[^\\n]*?[^\\s*\\n])?\\*\\*)')
    if (strike) parts.push('(~~[^\\s~\\n](?:[^\\n]*?[^\\s~\\n])?~~)')
    if (italic) parts.push('(\\*[^\\s*\\n](?:[^*\\n]*?[^\\s*\\n])?\\*)', '(_[^\\s_\\n](?:[^_\\n]*?[^\\s_\\n])?_)')
    parts.push(...SWARM_BASE_PARTS.slice(1))
    re = new RegExp(parts.join('|'), 'gi')
    tokenPatternCache.set(key, re)
  }
  return re
}

export function tokenizeSwarmMessage(
  input: string,
  options: { readonly allowBold?: boolean; readonly allowItalic?: boolean; readonly allowStrike?: boolean } = {},
): readonly SwarmTextToken[] {
  if (!input) return []
  const allowBold = options.allowBold !== false, allowItalic = options.allowItalic !== false, allowStrike = options.allowStrike !== false
  const tokens: SwarmTextToken[] = []
  let cursor = 0
  const pushText = (chunk: string): void => {
    if (!chunk) return
    const prev = tokens.at(-1)
    if (prev?.kind === 'text') tokens[tokens.length - 1] = { kind: 'text', raw: prev.raw + chunk }
    else tokens.push({ kind: 'text', raw: chunk })
  }
  const emit = (start: number, raw: string, tok: SwarmTextToken): void => {
    if (start > cursor) pushText(input.slice(cursor, start))
    tokens.push(tok); cursor = start + raw.length
  }
  for (const match of input.matchAll(swarmTokenPattern(allowBold, allowItalic, allowStrike))) {
    const start = match.index ?? 0, raw = match[0]
    const prev = start > 0 ? input[start - 1]! : '', after = start + raw.length < input.length ? input[start + raw.length]! : ''
    if (raw.startsWith('`') && raw.endsWith('`') && raw.length >= 2) { emit(start, raw, { kind: 'code', raw, code: raw.slice(1, -1) }); continue }
    if (allowBold && raw.startsWith('**') && raw.endsWith('**') && raw.length >= 5) {
      if ((start > 0 && /[a-zA-Z0-9*]/.test(prev)) || after === '*') continue
      emit(start, raw, { kind: 'bold', raw, text: raw.slice(2, -2) }); continue
    }
    if (allowStrike && raw.startsWith('~~') && raw.endsWith('~~') && raw.length >= 5) {
      if (start > 0 && /[a-zA-Z0-9~]/.test(prev)) continue
      emit(start, raw, { kind: 'strike', raw, text: raw.slice(2, -2) }); continue
    }
    if (allowItalic && raw.startsWith('*') && raw.endsWith('*') && !raw.startsWith('**') && raw.length >= 3) {
      if ((start > 0 && /[a-zA-Z0-9*]/.test(prev)) || /[a-zA-Z0-9*]/.test(after)) continue
      emit(start, raw, { kind: 'italic', raw, text: raw.slice(1, -1) }); continue
    }
    if (allowItalic && raw.startsWith('_') && raw.endsWith('_') && !raw.startsWith('__') && raw.length >= 3) {
      if ((start > 0 && !UNDERSCORE_BEFORE.test(prev)) || (after && !UNDERSCORE_AFTER.test(after))) continue
      emit(start, raw, { kind: 'italic', raw, text: raw.slice(1, -1) }); continue
    }
    if (!raw.startsWith('[') && start > 0 && !TOKEN_BOUNDARY_BEFORE.test(prev)) continue
    const lower = raw.toLowerCase()
    if (lower === '[done]') emit(start, raw, { kind: 'done', raw })
    else if (lower === '[stall]') emit(start, raw, { kind: 'stall', raw })
    else if (raw.startsWith('@#')) emit(start, raw, { kind: 'channel_mention', raw, channel: raw.slice(2) })
    else if (lower === '@all') emit(start, raw, { kind: 'broadcast', raw })
    else if (raw.startsWith('@')) emit(start, raw, { kind: 'mention', raw, name: raw.slice(1) })
    else if (raw.startsWith('#')) {
      const seq = Number.parseInt(raw.slice(1), 10)
      if (Number.isSafeInteger(seq) && seq >= 1) emit(start, raw, { kind: 'seq_ref', raw, seq })
      else { if (start > cursor) pushText(input.slice(cursor, start)); pushText(raw); cursor = start + raw.length }
    }
  }
  if (cursor < input.length) pushText(input.slice(cursor))
  return tokens
}

const HEADING_RE = /^\s*(#{1,6})\s+(.+?)\s*#*\s*$/, FENCE_RE = /^\s*(`{3,}|~{3,})([^\s`~]*)\s*$/
const HR_RE = /^\s*(?:---+|\*\*\*+|___+)\s*$/, QUOTE_RE = /^\s*>\s?(.*)$/, BULLET_RE = /^\s*[-*•]\s+(.*)$/
const ORDERED_RE = /^\s*(\d+)[.)]\s+(.*)$/, TABLE_SEP_RE = /^\s*\|?\s*:?-{3,}:?(?:\s*\|\s*:?-{3,}:?)+\s*\|?\s*$/
const splitTableRow = (line: string): string[] => line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(c => c.trim())

export function parseSwarmMessageBlocks(input: string): readonly SwarmMessageBlock[] {
  if (!input) return []
  const lines = input.split(/\r?\n/), blocks: SwarmMessageBlock[] = []
  let para: string[] = [], list: string[] = [], ord: string[] = [], ordStart = 1, quote: string[] = []
  let fence: { char: string; length: number; language: string; lines: string[] } | null = null
  const flush = (keep?: 'para' | 'list' | 'ord' | 'quote'): void => {
    if (keep !== 'para' && para.length) { blocks.push({ kind: 'paragraph', text: para.join('\n') }); para = [] }
    if (keep !== 'list' && list.length) { blocks.push({ kind: 'list', items: list }); list = [] }
    if (keep !== 'ord' && ord.length) { blocks.push({ kind: 'ordered_list', start: ordStart, items: ord }); ord = []; ordStart = 1 }
    if (keep !== 'quote' && quote.length) { blocks.push({ kind: 'quote', text: quote.join('\n') }); quote = [] }
  }
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i] ?? ''
    if (fence) {
      if (new RegExp(`^\\s*${fence.char}{${fence.length},}\\s*$`).test(line)) {
        blocks.push({ kind: 'code', language: fence.language, code: fence.lines.join('\n') }); fence = null
      } else fence.lines.push(line)
      continue
    }
    const fOpen = FENCE_RE.exec(line)
    if (fOpen) { flush(); const mk = fOpen[1]!; fence = { char: mk[0]!, length: mk.length, language: (fOpen[2] ?? '').trim(), lines: [] }; continue }
    if (!line.trim()) { flush(); continue }
    const hm = HEADING_RE.exec(line)
    if (hm) { flush(); blocks.push({ kind: 'heading', level: Math.min(6, Math.max(1, hm[1]!.length)) as 1 | 2 | 3 | 4 | 5 | 6, text: hm[2]!.trim() }); continue }
    if (HR_RE.test(line)) { flush(); blocks.push({ kind: 'hr' }); continue }
    if (line.includes('|') && i + 1 < lines.length && TABLE_SEP_RE.test(lines[i + 1] ?? '')) {
      flush()
      const headers = splitTableRow(line), rows: string[][] = []
      let j = i + 2
      for (; j < lines.length && (lines[j] ?? '').trim() && (lines[j] ?? '').includes('|'); j += 1) rows.push(splitTableRow(lines[j]!))
      blocks.push({ kind: 'table', headers, rows }); i = j - 1; continue
    }
    const qm = QUOTE_RE.exec(line)
    if (qm) { flush('quote'); quote.push(qm[1] ?? ''); continue }
    const bm = BULLET_RE.exec(line)
    if (bm) { flush('list'); list.push(bm[1] ?? ''); continue }
    const om = ORDERED_RE.exec(line)
    if (om) { flush('ord'); if (!ord.length) ordStart = Number.parseInt(om[1]!, 10) || 1; ord.push(om[2] ?? ''); continue }
    flush('para'); para.push(line)
  }
  if (fence) blocks.push({ kind: 'code', language: fence.language, code: fence.lines.join('\n') })
  flush()
  return blocks
}

export function formatSwarmShortTime(raw: string): string {
  const t = raw.trim()
  if (!t) return ''
  return /(?:^|[\sT])(\d{2}:\d{2})(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?$/i.exec(t)?.[1] ?? /T(\d{2}:\d{2})/i.exec(t)?.[1] ?? t
}

function sanitizeTruncatedPreview(snippet: string): string {
  const lines = snippet.split('\n'), lastIdx = lines.length - 1
  let last = lines[lastIdx] ?? ''
  if (((last.match(/`/g) ?? []).length % 2) === 1) { const c = last.lastIndexOf('`'); if (c >= 0) last = last.slice(0, c).trimEnd() }
  if (((last.match(/\*\*/g) ?? []).length % 2) === 1) { const c = last.lastIndexOf('**'); if (c >= 0) last = last.slice(0, c).trimEnd() }
  lines[lastIdx] = last
  return lines.join('\n').trimEnd()
}

export function previewSwarmMessage(text: string): SwarmMessagePreview {
  const norm = text.replace(/\r\n/g, '\n'), lines = norm.split('\n'), totalLines = lines.length, totalChars = norm.length
  const foldable = totalLines > SWARM_MESSAGE_FOLD_LINES || totalChars > SWARM_MESSAGE_FOLD_CHARS
  const displayLines = totalLines > SWARM_MESSAGE_FOLD_LINES ? totalLines : Math.max(totalLines, Math.ceil(totalChars / 75))
  if (!foldable) return { foldable: false, preview: text, totalLines, displayLines, totalChars }
  let preview = lines.slice(0, SWARM_MESSAGE_PREVIEW_LINES).join('\n'), clipped = false
  if (preview.length > SWARM_MESSAGE_PREVIEW_CHARS) {
    const win = preview.slice(0, SWARM_MESSAGE_PREVIEW_CHARS)
    const sp = Math.max(win.lastIndexOf(' '), win.lastIndexOf('\n'))
    const cut = sp >= Math.floor(SWARM_MESSAGE_PREVIEW_CHARS * 0.68) ? sp : SWARM_MESSAGE_PREVIEW_CHARS
    preview = `${sanitizeTruncatedPreview(preview.slice(0, cut))}…`; clipped = true
  } else preview = preview.trimEnd()
  if (!clipped && totalLines > SWARM_MESSAGE_PREVIEW_LINES) preview = `${sanitizeTruncatedPreview(preview)}…`
  return { foldable: true, preview, totalLines, displayLines, totalChars }
}

export function filterSwarmMembers(members: readonly SwarmMemberSnapshot[], filter: SwarmMemberFilter, query: string): readonly SwarmMemberSnapshot[] {
  const needle = query.trim().toLowerCase()
  return members.filter(m => {
    const retired = m.killed || m.state === 'killed' || m.state === 'stopped'
    if (filter === 'active' && (retired || m.state !== 'working')) return false
    if (filter === 'waiting' && (retired || m.state !== 'waiting')) return false
    if (filter === 'retired' && !retired) return false
    if (!needle) return true
    return [m.name, m.role, m.group ?? '', m.added_by ?? '', m.model, m.model_display_name, m.current_activity ?? '', ...m.channels]
      .some(s => s.toLowerCase().includes(needle))
  })
}

export function parseSwarmSlashCommand(rawInput: string): SwarmSlashAction | null {
  const m = /^\/(?:immortals|swarm)(?:\s+([\s\S]*))?$/i.exec(rawInput.trim())
  if (!m) return null
  const rest = (m[1] ?? '').trim()
  if (!rest || /^(?:board|ui)$/i.test(rest)) return { kind: 'open_board' }
  if (/^stop$/i.test(rest)) return { kind: 'kill', target: 'all' }
  const km = /^kill\s+([a-zA-Z0-9_-]+)$/i.exec(rest)
  if (km?.[1]) return { kind: 'kill', target: km[1] }
  if (/^(?:status|channels)$/i.test(rest)) return { kind: 'daemon_slash', command: `/immortals ${rest.toLowerCase()}` }
  return { kind: 'activate_task', task: rest }
}

export function swarmMentionCandidates(draft: string, members: readonly SwarmMemberSnapshot[]): readonly SwarmMentionCandidate[] {
  const m = /(?:^|\s)@([a-zA-Z0-9_-]*)$/.exec(draft)
  if (!m) return []
  const q = (m[1] ?? '').toLowerCase()
  const all: SwarmMentionCandidate[] = [
    { name: 'all', role: 'broadcast', detail: 'Wake every member' },
    ...members.filter(x => !x.killed && x.state !== 'killed').map(x => ({ name: x.name, role: x.role, detail: x.current_activity || x.state })),
  ]
  return all.filter(c => c.name.toLowerCase().startsWith(q))
}

export const applySwarmMentionCandidate = (draft: string, name: string): string =>
  draft.replace(/(^|\s)@[a-zA-Z0-9_-]*$/, `$1@${name} `)
