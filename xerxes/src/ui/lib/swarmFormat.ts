// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import {
  isSwarmSidecarHref, parseSwarmActivity, parseSwarmChannel, parseSwarmEvent, parseSwarmMember,
  parseSwarmMessage, parseSwarmOverview as parseWireOverview, parseSwarmStatus, summarizeSwarmMembers,
} from '../../client/swarmCore.js'
import { compactObj, isPlainObject, mapFiltered, nonNegNum, str, trimStr } from '../../client/wireSchema.js'
import type { CompletionItem } from '../app/interfaces.js'
import type {
  SwarmBoardMessage, SwarmBoardResponse, SwarmChannelSnapshot, SwarmEventPayload, SwarmInspectMessage,
  SwarmInspectToolCall, SwarmMemberActivitySnapshot, SwarmMemberInspectResponse, SwarmMemberRole,
  SwarmMemberSnapshot, SwarmOverviewSnapshot, SwarmStatusSnapshot, SwarmWorkerToolActivity,
} from '../gatewayTypes.js'

const optInt = (v: unknown): number | undefined => { const n = nonNegNum(v); return n === undefined ? undefined : Math.trunc(n) }
const nonNegInt = (v: unknown, fb = 0): number => optInt(v) ?? fb
const strArr = (v: unknown): string[] => Array.isArray(v) ? v.map(x => String(x).trim()).filter(Boolean) : []
const doneSetOf = (msgs: readonly SwarmBoardMessage[]): Set<string> => new Set(msgs.filter(m => /\[done\]|✓\s*done/i.test(m.text)).map(m => m.agent.toLowerCase()))
const inferRole = (name: string): SwarmMemberRole =>
  name === 'coordinator' ? 'coordinator' : /^narrator(?:-\d+)?$/.test(name) ? 'narrator' : /^monitor(?:-\d+)?$/.test(name) ? 'monitor' : 'worker'

export const DEFAULT_OPEN_BOARD_LINK = '[Open the Immortals UI](sidecar://immortals/board/?auto_open=false)'
export const SWARM_BOARD_TUI_HINT = 'Immortals Board active — run /immortals to open'

export function normalizeSwarmOverview(raw: unknown): SwarmOverviewSnapshot | null {
  if (!isPlainObject(raw)) return null
  const markdown = str(raw.markdown) ?? '', summary = trimStr(raw.summary)
  if (!markdown.trim() && !summary) return null
  return parseWireOverview(raw) ?? { markdown, ...compactObj({ summary, updated_at: trimStr(raw.updated_at), author: trimStr(raw.author) }) }
}

export function normalizeSwarmChannel(raw: unknown): SwarmChannelSnapshot | null {
  const p = parseSwarmChannel(raw)
  return p ? { ...p, created_by: p.created_by || 'coordinator', subscriber_count: Math.trunc(Math.max(0, p.subscriber_count)) } : null
}

export function normalizeSwarmMember(raw: unknown): SwarmMemberSnapshot | null {
  const p = parseSwarmMember(raw)
  if (!p || !isPlainObject(raw)) return null
  const { current_activity, parked_since, last_post_seq, channels, ...rest } = p
  return {
    ...rest, channels: Array.isArray(raw.channels) ? strArr(raw.channels) : [...channels],
    killed: p.state === 'killed', last_read_seq: nonNegInt(raw.last_read_seq),
    ...compactObj({
      current_activity: p.state === 'working' ? current_activity : undefined,
      parked_since: parked_since !== undefined ? Math.trunc(Math.max(0, parked_since)) : undefined,
      last_post_seq: last_post_seq !== undefined ? Math.trunc(Math.max(0, last_post_seq)) : undefined,
    }),
  }
}

export function normalizeSwarmStatus(raw: unknown, fallbackSessionId = ''): SwarmStatusSnapshot {
  const rec = isPlainObject(raw) ? raw : {}, base = parseSwarmStatus(rec)
  const channels = mapFiltered(rec.channels, i => normalizeSwarmChannel(i) ?? undefined)
  const members = mapFiltered(rec.members, i => normalizeSwarmMember(i) ?? undefined)
  const head = nonNegInt(rec.head), active = typeof rec.active === 'boolean' ? rec.active : members.some(m => m.role !== 'coordinator') || head > 0
  return {
    active, session_id: trimStr(rec.session_id) ?? fallbackSessionId, title: base?.title ?? '', board: 'local',
    open_board: trimStr(rec.open_board) ?? DEFAULT_OPEN_BOARD_LINK, head,
    ...compactObj({ tail_from_seq: optInt(rec.tail_from_seq) }),
    overview: normalizeSwarmOverview(rec.overview), channels, members,
  }
}

export function normalizeSwarmBoardMessage(raw: unknown): SwarmBoardMessage | null {
  if (!isPlainObject(raw)) return null
  const seq = optInt(raw.seq)
  if (seq === undefined || seq <= 0) return null
  const p = parseSwarmMessage({ ...raw, seq, agent: trimStr(raw.agent) ?? 'coordinator' })
  return p ? { ...p, mentions: strArr(raw.mentions), channel_mentions: strArr(raw.channel_mentions) } : null
}

export function normalizeSwarmBoardResponse(raw: unknown): SwarmBoardResponse {
  const rec = isPlainObject(raw) ? raw : {}
  const messages = mapFiltered(rec.messages, i => normalizeSwarmBoardMessage(i) ?? undefined).sort((a, b) => a.seq - b.seq)
  return { head: Math.max(nonNegInt(rec.head), messages.reduce((mx, m) => Math.max(mx, m.seq), 0)), messages }
}

export function normalizeSwarmToolActivity(raw: unknown): SwarmWorkerToolActivity | null {
  if (!isPlainObject(raw)) return null
  const name = trimStr(raw.name)
  if (!name) return null
  const status: SwarmWorkerToolActivity['status'] = raw.status === 'running' || raw.status === 'done' || raw.status === 'error' ? raw.status : 'done'
  return { id: trimStr(raw.id) ?? name, name, status, started_at: str(raw.started_at) ?? '', ...compactObj({ summary: trimStr(raw.summary), finished_at: trimStr(raw.finished_at), result_preview: trimStr(raw.result_preview) }) }
}

export function normalizeSwarmActivitySnapshot(raw: unknown): SwarmMemberActivitySnapshot {
  const rec = isPlainObject(raw) ? raw : {}, p = parseSwarmActivity(rec)
  const live_text_preview = typeof rec.live_text_preview === 'string' && rec.live_text_preview.trim() ? rec.live_text_preview : undefined
  return {
    phase: p?.phase ?? 'idle',
    active_tools: mapFiltered(rec.active_tools, i => normalizeSwarmToolActivity(i) ?? undefined),
    recent_tools: mapFiltered(rec.recent_tools, i => normalizeSwarmToolActivity(i) ?? undefined),
    ...compactObj({ summary: p?.summary, live_text_preview, updated_at: p?.updated_at }),
  }
}

function normalizeSwarmInspectMessage(raw: unknown, fallbackIdx: number): SwarmInspectMessage | null {
  if (!isPlainObject(raw)) return null
  const role: SwarmInspectMessage['role'] = raw.role === 'user' || raw.role === 'assistant' || raw.role === 'tool' ? raw.role : 'assistant'
  const tool_calls: SwarmInspectToolCall[] = mapFiltered(raw.tool_calls, e => {
    if (!isPlainObject(e)) return undefined
    const name = trimStr(e.name)
    return name ? { id: trimStr(e.id) ?? name, name, args_preview: str(e.args_preview) ?? '' } : undefined
  })
  return { index: nonNegInt(raw.index, fallbackIdx), role, text: str(raw.text) ?? '', ...compactObj({ tool_name: trimStr(raw.tool_name), tool_calls: tool_calls.length ? tool_calls : undefined }) }
}

export function normalizeSwarmInspectResponse(raw: unknown, fallbackSessionId = '', fallbackMemberName = 'worker'): SwarmMemberInspectResponse {
  const rec = isPlainObject(raw) ? raw : {}, session_id = trimStr(rec.session_id) ?? fallbackSessionId
  const member: SwarmMemberSnapshot = normalizeSwarmMember(rec.member) ?? {
    name: fallbackMemberName, role: inferRole(fallbackMemberName), model: '', model_display_name: '',
    workspace: 'inherit', channels: ['main'], state: 'waiting', killed: false, last_read_seq: 0,
  }
  const messages = mapFiltered(rec.messages, (item, idx) => normalizeSwarmInspectMessage(item, idx) ?? undefined)
  return {
    ...compactObj({ ok: typeof rec.ok === 'boolean' ? rec.ok : undefined, error: trimStr(rec.error) }),
    session_id, member, conversation_id: trimStr(rec.conversation_id) ?? member.conversation_id ?? `${session_id}:swarm:${member.name}`,
    activity: normalizeSwarmActivitySnapshot(rec.activity), messages, total_messages: nonNegInt(rec.total_messages, messages.length),
  }
}

export function normalizeSwarmEventPayload(raw: unknown): SwarmEventPayload {
  const rec = isPlainObject(raw) ? raw : {}, p = parseSwarmEvent(rec), sid = str(rec.session_id) ?? ''
  const status = isPlainObject(rec.status) ? normalizeSwarmStatus(rec.status, sid) : undefined
  const message = normalizeSwarmBoardMessage(rec.message) ?? undefined
  const member = isPlainObject(rec.member) ? normalizeSwarmMember(rec.member) ?? undefined : undefined
  const member_name = trimStr(rec.member_name) ?? (typeof rec.member === 'string' ? trimStr(rec.member) : undefined) ?? member?.name ?? p?.member_name
  const activity = isPlainObject(rec.activity) ? normalizeSwarmActivitySnapshot(rec.activity) : undefined
  return {
    session_id: sid || status?.session_id || '', kind: str(rec.kind) ?? (message ? 'message_posted' : 'status'),
    head: Math.max(nonNegInt(rec.head), status?.head ?? 0, message?.seq ?? 0),
    ...compactObj({ status, message, member_name, member, activity }),
  }
}

export interface SwarmCounts { total: number; working: number; waiting: number; stopped: number; killed: number; living: number }

export function summarizeSwarmCounts(status: SwarmStatusSnapshot | null | undefined): SwarmCounts {
  const { total, working, waiting, stopped, killed } = summarizeSwarmMembers(status?.members ?? [])
  return { total, working, waiting, stopped, killed, living: working + waiting + stopped }
}

const MD_SWARM_SIDECAR_RE = /\[([^\]]+)\]\(\s*(sidecar:\/\/(?:immortals\/board|swarm\/swarm_board)[^)\s]*)\s*\)/gi
const RAW_SWARM_SIDECAR_RE = /\bsidecar:\/\/(?:immortals\/board|swarm\/swarm_board)[^\s)]*/gi

export function formatSwarmMarkdownHint(content: string): { content: string; hasSwarmBoardLink: boolean } {
  let has = false
  const next = content
    .replace(MD_SWARM_SIDECAR_RE, (m, _l, href: string) => (isSwarmSidecarHref(href) ? ((has = true), '') : m))
    .replace(RAW_SWARM_SIDECAR_RE, href => (isSwarmSidecarHref(href) ? ((has = true), '') : href))
  return has ? { content: next.replace(/\n{3,}/g, '\n\n').trimEnd(), hasSwarmBoardLink: true } : { content, hasSwarmBoardLink: false }
}

export type SwarmMessageTokenKind = 'done' | 'stall' | 'broadcast' | 'channel_mention' | 'mention' | 'seq_ref' | 'text'
export interface SwarmMessageToken { kind: SwarmMessageTokenKind; value: string }

const MESSAGE_TOKEN_RE = /(\[done\]|✓\s*done|\[stall\]|\[quota\]|@#[a-z0-9][a-z0-9_-]*|@all\b|@[a-z0-9][a-z0-9_-]*|#[1-9]\d*\b)/gi

export function tokenizeSwarmMessageText(text: string): SwarmMessageToken[] {
  if (!text) return []
  const tokens: SwarmMessageToken[] = []
  let last = 0
  for (const m of text.matchAll(MESSAGE_TOKEN_RE)) {
    const start = m.index ?? 0, raw = m[0], low = raw.toLowerCase()
    if (start > last) tokens.push({ kind: 'text', value: text.slice(last, start) })
    const kind: SwarmMessageTokenKind =
      low === '[done]' || /^✓\s*done$/.test(low) ? 'done'
      : low === '[stall]' || low === '[quota]' ? 'stall'
      : low === '@all' ? 'broadcast'
      : low.startsWith('@#') ? 'channel_mention'
      : low.startsWith('@') ? 'mention' : low.startsWith('#') ? 'seq_ref' : 'text'
    tokens.push({ kind, value: raw })
    last = start + raw.length
  }
  if (last < text.length) tokens.push({ kind: 'text', value: text.slice(last) })
  return tokens
}

export const formatSwarmTime = (raw: string): string => { const t = raw.trim(); return t ? (t.match(/(?:T|\s)(\d{2}:\d{2}:\d{2})/)?.[1] ?? t) : '' }
export const formatSwarmTimeShort = (raw: string): string => { const t = raw.trim(); return t ? (t.match(/(?:^|T|\s)(\d{2}:\d{2})(?::\d{2})?/)?.[1] ?? formatSwarmTime(t)) : '' }

export function formatSwarmRelativeTime(raw: string | undefined, nowMs = Date.now()): string {
  const t = raw?.trim() ?? ''
  if (!t) return ''
  const parsed = Date.parse(/^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}/.test(t) ? t.replace(/\s+/, 'T') : t)
  if (!Number.isFinite(parsed)) return formatSwarmTimeShort(t)
  const sec = Math.floor((nowMs - parsed) / 1000)
  if (sec < -60) return formatSwarmTimeShort(t)
  if (sec < 5) return 'just now'
  if (sec < 60) return `${sec}s ago`
  if (sec < 3600) return `${Math.floor(sec / 60)}m ago`
  return sec < 86400 ? `${Math.floor(sec / 3600)}h ago` : `${Math.floor(sec / 86400)}d ago`
}

export function summarizeSwarmModels(members: readonly SwarmMemberSnapshot[]): string {
  const living = members.filter(m => !m.killed && m.state !== 'killed')
  const models = [...new Set((living.length ? living : members).map(m => (m.model_display_name || m.model || '').trim()).filter(Boolean))]
  if (!models.length) return ''
  if (models.length === 1) return `all on ${models[0]}`
  if (models.length === 2 && `${models[0]} · ${models[1]}`.length <= 36) return `${models[0]} · ${models[1]}`
  return `${models.length} models`
}

export interface SwarmOverviewThread { title: string; done: number; total: number; state: 'done' | 'working' | 'waiting'; membersLabel: string }
export interface ParsedSwarmOverview { goalTitle: string; subtitle: string; threads: SwarmOverviewThread[]; doneTasks: number; totalTasks: number; author?: string; markdownLines: string[] }

const stripInlineMd = (v: string) => v.replace(/\*\*([^*]+)\*\*/g, '$1').replace(/`([^`]+)`/g, '$1').replace(/\s+/g, ' ').trim()
const sumThreads = (threads: readonly SwarmOverviewThread[]) => ({
  doneTasks: threads.reduce((a, t) => a + Math.min(t.done, t.total), 0),
  totalTasks: threads.reduce((a, t) => a + t.total, 0),
})

export function parseSwarmOverview(status: SwarmStatusSnapshot | null | undefined, messages: readonly SwarmBoardMessage[] = []): ParsedSwarmOverview | null {
  const overview = status?.overview
  if (!overview) return null
  const rawMd = overview.markdown.trim(), rawSummary = overview.summary?.trim() ?? ''
  if (!rawMd && !rawSummary) return null
  const markdownLines = (rawMd || rawSummary).split('\n')
  const byName = new Map((status?.members ?? []).map(m => [m.name.toLowerCase(), m])), doneAgents = doneSetOf(messages)
  let goalTitle = '', fallbackSubtitle = ''
  const threads: SwarmOverviewThread[] = []
  for (const rawLine of markdownLines) {
    const t = rawLine.trim()
    if (!t) continue
    const heading = t.match(/^#{1,6}\s+(.+)$/)?.[1]
    if (heading) { if (!goalTitle) goalTitle = stripInlineMd(heading); continue }
    const bullet = t.match(/^[-*•]\s+(.+)$/)?.[1]
    if (!bullet) { if (!fallbackSubtitle) fallbackSubtitle = stripInlineMd(t); continue }
    const cb = bullet.trim().match(/^\[([ xX])\]\s+(.+)$/), cbDone = cb ? cb[1]!.toLowerCase() === 'x' : null
    const body = cb ? cb[2]!.trim() : bullet.trim(), ratio = body.match(/\b(\d+)\s*\/\s*(\d+)\b/), cleaned = stripInlineMd(body)
    const matched = [...new Set([...cleaned.matchAll(/@([a-z0-9][a-z0-9_-]*)/gi)].map(m => m[1]!.toLowerCase()))].map(n => byName.get(n)).filter((m): m is SwarmMemberSnapshot => Boolean(m))
    const working = matched.filter(m => m.state === 'working')
    let done = 0, total = 1
    if (ratio?.[1] && ratio[2]) { done = Math.max(0, Number.parseInt(ratio[1], 10)); total = Math.max(1, Number.parseInt(ratio[2], 10)) }
    else if (cbDone !== null) done = cbDone ? 1 : 0
    else if (/\[done\]|✓\s*done|\bdone\b|\bcomplete(?:d)?\b/i.test(cleaned) || (matched.length && !working.length && matched.every(m => doneAgents.has(m.name.toLowerCase())))) done = 1
    const isDone = total > 0 && done >= total, state: SwarmOverviewThread['state'] = isDone ? 'done' : working.length ? 'working' : 'waiting'
    const membersLabel = isDone ? 'done' : working.length ? `${working.map(m => m.name).join(', ')} working` : matched.length ? `${matched.map(m => m.name).join(', ')} ${matched[0]!.state}` : ''
    threads.push({ title: cleaned, done, total, state, membersLabel })
  }
  return { goalTitle: goalTitle || status?.title.trim() || 'Overview', subtitle: rawSummary || fallbackSubtitle, threads, ...sumThreads(threads), ...compactObj({ author: overview.author }), markdownLines }
}

const ROLE_TITLES: Readonly<Record<string, string>> = { worker: 'Workers', narrator: 'Narrator', monitor: 'Monitor' }

export function resolveSwarmOverview(status: SwarmStatusSnapshot | null | undefined, messages: readonly SwarmBoardMessage[] = []): ParsedSwarmOverview {
  const parsed = parseSwarmOverview(status, messages)
  if (parsed) return parsed
  const members = status?.members ?? [], counts = summarizeSwarmCounts(status), title = status?.title.trim() || 'Immortals'
  const workers = members.filter(m => m.role !== 'coordinator' && !m.killed && m.state !== 'killed')
  if (!workers.length) {
    return { goalTitle: title, subtitle: members.length ? 'Waiting for coordinator brief · press i to post' : 'Run /immortals <task> in chat or press i to post to #main.', threads: [], doneTasks: 0, totalTasks: 0, markdownLines: [] }
  }
  const doneAgents = doneSetOf(messages), groups = new Map<string, SwarmMemberSnapshot[]>()
  for (const w of workers) { const k = w.group?.trim() || w.role || 'workers'; (groups.get(k) ?? (groups.set(k, []), groups.get(k)!)).push(w) }
  const threads: SwarmOverviewThread[] = [...groups.entries()].map(([g, ms]) => {
    const done = ms.filter(m => m.state === 'stopped' || (m.state === 'waiting' && doneAgents.has(m.name.toLowerCase()))).length
    const working = ms.filter(m => m.state === 'working'), state: SwarmOverviewThread['state'] = done >= ms.length ? 'done' : working.length ? 'working' : 'waiting'
    return { title: ROLE_TITLES[g] ?? g, done, total: ms.length, state, membersLabel: state === 'done' ? 'done' : working.length ? `${working.map(m => m.name).join(', ')} working` : `${ms.map(m => m.name).join(', ')} waiting` }
  })
  return { goalTitle: title, subtitle: `${counts.working > 0 ? `${counts.working} working` : 'All standing by'} · ${members.length} member${members.length === 1 ? '' : 's'} on board`, threads, ...sumThreads(threads), markdownLines: [] }
}

export function filterSwarmMessages(messages: readonly SwarmBoardMessage[], selectedChannel: string, query = ''): SwarmBoardMessage[] {
  const byCh = selectedChannel === '*' ? [...messages] : messages.filter(m => m.channel === selectedChannel)
  const needle = query.trim().toLowerCase()
  if (!needle) return byCh
  const bare = needle.startsWith('@') || needle.startsWith('#') ? needle.slice(1) : needle
  return byCh.filter(m => m.text.toLowerCase().includes(needle) || m.agent.toLowerCase().includes(bare) || `#${m.seq}`.includes(needle) || m.channel.toLowerCase().includes(bare))
}

export function collectSwarmChannelTabs(status: SwarmStatusSnapshot | null | undefined, messages: readonly SwarmBoardMessage[] = []): SwarmChannelSnapshot[] {
  const byName = new Map<string, SwarmChannelSnapshot>([['main', { name: 'main', topic: 'Shared Immortals board', created_by: 'coordinator', archived: false, subscriber_count: status?.members.filter(m => !m.killed).length ?? 0 }]])
  for (const ch of status?.channels ?? []) byName.set(ch.name, ch)
  for (const msg of messages) if (msg.channel && !byName.has(msg.channel)) byName.set(msg.channel, { name: msg.channel, topic: '', created_by: msg.agent, archived: false, subscriber_count: 0 })
  return [byName.get('main')!, ...[...byName.values()].filter(ch => ch.name !== 'main').sort((a, b) => a.name.localeCompare(b.name))]
}

const fmtChanLine = (ch: SwarmChannelSnapshot, withCreator: boolean) =>
  `  #${ch.name}${ch.archived ? ' [archived]' : ''} · ${ch.subscriber_count} subscriber${ch.subscriber_count === 1 ? '' : 's'}${withCreator ? ` · created by @${ch.created_by}` : ''}${ch.topic ? ` — ${ch.topic}` : ''}`

export function formatSwarmStatusPage(status: SwarmStatusSnapshot, messages: readonly SwarmBoardMessage[] = []): string {
  const c = summarizeSwarmCounts(status)
  const lines = [
    `Immortals · ${status.title.trim() || 'Untitled Immortals'}`,
    `State: ${status.active ? 'active' : 'inactive'} · ${c.working} working · ${c.waiting} waiting${c.stopped ? ` · ${c.stopped} stopped` : ''}${c.killed ? ` · ${c.killed} killed` : ''} · head #${status.head}`,
  ]
  if (status.overview?.markdown.trim()) lines.push('', 'OVERVIEW', ...(status.overview.summary ? [`Summary: ${status.overview.summary}`] : []), status.overview.markdown.trim())
  lines.push('', 'ROSTER')
  if (!status.members.length) lines.push('  (no Immortals members)')
  else for (const m of status.members) {
    lines.push(`  @${m.name} [${m.state}] (${m.role}${m.added_by ? ` · by @${m.added_by}` : ''}) · ${m.model_display_name || m.model || 'default'} · ws:${m.workspace} · read #${m.last_read_seq}${m.last_post_seq !== undefined ? ` · post #${m.last_post_seq}` : ''}`)
    if (m.error) lines.push(`    error: ${m.error}`)
  }
  const channels = collectSwarmChannelTabs(status, messages)
  if (channels.length) lines.push('', 'CHANNELS', ...channels.map(ch => fmtChanLine(ch, false)))
  if (messages.length) {
    lines.push('', 'RECENT BOARD', ...messages.slice(-10).map(msg => {
      const t = formatSwarmTime(msg.time), one = msg.text.replace(/\s+/g, ' ').trim()
      return `  #${msg.seq}${t ? ` ${t}` : ''} @${msg.agent} [#${msg.channel}]: ${one.length > 120 ? `${one.slice(0, 119)}…` : one}`
    }))
  }
  lines.push('', 'Tip: run /immortals or /immortals board to open the interactive Immortals Board.')
  return lines.join('\n')
}

export const formatSwarmChannelsPage = (status: SwarmStatusSnapshot): string =>
  [`Immortals Channels · ${status.title.trim() || 'Immortals'}`, ...collectSwarmChannelTabs(status).map(ch => fmtChanLine(ch, true))].join('\n')

const SWARM_SUBCOMMANDS: readonly { arg: string; meta: string }[] = [
  { arg: 'board', meta: 'open the interactive Immortals Board overlay' },
  { arg: 'status', meta: 'inspect live Immortals roster, overview and recent messages' },
  { arg: 'channels', meta: 'list #main and custom Immortals channels' },
  { arg: 'stop', meta: 'stop all living Immortals workers' },
  { arg: 'kill all', meta: 'kill all living Immortals workers' },
]

export function swarmSubcommandCompletions(input: string, status: SwarmStatusSnapshot | null | undefined): CompletionItem[] {
  const match = input.match(/^\/(immortals|swarm)\s+((?:kill\s+\S*|\S*))$/i)
  if (!match) return []
  const cmd = (match[1] ?? 'immortals').toLowerCase(), lowerArg = (match[2] ?? '').replace(/\s+/g, ' ').toLowerCase()
  const candidates: CompletionItem[] = [
    ...SWARM_SUBCOMMANDS.map(s => ({ display: `${cmd} ${s.arg}`, group: 'activity', meta: s.meta, text: `/${cmd} ${s.arg}` })),
    ...(status?.members ?? [])
      .filter(m => m.role !== 'coordinator' && !m.killed && m.state !== 'killed')
      .map(m => ({ display: `${cmd} kill ${m.name}`, group: 'activity', meta: `kill ${m.role} @${m.name} (${m.state})`, text: `/${cmd} kill ${m.name}` })),
  ]
  return lowerArg ? candidates.filter(c => c.display.toLowerCase().startsWith(`${cmd} ${lowerArg}`)) : candidates
}
