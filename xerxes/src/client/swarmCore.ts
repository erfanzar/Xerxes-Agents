// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Browser-pure Immortals Swarm wire parsers, delta reducer, and roster counters (`types: []` safe). Never imports `src/swarm/`. */

import { arr, compactObj, isPlainObject, mapFiltered, num, oneOf, oneOfOrUndefined, str, trimStr } from './wireSchema.js'
import type {
  SwarmBoardMessage, SwarmChannelSnapshot, SwarmEventPayload, SwarmMemberActivitySnapshot,
  SwarmMemberCounts, SwarmMemberRole, SwarmMemberSnapshot, SwarmMemberState,
  SwarmOverviewSnapshot, SwarmStatusSnapshot, SwarmWorkerToolActivity, SwarmWorkspaceMode,
} from './wireTypes.js'

export const SWARM_MESSAGE_MEMORY_CAP = 500
const ROLES = new Set<string>(['coordinator', 'worker', 'narrator', 'monitor'])
const STATES = new Set<string>(['waiting', 'working', 'stopped', 'killed'])
const PHASES = new Set<string>(['idle', 'thinking', 'responding', 'tool'])
const TOOL_STATUSES = new Set<string>(['running', 'done', 'error'])

export const isSwarmSidecarHref = (href: string): boolean => /^sidecar:\/\/(?:immortals|swarm)(?:\/|$|[?#])/i.test(href.trim())
const strList = (v: unknown): readonly string[] => arr(v).filter((e): e is string => typeof e === 'string' && e.length > 0)

function roleOf(value: unknown, name: string): SwarmMemberRole {
  const known = oneOfOrUndefined<SwarmMemberRole>(value, ROLES)
  if (known) return known
  if (name === 'coordinator') return 'coordinator'
  if (name === 'narrator' || /^narrator-\d+$/.test(name)) return 'narrator'
  if (name === 'monitor' || /^monitor-\d+$/.test(name)) return 'monitor'
  return 'worker'
}

export function parseSwarmOverview(value: unknown): SwarmOverviewSnapshot | null {
  if (!isPlainObject(value)) return null
  const markdown = str(value.markdown)
  return markdown ? { markdown, ...compactObj({ summary: trimStr(value.summary), updated_at: trimStr(value.updated_at), author: trimStr(value.author) }) } : null
}

export function parseSwarmChannel(value: unknown): SwarmChannelSnapshot | null {
  if (!isPlainObject(value)) return null
  const name = trimStr(value.name)
  return name ? { name, topic: str(value.topic) ?? '', created_by: str(value.created_by) ?? '', archived: value.archived === true, subscriber_count: num(value.subscriber_count) ?? 0 } : null
}

export function parseSwarmMember(value: unknown): SwarmMemberSnapshot | null {
  if (!isPlainObject(value)) return null
  const name = trimStr(value.name)
  if (!name) return null
  const killed = value.killed === true || value.state === 'killed'
  const state: SwarmMemberState = killed ? 'killed' : oneOf<SwarmMemberState>(value.state, STATES, 'waiting')
  const workspace: SwarmWorkspaceMode = value.workspace === 'share' || value.workspace === 'branch' ? value.workspace : 'inherit'
  const model = str(value.model) ?? ''
  return {
    name, role: roleOf(value.role, name), model, model_display_name: str(value.model_display_name) ?? model,
    workspace, channels: strList(value.channels), state, killed, last_read_seq: num(value.last_read_seq) ?? 0,
    ...compactObj({
      group: trimStr(value.group), added_by: trimStr(value.added_by), workspace_path: trimStr(value.workspace_path),
      parked_since: num(value.parked_since), mentions_only: typeof value.mentions_only === 'boolean' ? value.mentions_only : undefined,
      last_post_seq: num(value.last_post_seq), last_post_time: trimStr(value.last_post_time),
      current_activity: trimStr(value.current_activity), conversation_id: trimStr(value.conversation_id), error: trimStr(value.error),
    }),
  }
}

export function parseSwarmActivity(value: unknown): SwarmMemberActivitySnapshot | null {
  if (!isPlainObject(value)) return null
  const parseTools = (raw: unknown): readonly SwarmWorkerToolActivity[] => mapFiltered<SwarmWorkerToolActivity>(raw, item => {
    if (!isPlainObject(item)) return undefined
    const id = trimStr(item.id), name = trimStr(item.name)
    return id && name ? {
      id, name, status: oneOf<'running' | 'done' | 'error'>(item.status, TOOL_STATUSES, 'done'), started_at: str(item.started_at) ?? '',
      ...compactObj({ summary: trimStr(item.summary), finished_at: trimStr(item.finished_at), result_preview: trimStr(item.result_preview) }),
    } : undefined
  })
  return {
    phase: oneOf<SwarmMemberActivitySnapshot['phase']>(value.phase, PHASES, 'idle'),
    active_tools: parseTools(value.active_tools), recent_tools: parseTools(value.recent_tools),
    ...compactObj({ summary: trimStr(value.summary), live_text_preview: trimStr(value.live_text_preview), updated_at: trimStr(value.updated_at) }),
  }
}

export function parseSwarmStatus(value: unknown): SwarmStatusSnapshot | null {
  if (!isPlainObject(value)) return null
  return {
    active: value.active === true, session_id: str(value.session_id) ?? '', title: str(value.title) ?? '',
    board: 'local', open_board: str(value.open_board) ?? '', head: num(value.head) ?? 0,
    overview: parseSwarmOverview(value.overview),
    channels: mapFiltered(value.channels, i => parseSwarmChannel(i) ?? undefined),
    members: mapFiltered(value.members, i => parseSwarmMember(i) ?? undefined),
  }
}

export function parseSwarmMessage(value: unknown): SwarmBoardMessage | null {
  if (!isPlainObject(value)) return null
  const seq = num(value.seq), agent = trimStr(value.agent)
  if (seq === undefined || !agent) return null
  return {
    seq, agent, channel: trimStr(value.channel) ?? 'main', text: str(value.text) ?? '',
    mentions: strList(value.mentions), channel_mentions: strList(value.channel_mentions),
    broadcast: value.broadcast === true, time: str(value.time) ?? '',
  }
}

export function parseSwarmEvent(value: unknown): SwarmEventPayload | null {
  if (!isPlainObject(value)) return null
  const kind = trimStr(value.kind)
  if (!kind) return null
  const status = parseSwarmStatus(value.status) ?? undefined
  const message = parseSwarmMessage(value.message) ?? undefined
  const member = parseSwarmMember(value.member) ?? undefined
  const activity = parseSwarmActivity(value.activity) ?? undefined
  return {
    session_id: str(value.session_id) ?? status?.session_id ?? '', kind,
    head: num(value.head) ?? status?.head ?? message?.seq ?? 0,
    ...compactObj({
      status, message, member, activity,
      member_name: trimStr(value.member_name) ?? member?.name,
      member_state: oneOfOrUndefined<SwarmMemberState>(value.member_state, STATES) ?? member?.state,
      current_activity: trimStr(value.current_activity) ?? activity?.summary ?? member?.current_activity,
    }),
  }
}

export function applySwarmStatusDelta(status: SwarmStatusSnapshot, event: SwarmEventPayload): SwarmStatusSnapshot {
  if (event.status) return event.status
  const head = Math.max(status.head, event.head)
  const target = event.member?.name ?? event.member_name
  if (!target) return head === status.head ? status : { ...status, head }
  const idx = status.members.findIndex(m => m.name === target)
  if (idx < 0) return event.member ? { ...status, head, members: [...status.members, event.member] } : head === status.head ? status : { ...status, head }
  const prev = status.members[idx]!
  const nextState = event.member_state ?? prev.state
  const nextMember: SwarmMemberSnapshot = event.member ?? {
    ...prev, state: nextState, killed: nextState === 'killed' ? true : prev.killed,
    ...compactObj({ current_activity: event.current_activity ?? prev.current_activity }),
  }
  if (nextMember === prev && head === status.head) return status
  const members = status.members.slice()
  members[idx] = nextMember
  return { ...status, head, members }
}

export function mergeSwarmMessages(existing: readonly SwarmBoardMessage[], incoming: readonly SwarmBoardMessage[], cap = SWARM_MESSAGE_MEMORY_CAP): readonly SwarmBoardMessage[] {
  if (incoming.length === 0) return existing.length > cap ? existing.slice(existing.length - cap) : existing
  const bySeq = new Map<number, SwarmBoardMessage>()
  for (const m of existing) bySeq.set(m.seq, m)
  for (const m of incoming) bySeq.set(m.seq, m)
  const merged = [...bySeq.values()].sort((a, b) => a.seq - b.seq)
  return merged.length > cap ? merged.slice(merged.length - cap) : merged
}

export function summarizeSwarmMembers(members: readonly SwarmMemberSnapshot[]): SwarmMemberCounts {
  let working = 0, waiting = 0, stopped = 0, killed = 0, livingWorkers = 0
  for (const m of members) {
    if (m.killed || m.state === 'killed') killed += 1
    else {
      if (m.state === 'working') working += 1
      else if (m.state === 'stopped') stopped += 1
      else waiting += 1
      if (m.role !== 'coordinator') livingWorkers += 1
    }
  }
  return { total: members.length, working, waiting, stopped, killed, livingWorkers }
}
