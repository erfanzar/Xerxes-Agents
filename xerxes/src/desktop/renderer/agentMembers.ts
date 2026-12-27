// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** O(1)-map synchronization of in-chat agent cards with daemon fleet snapshots and live subagent events. */

import { SENT_NOTE } from '../../client/sentToCloud.js'
import { isPlainObject } from '../../client/wireSchema.js'
import { toolPhrase } from './activityPhrase.js'
import type { AgentMember, SessionRow, ToolItem } from './types.js'

const RECENT_TOOLS = 5

export function agentStatusOf(status: string): string {
  const s = status.toLowerCase()
  if (s === 'working' || s === 'running' || s === 'starting' || s === 'waiting') return 'working'
  if (s === 'completed' || s === 'done' || s === 'closed') return 'completed'
  if (s === 'error' || s === 'failed') return 'failed'
  if (s === 'cancelled' || s === 'interrupted') return 'cancelled'
  return s || 'working'
}

export function syncAgentMembers(members: Map<string, AgentMember>, fleet: readonly SessionRow[]): boolean {
  if (fleet.length === 0) return false
  const byRuntime = new Map<string, string>(), waiting = new Map<string, string[]>()
  for (const m of members.values()) {
    if (m.runtimeId) byRuntime.set(m.runtimeId, m.key)
    else if (m.status === 'working') {
      const keys = waiting.get(m.title) ?? []
      keys.push(m.key); waiting.set(m.title, keys)
    }
  }
  let touched = false
  for (const row of fleet) {
    const status = agentStatusOf(row.status)
    let key = byRuntime.get(row.id)
    if (!key) { key = waiting.get(row.title)?.pop(); if (key) byRuntime.set(row.id, key) }
    const existing = key ? members.get(key) : members.get(row.id)
    if (!existing) {
      if (status !== 'working') continue
      members.set(row.id, enrich({ key: row.id, runtimeId: row.id, title: row.title, status }, row, status))
      byRuntime.set(row.id, row.id); touched = true
      continue
    }
    const next = enrich({ ...existing, runtimeId: row.id, status }, row, status)
    if (!sameMember(existing, next)) { members.set(existing.key, next); touched = true }
  }
  return touched
}

function enrich(member: AgentMember, row: SessionRow, status: string): AgentMember {
  const d = row.agentDetails
  if (!d) return member
  const tokens = (d.inputTokens ?? 0) + (d.outputTokens ?? 0), working = status === 'working'
  const activity = working ? agentActivity(d) : undefined, summary = !working ? firstLine(d.summary) : undefined
  const finishedAt = working ? undefined : member.finishedAt ?? d.lastEventAt
  const calls = d.toolCalls ?? [], toolUses = Math.max(d.toolCount ?? 0, calls.length)
  const recentTools = calls.slice(-RECENT_TOOLS).map(c => toolPhrase(readableCall(c)))
  const { activity: _a, summary: _s, finishedAt: _f, recentTools: _r, toolUses: _u, ...rest } = member
  return {
    ...rest,
    ...(d.group ? { group: { ...member.group, ...d.group } } : {}),
    ...(d.model && !member.model ? { model: d.model } : {}),
    ...(d.providerProfile && !member.providerProfile ? { providerProfile: d.providerProfile } : {}),
    ...(d.reasoningEffort && !member.reasoningEffort ? { reasoningEffort: d.reasoningEffort } : {}),
    ...(d.baseAgent && !member.baseAgent ? { baseAgent: d.baseAgent } : {}),
    ...(d.error && status === 'failed' ? { error: d.error } : {}),
    ...(d.startedAt !== undefined ? { startedAt: member.startedAt ?? d.startedAt } : {}),
    ...(finishedAt !== undefined ? { finishedAt } : {}),
    ...(tokens > 0 ? { tokens } : {}), ...(activity ? { activity } : {}),
    ...(summary ? { summary } : {}), ...(toolUses ? { toolUses } : {}),
    ...(recentTools.length ? { recentTools } : {}),
  }
}

const sameMember = (l: AgentMember, r: AgentMember): boolean =>
  l.status === r.status && l.runtimeId === r.runtimeId && l.activity === r.activity && l.tokens === r.tokens && l.summary === r.summary
  && l.error === r.error && l.model === r.model && l.startedAt === r.startedAt && l.finishedAt === r.finishedAt
  && l.group?.id === r.group?.id && l.group?.phase === r.group?.phase && l.group?.label === r.group?.label
  && l.providerProfile === r.providerProfile && l.baseAgent === r.baseAgent && l.toolUses === r.toolUses
  && (l.recentTools ?? []).join('\n') === (r.recentTools ?? []).join('\n')

export function agentActivity(details: NonNullable<SessionRow['agentDetails']>): string | undefined {
  const running = details.toolCalls?.findLast(c => c.state === 'working')
  if (running) return toolPhrase(readableCall(running))
  if (details.notes?.length) return 'Writing'
  if (details.thinking?.length) return 'Thinking'
  return firstLine(details.summary)
}

export function previewArguments(raw: string): Record<string, unknown> {
  const text = raw.trim()
  if (!text) return {}
  if (text.startsWith('{')) {
    try { const p: unknown = JSON.parse(text); if (isPlainObject(p)) return p }
    catch { /* fall through to key=value form */ }
  }
  const args: Record<string, unknown> = {}
  for (const piece of text.split(/, (?=[A-Za-z_][\w]*=)/)) {
    const eq = piece.indexOf('=')
    if (eq > 0) args[piece.slice(0, eq)] = piece.slice(eq + 1)
  }
  return args
}

function readableCall(call: ToolItem): ToolItem {
  const args = previewArguments(call.input || call.arg || '')
  if (!Object.keys(args).length) return call
  const pick = (...keys: string[]): string => {
    for (const k of keys) {
      const v = args[k]
      if (typeof v === 'string' && v.trim()) return v.trim()
      if (Array.isArray(v) && v.every(i => typeof i === 'string') && v.length) return v.join(' ')
    }
    return ''
  }
  const path = pick('file_path', 'path', 'notebook_path')
  const cmd = [pick('cmd', 'command'), pick('args')].filter(Boolean).join(' ')
  return { ...call, arg: path || cmd || pick('pattern', 'query', 'url', 'prompt'), ...(path ? { path } : {}) }
}

const firstLine = (text: string | undefined): string | undefined => {
  // Kept with the first line of the answer it stands above, or the card would have a note and no answer.
  const note = text === undefined ? undefined : SENT_NOTE.exec(text)?.[0]
  if (note) return `${note.trimEnd()}\n${firstLine(text!.slice(note.length)) ?? ''}`
  const line = text?.split('\n').map(v => v.trim()).find(Boolean)
  return line ? (line.length > 160 ? `${line.slice(0, 159)}…` : line) : undefined
}
