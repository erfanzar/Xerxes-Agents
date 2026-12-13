// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { SwarmBoardMessage, SwarmChannelSummary, SwarmStatusSnapshot } from '../swarm/types.js'

export const SWARM_USAGE = 'Usage: /immortals [<task>|board|status|channels|kill <name|all>|stop]'

export type SwarmCommand =
  | { readonly kind: 'status'; readonly openBoard: boolean }
  | { readonly kind: 'channels' }
  | { readonly kind: 'kill'; readonly target: string }
  | { readonly kind: 'invalid-kill' }
  | { readonly kind: 'activate'; readonly task: string }

const EXACT_COMMANDS: Readonly<Record<string, SwarmCommand>> = {
  board: { kind: 'status', openBoard: true },
  status: { kind: 'status', openBoard: false },
  channels: { kind: 'channels' },
  stop: { kind: 'kill', target: 'all' },
  kill: { kind: 'invalid-kill' },
}

export function parseSwarmCommand(rawInput: string): SwarmCommand {
  const input = rawInput.trim()
  if (!input) return { kind: 'status', openBoard: true }
  const lower = input.toLowerCase()
  if (Object.hasOwn(EXACT_COMMANDS, lower)) return EXACT_COMMANDS[lower]!
  if (/^kill\s+/iu.test(input)) {
    const target = input.slice(4).trim()
    return target ? { kind: 'kill', target } : { kind: 'invalid-kill' }
  }
  return { kind: 'activate', task: input }
}

export function renderSwarmStatusText(status: SwarmStatusSnapshot, messages: readonly SwarmBoardMessage[] = []): string {
  const counts = { working: 0, waiting: 0, stopped: 0, killed: 0 }
  for (const m of status.members) counts[m.state] += 1
  const lines: string[] = [
    `Immortals: ${status.title.trim() || '(untitled Immortals)'}`,
    `Active: ${status.active ? 'yes' : 'no'} · Head: #${status.head} · Members: ${counts.working} working, ${counts.waiting} waiting${counts.stopped ? `, ${counts.stopped} stopped` : ''}${counts.killed ? `, ${counts.killed} killed` : ''}`,
  ]
  if (status.overview) {
    const body = status.overview.summary?.trim() || status.overview.markdown.trim()
    lines.push('', 'Overview:', ...body.split(/\r?\n/).slice(0, 8).map(l => `  ${l}`))
  }
  lines.push('')
  if (!status.members.length) {
    lines.push('Roster: (no members yet)')
  } else {
    lines.push(`Roster (${status.members.length}):`)
    for (const m of status.members) {
      const parent = m.added_by ? ` (by @${m.added_by})` : ''
      const readInfo = `read:#${m.last_read_seq}${m.last_post_seq !== undefined ? ` post:#${m.last_post_seq}` : ''}`
      lines.push(`  - ${m.name} [${m.role}] ${m.state} · model:${m.model_display_name || m.model} · ws:${m.workspace} · ${readInfo}${parent}${m.error ? ` error: ${m.error}` : ''}`)
    }
  }
  lines.push('')
  if (!messages.length) {
    lines.push('Recent board messages: (none)')
  } else {
    const tail = messages.slice(-10)
    lines.push(`Recent board messages (${tail.length} of #${status.head}):`)
    for (const msg of tail) {
      lines.push(`  #${msg.seq} [${msg.time}] @${msg.agent} (#${msg.channel}): ${msg.text.replace(/\s+/gu, ' ').trim().slice(0, 140)}`)
    }
  }
  lines.push('', SWARM_USAGE)
  return lines.join('\n')
}

export function renderSwarmChannelsText(channels: readonly SwarmChannelSummary[], title?: string): string {
  const header = title?.trim() ? `Immortals channels — ${title.trim()}` : 'Immortals channels'
  if (!channels.length) return `${header}\n  (no channels)`
  return [
    `${header} (${channels.length}):`,
    ...channels.map(ch => `  #${ch.name}${ch.archived ? ' [archived]' : ''} (${ch.subscriber_count} subscriber${ch.subscriber_count === 1 ? '' : 's'}, by @${ch.created_by})${ch.topic ? ` — ${ch.topic}` : ''}`),
  ].join('\n')
}

export function formatSwarmNarratorFeedback(rawText: string, status: Pick<SwarmStatusSnapshot, 'members' | 'channels'>): string {
  const memberTokens = new Set<string>(['all', 'coordinator'])
  for (const m of status.members) {
    memberTokens.add(m.name.toLowerCase())
    if (m.group) memberTokens.add(m.group.toLowerCase())
  }
  const channelTokens = new Set<string>(['main', ...status.channels.map(ch => ch.name.toLowerCase())])
  const sanitized = rawText.trim()
    .replace(/@#([a-z0-9_-]+)/giu, (full, ch: string) => (channelTokens.has(ch.toLowerCase()) ? `#${ch}` : full))
    .replace(/@([a-z0-9][a-z0-9_-]*)/giu, (full, name: string) => (memberTokens.has(name.toLowerCase()) ? name : full))
  return `@narrator user feedback: ${sanitized}`
}
