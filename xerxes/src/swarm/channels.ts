// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import {
  COORDINATOR_NAME, MAIN_CHANNEL, WILDCARD_CHANNEL,
  type SwarmChannelRecord, type SwarmChannelSummary, type SwarmMemberRecord, type SwarmMemberRole,
} from './types.js'

export const CHANNEL_NAME_PATTERN = /^[a-z0-9][a-z0-9_-]{0,31}$/

export function assertValidChannelName(name: string, field = 'channel'): string {
  const trimmed = name.trim()
  if (!CHANNEL_NAME_PATTERN.test(trimmed)) {
    throw new ValidationError(field, 'channel name must be 1-32 chars of lowercase [a-z0-9_-] starting with a letter or digit', name)
  }
  return trimmed
}

export const roleHasWildcardChannels = (role: SwarmMemberRole): boolean =>
  role === 'coordinator' || role === 'narrator' || role === 'monitor'

export const defaultChannelsForRole = (role: SwarmMemberRole): string[] =>
  roleHasWildcardChannels(role) ? [WILDCARD_CHANNEL] : [MAIN_CHANNEL]

export const createMainChannel = (nowIso: string): SwarmChannelRecord => ({
  name: MAIN_CHANNEL, topic: 'Primary shared swarm board', created_by: COORDINATOR_NAME, created_at: nowIso, archived: false,
})

export const memberCanSeeChannel = (role: SwarmMemberRole, subscribed: readonly string[], channelName: string): boolean =>
  channelName === MAIN_CHANNEL || roleHasWildcardChannels(role) || subscribed.includes(WILDCARD_CHANNEL) || subscribed.includes(channelName)

export const memberExplicitlySubscribedToChannel = (role: SwarmMemberRole, subscribed: readonly string[], channelName: string): boolean =>
  channelName === MAIN_CHANNEL || subscribed.includes(channelName) || (role === 'coordinator' && subscribed.includes(WILDCARD_CHANNEL))

export function normalizeWorkerChannelList(role: SwarmMemberRole, requested: readonly string[]): string[] {
  if (roleHasWildcardChannels(role)) return [WILDCARD_CHANNEL]
  const seen = new Set<string>()
  const result: string[] = []
  for (const raw of requested) {
    const clean = assertValidChannelName(raw, 'channels')
    if (!seen.has(clean)) { seen.add(clean); result.push(clean) }
  }
  if (!seen.has(MAIN_CHANNEL)) result.push(MAIN_CHANNEL)
  return result
}

export function computeChannelSummaries(
  channels: Iterable<SwarmChannelRecord>,
  members: Iterable<SwarmMemberRecord>,
): SwarmChannelSummary[] {
  let livingCount = 0
  const counts = new Map<string, number>()
  for (const member of members) {
    if (member.killed) continue
    livingCount += 1
    for (const ch of member.channels) counts.set(ch, (counts.get(ch) ?? 0) + 1)
  }
  const summaries: SwarmChannelSummary[] = []
  for (const ch of channels) {
    summaries.push({
      name: ch.name, topic: ch.topic, created_by: ch.created_by, archived: ch.archived,
      subscriber_count: ch.name === MAIN_CHANNEL ? 1 + livingCount : (counts.get(ch.name) ?? 0),
    })
  }
  return summaries.sort((a, b) => a.name === MAIN_CHANNEL ? -1 : b.name === MAIN_CHANNEL ? 1 : a.name.localeCompare(b.name))
}
