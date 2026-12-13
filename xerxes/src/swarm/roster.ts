// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import { COORDINATOR_NAME, type SwarmMemberRecord, type SwarmMemberRole, type SwarmMemberSnapshot } from './types.js'

export const MEMBER_NAME_PATTERN = /^[a-z0-9][a-z0-9_-]{0,23}$/
const NARRATOR_NAME_PATTERN = /^narrator(?:-\d+)?$/
const MONITOR_NAME_PATTERN = /^monitor(?:-\d+)?$/
const NUMBERED_SUFFIX_PATTERN = /^([a-z0-9][a-z0-9_-]*)-(\d+)$/

export const isNarratorName = (name: string): boolean => NARRATOR_NAME_PATTERN.test(name)
export const isMonitorName = (name: string): boolean => MONITOR_NAME_PATTERN.test(name)
export const roleForMemberName = (name: string): SwarmMemberRole =>
  name === COORDINATOR_NAME ? 'coordinator' : isNarratorName(name) ? 'narrator' : isMonitorName(name) ? 'monitor' : 'worker'
export const isReservedMemberName = (name: string): boolean =>
  name === 'all' || name === 'user' || name === COORDINATOR_NAME || name.startsWith(`${COORDINATOR_NAME}-`)

export function assertValidWorkerName(name: string, field = 'name'): string {
  const trimmed = name.trim()
  if (!MEMBER_NAME_PATTERN.test(trimmed)) {
    throw new ValidationError(field, 'worker name must be 1-24 chars of lowercase [a-z0-9_-] starting with a letter or digit', name)
  }
  if (isReservedMemberName(trimmed)) {
    throw new ValidationError(field, `"${trimmed}" is reserved; choose a role-descriptive worker name`, name)
  }
  return trimmed
}

export function suggestReplacementName(existingName: string, taken: ReadonlySet<string>): string {
  const stem = NUMBERED_SUFFIX_PATTERN.exec(existingName)?.[1] ?? existingName
  for (let i = 2; i <= 999; i += 1) {
    const candidate = `${stem}-${i}`
    if (candidate.length <= 24 && !taken.has(candidate) && !isReservedMemberName(candidate)) return candidate
  }
  return `${stem.slice(0, 20)}-2`
}

export interface PlannedWorkerSlice { readonly name: string; readonly group?: string; readonly effectiveBrief: string }

export function expandPlannedWorkers(params: {
  readonly baseName: string; readonly brief: string; readonly n?: number; readonly tasks?: readonly string[]
  readonly existingNames: ReadonlySet<string>; readonly existingGroups: ReadonlySet<string>; readonly killedNames: ReadonlySet<string>
}): PlannedWorkerSlice[] {
  const base = assertValidWorkerName(params.baseName, 'name')
  const brief = params.brief.trim()
  if (!brief) throw new ValidationError('brief', 'must be a non-empty assignment brief')
  const hasMulti = params.n !== undefined && params.n > 1
  const hasTasks = params.tasks !== undefined
  if (params.n !== undefined && (!Number.isInteger(params.n) || params.n < 1)) throw new ValidationError('n', 'must be a positive integer', params.n)
  if (hasMulti && hasTasks) throw new ValidationError('tasks', 'cannot set both n > 1 and tasks on the same add call')
  if (hasTasks && params.tasks.length === 0) throw new ValidationError('tasks', 'must contain at least one slice target when provided')

  const assertUnused = (candidate: string): void => {
    if (params.killedNames.has(candidate)) {
      const replacement = suggestReplacementName(candidate, params.existingNames)
      throw new ValidationError('name', `worker "${candidate}" was previously killed and killed names cannot be reused; use "${replacement}" instead`, candidate)
    }
    if (params.existingNames.has(candidate) || params.existingGroups.has(candidate)) {
      throw new ValidationError('name', `member or group "${candidate}" already exists on the roster`, candidate)
    }
  }

  assertUnused(base)
  if (!hasTasks && !hasMulti) return [{ name: base, effectiveBrief: brief }]

  const count = hasTasks ? params.tasks.length : params.n!
  const slices: PlannedWorkerSlice[] = []
  for (let i = 0; i < count; i += 1) {
    const memberName = assertValidWorkerName(`${base}-${i + 1}`, 'name')
    assertUnused(memberName)
    let suffix: string
    if (hasTasks) {
      const taskText = params.tasks[i]!.trim()
      if (!taskText) throw new ValidationError('tasks', `task slice at index ${i} must not be empty`)
      suffix = `Assigned slice (${i + 1}/${count}): ${taskText}`
    } else {
      suffix = `Copy ${i + 1} of ${count} in group "${base}".`
    }
    slices.push({ name: memberName, group: base, effectiveBrief: `${brief}\n\n${suffix}` })
  }
  return slices
}

export function resolveTargetMembers(
  members: ReadonlyMap<string, SwarmMemberRecord>,
  targetName: string,
  options: { readonly includeKilled?: boolean } = {},
): SwarmMemberRecord[] {
  const exact = members.get(targetName)
  if (exact) return [exact]
  const matches: SwarmMemberRecord[] = []
  for (const m of members.values()) {
    if ((m.group === targetName || NUMBERED_SUFFIX_PATTERN.exec(m.name)?.[1] === targetName) && (options.includeKilled || !m.killed)) {
      matches.push(m)
    }
  }
  return matches
}

export function memberMatchesGroupPrefix(member: SwarmMemberRecord, mentionToken: string, allMemberNames: ReadonlySet<string>): boolean {
  if (member.group === mentionToken) return true
  if (allMemberNames.has(mentionToken)) return false
  return NUMBERED_SUFFIX_PATTERN.exec(member.name)?.[1] === mentionToken
}

export const canManageWorker = (caller: string, target: SwarmMemberRecord): boolean =>
  caller === COORDINATOR_NAME || target.added_by === caller

export function toMemberSnapshot(
  r: SwarmMemberRecord,
  extra?: { readonly conversationId?: string; readonly currentActivity?: string },
): SwarmMemberSnapshot {
  const activeSummary = r.state === 'working' && !r.killed && extra?.currentActivity?.trim() ? extra.currentActivity.trim() : undefined
  return {
    name: r.name, ...(r.group === undefined ? {} : { group: r.group }), role: r.role,
    ...(r.added_by === undefined ? {} : { added_by: r.added_by }),
    model: r.model, model_display_name: r.model_display_name, workspace: r.workspace,
    ...(r.workspace_path ? { workspace_path: r.workspace_path } : {}),
    channels: [...r.channels], state: r.state, killed: r.killed,
    ...(extra?.conversationId ? { conversation_id: extra.conversationId } : {}),
    ...(activeSummary === undefined ? {} : { current_activity: activeSummary }),
    ...(r.parked_since === undefined ? {} : { parked_since: r.parked_since }),
    ...(r.mentions_only === undefined ? {} : { mentions_only: r.mentions_only }),
    last_read_seq: r.last_read_seq,
    ...(r.last_post_seq === undefined ? {} : { last_post_seq: r.last_post_seq }),
    ...(r.last_post_time === undefined ? {} : { last_post_time: r.last_post_time }),
    ...(r.error === undefined ? {} : { error: r.error }),
  }
}
