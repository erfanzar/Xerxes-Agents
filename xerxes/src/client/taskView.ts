// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ConfigField, SelectedSession } from './hubStore.js'
import type { TaskStatus } from './taskTypes.js'

/** Pure view helpers for the Task tab. */

export type ComposerMode = 'send' | 'steer'
export interface ResolutionNotice { readonly id: string; readonly text: string }

export const isRunning = (status: TaskStatus | undefined): boolean => status === 'working' || status === 'needs_you'
export const composerMode = (status: TaskStatus | undefined): ComposerMode => (isRunning(status) ? 'steer' : 'send')

export function configNote(field: ConfigField): string | undefined {
  switch (field.phase) {
    case 'idle': return undefined
    case 'requested': return `Requested ${field.requested ?? 'a change'}. Waiting for the Hub.`
    case 'accepted': return `The Hub accepted ${field.requested ?? 'the change'}. It shows as applied once the task reports it.`
    case 'rejected': return field.message ?? 'The Hub did not accept that change.'
    case 'unknown': return field.message ?? 'Could not confirm whether this was applied.'
  }
}

const VERBS: Readonly<Record<string, string>> = { approve: 'Approved', approve_for_session: 'Approved for this session', reject: 'Denied' }

export function resolutionNotices(selected: SelectedSession, limit = 3): readonly ResolutionNotice[] {
  const pending = new Set(selected.tail.pending.map(i => i.id))
  const ids = [...new Set([...Object.keys(selected.tail.resolved).slice(-limit), ...Object.keys(selected.decisions)])].filter(id => !pending.has(id))
  const notices: ResolutionNotice[] = []
  for (const id of ids) {
    const mine = selected.decisions[id]
    if (mine !== undefined && mine.phase !== 'resolved') continue
    const resolution = selected.tail.resolved[id], by = mine?.by ?? resolution?.by
    if (mine?.already === true) { notices.push({ id, text: by ? `Already resolved by ${by}.` : mine.message ?? 'Already resolved by someone else.' }); continue }
    const verb = resolution?.decision ? VERBS[resolution.decision] : undefined
    if (verb) notices.push({ id, text: `${verb}${by ? ` by ${by}` : ''}.` })
    else if (mine !== undefined) notices.push({ id, text: 'Decision sent.' })
    else if (by) notices.push({ id, text: `Resolved by ${by}.` })
  }
  return notices.slice(-limit)
}
