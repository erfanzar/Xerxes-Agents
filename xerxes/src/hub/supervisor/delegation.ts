// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../protocol.js'

/** Calls where the supervisor does workspace work itself instead of coordinating it. */
export const HANDS_ON_TOOLS: ReadonlySet<string> = new Set([
  'workspace_run', 'workspace_write', 'workspace_edit', 'workspace_read', 'workspace_ls', 'workspace_glob',
  'workspace_grep', 'workspace_git', 'workspace_diff', 'workspace_artifacts',
])
/** Calls that hand work to a worker. Task observation (digest, tail, lists) is neutral. */
export const DELEGATION_TOOLS: ReadonlySet<string> = new Set(['task_start', 'task_steer', 'agent_message', 'swarm_launch', 'swarm_post'])

/** A run of this many hands-on calls without delegating gets a course correction. */
export const HANDS_ON_NOTE_AFTER = 6
/** Once a worker owns the work, a course correction comes sooner. */
export const OWNED_NOTE_AFTER = 2
export const DELEGATION_NOTE_PREFIX = '[XERXES runtime note from the Hub loop, not from the tool]'

export type DelegationOutcome = 'dispatched' | 'pending' | 'rejected' | 'unknown' | 'unavailable'
type Owned = { readonly tool: string; readonly outcome: 'dispatched' | 'pending' | 'unknown'; readonly task?: string }
type Missed = { readonly tool: string; readonly outcome: 'rejected' | 'unavailable' }

/** Reads the actual tool result. Only an accepted action counts as a real dispatch. */
export function delegationOutcome(content: string, failed: boolean): DelegationOutcome {
  if (failed) return 'unavailable'
  let parsed: unknown
  try { parsed = JSON.parse(content) } catch { return 'unknown' }
  if (!isRecord(parsed)) return 'unknown'
  if (parsed.denied === true) return 'rejected'
  switch (parsed.state) {
    case 'accepted': return 'dispatched'
    case 'pending_confirmation': return 'pending'
    case 'rejected': return 'rejected'
    default: return 'unknown'
  }
}

// Task ids come from model arguments or a workspace result, so both are untrusted.
// Only a short opaque token may reach the runtime note; anything else is omitted.
const SAFE_TASK_ID = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$/
export function safeTaskId(value: unknown): string | undefined {
  return typeof value === 'string' && SAFE_TASK_ID.test(value) ? value : undefined
}

function taskOf(args: Readonly<Record<string, unknown>>, content: string): string | undefined {
  let reported: unknown
  try {
    const parsed: unknown = JSON.parse(content)
    if (isRecord(parsed) && isRecord(parsed.outcome)) reported = parsed.outcome.session_id
  } catch { /* not JSON; fall back to the requested task */ }
  // A reported id wins; if it is unsafe, omit the id rather than name a different task.
  return reported !== undefined ? safeTaskId(reported) : safeTaskId(args.task_id)
}

const KEEP_DIRECT = 'Keep going directly only for a trivial fix, a quick question, or when the owner explicitly asked you to do it yourself. This is guidance, not a limit.'

function freshNote(count: number, missed: Missed | undefined): string {
  const lines = [
    `${DELEGATION_NOTE_PREFIX} You have made ${count} hands-on workspace calls in a row without delegating.`,
    'If this is substantive investigation, implementation, a merge, or a test/build run, stop doing it piecemeal: scope it once and give one capable worker a bounded brief with acceptance criteria (task_start, or task_steer a task that already owns it). Run parallel workers only for independent slices.',
    KEEP_DIRECT,
  ]
  if (missed !== undefined) {
    lines.push(`Your last delegation attempt (${missed.tool}) was ${missed.outcome === 'rejected' ? 'rejected' : 'unavailable or failed'}, so nothing was dispatched. Do not route around it; report the blocker, or continue directly only if the owner wants this done now.`)
  }
  return lines.join(' ')
}

function ownedNote(count: number, owned: Owned): string {
  const what = `${owned.tool}${owned.task === undefined ? '' : ` (task ${owned.task})`}`
  const head = `${DELEGATION_NOTE_PREFIX} You have made ${count} hands-on workspace calls after delegating.`
  if (owned.outcome === 'pending') {
    return `${head} ${what} is waiting for a person to Confirm and nothing has run yet. Do not start the same work yourself while it waits; tell the owner what is pending. ${KEEP_DIRECT}`
  }
  if (owned.outcome === 'unknown') {
    return `${head} ${what} has an unknown outcome and may already be running. Do not retry it blindly or duplicate its work; check outcome.verification, tasks_list or task_digest and report. ${KEEP_DIRECT}`
  }
  return `${head} A worker already owns this work: ${what} was dispatched. Do not repeat its investigation or implementation. Steer it with task_steer if the brief needs to change, follow it with task_digest or task_tail, and verify its concise evidence when it reports. ${KEEP_DIRECT}`
}

/** Per-turn, model-free feedback. It never blocks, caps or adds a model call. */
export function createDelegationTracker() {
  let handsOn = 0
  let owned: Owned | undefined
  let missed: Missed | undefined
  let pending: string | undefined
  return {
    /** Records one executed call and its actual result. */
    observe(tool: string, args: Readonly<Record<string, unknown>>, content: string, failed: boolean): void {
      if (DELEGATION_TOOLS.has(tool)) {
        // Any delegation attempt makes advice written before it outdated, even mid-batch.
        handsOn = 0; pending = undefined
        const outcome = delegationOutcome(content, failed)
        if (outcome === 'rejected' || outcome === 'unavailable') missed = { tool, outcome }
        else {
          const task = taskOf(args, content)
          owned = { tool, outcome, ...(task === undefined ? {} : { task }) }; missed = undefined
        }
        return
      }
      if (!HANDS_ON_TOOLS.has(tool)) return
      handsOn += 1
      if (handsOn < (owned === undefined ? HANDS_ON_NOTE_AFTER : OWNED_NOTE_AFTER)) return
      const count = handsOn
      handsOn = 0
      pending = owned === undefined ? freshNote(count, missed) : ownedNote(count, owned)
    },
    /** Returns the note still current at the end of a batch, once. */
    flush(): string | undefined {
      const note = pending
      pending = undefined
      return note
    },
  }
}
