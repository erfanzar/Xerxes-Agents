// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { DotAgent, InboxItem } from './dotAgents.js'

export type DistilledMemoryKind = 'preference' | 'fact' | 'playbook'

export interface DistilledMemoryCandidate {
  readonly key: string
  readonly kind: DistilledMemoryKind
  readonly text: string
  readonly tags: readonly string[]
  readonly source: 'observed'
}

export interface BriefingJobSummary {
  readonly id: string
  readonly objective: string
  readonly status: string
  readonly attempt: number
  readonly maxAttempts: number
  readonly blockedBy?: readonly string[]
}

export interface BriefingWatchSummary {
  readonly name: string
  readonly kind: string
  readonly target: string
  readonly enabled: boolean
  readonly changeCount: number
  readonly lastChangedAt: number | null
  readonly lastError: string | null
}

export interface BriefingWorkspaceSummary {
  readonly id: string
  readonly label: string
  readonly health: string
  readonly activeTasks?: number
}

export interface ExecutiveBriefingInput {
  readonly owner: string
  readonly now: number
  readonly dots: readonly DotAgent[]
  readonly jobs: readonly BriefingJobSummary[]
  readonly watches: readonly BriefingWatchSummary[]
  readonly inbox: readonly InboxItem[]
  readonly workspaces: readonly BriefingWorkspaceSummary[]
}

export interface ExecutiveBriefing {
  readonly title: string
  readonly summary: string
  readonly sections: Readonly<Record<string, unknown>>
}

const MAX_CANDIDATES_PER_TURN = 8
const MAX_CANDIDATE_TEXT_CHARS = 500
const MIN_CANDIDATE_CHARS = 10
const MAX_BRIEFING_SUMMARY_BYTES = 7500

const SECRET_LIKE_PATTERN =
  /\b(?:sk-[a-zA-Z0-9_-]{12,}|gh[pousr]_[a-zA-Z0-9]{20,}|xox[baprs]-[a-zA-Z0-9-]{10,}|AIza[0-9A-Za-z_-]{20,}|AKIA[0-9A-Z]{16}|Bearer\s+[A-Za-z0-9._-]{16,})\b|-----BEGIN\s+[A-Z ]*PRIVATE KEY-----|\b(?:api[_-]?key|secret|password|passwd|token)\s*[:=]\s*\S{6,}/i

const LEADING_FILLER_PATTERN = /^(?:(?:hey|hi|hello|ok|okay|also|btw|by the way|please|pls|fyi|just so you know|for future reference)[,:\s]+)+/i

interface ExtractionRule {
  readonly kind: DistilledMemoryKind
  readonly pattern: RegExp
}

const EXTRACTION_RULES: readonly ExtractionRule[] = [
  {
    kind: 'playbook',
    pattern: /^(?:from now on|going forward),?\s+(.+)$/i,
  },
  {
    kind: 'playbook',
    pattern: /^(?:whenever|before)\s+(?:shipping|merging|releasing|deploying|pushing|committing)[^,]*,?\s+(.+)$/i,
  },
  {
    kind: 'playbook',
    pattern: /^(?:our\s+(?:deploy|release|review|testing|incident|rollback)\s+(?:playbook|process|workflow|policy)\s+is(?:\s+to)?)\s+(.+)$/i,
  },
  {
    kind: 'preference',
    pattern: /^(?:my preference is(?:\s+to|\s+that)?|i(?:'d|\s+would)?\s+prefer(?:\s+to|\s+that)?|i\s+prefer(?:\s+to|\s+that)?)\s+(.+)$/i,
  },
  {
    kind: 'preference',
    pattern: /^prefer\s+([^.!?\n]{2,140})\s+over\s+([^.!?\n]{2,140})[.!]*$/i,
  },
  {
    kind: 'preference',
    pattern: /^(?:always|never|don't ever|do not ever)\s+(.+)$/i,
  },
  {
    kind: 'fact',
    pattern: /^(?:remember that|remember:|keep in mind(?:\s+that)?|note that|don't forget(?:\s+that)?|do not forget(?:\s+that)?)\s+(.+)$/i,
  },
]

const DOMAIN_TAG_RULES: readonly { readonly tag: string; readonly pattern: RegExp }[] = [
  { tag: 'bun', pattern: /\bbun\b/i },
  { tag: 'testing', pattern: /\b(?:test|tests|vitest|verify|ci|coverage)\b/i },
  { tag: 'git', pattern: /\b(?:git|commit|branch|rebase|merge|pr|pull request|push)\b/i },
  { tag: 'deploy', pattern: /\b(?:deploy|release|staging|prod|production|canary|rollback)\b/i },
  { tag: 'security', pattern: /\b(?:secret|token|auth|security|sandbox|permission|approval)\b/i },
  { tag: 'ui', pattern: /\b(?:ui|css|theme|layout|desktop|mobile|opentui|vscode)\b/i },
  { tag: 'typescript', pattern: /\b(?:typescript|ts|typecheck|strict)\b/i },
  { tag: 'docs', pattern: /\b(?:docs|documentation|readme|changelog)\b/i },
]

function stripCodeFences(text: string): string {
  return text.replace(/```[\s\S]*?```/g, ' ')
}

function splitClauses(text: string): readonly string[] {
  const cleaned = stripCodeFences(text).replace(/\r\n?/g, '\n')
  const rawLines = cleaned.split('\n')
  const clauses: string[] = []
  for (const line of rawLines) {
    const trimmed = line.replace(/^\s*[-*•]\s+/, '').trim()
    if (trimmed === '') continue
    // Split on sentence boundaries (period/exclamation/semicolon followed by space) while keeping paths/versions intact.
    const parts = trimmed.split(/(?<=[!;])\s+|(?<=\.)\s+(?=[A-Z0-9"'])/)
    for (const part of parts) {
      const normalized = part.replace(/\s+/g, ' ').trim()
      if (normalized !== '') clauses.push(normalized)
    }
  }
  return clauses
}

function deriveKey(kind: DistilledMemoryKind, normalizedText: string): string {
  const prefix = kind === 'preference' ? 'pref' : kind === 'playbook' ? 'pb' : 'fact'
  const slug = normalizedText
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 32)
    .replace(/-+$/, '') || 'note'
  const hash = new Bun.CryptoHasher('sha256').update(`${kind}:${normalizedText.toLowerCase()}`).digest('hex').slice(0, 8)
  return `${prefix}:${slug}-${hash}`
}

function deriveTags(kind: DistilledMemoryKind, text: string): readonly string[] {
  const tags: string[] = ['auto-distilled', kind]
  for (const rule of DOMAIN_TAG_RULES) {
    if (tags.length >= 6) break
    if (rule.pattern.test(text)) tags.push(rule.tag)
  }
  return tags
}

/**
 * Pure, zero-LLM deterministic extractor detecting explicit durable operator
 * preferences, playbooks, and facts from direct owner turns.
 *
 * Security invariant: extracts strictly from `userText` (never from `assistantText`,
 * which may quote untrusted tool/repo/web content), skips secret-like tokens,
 * and marks all candidates `source: 'observed'` (data-only, never authority).
 */
export function extractMemoryCandidates(userText: string, _assistantText?: string): readonly DistilledMemoryCandidate[] {
  if (userText.trim() === '') return []
  const clauses = splitClauses(userText)
  const seenText = new Set<string>()
  const seenKeys = new Set<string>()
  const candidates: DistilledMemoryCandidate[] = []

  for (const rawClause of clauses) {
    if (candidates.length >= MAX_CANDIDATES_PER_TURN) break
    if (rawClause.endsWith('?')) continue
    if (SECRET_LIKE_PATTERN.test(rawClause)) continue

    const stripped = rawClause.replace(LEADING_FILLER_PATTERN, '').trim()
    if (stripped.length < MIN_CANDIDATE_CHARS) continue

    let matchedKind: DistilledMemoryKind | undefined
    for (const rule of EXTRACTION_RULES) {
      const match = rule.pattern.exec(stripped)
      if (match === null) continue
      const first = match[1]?.trim() ?? ''
      const second = match[2]?.trim()
      if (second === undefined ? first.length < 4 : first.length < 2 || second.length < 2) continue
      matchedKind = rule.kind
      break
    }
    if (matchedKind === undefined) continue

    const boundedText = stripped.length > MAX_CANDIDATE_TEXT_CHARS
      ? `${stripped.slice(0, MAX_CANDIDATE_TEXT_CHARS - 1).trimEnd()}…`
      : stripped
    const folded = boundedText.toLowerCase().replace(/[.!]+$/, '')
    if (seenText.has(folded)) continue

    const key = deriveKey(matchedKind, folded)
    if (seenKeys.has(key)) continue
    seenText.add(folded)
    seenKeys.add(key)

    candidates.push({
      key,
      kind: matchedKind,
      text: boundedText,
      tags: deriveTags(matchedKind, boundedText),
      source: 'observed',
    })
  }

  return candidates
}

function formatUtcDate(now: number): string {
  const safe = Number.isFinite(now) ? now : Date.now()
  return new Date(safe).toISOString().slice(0, 10)
}

function truncateLine(text: string, max = 140): string {
  const clean = text.replace(/\s+/g, ' ').trim()
  return clean.length <= max ? clean : `${clean.slice(0, max - 1).trimEnd()}…`
}

function boundUtf8(text: string, maxBytes: number): string {
  if (Buffer.byteLength(text) <= maxBytes) return text
  const suffix = '\n… (briefing truncated to fit byte budget)'
  const budget = Math.max(0, maxBytes - Buffer.byteLength(suffix))
  let out = ''
  for (const char of text) {
    if (Buffer.byteLength(out + char) > budget) break
    out += char
  }
  return `${out.trimEnd()}${suffix}`
}

/**
 * Produces a grounded executive briefing rolling up Fleet health, Active Dots,
 * Open/Blocked Jobs, World Watchers, and Unread Inbox items.
 */
export function composeExecutiveBriefing(input: ExecutiveBriefingInput): ExecutiveBriefing {
  const dateLabel = formatUtcDate(input.now)

  // Fleet rollup
  const healthyWorkspaces = input.workspaces.filter(
    ws => ws.health === 'online' || ws.health === 'healthy' || ws.health === 'ok' || ws.health === 'connected',
  )
  const degradedWorkspaces = input.workspaces.filter(ws => !healthyWorkspaces.includes(ws))
  const totalActiveTasks = input.workspaces.reduce((sum, ws) => sum + (ws.activeTasks ?? 0), 0)

  // Dots rollup
  const activeDots = input.dots.filter(dot => dot.status === 'active')
  const pausedDots = input.dots.filter(dot => dot.status === 'paused')
  const retiredDots = input.dots.filter(dot => dot.status === 'retired')
  const totalSilentTicks = input.dots.reduce((sum, dot) => sum + dot.silentTicks, 0)
  const totalWakes = input.dots.reduce((sum, dot) => sum + dot.wakeCount, 0)

  // Jobs rollup
  const openJobs = input.jobs.filter(job => job.status === 'open' || job.status === 'running' || job.status === 'verifying')
  const blockedJobs = openJobs.filter(job => (job.blockedBy?.length ?? 0) > 0)
  const escalatedJobs = input.jobs.filter(job => job.status === 'escalated')
  const doneJobs = input.jobs.filter(job => job.status === 'done')

  // World watchers rollup
  const enabledWatches = input.watches.filter(watch => watch.enabled)
  const changedWatches = input.watches.filter(watch => watch.changeCount > 0)
  const errorWatches = input.watches.filter(watch => watch.lastError !== null && watch.lastError.trim() !== '')

  // Inbox rollup
  const unreadInbox = input.inbox.filter(item => !item.read)
  const unreadAlerts = unreadInbox.filter(item => item.kind === 'alert' || item.kind === 'decision')

  const attentionCount = degradedWorkspaces.length + escalatedJobs.length + errorWatches.length + unreadAlerts.length
  const title = attentionCount > 0
    ? `Executive Briefing (${dateLabel}) — ${attentionCount} item${attentionCount === 1 ? '' : 's'} need attention`
    : `Executive Briefing (${dateLabel}) — All systems nominal`

  const lines: string[] = [
    `# ${title}`,
    `Owner: ${input.owner}`,
    '',
    `## Fleet (${healthyWorkspaces.length}/${input.workspaces.length} healthy, ${totalActiveTasks} active tasks)`,
  ]
  if (input.workspaces.length === 0) {
    lines.push('- No connected workspaces.')
  } else {
    for (const ws of input.workspaces.slice(0, 12)) {
      const tasksNote = ws.activeTasks !== undefined && ws.activeTasks > 0 ? `, ${ws.activeTasks} active task(s)` : ''
      lines.push(`- ${ws.label} (${ws.id}): ${ws.health}${tasksNote}`)
    }
  }

  lines.push(
    '',
    `## Satraps (${activeDots.length} active, ${pausedDots.length} paused, ${totalSilentTicks} silent ticks, ${totalWakes} wakes)`,
  )
  if (activeDots.length === 0 && pausedDots.length === 0) {
    lines.push('- No active or paused Satraps.')
  } else {
    for (const dot of [...activeDots, ...pausedDots].slice(0, 12)) {
      const outcomePart = dot.lastOutcome === null ? 'no runs yet' : dot.lastOutcome
      const summaryPart = dot.lastSummary === null ? '' : ` — ${truncateLine(dot.lastSummary, 100)}`
      lines.push(`- ${dot.name} [${dot.status}]: ${outcomePart} (${dot.silentTicks} silent, ${dot.wakeCount} wakes)${summaryPart}`)
    }
  }

  lines.push(
    '',
    `## Jobs (${openJobs.length} active, ${blockedJobs.length} blocked, ${escalatedJobs.length} escalated, ${doneJobs.length} done)`,
  )
  if (openJobs.length === 0 && escalatedJobs.length === 0) {
    lines.push('- No open or escalated jobs.')
  } else {
    for (const job of [...escalatedJobs, ...openJobs].slice(0, 12)) {
      const blockedNote = (job.blockedBy?.length ?? 0) > 0 ? ` [blocked by: ${job.blockedBy!.join(', ')}]` : ''
      lines.push(`- ${job.id} [${job.status} ${job.attempt}/${job.maxAttempts}]: ${truncateLine(job.objective, 110)}${blockedNote}`)
    }
  }

  lines.push(
    '',
    `## World Watchers (${enabledWatches.length}/${input.watches.length} enabled, ${changedWatches.length} with changes, ${errorWatches.length} errors)`,
  )
  if (input.watches.length === 0) {
    lines.push('- No world watchers configured.')
  } else {
    for (const watch of input.watches.slice(0, 12)) {
      const state = !watch.enabled ? 'disabled' : watch.lastError !== null ? `error: ${truncateLine(watch.lastError, 80)}` : `${watch.changeCount} change(s)`
      lines.push(`- ${watch.name} (${watch.kind}:${watch.target}): ${state}`)
    }
  }

  const recentReadInbox = input.inbox.filter(item => item.read)
  lines.push(
    '',
    `## Inbox (${unreadInbox.length} unread, ${input.inbox.length} recent total, ${unreadAlerts.length} alerts/decisions)`,
  )
  if (input.inbox.length === 0) {
    lines.push('- Inbox is empty.')
  } else if (unreadInbox.length === 0) {
    lines.push(`- 0 unread (${recentReadInbox.length} recent read item${recentReadInbox.length === 1 ? '' : 's'}):`)
    for (const item of recentReadInbox.slice(0, 8)) {
      lines.push(`- [read · ${item.kind}] ${item.dotName}: ${truncateLine(item.title, 110)}`)
    }
  } else {
    for (const item of unreadInbox.slice(0, 10)) {
      lines.push(`- [${item.kind}] ${item.dotName}: ${truncateLine(item.title, 110)}`)
    }
  }

  const sections: Readonly<Record<string, unknown>> = {
    fleet: {
      total: input.workspaces.length,
      healthy: healthyWorkspaces.length,
      degraded: degradedWorkspaces.length,
      activeTasks: totalActiveTasks,
      workspaces: input.workspaces.map(ws => ({
        id: ws.id,
        label: ws.label,
        health: ws.health,
        activeTasks: ws.activeTasks ?? 0,
      })),
    },
    dots: {
      active: activeDots.length,
      paused: pausedDots.length,
      retired: retiredDots.length,
      totalSilentTicks,
      totalWakes,
      items: [...activeDots, ...pausedDots].map(dot => ({
        id: dot.id,
        name: dot.name,
        status: dot.status,
        silentTicks: dot.silentTicks,
        wakeCount: dot.wakeCount,
        lastOutcome: dot.lastOutcome,
        lastSummary: dot.lastSummary,
      })),
    },
    jobs: {
      open: openJobs.length,
      blocked: blockedJobs.length,
      escalated: escalatedJobs.length,
      done: doneJobs.length,
      items: [...escalatedJobs, ...openJobs].map(job => ({
        id: job.id,
        objective: job.objective,
        status: job.status,
        attempt: job.attempt,
        maxAttempts: job.maxAttempts,
        blockedBy: job.blockedBy ?? [],
      })),
    },
    watches: {
      total: input.watches.length,
      enabled: enabledWatches.length,
      withChanges: changedWatches.length,
      withErrors: errorWatches.length,
      recentChanges: changedWatches.map(watch => ({
        name: watch.name,
        kind: watch.kind,
        target: watch.target,
        changeCount: watch.changeCount,
        lastChangedAt: watch.lastChangedAt,
      })),
      errors: errorWatches.map(watch => ({
        name: watch.name,
        kind: watch.kind,
        target: watch.target,
        lastError: watch.lastError,
      })),
    },
    inbox: {
      total: input.inbox.length,
      unread: unreadInbox.length,
      alerts: unreadAlerts.length,
      items: unreadInbox.slice(0, 20).map(item => ({
        id: item.id,
        dotName: item.dotName,
        kind: item.kind,
        title: item.title,
        createdAt: item.createdAt,
      })),
    },
  }

  return {
    title,
    summary: boundUtf8(lines.join('\n'), MAX_BRIEFING_SUMMARY_BYTES),
    sections,
  }
}
