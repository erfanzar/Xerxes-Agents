// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { extractProfileDrafts, profileTextProblem } from '../../../client/personalizationRecall.js'
import { sensitiveMemory } from '../../../client/superagentRedaction.js'
import type { DotAgent, InboxItem } from './dotAgents.js'
import { memoryTopic, normalizedMemory } from './memoryPrivacy.js'
import { clipText, sha256Hex } from './storeUtils.js'

export type DistilledMemoryKind = 'preference' | 'fact' | 'playbook'
export interface DistilledMemoryCandidate {
  readonly key: string; readonly kind: DistilledMemoryKind; readonly text: string
  readonly tags: readonly string[]; readonly source: 'observed'
}
export interface BriefingJobSummary {
  readonly id: string; readonly objective: string; readonly status: string
  readonly attempt: number; readonly maxAttempts: number; readonly blockedBy?: readonly string[]
}
export interface BriefingWatchSummary {
  readonly name: string; readonly kind: string; readonly target: string; readonly enabled: boolean
  readonly changeCount: number; readonly lastChangedAt: number | null; readonly lastError: string | null
}
export interface BriefingWorkspaceSummary { readonly id: string; readonly label: string; readonly health: string; readonly activeTasks?: number }
export interface ExecutiveBriefingInput {
  readonly owner: string; readonly now: number; readonly dots: readonly DotAgent[]
  readonly jobs: readonly BriefingJobSummary[]; readonly watches: readonly BriefingWatchSummary[]
  readonly inbox: readonly InboxItem[]; readonly workspaces: readonly BriefingWorkspaceSummary[]
}
export interface ExecutiveBriefing { readonly title: string; readonly summary: string; readonly sections: Readonly<Record<string, unknown>> }

const FILLER_RE = /^(?:(?:hey|hi|hello|ok|okay|also|btw|by the way|please|pls|fyi|just so you know|for future reference)[,:\s]+)+/i
// Automatic notes stay short and independent of the (much larger) limit for
// notes the owner writes or imports in Settings.
export const AUTO_NOTE_CHARS = 500

const RULES: readonly [DistilledMemoryKind, RegExp][] = [
  ['preference', /^(?:i (?:love|enjoy|hate|do not like|don't like)|my favou?rite \S+ is)\s+(.+)$/i],
  ['fact', /^(?:i(?:'ve| have)? (?:decided|chosen|booked|moved|agreed|started)|i (?:chose|plan|intend|aim)|i(?:'m| am) (?:planning|moving|training|studying|learning|visiting|going|building|working|travel[l]?ing)|we(?:'ve| have)? (?:decided|chose|agreed|plan)|my (?:name|birthday|goal|plan|decision|partner|dog|cat|home town|hometown) (?:is|was)|my (?:dog|cat|son|daughter|partner)'s name is)\s+(.+)$/i],
  ['playbook', /^(?:from now on|going forward),?\s+(.+)$/i],
  ['playbook', /^(?:whenever|before)\s+(?:shipping|merging|releasing|deploying|pushing|committing)[^,]*,?\s+(.+)$/i],
  ['playbook', /^(?:our\s+(?:deploy|release|review|testing|incident|rollback)\s+(?:playbook|process|workflow|policy)\s+is(?:\s+to)?)\s+(.+)$/i],
  ['preference', /^(?:my preference is(?:\s+to|\s+that)?|i(?:'d|\s+would)?\s+prefer(?:\s+to|\s+that)?|i\s+prefer(?:\s+to|\s+that)?)\s+(.+)$/i],
  ['preference', /^prefer\s+([^.!?\n]{2,140})\s+over\s+([^.!?\n]{2,140})[.!]*$/i],
  // A standing rule names an action and its object. "Never mind" and "always something" are just talk.
  ['preference', /^(?:always|never|don't ever|do not ever)\s+(?!(?:mind|again|ever|happen(?:s|ed)?|heard|knew|known|seen|saw|said|thought)\b)(\S+\s+\S.*)$/i],
  ['fact', /^(?:remember that|remember:|keep in mind(?:\s+that)?|note that|don't forget(?:\s+that)?|do not forget(?:\s+that)?)\s+(.+)$/i],
]
// Going somewhere with no date is usually passing talk, or a sentence that dictation misheard.
const TRIP = /^i(?:'m| am) (?:going|visiting|travel[l]?ing)\b/i
const DATED = /\b(?:next|every|january|february|march|april|may|june|july|august|september|october|november|december|(?:mon|tues|wednes|thurs|fri|satur|sun)days?|spring|summer|autumn|fall|winter|weekends?|\d{1,4}(?:st|nd|rd|th)?)\b/i
const TAG_RULES: readonly [string, RegExp][] = [
  ['bun', /\bbun\b/i], ['testing', /\b(?:test|tests|vitest|verify|ci|coverage)\b/i],
  ['git', /\b(?:git|commit|branch|rebase|merge|pr|pull request|push)\b/i],
  ['deploy', /\b(?:deploy|release|staging|prod|production|canary|rollback)\b/i],
  ['security', /\b(?:secret|token|auth|security|sandbox|permission|approval)\b/i],
  ['ui', /\b(?:ui|css|theme|layout|desktop|mobile|opentui|vscode)\b/i],
  ['typescript', /\b(?:typescript|ts|typecheck|strict)\b/i], ['docs', /\b(?:docs|documentation|readme|changelog)\b/i],
]

/** Only positive, durable assertions. The caller verifies the whole message and its author. */
export function extractMemoryCandidates(userText: string, _assistantText?: string): readonly DistilledMemoryCandidate[] {
  if (userText.trim() === '') return []
  const clauses = userText.replace(/```[\s\S]*?```/g, ' ').replace(/\r\n?/g, '\n').split('\n').flatMap(line => {
    const t = line.replace(/^\s*[-*•]\s+/, '').trim()
    return t === '' ? [] : t.split(/(?<=[!;])\s+|(?<=\.)\s+(?=[A-Z0-9"'])/).map(p => p.replace(/\s+/g, ' ').trim()).filter(Boolean)
  })
  const seenText = new Set<string>(), seenKeys = new Set<string>(), out: DistilledMemoryCandidate[] = []
  for (const raw of clauses) {
    if (out.length >= 8) break
    if (raw.endsWith('?') || profileTextProblem(raw, sensitiveMemory)) continue
    const stripped = raw.replace(FILLER_RE, '').replace(/^(?:actually|correction|update)[:,]\s*/i, '').replace(/[‘’]/g, "'").trim()
    if (stripped.length < 8 || stripped.length > AUTO_NOTE_CHARS || /\b(?:for (?:now|this (?:turn|request|chat|task|answer))|hypothetically|pretend|maybe|as an example|just this once|temporarily|if i|i might|used to|right now|at the moment|tonight|this (?:morning|afternoon|evening)|in a (?:bit|minute|sec(?:ond)?))\b/i.test(stripped)) continue
    if (TRIP.test(stripped) && !DATED.test(stripped)) continue
    let kind: DistilledMemoryKind | undefined
    for (const [k, re] of RULES) {
      const m = re.exec(stripped)
      if (!m) continue
      const a = m[1]?.trim() ?? '', b = m[2]?.trim()
      if (a.length < 2 || (b !== undefined && b.length < 2)) continue
      kind = k; break
    }
    if (kind === undefined) {
      const draft = extractProfileDrafts(stripped.replace(/^I now live /i, 'I live '), 'chat', 'global', undefined, undefined, sensitiveMemory)[0]
      if (!draft) continue
      kind = draft.category === 'background' || draft.category === 'experience' ? 'fact' : 'preference'
    }
    const text = stripped
    const folded = normalizedMemory(text)
    if (seenText.has(folded)) continue
    const prefix = kind === 'preference' ? 'pref' : kind === 'playbook' ? 'pb' : 'fact'
    const key = prefix + ':' + (memoryTopic(text) ?? sha256Hex(folded).slice(0, 20))
    if (seenKeys.has(key)) continue
    seenText.add(folded); seenKeys.add(key)
    const tags: string[] = ['auto-distilled', kind]
    for (const [tag, re] of TAG_RULES) if (tags.length < 6 && re.test(text)) tags.push(tag)
    out.push({ key, kind, text, tags, source: 'observed' })
  }
  return out
}

const trunc = (t: string, max = 140): string => clipText(t, max)

function boundUtf8(text: string, maxBytes: number): string {
  if (Buffer.byteLength(text) <= maxBytes) return text
  const suffix = '\n… (briefing truncated to fit byte budget)'
  const budget = Math.max(0, maxBytes - Buffer.byteLength(suffix))
  let out = ''
  for (const ch of text) { if (Buffer.byteLength(out + ch) > budget) break; out += ch }
  return `${out.trimEnd()}${suffix}`
}

/** Grounded executive briefing across Fleet, Satraps, Jobs, World Watchers, and Inbox. */
export function composeExecutiveBriefing(input: ExecutiveBriefingInput): ExecutiveBriefing {
  const date = new Date(Number.isFinite(input.now) ? input.now : Date.now()).toISOString().slice(0, 10)
  const healthy = input.workspaces.filter(w => ['online', 'healthy', 'ok', 'connected'].includes(w.health))
  const degraded = input.workspaces.length - healthy.length
  const totalActiveTasks = input.workspaces.reduce((s, w) => s + (w.activeTasks ?? 0), 0)
  const activeDots = input.dots.filter(d => d.status === 'active'), pausedDots = input.dots.filter(d => d.status === 'paused')
  const retiredDots = input.dots.filter(d => d.status === 'retired')
  const totalSilentTicks = input.dots.reduce((s, d) => s + d.silentTicks, 0)
  const totalWakes = input.dots.reduce((s, d) => s + d.wakeCount, 0)
  const openJobs = input.jobs.filter(j => j.status === 'open' || j.status === 'running' || j.status === 'verifying')
  const blockedJobs = openJobs.filter(j => (j.blockedBy?.length ?? 0) > 0)
  const escalatedJobs = input.jobs.filter(j => j.status === 'escalated'), doneJobs = input.jobs.filter(j => j.status === 'done')
  const enabledW = input.watches.filter(w => w.enabled), changedW = input.watches.filter(w => w.changeCount > 0)
  const errorW = input.watches.filter(w => w.lastError !== null && w.lastError.trim() !== '')
  const unread = input.inbox.filter(i => !i.read), alerts = unread.filter(i => i.kind === 'alert' || i.kind === 'decision')
  const readInbox = input.inbox.filter(i => i.read)

  const attn = degraded + escalatedJobs.length + errorW.length + alerts.length
  const title = attn > 0 ? `Executive Briefing (${date}) — ${attn} item${attn === 1 ? '' : 's'} need attention` : `Executive Briefing (${date}) — All systems nominal`

  const lines: string[] = [
    `# ${title}`, `Owner: ${input.owner}`, '',
    `## Fleet (${healthy.length}/${input.workspaces.length} healthy, ${totalActiveTasks} active tasks)`,
    ...(input.workspaces.length === 0 ? ['- No connected workspaces.'] : input.workspaces.slice(0, 12).map(w =>
      `- ${w.label} (${w.id}): ${w.health}${w.activeTasks && w.activeTasks > 0 ? `, ${w.activeTasks} active task(s)` : ''}`)),
    '', `## Satraps (${activeDots.length} active, ${pausedDots.length} paused, ${totalSilentTicks} silent ticks, ${totalWakes} wakes)`,
    ...(activeDots.length + pausedDots.length === 0 ? ['- No active or paused Satraps.'] : [...activeDots, ...pausedDots].slice(0, 12).map(d =>
      `- ${d.name} [${d.status}]: ${d.lastOutcome ?? 'no runs yet'} (${d.silentTicks} silent, ${d.wakeCount} wakes)${d.lastSummary ? ` — ${trunc(d.lastSummary, 100)}` : ''}`)),
    '', `## Jobs (${openJobs.length} active, ${blockedJobs.length} blocked, ${escalatedJobs.length} escalated, ${doneJobs.length} done)`,
    ...(openJobs.length + escalatedJobs.length === 0 ? ['- No open or escalated jobs.'] : [...escalatedJobs, ...openJobs].slice(0, 12).map(j =>
      `- ${j.id} [${j.status} ${j.attempt}/${j.maxAttempts}]: ${trunc(j.objective, 110)}${j.blockedBy?.length ? ` [blocked by: ${j.blockedBy.join(', ')}]` : ''}`)),
    '', `## World Watchers (${enabledW.length}/${input.watches.length} enabled, ${changedW.length} with changes, ${errorW.length} errors)`,
    ...(input.watches.length === 0 ? ['- No world watchers configured.'] : input.watches.slice(0, 12).map(w =>
      `- ${w.name} (${w.kind}:${w.target}): ${!w.enabled ? 'disabled' : w.lastError !== null ? `error: ${trunc(w.lastError, 80)}` : `${w.changeCount} change(s)`}`)),
    '', `## Inbox (${unread.length} unread, ${input.inbox.length} recent total, ${alerts.length} alerts/decisions)`,
    ...(input.inbox.length === 0 ? ['- Inbox is empty.']
      : unread.length === 0 ? [
          `- 0 unread (${readInbox.length} recent read item${readInbox.length === 1 ? '' : 's'}):`,
          ...readInbox.slice(0, 8).map(i => `- [read · ${i.kind}] ${i.dotName}: ${trunc(i.title, 110)}`),
        ]
      : unread.slice(0, 10).map(i => `- [${i.kind}] ${i.dotName}: ${trunc(i.title, 110)}`)),
  ]

  return {
    title,
    summary: boundUtf8(lines.join('\n'), 7500),
    sections: {
      fleet: {
        total: input.workspaces.length, healthy: healthy.length, degraded, activeTasks: totalActiveTasks,
        workspaces: input.workspaces.map(w => ({ id: w.id, label: w.label, health: w.health, activeTasks: w.activeTasks ?? 0 })),
      },
      dots: {
        active: activeDots.length, paused: pausedDots.length, retired: retiredDots.length, totalSilentTicks, totalWakes,
        items: [...activeDots, ...pausedDots].map(d => ({
          id: d.id, name: d.name, status: d.status, silentTicks: d.silentTicks, wakeCount: d.wakeCount, lastOutcome: d.lastOutcome, lastSummary: d.lastSummary,
        })),
      },
      jobs: {
        open: openJobs.length, blocked: blockedJobs.length, escalated: escalatedJobs.length, done: doneJobs.length,
        items: [...escalatedJobs, ...openJobs].map(j => ({
          id: j.id, objective: j.objective, status: j.status, attempt: j.attempt, maxAttempts: j.maxAttempts, blockedBy: j.blockedBy ?? [],
        })),
      },
      watches: {
        total: input.watches.length, enabled: enabledW.length, withChanges: changedW.length, withErrors: errorW.length,
        recentChanges: changedW.map(w => ({ name: w.name, kind: w.kind, target: w.target, changeCount: w.changeCount, lastChangedAt: w.lastChangedAt })),
        errors: errorW.map(w => ({ name: w.name, kind: w.kind, target: w.target, lastError: w.lastError })),
      },
      inbox: {
        total: input.inbox.length, unread: unread.length, alerts: alerts.length,
        items: unread.slice(0, 20).map(i => ({ id: i.id, dotName: i.dotName, kind: i.kind, title: i.title, createdAt: i.createdAt })),
      },
    },
  }
}
