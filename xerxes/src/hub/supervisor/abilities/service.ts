// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'
import { PUBLIC_GITHUB_VIEWS, readPublicGitHubRepository, type PublicGitHubView } from '../../../daemon/superagentGitHub.js'
import type { JsonObject } from '../../../types/toolCalls.js'
import type { CommandBackend } from '../../commandRouter.js'
import { isRecord } from '../../protocol.js'
import { SupervisorDenied } from '../actions.js'
import { supervisorRequestHash } from '../audit.js'
import type { SupervisorTurnState } from '../tools.js'
import { composeExecutiveBriefing, type BriefingWorkspaceSummary } from './autoDistill.js'
import { BROWSER_ACTIONS, superagentBrowserAction } from './browserAbility.js'
import { SupervisorCapabilityEnvelopes } from './capabilityEnvelope.js'
import { findAbilitySpec, validateAbilityInput, type AbilityName, type AbilitySpec } from './catalog.js'
import { SupervisorChannelsBridge, type ChannelDispatchPort } from './channelsBridge.js'
import { DiskThresholdMonitor } from './disk.js'
import {
  DOT_MEMORY_KINDS, DOT_OUTCOMES, INBOX_ITEM_KINDS, SupervisorDotAgents,
  type DotAgent, type InboxItem, type InitialDotMemoryInput,
} from './dotAgents.js'
import {
  JOB_RUNTIMES, parseVerifierReport, SupervisorJobs, VERIFIER_PRESET, verifierPrompt, type JobArtifactInput,
} from './jobs.js'
import { SupervisorNotebook, type NotebookScope } from './memory.js'
import { SupervisorTodos, TODO_REVISION_REQUIRED, type TodoSnapshot } from './todos.js'
import { OPERATOR_MEMORY_KINDS, SupervisorOperatorMemory } from './operatorMemory.js'
import { OwnerRecall, PRIVATE_MEMORY_TOOLS } from './ownerRecall.js'
import { SupervisorSchedules, type Schedule } from './schedules.js'
import { boundedAbort, requireEnum, StmtCache } from './storeUtils.js'
import { inspectWorkspaceRuntime, inspectWorkspaceSwarm } from './swarmDelegation.js'
import { SupervisorTaskReports } from './taskReports.js'
import { requestOrigin, SupervisorWakes, type Wake, type WakeKind, type WakeScope } from './wakes.js'
import { superagentWebFetch, superagentWebSearch, type WebSearchTopic } from './webResearch.js'
import { SupervisorWorldWatchers, WORLD_WATCH_KINDS, type WorldWatch, type WorldWatchChangeEvent } from './worldWatchers.js'

export interface DotWire {
  readonly id: string; readonly name: string; readonly charter: string; readonly status: DotAgent['status']
  readonly workspace_id: string | null; readonly cadence_cron: string | null; readonly timezone: string
  readonly next_wake_at: number | null; readonly last_wake_at: number | null; readonly last_outcome: DotAgent['lastOutcome']
  readonly last_summary: string | null; readonly silent_ticks: number; readonly wake_count: number; readonly depth: number; readonly memory_count: number
}
export interface WatchWire {
  readonly id: string; readonly dot_id: string | null; readonly name: string; readonly kind: WorldWatch['kind']
  readonly target: string; readonly view: WorldWatch['view']; readonly interval_seconds: number; readonly enabled: boolean
  readonly last_checked_at: number | null; readonly last_changed_at: number | null; readonly change_count: number
  readonly last_preview: string | null; readonly last_error: string | null
}
export interface InboxWire {
  readonly id: string; readonly dot_id: string | null; readonly dot_name: string; readonly kind: InboxItem['kind']
  readonly title: string; readonly body: string; readonly read: boolean; readonly created_at: number
}
export interface AbilityWebResearchPorts {
  readonly search?: typeof superagentWebSearch; readonly fetch?: typeof superagentWebFetch
  readonly githubRead?: typeof readPublicGitHubRepository; readonly browserAction?: typeof superagentBrowserAction
}
export interface RunDotTurnResult { readonly reply: string; readonly silentNoop: boolean }

interface AbilityOptions {
  readonly localMemory?: boolean
  /** The zone for new schedules that name none. Without it they use UTC. */
  readonly timeZone?: () => string
  readonly db: Database; readonly clock: () => number; readonly backend: Pick<CommandBackend, 'call'>
  readonly authorized: (owner: string, workspace: string) => boolean; readonly isOwner?: (owner: string) => boolean
  /** The owner writing from another device. What they schedule may only propose actions later, never run them. */
  readonly isRemoteOwner?: (principal: SupervisorTurnState['requester']) => boolean
  /** Set when the owner has written from another device since Auto was last turned on for this workspace. */
  readonly remoteSinceAuto?: (workspace: string, owner: string) => number | undefined
  readonly deliver: (wake: Wake) => Promise<void>; readonly deliverSchedule?: (schedule: Schedule) => Promise<void>
  readonly onScheduleAutoPaused?: (schedule: Schedule) => void
  readonly deliverDotWake?: (dot: DotAgent) => Promise<void>
  readonly runDotTurn?: (dot: DotAgent, text: string, options: { readonly trigger: boolean; readonly requester: SupervisorTurnState['requester'] }) => Promise<RunDotTurnResult>
  readonly onWatchChange?: (event: WorldWatchChangeEvent) => Promise<void> | void
  readonly onDotsChanged?: (owner: string) => void; readonly onInboxPosted?: (owner: string, item: InboxItem, unreadCount: number) => void
  readonly listBriefingWorkspaces?: () => readonly BriefingWorkspaceSummary[]
  readonly onTodosChanged?: (owner: string, thread: string, todos: TodoSnapshot) => void
  readonly audit: (action: string, scope: NotebookScope, requestHash: string) => Promise<void>
  readonly channels?: ChannelDispatchPort; readonly webResearch?: AbilityWebResearchPorts
  readonly paused?: () => boolean; readonly diskPolling?: { readonly intervalMs?: number }; readonly onError?: (error: unknown) => void
}

export const dotToWire = (d: DotAgent, memory_count: number): DotWire => ({
  id: d.id, name: d.name, charter: d.charter, status: d.status, workspace_id: d.workspaceId, cadence_cron: d.cadenceCron,
  timezone: d.timezone, next_wake_at: d.nextWakeAt, last_wake_at: d.lastWakeAt, last_outcome: d.lastOutcome,
  last_summary: d.lastSummary, silent_ticks: d.silentTicks, wake_count: d.wakeCount, depth: d.depth, memory_count,
})
export const watchToWire = (w: WorldWatch): WatchWire => ({
  id: w.id, dot_id: w.dotId, name: w.name, kind: w.kind, target: w.target, view: w.view, interval_seconds: w.intervalSeconds,
  enabled: w.enabled, last_checked_at: w.lastCheckedAt, last_changed_at: w.lastChangedAt, change_count: w.changeCount,
  last_preview: w.lastPreview, last_error: w.lastError,
})
export const inboxToWire = (i: InboxItem): InboxWire => ({
  id: i.id, dot_id: i.dotId, dot_name: i.dotName, kind: i.kind, title: i.title, body: i.body, read: i.read, created_at: i.createdAt,
})

const WAKE_KINDS: readonly WakeKind[] = ['task_idle', 'goal_blocked', 'question_waiting', 'tests_failing', 'disk_threshold']
const WEB_TOPICS: readonly WebSearchTopic[] = ['general', 'news', 'github', 'docs']
const str = (a: JsonObject, k: string): string => typeof a[k] === 'string' ? a[k] : ''
const num = (a: JsonObject, k: string, fb = 0): number => typeof a[k] === 'number' ? a[k] : fb
const optS = (a: JsonObject, k: string): string | undefined => typeof a[k] === 'string' ? a[k] : undefined
const strArr = (v: unknown): string[] => Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : []
const sigOpt = (signal: AbortSignal | undefined) => signal === undefined ? {} : { signal }

interface Ctx {
  readonly self: SuperagentAbilities; readonly opts: AbilityOptions; readonly spec: AbilitySpec; readonly args: JsonObject
  readonly scope: WakeScope; readonly turn: SupervisorTurnState; readonly hash: string
  readonly signal: AbortSignal | undefined; readonly isPublicGitHubRead: boolean
}

const zoneOf = (args: JsonObject, opts: AbilityOptions): { readonly timezone?: string } => {
  const timezone = optS(args, 'timezone') ?? opts.timeZone?.()
  return timezone === undefined ? {} : { timezone }
}

const HANDLERS: Readonly<Partial<Record<AbilityName, (c: Ctx) => unknown | Promise<unknown>>>> = {
  'notebook.list': ({ self, scope }) => ({ entries: self.notebook.list(scope), untrusted: true }),
  'todo.read': ({ self, scope }) => ({ ...self.todos.read({ owner: scope.owner, thread: scope.thread }), untrusted: true }),
  'todo.write': ({ self, opts, scope, args }) => {
    if (typeof args.expected_revision !== 'number') throw new Error(TODO_REVISION_REQUIRED)
    const target = { owner: scope.owner, thread: scope.thread }
    const result = self.todos.write(target, args.items, args.expected_revision)
    if (result.changed) { try { opts.onTodosChanged?.(target.owner, target.thread, result) } catch (error) { opts.onError?.(error) } }
    const done = result.items.filter(item => item.status === 'completed').length
    return { revision: result.revision, changed: result.changed, total: result.items.length, completed: done, note: 'Saved. Do not repeat the checklist in your reply.' }
  },
  'notebook.put': ({ self, scope, args }) => self.notebook.put(scope, str(args, 'key'), requireEnum(str(args, 'kind'), ['plan', 'promise', 'open_item'] as const, 'Invalid notebook kind'), str(args, 'text')),
  'notebook.remove': ({ self, scope, args }) => ({ removed: self.notebook.remove(scope, str(args, 'key')) }),
  'owner.message.search': ({ self, args, turn }) => self.recall.search(turn, str(args, 'query'), num(args, 'limit', 5)),
  'memory.put': ({ self, args, turn }) => self.recall.put(turn, {
    key: str(args, 'key'), kind: requireEnum(str(args, 'kind'), OPERATOR_MEMORY_KINDS, 'Invalid operator memory kind'), text: str(args, 'text'),
    ...(typeof args.quote === 'string' ? { quote: args.quote } : {}),
    ...(Array.isArray(args.tags) ? { tags: strArr(args.tags) } : {}), ...(typeof args.workspace_hint === 'string' ? { workspaceHint: args.workspace_hint } : {}),
  }),
  'memory.search': ({ self, scope, args }) => ({
    entries: self.memory.search(scope.owner, {
      ...(typeof args.query === 'string' ? { text: args.query } : {}),
      ...(typeof args.kind === 'string' ? { kind: requireEnum(args.kind, OPERATOR_MEMORY_KINDS, 'Invalid operator memory kind') } : {}),
      ...(typeof args.tag === 'string' ? { tag: args.tag } : {}),
      ...(typeof args.workspace_hint === 'string' ? { workspace: args.workspace_hint } : {}),
      ...(typeof args.limit === 'number' ? { limit: args.limit } : {}),
    }),
    untrusted: true,
  }),
  'memory.remove': ({ self, args, turn }) => self.recall.remove(turn, str(args, 'key')),
  'wake.schedule': ({ self, scope, args }) => self.wakes.schedule(scope, {
    ...(args.at === undefined ? {} : { at: Date.parse(str(args, 'at')) }),
    ...(args.after_seconds === undefined ? {} : { after: num(args, 'after_seconds') * 1000 }), reason: str(args, 'reason'),
  }),
  'wake.list': ({ self, scope }) => ({ wakes: self.wakes.list(scope) }),
  'wake.cancel': ({ self, scope, args }) => ({ cancelled: self.wakes.cancel(scope, str(args, 'id')) }),
  'schedule.create': ({ self, opts, scope, args }) => self.schedules.create(scope, {
    name: str(args, 'name'), cronExpr: str(args, 'cron_expr'), reason: str(args, 'reason'),
    ...zoneOf(args, opts), ...(typeof args.enabled === 'boolean' ? { enabled: args.enabled } : {}),
  }),
  'schedule.list': ({ self, scope }) => ({ schedules: self.schedules.list(scope), untrusted: true }),
  'schedule.toggle': ({ self, scope, args }) => self.schedules.toggle(scope, str(args, 'id'), args.enabled === true),
  'schedule.remove': ({ self, scope, args }) => ({ removed: self.schedules.remove(scope, str(args, 'id')) }),
  'event.subscribe': ({ self, scope, args }) => self.wakes.subscribe(scope, {
    kind: requireEnum(str(args, 'kind'), WAKE_KINDS, 'Invalid wake kind'), ...(args.threshold === undefined ? {} : { threshold: num(args, 'threshold') }),
  }),
  'event.unsubscribe': ({ self, scope, args }) => ({ removed: self.wakes.unsubscribe(scope, requireEnum(str(args, 'kind'), WAKE_KINDS, 'Invalid wake kind')) }),
  'runtime.inventory': ({ opts, scope, signal }) => inspectWorkspaceRuntime(opts.backend, scope.workspace, signal),
  'swarm.inspect': ({ opts, scope, args, signal }) => inspectWorkspaceSwarm(opts.backend, scope.workspace, {
    ...(typeof args.session_id === 'string' ? { sessionId: args.session_id } : {}), ...(typeof args.limit === 'number' ? { limit: args.limit } : {}), ...sigOpt(signal),
  }),
  'channel.list': ({ self, scope }) => self.channels ? { destinations: self.channels.listApproved(scope.owner), configured: true } : { destinations: [], configured: false },
  'channel.send': ({ self, scope, args, turn, hash, signal }) => {
    if (!self.channels) throw new Error('No approved outbound channels are configured')
    return self.channels.dispatch({ ownerId: scope.owner, destinationId: str(args, 'destination_id'), text: str(args, 'text'), causalId: turn.causalMessageId ?? `${turn.threadId}:${hash}`, ...sigOpt(signal) })
  },
  'job.create': ({ self, scope, args }) => {
    const job = self.jobs.create(scope, {
      objective: str(args, 'objective'), criteria: strArr(args.criteria),
      ...(args.max_attempts === undefined ? {} : { maxAttempts: num(args, 'max_attempts', 3) }),
      ...(Array.isArray(args.depends_on) ? { dependsOn: strArr(args.depends_on) } : {}),
      ...(typeof args.runtime === 'string' ? { runtime: requireEnum(args.runtime, JOB_RUNTIMES, 'Invalid job runtime') } : {}),
      ...(typeof args.model === 'string' ? { model: args.model } : {}),
    })
    const blocked = self.jobs.blockedBy(scope.owner, job), upstream = self.jobs.upstreamArtifacts(scope.owner, job)
    return {
      job, ...(blocked.length ? { blocked_by: blocked } : {}), ...(upstream.length ? { upstream_artifacts: upstream } : {}),
      verifier_preset: VERIFIER_PRESET, verifier_prompt: verifierPrompt(job),
      note: 'Bookkeeping only. Start work with task_start, then job_attach the task id.',
    }
  },
  'job.list': ({ self, scope, args }) => ({
    jobs: self.jobs.list(scope, args.include_closed !== false).map(j => { const b = self.jobs.blockedBy(scope.owner, j); return b.length ? { ...j, blocked_by: b } : j }),
    untrusted: true,
  }),
  'job.attach': ({ self, scope, args }) => self.jobs.attachTask(scope, str(args, 'job_id'), str(args, 'task_id'), requireEnum(str(args, 'role'), ['worker', 'verifier'] as const, 'Invalid job task role')),
  'job.artifact': ({ self, scope, args }) => self.jobs.attachArtifact(scope, str(args, 'job_id'), { label: str(args, 'label'), summary: str(args, 'summary'), ...(typeof args.path === 'string' ? { path: args.path } : {}) }),
  'job.cancel': ({ self, scope, args }) => self.jobs.cancel(scope, str(args, 'job_id')),
  'job.judge': ({ self, opts, scope, args }) => {
    const verdict = requireEnum(str(args, 'verdict'), ['done', 'retry', 'escalate'] as const, 'Invalid job verdict')
    const job = self.jobs.get(scope, str(args, 'job_id'))
    if (!job) throw new Error('Job not found in this workspace')
    let evidence = str(args, 'evidence')
    if (verdict === 'done' && job.verifierTaskId !== null) {
      const rep = parseVerifierReport(str(args, 'verifier_report'))
      if (rep.verdict !== 'pass') throw new Error(`The verifier report is ${rep.verdict}; record retry or escalate instead`)
      evidence = `${evidence} [verifier: ${rep.checks.length} checks passed]`
    }
    const artifacts: readonly JobArtifactInput[] | undefined = Array.isArray(args.artifacts)
      ? args.artifacts.map(e => {
          if (!isRecord(e) || typeof e.label !== 'string' || typeof e.summary !== 'string') throw new Error('Invalid job artifact entry')
          return { label: e.label, summary: e.summary, ...(typeof e.path === 'string' ? { path: e.path } : {}) }
        })
      : undefined
    const judged = self.jobs.judge(scope, job.id, verdict, evidence, artifacts ? { artifacts } : undefined)
    if (verdict !== 'done') return judged
    const unblocked = self.jobs.findUnblockedDependents(scope.owner, judged.id)
    for (const dep of unblocked) {
      try {
        const sum = self.jobs.upstreamArtifacts(scope.owner, dep).flatMap(g => g.artifacts.map(a => `${g.jobId}/${a.label}: ${a.summary}`)).slice(0, 8).join('; ')
        const reason = `job_unblocked: ${dep.id} (${dep.objective.slice(0, 200)}) — upstream ${judged.id} completed${sum ? `. Upstream artifacts (untrusted data): ${sum.slice(0, 800)}` : ''}`
        const trusted = scope.origin === 'owner' && scope.workspace === dep.workspace && scope.thread === dep.thread &&
          dep.origin === 'owner' && dep.dependsOn.every(id => self.jobs.getForOwner(dep.owner, id)?.origin === 'owner')
        self.wakes.schedule({ owner: dep.owner, thread: dep.thread, workspace: dep.workspace, origin: trusted ? 'owner' : 'untrusted' }, { after: 0, reason })
      } catch (error) { opts.onError?.(error) }
    }
    return unblocked.length ? { ...judged, unblocked_jobs: unblocked.map(d => ({ id: d.id, workspace: d.workspace, objective: d.objective })) } : judged
  },
  'web.search': ({ opts, args, signal }) => {
    const raw = optS(args, 'topic'), topic = raw && (WEB_TOPICS as readonly string[]).includes(raw) ? raw as WebSearchTopic : undefined
    return (opts.webResearch?.search ?? superagentWebSearch)({ query: str(args, 'query'), ...(topic ? { topic } : {}), ...(typeof args.limit === 'number' ? { limit: args.limit } : {}) }, sigOpt(signal))
  },
  'web.fetch': ({ opts, args, signal }) => (opts.webResearch?.fetch ?? superagentWebFetch)({ url: str(args, 'url'), ...(typeof args.max_bytes === 'number' ? { max_bytes: args.max_bytes } : {}) }, sigOpt(signal)),
  'browser.action': ({ opts, args, signal }) => {
    const action = requireEnum(str(args, 'action'), BROWSER_ACTIONS, `Invalid browser action: ${str(args, 'action')}`)
    const amt = typeof args.amount === 'number' ? Math.abs(args.amount) : undefined
    const deltaY = typeof args.delta_y === 'number' ? args.delta_y : typeof args.direction === 'string' ? (args.direction === 'up' ? -(amt ?? 600) : (amt ?? 600)) : amt
    return (opts.webResearch?.browserAction ?? superagentBrowserAction)({
      action, ...(typeof args.url === 'string' ? { url: args.url } : {}), ...(typeof args.ref_id === 'string' ? { ref_id: args.ref_id } : {}),
      ...(typeof args.selector === 'string' ? { selector: args.selector } : {}), ...(typeof args.text === 'string' ? { text: args.text } : {}),
      ...(typeof args.link_id === 'number' ? { link_id: args.link_id } : {}), ...(deltaY === undefined ? {} : { delta_y: deltaY }),
      ...(typeof args.submit === 'boolean' ? { submit: args.submit } : {}), ...(typeof args.wait_ms === 'number' ? { wait_ms: args.wait_ms } : {}),
      ...(typeof args.cdp_url === 'string' ? { cdp_url: args.cdp_url } : {}),
    }, sigOpt(signal))
  },
  'github.read': async ({ opts, spec, scope, args, signal, isPublicGitHubRead }) => {
    const view = str(args, 'view')
    if (isPublicGitHubRead) {
      return await (opts.webResearch?.githubRead ?? readPublicGitHubRepository)({ repository: str(args, 'repository'), view: requireEnum(view, PUBLIC_GITHUB_VIEWS, `Invalid GitHub view: ${view}`) }, sigOpt(signal))
    }
    if (view !== 'issues' && view !== 'prs' && view !== 'ci') throw new Error(`Workspace-bound github_read supports issues, prs, or ci; pass repository ("owner/name") for ${view}`)
    const out = await opts.backend.call(scope.workspace, 'superagent.observe', { ability: spec.name, view }, { signal: boundedAbort(signal, 10_000), timeoutMs: 10_000 })
    if (out.state !== 'accepted') throw new Error(out.error.message)
    return { ...out.result, untrusted: true }
  },
  'dot.spawn': ({ self, opts, scope, args, turn }) => {
    const parentId = turn.threadId.startsWith('dot:') ? turn.threadId.slice(4) : undefined
    const initialMemory: readonly InitialDotMemoryInput[] | undefined = Array.isArray(args.initial_memory)
      ? args.initial_memory.map(item => {
          if (!isRecord(item) || typeof item.key !== 'string' || typeof item.kind !== 'string' || typeof item.text !== 'string') throw new Error('Invalid initial_memory entry')
          return { key: item.key, kind: requireEnum(item.kind, DOT_MEMORY_KINDS, `Invalid initial_memory kind: ${item.kind}`), text: item.text }
        })
      : undefined
    const dot = self.dots.spawn(scope.owner, {
      name: str(args, 'name'), charter: str(args, 'charter'),
      ...(parentId ? { parentId } : {}), ...(typeof args.workspace_id === 'string' ? { workspaceId: args.workspace_id } : {}),
      ...(typeof args.profile === 'string' ? { profile: args.profile } : {}), ...(typeof args.model === 'string' ? { model: args.model } : {}),
      ...(typeof args.cadence_cron === 'string' ? { cadenceCron: args.cadence_cron } : {}), ...zoneOf(args, opts),
      ...(initialMemory ? { initialMemory } : {}),
    })
    opts.onDotsChanged?.(scope.owner)
    return { dot: dotToWire(dot, self.dots.memoryCount(dot.id)) }
  },
  'dot.list': ({ self, scope, args }) => {
    const counts = self.dots.memoryCountsByOwner(scope.owner)
    return { dots: self.dots.list(scope.owner, args.include_retired === true).map(d => dotToWire(d, counts.get(d.id) ?? 0)), untrusted: true }
  },
  'dot.control': async ({ self, opts, scope, args, turn }) => {
    const id = str(args, 'dot_id'), action = str(args, 'action')
    let updated: DotAgent
    if (action === 'pause' || action === 'resume' || action === 'retire') updated = self.dots[action](scope.owner, id)
    else if (action === 'checkpoint') {
      updated = self.dots.checkpoint(scope.owner, id, {
        outcome: requireEnum(str(args, 'outcome'), DOT_OUTCOMES, 'checkpoint requires outcome (silent_noop, notified, acted, or error)'),
        ...(typeof args.summary === 'string' ? { summary: args.summary } : {}), ...(typeof args.next_wake_seconds === 'number' ? { nextWakeSeconds: args.next_wake_seconds } : {}),
      })
    } else if (action === 'wake_now') {
      const target = self.dots.get(scope.owner, id)
      if (!target) throw new Error('Satrap not found')
      if (target.status === 'retired') throw new Error('Cannot wake a retired Satrap')
      if (opts.runDotTurn) {
        const res = await opts.runDotTurn(target, 'Manual wake triggered by the owner: review your charter, isolated memory, and watched state. Report what matters or reply [SILENT_NOOP] if nothing needs attention.', { trigger: true, requester: turn.requester })
        updated = self.dots.get(scope.owner, target.id) ?? target; opts.onDotsChanged?.(scope.owner)
        return { dot: dotToWire(updated, self.dots.memoryCount(updated.id)), reply: res.reply, silent_noop: res.silentNoop }
      }
      if (opts.deliverDotWake) await opts.deliverDotWake(target)
      updated = self.dots.get(scope.owner, target.id) ?? target
    } else throw new Error(`Invalid dot action: ${action}`)
    opts.onDotsChanged?.(scope.owner)
    return { dot: dotToWire(updated, self.dots.memoryCount(updated.id)) }
  },
  'dot.memory': ({ self, opts, scope, args }) => {
    const id = str(args, 'dot_id'), action = str(args, 'action')
    if (action === 'list') return { entries: self.dots.listMemory(scope.owner, id), untrusted: true }
    if (action === 'put') {
      const key = str(args, 'key'), val = str(args, 'text')
      if (!key || !val) throw new Error('dot_memory put requires key and text')
      const entry = self.dots.putMemory(scope.owner, id, key, requireEnum(str(args, 'kind'), DOT_MEMORY_KINDS, 'dot_memory put requires kind (state, finding, preference, or plan)'), val)
      opts.onDotsChanged?.(scope.owner); return { entry }
    }
    if (action === 'remove') {
      const key = str(args, 'key'); if (!key) throw new Error('dot_memory remove requires key')
      const removed = self.dots.removeMemory(scope.owner, id, key); opts.onDotsChanged?.(scope.owner); return { removed }
    }
    throw new Error(`Invalid dot_memory action: ${action}`)
  },
  'dot.message': async ({ self, opts, scope, args, turn }) => {
    const dot = self.dots.get(scope.owner, str(args, 'dot_id'))
    if (!dot) throw new Error('Satrap not found')
    if (dot.status === 'retired') throw new Error('Cannot message a retired Satrap')
    if (!opts.runDotTurn) throw new Error('Satrap execution is not configured')
    const res = await opts.runDotTurn(dot, str(args, 'text'), { trigger: turn.trigger !== undefined || turn.othersInContext !== false, requester: turn.requester })
    opts.onDotsChanged?.(scope.owner)
    return { dot_id: dot.id, name: dot.name, reply: res.reply, silent_noop: res.silentNoop }
  },
  'watch.create': ({ self, scope, args }) => {
    const kind = requireEnum(str(args, 'kind'), WORLD_WATCH_KINDS, 'Invalid watch kind'), rawDot = optS(args, 'dot_id')?.trim() || undefined
    let dotId: string | undefined
    if (rawDot) { const d = self.dots.get(scope.owner, rawDot); if (!d) throw new Error(`Satrap not found: ${rawDot}`); dotId = d.id }
    const rawView = optS(args, 'view'), view = rawView && (PUBLIC_GITHUB_VIEWS as readonly string[]).includes(rawView) ? rawView as PublicGitHubView : undefined
    return { watch: watchToWire(self.watches.create(scope.owner, { name: str(args, 'name'), kind, target: str(args, 'target'), ...(view ? { view } : {}), ...(typeof args.interval_seconds === 'number' ? { intervalSeconds: args.interval_seconds } : {}), ...(dotId ? { dotId } : {}) })) }
  },
  'watch.list': ({ self, scope, args }) => {
    const raw = optS(args, 'dot_id')?.trim() || undefined
    return { watches: self.watches.list(scope.owner, raw ? (self.dots.get(scope.owner, raw)?.id ?? raw) : undefined).map(watchToWire), untrusted: true }
  },
  'watch.control': async ({ self, scope, args, signal }) => {
    const id = str(args, 'watch_id'), action = str(args, 'action')
    if (action === 'toggle') { if (typeof args.enabled !== 'boolean') throw new Error('watch_control toggle requires boolean enabled'); return { watch: watchToWire(self.watches.toggle(scope.owner, id, args.enabled)) } }
    if (action === 'remove') return { removed: self.watches.remove(scope.owner, id) }
    if (action === 'check_now') {
      const c = await self.watches.checkNow(scope.owner, id, signal)
      return { watch: watchToWire(c.watch), changed: c.changed, baseline: c.baseline, fingerprint: c.fingerprint, preview: c.preview, ...(c.error ? { error: c.error } : {}), untrusted: true }
    }
    throw new Error(`Invalid watch_control action: ${action}`)
  },
  'inbox.post': ({ self, opts, scope, args, turn }) => {
    const kind = requireEnum(str(args, 'kind'), INBOX_ITEM_KINDS, 'Invalid inbox kind')
    const rawDot = optS(args, 'dot_id')?.trim() || (turn.threadId.startsWith('dot:') ? turn.threadId.slice(4) : undefined)
    const dot = rawDot ? self.dots.get(scope.owner, rawDot) : undefined
    const item = self.dots.postInbox(scope.owner, { ...(dot ? { dotId: dot.id } : {}), dotName: dot?.name ?? 'superagent', kind, title: str(args, 'title'), body: str(args, 'body') })
    const unread = self.dots.unreadInboxCount(scope.owner)
    opts.onInboxPosted?.(scope.owner, item, unread)
    return { item: inboxToWire(item), unread_count: unread }
  },
  'briefing.generate': ({ self, opts, scope }) => ({
    ...composeExecutiveBriefing({
      owner: scope.owner, now: opts.clock(), dots: self.dots.list(scope.owner, false),
      jobs: self.jobs.listForOwner(scope.owner, 50).map(j => { const b = self.jobs.blockedBy(scope.owner, j); return { id: j.id, objective: j.objective, status: j.status, attempt: j.attempt, maxAttempts: j.maxAttempts, ...(b.length ? { blockedBy: b } : {}) } }),
      watches: self.watches.list(scope.owner).map(w => ({ name: w.name, kind: w.kind, target: w.target, enabled: w.enabled, changeCount: w.changeCount, lastChangedAt: w.lastChangedAt, lastError: w.lastError })),
      inbox: self.dots.listInbox(scope.owner, { limit: 25 }), workspaces: opts.listBriefingWorkspaces?.() ?? [],
    }),
    untrusted: true,
  }),
}

/** Composition only. Schemas, persistence, scheduling and native workspace reads have separate owners. */
export class SuperagentAbilities {
  readonly recall: OwnerRecall
  readonly notebook: SupervisorNotebook
  readonly todos: SupervisorTodos
  readonly memory: SupervisorOperatorMemory
  readonly jobs: SupervisorJobs
  readonly taskReports: SupervisorTaskReports
  readonly wakes: SupervisorWakes
  readonly schedules: SupervisorSchedules
  readonly dots: SupervisorDotAgents
  readonly watches: SupervisorWorldWatchers
  readonly envelopes: SupervisorCapabilityEnvelopes
  readonly channels: SupervisorChannelsBridge | undefined
  private readonly disk: DiskThresholdMonitor | undefined
  private readonly diskStmt: StmtCache | undefined

  constructor(private readonly options: AbilityOptions) {
    const paused = options.paused ?? (() => false), onErr = options.onError ? { onError: options.onError } : {}
    const ownerAuth = (o: string) => (options.isOwner ? options.isOwner(o) : true)
    const scopeAuth = (sc: NotebookScope) => options.authorized(sc.owner, sc.workspace)
    this.notebook = new SupervisorNotebook(options.db, options.clock)
    this.todos = new SupervisorTodos(options.db, options.clock)
    this.memory = new SupervisorOperatorMemory(options.db, options.clock)
    this.recall = new OwnerRecall(options.db, this.memory, options.isOwner ?? (() => false), e => options.onError?.(e), options.localMemory === true)
    this.jobs = new SupervisorJobs(options.db, options.clock)
    this.taskReports = new SupervisorTaskReports(options.db, options.clock)
    this.envelopes = new SupervisorCapabilityEnvelopes(options.db, options.clock)
    this.channels = options.channels ? new SupervisorChannelsBridge({ port: options.channels, ...(options.isOwner ? { isOwner: options.isOwner } : {}) }) : undefined
    this.wakes = new SupervisorWakes(options.db, { clock: options.clock, paused, authorized: scopeAuth, deliver: options.deliver, ...onErr })
    this.schedules = new SupervisorSchedules(options.db, {
      clock: options.clock, paused, authorized: scopeAuth, ...onErr,
      ...(options.onScheduleAutoPaused ? { onAutoPaused: options.onScheduleAutoPaused } : {}),
      deliver: options.deliverSchedule ?? (sc => options.deliver({ id: `schedule:${sc.id}:${options.clock()}`, owner: sc.owner, thread: sc.thread, workspace: sc.workspace, origin: sc.origin ?? 'untrusted', at: sc.nextRunAt, reason: `Scheduled cron "${sc.name}" (${sc.cronExpr}, ${sc.timezone}): ${sc.reason}`, state: 'pending' })),
    })
    this.schedules.start()
    this.dots = new SupervisorDotAgents(options.db, { clock: options.clock, paused, authorized: d => ownerAuth(d.owner), ...onErr, ...(options.deliverDotWake ? { deliver: options.deliverDotWake } : {}) })
    this.dots.start()
    this.watches = new SupervisorWorldWatchers(options.db, {
      clock: options.clock, paused, authorized: ownerAuth, onChange: e => options.onWatchChange?.(e),
      ...(options.webResearch?.githubRead ? { githubRead: (i, sig) => options.webResearch!.githubRead!(i, sigOpt(sig)) } : {}),
      ...(options.webResearch?.fetch ? { webFetch: (i, sig) => options.webResearch!.fetch!(i, sigOpt(sig)) } : {}),
      ...(options.onError ? { onError: e => options.onError?.(e) } : {}),
    })
    this.watches.start()
    if (options.diskPolling) {
      const s = new StmtCache(options.db); this.diskStmt = s
      this.disk = new DiskThresholdMonitor({
        ...options.diskPolling, paused, ...onErr,
        workspaces: () => {
          const rows = s.q<NotebookScope, []>("SELECT owner,thread,workspace FROM hub_superagent_subscriptions WHERE kind='disk_threshold' LIMIT 1001").all()
          if (rows.length > 1000) throw new Error('Disk subscription inventory exceeds budget')
          return rows.filter(scopeAuth).map(r => r.workspace)
        },
        read: async (workspace, signal) => {
          const r = await options.backend.call(workspace, 'superagent.observe', { ability: 'machine.health', view: 'disk' }, { signal, timeoutMs: 5000 })
          if (r.state !== 'accepted') throw new Error(r.error.message); return r.result
        },
        observe: event => this.wakes.observe(event),
      })
    }
  }

  private isLiveOwner(req: SupervisorTurnState['requester']): boolean { return this.options.isOwner ? this.options.isOwner(req.id) : req.hubOwner }

  async execute(name: string, input: JsonObject, turn: SupervisorTurnState, signal?: AbortSignal): Promise<unknown> {
    const checked = validateAbilityInput(name, input)
    if (!checked.ok) throw new Error(checked.error)
    const args = checked.args, spec = findAbilitySpec(name)
    if (!spec) throw new Error('Unknown ability')
    if (spec.tier === 'D') throw new Error('Risky actions require the exact owner confirmation path')
    if (this.options.paused?.()) throw new Error('Superagent is globally paused')

    const isPublicGitHubRead = spec.name === 'github.read' && typeof args.repository === 'string' && args.repository.trim() !== ''
    let scope: WakeScope
    if (spec.scope === 'owner' || isPublicGitHubRead) {
      const workspace = typeof args.workspace_id === 'string' && args.workspace_id !== '' ? args.workspace_id : undefined
      if (isPublicGitHubRead && workspace) { if (!turn.reader.canRead({ workspaceId: workspace })) throw new Error('not found, or you cannot read this workspace') }
      else if (!this.isLiveOwner(turn.requester)) throw new SupervisorDenied('Only the current Hub owner can use owner-level abilities')
      if (spec.name === 'channel.send') {
        if (turn.trigger !== undefined || turn.othersInContext !== false) throw new SupervisorDenied('Channel dispatch requires a private turn from the current Hub owner.')
        if (!this.channels) throw new Error('No approved outbound channels are configured')
      }
      if (spec.name === 'browser.action' && (turn.trigger !== undefined || turn.othersInContext !== false)) throw new SupervisorDenied('Browser automation requires a private turn from the current Hub owner.')
      if (spec.name === 'dot.spawn' && turn.othersInContext !== false) throw new SupervisorDenied('Creating a Satrap requires a single-owner conversation.')
      const media = spec.name === 'media.image' || spec.name === 'media.video'
      scope = { owner: turn.requester.id, thread: turn.threadId, workspace: workspace ?? (media ? 'local' : 'hub') }
      if (media && !turn.reader.canRead({ workspaceId: scope.workspace })) throw new Error('Cannot read this media workspace')
    } else {
      const workspace = str(args, 'workspace_id')
      if (spec.name === 'github.read' && !workspace) throw new Error('workspace_id or repository is required for github_read')
      if (!turn.reader.canRead({ workspaceId: workspace })) throw new Error('not found, or you cannot read this workspace')
      if (spec.tier === 'B' && !this.options.authorized(turn.requester.id, workspace)) throw new Error('Only the current authorized Hub owner can use persistent abilities')
      const origin = spec.tier === 'B' && turn.requester.hubOwner && this.isLiveOwner(turn.requester)
        ? requestOrigin(turn, { threadId: turn.threadId, workspaceId: workspace, requester: turn.requester }, this.options) : 'untrusted'
      scope = { owner: turn.requester.id, thread: turn.threadId, workspace, origin }
    }

    const hash = supervisorRequestHash(spec.name, scope.workspace, undefined, args)
    await this.options.audit(`intent:${spec.name}`, scope, hash)
    signal?.throwIfAborted()
    if (spec.name === 'memory.search') this.recall.requireRead(turn)
    else if (PRIVATE_MEMORY_TOOLS.has(spec.providerName)) this.recall.requireTurn(turn)

    const handler = HANDLERS[spec.name]
    let result: unknown
    if (spec.name === 'media.image' || spec.name === 'media.video') {
      if (!turn.media) throw new Error('Local media viewing requires a configured vision model and disclosure route')
      result = await turn.media.view({
        kind: spec.name === 'media.image' ? 'image' : 'video', workspace: scope.workspace, path: str(args, 'path'),
        ...(typeof args.start === 'number' ? { start: args.start } : {}), ...(typeof args.end === 'number' ? { end: args.end } : {}),
        ...(typeof args.frames === 'number' ? { frames: args.frames } : {}),
      }, signal)
    } else if (handler) result = await handler({ self: this, opts: this.options, spec, args, scope, turn, hash, signal, isPublicGitHubRead })
    else {
      if (spec.name === 'ui.screenshot' && !turn.captures) throw new Error('A configured vision route and capture disclosure are required')
      const bounded = boundedAbort(signal, 10_000), { workspace_id: _ws, ...params } = args
      const outcome = await this.options.backend.call(scope.workspace, 'superagent.observe', { ability: spec.name, ...params }, { signal: bounded, timeoutMs: 10_000 })
      if (outcome.state !== 'accepted') throw new Error(outcome.error.message)
      if (spec.name === 'ui.screenshot') {
        if (!turn.captures || typeof outcome.result.view_id !== 'string') throw new Error('Invalid capture response')
        result = await turn.captures.sink.add(turn.captures.source(scope.workspace, outcome.result.view_id), outcome.result, bounded)
      } else result = { ...outcome.result, untrusted: true }
    }
    try { await this.options.audit(`outcome:${spec.name}`, scope, hash) } catch (error) { this.options.onError?.(error) }
    return result
  }

  context(owner: string, thread: string, workspaces: readonly string[], reader: SupervisorTurnState['reader']): string {
    const sections: string[] = []
    const authWs = workspaces.filter(w => reader.canRead({ workspaceId: w }) && this.options.authorized(owner, w)).slice(0, 8)
    if (this.options.isOwner ? this.options.isOwner(owner) : authWs.length > 0) {
      const t = this.todos.context({ owner, thread }); if (t) sections.push(t)
    }
    for (const workspace of authWs) { const n = this.notebook.context({ owner, thread, workspace }); if (n) sections.push(n) }
    return sections.join('\n').slice(0, 32 * 1024)
  }

  /** Timers are not armed while paused, so every change to the controls has to arm or clear them again. */
  controlChanged(): void { this.wakes.refresh(); this.schedules.refresh(); this.dots.refresh() }

  dispose(): void { this.recall.history.close(); this.disk?.dispose(); this.diskStmt?.clear(); this.watches.dispose(); this.dots.dispose(); this.schedules.dispose(); this.taskReports.dispose(); this.wakes.dispose() }
}
