// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'
import { readPublicGitHubRepository, PUBLIC_GITHUB_VIEWS, type PublicGitHubView } from '../../../daemon/superagentGitHub.js'
import type { JsonObject } from '../../../types/toolCalls.js'
import type { CommandBackend } from '../../commandRouter.js'
import { isRecord } from '../../protocol.js'
import { SupervisorDenied } from '../actions.js'
import { supervisorRequestHash } from '../audit.js'
import type { SupervisorTurnState } from '../tools.js'
import { composeExecutiveBriefing, type BriefingWorkspaceSummary } from './autoDistill.js'
import { BROWSER_ACTIONS, superagentBrowserAction, type BrowserActionName } from './browserAbility.js'
import { SupervisorCapabilityEnvelopes } from './capabilityEnvelope.js'
import { ABILITY_SPECS, validateAbilityInput } from './catalog.js'
import { SupervisorChannelsBridge, type ChannelDispatchPort } from './channelsBridge.js'
import { DiskThresholdMonitor } from './disk.js'
import {
  DOT_MEMORY_KINDS,
  DOT_OUTCOMES,
  INBOX_ITEM_KINDS,
  SupervisorDotAgents,
  type DotAgent,
  type DotMemoryKind,
  type DotOutcome,
  type InboxItem,
  type InboxItemKind,
  type InitialDotMemoryInput,
} from './dotAgents.js'
import {
  JOB_RUNTIMES, SupervisorJobs, parseVerifierReport, verifierPrompt, VERIFIER_PRESET,
  type JobArtifactInput, type JobRuntime,
} from './jobs.js'
import { SupervisorNotebook, type NotebookScope } from './memory.js'
import { SupervisorOperatorMemory, type OperatorMemoryKind } from './operatorMemory.js'
import { SupervisorSchedules, type Schedule } from './schedules.js'
import { inspectWorkspaceRuntime, inspectWorkspaceSwarm } from './swarmDelegation.js'
import { SupervisorWakes, type Wake, type WakeKind } from './wakes.js'
import { superagentWebFetch, superagentWebSearch, type WebSearchTopic } from './webResearch.js'
import {
  SupervisorWorldWatchers,
  WORLD_WATCH_KINDS,
  type WorldWatch,
  type WorldWatchChangeEvent,
  type WorldWatchKind,
} from './worldWatchers.js'

export interface DotWire {
  readonly id: string
  readonly name: string
  readonly charter: string
  readonly status: DotAgent['status']
  readonly workspace_id: string | null
  readonly cadence_cron: string | null
  readonly timezone: string
  readonly next_wake_at: number | null
  readonly last_wake_at: number | null
  readonly last_outcome: DotAgent['lastOutcome']
  readonly last_summary: string | null
  readonly silent_ticks: number
  readonly wake_count: number
  readonly depth: number
  readonly memory_count: number
}

export interface WatchWire {
  readonly id: string
  readonly dot_id: string | null
  readonly name: string
  readonly kind: WorldWatch['kind']
  readonly target: string
  readonly view: WorldWatch['view']
  readonly interval_seconds: number
  readonly enabled: boolean
  readonly last_checked_at: number | null
  readonly last_changed_at: number | null
  readonly change_count: number
  readonly last_preview: string | null
  readonly last_error: string | null
}

export interface InboxWire {
  readonly id: string
  readonly dot_id: string | null
  readonly dot_name: string
  readonly kind: InboxItem['kind']
  readonly title: string
  readonly body: string
  readonly read: boolean
  readonly created_at: number
}

export function dotToWire(dot: DotAgent, memoryCount: number): DotWire {
  return {
    id: dot.id,
    name: dot.name,
    charter: dot.charter,
    status: dot.status,
    workspace_id: dot.workspaceId,
    cadence_cron: dot.cadenceCron,
    timezone: dot.timezone,
    next_wake_at: dot.nextWakeAt,
    last_wake_at: dot.lastWakeAt,
    last_outcome: dot.lastOutcome,
    last_summary: dot.lastSummary,
    silent_ticks: dot.silentTicks,
    wake_count: dot.wakeCount,
    depth: dot.depth,
    memory_count: memoryCount,
  }
}

export function watchToWire(watch: WorldWatch): WatchWire {
  return {
    id: watch.id,
    dot_id: watch.dotId,
    name: watch.name,
    kind: watch.kind,
    target: watch.target,
    view: watch.view,
    interval_seconds: watch.intervalSeconds,
    enabled: watch.enabled,
    last_checked_at: watch.lastCheckedAt,
    last_changed_at: watch.lastChangedAt,
    change_count: watch.changeCount,
    last_preview: watch.lastPreview,
    last_error: watch.lastError,
  }
}

export function inboxToWire(item: InboxItem): InboxWire {
  return {
    id: item.id,
    dot_id: item.dotId,
    dot_name: item.dotName,
    kind: item.kind,
    title: item.title,
    body: item.body,
    read: item.read,
    created_at: item.createdAt,
  }
}

export interface AbilityWebResearchPorts {
  readonly search?: typeof superagentWebSearch
  readonly fetch?: typeof superagentWebFetch
  readonly githubRead?: typeof readPublicGitHubRepository
  readonly browserAction?: typeof superagentBrowserAction
}

export interface RunDotTurnResult {
  readonly reply: string
  readonly silentNoop: boolean
}

interface AbilityOptions {
  readonly db: Database
  readonly clock: () => number
  readonly backend: Pick<CommandBackend, 'call'>
  readonly authorized: (owner: string, workspace: string) => boolean
  readonly isOwner?: (owner: string) => boolean
  readonly deliver: (wake: Wake) => Promise<void>
  readonly deliverSchedule?: (schedule: Schedule) => Promise<void>
  readonly deliverDotWake?: (dot: DotAgent) => Promise<void>
  readonly runDotTurn?: (
    dot: DotAgent,
    text: string,
    options: { readonly trigger: boolean; readonly requester: SupervisorTurnState['requester'] },
  ) => Promise<RunDotTurnResult>
  readonly onWatchChange?: (event: WorldWatchChangeEvent) => Promise<void> | void
  readonly onDotsChanged?: (owner: string) => void
  readonly onInboxPosted?: (owner: string, item: InboxItem, unreadCount: number) => void
  readonly listBriefingWorkspaces?: () => readonly BriefingWorkspaceSummary[]
  readonly audit: (action: string, scope: NotebookScope, requestHash: string) => Promise<void>
  readonly channels?: ChannelDispatchPort
  readonly webResearch?: AbilityWebResearchPorts
  readonly paused?: () => boolean
  readonly diskPolling?: { readonly intervalMs?: number }
  readonly onError?: (error: unknown) => void
}

/** Composition only. Schemas, persistence, scheduling and native workspace reads have separate owners. */
export class SuperagentAbilities {
  readonly notebook: SupervisorNotebook
  readonly memory: SupervisorOperatorMemory
  readonly jobs: SupervisorJobs
  readonly wakes: SupervisorWakes
  readonly schedules: SupervisorSchedules
  readonly dots: SupervisorDotAgents
  readonly watches: SupervisorWorldWatchers
  readonly envelopes: SupervisorCapabilityEnvelopes
  readonly channels: SupervisorChannelsBridge | undefined
  private readonly disk: DiskThresholdMonitor | undefined
  constructor(private readonly options: AbilityOptions) {
    this.notebook = new SupervisorNotebook(options.db, options.clock)
    this.memory = new SupervisorOperatorMemory(options.db, options.clock)
    this.jobs = new SupervisorJobs(options.db, options.clock)
    this.envelopes = new SupervisorCapabilityEnvelopes(options.db, options.clock)
    this.channels = options.channels === undefined ? undefined : new SupervisorChannelsBridge({
      port: options.channels,
      ...(options.isOwner === undefined ? {} : { isOwner: options.isOwner }),
    })
    this.wakes = new SupervisorWakes(options.db, { clock: options.clock, paused: options.paused ?? (() => false),
      authorized: scope => options.authorized(scope.owner, scope.workspace), deliver: options.deliver,
      ...(options.onError === undefined ? {} : { onError: options.onError }) })
    this.schedules = new SupervisorSchedules(options.db, {
      clock: options.clock,
      paused: options.paused ?? (() => false),
      authorized: scope => options.authorized(scope.owner, scope.workspace),
      deliver: options.deliverSchedule ?? (schedule => options.deliver({
        id: `schedule:${schedule.id}:${options.clock()}`,
        owner: schedule.owner,
        thread: schedule.thread,
        workspace: schedule.workspace,
        at: schedule.nextRunAt,
        reason: `Scheduled cron "${schedule.name}" (${schedule.cronExpr}, ${schedule.timezone}): ${schedule.reason}`,
        state: 'pending',
      })),
      ...(options.onError === undefined ? {} : { onError: options.onError }),
    })
    this.schedules.start()
    this.dots = new SupervisorDotAgents(options.db, {
      clock: options.clock,
      paused: options.paused ?? (() => false),
      authorized: dot => (options.isOwner !== undefined ? options.isOwner(dot.owner) : true),
      ...(options.deliverDotWake === undefined ? {} : { deliver: options.deliverDotWake }),
      ...(options.onError === undefined ? {} : { onError: options.onError }),
    })
    this.dots.start()
    this.watches = new SupervisorWorldWatchers(options.db, {
      clock: options.clock,
      paused: options.paused ?? (() => false),
      authorized: owner => (options.isOwner !== undefined ? options.isOwner(owner) : true),
      onChange: event => options.onWatchChange?.(event),
      ...(options.webResearch?.githubRead === undefined ? {} : {
        githubRead: (input, signal) => options.webResearch!.githubRead!(input, { ...(signal === undefined ? {} : { signal }) }),
      }),
      ...(options.webResearch?.fetch === undefined ? {} : {
        webFetch: (input, signal) => options.webResearch!.fetch!(input, { ...(signal === undefined ? {} : { signal }) }),
      }),
      ...(options.onError === undefined ? {} : { onError: error => options.onError?.(error) }),
    })
    this.watches.start()
    this.disk = options.diskPolling === undefined ? undefined : new DiskThresholdMonitor({
      ...options.diskPolling, paused: options.paused ?? (() => false),
      workspaces: () => {
        const rows = options.db.query<NotebookScope, []>("SELECT owner,thread,workspace FROM hub_superagent_subscriptions WHERE kind='disk_threshold' LIMIT 1001").all()
        if (rows.length > 1000) throw new Error('Disk subscription inventory exceeds budget')
        return rows.filter(scope => options.authorized(scope.owner, scope.workspace)).map(scope => scope.workspace)
      },
      read: async (workspace, signal) => {
        const result = await options.backend.call(workspace, 'superagent.observe', { ability: 'machine.health', view: 'disk' }, { signal, timeoutMs: 5000 })
        if (result.state !== 'accepted') throw new Error(result.error.message)
        return result.result
      },
      observe: event => this.wakes.observe(event),
      ...(options.onError === undefined ? {} : { onError: options.onError }),
    })
  }

  private isLiveOwner(requester: SupervisorTurnState['requester']): boolean {
    return this.options.isOwner !== undefined ? this.options.isOwner(requester.id) : requester.hubOwner
  }

  async execute(name: string, input: JsonObject, turn: SupervisorTurnState, signal?: AbortSignal): Promise<unknown> {
    const checked = validateAbilityInput(name, input)
    if (!checked.ok) throw new Error(checked.error)
    const args = checked.args
    const spec = ABILITY_SPECS.find(item => item.name === name || item.providerName === name)
    if (spec === undefined) throw new Error('Unknown ability')
    if (spec.tier === 'D') throw new Error('Risky actions require the exact owner confirmation path')
    if (this.options.paused?.()) throw new Error('Superagent is globally paused')
    let scope: NotebookScope
    const isPublicGitHubRead =
      spec.name === 'github.read' &&
      typeof args.repository === 'string' &&
      args.repository.trim() !== ''
    if (spec.scope === 'owner' || isPublicGitHubRead) {
      const workspace = typeof args.workspace_id === 'string' && args.workspace_id !== '' ? args.workspace_id : undefined
      if (isPublicGitHubRead && workspace !== undefined) {
        if (!turn.reader.canRead({ workspaceId: workspace })) {
          throw new Error('not found, or you cannot read this workspace')
        }
      } else if (!this.isLiveOwner(turn.requester)) {
        throw new SupervisorDenied('Only the current Hub owner can use owner-level abilities')
      }
      if (spec.name === 'channel.send') {
        if (turn.trigger !== undefined || turn.othersInContext !== false) {
          throw new SupervisorDenied('Channel dispatch requires a private turn from the current Hub owner.')
        }
        if (this.channels === undefined) throw new Error('No approved outbound channels are configured')
      }
      if (spec.name === 'browser.action') {
        if (turn.trigger !== undefined || turn.othersInContext !== false) {
          throw new SupervisorDenied('Browser automation requires a private turn from the current Hub owner.')
        }
      }
      if (spec.name === 'dot.spawn' && turn.othersInContext !== false) {
        throw new SupervisorDenied('Spawning a child Dot requires a single-owner conversation.')
      }
      scope = { owner: turn.requester.id, thread: turn.threadId, workspace: workspace ?? 'hub' }
    } else {
      const workspace = typeof args.workspace_id === 'string' ? args.workspace_id : ''
      if (spec.name === 'github.read' && workspace === '') {
        throw new Error('workspace_id or repository is required for github_read')
      }
      if (!turn.reader.canRead({ workspaceId: workspace })) throw new Error('not found, or you cannot read this workspace')
      if (spec.tier === 'B' && !this.options.authorized(turn.requester.id, workspace)) throw new Error('Only the current authorized Hub owner can use persistent abilities')
      scope = { owner: turn.requester.id, thread: turn.threadId, workspace }
    }
    const hash = supervisorRequestHash(spec.name, scope.workspace, undefined, args)
    await this.options.audit(`intent:${spec.name}`, scope, hash)
    signal?.throwIfAborted()
    let result: unknown
    const text = (key: string, fallback = ''): string => typeof args[key] === 'string' ? args[key] : fallback
    const number = (key: string, fallback: number): number => typeof args[key] === 'number' ? args[key] : fallback
    switch (spec.name) {
      case 'notebook.list': result = { entries: this.notebook.list(scope), untrusted: true }; break
      case 'notebook.put': {
        const kind = text('kind')
        if (kind !== 'plan' && kind !== 'promise' && kind !== 'open_item') throw new Error('Invalid notebook kind')
        result = this.notebook.put(scope, text('key'), kind, text('text')); break
      }
      case 'notebook.remove': result = { removed: this.notebook.remove(scope, text('key')) }; break
      case 'memory.put': {
        const tags = Array.isArray(args.tags) ? args.tags.filter((item): item is string => typeof item === 'string') : undefined
        const workspaceHint = typeof args.workspace_hint === 'string' ? args.workspace_hint : undefined
        result = this.memory.put(scope.owner, {
          key: text('key'),
          kind: operatorMemoryKind(text('kind')),
          text: text('text'),
          ...(tags === undefined ? {} : { tags }),
          ...(workspaceHint === undefined ? {} : { workspaceHint }),
          source: turn.trigger === undefined ? 'owner' : 'observed',
        })
        break
      }
      case 'memory.search': {
        result = {
          entries: this.memory.search(scope.owner, {
            ...(typeof args.query === 'string' ? { text: args.query } : {}),
            ...(typeof args.kind === 'string' ? { kind: operatorMemoryKind(args.kind) } : {}),
            ...(typeof args.tag === 'string' ? { tag: args.tag } : {}),
            ...(typeof args.workspace_hint === 'string' ? { workspace: args.workspace_hint } : {}),
            ...(typeof args.limit === 'number' ? { limit: args.limit } : {}),
          }),
          untrusted: true,
        }
        break
      }
      case 'memory.remove': result = { removed: this.memory.remove(scope.owner, text('key')) }; break
      case 'wake.schedule': result = this.wakes.schedule(scope, {
        ...(args.at === undefined ? {} : { at: Date.parse(text('at')) }),
        ...(args.after_seconds === undefined ? {} : { after: number('after_seconds', 0) * 1000 }), reason: text('reason'),
      }); break
      case 'wake.list': result = { wakes: this.wakes.list(scope) }; break
      case 'wake.cancel': result = { cancelled: this.wakes.cancel(scope, text('id')) }; break
      case 'schedule.create': {
        result = this.schedules.create(scope, {
          name: text('name'),
          cronExpr: text('cron_expr'),
          ...(typeof args.timezone === 'string' ? { timezone: args.timezone } : {}),
          reason: text('reason'),
          ...(typeof args.enabled === 'boolean' ? { enabled: args.enabled } : {}),
        })
        break
      }
      case 'schedule.list': result = { schedules: this.schedules.list(scope), untrusted: true }; break
      case 'schedule.toggle': result = this.schedules.toggle(scope, text('id'), args.enabled === true); break
      case 'schedule.remove': result = { removed: this.schedules.remove(scope, text('id')) }; break
      case 'event.subscribe': result = this.wakes.subscribe(scope, { kind: wakeKind(text('kind')),
        ...(args.threshold === undefined ? {} : { threshold: number('threshold', 0) }) }); break
      case 'event.unsubscribe': result = { removed: this.wakes.unsubscribe(scope, wakeKind(text('kind'))) }; break
      case 'runtime.inventory': result = await inspectWorkspaceRuntime(this.options.backend, scope.workspace, signal); break
      case 'swarm.inspect': {
        result = await inspectWorkspaceSwarm(this.options.backend, scope.workspace, {
          ...(typeof args.session_id === 'string' ? { sessionId: args.session_id } : {}),
          ...(typeof args.limit === 'number' ? { limit: args.limit } : {}),
          ...(signal === undefined ? {} : { signal }),
        })
        break
      }
      case 'channel.list': {
        result = this.channels === undefined
          ? { destinations: [], configured: false }
          : { destinations: this.channels.listApproved(scope.owner), configured: true }
        break
      }
      case 'channel.send': {
        if (this.channels === undefined) throw new Error('No approved outbound channels are configured')
        const causalId = turn.causalMessageId ?? `${turn.threadId}:${hash}`
        result = await this.channels.dispatch({
          ownerId: scope.owner,
          destinationId: text('destination_id'),
          text: text('text'),
          causalId,
          ...(signal === undefined ? {} : { signal }),
        })
        break
      }
      case 'job.create': {
        const criteria = Array.isArray(args.criteria) ? args.criteria.filter((item): item is string => typeof item === 'string') : []
        const dependsOn = Array.isArray(args.depends_on) ? args.depends_on.filter((item): item is string => typeof item === 'string') : undefined
        const runtime = typeof args.runtime === 'string' ? jobRuntime(args.runtime) : undefined
        const model = typeof args.model === 'string' ? args.model : undefined
        const job = this.jobs.create(scope, {
          objective: text('objective'),
          criteria,
          ...(args.max_attempts === undefined ? {} : { maxAttempts: number('max_attempts', 3) }),
          ...(dependsOn === undefined ? {} : { dependsOn }),
          ...(runtime === undefined ? {} : { runtime }),
          ...(model === undefined ? {} : { model }),
        })
        const blockedBy = this.jobs.blockedBy(scope.owner, job)
        const upstream = this.jobs.upstreamArtifacts(scope.owner, job)
        result = {
          job,
          ...(blockedBy.length === 0 ? {} : { blocked_by: blockedBy }),
          ...(upstream.length === 0 ? {} : { upstream_artifacts: upstream }),
          verifier_preset: VERIFIER_PRESET,
          verifier_prompt: verifierPrompt(job),
          note: 'Bookkeeping only. Start work with task_start, then job_attach the task id.',
        }
        break
      }
      case 'job.list': {
        const jobs = this.jobs.list(scope, args.include_closed !== false).map(job => {
          const blockedBy = this.jobs.blockedBy(scope.owner, job)
          return blockedBy.length === 0 ? job : { ...job, blocked_by: blockedBy }
        })
        result = { jobs, untrusted: true }
        break
      }
      case 'job.attach': {
        const role = text('role')
        if (role !== 'worker' && role !== 'verifier') throw new Error('Invalid job task role')
        result = this.jobs.attachTask(scope, text('job_id'), text('task_id'), role); break
      }
      case 'job.artifact': {
        result = this.jobs.attachArtifact(scope, text('job_id'), {
          label: text('label'),
          summary: text('summary'),
          ...(typeof args.path === 'string' ? { path: args.path } : {}),
        })
        break
      }
      case 'job.judge': {
        const verdict = text('verdict')
        if (verdict !== 'done' && verdict !== 'retry' && verdict !== 'escalate') throw new Error('Invalid job verdict')
        const job = this.jobs.get(scope, text('job_id'))
        if (job === undefined) throw new Error('Job not found in this workspace')
        let evidence = text('evidence')
        if (verdict === 'done' && job.verifierTaskId !== null) {
          // A job that has a verifier is only done on the verifier's passing report, never on the model's say-so.
          const report = parseVerifierReport(text('verifier_report'))
          if (report.verdict !== 'pass') throw new Error(`The verifier report is ${report.verdict}; record retry or escalate instead`)
          evidence = `${evidence} [verifier: ${report.checks.length} checks passed]`
        }
        const artifacts = parseArtifactInputs(args.artifacts)
        const judged = this.jobs.judge(scope, job.id, verdict, evidence, artifacts === undefined ? undefined : { artifacts })
        if (verdict === 'done') {
          const unblocked = this.jobs.findUnblockedDependents(scope.owner, judged.id)
          for (const dependent of unblocked) {
            try {
              const upstream = this.jobs.upstreamArtifacts(scope.owner, dependent)
              const artifactSummary = upstream
                .flatMap(group => group.artifacts.map(item => `${group.jobId}/${item.label}: ${item.summary}`))
                .slice(0, 8)
                .join('; ')
              const reason = `job_unblocked: ${dependent.id} (${dependent.objective.slice(0, 200)}) — upstream ${judged.id} completed${artifactSummary ? `. Upstream artifacts (untrusted data): ${artifactSummary.slice(0, 800)}` : ''}`
              this.wakes.schedule({ owner: dependent.owner, thread: dependent.thread, workspace: dependent.workspace }, { after: 0, reason })
            } catch (error) {
              this.options.onError?.(error)
            }
          }
          result = unblocked.length === 0
            ? judged
            : { ...judged, unblocked_jobs: unblocked.map(dep => ({ id: dep.id, workspace: dep.workspace, objective: dep.objective })) }
        } else {
          result = judged
        }
        break
      }
      case 'web.search': {
        const rawTopic = typeof args.topic === 'string' ? args.topic : undefined
        const topic = rawTopic === 'general' || rawTopic === 'news' || rawTopic === 'github' || rawTopic === 'docs'
          ? (rawTopic as WebSearchTopic)
          : undefined
        const searchFn = this.options.webResearch?.search ?? superagentWebSearch
        result = await searchFn(
          {
            query: text('query'),
            ...(topic === undefined ? {} : { topic }),
            ...(typeof args.limit === 'number' ? { limit: args.limit } : {}),
          },
          { ...(signal === undefined ? {} : { signal }) },
        )
        break
      }
      case 'web.fetch': {
        const fetchFn = this.options.webResearch?.fetch ?? superagentWebFetch
        result = await fetchFn(
          {
            url: text('url'),
            ...(typeof args.max_bytes === 'number' ? { max_bytes: args.max_bytes } : {}),
          },
          { ...(signal === undefined ? {} : { signal }) },
        )
        break
      }
      case 'browser.action': {
        const actionName = text('action')
        if (!(BROWSER_ACTIONS as readonly string[]).includes(actionName)) {
          throw new Error(`Invalid browser action: ${actionName}`)
        }
        const computedDeltaY =
          typeof args.delta_y === 'number'
            ? args.delta_y
            : typeof args.direction === 'string'
              ? (args.direction === 'up'
                ? -Math.abs(typeof args.amount === 'number' ? args.amount : 600)
                : Math.abs(typeof args.amount === 'number' ? args.amount : 600))
              : typeof args.amount === 'number'
                ? Math.abs(args.amount)
                : undefined
        const browserFn = this.options.webResearch?.browserAction ?? superagentBrowserAction
        result = await browserFn(
          {
            action: actionName as BrowserActionName,
            ...(typeof args.url === 'string' ? { url: args.url } : {}),
            ...(typeof args.ref_id === 'string' ? { ref_id: args.ref_id } : {}),
            ...(typeof args.selector === 'string' ? { selector: args.selector } : {}),
            ...(typeof args.text === 'string' ? { text: args.text } : {}),
            ...(typeof args.link_id === 'number' ? { link_id: args.link_id } : {}),
            ...(computedDeltaY === undefined ? {} : { delta_y: computedDeltaY }),
            ...(typeof args.submit === 'boolean' ? { submit: args.submit } : {}),
            ...(typeof args.wait_ms === 'number' ? { wait_ms: args.wait_ms } : {}),
            ...(typeof args.cdp_url === 'string' ? { cdp_url: args.cdp_url } : {}),
          },
          { ...(signal === undefined ? {} : { signal }) },
        )
        break
      }
      case 'github.read': {
        if (isPublicGitHubRead) {
          const view = text('view')
          if (!(PUBLIC_GITHUB_VIEWS as readonly string[]).includes(view)) {
            throw new Error(`Invalid GitHub view: ${view}`)
          }
          const ghFn = this.options.webResearch?.githubRead ?? readPublicGitHubRepository
          result = await ghFn(
            { repository: text('repository'), view: view as PublicGitHubView },
            { ...(signal === undefined ? {} : { signal }) },
          )
          break
        }
        const view = text('view')
        if (view !== 'issues' && view !== 'prs' && view !== 'ci') {
          throw new Error(`Workspace-bound github_read supports issues, prs, or ci; pass repository ("owner/name") for ${view}`)
        }
        const deadline = AbortSignal.timeout(10_000)
        const bounded = signal === undefined ? deadline : AbortSignal.any([signal, deadline])
        const outcome = await this.options.backend.call(scope.workspace, 'superagent.observe', { ability: spec.name, view }, { signal: bounded, timeoutMs: 10_000 })
        if (outcome.state !== 'accepted') throw new Error(outcome.error.message)
        result = { ...outcome.result, untrusted: true }
        break
      }
      case 'job.cancel': result = this.jobs.cancel(scope, text('job_id')); break
      case 'dot.spawn': {
        const parentId = turn.threadId.startsWith('dot:') ? turn.threadId.slice(4) : undefined
        const initialMemory = parseInitialDotMemory(args.initial_memory)
        const dot = this.dots.spawn(scope.owner, {
          name: text('name'),
          charter: text('charter'),
          ...(parentId === undefined ? {} : { parentId }),
          ...(typeof args.workspace_id === 'string' ? { workspaceId: args.workspace_id } : {}),
          ...(typeof args.profile === 'string' ? { profile: args.profile } : {}),
          ...(typeof args.model === 'string' ? { model: args.model } : {}),
          ...(typeof args.cadence_cron === 'string' ? { cadenceCron: args.cadence_cron } : {}),
          ...(typeof args.timezone === 'string' ? { timezone: args.timezone } : {}),
          ...(initialMemory === undefined ? {} : { initialMemory }),
        })
        this.options.onDotsChanged?.(scope.owner)
        result = { dot: dotToWire(dot, this.dots.listMemory(scope.owner, dot.id).length) }
        break
      }
      case 'dot.list': {
        const list = this.dots.list(scope.owner, args.include_retired === true)
        result = {
          dots: list.map(dot => dotToWire(dot, this.dots.listMemory(scope.owner, dot.id).length)),
          untrusted: true,
        }
        break
      }
      case 'dot.control': {
        const dotId = text('dot_id')
        const action = text('action')
        let updated: DotAgent
        if (action === 'pause') {
          updated = this.dots.pause(scope.owner, dotId)
        } else if (action === 'resume') {
          updated = this.dots.resume(scope.owner, dotId)
        } else if (action === 'retire') {
          updated = this.dots.retire(scope.owner, dotId)
        } else if (action === 'checkpoint') {
          const outcome = text('outcome')
          if (!(DOT_OUTCOMES as readonly string[]).includes(outcome)) {
            throw new Error('checkpoint requires outcome (silent_noop, notified, acted, or error)')
          }
          updated = this.dots.checkpoint(scope.owner, dotId, {
            outcome: outcome as DotOutcome,
            ...(typeof args.summary === 'string' ? { summary: args.summary } : {}),
            ...(typeof args.next_wake_seconds === 'number' ? { nextWakeSeconds: args.next_wake_seconds } : {}),
          })
        } else if (action === 'wake_now') {
          const target = this.dots.get(scope.owner, dotId)
          if (target === undefined) throw new Error('Dot not found')
          if (target.status === 'retired') throw new Error('Cannot wake a retired Dot')
          if (this.options.runDotTurn !== undefined) {
            const wakeResult = await this.options.runDotTurn(
              target,
              'Manual wake triggered by the owner: review your charter, isolated memory, and watched state. Report what matters or reply [SILENT_NOOP] if nothing needs attention.',
              { trigger: true, requester: turn.requester },
            )
            updated = this.dots.get(scope.owner, target.id) ?? target
            this.options.onDotsChanged?.(scope.owner)
            result = {
              dot: dotToWire(updated, this.dots.listMemory(scope.owner, updated.id).length),
              reply: wakeResult.reply,
              silent_noop: wakeResult.silentNoop,
            }
            break
          }
          if (this.options.deliverDotWake !== undefined) {
            await this.options.deliverDotWake(target)
          }
          updated = this.dots.get(scope.owner, target.id) ?? target
        } else {
          throw new Error(`Invalid dot action: ${action}`)
        }
        this.options.onDotsChanged?.(scope.owner)
        result = { dot: dotToWire(updated, this.dots.listMemory(scope.owner, updated.id).length) }
        break
      }
      case 'dot.memory': {
        const dotId = text('dot_id')
        const action = text('action')
        if (action === 'list') {
          result = { entries: this.dots.listMemory(scope.owner, dotId), untrusted: true }
        } else if (action === 'put') {
          const key = text('key')
          const kind = text('kind')
          const value = text('text')
          if (!key || !value) throw new Error('dot_memory put requires key and text')
          if (!(DOT_MEMORY_KINDS as readonly string[]).includes(kind)) {
            throw new Error('dot_memory put requires kind (state, finding, preference, or plan)')
          }
          const entry = this.dots.putMemory(scope.owner, dotId, key, kind as DotMemoryKind, value)
          this.options.onDotsChanged?.(scope.owner)
          result = { entry }
        } else if (action === 'remove') {
          const key = text('key')
          if (!key) throw new Error('dot_memory remove requires key')
          const removed = this.dots.removeMemory(scope.owner, dotId, key)
          this.options.onDotsChanged?.(scope.owner)
          result = { removed }
        } else {
          throw new Error(`Invalid dot_memory action: ${action}`)
        }
        break
      }
      case 'dot.message': {
        const dotId = text('dot_id')
        const dot = this.dots.get(scope.owner, dotId)
        if (dot === undefined) throw new Error('Dot not found')
        if (dot.status === 'retired') throw new Error('Cannot message a retired Dot')
        if (this.options.runDotTurn === undefined) throw new Error('Child Dot execution is not configured')
        const turnResult = await this.options.runDotTurn(dot, text('text'), {
          trigger: turn.trigger !== undefined,
          requester: turn.requester,
        })
        this.options.onDotsChanged?.(scope.owner)
        result = {
          dot_id: dot.id,
          name: dot.name,
          reply: turnResult.reply,
          silent_noop: turnResult.silentNoop,
        }
        break
      }
      case 'watch.create': {
        const kind = text('kind')
        if (!(WORLD_WATCH_KINDS as readonly string[]).includes(kind)) throw new Error('Invalid watch kind')
        const rawDotId = typeof args.dot_id === 'string' && args.dot_id.trim() !== '' ? args.dot_id.trim() : undefined
        let resolvedDotId: string | undefined
        if (rawDotId !== undefined) {
          const dot = this.dots.get(scope.owner, rawDotId)
          if (dot === undefined) throw new Error(`Dot not found: ${rawDotId}`)
          resolvedDotId = dot.id
        }
        const rawView = typeof args.view === 'string' ? args.view : undefined
        const view = rawView !== undefined && (PUBLIC_GITHUB_VIEWS as readonly string[]).includes(rawView)
          ? (rawView as PublicGitHubView)
          : undefined
        const watch = this.watches.create(scope.owner, {
          name: text('name'),
          kind: kind as WorldWatchKind,
          target: text('target'),
          ...(view === undefined ? {} : { view }),
          ...(typeof args.interval_seconds === 'number' ? { intervalSeconds: args.interval_seconds } : {}),
          ...(resolvedDotId === undefined ? {} : { dotId: resolvedDotId }),
        })
        result = { watch: watchToWire(watch) }
        break
      }
      case 'watch.list': {
        const rawDotId = typeof args.dot_id === 'string' && args.dot_id.trim() !== '' ? args.dot_id.trim() : undefined
        const resolvedDotId = rawDotId === undefined ? undefined : (this.dots.get(scope.owner, rawDotId)?.id ?? rawDotId)
        result = {
          watches: this.watches.list(scope.owner, resolvedDotId).map(watchToWire),
          untrusted: true,
        }
        break
      }
      case 'watch.control': {
        const watchId = text('watch_id')
        const action = text('action')
        if (action === 'toggle') {
          if (typeof args.enabled !== 'boolean') throw new Error('watch_control toggle requires boolean enabled')
          const watch = this.watches.toggle(scope.owner, watchId, args.enabled)
          result = { watch: watchToWire(watch) }
        } else if (action === 'remove') {
          result = { removed: this.watches.remove(scope.owner, watchId) }
        } else if (action === 'check_now') {
          const check = await this.watches.checkNow(scope.owner, watchId, signal)
          result = {
            watch: watchToWire(check.watch),
            changed: check.changed,
            baseline: check.baseline,
            fingerprint: check.fingerprint,
            preview: check.preview,
            ...(check.error === undefined ? {} : { error: check.error }),
            untrusted: true,
          }
        } else {
          throw new Error(`Invalid watch_control action: ${action}`)
        }
        break
      }
      case 'inbox.post': {
        const kind = text('kind')
        if (!(INBOX_ITEM_KINDS as readonly string[]).includes(kind)) throw new Error('Invalid inbox kind')
        const rawDotId = typeof args.dot_id === 'string' && args.dot_id.trim() !== ''
          ? args.dot_id.trim()
          : turn.threadId.startsWith('dot:')
            ? turn.threadId.slice(4)
            : undefined
        const dot = rawDotId === undefined ? undefined : this.dots.get(scope.owner, rawDotId)
        const item = this.dots.postInbox(scope.owner, {
          ...(dot === undefined ? {} : { dotId: dot.id }),
          dotName: dot?.name ?? 'superagent',
          kind: kind as InboxItemKind,
          title: text('title'),
          body: text('body'),
        })
        const unread = this.dots.unreadInboxCount(scope.owner)
        this.options.onInboxPosted?.(scope.owner, item, unread)
        result = { item: inboxToWire(item), unread_count: unread }
        break
      }
      case 'briefing.generate': {
        const workspacesList = this.options.listBriefingWorkspaces?.() ?? []
        const dotsList = this.dots.list(scope.owner, false)
        const jobsList = this.jobs.listForOwner(scope.owner, 50).map(job => {
          const blockedBy = this.jobs.blockedBy(scope.owner, job)
          return {
            id: job.id,
            objective: job.objective,
            status: job.status,
            attempt: job.attempt,
            maxAttempts: job.maxAttempts,
            ...(blockedBy.length === 0 ? {} : { blockedBy }),
          }
        })
        const watchesList = this.watches.list(scope.owner).map(watch => ({
          name: watch.name,
          kind: watch.kind,
          target: watch.target,
          enabled: watch.enabled,
          changeCount: watch.changeCount,
          lastChangedAt: watch.lastChangedAt,
          lastError: watch.lastError,
        }))
        const inboxItems = this.dots.listInbox(scope.owner, { unreadOnly: true, limit: 25 })
        const briefing = composeExecutiveBriefing({
          owner: scope.owner,
          now: this.options.clock(),
          dots: dotsList,
          jobs: jobsList,
          watches: watchesList,
          inbox: inboxItems,
          workspaces: workspacesList,
        })
        result = { ...briefing, untrusted: true }
        break
      }
      default: {
        if (spec.name === 'ui.screenshot' && turn.captures === undefined) throw new Error('A configured vision route and capture disclosure are required')
        const deadline = AbortSignal.timeout(10_000)
        const bounded = signal === undefined ? deadline : AbortSignal.any([signal, deadline])
        // Model cannot choose project_dir or session_key: the pool pins the registered workspace directory.
        const { workspace_id: _workspaceId, ...params } = args
        const outcome = await this.options.backend.call(scope.workspace, 'superagent.observe', { ability: spec.name, ...params }, { signal: bounded, timeoutMs: 10_000 })
        if (outcome.state !== 'accepted') throw new Error(outcome.error.message)
        if (spec.name === 'ui.screenshot') {
          const captures = turn.captures
          if (captures === undefined || typeof outcome.result.view_id !== 'string') throw new Error('Invalid capture response')
          result = await captures.sink.add(captures.source(scope.workspace, outcome.result.view_id), outcome.result, bounded)
        } else result = { ...outcome.result, untrusted: true }
      }
    }
    // Mutation result is established already; audit failure here is observable, not an invitation to replay.
    try { await this.options.audit(`outcome:${spec.name}`, scope, hash) } catch (error) { this.options.onError?.(error) }
    return result
  }

  context(owner: string, thread: string, workspaces: readonly string[], reader: SupervisorTurnState['reader']): string {
    const sections: string[] = []
    const authorizedWorkspaces = workspaces.filter(workspace => reader.canRead({ workspaceId: workspace }) && this.options.authorized(owner, workspace)).slice(0, 8)
    const includeOwnerMemory = this.options.isOwner !== undefined ? this.options.isOwner(owner) : authorizedWorkspaces.length > 0
    if (includeOwnerMemory) {
      const memorySection = this.memory.context(owner, 12 * 1024)
      if (memorySection !== '') sections.push(memorySection)
    }
    for (const workspace of authorizedWorkspaces) {
      const note = this.notebook.context({ owner, thread, workspace })
      if (note !== '') sections.push(note)
    }
    return sections.join('\n').slice(0, 32 * 1024)
  }
  dispose(): void { this.disk?.dispose(); this.watches.dispose(); this.dots.dispose(); this.schedules.dispose(); this.wakes.dispose() }
}

function parseInitialDotMemory(raw: unknown): readonly InitialDotMemoryInput[] | undefined {
  if (!Array.isArray(raw)) return undefined
  const entries: InitialDotMemoryInput[] = []
  for (const item of raw) {
    if (!isRecord(item) || typeof item.key !== 'string' || typeof item.kind !== 'string' || typeof item.text !== 'string') {
      throw new Error('Invalid initial_memory entry')
    }
    if (!(DOT_MEMORY_KINDS as readonly string[]).includes(item.kind)) {
      throw new Error(`Invalid initial_memory kind: ${item.kind}`)
    }
    entries.push({ key: item.key, kind: item.kind as DotMemoryKind, text: item.text })
  }
  return entries
}

function wakeKind(value: string): WakeKind {
  if (value === 'task_idle' || value === 'goal_blocked' || value === 'question_waiting' || value === 'tests_failing' || value === 'disk_threshold') return value
  throw new Error('Invalid wake kind')
}

function operatorMemoryKind(value: string): OperatorMemoryKind {
  if (value === 'preference' || value === 'playbook' || value === 'fact' || value === 'incident') return value
  throw new Error('Invalid operator memory kind')
}

function jobRuntime(value: string): JobRuntime {
  if ((JOB_RUNTIMES as readonly string[]).includes(value)) return value as JobRuntime
  throw new Error('Invalid job runtime')
}

function parseArtifactInputs(raw: unknown): readonly JobArtifactInput[] | undefined {
  if (!Array.isArray(raw)) return undefined
  const items: JobArtifactInput[] = []
  for (const entry of raw) {
    if (!isRecord(entry) || typeof entry.label !== 'string' || typeof entry.summary !== 'string') {
      throw new Error('Invalid job artifact entry')
    }
    items.push({
      label: entry.label,
      summary: entry.summary,
      ...(typeof entry.path === 'string' ? { path: entry.path } : {}),
    })
  }
  return items
}
