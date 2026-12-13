// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage } from '../core/parse.js'
import { ActivityChanges } from './activityChanges.js'
import type { FileMonitorSource } from './fileMonitorSource.js'
import type { ReactionHealth, ReactionMailbox, ReactionPolicyEdit } from './reactionMailbox.js'
import type { MonitorConfiguration, RunHistory } from './runHistory.js'
import type { TerminalInspection, TerminalRegistry } from './terminalRegistry.js'
import type { WebhookMonitorSource } from './webhookMonitorSource.js'
import type { WebSocketMonitorEvent, WebSocketMonitorSource } from './websocketMonitorSource.js'

export interface MonitorReaction { readonly maxTotalTokens?: number; readonly maxReactions: number; readonly maxDurationMs: number }
export interface MonitorReactionRequest { readonly maxTotalTokens?: number; readonly maxReactions: number; readonly maxDurationMs?: number }
export interface MonitorEvent { readonly sequence: number; readonly text: string; readonly at: number }
export interface MonitorSummary {
  readonly source?: NonNullable<MonitorConfiguration['source']>; readonly stopAction?: 'stop-watch' | 'cancel-reactions' | null
  readonly sourceStatus?: string; readonly deliveryError?: string; readonly trigger: 'output' | 'completion' | 'change'
  readonly id: string; readonly terminalId: string; readonly owner: string; readonly match: string
  readonly state: 'watching' | 'stopped' | 'expired' | 'source-ended' | 'limit-reached' | 'failed' | 'archived' | 'interrupted' | 'detached'
  readonly reactionHealth?: ReactionHealth; readonly reaction?: MonitorReaction; readonly error?: string
  readonly events: readonly MonitorEvent[]; readonly expiresAt: number; readonly droppedEvents: number
}
interface Watch {
  source?: NonNullable<MonitorConfiguration['source']>; lastFileIdentity?: string; sourceStatus?: string; deliveryError?: string
  trigger: 'output' | 'completion' | 'change'; id: string; terminalId: string; owner: string; match: string; state: MonitorSummary['state']
  reaction?: MonitorReaction; error?: string; events: MonitorEvent[]; expiresAt: number; droppedEvents: number; sequence: number
  partial: string; matchedLine?: string; prefixOmitted: boolean; suffixOmitted: boolean; seen: Set<string>; maxEvents: number
  unsubscribe: () => void; timer?: ReturnType<typeof setTimeout>
}

const ACTIVE_REACTIONS = new Set(['waiting', 'queued', 'running', 'cancelling', 'awaiting-cleanup'])
const ARCHIVED_MSG = { websocket: 'WebSocket watch is no longer attached. Messages during downtime were not observed; create a new watch.', file: 'File watch is no longer attached. Changes during downtime were not observed; create a new watch to establish a new baseline.', webhook: 'Webhook watch is no longer attached. Deliveries during downtime were not observed; create a new watch.' } as const
const INTERRUPTED_MSG = { file: 'File watch interrupted. Changes during downtime were not observed; create a new watch.', websocket: 'WebSocket watch interrupted. Messages during downtime were not observed; create a new watch.', webhook: 'Webhook watch interrupted. Deliveries during downtime were not observed; create a new watch.' } as const
const resolveReaction = (r: MonitorReactionRequest, expiresAt: number): MonitorReaction => ({ ...r, maxDurationMs: r.maxDurationMs ?? Math.max(100, expiresAt - Date.now()) })
const clipMsg = (t: string): string => (t.length > 8192 ? `${t.slice(0, 8160)} [message truncated]` : t)
const trackSeen = (s: Set<string>, id: string): boolean => { if (s.has(id)) return false; s.add(id); if (s.size > 256) s.delete(s.values().next().value!); return true }
const stopAction = (state: MonitorSummary['state'], health?: ReactionHealth): Exclude<MonitorSummary['stopAction'], undefined> =>
  state === 'watching' ? 'stop-watch' : state === 'detached' ? null : (health && ACTIVE_REACTIONS.has(health.state) ? 'cancel-reactions' : null)

export class TerminalMonitors {
  readonly activityChanges = new ActivityChanges()
  private readonly watches = new Map<string, Watch>()
  private readonly opening = new Set<{ owner: string; controller: AbortController }>()

  constructor(private readonly terminals: TerminalRegistry, private readonly history: RunHistory,
    private readonly onEvent?: (monitor: MonitorSummary, event: MonitorEvent) => void,
    private readonly onError: (error: unknown) => void = error => console.error('Monitor failed:', error),
    private readonly reactionMailbox?: ReactionMailbox,
    private readonly files?: { readonly source: FileMonitorSource; readonly resolveWorkspace: (owner: string) => string },
    private readonly websockets?: { readonly source: WebSocketMonitorSource; readonly resolveWorkspace: (owner: string) => string },
    private readonly webhooks?: { readonly source: WebhookMonitorSource; readonly resolveWorkspace: (owner: string) => string }) {}

  webhookSources(owner: string): readonly { readonly name: string }[] {
    if (!owner.trim()) throw new Error('Monitor requires a session owner')
    return this.webhooks?.source.list() ?? []
  }

  startWebhook(owner: string, o: { name: string; match: string; durationMs?: number; maxEvents?: number; reaction?: MonitorReactionRequest; signal?: AbortSignal }): Promise<MonitorSummary> {
    if (!this.webhooks) return Promise.reject(new Error('Webhook monitoring is unavailable on this host'))
    if (!/^[a-zA-Z0-9_-]{1,64}$/.test(o.name)) return Promise.reject(new Error('Webhook name must match [a-zA-Z0-9_-]{1,64}'))
    const wh = this.webhooks, match = o.match.trim(), lower = match.toLowerCase()
    return this.openSourceWatch<{ text: string; identity: string }>(owner, {
      ...o, trigger: 'output', match, capErr: 'Webhook source exceeded attachment event capacity',
      open: async (consume, onErr, sig) => { const workspace = wh.resolveWorkspace(owner), sub = await wh.source.open(o.name, consume, onErr, sig); return { source: { kind: 'webhook', name: sub.name }, workspace, sourceId: sub.name, title: `Watch Webhook ${sub.name}`, status: () => 'Watching webhook messages', close: sub.close } },
      deliver: (w, e) => { if (e.text.toLowerCase().includes(lower) && trackSeen(w.seen, e.identity)) this.recordEvent(w, clipMsg(`[Webhook message] ${e.text}`)) },
    })
  }

  startWebSocket(owner: string, o: { url: string; match: string; durationMs?: number; maxEvents?: number; reaction?: MonitorReactionRequest; signal?: AbortSignal }): Promise<MonitorSummary> {
    if (!this.websockets) return Promise.reject(new Error('WebSocket monitoring is unavailable on this host'))
    const ws = this.websockets, match = o.match.trim(), lower = match.toLowerCase(); let status = 'Connecting to WebSocket source'
    return this.openSourceWatch<WebSocketMonitorEvent>(owner, {
      ...o, trigger: 'output', match, capErr: 'WebSocket source exceeded attachment event capacity',
      open: async (consume, onErr, sig, getW) => {
        const workspace = ws.resolveWorkspace(owner), sub = await ws.source.open(o.url, consume, next => { status = next.slice(0, 8192); const w = getW(); if (w?.state === 'watching') w.sourceStatus = status }, onErr, sig)
        return { source: { kind: 'websocket', url: sub.url }, workspace, sourceId: sub.url, title: `Watch WebSocket ${sub.url}`, status: () => status, close: sub.close }
      },
      deliver: (w, e) => { if ((e.kind === 'message' && !e.text.toLowerCase().includes(lower)) || !trackSeen(w.seen, e.identity)) return; this.recordEvent(w, clipMsg(e.kind === 'gap' ? `[Observation gap] ${e.text}` : `[WebSocket message] ${e.text}`)) },
    })
  }

  startFile(owner: string, o: { path: string; durationMs?: number; maxEvents?: number; reaction?: MonitorReactionRequest; signal?: AbortSignal }): Promise<MonitorSummary> {
    if (!this.files) return Promise.reject(new Error('File monitoring is unavailable on this host'))
    const files = this.files
    return this.openSourceWatch<{ text: string; identity: string }>(owner, {
      ...o, trigger: 'change', match: 'File metadata changes', capErr: 'File changed too often during attachment; create the watch again',
      open: async (consume, onErr, sig) => { const sub = await files.source.open(files.resolveWorkspace(owner), o.path, consume, onErr, sig); return { source: { kind: 'file', path: sub.path, workspace: sub.workspace }, workspace: sub.workspace, sourceId: sub.path, title: `Watch file ${sub.path}`, status: () => 'Watching file metadata changes. Rapid changes may coalesce; file contents are not read.', close: sub.close } },
      deliver: (w, e) => { if (e.identity !== w.lastFileIdentity) { w.lastFileIdentity = e.identity; this.recordEvent(w, e.text.slice(0, 8192)) } },
    })
  }

  start(owner: string, o: { terminalId: string; match?: string; trigger?: 'output' | 'completion'; durationMs?: number; maxEvents?: number; reaction?: MonitorReactionRequest }): MonitorSummary {
    const trigger = o.trigger ?? 'output'
    if (trigger !== 'output' && trigger !== 'completion') throw new Error('Invalid monitor trigger')
    const match = trigger === 'completion' ? 'Command completion' : (o.match ?? '').trim()
    const { duration, maxEvents } = this.validateStart(owner, match, o.durationMs, o.maxEvents, o.reaction)
    const terminal = this.terminals.inspect(owner, o.terminalId)
    if (!terminal || (trigger === 'output' && !terminal.running)) throw new Error('Monitor requires a live terminal owned by this session')
    const expiresAt = Date.now() + duration
    const run = this.history.startMonitor({ ownerSessionId: owner, workspace: terminal.cwd, kind: 'monitor', sourceId: terminal.id, title: `Watch ${terminal.label}: ${match}` }, { trigger, match, expiresAt })
    const watch = this.makeWatch(trigger, run.id, terminal.id, owner, match, expiresAt, maxEvents, o.reaction, () => {})
    this.watches.set(watch.id, watch); this.activityChanges.notify()
    try {
      if (watch.reaction) this.reactionMailbox!.configure({ owner, runId: watch.id, expiresAt, ...watch.reaction })
      if (trigger === 'completion' && !terminal.running) { this.completeCommand(watch, terminal); return this.snapshot(watch) }
      watch.unsubscribe = this.terminals.subscribe(owner, terminal.id, ev => {
        try {
          if (trigger === 'completion') { if (ev.closed) { const done = this.terminals.inspect(owner, terminal.id, 8192); if (!done) throw new Error('Completed terminal evidence unavailable'); this.completeCommand(watch, done) } }
          else this.consume(watch, ev.text, ev.closed)
          if (ev.closed && watch.state === 'watching') this.finish(watch, 'source-ended')
        } catch (err) { this.fail(watch, err) }
      })
      watch.timer = setTimeout(() => { try { this.finish(watch, 'expired') } catch (e) { console.error('Monitor expiry persistence failed:', e) } }, duration)
      watch.timer.unref?.()
      return this.snapshot(watch)
    } catch (error) { this.reactionMailbox?.cancel(owner, watch.id); this.finish(watch, 'stopped'); throw error }
  }

  hasActiveWatches(owner: string): boolean {
    for (const w of this.watches.values()) if (w.owner === owner && w.state === 'watching') return true
    for (const i of this.opening) if (i.owner === owner) return true
    return false
  }

  list(owner: string): MonitorSummary[] {
    const live = [...this.watches.values()].filter(w => w.owner === owner).map(w => this.snapshot(w)), ids = new Set(live.map(w => w.id))
    try { return [...live, ...this.history.monitorRuns(owner).filter(r => !ids.has(r.id)).map(r => this.archived(owner, r.id)!)] }
    catch (error) { if (!live.length) throw error; const msg = 'Archived watches unavailable: ' + errorMessage(error); return live.map(w => ({ ...w, error: [w.error, msg].filter(Boolean).join('\n') })) }
  }

  inspect(owner: string, id: string): MonitorSummary {
    const w = this.watches.get(id)
    if (!w) { const a = this.archived(owner, id); if (a) return a }
    if (!w || w.owner !== owner) throw new Error('Unknown monitor')
    return this.snapshot(w)
  }

  stop(owner: string, id: string): MonitorSummary {
    const w = this.watches.get(id)
    if (!w) {
      const a = this.archived(owner, id)
      if (!a) throw new Error('Unknown monitor')
      if (a.state === 'detached') throw new Error('Watch belongs to another daemon; stop it through its owner')
      this.reactionMailbox?.cancel(owner, id)
      return this.archived(owner, id)!
    }
    if (w.owner !== owner) throw new Error('Unknown monitor')
    this.reactionMailbox?.cancel(owner, id); this.finish(w, 'stopped')
    return this.snapshot(w)
  }

  updateReaction(owner: string, id: string, edit: ReactionPolicyEdit): MonitorSummary {
    if (this.inspect(owner, id).state === 'detached') throw new Error('Watch belongs to another daemon; edit through its owner')
    if (!this.reactionMailbox) throw new Error('Reaction host unavailable')
    this.reactionMailbox.updatePolicy(owner, id, edit)
    const live = this.watches.get(id)
    if (live) live.reaction = { maxReactions: edit.maxReactions, maxDurationMs: edit.maxDurationMs, ...(edit.maxTotalTokens === null ? {} : { maxTotalTokens: edit.maxTotalTokens }) }
    return this.inspect(owner, id)
  }

  disposeOwner(owner: string): void { for (const i of this.opening) if (i.owner === owner) i.controller.abort(); this.reactionMailbox?.cancel(owner); for (const w of this.watches.values()) if (w.owner === owner) this.finish(w, 'stopped') }
  close(): void { for (const i of this.opening) i.controller.abort(); for (const w of this.watches.values()) this.finish(w, w.source && w.source.kind !== 'terminal' ? 'interrupted' : 'stopped') }

  private validateStart(owner: string, match: string, durationMs?: number, maxEventsOpt?: number, reaction?: MonitorReactionRequest) {
    if (reaction && !this.reactionMailbox) throw new Error('Automatic monitor reactions are unavailable on this host')
    if (!owner.trim()) throw new Error('Monitor requires a session owner')
    if (!match || match.length > 1024) throw new Error('Monitor match must contain 1–1024 characters')
    const duration = durationMs ?? 3_600_000, maxEvents = maxEventsOpt ?? 50
    if (!Number.isSafeInteger(duration) || duration < 100 || duration > 86_400_000) throw new Error('Monitor duration must be 100–86400000ms')
    if (!Number.isSafeInteger(maxEvents) || maxEvents < 1 || maxEvents > 1000) throw new Error('Monitor maxEvents must be 1–1000')
    let activeTotal = 0, activeOwner = 0, openOwner = 0
    for (const w of this.watches.values()) if (w.state === 'watching') { activeTotal++; if (w.owner === owner) activeOwner++ }
    for (const i of this.opening) if (i.owner === owner) openOwner++
    if (activeOwner + openOwner >= 16) throw new Error('Session monitor limit reached')
    if (activeTotal + this.opening.size >= 128) throw new Error('Host monitor limit reached')
    return { duration, maxEvents }
  }

  private makeWatch(trigger: Watch['trigger'], id: string, terminalId: string, owner: string, match: string, expiresAt: number, maxEvents: number, reaction: MonitorReactionRequest | undefined, unsubscribe: () => void, source?: NonNullable<MonitorConfiguration['source']>, sourceStatus?: string): Watch {
    return { ...(source ? { source } : {}), ...(sourceStatus ? { sourceStatus } : {}), trigger, id, terminalId, owner, match, state: 'watching', events: [], expiresAt, ...(reaction ? { reaction: resolveReaction(reaction, expiresAt) } : {}), droppedEvents: 0, sequence: 0, partial: '', prefixOmitted: false, suffixOmitted: false, seen: new Set(), maxEvents, unsubscribe }
  }

  private async openSourceWatch<E>(owner: string, cfg: {
    trigger: 'output' | 'change'; match: string; durationMs?: number | undefined; maxEvents?: number | undefined; reaction?: MonitorReactionRequest | undefined; signal?: AbortSignal | undefined; capErr: string
    open: (consume: (e: E) => void, onErr: (err: unknown) => void, signal: AbortSignal, getWatch: () => Watch | undefined) => Promise<{ source: NonNullable<MonitorConfiguration['source']>; workspace: string; sourceId: string; title: string; status: () => string; close: () => void }>
    deliver: (w: Watch, e: E) => void
  }): Promise<MonitorSummary> {
    const { duration, maxEvents } = this.validateStart(owner, cfg.match, cfg.durationMs, cfg.maxEvents, cfg.reaction)
    const pending = { owner, controller: new AbortController() }, queued: E[] = []
    this.opening.add(pending)
    const abort = () => pending.controller.abort(cfg.signal?.reason)
    cfg.signal?.addEventListener('abort', abort, { once: true }); if (cfg.signal?.aborted) abort()
    let watch: Watch | undefined, closeSub: (() => void) | undefined, openingError: unknown
    const consume = (e: E): void => {
      if (!watch) { if (queued.length < 32) queued.push(e); else openingError = new Error(cfg.capErr); return }
      if (watch.state === 'watching') try { cfg.deliver(watch, e) } catch (err) { this.fail(watch, err) }
    }
    try {
      const opened = await cfg.open(consume, err => { if (watch) { if (watch.state === 'watching') this.fail(watch, err) } else openingError = err }, pending.controller.signal, () => watch)
      closeSub = opened.close; pending.controller.signal.throwIfAborted(); if (openingError !== undefined) throw openingError
      const expiresAt = Date.now() + duration
      const run = this.history.startMonitor({ ownerSessionId: owner, workspace: opened.workspace, kind: 'monitor', sourceId: opened.sourceId, title: opened.title }, { trigger: cfg.trigger, match: cfg.match, expiresAt, source: opened.source })
      watch = this.makeWatch(cfg.trigger, run.id, '', owner, cfg.match, expiresAt, maxEvents, cfg.reaction, opened.close, opened.source, opened.status())
      this.watches.set(watch.id, watch); this.activityChanges.notify()
      if (watch.reaction) this.reactionMailbox!.configure({ owner, runId: watch.id, expiresAt, ...watch.reaction })
      const active = watch
      watch.timer = setTimeout(() => this.finish(active, 'expired'), duration); watch.timer.unref?.()
      for (const e of queued) consume(e)
      return this.snapshot(watch)
    } catch (err) { closeSub?.(); if (watch) this.fail(watch, err); throw err }
    finally { this.opening.delete(pending); cfg.signal?.removeEventListener('abort', abort) }
  }

  private archived(owner: string, id: string): MonitorSummary | undefined {
    const cfg = this.history.monitorConfiguration(owner, id), run = this.history.inspect(owner, id)
    if (!cfg || !run) return undefined
    const last = this.history.eventCursor(owner, id), events = this.history.events(owner, id, Math.max(0, last - 20), 20).events, reactionHealth = this.reactionMailbox?.inspect(owner, id)
    const state = run.state === 'running' ? 'detached' : run.state === 'interrupted' ? 'interrupted' : 'archived', kind = cfg.source?.kind
    const sourceStatus = run.state === 'running' ? 'Watch is not attached to this daemon. Its owning process may still be running.' : (kind === 'websocket' || kind === 'file' || kind === 'webhook') ? ARCHIVED_MSG[kind] : `Stored watch outcome: ${run.state}. No live source is attached.`
    return { ...cfg, id, owner, terminalId: cfg.source && cfg.source.kind !== 'terminal' ? '' : run.sourceId, state, stopAction: stopAction(state, reactionHealth), events, droppedEvents: Math.max(0, last - events.length), sourceStatus, ...(run.error ? { error: run.error } : {}), ...(reactionHealth ? { reactionHealth } : {}) }
  }

  private recordEvent(w: Watch, text: string): void {
    const event = { sequence: ++w.sequence, text, at: Date.now() }
    w.events.push(event); if (w.events.length > 100) { w.events.shift(); w.droppedEvents++ }
    this.history.appendEvent(w.owner, w.id, event, this.output(w), w.droppedEvents > 0); this.notify(w, event)
    if (w.sequence >= w.maxEvents) this.finish(w, 'limit-reached')
  }

  private consume(w: Watch, chunk: string, flush: boolean): void {
    if (w.state !== 'watching') return
    for (let off = 0; off < chunk.length && w.state === 'watching';) {
      const nl = chunk.indexOf('\n', off), end = nl < 0 ? chunk.length : nl
      while (off < end) { const next = Math.min(end, off + 4096); this.appendSegment(w, chunk.slice(off, next)); off = next }
      if (nl < 0) break
      this.completeLine(w); off = nl + 1
    }
    if (flush && w.state === 'watching') this.completeLine(w)
  }

  private appendSegment(w: Watch, seg: string): void {
    if (w.matchedLine !== undefined) { const avail = 8192 - w.matchedLine.length; w.matchedLine += seg.slice(0, avail); if (seg.length > avail) w.suffixOmitted = true; return }
    const text = w.partial + seg, at = text.toLowerCase().indexOf(w.match.toLowerCase())
    if (at >= 0) { const from = Math.max(0, at - 256); w.prefixOmitted ||= from > 0; w.matchedLine = text.slice(from, from + 8192); w.suffixOmitted = text.length > from + 8192; w.partial = '' }
    else { w.prefixOmitted ||= text.length > 8192; w.partial = text.slice(-8192) }
  }

  private completeLine(w: Watch): void {
    const { matchedLine: raw, prefixOmitted: pre, suffixOmitted: suf } = w
    w.partial = ''; delete w.matchedLine; w.prefixOmitted = false; w.suffixOmitted = false
    if (raw === undefined) return
    const line = `${pre ? '[prefix omitted] ' : ''}${raw.replace(/\r$/, '')}${suf ? ' [suffix omitted]' : ''}`
    if (trackSeen(w.seen, line)) this.recordEvent(w, line)
  }

  private completeCommand(w: Watch, t: TerminalInspection): void {
    if (w.state !== 'watching') return
    const d = { terminal_id: t.id.slice(0, 128), command: t.command.slice(0, 256), cwd: t.cwd.slice(0, 256), metadata_truncated: t.id.length > 128 || t.command.length > 256 || t.cwd.length > 256, exit_code: t.exitCode, output: t.output.slice(-8192), output_truncated: t.outputTruncated || t.output.length > 8192 }
    let text = JSON.stringify(d)
    while (text.length > 8300) { d.output = d.output.slice(Math.ceil(d.output.length / 2)); d.output_truncated = true; text = JSON.stringify(d) }
    const event = { sequence: ++w.sequence, at: Date.now(), text }
    w.events.push(event); this.history.appendEvent(w.owner, w.id, event, this.output(w), false); this.finish(w, 'source-ended')
    if (this.snapshot(w).state !== 'failed') this.notify(w, event)
  }

  private notify(w: Watch, event: MonitorEvent): void {
    try { this.onEvent?.(this.snapshot(w), event); delete w.deliveryError }
    catch (err) { w.deliveryError = errorMessage(err).slice(0, 8192); try { this.onError(err) } catch (e) { console.error('Monitor notification error observer failed:', e) } }
  }

  private cleanupWatch(w: Watch): void { w.unsubscribe(); if (w.timer) { clearTimeout(w.timer); delete w.timer }; w.partial = ''; delete w.matchedLine; w.seen.clear() }

  private finish(w: Watch, state: MonitorSummary['state']): void {
    if (w.state !== 'watching') return
    this.cleanupWatch(w); w.state = state
    const kind = w.source?.kind
    if (state === 'interrupted' && (kind === 'file' || kind === 'websocket' || kind === 'webhook')) w.sourceStatus = INTERRUPTED_MSG[kind]
    else if (w.source && state !== 'interrupted') w.sourceStatus = `Source closed (${state}).`
    try { this.history.finish(w.owner, w.id, state === 'stopped' ? 'cancelled' : state === 'interrupted' ? 'interrupted' : 'succeeded', { output: `${state} · ${w.sequence} matches · ${w.droppedEvents} older events omitted\n${this.output(w)}`, outputTruncated: w.droppedEvents > 0, notify: w.sequence > 0 }) } catch (err) { this.fail(w, err) }
    this.activityChanges.notify(); this.pruneCompleted()
  }

  private pruneCompleted(): void { const done = [...this.watches.values()].filter(w => w.state !== 'watching'); for (const old of done.slice(0, Math.max(0, done.length - 100))) this.watches.delete(old.id) }

  private fail(w: Watch, error: unknown): void {
    this.cleanupWatch(w); this.reactionMailbox?.cancel(w.owner, w.id); w.state = 'failed'; this.activityChanges.notify(); w.error = errorMessage(error)
    try { this.history.finish(w.owner, w.id, 'failed', { error: w.error, output: this.output(w) }) } catch (e) { this.onError(e) }
    this.pruneCompleted(); this.onError(error)
  }

  private snapshot(w: Watch): MonitorSummary {
    const reactionHealth = this.reactionMailbox?.inspect(w.owner, w.id)
    return { ...(w.source ? { source: w.source } : {}), ...(w.sourceStatus ? { sourceStatus: w.sourceStatus } : {}), stopAction: stopAction(w.state, reactionHealth), ...(w.deliveryError ? { deliveryError: w.deliveryError } : {}), trigger: w.trigger, id: w.id, terminalId: w.terminalId, owner: w.owner, match: w.match, state: w.state, ...(reactionHealth ? { reactionHealth } : {}), ...(w.reaction ? { reaction: { ...w.reaction } } : {}), ...(w.error ? { error: w.error } : {}), events: [...w.events], expiresAt: w.expiresAt, droppedEvents: w.droppedEvents }
  }

  private output = (w: Watch): string => w.events.map(e => `${e.sequence}. ${new Date(e.at).toISOString()}\n${e.text}`).join('\n\n')
}
