// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'
import { randomUUID } from 'node:crypto'

import { PUBLIC_GITHUB_VIEWS, readPublicGitHubRepository, type PublicGitHubReadInput, type PublicGitHubView } from '../../../daemon/superagentGitHub.js'
import { redactString } from '../../../security/redact.js'
import { checkUrl } from '../../../security/urlSafety.js'
import { isRecord } from '../../protocol.js'
import { clipText, requireBoundedChars, requireEnum, sha256Hex, StmtCache } from './storeUtils.js'
import { superagentWebFetch, type WebFetchInput, type WebFetchResult } from './webResearch.js'

export const WORLD_WATCH_KINDS = ['github', 'web', 'webhook'] as const
export type WorldWatchKind = (typeof WORLD_WATCH_KINDS)[number]
export const MAX_ACTIVE_WORLD_WATCHES = 30
export const MIN_WORLD_WATCH_INTERVAL_SECONDS = 300
export const MAX_WORLD_WATCH_INTERVAL_SECONDS = 86_400
export const DEFAULT_WORLD_WATCH_INTERVAL_SECONDS = 900
export const MAX_WEBHOOK_PAYLOAD_BYTES = 16 * 1024

const GH_OWNER_RE = /^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$/, GH_NAME_RE = /^[A-Za-z0-9_.-]{1,100}$/
const WEBHOOK_SLUG_RE = /^[a-z0-9][a-z0-9._:/-]{0,127}$/i

export interface WorldWatch {
  readonly id: string; readonly owner: string; readonly dotId: string | null; readonly name: string
  readonly kind: WorldWatchKind; readonly target: string; readonly view: PublicGitHubView | null
  readonly intervalSeconds: number; readonly enabled: boolean; readonly lastFingerprint: string | null
  readonly lastPreview: string | null; readonly lastCheckedAt: number | null; readonly lastChangedAt: number | null
  readonly changeCount: number; readonly lastError: string | null; readonly createdAt: number; readonly updatedAt: number
}
export interface CreateWorldWatchInput {
  readonly name: string; readonly kind: WorldWatchKind; readonly target: string
  readonly view?: PublicGitHubView; readonly intervalSeconds?: number; readonly dotId?: string
}
export interface WorldWatchChangeEvent {
  readonly watch: WorldWatch; readonly summary: string; readonly previousFingerprint: string | null
  readonly nextFingerprint: string; readonly preview: string; readonly untrusted: true
}
export interface WorldWatchCheckResult {
  readonly watch: WorldWatch; readonly changed: boolean; readonly baseline: boolean
  readonly fingerprint: string; readonly preview: string; readonly error?: string
}
export interface WorldWatchOptions {
  readonly clock?: () => number; readonly paused?: () => boolean; readonly authorized?: (owner: string) => boolean
  readonly onChange: (event: WorldWatchChangeEvent) => Promise<void> | void
  readonly onError?: (error: unknown, watch?: WorldWatch) => void
  readonly githubRead?: (input: PublicGitHubReadInput, signal?: AbortSignal) => Promise<Readonly<Record<string, unknown>>>
  readonly webFetch?: (input: WebFetchInput, signal?: AbortSignal) => Promise<WebFetchResult>
  readonly tickIntervalMs?: number
}

interface WatchRow {
  id: string; owner: string; dot_id: string | null; name: string; kind: string; target: string; view: string | null
  interval_seconds: number; enabled: number; last_fingerprint: string | null; last_preview: string | null
  last_checked_at: number | null; last_changed_at: number | null; change_count: number; last_error: string | null
  created_at: number; updated_at: number
}

const clipPreview = (v: string, max = 500): string => clipText(v, max, true)
const validOwner = (o: string): string => requireBoundedChars(o, 200, 'World watcher owner must contain 1..200 printable characters')
const validDotId = (id: string | undefined): string | null => id === undefined ? null : requireBoundedChars(id, 120, 'World watcher dotId must contain 1..120 printable characters')

function validateTarget(kind: WorldWatchKind, rawTarget: string, rawView: PublicGitHubView | undefined) {
  const target = requireBoundedChars(rawTarget, 512, 'World watcher target must contain 1..512 printable characters')
  if (kind === 'github') {
    const parts = target.split('/'), [o, r] = parts
    if (parts.length !== 2 || !o || !r || !GH_OWNER_RE.test(o) || !GH_NAME_RE.test(r) || r === '.' || r === '..') {
      throw new Error('GitHub watch target must be an explicit owner/name repository')
    }
    return { target: `${o}/${r}`, view: requireEnum(rawView ?? 'releases', PUBLIC_GITHUB_VIEWS, `Invalid GitHub watch view '${String(rawView)}'; allowed: ${PUBLIC_GITHUB_VIEWS.join(', ')}`) }
  }
  if (rawView !== undefined) throw new Error(`Watch view is only supported for kind 'github'`)
  if (kind === 'web') {
    let parsed: URL
    try { parsed = new URL(target) } catch { throw new Error('Web watch target must be a valid public http:// or https:// URL') }
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') throw new Error(`Web watch refused scheme '${parsed.protocol}'; only public http:// and https:// URLs are allowed`)
    const decision = checkUrl(target)
    if (!decision.allowed) throw new Error(`Web watch refused target URL: ${decision.reason}`)
    return { target: parsed.toString(), view: null }
  }
  if (!WEBHOOK_SLUG_RE.test(target)) throw new Error('Webhook watch target must be a safe topic slug (letters, digits, . _ : / -)')
  return { target: target.toLowerCase(), view: null }
}

const rowToWatch = (r: WatchRow): WorldWatch => ({
  id: r.id, owner: r.owner, dotId: r.dot_id, name: r.name, target: r.target, intervalSeconds: r.interval_seconds,
  kind: r.kind === 'github' || r.kind === 'web' || r.kind === 'webhook' ? r.kind : 'web',
  view: r.view && (PUBLIC_GITHUB_VIEWS as readonly string[]).includes(r.view) ? r.view as PublicGitHubView : null,
  enabled: r.enabled === 1, lastFingerprint: r.last_fingerprint, lastPreview: r.last_preview,
  lastCheckedAt: r.last_checked_at, lastChangedAt: r.last_changed_at, changeCount: r.change_count,
  lastError: r.last_error, createdAt: r.created_at, updatedAt: r.updated_at,
})

function fingerprintGitHub(view: PublicGitHubView, target: string, payload: Readonly<Record<string, unknown>>) {
  if (view === 'readme') {
    const text = typeof payload.text === 'string' ? payload.text.replace(/\s+/g, ' ').trim() : ''
    const path = typeof payload.path === 'string' ? payload.path : 'README.md'
    return { fingerprint: sha256Hex(JSON.stringify(['readme', path, text])), preview: clipPreview(`${target} ${path}: ${text.slice(0, 300)}`) }
  }
  const rows: unknown[] = []
  let first = ''
  for (const r of Array.isArray(payload.items) ? payload.items : []) {
    if (!isRecord(r)) continue
    if (view === 'releases') {
      const tag = typeof r.tag_name === 'string' ? r.tag_name : '', name = typeof r.name === 'string' ? r.name : ''
      rows.push([tag, name, r.draft === true, r.prerelease === true, typeof r.published_at === 'string' ? r.published_at : null])
      if (!first && tag) first = name && name !== tag ? `${tag} (${name})` : tag
    } else if (view === 'ci') {
      const id = typeof r.id === 'number' ? r.id : 0, name = typeof r.name === 'string' ? r.name : '', st = typeof r.status === 'string' ? r.status : '', c = typeof r.conclusion === 'string' ? r.conclusion : null
      rows.push([id, name, st, c])
      if (!first) first = `#${id} ${name}: ${st}${c ? `/${c}` : ''}`
    } else {
      const num = typeof r.number === 'number' ? r.number : 0, title = typeof r.title === 'string' ? r.title : '', st = typeof r.state === 'string' ? r.state : ''
      rows.push(view === 'prs' ? [num, title, st, r.draft === true] : [num, title, st])
      if (!first) first = `#${num} [${st}] ${title}`
    }
  }
  return { fingerprint: sha256Hex(JSON.stringify([view, rows])), preview: clipPreview(rows.length ? `${target} (${view}): ${rows.length} items; latest ${first}` : `${target} (${view}): 0 items`) }
}

/** Zero-cost model-free world watchers engine backed by SQLite. Fires onChange only on fingerprint changes. */
export class SupervisorWorldWatchers {
  private readonly s: StmtCache
  private readonly clock: () => number
  private readonly paused: () => boolean
  private readonly authorized: (owner: string) => boolean
  private readonly onChange: (event: WorldWatchChangeEvent) => Promise<void> | void
  private readonly onError: ((error: unknown, watch?: WorldWatch) => void) | undefined
  private readonly githubRead: (input: PublicGitHubReadInput, signal?: AbortSignal) => Promise<Readonly<Record<string, unknown>>>
  private readonly webFetch: (input: WebFetchInput, signal?: AbortSignal) => Promise<WebFetchResult>
  private readonly tickIntervalMs: number
  private timer: ReturnType<typeof setInterval> | undefined
  private started = false
  private ticking = false
  private disposed = false
  private activeAbort: AbortController | undefined

  constructor(db: Database, options: WorldWatchOptions) {
    this.clock = options.clock ?? Date.now
    this.paused = options.paused ?? (() => false)
    this.authorized = options.authorized ?? (() => true)
    this.onChange = options.onChange
    this.onError = options.onError
    this.githubRead = options.githubRead ?? ((i, sig) => readPublicGitHubRepository(i, sig ? { signal: sig } : {}))
    this.webFetch = options.webFetch ?? ((i, sig) => superagentWebFetch(i, sig ? { signal: sig } : {}))
    this.tickIntervalMs = Math.max(10, Math.trunc(options.tickIntervalMs ?? 60_000))
    this.s = new StmtCache(db)
    db.exec(`CREATE TABLE IF NOT EXISTS hub_superagent_world_watches (
      id TEXT PRIMARY KEY, owner TEXT NOT NULL, dot_id TEXT, name TEXT NOT NULL, kind TEXT NOT NULL,
      target TEXT NOT NULL, view TEXT, interval_seconds INTEGER NOT NULL, enabled INTEGER NOT NULL DEFAULT 1,
      last_fingerprint TEXT, last_preview TEXT, last_checked_at INTEGER, last_changed_at INTEGER,
      change_count INTEGER NOT NULL DEFAULT 0, last_error TEXT, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL);
      CREATE INDEX IF NOT EXISTS idx_superagent_world_watches_owner_enabled ON hub_superagent_world_watches (owner, enabled, kind);
      CREATE INDEX IF NOT EXISTS idx_superagent_world_watches_owner_dot ON hub_superagent_world_watches (owner, dot_id);`)
  }

  private countActive(owner: string): number {
    return this.s.q<{ count: number }, [string]>('SELECT COUNT(*) AS count FROM hub_superagent_world_watches WHERE owner=? AND enabled=1').get(owner)?.count ?? 0
  }

  create(owner: string, input: CreateWorldWatchInput): WorldWatch {
    const o = validOwner(owner), name = requireBoundedChars(input.name, 80, 'World watcher name must contain 1..80 printable characters')
    const kind = requireEnum(input.kind, WORLD_WATCH_KINDS, `Invalid world watch kind '${String(input.kind)}'; allowed: ${WORLD_WATCH_KINDS.join(', ')}`)
    const { target, view } = validateTarget(kind, input.target, input.view)
    const interval = input.intervalSeconds ?? DEFAULT_WORLD_WATCH_INTERVAL_SECONDS
    if (!Number.isSafeInteger(interval) || interval < MIN_WORLD_WATCH_INTERVAL_SECONDS || interval > MAX_WORLD_WATCH_INTERVAL_SECONDS) {
      throw new Error(`intervalSeconds must be an integer from ${MIN_WORLD_WATCH_INTERVAL_SECONDS} (5 min) to ${MAX_WORLD_WATCH_INTERVAL_SECONDS} (24 h)`)
    }
    const dotId = validDotId(input.dotId)
    if (this.countActive(o) >= MAX_ACTIVE_WORLD_WATCHES) throw new Error(`Maximum of ${MAX_ACTIVE_WORLD_WATCHES} active world watchers per owner reached`)
    const now = this.clock(), id = `ww_${randomUUID().replaceAll('-', '').slice(0, 16)}`
    this.s.q(`INSERT INTO hub_superagent_world_watches
      (id,owner,dot_id,name,kind,target,view,interval_seconds,enabled,last_fingerprint,last_preview,last_checked_at,last_changed_at,change_count,last_error,created_at,updated_at)
      VALUES (?,?,?,?,?,?,?,?,1,NULL,NULL,NULL,NULL,0,NULL,?,?)`).run(id, o, dotId, name, kind, target, view, interval, now, now)
    this.refreshTimer()
    return this.get(o, id)!
  }

  get(owner: string, id: string): WorldWatch | undefined {
    const o = validOwner(owner), t = id.trim()
    if (!t) return undefined
    const row = this.s.q<WatchRow, [string, string]>('SELECT * FROM hub_superagent_world_watches WHERE owner=? AND id=?').get(o, t)
    return row ? rowToWatch(row) : undefined
  }

  list(owner: string, dotId?: string): readonly WorldWatch[] {
    const o = validOwner(owner), d = validDotId(dotId)
    return (d === null
      ? this.s.q<WatchRow, [string]>('SELECT * FROM hub_superagent_world_watches WHERE owner=? ORDER BY created_at DESC, id ASC').all(o)
      : this.s.q<WatchRow, [string, string]>('SELECT * FROM hub_superagent_world_watches WHERE owner=? AND dot_id=? ORDER BY created_at DESC, id ASC').all(o, d)
    ).map(rowToWatch)
  }

  toggle(owner: string, id: string, enabled: boolean): WorldWatch {
    const o = validOwner(owner), existing = this.get(o, id)
    if (!existing) throw new Error(`World watcher '${id}' not found`)
    if (enabled && !existing.enabled && this.countActive(o) >= MAX_ACTIVE_WORLD_WATCHES) throw new Error(`Maximum of ${MAX_ACTIVE_WORLD_WATCHES} active world watchers per owner reached`)
    this.s.q('UPDATE hub_superagent_world_watches SET enabled=?, updated_at=? WHERE owner=? AND id=?').run(enabled ? 1 : 0, this.clock(), o, existing.id)
    this.refreshTimer()
    return this.get(o, existing.id)!
  }

  remove(owner: string, id: string): boolean {
    const o = validOwner(owner), t = id.trim()
    if (!t) return false
    const ok = this.s.q('DELETE FROM hub_superagent_world_watches WHERE owner=? AND id=?').run(o, t).changes > 0
    if (ok) this.refreshTimer()
    return ok
  }

  async checkNow(owner: string, id: string, signal?: AbortSignal): Promise<WorldWatchCheckResult> {
    signal?.throwIfAborted()
    const w = this.get(validOwner(owner), id)
    if (!w) throw new Error(`World watcher '${id}' not found`)
    if (w.kind === 'webhook') throw new Error('Webhook watchers are push-triggered via triggerWebhook and cannot be polled')
    return await this.runPollCheck(w, signal)
  }

  async triggerWebhook(owner: string, id: string, payload: unknown): Promise<WorldWatchCheckResult> {
    const o = validOwner(owner)
    if (this.disposed) throw new Error('World watchers service has been disposed')
    if (this.paused()) throw new Error('World watchers are paused')
    if (!this.authorized(o)) throw new Error('Owner is not authorized for world watcher triggers')
    const watch = this.get(o, id)
    if (!watch) throw new Error(`World watcher '${id}' not found`)
    if (watch.kind !== 'webhook') throw new Error(`World watcher '${id}' is not a webhook watcher`)
    if (!watch.enabled) throw new Error(`World watcher '${id}' is disabled`)
    let raw: string
    if (typeof payload === 'string') raw = payload
    else { try { raw = JSON.stringify(payload ?? {}) } catch { throw new Error('Webhook payload must be JSON-serializable') } }
    if (Buffer.byteLength(raw, 'utf8') > MAX_WEBHOOK_PAYLOAD_BYTES) throw new Error(`Webhook payload exceeds ${MAX_WEBHOOK_PAYLOAD_BYTES} bytes limit`)
    const clean = redactString(raw).replace(/\0/g, '').trim()
    if (!clean) throw new Error('Webhook payload must not be empty')
    const preview = clipPreview(clean), fp = sha256Hex(clean), now = this.clock()
    if (watch.lastFingerprint === fp) {
      this.markChecked(watch, now, null)
      return { watch: this.get(o, watch.id)!, changed: false, baseline: false, fingerprint: fp, preview }
    }
    return await this.recordChange(watch, fp, preview, now, w => clipPreview(`Webhook '${w.name}' (${w.target}) received new event: ${preview}`))
  }

  private markChecked(watch: WorldWatch, now: number, err: string | null): void {
    this.s.q('UPDATE hub_superagent_world_watches SET last_checked_at=?, last_error=?, updated_at=? WHERE owner=? AND id=?').run(now, err, now, watch.owner, watch.id)
  }

  private async recordChange(watch: WorldWatch, fp: string, preview: string, now: number, fmt: (u: WorldWatch) => string): Promise<WorldWatchCheckResult> {
    this.s.q('UPDATE hub_superagent_world_watches SET last_fingerprint=?, last_preview=?, last_checked_at=?, last_changed_at=?, change_count=change_count+1, last_error=NULL, updated_at=? WHERE owner=? AND id=?')
      .run(fp, preview, now, now, now, watch.owner, watch.id)
    const updated = this.get(watch.owner, watch.id)!
    await this.onChange({ watch: updated, summary: fmt(updated), previousFingerprint: watch.lastFingerprint, nextFingerprint: fp, preview, untrusted: true })
    return { watch: updated, changed: true, baseline: false, fingerprint: fp, preview }
  }

  private async runPollCheck(watch: WorldWatch, signal?: AbortSignal): Promise<WorldWatchCheckResult> {
    signal?.throwIfAborted()
    let fp: string, preview: string
    try {
      if (watch.kind === 'github') {
        const view: PublicGitHubView = watch.view ?? 'releases'
        ;({ fingerprint: fp, preview } = fingerprintGitHub(view, watch.target, await this.githubRead({ repository: watch.target, view }, signal)))
      } else {
        const fetched = await this.webFetch({ url: watch.target }, signal), title = fetched.title?.trim() ?? '', norm = fetched.text.replace(/\s+/g, ' ').trim()
        fp = sha256Hex(JSON.stringify(['web', title, norm]))
        preview = clipPreview(title ? `${title}: ${norm.slice(0, 320)}` : `${watch.target}: ${norm.slice(0, 320)}`)
      }
    } catch (error) {
      if (signal?.aborted || this.disposed) throw error
      const now = this.clock(), msg = clipPreview(error instanceof Error ? error.message : String(error), 300)
      this.markChecked(watch, now, msg)
      const updated = this.get(watch.owner, watch.id) ?? { ...watch, lastCheckedAt: now, lastError: msg, updatedAt: now }
      this.onError?.(error, updated)
      return { watch: updated, changed: false, baseline: false, fingerprint: updated.lastFingerprint ?? '', preview: updated.lastPreview ?? '', error: msg }
    }
    if (this.disposed) return { watch, changed: false, baseline: false, fingerprint: fp, preview }
    const now = this.clock()
    if (watch.lastFingerprint === null) {
      this.s.q('UPDATE hub_superagent_world_watches SET last_fingerprint=?, last_preview=?, last_checked_at=?, last_error=NULL, updated_at=? WHERE owner=? AND id=?').run(fp, preview, now, now, watch.owner, watch.id)
      return { watch: this.get(watch.owner, watch.id)!, changed: false, baseline: true, fingerprint: fp, preview }
    }
    if (watch.lastFingerprint === fp) {
      this.markChecked(watch, now, null)
      const updated = this.get(watch.owner, watch.id)!
      return { watch: updated, changed: false, baseline: false, fingerprint: fp, preview: updated.lastPreview ?? preview }
    }
    const prevLabel = watch.lastPreview ? ` (was: ${watch.lastPreview.slice(0, 120)})` : ''
    return await this.recordChange(watch, fp, preview, now, u => clipPreview(`Watcher '${u.name}' (${u.kind}:${u.target}${u.view ? `/${u.view}` : ''}) changed: ${preview}${prevLabel}`))
  }

  get timerActive(): boolean { return this.timer !== undefined }
  private clearTimer(): void { if (this.timer !== undefined) { clearInterval(this.timer); this.timer = undefined } }

  private refreshTimer(): void {
    let hasPollable = false
    if (!this.disposed && this.started) {
      try { hasPollable = (this.s.q<{ count: number }, []>("SELECT COUNT(*) AS count FROM hub_superagent_world_watches WHERE enabled=1 AND kind!='webhook'").get()?.count ?? 0) > 0 } catch { hasPollable = false }
    }
    if (!hasPollable) { this.clearTimer(); return }
    if (this.timer !== undefined) return
    this.timer = setInterval(() => { void this.tick().catch(err => { if (!this.disposed) this.onError?.(err) }) }, this.tickIntervalMs)
    this.timer.unref?.()
  }

  private safeIsPaused(): boolean {
    try { return this.paused() } catch (error) { if (!this.disposed) this.onError?.(error); this.clearTimer(); return true }
  }

  async tick(now?: number): Promise<readonly WorldWatchCheckResult[]> {
    if (this.disposed || this.ticking || this.safeIsPaused()) return []
    this.ticking = true
    const controller = new AbortController(); this.activeAbort = controller
    const current = now ?? this.clock(), results: WorldWatchCheckResult[] = []
    try {
      let dueRows: WatchRow[]
      try {
        dueRows = this.s.q<WatchRow, [number]>(
          `SELECT * FROM hub_superagent_world_watches WHERE enabled=1 AND kind!='webhook'
           AND (last_checked_at IS NULL OR (last_checked_at + (interval_seconds * 1000)) <= ?) ORDER BY COALESCE(last_checked_at, 0) ASC, id ASC`,
        ).all(current)
      } catch (error) { this.clearTimer(); if (!this.disposed) this.onError?.(error); return [] }
      for (const row of dueRows) {
        if (this.disposed || controller.signal.aborted || this.safeIsPaused()) break
        const watch = rowToWatch(row)
        let allowed = false
        try { allowed = this.authorized(watch.owner) } catch (error) { if (!this.disposed) this.onError?.(error, watch); continue }
        if (!allowed) continue
        try { results.push(await this.runPollCheck(watch, controller.signal)) } catch (error) {
          if (this.disposed || controller.signal.aborted) break
          this.onError?.(error, watch)
        }
      }
      return results
    } finally { if (this.activeAbort === controller) this.activeAbort = undefined; this.ticking = false }
  }

  start(): void { if (!this.disposed) { this.started = true; this.refreshTimer() } }
  dispose(): void { if (!this.disposed) { this.disposed = true; this.started = false; this.clearTimer(); this.activeAbort?.abort(); this.activeAbort = undefined; this.s.clear() } }
}
