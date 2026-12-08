// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'
import { randomUUID } from 'node:crypto'

import {
  PUBLIC_GITHUB_VIEWS,
  readPublicGitHubRepository,
  type PublicGitHubReadInput,
  type PublicGitHubView,
} from '../../../daemon/superagentGitHub.js'
import { redactString } from '../../../security/redact.js'
import { checkUrl } from '../../../security/urlSafety.js'
import { isRecord } from '../../protocol.js'
import { superagentWebFetch, type WebFetchInput, type WebFetchResult } from './webResearch.js'

export const WORLD_WATCH_KINDS = ['github', 'web', 'webhook'] as const
export type WorldWatchKind = (typeof WORLD_WATCH_KINDS)[number]

export const MAX_ACTIVE_WORLD_WATCHES = 30
export const MIN_WORLD_WATCH_INTERVAL_SECONDS = 300
export const MAX_WORLD_WATCH_INTERVAL_SECONDS = 86_400
export const DEFAULT_WORLD_WATCH_INTERVAL_SECONDS = 900
export const MAX_WEBHOOK_PAYLOAD_BYTES = 16 * 1024

const MAX_OWNER_CHARS = 200
const MAX_DOT_ID_CHARS = 120
const MAX_NAME_CHARS = 80
const MAX_TARGET_CHARS = 512
const MAX_PREVIEW_CHARS = 500
const MAX_ERROR_CHARS = 300
const DEFAULT_TICK_INTERVAL_MS = 60_000
const CONTROL_CHAR_RE = /[\u0000-\u001f\u007f]/
const GITHUB_OWNER_RE = /^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$/
const GITHUB_NAME_RE = /^[A-Za-z0-9_.-]{1,100}$/
const WEBHOOK_SLUG_RE = /^[a-z0-9][a-z0-9._:/-]{0,127}$/i

export interface WorldWatch {
  readonly id: string
  readonly owner: string
  readonly dotId: string | null
  readonly name: string
  readonly kind: WorldWatchKind
  readonly target: string
  readonly view: PublicGitHubView | null
  readonly intervalSeconds: number
  readonly enabled: boolean
  readonly lastFingerprint: string | null
  readonly lastPreview: string | null
  readonly lastCheckedAt: number | null
  readonly lastChangedAt: number | null
  readonly changeCount: number
  readonly lastError: string | null
  readonly createdAt: number
  readonly updatedAt: number
}

export interface CreateWorldWatchInput {
  readonly name: string
  readonly kind: WorldWatchKind
  readonly target: string
  readonly view?: PublicGitHubView
  readonly intervalSeconds?: number
  readonly dotId?: string
}

export interface WorldWatchChangeEvent {
  readonly watch: WorldWatch
  readonly summary: string
  readonly previousFingerprint: string | null
  readonly nextFingerprint: string
  readonly preview: string
  readonly untrusted: true
}

export interface WorldWatchCheckResult {
  readonly watch: WorldWatch
  readonly changed: boolean
  readonly baseline: boolean
  readonly fingerprint: string
  readonly preview: string
  readonly error?: string
}

export interface WorldWatchOptions {
  readonly clock?: () => number
  readonly paused?: () => boolean
  readonly authorized?: (owner: string) => boolean
  readonly onChange: (event: WorldWatchChangeEvent) => Promise<void> | void
  readonly onError?: (error: unknown, watch?: WorldWatch) => void
  readonly githubRead?: (input: PublicGitHubReadInput, signal?: AbortSignal) => Promise<Readonly<Record<string, unknown>>>
  readonly webFetch?: (input: WebFetchInput, signal?: AbortSignal) => Promise<WebFetchResult>
  readonly tickIntervalMs?: number
}

interface WorldWatchRow {
  id: string
  owner: string
  dot_id: string | null
  name: string
  kind: string
  target: string
  view: string | null
  interval_seconds: number
  enabled: number
  last_fingerprint: string | null
  last_preview: string | null
  last_checked_at: number | null
  last_changed_at: number | null
  change_count: number
  last_error: string | null
  created_at: number
  updated_at: number
}

function sha256Hex(value: string): string {
  return new Bun.CryptoHasher('sha256').update(value).digest('hex')
}

function clipPreview(value: string, maxChars = MAX_PREVIEW_CHARS): string {
  const clean = redactString(value).replace(/[\0\r\n]+/g, ' ').replace(/\s+/g, ' ').trim()
  return clean.length <= maxChars ? clean : `${clean.slice(0, Math.max(0, maxChars - 1))}…`
}

function validateOwner(owner: string): string {
  const trimmed = owner.trim()
  if (trimmed === '' || trimmed.length > MAX_OWNER_CHARS || CONTROL_CHAR_RE.test(trimmed)) {
    throw new Error('World watcher owner must contain 1..200 printable characters')
  }
  return trimmed
}

function validateName(name: string): string {
  const trimmed = name.trim()
  if (trimmed === '' || trimmed.length > MAX_NAME_CHARS || CONTROL_CHAR_RE.test(trimmed)) {
    throw new Error(`World watcher name must contain 1..${MAX_NAME_CHARS} printable characters`)
  }
  return trimmed
}

function validateDotId(dotId: string | undefined): string | null {
  if (dotId === undefined) return null
  const trimmed = dotId.trim()
  if (trimmed === '' || trimmed.length > MAX_DOT_ID_CHARS || CONTROL_CHAR_RE.test(trimmed)) {
    throw new Error(`World watcher dotId must contain 1..${MAX_DOT_ID_CHARS} printable characters`)
  }
  return trimmed
}

function validateIntervalSeconds(raw: number | undefined): number {
  const seconds = raw ?? DEFAULT_WORLD_WATCH_INTERVAL_SECONDS
  if (!Number.isSafeInteger(seconds) || seconds < MIN_WORLD_WATCH_INTERVAL_SECONDS || seconds > MAX_WORLD_WATCH_INTERVAL_SECONDS) {
    throw new Error(
      `intervalSeconds must be an integer from ${MIN_WORLD_WATCH_INTERVAL_SECONDS} (5 min) to ${MAX_WORLD_WATCH_INTERVAL_SECONDS} (24 h)`,
    )
  }
  return seconds
}

function validateTargetAndView(
  kind: WorldWatchKind,
  rawTarget: string,
  rawView: PublicGitHubView | undefined,
): { readonly target: string; readonly view: PublicGitHubView | null } {
  const target = rawTarget.trim()
  if (target === '' || target.length > MAX_TARGET_CHARS || CONTROL_CHAR_RE.test(target)) {
    throw new Error(`World watcher target must contain 1..${MAX_TARGET_CHARS} printable characters`)
  }

  if (kind === 'github') {
    const parts = target.split('/')
    const [owner, repo] = parts
    if (
      parts.length !== 2
      || owner === undefined
      || repo === undefined
      || !GITHUB_OWNER_RE.test(owner)
      || !GITHUB_NAME_RE.test(repo)
      || repo === '.'
      || repo === '..'
    ) {
      throw new Error('GitHub watch target must be an explicit owner/name repository')
    }
    const view: PublicGitHubView = rawView ?? 'releases'
    if (!(PUBLIC_GITHUB_VIEWS as readonly string[]).includes(view)) {
      throw new Error(`Invalid GitHub watch view '${String(view)}'; allowed: ${PUBLIC_GITHUB_VIEWS.join(', ')}`)
    }
    return { target: `${owner}/${repo}`, view }
  }

  if (rawView !== undefined) {
    throw new Error(`Watch view is only supported for kind 'github'`)
  }

  if (kind === 'web') {
    let parsed: URL
    try {
      parsed = new URL(target)
    } catch {
      throw new Error('Web watch target must be a valid public http:// or https:// URL')
    }
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      throw new Error(`Web watch refused scheme '${parsed.protocol}'; only public http:// and https:// URLs are allowed`)
    }
    const decision = checkUrl(target)
    if (!decision.allowed) {
      throw new Error(`Web watch refused target URL: ${decision.reason}`)
    }
    return { target: parsed.toString(), view: null }
  }

  // kind === 'webhook'
  if (!WEBHOOK_SLUG_RE.test(target)) {
    throw new Error('Webhook watch target must be a safe topic slug (letters, digits, . _ : / -)')
  }
  return { target: target.toLowerCase(), view: null }
}

function rowToWatch(row: WorldWatchRow): WorldWatch {
  const kind: WorldWatchKind = row.kind === 'github' || row.kind === 'web' || row.kind === 'webhook' ? row.kind : 'web'
  const view: PublicGitHubView | null = row.view !== null && (PUBLIC_GITHUB_VIEWS as readonly string[]).includes(row.view)
    ? (row.view as PublicGitHubView)
    : null
  return {
    id: row.id,
    owner: row.owner,
    dotId: row.dot_id,
    name: row.name,
    kind,
    target: row.target,
    view,
    intervalSeconds: row.interval_seconds,
    enabled: row.enabled === 1,
    lastFingerprint: row.last_fingerprint,
    lastPreview: row.last_preview,
    lastCheckedAt: row.last_checked_at,
    lastChangedAt: row.last_changed_at,
    changeCount: row.change_count,
    lastError: row.last_error,
    createdAt: row.created_at,
    updatedAt: row.updated_at,
  }
}

function fingerprintGitHub(
  view: PublicGitHubView,
  target: string,
  payload: Readonly<Record<string, unknown>>,
): { readonly fingerprint: string; readonly preview: string } {
  if (view === 'readme') {
    const text = typeof payload.text === 'string' ? payload.text.replace(/\s+/g, ' ').trim() : ''
    const path = typeof payload.path === 'string' ? payload.path : 'README.md'
    const fingerprint = sha256Hex(JSON.stringify(['readme', path, text]))
    const preview = clipPreview(`${target} ${path}: ${text.slice(0, 300)}`)
    return { fingerprint, preview }
  }

  const rawItems = Array.isArray(payload.items) ? payload.items : []
  const stableRows: unknown[] = []
  let firstSummary = ''

  for (const row of rawItems) {
    if (!isRecord(row)) continue
    if (view === 'releases') {
      const tag = typeof row.tag_name === 'string' ? row.tag_name : ''
      const name = typeof row.name === 'string' ? row.name : ''
      const draft = row.draft === true
      const prerelease = row.prerelease === true
      const published = typeof row.published_at === 'string' ? row.published_at : null
      stableRows.push([tag, name, draft, prerelease, published])
      if (firstSummary === '' && tag !== '') firstSummary = name && name !== tag ? `${tag} (${name})` : tag
    } else if (view === 'ci') {
      const id = typeof row.id === 'number' ? row.id : 0
      const name = typeof row.name === 'string' ? row.name : ''
      const status = typeof row.status === 'string' ? row.status : ''
      const conclusion = typeof row.conclusion === 'string' ? row.conclusion : null
      stableRows.push([id, name, status, conclusion])
      if (firstSummary === '') firstSummary = `#${id} ${name}: ${status}${conclusion ? `/${conclusion}` : ''}`
    } else {
      // issues | prs
      const num = typeof row.number === 'number' ? row.number : 0
      const title = typeof row.title === 'string' ? row.title : ''
      const state = typeof row.state === 'string' ? row.state : ''
      const draft = view === 'prs' ? row.draft === true : undefined
      stableRows.push(view === 'prs' ? [num, title, state, draft] : [num, title, state])
      if (firstSummary === '') firstSummary = `#${num} [${state}] ${title}`
    }
  }

  const fingerprint = sha256Hex(JSON.stringify([view, stableRows]))
  const preview = clipPreview(
    stableRows.length === 0
      ? `${target} (${view}): 0 items`
      : `${target} (${view}): ${stableRows.length} items; latest ${firstSummary}`,
  )
  return { fingerprint, preview }
}

function fingerprintWeb(target: string, result: WebFetchResult): { readonly fingerprint: string; readonly preview: string } {
  const title = result.title?.trim() ?? ''
  const normalizedText = result.text.replace(/\s+/g, ' ').trim()
  const fingerprint = sha256Hex(JSON.stringify(['web', title, normalizedText]))
  const preview = clipPreview(title !== '' ? `${title}: ${normalizedText.slice(0, 320)}` : `${target}: ${normalizedText.slice(0, 320)}`)
  return { fingerprint, preview }
}

function normalizeWebhookPayload(payload: unknown): { readonly serialized: string; readonly preview: string } {
  const raw = typeof payload === 'string'
    ? payload
    : (() => {
        try {
          return JSON.stringify(payload ?? {})
        } catch {
          throw new Error('Webhook payload must be JSON-serializable')
        }
      })()
  if (Buffer.byteLength(raw, 'utf8') > MAX_WEBHOOK_PAYLOAD_BYTES) {
    throw new Error(`Webhook payload exceeds ${MAX_WEBHOOK_PAYLOAD_BYTES} bytes limit`)
  }
  const clean = redactString(raw).replace(/\0/g, '').trim()
  if (clean === '') {
    throw new Error('Webhook payload must not be empty')
  }
  return { serialized: clean, preview: clipPreview(clean) }
}

/**
 * Zero-cost model-free world watchers engine backed by SQLite.
 * Polls GitHub / public Web endpoints (and accepts webhook triggers), computes
 * SHA-256 fingerprints, and fires `onChange` ONLY when state actually changes —
 * costing $0 LLM tokens on unchanged checks.
 */
export class SupervisorWorldWatchers {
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

  constructor(private readonly db: Database, options: WorldWatchOptions) {
    this.clock = options.clock ?? (() => Date.now())
    this.paused = options.paused ?? (() => false)
    this.authorized = options.authorized ?? (() => true)
    this.onChange = options.onChange
    this.onError = options.onError
    this.githubRead = options.githubRead
      ?? ((input, signal) => readPublicGitHubRepository(input, signal === undefined ? {} : { signal }))
    this.webFetch = options.webFetch
      ?? ((input, signal) => superagentWebFetch(input, signal === undefined ? {} : { signal }))
    this.tickIntervalMs = Math.max(10, Math.trunc(options.tickIntervalMs ?? DEFAULT_TICK_INTERVAL_MS))

    this.db.exec(`
      CREATE TABLE IF NOT EXISTS hub_superagent_world_watches (
        id TEXT PRIMARY KEY,
        owner TEXT NOT NULL,
        dot_id TEXT,
        name TEXT NOT NULL,
        kind TEXT NOT NULL,
        target TEXT NOT NULL,
        view TEXT,
        interval_seconds INTEGER NOT NULL,
        enabled INTEGER NOT NULL DEFAULT 1,
        last_fingerprint TEXT,
        last_preview TEXT,
        last_checked_at INTEGER,
        last_changed_at INTEGER,
        change_count INTEGER NOT NULL DEFAULT 0,
        last_error TEXT,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_superagent_world_watches_owner_enabled
        ON hub_superagent_world_watches (owner, enabled, kind);
      CREATE INDEX IF NOT EXISTS idx_superagent_world_watches_owner_dot
        ON hub_superagent_world_watches (owner, dot_id);
    `)
  }

  private countActive(owner: string): number {
    const row = this.db
      .query<{ count: number }, [string]>(
        'SELECT COUNT(*) AS count FROM hub_superagent_world_watches WHERE owner = ? AND enabled = 1',
      )
      .get(owner)
    return row?.count ?? 0
  }

  create(owner: string, input: CreateWorldWatchInput): WorldWatch {
    const safeOwner = validateOwner(owner)
    const name = validateName(input.name)
    const kind = input.kind
    if (!(WORLD_WATCH_KINDS as readonly string[]).includes(kind)) {
      throw new Error(`Invalid world watch kind '${String(kind)}'; allowed: ${WORLD_WATCH_KINDS.join(', ')}`)
    }
    const { target, view } = validateTargetAndView(kind, input.target, input.view)
    const intervalSeconds = validateIntervalSeconds(input.intervalSeconds)
    const dotId = validateDotId(input.dotId)

    if (this.countActive(safeOwner) >= MAX_ACTIVE_WORLD_WATCHES) {
      throw new Error(`Maximum of ${MAX_ACTIVE_WORLD_WATCHES} active world watchers per owner reached`)
    }

    const now = this.clock()
    const id = `ww_${randomUUID().replaceAll('-', '').slice(0, 16)}`
    this.db
      .query(
        `INSERT INTO hub_superagent_world_watches
          (id, owner, dot_id, name, kind, target, view, interval_seconds, enabled,
           last_fingerprint, last_preview, last_checked_at, last_changed_at, change_count, last_error, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, NULL, NULL, NULL, NULL, 0, NULL, ?, ?)`,
      )
      .run(id, safeOwner, dotId, name, kind, target, view, intervalSeconds, now, now)

    this.refreshTimer()
    return this.get(safeOwner, id)!
  }

  get(owner: string, id: string): WorldWatch | undefined {
    const safeOwner = validateOwner(owner)
    const trimmedId = id.trim()
    if (trimmedId === '') return undefined
    const row = this.db
      .query<WorldWatchRow, [string, string]>(
        'SELECT * FROM hub_superagent_world_watches WHERE owner = ? AND id = ?',
      )
      .get(safeOwner, trimmedId)
    return row ? rowToWatch(row) : undefined
  }

  list(owner: string, dotId?: string): readonly WorldWatch[] {
    const safeOwner = validateOwner(owner)
    const safeDotId = validateDotId(dotId)
    const rows = safeDotId === null
      ? this.db
          .query<WorldWatchRow, [string]>(
            'SELECT * FROM hub_superagent_world_watches WHERE owner = ? ORDER BY created_at DESC, id ASC',
          )
          .all(safeOwner)
      : this.db
          .query<WorldWatchRow, [string, string]>(
            'SELECT * FROM hub_superagent_world_watches WHERE owner = ? AND dot_id = ? ORDER BY created_at DESC, id ASC',
          )
          .all(safeOwner, safeDotId)
    return rows.map(rowToWatch)
  }

  toggle(owner: string, id: string, enabled: boolean): WorldWatch {
    const safeOwner = validateOwner(owner)
    const existing = this.get(safeOwner, id)
    if (existing === undefined) throw new Error(`World watcher '${id}' not found`)
    if (enabled && !existing.enabled && this.countActive(safeOwner) >= MAX_ACTIVE_WORLD_WATCHES) {
      throw new Error(`Maximum of ${MAX_ACTIVE_WORLD_WATCHES} active world watchers per owner reached`)
    }
    const now = this.clock()
    this.db
      .query('UPDATE hub_superagent_world_watches SET enabled = ?, updated_at = ? WHERE owner = ? AND id = ?')
      .run(enabled ? 1 : 0, now, safeOwner, existing.id)
    this.refreshTimer()
    return this.get(safeOwner, existing.id)!
  }

  remove(owner: string, id: string): boolean {
    const safeOwner = validateOwner(owner)
    const trimmedId = id.trim()
    if (trimmedId === '') return false
    const result = this.db
      .query('DELETE FROM hub_superagent_world_watches WHERE owner = ? AND id = ?')
      .run(safeOwner, trimmedId)
    if (result.changes > 0) this.refreshTimer()
    return result.changes > 0
  }

  async checkNow(owner: string, id: string, signal?: AbortSignal): Promise<WorldWatchCheckResult> {
    signal?.throwIfAborted()
    const safeOwner = validateOwner(owner)
    const watch = this.get(safeOwner, id)
    if (watch === undefined) throw new Error(`World watcher '${id}' not found`)
    if (watch.kind === 'webhook') {
      throw new Error('Webhook watchers are push-triggered via triggerWebhook and cannot be polled')
    }
    return await this.runPollCheck(watch, signal)
  }

  async triggerWebhook(owner: string, id: string, payload: unknown): Promise<WorldWatchCheckResult> {
    const safeOwner = validateOwner(owner)
    if (this.disposed) throw new Error('World watchers service has been disposed')
    if (this.paused()) throw new Error('World watchers are paused')
    if (!this.authorized(safeOwner)) throw new Error('Owner is not authorized for world watcher triggers')

    const watch = this.get(safeOwner, id)
    if (watch === undefined) throw new Error(`World watcher '${id}' not found`)
    if (watch.kind !== 'webhook') throw new Error(`World watcher '${id}' is not a webhook watcher`)
    if (!watch.enabled) throw new Error(`World watcher '${id}' is disabled`)

    const { serialized, preview } = normalizeWebhookPayload(payload)
    const fingerprint = sha256Hex(serialized)
    const now = this.clock()

    if (watch.lastFingerprint === fingerprint) {
      this.db
        .query(
          'UPDATE hub_superagent_world_watches SET last_checked_at = ?, last_error = NULL, updated_at = ? WHERE owner = ? AND id = ?',
        )
        .run(now, now, safeOwner, watch.id)
      const updated = this.get(safeOwner, watch.id)!
      return { watch: updated, changed: false, baseline: false, fingerprint, preview }
    }

    const previousFingerprint = watch.lastFingerprint
    this.db
      .query(
        `UPDATE hub_superagent_world_watches
         SET last_fingerprint = ?, last_preview = ?, last_checked_at = ?, last_changed_at = ?,
             change_count = change_count + 1, last_error = NULL, updated_at = ?
         WHERE owner = ? AND id = ?`,
      )
      .run(fingerprint, preview, now, now, now, safeOwner, watch.id)

    const updated = this.get(safeOwner, watch.id)!
    const summary = clipPreview(`Webhook '${updated.name}' (${updated.target}) received new event: ${preview}`)
    await this.onChange({
      watch: updated,
      summary,
      previousFingerprint,
      nextFingerprint: fingerprint,
      preview,
      untrusted: true,
    })
    return { watch: updated, changed: true, baseline: false, fingerprint, preview }
  }

  private async runPollCheck(watch: WorldWatch, signal?: AbortSignal): Promise<WorldWatchCheckResult> {
    signal?.throwIfAborted()
    let fingerprint: string
    let preview: string
    try {
      if (watch.kind === 'github') {
        const view: PublicGitHubView = watch.view ?? 'releases'
        const payload = await this.githubRead({ repository: watch.target, view }, signal)
        const computed = fingerprintGitHub(view, watch.target, payload)
        fingerprint = computed.fingerprint
        preview = computed.preview
      } else {
        const fetched = await this.webFetch({ url: watch.target }, signal)
        const computed = fingerprintWeb(watch.target, fetched)
        fingerprint = computed.fingerprint
        preview = computed.preview
      }
    } catch (error) {
      if (signal?.aborted || this.disposed) throw error
      const now = this.clock()
      const message = clipPreview(error instanceof Error ? error.message : String(error), MAX_ERROR_CHARS)
      this.db
        .query(
          'UPDATE hub_superagent_world_watches SET last_checked_at = ?, last_error = ?, updated_at = ? WHERE owner = ? AND id = ?',
        )
        .run(now, message, now, watch.owner, watch.id)
      const updated = this.get(watch.owner, watch.id) ?? { ...watch, lastCheckedAt: now, lastError: message, updatedAt: now }
      this.onError?.(error, updated)
      return {
        watch: updated,
        changed: false,
        baseline: false,
        fingerprint: updated.lastFingerprint ?? '',
        preview: updated.lastPreview ?? '',
        error: message,
      }
    }

    if (this.disposed) {
      return { watch, changed: false, baseline: false, fingerprint, preview }
    }

    const now = this.clock()
    const previousFingerprint = watch.lastFingerprint

    // Baseline check: store initial fingerprint silently without firing a false alarm
    if (previousFingerprint === null) {
      this.db
        .query(
          `UPDATE hub_superagent_world_watches
           SET last_fingerprint = ?, last_preview = ?, last_checked_at = ?, last_error = NULL, updated_at = ?
           WHERE owner = ? AND id = ?`,
        )
        .run(fingerprint, preview, now, now, watch.owner, watch.id)
      const updated = this.get(watch.owner, watch.id)!
      return { watch: updated, changed: false, baseline: true, fingerprint, preview }
    }

    // Unchanged: $0 LLM cost, zero onChange notifications
    if (previousFingerprint === fingerprint) {
      this.db
        .query(
          'UPDATE hub_superagent_world_watches SET last_checked_at = ?, last_error = NULL, updated_at = ? WHERE owner = ? AND id = ?',
        )
        .run(now, now, watch.owner, watch.id)
      const updated = this.get(watch.owner, watch.id)!
      return { watch: updated, changed: false, baseline: false, fingerprint, preview: updated.lastPreview ?? preview }
    }

    // Changed: persist new fingerprint + increment change_count BEFORE invoking onChange (crash-safe)
    this.db
      .query(
        `UPDATE hub_superagent_world_watches
         SET last_fingerprint = ?, last_preview = ?, last_checked_at = ?, last_changed_at = ?,
             change_count = change_count + 1, last_error = NULL, updated_at = ?
         WHERE owner = ? AND id = ?`,
      )
      .run(fingerprint, preview, now, now, now, watch.owner, watch.id)
    const updated = this.get(watch.owner, watch.id)!
    const prevLabel = watch.lastPreview ? ` (was: ${watch.lastPreview.slice(0, 120)})` : ''
    const summary = clipPreview(
      `Watcher '${updated.name}' (${updated.kind}:${updated.target}${updated.view ? `/${updated.view}` : ''}) changed: ${preview}${prevLabel}`,
    )
    await this.onChange({
      watch: updated,
      summary,
      previousFingerprint,
      nextFingerprint: fingerprint,
      preview,
      untrusted: true,
    })
    return { watch: updated, changed: true, baseline: false, fingerprint, preview }
  }

  get timerActive(): boolean {
    return this.timer !== undefined
  }

  private clearTimer(): void {
    if (this.timer !== undefined) {
      clearInterval(this.timer)
      this.timer = undefined
    }
  }

  private hasPollableWatches(): boolean {
    try {
      const row = this.db
        .query<{ count: number }, []>(
          "SELECT COUNT(*) AS count FROM hub_superagent_world_watches WHERE enabled = 1 AND kind != 'webhook'",
        )
        .get()
      return (row?.count ?? 0) > 0
    } catch {
      return false
    }
  }

  private refreshTimer(): void {
    if (this.disposed || !this.started || !this.hasPollableWatches()) {
      this.clearTimer()
      return
    }
    if (this.timer !== undefined) return
    this.timer = setInterval(() => {
      void this.tick().catch(error => {
        if (!this.disposed) this.onError?.(error)
      })
    }, this.tickIntervalMs)
    this.timer.unref?.()
  }

  private safeIsPaused(): boolean {
    try {
      return this.paused()
    } catch (error) {
      if (!this.disposed) this.onError?.(error)
      this.clearTimer()
      return true
    }
  }

  async tick(now?: number): Promise<readonly WorldWatchCheckResult[]> {
    if (this.disposed || this.ticking || this.safeIsPaused()) return []
    this.ticking = true
    const controller = new AbortController()
    this.activeAbort = controller
    const current = now ?? this.clock()
    const results: WorldWatchCheckResult[] = []
    try {
      let dueRows: WorldWatchRow[]
      try {
        dueRows = this.db
          .query<WorldWatchRow, [number]>(
            `SELECT * FROM hub_superagent_world_watches
             WHERE enabled = 1 AND kind != 'webhook'
               AND (last_checked_at IS NULL OR (last_checked_at + (interval_seconds * 1000)) <= ?)
             ORDER BY COALESCE(last_checked_at, 0) ASC, id ASC`,
          )
          .all(current)
      } catch (error) {
        this.clearTimer()
        if (!this.disposed) this.onError?.(error)
        return []
      }

      for (const row of dueRows) {
        if (this.disposed || controller.signal.aborted || this.safeIsPaused()) break
        const watch = rowToWatch(row)
        let isAuthorized = false
        try {
          isAuthorized = this.authorized(watch.owner)
        } catch (error) {
          if (!this.disposed) this.onError?.(error, watch)
          continue
        }
        if (!isAuthorized) continue
        try {
          const result = await this.runPollCheck(watch, controller.signal)
          results.push(result)
        } catch (error) {
          if (this.disposed || controller.signal.aborted) break
          this.onError?.(error, watch)
        }
      }
      return results
    } finally {
      if (this.activeAbort === controller) this.activeAbort = undefined
      this.ticking = false
    }
  }

  start(): void {
    if (this.disposed) return
    this.started = true
    this.refreshTimer()
  }

  dispose(): void {
    if (this.disposed) return
    this.disposed = true
    this.started = false
    this.clearTimer()
    this.activeAbort?.abort()
    this.activeAbort = undefined
  }
}
