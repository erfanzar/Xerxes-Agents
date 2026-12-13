// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database, SQLQueryBindings } from 'bun:sqlite'
import { chmodSync, mkdirSync } from 'node:fs'
import { dirname } from 'node:path'
import { isRecord } from '../core/parse.js'
import { processCommand, processIsAlive, processStartIdentity } from '../core/processLiveness.js'
import { createStatementCache, openTunedSqlite, type StatementCache } from '../core/sqlite.js'
import type { ModelCallUsage } from '../llms/callBudget.js'
import { terminalOutputPage, type TerminalOutputCursor, type TerminalOutputPage } from './terminalOutput.js'

export type RunKind = 'schedule' | 'terminal' | 'agent' | 'monitor'
export type RunState = 'running' | 'succeeded' | 'failed' | 'cancelled' | 'interrupted'
export interface RunRecord {
  readonly tokenUsage?: ModelCallUsage | null; readonly id: string; readonly ownerSessionId: string; readonly workspace: string
  readonly kind: RunKind; readonly sourceId: string; readonly title: string; readonly state: RunState
  readonly startedAt: number; readonly endedAt: number | null; readonly output: string; readonly outputTruncated: boolean
  readonly error: string | null; readonly revision: number; readonly unread: boolean
  readonly terminalKind: 'background' | 'foreground' | 'pty' | null; readonly exitCode: number | null
}
export interface RunEvent { readonly sequence: number; readonly text: string; readonly at: number }
export type RunOutcome = Pick<RunRecord, 'id' | 'state' | 'startedAt' | 'endedAt'>
export interface RunEventPage { readonly events: readonly RunEvent[]; readonly nextCursor: number; readonly hasMore: boolean }
export interface MonitorConfiguration { readonly trigger: 'output' | 'completion' | 'change'; readonly match: string; readonly expiresAt: number; readonly source?: MonitorSource }
export type MonitorSource = { readonly kind: 'terminal'; readonly terminalId: string } | { readonly kind: 'file'; readonly path: string; readonly workspace: string } | { readonly kind: 'websocket'; readonly url: string } | { readonly kind: 'webhook'; readonly name: string }
export interface RunStart { readonly ownerSessionId: string; readonly workspace: string; readonly kind: RunKind; readonly sourceId: string; readonly title: string; readonly terminalKind?: 'background' | 'foreground' | 'pty' }
interface ListOptions { unreadOnly?: boolean; limit?: number; sourceId?: string; kind?: RunKind; state?: RunState; before?: { startedAt: number; id: string } }
interface Row { id: string; owner: string; workspace: string; kind: RunKind; source: string; title: string; state: RunState; started: number; ended: number | null; output: string; truncated: number; error: string | null; revision: number; acknowledged: number; pid: number; terminal_kind: RunRecord['terminalKind']; exit_code: number | null; owner_command: string | null; owner_start: string | null; token_usage: string | null }

const OUTPUT_LIMIT = 64_000, DEFAULT_MAX_COMPLETED_RUNS = 5_000
const TERMINAL_STATES = new Set<string>(['succeeded', 'failed', 'cancelled', 'interrupted']), ALL_STATES = new Set<string>(['running', ...TERMINAL_STATES])
const RUN_KINDS = new Set<string>(['schedule', 'terminal', 'agent', 'monitor']), TERMINAL_KINDS = new Set<string>(['background', 'foreground', 'pty']), TRIGGERS = new Set<string>(['completion', 'output', 'change'])
const USAGE_FIELDS = ['input_tokens', 'output_tokens', 'measured_calls', 'settled_calls', 'pending_calls'] as const
const validSourceText = (v: unknown): v is string => typeof v === 'string' && v.length > 0 && v.length <= 8192 && !/[\0\r\n]/.test(v)
const validWebhookName = (v: unknown): v is string => typeof v === 'string' && /^[a-zA-Z0-9_-]{1,64}$/.test(v)
const validWebsocketUrl = (v: unknown): v is string => {
  if (!validSourceText(v) || v.length > 4096) return false
  try { const u = new URL(v); return (u.protocol === 'ws:' || u.protocol === 'wss:') && !u.username && !u.password && !u.search && !u.hash } catch { return false }
}

function validateMonitorConfiguration(c: MonitorConfiguration): void {
  if (!TRIGGERS.has(c.trigger) || typeof c.match !== 'string' || !c.match.trim() || c.match.length > 1024 || !Number.isSafeInteger(c.expiresAt) || c.expiresAt <= 0) throw new Error('Invalid monitor configuration')
  const s = c.source
  if (s === undefined) { if (c.trigger === 'change') throw new Error('File change monitors require a source'); return }
  if (s.kind === 'terminal') { if (!validSourceText(s.terminalId) || c.trigger === 'change') throw new Error('Invalid terminal monitor source') }
  else if (s.kind === 'file') { if (!validSourceText(s.path) || !validSourceText(s.workspace) || c.trigger !== 'change') throw new Error('Invalid file monitor source') }
  else if (s.kind === 'websocket') { if (!validWebsocketUrl(s.url) || c.trigger !== 'output') throw new Error('Invalid websocket monitor source') }
  else if (s.kind === 'webhook') { if (!validWebhookName(s.name) || c.trigger !== 'output') throw new Error('Invalid webhook monitor source') }
  else throw new Error('Invalid monitor source')
}

function parseMonitorSource(v: unknown): MonitorSource {
  if (!isRecord(v)) throw new Error('invalid source')
  if (v.kind === 'terminal' && validSourceText(v.terminalId)) return { kind: 'terminal', terminalId: v.terminalId }
  if (v.kind === 'file' && validSourceText(v.path) && validSourceText(v.workspace)) return { kind: 'file', path: v.path, workspace: v.workspace }
  if (v.kind === 'websocket' && validWebsocketUrl(v.url)) return { kind: 'websocket', url: v.url }
  if (v.kind === 'webhook' && validWebhookName(v.name)) return { kind: 'webhook', name: v.name }
  throw new Error('invalid source')
}

export class RunHistory {
  private readonly db: Database; private readonly stmts: StatementCache
  private readonly now: () => number; private readonly pid: number; private readonly ownerStart: string; private readonly ownerCommand: string
  private readonly listeners = new Set<(run: RunRecord) => void>()

  constructor(path: string, options: { now?: () => number; pid?: number; isAlive?: (pid: number) => boolean; commandOf?: (pid: number) => string; startOf?: (pid: number) => string; maxCompletedRows?: number } = {}) {
    this.now = options.now ?? Date.now; this.pid = options.pid ?? process.pid
    const memo = (fn: (pid: number) => string) => { const m = new Map<number, string>(); return (p: number): string => { let v = m.get(p); if (v === undefined) { v = fn(p).trim(); m.set(p, v) }; return v } }
    const command = memo(options.commandOf ?? processCommand), start = memo(options.startOf ?? processStartIdentity)
    this.ownerStart = start(this.pid); this.ownerCommand = command(this.pid)
    if (path !== ':memory:') mkdirSync(dirname(path), { recursive: true, mode: 0o700 })
    this.db = openTunedSqlite(path, { create: true })
    if (path !== ':memory:') chmodSync(path, 0o600)
    this.stmts = createStatementCache(this.db)
    this.db.exec("CREATE TABLE IF NOT EXISTS run_history (id TEXT PRIMARY KEY, owner TEXT NOT NULL, workspace TEXT NOT NULL, kind TEXT NOT NULL, source TEXT NOT NULL, title TEXT NOT NULL, state TEXT NOT NULL, started INTEGER NOT NULL, ended INTEGER, output TEXT NOT NULL DEFAULT '', truncated INTEGER NOT NULL DEFAULT 0, error TEXT, revision INTEGER NOT NULL DEFAULT 1, acknowledged INTEGER NOT NULL DEFAULT 1, pid INTEGER NOT NULL); CREATE INDEX IF NOT EXISTS run_history_owner ON run_history(owner, started DESC, id DESC); CREATE INDEX IF NOT EXISTS run_history_source_outcome ON run_history(owner, kind, source, started DESC, id DESC); CREATE TABLE IF NOT EXISTS terminal_output (run_id TEXT PRIMARY KEY, tail TEXT NOT NULL, total INTEGER NOT NULL); CREATE TABLE IF NOT EXISTS monitor_configurations (run_id TEXT PRIMARY KEY, trigger TEXT NOT NULL, match TEXT NOT NULL, expires INTEGER NOT NULL, source_json TEXT); CREATE TABLE IF NOT EXISTS run_events (run_id TEXT NOT NULL, sequence INTEGER NOT NULL, text TEXT NOT NULL, at INTEGER NOT NULL, PRIMARY KEY(run_id, sequence));")
    const ensureCols = (table: string, cols: readonly (readonly [string, string])[]): void => {
      const have = new Set(this.db.query<{ name: string }, []>(`PRAGMA table_info(${table})`).all().map(c => c.name))
      for (const [name, type] of cols) if (!have.has(name)) this.db.exec(`ALTER TABLE ${table} ADD COLUMN ${name} ${type}`)
    }
    this.db.transaction(() => { ensureCols('run_history', [['owner_start', 'TEXT'], ['owner_command', 'TEXT'], ['terminal_kind', 'TEXT'], ['exit_code', 'INTEGER'], ['token_usage', 'TEXT']]); ensureCols('monitor_configurations', [['source_json', 'TEXT']]) }).immediate()
    const isAlive = options.isAlive ?? processIsAlive
    for (const row of this.stmts.prepare<Row, []>("SELECT * FROM run_history WHERE state = 'running'").all()) {
      const error = !isAlive(row.pid) ? 'Owning process exited before reporting completion.'
        : (row.owner_start && start(row.pid) && start(row.pid) !== row.owner_start) ? 'Owning process identity changed; the recorded PID has a different start time.'
        : (row.owner_command && command(row.pid) && command(row.pid) !== row.owner_command) ? 'Owning process identity changed; the recorded PID now belongs to a different command.' : undefined
      if (error !== undefined) this.finish(row.owner, row.id, 'interrupted', { error })
    }
    const cap = options.maxCompletedRows ?? DEFAULT_MAX_COMPLETED_RUNS
    if (Number.isSafeInteger(cap) && cap > 0) this.pruneCompleted(cap)
  }

  pruneCompleted(maxCompletedRows = DEFAULT_MAX_COMPLETED_RUNS): number {
    if (!Number.isSafeInteger(maxCompletedRows) || maxCompletedRows < 0) return 0
    if ((this.stmts.prepare<{ n: number }, []>("SELECT COUNT(*) AS n FROM run_history WHERE state != 'running'").get()?.n ?? 0) <= maxCompletedRows) return 0
    let removed = 0
    this.db.transaction(() => {
      const doomed = this.stmts.prepare<{ id: string }, [number]>("SELECT id FROM run_history WHERE state != 'running' ORDER BY started DESC, rowid DESC LIMIT -1 OFFSET ?").all(maxCompletedRows)
      if (!doomed.length) return
      const del = ['terminal_output', 'monitor_configurations', 'run_events'].map(t => this.stmts.prepare(`DELETE FROM ${t} WHERE run_id = ?`))
      const delRun = this.stmts.prepare('DELETE FROM run_history WHERE id = ?')
      for (const { id } of doomed) { for (const s of del) s.run(id); delRun.run(id) }
      removed = doomed.length
    }).immediate()
    return removed
  }

  start(input: RunStart): RunRecord {
    for (const [k, v] of Object.entries(input)) if (typeof v !== 'string' || !v.trim() || (k !== 'title' && v.length > 8192)) throw new Error(`Invalid run ${k}`)
    if (!RUN_KINDS.has(input.kind)) throw new Error('Invalid run kind')
    if (input.terminalKind && !TERMINAL_KINDS.has(input.terminalKind)) throw new Error('Invalid terminal kind')
    const id = crypto.randomUUID(), startedAt = this.now(), title = input.title.slice(0, 8192), terminalKind = input.terminalKind ?? null
    this.stmts.prepare("INSERT INTO run_history(id,owner,workspace,kind,source,title,state,started,pid,terminal_kind,owner_command,owner_start) VALUES(?,?,?,?,?,?,'running',?,?,?,?,?)")
      .run(id, input.ownerSessionId, input.workspace, input.kind, input.sourceId, title, startedAt, this.pid, terminalKind, this.ownerCommand || null, this.ownerStart || null)
    return { id, ownerSessionId: input.ownerSessionId, workspace: input.workspace, kind: input.kind, sourceId: input.sourceId, title, state: 'running', startedAt, endedAt: null, output: '', outputTruncated: false, error: null, revision: 1, unread: false, terminalKind, exitCode: null, tokenUsage: null }
  }

  startMonitor(input: RunStart, cfg: MonitorConfiguration): RunRecord {
    validateMonitorConfiguration(cfg); if (input.kind !== 'monitor') throw new Error('Invalid monitor configuration')
    return this.db.transaction(() => { const run = this.start(input); this.stmts.prepare('INSERT INTO monitor_configurations(run_id,trigger,match,expires,source_json) VALUES(?,?,?,?,?)').run(run.id, cfg.trigger, cfg.match, cfg.expiresAt, cfg.source === undefined ? null : JSON.stringify(cfg.source)); return run }).immediate()
  }

  monitorConfiguration(owner: string, id: string): MonitorConfiguration | undefined {
    const row = this.stmts.prepare<{ trigger: string; match: string; expires: number; source_json: string | null }, [string, string]>("SELECT m.trigger,m.match,m.expires,m.source_json FROM monitor_configurations m JOIN run_history r ON r.id=m.run_id WHERE r.owner=? AND r.id=? AND r.kind='monitor'").get(owner, id)
    if (!row) return undefined
    let source: MonitorSource | undefined
    if (row.source_json !== null) { try { source = parseMonitorSource(JSON.parse(row.source_json) as unknown) } catch { throw new Error('Invalid stored monitor source') } }
    const config: MonitorConfiguration = { trigger: row.trigger as MonitorConfiguration['trigger'], match: row.match, expiresAt: row.expires, ...(source === undefined ? {} : { source }) }
    try { validateMonitorConfiguration(config) } catch { throw new Error('Invalid stored monitor configuration') }
    return config
  }

  monitorRuns(owner: string): RunRecord[] { return this.stmts.prepare<Row, [string]>("SELECT r.* FROM run_history r JOIN monitor_configurations m ON m.run_id=r.id WHERE r.owner=? AND r.kind='monitor' ORDER BY r.started DESC,r.id DESC LIMIT 100").all(owner).map(record) }
  checkpointOutput(owner: string, id: string, output: string, truncated = false): void { if (!this.stmts.prepare("UPDATE run_history SET output=?,truncated=? WHERE owner=? AND id=? AND state='running'").run(output.slice(-OUTPUT_LIMIT), Number(truncated || output.length > OUTPUT_LIMIT), owner, id).changes) throw new Error('Unknown or completed run') }

  checkpointTerminalOutput(owner: string, id: string, tail: string, total: number): void {
    if (!Number.isSafeInteger(total) || total < tail.length) throw new Error('Invalid terminal output length')
    this.db.transaction(() => {
      const run = this.inspect(owner, id)
      if (!run || run.kind !== 'terminal' || run.state !== 'running') throw new Error('Unknown or completed terminal')
      const prev = this.stmts.prepare<{ total: number }, [string]>('SELECT total FROM terminal_output WHERE run_id=?').get(id)
      if (prev && total < prev.total) throw new Error('Terminal output cursor moved backwards')
      const retained = tail.slice(-OUTPUT_LIMIT)
      this.checkpointOutput(owner, id, retained, total > retained.length)
      this.stmts.prepare('INSERT INTO terminal_output(run_id,tail,total) VALUES(?,?,?) ON CONFLICT(run_id) DO UPDATE SET tail=excluded.tail,total=excluded.total').run(id, retained, total)
    }).immediate()
  }

  terminalOutput(owner: string, id: string, cursor?: TerminalOutputCursor, limit?: number): TerminalOutputPage {
    const run = this.inspect(owner, id)
    if (!run || run.kind !== 'terminal') throw new Error('Unknown terminal')
    const row = this.stmts.prepare<{ tail: string; total: number }, [string]>('SELECT tail,total FROM terminal_output WHERE run_id=?').get(id)
    if (!row) throw new Error('Incremental output unavailable for this legacy terminal; use terminal.inspect')
    return terminalOutputPage(id, row.tail, row.total, run.state === 'running', cursor, limit)
  }

  checkpointUsage(owner: string, id: string, usage: ModelCallUsage): void { if (!this.stmts.prepare("UPDATE run_history SET token_usage=? WHERE owner=? AND id=? AND state='running'").run(JSON.stringify(validateUsage(usage)), owner, id).changes) throw new Error('Unknown or completed run') }

  appendEvent(owner: string, id: string, event: RunEvent, output: string, truncated = false): boolean {
    if (!Number.isSafeInteger(event.sequence) || event.sequence < 1 || event.sequence > 1000 || !Number.isSafeInteger(event.at) || event.at < 0 || typeof event.text !== 'string' || event.text.length > 8300) throw new Error('Invalid run event')
    return this.db.transaction(() => {
      if (!this.inspect(owner, id)) throw new Error('Unknown run')
      const existing = this.stmts.prepare<RunEvent, [string, number]>('SELECT sequence,text,at FROM run_events WHERE run_id=? AND sequence=?').get(id, event.sequence)
      if (existing) { if (existing.text !== event.text || existing.at !== event.at) throw new Error('Conflicting run event sequence'); return false }
      const last = this.stmts.prepare<{ sequence: number | null }, [string]>('SELECT MAX(sequence) AS sequence FROM run_events WHERE run_id=?').get(id)?.sequence ?? 0
      if (event.sequence !== last + 1) throw new Error('Run event sequence gap')
      this.checkpointOutput(owner, id, output, truncated)
      this.stmts.prepare('INSERT INTO run_events(run_id,sequence,text,at) VALUES(?,?,?,?)').run(id, event.sequence, event.text, event.at)
      this.stmts.prepare('UPDATE run_history SET revision=revision+1 WHERE id=? AND owner=?').run(id, owner)
      return true
    }).immediate()
  }

  events(owner: string, id: string, after = 0, limit = 20): RunEventPage {
    if (!Number.isSafeInteger(after) || after < 0 || !Number.isSafeInteger(limit) || limit < 1 || limit > 50) throw new Error('Invalid event cursor or page limit')
    if (!this.inspect(owner, id)) throw new Error('Unknown run')
    const rows = this.stmts.prepare<RunEvent, [string, number, number]>('SELECT sequence,text,at FROM run_events WHERE run_id=? AND sequence>? ORDER BY sequence LIMIT ?').all(id, after, limit + 1)
    const events = rows.slice(0, limit)
    return { events, nextCursor: events.at(-1)?.sequence ?? after, hasMore: rows.length > limit }
  }

  eventCursor(owner: string, id: string): number { if (!this.inspect(owner, id)) throw new Error('Unknown run'); return this.stmts.prepare<{ sequence: number | null }, [string]>('SELECT MAX(sequence) AS sequence FROM run_events WHERE run_id=?').get(id)?.sequence ?? 0 }

  finish(owner: string, id: string, state: Exclude<RunState, 'running'>, detail: { tokenUsage?: ModelCallUsage; output?: string; error?: string; outputTruncated?: boolean; notify?: boolean; exitCode?: number | null } = {}): RunRecord {
    if (!TERMINAL_STATES.has(state)) throw new Error('Invalid terminal run state')
    const prev = this.inspect(owner, id); if (!prev) throw new Error('Unknown run')
    const tokenUsage = detail.tokenUsage === undefined ? (prev.tokenUsage ?? null) : validateUsage(detail.tokenUsage)
    const rawOutput = detail.output ?? prev.output, output = rawOutput.slice(-OUTPUT_LIMIT), outputTruncated = Boolean((detail.outputTruncated ?? (detail.output === undefined && prev.outputTruncated)) || rawOutput.length > OUTPUT_LIMIT)
    if (detail.exitCode != null && !Number.isSafeInteger(detail.exitCode)) throw new Error('Invalid exit code')
    const endedAt = this.now(), error = detail.error?.slice(0, 8192) ?? null, exitCode = detail.exitCode ?? null, quiet = detail.notify === false
    if (this.stmts.prepare("UPDATE run_history SET state=?,ended=?,output=?,truncated=?,error=?,acknowledged=CASE WHEN ?=1 THEN revision+1 ELSE acknowledged END,revision=revision+1,exit_code=?,token_usage=? WHERE id=? AND owner=? AND state='running'").run(state, endedAt, output, Number(outputTruncated), error, Number(quiet), exitCode, tokenUsage ? JSON.stringify(tokenUsage) : null, id, owner).changes > 0) {
      const next: RunRecord = { ...prev, state, endedAt, output, outputTruncated, error, revision: prev.revision + 1, unread: !quiet, exitCode, tokenUsage }
      if (next.unread) for (const fn of this.listeners) try { fn(next) } catch (err) { console.error('Run completion listener failed:', err) }
      return next
    }
    const existing = this.inspect(owner, id)
    if (!existing) throw new Error('Unknown run')
    if (existing.state !== state) throw new Error('Run already completed with a different outcome')
    return existing
  }

  discard(owner: string, id: string): void {
    this.db.transaction(() => { if (!this.stmts.prepare("DELETE FROM run_history WHERE id=? AND owner=? AND state='running'").run(id, owner).changes) throw new Error('Unknown or completed run'); this.stmts.prepare('DELETE FROM terminal_output WHERE run_id=?').run(id) }).immediate()
  }

  latestOutcome(owner: string, sourceId: string, kind: RunKind): RunOutcome | null {
    const r = this.stmts.prepare<{ id: string; state: RunState; started: number; ended: number | null }, [string, string, RunKind]>('SELECT id,state,started,ended FROM run_history WHERE owner=? AND source=? AND kind=? ORDER BY started DESC,id DESC LIMIT 1').get(owner, sourceId, kind)
    return r ? { id: r.id, state: r.state, startedAt: r.started, endedAt: r.ended } : null
  }

  list(owner: string, options: ListOptions = {}): RunRecord[] { return this.listScope('owner', owner, options) }
  listWorkspace(workspace: string, options: ListOptions = {}): RunRecord[] { return this.listScope('workspace', workspace, options) }

  private listScope(col: 'owner' | 'workspace', scope: string, o: ListOptions): RunRecord[] {
    const limit = o.limit ?? 100
    if (!Number.isSafeInteger(limit) || limit < 1 || limit > 500) throw new Error('Run limit must be an integer from 1 to 500')
    if (o.state && !ALL_STATES.has(o.state)) throw new Error('Unknown run state')
    const b = o.before; if (b && (!Number.isSafeInteger(b.startedAt) || b.startedAt < 0 || !b.id || b.id.length > 8192)) throw new Error('Invalid run page cursor')
    const where = [`${col}=?`], params: SQLQueryBindings[] = [scope]
    if (o.unreadOnly) where.push('revision>acknowledged')
    if (o.sourceId) { where.push('source=?'); params.push(o.sourceId) }
    if (o.kind) { where.push('kind=?'); params.push(o.kind) }
    if (o.state) { where.push('state=?'); params.push(o.state) }
    if (b) { where.push('(started<? OR (started=? AND id<?))'); params.push(b.startedAt, b.startedAt, b.id) }
    params.push(limit)
    return this.stmts.prepare<Row, SQLQueryBindings[]>(`SELECT * FROM run_history WHERE ${where.join(' AND ')} ORDER BY started DESC,id DESC LIMIT ?`).all(...params).map(record)
  }

  inspectWorkspace(workspace: string, id: string): RunRecord | undefined { const r = this.stmts.prepare<Row, [string, string]>('SELECT * FROM run_history WHERE workspace=? AND id=?').get(workspace, id); return r ? record(r) : undefined }
  inspect(owner: string, id: string): RunRecord | undefined { const r = this.stmts.prepare<Row, [string, string]>('SELECT * FROM run_history WHERE owner=? AND id=?').get(owner, id); return r ? record(r) : undefined }

  acknowledge(owner: string, id: string, revision: number): RunRecord {
    if (!Number.isSafeInteger(revision) || revision < 1) throw new Error('Invalid run revision')
    const r = this.stmts.prepare<Row, [number, string, string, number]>('UPDATE run_history SET acknowledged=? WHERE owner=? AND id=? AND revision=? RETURNING *').get(revision, owner, id, revision)
    if (!r) throw new Error('Run missing or changed; refresh before acknowledging')
    return record(r)
  }

  subscribe(listener: (run: RunRecord) => void): () => void { this.listeners.add(listener); return () => { this.listeners.delete(listener) } }
  close(): void { this.listeners.clear(); this.stmts.clear(); this.db.close() }
}

const record = (r: Row): RunRecord => ({
  id: r.id, ownerSessionId: r.owner, workspace: r.workspace, kind: r.kind, sourceId: r.source, title: r.title,
  state: r.state, startedAt: r.started, endedAt: r.ended, output: r.output, outputTruncated: Boolean(r.truncated),
  error: r.error, revision: r.revision, unread: r.revision > r.acknowledged, terminalKind: r.terminal_kind,
  exitCode: r.exit_code, tokenUsage: r.token_usage == null ? null : validateUsage(JSON.parse(r.token_usage)),
})

function validateUsage(v: unknown): ModelCallUsage {
  if (!isRecord(v)) throw new Error('Invalid run token usage')
  for (const k of USAGE_FIELDS) if (typeof v[k] !== 'number' || !Number.isSafeInteger(v[k]) || v[k] < 0) throw new Error('Invalid run token usage')
  const u = v as unknown as ModelCallUsage
  if (typeof u.complete !== 'boolean' || u.measured_calls > u.settled_calls || (u.complete && (u.pending_calls !== 0 || u.measured_calls !== u.settled_calls))) throw new Error('Invalid run token usage completeness')
  return { input_tokens: u.input_tokens, output_tokens: u.output_tokens, measured_calls: u.measured_calls, settled_calls: u.settled_calls, pending_calls: u.pending_calls, complete: u.complete }
}
