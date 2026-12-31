// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readdir, readFile, realpath, stat } from 'node:fs/promises'
import { basename, dirname, join, resolve } from 'node:path'

import { stripTurnContext } from '../context/assembly.js'
import { isRecord } from '../core/parse.js'
import { xerxesHome } from '../daemon/paths.js'
import { displayTitle } from '../daemon/titleGenerator.js'
import { joinMetadataSidecar, sidecarPathFor } from '../session/metadataSidecar.js'
import { decodeTranscriptBuffer } from '../session/zstdTranscriptCodec.js'

export const EXPORT_SCHEMA = 'xerxes.session.export.v1'
export const DEFAULT_EXPORT_FORMAT = 'json'
export const LOVELY_PIRATE_FORMAT = 'lovely-pirate'
export const EXPORT_FORMATS = ['json', 'jsonl', 'md', LOVELY_PIRATE_FORMAT] as const

export type SessionExportFormat = (typeof EXPORT_FORMATS)[number]
export type SessionRecordJson = Record<string, unknown>
export type SessionExportPathResolver = (path: string) => string | Promise<string>

export class SessionExportError extends Error {
  constructor(message: string) { super(message); this.name = new.target.name }
}

export interface SavedSession { readonly mtimeMs: number; readonly path: string; readonly projectDirectory?: string; readonly record: SessionRecordJson }
export interface SavedSessionSummary {
  readonly agent_id: string; readonly id: string; readonly key: string; readonly messages: number; readonly path: string
  readonly project_dir: string; readonly session_id: string; readonly title: string; readonly turn_count: number; readonly updated_at: string
}
export interface SessionExport {
  readonly archive_included: boolean; readonly archive_messages: readonly unknown[]; readonly archive_path: string
  readonly exported_at: string; readonly live_messages: readonly unknown[]; readonly messages: readonly unknown[]
  readonly metadata: Readonly<Record<string, unknown>>; readonly record_path: string
  readonly runtime: { readonly agent_id: string; readonly interaction_mode: string; readonly model: string; readonly model_provider: string; readonly plan_mode: boolean; readonly workspace: string }
  readonly schema: string; readonly session: SavedSessionSummary; readonly thinking_content: unknown; readonly tool_executions: unknown
  readonly usage: { readonly total_input_tokens: number; readonly total_output_tokens: number }
}
export interface ListSavedSessionsOptions { readonly pathResolver?: SessionExportPathResolver; readonly projectDir?: string; readonly storeDir?: string }
export interface BuildSessionExportOptions { readonly includeArchive?: boolean; readonly now?: () => Date }

const EXT_RE = /\.json(?:\.zst)?$/u

export const defaultSessionStoreDir = (options: { readonly homeDirectory?: string; readonly environment?: NodeJS.ProcessEnv } = {}): string =>
  join(options.homeDirectory ?? xerxesHome(options.environment), 'sessions')

export async function listSavedSessions(options: ListSavedSessionsOptions = {}): Promise<SavedSession[]> {
  const [root, projectDirectory] = await Promise.all([
    resolvedPath(options.storeDir ?? defaultSessionStoreDir(), options.pathResolver),
    options.projectDir === undefined ? Promise.resolve(undefined) : resolvedPath(options.projectDir, options.pathResolver),
  ])
  const entries = await readdir(root, { encoding: 'utf8', withFileTypes: true }).catch(() => [])
  const candidates = entries
    .filter(e => e.isFile() && !e.name.startsWith('.') && (e.name.endsWith('.json') || e.name.endsWith('.json.zst')))
    .sort((a, b) => (a.name.endsWith('.json.zst') ? 0 : 1) - (b.name.endsWith('.json.zst') ? 0 : 1) || a.name.localeCompare(b.name))
  const byId = new Map<string, string[]>()
  for (const e of candidates) {
    const id = e.name.replace(EXT_RE, '')
    const list = byId.get(id)
    if (list) list.push(e.name); else byId.set(id, [e.name])
  }
  const sessions: SavedSession[] = []
  const groups = [...byId.values()]
  for (let i = 0; i < groups.length; i += 16) {
    const batch = await Promise.all(groups.slice(i, i + 16).map(async names => {
      for (const name of names) {
        const saved = await readSavedSession(join(root, name), options.pathResolver)
        if (saved && (projectDirectory === undefined || saved.projectDirectory === projectDirectory)) return saved
      }
      return undefined
    }))
    for (const s of batch) if (s) sessions.push(s)
  }
  return sessions.sort((l, r) => {
    const lu = firstText(l.record.updated_at), ru = firstText(r.record.updated_at)
    return lu !== ru ? (lu > ru ? -1 : 1) : l.mtimeMs !== r.mtimeMs ? r.mtimeMs - l.mtimeMs : l.path.localeCompare(r.path)
  })
}

export function savedSessionSummary(saved: SavedSession): SavedSessionSummary {
  const rec = saved.record
  const id = firstText(rec.session_id) || basename(saved.path).replace(EXT_RE, '')
  const meta = isRecord(rec.metadata) ? rec.metadata : {}
  return {
    id, session_id: id, key: firstText(rec.key), title: displayTitle(firstText(meta.title)),
    agent_id: firstText(rec.agent_id), project_dir: saved.projectDirectory ?? firstText(rec.cwd, rec.project_dir),
    updated_at: firstText(rec.updated_at), turn_count: intVal(rec.turn_count),
    messages: Array.isArray(rec.messages) ? rec.messages.length : 0, path: saved.path,
  }
}

export async function selectSavedSession(query = '', options: ListSavedSessionsOptions = {}): Promise<SavedSession> {
  const sessions = await listSavedSessions(options)
  if (!sessions.length) {
    const scope = options.projectDir === undefined ? '' : ` for project ${await resolvedPath(options.projectDir, options.pathResolver)}`
    throw new SessionExportError(`No saved Xerxes sessions found${scope}.`)
  }
  const needle = query.trim()
  if (!needle) return sessions[0]!
  const lower = needle.toLowerCase()
  const exact: SavedSession[] = [], prefix: SavedSession[] = []
  for (const saved of sessions) {
    const s = savedSessionSummary(saved)
    const vals = [s.id, s.session_id, s.key, s.title]
    if (vals.some(v => needle === v || lower === v.toLowerCase())) exact.push(saved)
    else if (vals.some(v => v.startsWith(needle) || v.toLowerCase().startsWith(lower))) prefix.push(saved)
  }
  const matches = exact.length ? exact : prefix
  if (!matches.length) {
    const scope = options.projectDir === undefined ? '' : ` in project ${await resolvedPath(options.projectDir, options.pathResolver)}`
    throw new SessionExportError(`No saved Xerxes session matched ${JSON.stringify(needle)}${scope}.`)
  }
  if (matches.length > 1) throw new SessionExportError(`Session query ${JSON.stringify(needle)} matched multiple sessions: ${matches.slice(0, 8).map(i => savedSessionSummary(i).id).join(', ')}`)
  return matches[0]!
}

export const archivePathFor = (recordPath: string): string => join(dirname(recordPath), `${basename(recordPath).replace(EXT_RE, '')}.archive.jsonl`)

export async function readArchiveMessages(recordPath: string): Promise<SessionRecordJson[]> {
  return (await readArchiveFile(archivePathFor(recordPath))).messages
}

async function readArchiveFile(archivePath: string): Promise<{ exists: boolean; messages: SessionRecordJson[] }> {
  let content: string
  try { content = await readFile(archivePath, 'utf8') } catch { return { exists: false, messages: [] } }
  const messages: SessionRecordJson[] = []
  for (const line of content.split(/\r?\n/)) {
    if (!line.trim()) continue
    try { const v: unknown = JSON.parse(line); if (isRecord(v)) messages.push(v) } catch { /* ignore partial line */ }
  }
  return { exists: true, messages }
}

export async function buildSessionExport(saved: SavedSession, options: BuildSessionExportOptions = {}): Promise<SessionExport> {
  const includeArchive = options.includeArchive ?? true
  const archivePath = archivePathFor(saved.path)
  const archive = includeArchive
    ? await readArchiveFile(archivePath)
    : { exists: await stat(archivePath).then(() => true, () => false), messages: [] as SessionRecordJson[] }
  const liveMessages = Array.isArray(saved.record.messages) ? [...saved.record.messages] : []
  const metadata = isRecord(saved.record.metadata) ? saved.record.metadata : {}
  const nowVal = (options.now ?? (() => new Date()))()
  if (!(nowVal instanceof Date) || Number.isNaN(nowVal.valueOf())) throw new RangeError('now must return a valid Date')
  return {
    schema: EXPORT_SCHEMA, exported_at: nowVal.toISOString(), session: savedSessionSummary(saved),
    record_path: saved.path, archive_path: archive.exists ? archivePath : '', archive_included: includeArchive,
    messages: [...archive.messages, ...liveMessages], live_messages: liveMessages, archive_messages: archive.messages,
    metadata, thinking_content: saved.record.thinking_content ?? [], tool_executions: saved.record.tool_executions ?? [],
    usage: { total_input_tokens: intVal(saved.record.total_input_tokens), total_output_tokens: intVal(saved.record.total_output_tokens) },
    runtime: {
      interaction_mode: firstText(saved.record.interaction_mode, saved.record.mode), plan_mode: saved.record.plan_mode === true,
      agent_id: firstText(saved.record.agent_id), workspace: firstText(saved.record.workspace),
      model: firstText(saved.record.model, metadata.model), model_provider: firstText(saved.record.model_provider, saved.record.provider, metadata.provider),
    },
  }
}

export function formatSessionExport(exportRecord: SessionExport, outputFormat: string): string {
  switch (outputFormat.trim().toLowerCase()) {
    case 'json': return `${JSON.stringify(exportRecord, null, 2)}\n`
    case 'jsonl': return formatJsonl(exportRecord)
    case LOVELY_PIRATE_FORMAT: case 'lp-jsonl': return formatLovelyPirateJsonl(exportRecord)
    case 'md': return formatMarkdown(exportRecord)
    default: throw new SessionExportError(`unsupported export format: ${outputFormat}`)
  }
}

async function readSavedSession(path: string, pathResolver: SessionExportPathResolver | undefined): Promise<SavedSession | undefined> {
  try {
    const [bytes, details] = await Promise.all([readFile(path), stat(path)])
    const parsed: unknown = decodeTranscriptBuffer(bytes)
    if (!isRecord(parsed) || !((Array.isArray(parsed.messages) && parsed.messages.length > 0) || intVal(parsed.turn_count) > 0)) return undefined
    await joinMetadataSidecar(parsed, sidecarPathFor(path))
    const projectRaw = firstText(parsed.cwd, parsed.project_dir)
    const projectDirectory = projectRaw ? await resolvedPath(projectRaw, pathResolver) : undefined
    return { path, record: parsed, mtimeMs: details.mtimeMs, ...(projectDirectory === undefined ? {} : { projectDirectory }) }
  } catch { return undefined }
}

function formatJsonl(exp: SessionExport): string {
  const archiveCount = exp.archive_messages.length
  const lines = [
    JSON.stringify({ type: 'session', schema: exp.schema, exported_at: exp.exported_at, session: exp.session, usage: exp.usage, runtime: exp.runtime }),
    ...exp.messages.map((message, index) => JSON.stringify({ type: 'message', index, source: index < archiveCount ? 'archive' : 'live', message })),
    ...(Array.isArray(exp.tool_executions) ? exp.tool_executions : []).map((tool_execution, index) => JSON.stringify({ type: 'tool_execution', index, tool_execution })),
  ]
  return `${lines.join('\n')}\n`
}

function formatLovelyPirateJsonl(exp: SessionExport): string {
  const m = exp.metadata
  const inTok = intVal(exp.usage.total_input_tokens), outTok = intVal(exp.usage.total_output_tokens)
  const tools = m.tools ?? m.available_tools
  const metaEvent = {
    timestamp: firstText(m.started_at, m.created_at, exp.exported_at), type: 'external_session_meta',
    payload: {
      id: firstText(exp.session.id, exp.session.session_id), session_id: firstText(exp.session.session_id, exp.session.id),
      source: 'xerxes', schema: exp.schema || EXPORT_SCHEMA, cwd: firstText(exp.session.project_dir), title: firstText(exp.session.title),
      model_provider: firstText(exp.runtime.model_provider, m.model_provider, m.provider), model: firstText(exp.runtime.model, m.model),
      cli_version: firstText(m.cli_version, m.version), input_tokens: inTok, output_tokens: outTok, total_tokens: inTok + outTok,
      message_count: exp.messages.length, record_path: exp.record_path, archive_path: exp.archive_path,
      updated_at: exp.session.updated_at, exported_at: exp.exported_at, ...(hasContent(tools) ? { tools } : {}),
    },
  }
  const lines = [JSON.stringify(metaEvent)]
  const archiveCount = exp.archive_messages.length
  exp.messages.forEach((msg, index) => {
    if (!isRecord(msg)) return
    const role = firstText(msg.role)
    if (!role) return
    const ts = firstText(msg.timestamp, msg.created_at, msg.updated_at)
    const reasoning = firstText(msg.reasoning_content, msg.reasoning)
    const toolCallId = firstText(msg.tool_call_id)
    const name = firstText(msg.name, msg.tool_name)
    lines.push(JSON.stringify({
      type: 'external_message', role, content: exportedText(role, msg.content), index, source: index < archiveCount ? 'archive' : 'live',
      ...(ts ? { timestamp: ts } : {}), ...(reasoning ? { reasoning_content: reasoning } : {}),
      ...(hasContent(msg.tool_calls) ? { tool_calls: msg.tool_calls } : {}),
      ...(toolCallId ? { tool_call_id: toolCallId } : {}), ...(name ? { name } : {}),
    }))
  })
  return `${lines.join('\n')}\n`
}

function formatMarkdown(exp: SessionExport): string {
  const lines = [
    `# Xerxes Session Export: ${exp.session.id}`, '',
    `- Project: \`${exp.session.project_dir}\``, `- Title: ${exp.session.title}`, `- Updated: ${exp.session.updated_at}`,
    `- Exported: ${exp.exported_at}`, `- Messages: ${exp.messages.length}`, `- Record: \`${exp.record_path}\``,
    ...(exp.archive_path ? [`- Archive: \`${exp.archive_path}\``] : []), '', '## Messages', '',
  ]
  const archiveCount = exp.archive_messages.length
  exp.messages.forEach((msg, i) => {
    if (!isRecord(msg)) return
    lines.push(`### ${i + 1}. ${firstText(msg.role) || 'message'} (${i < archiveCount ? 'archive' : 'live'})`, '', exportedText(firstText(msg.role), msg.content).trimEnd(), '')
    if (hasContent(msg.tool_calls)) lines.push('```json', JSON.stringify(msg.tool_calls, null, 2), '```', '')
  })
  return `${lines.join('\n').trimEnd()}\n`
}

function firstText(...values: unknown[]): string {
  for (const v of values) {
    if (typeof v === 'string' && v.trim()) return v.trim()
    if (v !== null && v !== undefined && !Array.isArray(v) && !isRecord(v)) {
      const t = String(v).trim()
      if (t) return t
    }
  }
  return ''
}

const hasContent = (v: unknown): boolean => Array.isArray(v) ? v.length > 0 : isRecord(v) ? Object.keys(v).length > 0 : Boolean(v)
const intVal = (v: unknown): number => { const n = typeof v === 'number' ? v : Number(v); return Number.isFinite(n) ? Math.trunc(n) : 0 }
const scalarText = (v: unknown): string => typeof v === 'string' ? v : (v === null || v === undefined || isRecord(v) || Array.isArray(v)) ? '' : String(v)
const resolvedPath = (path: string, resolver: SessionExportPathResolver | undefined): Promise<string> =>
  resolver ? Promise.resolve(resolver(path)) : realpath(path).catch(() => resolve(path))

/** What was said: the harness block on a user message (date, git status) is not part of it. */
const exportedText = (role: string, content: unknown): string => role === 'user' ? stripTurnContext(messageText(content)) : messageText(content)

function messageText(content: unknown): string {
  if (typeof content === 'string') return content
  if (isRecord(content)) return scalarText(content.text) || scalarText(content.content)
  if (Array.isArray(content)) {
    return content.map(i => (typeof i === 'string' ? i : isRecord(i) ? (scalarText(i.text) || scalarText(i.content)) : '')).filter(Boolean).join('\n')
  }
  return scalarText(content)
}
