// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { appendFileSync, closeSync, fstatSync, fsyncSync, mkdirSync, openSync, readFileSync, readSync, renameSync, statSync, unlinkSync, writeSync } from 'node:fs'
import { lstat, mkdir, open, readdir, readFile, rename, rm, stat, utimes } from 'node:fs/promises'
import { basename, dirname, join, resolve, sep } from 'node:path'

import type { FactoryBoardRow } from '../client/factoryBoard.js'
import { ValidationError } from '../core/errors.js'
import { foldGoalChanges, readGoalChanges } from '../runtime/goalDomain.js'
import { readGoalWake } from '../runtime/goalWake.js'
import {
  joinMetadataSidecar, METADATA_SIDECAR_FIELD, MetadataSidecarStore, recordWithSidecar, SIDECAR_METADATA_KEYS, sidecarPathFor, splitMetadata,
} from './metadataSidecar.js'
import { inspectTranscriptEventLog, type TranscriptEventInspection } from './transcriptEventInspection.js'
import { RESUME_REPLAY_SENTINEL, repairResumedTranscript, type PendingResumeReplay } from './resumeRepair.js'
import {
  decodeTranscriptBuffer, decodeTranscriptBufferAsync, encodeZstdTranscript, encodeZstdTranscriptInSlices, readZstdSkippableHeader, type ZstdTranscriptHeader,
} from './zstdTranscriptCodec.js'
import {
  encodeTranscriptEvent, readTranscriptEventRecords, transcriptMessageAppendedEvent,
  type TranscriptEvent, type TranscriptEventIdentity,
} from './transcriptEventLog.js'

export const DAEMON_SESSION_FORMAT = 'xerxes-daemon-session'
export const DAEMON_SESSION_SCHEMA_VERSION = 2
export const INTERRUPTED_TOOL_RESULT = RESUME_REPLAY_SENTINEL
export type RawMessage = Record<string, unknown>

export const MAX_PERSISTED_EXEC_DIFF_TEXT_BYTES = 16 * 1024
export const MAX_PERSISTED_EXEC_DIFFS = 8
export const MAX_PERSISTED_EXEC_TOTAL_DIFFS_BYTES = 48 * 1024
export const MAX_PERSISTED_EXEC_CONTENT_BLOCKS = 8
export const MAX_PERSISTED_EXEC_CONTENT_BLOCK_BYTES = 4 * 1024
export const MAX_PERSISTED_EXEC_RESULT_BYTES = 32 * 1024
export const MAX_PERSISTED_EXEC_INPUTS_BYTES = 32 * 1024
const MAX_PERSISTED_EXEC_INPUT_STRING_BYTES = 8 * 1024
const PERSISTED_DIFF_CONTEXT_LINES = 3

const MAX_SYNC_ATOMIC_WRITE_BYTES = 512 * 1024
const TRANSCRIPT_HEAD_STEP_BYTES: readonly number[] = [8 * 1024, 64 * 1024, 256 * 1024, 1024 * 1024, 4 * 1024 * 1024]
const MAX_LISTING_HEADER_CACHE = 2_048
const MAX_PERSISTED_STATE_CACHE = 512
const MAX_ENSURED_DIRS = 512
const MAX_JOURNAL_SEQ_CACHE = 1_024
const MAX_JOURNAL_LEASES = 32
const NEXT_SEQUENCE_TAIL_BYTES = 64 * 1024
const MESSAGES_KEY_MARKER = '\n  "messages": ['
const ENCODER = new TextEncoder()
let atomicWriteSeq = 0

const LISTING_METADATA_KEYS: readonly string[] = [
  'title', 'title_derived', 'project_root', 'last_message_at', 'parent_session_id',
  // Never copy goal_changes here: its history grows without bound and once pushed a zstd header past the
  // 256 KiB read cap, hiding an intact session as unreadable. Goal-only sessions take the full-load path.
  'root_session_id', 'subagent_id', 'session_kind', 'model', 'status',
]
const KNOWN_TRANSCRIPT_KEYS = new Set([
  'format', 'schema_version', 'session_id', 'key', 'agent_id', 'cwd', 'project_dir', 'workspace', 'updated_at',
  'messages', 'message_count', 'generation', 'event_log_offset', 'journal_base', 'turn_count', 'interaction_mode',
  'mode', 'plan_mode', 'api_calls_complete', 'total_api_calls', 'total_input_tokens', 'total_output_tokens',
  'usage_complete', 'metadata', 'thinking_content', 'tool_executions', METADATA_SIDECAR_FIELD,
])
const PRESENTATION_FIELDS = ['turn_outcome', 'text', 'displayText', 'origin', 'checkpoint_partial', 'xerxes_actor', 'xerxes_interaction'] as const

const transcriptWrites = new Map<string, Promise<void>>()
const ensuredDirs = new Set<string>()
const journalSeqCache = new Map<string, { readonly seq: number; readonly size: number; readonly ino: number }>()

interface JournalLease {
  readonly key: string; readonly lockPath: string; readonly token: string; readonly journalPath: string
  fd: number | undefined; ino: number; size: number; seq: number
  readonly acquiredAt: number; readonly maxHoldMs: number; readonly idleMs: number
  timer: ReturnType<typeof setTimeout> | undefined
}
const journalLeases = new Map<string, JournalLease>()
const leasesByLockPath = new Map<string, JournalLease>()
let exitHookInstalled = false

function rememberDir(dir: string): void {
  if (ensuredDirs.has(dir)) return
  if (ensuredDirs.size >= MAX_ENSURED_DIRS) {
    const oldest = ensuredDirs.keys().next().value
    if (oldest !== undefined) ensuredDirs.delete(oldest)
  }
  ensuredDirs.add(dir)
}
const ensureDirSyncCached = (dir: string): void => { if (!ensuredDirs.has(dir)) { mkdirSync(dir, { recursive: true }); rememberDir(dir) } }
const ensureDirCached = async (dir: string): Promise<void> => { if (!ensuredDirs.has(dir)) { await mkdir(dir, { recursive: true }); rememberDir(dir) } }

function rememberJournalSeq(path: string, entry: { readonly seq: number; readonly size: number; readonly ino: number }): void {
  journalSeqCache.delete(path)
  journalSeqCache.set(path, entry)
  if (journalSeqCache.size > MAX_JOURNAL_SEQ_CACHE) {
    const oldest = journalSeqCache.keys().next().value
    if (oldest !== undefined) journalSeqCache.delete(oldest)
  }
}

function closeLeaseSync(lease: JournalLease): void {
  if (lease.timer !== undefined) { clearTimeout(lease.timer); lease.timer = undefined }
  if (lease.fd !== undefined) { try { closeSync(lease.fd) } catch {} lease.fd = undefined }
  journalLeases.delete(lease.key)
  if (leasesByLockPath.get(lease.lockPath) === lease) leasesByLockPath.delete(lease.lockPath)
  removeOwnedLockSync(lease.lockPath, lease.token)
}
const releaseJournalLease = (key: string): void => { const l = journalLeases.get(key); if (l) closeLeaseSync(l) }
const releaseJournalLeaseByLockPath = (lockPath: string): void => { const l = leasesByLockPath.get(lockPath); if (l) closeLeaseSync(l) }
function installExitCleanup(): void {
  if (exitHookInstalled) return
  exitHookInstalled = true
  process.once('exit', () => { for (const l of [...journalLeases.values()]) closeLeaseSync(l) })
}

function truncateUtf8ForTranscript(text: string, maxBytes: number): string {
  const totalBytes = Buffer.byteLength(text, 'utf8')
  if (totalBytes <= maxBytes) return text
  const marker = `\n… [truncated ${Math.max(1, Math.round((totalBytes - maxBytes) / 1024))} KB]`
  const budget = Math.max(64, maxBytes - Buffer.byteLength(marker, 'utf8') - 1)
  const headBudget = Math.floor(budget * 0.7), tailBudget = Math.max(0, budget - headBudget)
  const buf = Buffer.from(text, 'utf8')
  const head = buf.subarray(0, headBudget).toString('utf8').replace(/\uFFFD+$/u, '')
  const tail = tailBudget > 0 ? buf.subarray(Math.max(headBudget, buf.length - tailBudget)).toString('utf8').replace(/^\uFFFD+/u, '') : ''
  return tail ? `${head}${marker}\n${tail}` : `${head}${marker}`
}

function trimUnchangedDiffPair(before: string, after: string, maxPerSideBytes: number) {
  if (Buffer.byteLength(before, 'utf8') <= maxPerSideBytes && Buffer.byteLength(after, 'utf8') <= maxPerSideBytes) return { before, after }
  const bLines = before.split('\n'), aLines = after.split('\n'), minLen = Math.min(bLines.length, aLines.length)
  let prefix = 0, suffix = 0
  while (prefix < minLen && bLines[prefix] === aLines[prefix]) prefix += 1
  while (suffix < minLen - prefix && bLines[bLines.length - 1 - suffix] === aLines[aLines.length - 1 - suffix]) suffix += 1
  const start = Math.max(0, prefix - PERSISTED_DIFF_CONTEXT_LINES)
  return {
    before: truncateUtf8ForTranscript(bLines.slice(start, Math.min(bLines.length, bLines.length - suffix + PERSISTED_DIFF_CONTEXT_LINES)).join('\n'), maxPerSideBytes),
    after: truncateUtf8ForTranscript(aLines.slice(start, Math.min(aLines.length, aLines.length - suffix + PERSISTED_DIFF_CONTEXT_LINES)).join('\n'), maxPerSideBytes),
  }
}

function compactPersistedDiff(diff: unknown, maxFieldBytes = MAX_PERSISTED_EXEC_DIFF_TEXT_BYTES): unknown {
  if (!isRecord(diff)) return diff
  const next: Record<string, unknown> = { ...diff }
  for (const [b, a] of [['old_text', 'new_text'], ['before', 'after']] as const) {
    if (typeof next[b] === 'string' && typeof next[a] === 'string') {
      const t = trimUnchangedDiffPair(next[b] as string, next[a] as string, maxFieldBytes)
      next[b] = t.before; next[a] = t.after
    }
  }
  for (const f of ['old_text', 'new_text', 'before', 'after', 'patch', 'unified'] as const) {
    if (typeof next[f] === 'string' && Buffer.byteLength(next[f] as string, 'utf8') > maxFieldBytes) {
      next[f] = truncateUtf8ForTranscript(next[f] as string, maxFieldBytes)
    }
  }
  return next
}

function compactPersistedContentBlock(block: unknown): unknown {
  if (!isRecord(block)) return block
  const next: Record<string, unknown> = { ...block }
  for (const f of ['text', 'content', 'uri', 'data'] as const) {
    const raw = next[f]
    if (typeof raw === 'string') {
      const bytes = Buffer.byteLength(raw, 'utf8')
      if (bytes > MAX_PERSISTED_EXEC_CONTENT_BLOCK_BYTES) {
        next[f] = raw.startsWith('data:') ? `[omitted inline data: ${Math.max(1, Math.round(bytes / 1024))} KB]` : truncateUtf8ForTranscript(raw, MAX_PERSISTED_EXEC_CONTENT_BLOCK_BYTES)
      }
    }
  }
  if (isRecord(next.resource)) next.resource = compactPersistedContentBlock(next.resource)
  return next
}

function compactPersistedValue(value: unknown, maxBytes: number, depth = 0): unknown {
  if (typeof value === 'string') return Buffer.byteLength(value, 'utf8') > maxBytes ? truncateUtf8ForTranscript(value, maxBytes) : value
  if (depth >= 4 || value === null || typeof value !== 'object') return value
  if (Array.isArray(value)) return value.slice(0, 32).map(item => compactPersistedValue(item, maxBytes, depth + 1))
  const out: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(value as Record<string, unknown>)) out[k] = compactPersistedValue(v, maxBytes, depth + 1)
  return out
}

export function compactPersistedToolExecution(exec: unknown): unknown {
  if (!isRecord(exec)) return exec
  const next: Record<string, unknown> = { ...exec }
  if (typeof next.result === 'string' && Buffer.byteLength(next.result, 'utf8') > MAX_PERSISTED_EXEC_RESULT_BYTES) {
    next.result = truncateUtf8ForTranscript(next.result, MAX_PERSISTED_EXEC_RESULT_BYTES)
  }
  if (next.inputs !== undefined) {
    const compacted = compactPersistedValue(next.inputs, MAX_PERSISTED_EXEC_INPUT_STRING_BYTES)
    const bytes = Buffer.byteLength(JSON.stringify(compacted), 'utf8')
    next.inputs = bytes > MAX_PERSISTED_EXEC_INPUTS_BYTES ? { _truncated: `${Math.max(1, Math.round(bytes / 1024))} KB` } : compacted
  }
  const rawDiff = exec.diff
  if (Array.isArray(next.diffs)) {
    const sliced = next.diffs.slice(0, MAX_PERSISTED_EXEC_DIFFS)
    const perDiff = sliced.length > 1 ? Math.min(MAX_PERSISTED_EXEC_DIFF_TEXT_BYTES, Math.max(2048, Math.floor(MAX_PERSISTED_EXEC_TOTAL_DIFFS_BYTES / (2 * sliced.length)))) : MAX_PERSISTED_EXEC_DIFF_TEXT_BYTES
    const compactedDiffs = sliced.map(e => compactPersistedDiff(e, perDiff))
    const eq = (a: unknown, b: unknown): boolean => a === b || (a !== undefined && JSON.stringify(a) === JSON.stringify(b))
    if (compactedDiffs.length === 0) { delete next.diffs; if (next.diff !== undefined) next.diff = compactPersistedDiff(next.diff) }
    else if (compactedDiffs.length === 1) {
      if (rawDiff === undefined || eq(rawDiff, sliced[0])) { next.diff = compactedDiffs[0]; delete next.diffs }
      else { next.diff = compactPersistedDiff(rawDiff); if (eq(next.diff, compactedDiffs[0])) delete next.diffs; else next.diffs = compactedDiffs }
    } else {
      next.diffs = compactedDiffs
      if (eq(rawDiff, sliced[0]) || (rawDiff !== undefined && eq(compactPersistedDiff(rawDiff, perDiff), compactedDiffs[0]))) delete next.diff
      else if (rawDiff !== undefined) next.diff = compactPersistedDiff(rawDiff, perDiff)
    }
  } else if (next.diff !== undefined) next.diff = compactPersistedDiff(next.diff)
  if (Array.isArray(next.content_blocks)) next.content_blocks = next.content_blocks.slice(0, MAX_PERSISTED_EXEC_CONTENT_BLOCKS).map(compactPersistedContentBlock)
  return next
}

export interface DaemonTranscript {
  readonly agentId: string; readonly apiCallsComplete?: boolean; readonly cwd: string
  readonly extra: Readonly<Record<string, unknown>>; readonly format: 'bun-v2' | 'legacy-v1'
  readonly generation?: number; readonly eventLogOffset?: number; readonly interactionMode: string
  readonly key: string; readonly messages: readonly RawMessage[]; readonly metadata: Readonly<Record<string, unknown>>
  readonly pendingResumeReplays: readonly PendingResumeReplay[]; readonly planMode: boolean
  readonly rawMessageCount?: number; readonly schemaVersion: number | undefined; readonly sessionId: string
  readonly thinkingContent: readonly unknown[]; readonly toolExecutions: readonly unknown[]
  readonly totalApiCalls?: number; readonly totalInputTokens: number; readonly totalOutputTokens: number
  readonly turnCount: number; readonly updatedAt: string; readonly usageComplete?: boolean; readonly workspace: string
}
export interface TranscriptLoadOptions { readonly currentProjectDirectory: string; readonly requestedSessionKey: string; readonly workspaceRoot?: string }
export interface DaemonTranscriptStoreOptions {
  readonly currentProjectDirectory?: string; readonly directory: string; readonly compressSnapshots?: boolean
  readonly reclaimCoveredJournal?: boolean; readonly lockStaleMs?: number; readonly lockWaitMs?: number
  readonly onSaveReadMode?: (mode: 'missing' | 'header' | 'full') => void; readonly workspaceRoot?: string
}
export interface TranscriptSaveOptions {
  readonly mode: 'append' | 'rewrite'; readonly expectedGeneration: number; readonly expectedMessageCount?: number
  readonly coversEventLog?: boolean; readonly onSavedGeneration?: (generation: number) => void
}
export interface DaemonTranscriptReadOptions { readonly currentProjectDirectory?: string; readonly workspaceRoot?: string }
export type DaemonTranscriptLoadResult =
  | { readonly kind: 'loaded'; readonly transcript: DaemonTranscript }
  | { readonly kind: 'missing' }
  | { readonly kind: 'corrupt' }
export interface DaemonTranscriptHeader {
  readonly agentId: string; readonly cwd: string; readonly key: string; readonly messageCount: number
  readonly metadata: Readonly<Record<string, unknown>>; readonly sessionId: string; readonly turnCount: number; readonly updatedAt: string
}
export type DaemonTranscriptHeaderResult =
  | { readonly header: DaemonTranscriptHeader; readonly kind: 'header' }
  | { readonly kind: 'truncated' }
  | { readonly kind: 'unreadable' }
export interface DaemonTranscriptEntry { readonly modifiedAtMillis: number; readonly path: string; readonly sessionId: string; readonly sizeBytes: number }
export type TranscriptMessageJournalAppend = (message: RawMessage, index: number) => void
export interface FileLockOptions { readonly label?: string; readonly staleMs: number; readonly waitMs: number }
interface FileLockMetadata { readonly createdAt: number; readonly pid: number; readonly token: string }
interface PersistedStateCacheEntry {
  readonly format: 'json' | 'zst'; readonly ino: bigint; readonly size: bigint; readonly mtimeNs: bigint; readonly ctimeNs: bigint
  readonly generation: number; readonly eventLogOffset: number; readonly contextControls?: unknown
}

export const looksLikeSessionId = (value: string): boolean => /^[0-9a-fA-F]{8,32}$/.test(value)

export function normalizeDaemonTranscript(raw: unknown, options: TranscriptLoadOptions): DaemonTranscript | undefined {
  if (!isRecord(raw) || !Array.isArray(raw.messages)) return undefined
  const rawMessageCount = raw.messages.length, validMessages = raw.messages.filter(isRecord), dropped = rawMessageCount - validMessages.length
  const rawSessionId = strVal(raw.session_id) || options.requestedSessionKey
  if (dropped > 0) console.warn(`Skipping ${dropped} malformed message(s) in transcript ${rawSessionId}`)
  if (!rawSessionId) return undefined
  const repair = repairResumedTranscript(validMessages)
  const totalApiCalls = optInt(raw.total_api_calls), eventLogOffset = optNonNegInt(raw.event_log_offset)
  const metadata = isRecord(raw.metadata) ? raw.metadata : {}
  validateGoalMetadata(metadata)
  readGoalWake(metadata, rawSessionId)
  return {
    format: raw.format === DAEMON_SESSION_FORMAT ? 'bun-v2' : 'legacy-v1',
    schemaVersion: typeof raw.schema_version === 'number' && Number.isFinite(raw.schema_version) ? raw.schema_version : undefined,
    generation: intVal(raw.generation),
    ...(eventLogOffset === undefined ? {} : { eventLogOffset }),
    sessionId: rawSessionId, key: options.requestedSessionKey, agentId: strVal(raw.agent_id) || 'default',
    ...(typeof raw.api_calls_complete === 'boolean' ? { apiCallsComplete: raw.api_calls_complete } : {}),
    cwd: normalizeProjectDirectory(strVal(raw.cwd) || strVal(raw.project_dir) || options.currentProjectDirectory, options.currentProjectDirectory, options.workspaceRoot),
    workspace: strVal(raw.workspace), updatedAt: strVal(raw.updated_at),
    messages: repair.messages, pendingResumeReplays: repair.pendingReplays, rawMessageCount,
    turnCount: intVal(raw.turn_count), interactionMode: strVal(raw.interaction_mode) || strVal(raw.mode) || 'code',
    planMode: raw.plan_mode === true, ...(totalApiCalls === undefined ? {} : { totalApiCalls }),
    totalInputTokens: intVal(raw.total_input_tokens), totalOutputTokens: intVal(raw.total_output_tokens),
    ...(typeof raw.usage_complete === 'boolean' ? { usageComplete: raw.usage_complete } : {}),
    metadata,
    thinkingContent: Array.isArray(raw.thinking_content) ? raw.thinking_content.slice(-32) : [],
    toolExecutions: Array.isArray(raw.tool_executions) ? raw.tool_executions.slice(-200).map(compactPersistedToolExecution) : [],
    extra: Object.fromEntries(Object.entries(raw).filter(([k]) => !KNOWN_TRANSCRIPT_KEYS.has(k))),
  }
}

export const repairToolPairs = (messages: readonly RawMessage[]): RawMessage[] => [...repairResumedTranscript(messages).messages]

export function daemonTranscriptRecord(t: DaemonTranscript): Record<string, unknown> {
  return {
    ...t.extra, format: DAEMON_SESSION_FORMAT, schema_version: DAEMON_SESSION_SCHEMA_VERSION,
    session_id: t.sessionId, key: t.key, agent_id: t.agentId,
    ...(t.apiCallsComplete === undefined ? {} : { api_calls_complete: t.apiCallsComplete }),
    cwd: t.cwd, workspace: t.workspace, updated_at: t.updatedAt || new Date().toISOString(),
    generation: t.generation ?? 0, ...(t.eventLogOffset === undefined ? {} : { event_log_offset: t.eventLogOffset }),
    turn_count: t.turnCount, message_count: t.messages.length, journal_base: t.messages.length,
    interaction_mode: t.interactionMode, plan_mode: t.planMode,
    ...(t.totalApiCalls === undefined ? {} : { total_api_calls: t.totalApiCalls }),
    total_input_tokens: t.totalInputTokens, total_output_tokens: t.totalOutputTokens,
    ...(t.usageComplete === undefined ? {} : { usage_complete: t.usageComplete }),
    metadata: t.metadata, messages: t.messages,
    thinking_content: t.thinkingContent.slice(-32),
    tool_executions: t.toolExecutions.slice(-200).map(compactPersistedToolExecution),
  }
}

export function transcriptHasHistory(t: Pick<DaemonTranscript, 'messages' | 'turnCount'> & { readonly metadata?: Readonly<Record<string, unknown>> }): boolean {
  const hasGoal = t.metadata !== undefined && validateGoalMetadata(t.metadata)
  const hasImported = Boolean(t.metadata && typeof t.metadata.imported_from === 'object' && t.metadata.imported_from !== null)
  return t.turnCount > 0 || hasImported || hasGoal || t.messages.some(m => m.role === 'assistant')
}

function validateGoalMetadata(metadata: Readonly<Record<string, unknown>>): boolean {
  if (!Array.isArray(metadata.goal_changes) || metadata.goal_changes.length === 0) return false
  const changes = readGoalChanges(metadata)
  if (changes.length === 0) return false
  foldGoalChanges(changes)
  return true
}

function buildZstdHeader(params: {
  sessionId: string; key: string; agentId: string; cwd: string; workspace: string; updatedAt: string
  generation: number; eventLogOffset: number; turnCount: number; messageCount: number; metadata: Readonly<Record<string, unknown>>
}): ZstdTranscriptHeader {
  return {
    v: 3, session_id: params.sessionId, key: params.key, agent_id: params.agentId, cwd: params.cwd,
    workspace: params.workspace, updated_at: params.updatedAt, generation: params.generation,
    event_log_offset: params.eventLogOffset, turn_count: params.turnCount, message_count: params.messageCount,
    ...(params.metadata.context_controls !== undefined ? { context_controls: params.metadata.context_controls } : {}),
    metadata: compactListingMetadata(params.metadata),
  }
}

export class DaemonTranscriptStore {
  private readonly currentProjectDirectory: string
  private readonly directory: string
  private readonly compressSnapshots: boolean
  private readonly reclaimCoveredJournal: boolean
  private readonly sidecars = new MetadataSidecarStore()
  private readonly listingHeaderCache = new Map<string, { readonly modifiedAtMillis: number; readonly sizeBytes: number; readonly result: DaemonTranscriptHeaderResult }>()
  private readonly factoryCache = new Map<string, { cwd: string; stamp: string; row: FactoryBoardRow | undefined }>()
  private readonly persistedStateCache = new Map<string, PersistedStateCacheEntry>()
  private readonly noSidecarSessions = new Set<string>()
  private readonly lockStaleMs: number
  private readonly lockWaitMs: number
  private readonly onSaveReadMode: ((mode: 'missing' | 'header' | 'full') => void) | undefined
  private readonly workspaceRoot: string | undefined

  constructor(options: DaemonTranscriptStoreOptions) {
    this.directory = options.directory
    this.currentProjectDirectory = options.currentProjectDirectory ?? process.cwd()
    this.compressSnapshots = options.compressSnapshots === true
    this.reclaimCoveredJournal = options.reclaimCoveredJournal === true
    this.lockStaleMs = positiveDuration(options.lockStaleMs, 30_000)
    this.lockWaitMs = positiveDuration(options.lockWaitMs, 10_000)
    this.onSaveReadMode = options.onSaveReadMode
    this.workspaceRoot = options.workspaceRoot
  }

  async load(sessionKey: string, options: DaemonTranscriptReadOptions = {}): Promise<DaemonTranscript | undefined> {
    if (!looksLikeSessionId(sessionKey)) return undefined
    const raw = await this.readReplayedRecord(sessionKey)
    if (raw === undefined) return undefined
    const wsRoot = options.workspaceRoot ?? this.workspaceRoot
    return normalizeDaemonTranscript(raw, {
      currentProjectDirectory: options.currentProjectDirectory ?? this.currentProjectDirectory,
      requestedSessionKey: sessionKey, ...(wsRoot ? { workspaceRoot: wsRoot } : {}),
    })
  }

  async loadResult(sessionKey: string, options: DaemonTranscriptReadOptions = {}): Promise<DaemonTranscriptLoadResult> {
    const transcript = await this.load(sessionKey, options)
    if (transcript) return { kind: 'loaded', transcript }
    if (!looksLikeSessionId(sessionKey)) return { kind: 'missing' }
    return (await this.resolveSnapshotPath(sessionKey)) ? { kind: 'corrupt' } : { kind: 'missing' }
  }

  async readHeader(sessionId: string): Promise<DaemonTranscriptHeaderResult> {
    const zstPath = this.zstdPathFor(sessionId)
    if (statSync(zstPath, { throwIfNoEntry: false })?.isFile()) {
      const zst = await readZstdSkippableHeader(zstPath)
      if (zst) return this.headerResult(zst as unknown as Record<string, unknown>, sessionId)
      // The snapshot may still decode in full (e.g. an oversized header); let the listing load it.
      return { kind: 'truncated' }
    }
    const head = await readTranscriptHead(this.pathFor(sessionId))
    if (head.kind === 'missing') return this.hasEventLogSync(sessionId) ? { kind: 'truncated' } : { kind: 'unreadable' }
    if (head.kind === 'unreadable') return { kind: 'unreadable' }
    const parsed = parseHeadJson(head.text)
    if (parsed.kind !== 'ok') return parsed
    return typeof parsed.raw.message_count === 'number' ? this.headerResult(parsed.raw, sessionId) : { kind: 'truncated' }
  }

  private headerResult(raw: Record<string, unknown>, sessionId: string): DaemonTranscriptHeaderResult {
    return {
      kind: 'header',
      header: {
        agentId: strVal(raw.agent_id) || 'default',
        cwd: normalizeProjectDirectory(strVal(raw.cwd) || strVal(raw.project_dir) || this.currentProjectDirectory, this.currentProjectDirectory, this.workspaceRoot),
        key: strVal(raw.key) || sessionId, messageCount: intVal(raw.message_count),
        metadata: isRecord(raw.metadata) ? raw.metadata : {},
        sessionId: strVal(raw.session_id) || sessionId, turnCount: intVal(raw.turn_count), updatedAt: strVal(raw.updated_at),
      },
    }
  }

  async readListingHeader(sessionId: string, hint?: Pick<DaemonTranscriptEntry, 'modifiedAtMillis' | 'sizeBytes'>): Promise<DaemonTranscriptHeaderResult> {
    if (hint) {
      const cached = this.listingHeaderCache.get(sessionId)
      if (cached && cached.modifiedAtMillis === hint.modifiedAtMillis && cached.sizeBytes === hint.sizeBytes) {
        this.listingHeaderCache.delete(sessionId); this.listingHeaderCache.set(sessionId, cached)
        return cached.result
      }
    }
    const raw = await this.readHeader(sessionId)
    const compact: DaemonTranscriptHeaderResult = raw.kind === 'header'
      ? { kind: 'header', header: { ...raw.header, metadata: compactListingMetadata(raw.header.metadata) } }
      : raw
    if (hint) {
      this.listingHeaderCache.delete(sessionId)
      this.listingHeaderCache.set(sessionId, { modifiedAtMillis: hint.modifiedAtMillis, sizeBytes: hint.sizeBytes, result: compact })
      if (this.listingHeaderCache.size > MAX_LISTING_HEADER_CACHE) {
        const oldest = this.listingHeaderCache.keys().next().value
        if (oldest !== undefined) this.listingHeaderCache.delete(oldest)
      }
    }
    return compact
  }

  // Factory owns a message-free thread. Only decode changed candidates, never a
  // chat history or journal. Public listing headers omit privacy metadata (in
  // particular zstd drops collaboration state); they are NOT authorization.
  async listFactoryRows(
    folder: string | undefined, live: ReadonlySet<string>,
    project: (cwd: string, id: string, key: string, metadata: Readonly<Record<string, unknown>>, checkpoint: unknown) => FactoryBoardRow | undefined,
  ): Promise<FactoryBoardRow[]> {
    const entries = await this.listEntries(), rows: FactoryBoardRow[] = []
    const read = async (entry: DaemonTranscriptEntry) => {
      const { sessionId, path } = entry
      if (live.has(sessionId) || path.endsWith('.jsonl')) return
      const result = await this.readListingHeader(sessionId, entry)
      if (result.kind !== 'header' || result.header.sessionId !== sessionId || (folder !== undefined && result.header.cwd !== folder)
        || result.header.messageCount !== 0 || result.header.turnCount < 1) return
      const { cwd } = result.header
      const signature = async () => {
        const s = await lstat(path, { bigint: true })
        return s.isFile() ? `${s.ino}:${s.size}:${s.ctimeNs}:${s.mtimeNs}` : undefined
      }
      const stamp = await signature()
      if (!stamp) return
      const cached = this.factoryCache.get(sessionId)
      if (cached && cached.stamp === stamp && cached.cwd === cwd) return cached.row
      const raw = decodeTranscriptBuffer(await readFile(path))
      if (!isRecord(raw) || raw.format !== DAEMON_SESSION_FORMAT || raw.session_id !== sessionId || raw.cwd !== cwd
        || typeof raw.key !== 'string' || !raw.key.trim() || !isRecord(raw.metadata) || !Array.isArray(raw.messages) || raw.messages.length) return
      const refs = raw[METADATA_SIDECAR_FIELD]
      if (refs !== undefined && (!isRecord(refs) || Object.keys(refs).some(key => !SIDECAR_METADATA_KEYS.includes(key)))) return
      const row = project(cwd, sessionId, raw.key, raw.metadata, raw.factory_v1)
      if (await signature() !== stamp) return
      this.factoryCache.set(sessionId, { stamp, cwd, row })
      if (this.factoryCache.size > MAX_LISTING_HEADER_CACHE) this.factoryCache.delete(this.factoryCache.keys().next().value!)
      return row
    }
    for (let i = 0; i < entries.length; i += 8) {
      // One vanished or corrupt snapshot must not reveal its previous cached value.
      const batch = await Promise.allSettled(entries.slice(i, i + 8).map(read))
      for (const item of batch) if (item.status === 'fulfilled' && item.value) rows.push(item.value)
    }
    return rows
  }

  async listEntries(): Promise<DaemonTranscriptEntry[]> {
    let entries: string[]
    try { entries = await readdir(this.directory) } catch { return [] }
    const zstIds = new Set(entries.filter(e => e.endsWith('.json.zst')).map(e => basename(e, '.json.zst')))
    const jsonIds = new Set(entries.filter(e => e.endsWith('.json')).map(e => basename(e, '.json')))
    const snapshots = new Set([...zstIds, ...jsonIds])
    const targets = [
      ...[...snapshots].filter(looksLikeSessionId).map(id => ({ sessionId: id, path: zstIds.has(id) ? this.zstdPathFor(id) : this.pathFor(id) })),
      ...entries.filter(e => e.endsWith('.jsonl') && !snapshots.has(basename(e, '.jsonl'))).map(e => basename(e, '.jsonl')).filter(looksLikeSessionId).map(id => ({ sessionId: id, path: this.journalPathFor(id) })),
    ]
    const stats = await Promise.all(targets.map(async ({ sessionId, path }): Promise<DaemonTranscriptEntry | undefined> => {
      try { const info = await stat(path); return { modifiedAtMillis: info.mtimeMs, path, sessionId, sizeBytes: info.size } } catch { return undefined }
    }))
    return stats.filter((e): e is DaemonTranscriptEntry => e !== undefined).sort((a, b) => b.modifiedAtMillis - a.modifiedAtMillis)
  }

  async preserveDivergent(sessionId: string, record: Record<string, unknown>, reason: string): Promise<string> {
    const dir = join(this.directory, 'divergent')
    await ensureDirCached(dir)
    const path = join(dir, `${sessionId}-${new Date().toISOString().replace(/[:.]/g, '-')}.json`)
    await atomicWrite(path, `${JSON.stringify({ ...record, session_id: sessionId, divergent_reason: reason, preserved_at: new Date().toISOString() }, null, 2)}\n`)
    return path
  }

  journalPathFor(sessionId: string): string { return `${this.pathFor(sessionId)}l` }

  async appendMessage(sessionId: string, message: RawMessage, index: number, cwd?: string): Promise<void> {
    await this.appendEvent(sessionId, identity => transcriptMessageAppendedEvent(sessionId, index, message, identity, cwd))
  }

  async appendEvent(sessionId: string, create: (identity: TranscriptEventIdentity) => TranscriptEvent): Promise<TranscriptEvent> {
    const key = this.pathFor(sessionId)
    return this.queueByKey(key, async () => {
      const journalPath = `${key}l`, lockPath = `${key}.lock`
      const lease = await this.acquireJournalLease(key, lockPath, journalPath, sessionId)
      try {
        const identity = { eventId: crypto.randomUUID(), sequence: lease.seq + 1 }
        const event = create(identity)
        if (event.sessionId !== sessionId || event.eventId !== identity.eventId || event.sequence !== identity.sequence) {
          throw new ValidationError('transcript_event', 'event factory must preserve its allocated session identity')
        }
        const encoded = encodeTranscriptEvent(event)
        if (lease.fd !== undefined) writeSync(lease.fd, encoded)
        else appendFileSync(journalPath, encoded, 'utf8')
        lease.seq = identity.sequence
        lease.size += Buffer.byteLength(encoded, 'utf8')
        rememberJournalSeq(journalPath, { seq: lease.seq, size: lease.size, ino: lease.ino })
        if (process.platform === 'win32') closeLeaseSync(lease)
        else this.armLeaseIdleTimer(lease)
        return event
      } catch (error) {
        if (process.platform === 'win32') closeLeaseSync(lease)
        else this.armLeaseIdleTimer(lease)
        throw error
      }
    })
  }

  journalAppender(sessionId: string, cwd?: string): TranscriptMessageJournalAppend {
    return (message, index) => {
      void this.appendMessage(sessionId, message, index, cwd).catch((e: unknown) => {
        console.warn(`Could not journal message ${index} of session ${sessionId}: ${errorText(e)}`)
      })
    }
  }

  async save(
    transcript: DaemonTranscript,
    options: TranscriptSaveOptions = { mode: 'append', expectedGeneration: transcript.generation ?? 0, expectedMessageCount: transcript.messages.length },
  ): Promise<void> {
    readGoalWake(transcript.metadata, transcript.sessionId)
    if (!transcriptHasHistory(transcript)) return
    return this.serializeTranscriptWrite(transcript.sessionId, async () => {
      const persisted = await this.readPersistedStateForSave(transcript.sessionId, options.expectedGeneration)
      if (persisted.generation !== options.expectedGeneration
        && JSON.stringify(persisted.contextControls ?? null) !== JSON.stringify(transcript.metadata.context_controls ?? null)) {
        throw new ValidationError('context_controls', 'changed in another writer; reload the session before saving', options.expectedGeneration)
      }
      const messages = this.resolveMessages(transcript, options, persisted)
      const generation = persisted.generation + 1
      const inheritedOffset = Math.max(persisted.eventLogOffset, transcript.eventLogOffset ?? 0)
      const coversEventLog = (options.coversEventLog ?? options.mode === 'rewrite') && persisted.generation === options.expectedGeneration
      const coveredOffset = coversEventLog ? this.eventLogSizeSync(transcript.sessionId) : inheritedOffset
      const path = this.pathFor(transcript.sessionId), zstPath = this.zstdPathFor(transcript.sessionId), sidecarPath = sidecarPathFor(path)
      const split = splitMetadata(transcript.metadata)
      if (split.entries.size > 0) {
        this.noSidecarSessions.delete(transcript.sessionId)
        await this.sidecars.append(sidecarPath, split.entries)
      }
      const updatedAt = transcript.updatedAt || new Date().toISOString()
      const writtenPath = this.compressSnapshots ? zstPath : path
      if (this.compressSnapshots) {
        const finalRecord = recordWithSidecar(daemonTranscriptRecord({ ...transcript, updatedAt, generation, eventLogOffset: coveredOffset, messages }), split)
        const zstdHeader = buildZstdHeader({
          sessionId: transcript.sessionId, key: transcript.key, agentId: transcript.agentId, cwd: transcript.cwd,
          workspace: transcript.workspace, updatedAt, generation, eventLogOffset: coveredOffset,
          turnCount: transcript.turnCount, messageCount: messages.length, metadata: transcript.metadata,
        })
        await atomicWrite(zstPath, await encodeZstdTranscriptInSlices(finalRecord, zstdHeader))
        if (persisted.hasJson) await rm(path, { force: true })
      } else {
        await atomicWrite(path, serializeTranscriptForSave(transcript, updatedAt, generation, coveredOffset, messages, split))
        if (persisted.hasZst) await rm(zstPath, { force: true })
      }
      const writtenInfo = statSync(writtenPath, { bigint: true, throwIfNoEntry: false })
      if (writtenInfo?.isFile()) {
        this.rememberPersistedState(transcript.sessionId, {
          format: this.compressSnapshots ? 'zst' : 'json', ino: writtenInfo.ino, size: writtenInfo.size, mtimeNs: writtenInfo.mtimeNs, ctimeNs: writtenInfo.ctimeNs,
          generation, eventLogOffset: coveredOffset, ...(transcript.metadata.context_controls === undefined ? {} : { contextControls: transcript.metadata.context_controls }),
        })
      } else this.persistedStateCache.delete(transcript.sessionId)
      if (this.reclaimCoveredJournal && coversEventLog && coveredOffset > 0) {
        const jPath = this.journalPathFor(transcript.sessionId); journalSeqCache.delete(jPath)
        await rm(jPath, { force: true }).catch(() => undefined)
      }
      const compactSidecar = (live: ReadonlySet<string>) => this.sidecars.compact(sidecarPath, live).catch((e: unknown) => {
        console.warn(`Could not compact the metadata of session ${transcript.sessionId}: ${errorText(e)}`)
      })
      if (split.entries.size > 0) await compactSidecar(new Set(split.entries.keys()))
      else if (persisted.generation !== options.expectedGeneration || !this.noSidecarSessions.has(transcript.sessionId)) {
        const sidecarInfo = statSync(sidecarPath, { throwIfNoEntry: false })
        if (sidecarInfo && sidecarInfo.size > 0) await compactSidecar(new Set())
        else this.rememberNoSidecar(transcript.sessionId)
      }
      this.listingHeaderCache.delete(transcript.sessionId)
      options.onSavedGeneration?.(generation)
    })
  }

  async loadForListing(sessionId: string): Promise<DaemonTranscript | undefined> {
    const raw = await this.readReplayedRecord(sessionId)
    if (raw === undefined) return undefined
    return normalizeDaemonTranscript(raw, {
      currentProjectDirectory: this.currentProjectDirectory,
      requestedSessionKey: isRecord(raw) ? strVal(raw.key) || sessionId : sessionId,
      ...(this.workspaceRoot ? { workspaceRoot: this.workspaceRoot } : {}),
    })
  }

  async list(): Promise<DaemonTranscript[]> {
    const entries = await this.listEntries()
    const transcripts = await Promise.all(entries.map(e => this.loadForListing(e.sessionId)))
    return transcripts.filter((t): t is DaemonTranscript => t !== undefined && transcriptHasHistory(t)).sort((a, b) => timestampMillis(b.updatedAt) - timestampMillis(a.updatedAt))
  }

  async inspectEventLog(sessionId: string): Promise<
    | { readonly kind: 'inspected'; readonly report: TranscriptEventInspection }
    | { readonly kind: 'missing'; readonly sessionId: string }
  > {
    try { return { kind: 'inspected', report: inspectTranscriptEventLog(await readFile(this.journalPathFor(sessionId)), sessionId) } }
    catch (e) { if (isMissing(e)) return { kind: 'missing', sessionId }; throw e }
  }

  async remove(sessionId: string): Promise<boolean> {
    return this.serializeTranscriptWrite(sessionId, async () => {
      this.factoryCache.delete(sessionId)
      this.listingHeaderCache.delete(sessionId)
      this.persistedStateCache.delete(sessionId)
      this.noSidecarSessions.delete(sessionId)
      const path = this.pathFor(sessionId), zstPath = this.zstdPathFor(sessionId), jPath = this.journalPathFor(sessionId)
      journalSeqCache.delete(jPath)
      const hadJournal = this.hasEventLogSync(sessionId)
      await rm(jPath, { force: true })
      await this.sidecars.remove(sidecarPathFor(path))
      const pre = `${path.replace(/\.json$/u, '')}.precompact.jsonl`
      await rm(pre, { force: true }); await rm(`${pre}.zst`, { force: true })
      let removed = false
      for (const candidate of [zstPath, path]) {
        try { await rm(candidate); removed = true } catch (e) { if (!isMissing(e)) throw e }
      }
      return removed || hadJournal
    })
  }

  pathFor(sessionId: string): string { return this.validatedPath(sessionId, '.json') }
  zstdPathFor(sessionId: string): string { return this.validatedPath(sessionId, '.json.zst') }

  private validatedPath(sessionId: string, ext: string): string {
    if (!looksLikeSessionId(sessionId)) throw new ValidationError('session_id', 'must be an 8-32 character hexadecimal resume ID', sessionId)
    return resolve(this.directory, `${sessionId}${ext}`)
  }

  async compactTranscriptOnDisk(sessionId: string): Promise<{ readonly bytesBefore: number; readonly bytesAfter: number; readonly compacted: boolean }> {
    return this.serializeTranscriptWrite(sessionId, async () => {
      const jsonPath = this.pathFor(sessionId), zstPath = this.zstdPathFor(sessionId), journalPath = this.journalPathFor(sessionId)
      const [jsonInfo, zstInfo, journalInfo] = await Promise.all([stat(jsonPath).catch(() => undefined), stat(zstPath).catch(() => undefined), stat(journalPath).catch(() => undefined)])
      const bytesBefore = (jsonInfo?.size ?? 0) + (zstInfo?.size ?? 0) + (journalInfo?.size ?? 0)
      let raw: unknown, converted = false
      if (jsonInfo?.isFile()) {
        try { raw = decodeTranscriptBuffer(await readFile(jsonPath)) } catch { return { bytesBefore, bytesAfter: bytesBefore, compacted: false } }
        if (!isRecord(raw)) return { bytesBefore, bytesAfter: bytesBefore, compacted: false }
        const zstdHeader = buildZstdHeader({
          sessionId: strVal(raw.session_id) || sessionId, key: strVal(raw.key) || sessionId,
          agentId: strVal(raw.agent_id) || 'default', cwd: strVal(raw.cwd) || strVal(raw.project_dir) || this.currentProjectDirectory,
          workspace: strVal(raw.workspace) || '', updatedAt: strVal(raw.updated_at) || new Date(jsonInfo.mtimeMs).toISOString(),
          generation: intVal(raw.generation), eventLogOffset: optNonNegInt(raw.event_log_offset) ?? 0,
          turnCount: intVal(raw.turn_count), messageCount: Array.isArray(raw.messages) ? raw.messages.length : intVal(raw.message_count),
          metadata: isRecord(raw.metadata) ? raw.metadata : {},
        })
        await atomicWrite(zstPath, encodeZstdTranscript(raw, zstdHeader))
        await utimes(zstPath, new Date(jsonInfo.atimeMs), new Date(jsonInfo.mtimeMs)).catch(() => undefined)
        await rm(jsonPath, { force: true })
        this.listingHeaderCache.delete(sessionId)
        this.persistedStateCache.delete(sessionId)
        converted = true
      }
      let journalReclaimed = false
      if (journalInfo?.isFile() && journalInfo.size > 0) {
        const coveredOffset = (await readZstdSkippableHeader(zstPath))?.event_log_offset ?? (isRecord(raw) ? optNonNegInt(raw.event_log_offset) ?? 0 : 0)
        if (coveredOffset >= journalInfo.size) {
          journalSeqCache.delete(journalPath)
          await rm(journalPath, { force: true }).catch(() => undefined)
          journalReclaimed = true
        }
      }
      const [nZst, nJson, nJournal] = await Promise.all([stat(zstPath).catch(() => undefined), stat(jsonPath).catch(() => undefined), stat(journalPath).catch(() => undefined)])
      return { bytesBefore, bytesAfter: (nZst?.size ?? 0) + (nJson?.size ?? 0) + (nJournal?.size ?? 0), compacted: converted || journalReclaimed }
    })
  }

  private rememberPersistedState(sessionId: string, entry: PersistedStateCacheEntry): void {
    this.persistedStateCache.delete(sessionId); this.persistedStateCache.set(sessionId, entry)
    if (this.persistedStateCache.size > MAX_PERSISTED_STATE_CACHE) {
      const oldest = this.persistedStateCache.keys().next().value; if (oldest !== undefined) this.persistedStateCache.delete(oldest)
    }
  }

  private rememberNoSidecar(sessionId: string): void {
    this.noSidecarSessions.delete(sessionId); this.noSidecarSessions.add(sessionId)
    if (this.noSidecarSessions.size > MAX_PERSISTED_STATE_CACHE) {
      const oldest = this.noSidecarSessions.keys().next().value; if (oldest !== undefined) this.noSidecarSessions.delete(oldest)
    }
  }

  private async resolveSnapshotPath(sessionId: string): Promise<string | undefined> {
    for (const c of [this.zstdPathFor(sessionId), this.pathFor(sessionId)]) if (statSync(c, { throwIfNoEntry: false })?.isFile()) return c
    return undefined
  }

  private async readReplayedRecord(sessionId: string): Promise<unknown> {
    const sidecarPath = sidecarPathFor(this.pathFor(sessionId))
    let raw: unknown, orphaned = false
    for (let attempt = 0; ; attempt += 1) {
      orphaned = false
      try {
        const snapshotPath = await this.resolveSnapshotPath(sessionId)
        if (!snapshotPath) { if (!this.hasEventLogSync(sessionId)) return undefined; raw = { session_id: sessionId, messages: [] }; orphaned = true }
        else raw = await decodeTranscriptBufferAsync(await readFile(snapshotPath))
      } catch (e) {
        if (!isMissing(e) || !this.hasEventLogSync(sessionId)) return undefined
        raw = { session_id: sessionId, messages: [] }; orphaned = true
      }
      if (!isRecord(raw)) break
      const missing = await joinMetadataSidecar(raw, sidecarPath, this.sidecars)
      if (missing === 0) break
      if (attempt >= 1) { console.warn(`Session ${sessionId} references ${missing} metadata record(s) missing from ${sidecarPath}`); break }
    }
    await this.replayMessageJournal(sessionId, raw)
    return orphaned && isRecord(raw) && Array.isArray(raw.messages) && raw.messages.length === 0 ? undefined : raw
  }

  private hasEventLogSync(sessionId: string): boolean { return Boolean(statSync(this.journalPathFor(sessionId), { throwIfNoEntry: false })?.isFile()) }

  private async readPersistedHeader(sessionId: string): Promise<
    | { readonly kind: 'missing'; readonly hasZst: boolean; readonly hasJson: boolean }
    | { readonly kind: 'header'; readonly eventLogOffset: number; readonly generation: number; readonly contextControls?: unknown; readonly hasZst: boolean; readonly hasJson: boolean }
    | { readonly kind: 'fallback'; readonly hasZst: boolean; readonly hasJson: boolean }
  > {
    const zstPath = this.zstdPathFor(sessionId), jsonPath = this.pathFor(sessionId)
    const zstInfo = statSync(zstPath, { bigint: true, throwIfNoEntry: false }), jsonInfo = statSync(jsonPath, { bigint: true, throwIfNoEntry: false })
    const hasZst = Boolean(zstInfo?.isFile()), hasJson = Boolean(jsonInfo?.isFile())
    if (!hasZst && !hasJson) { this.persistedStateCache.delete(sessionId); return { kind: 'missing', hasZst: false, hasJson: false } }
    const cached = this.persistedStateCache.get(sessionId)
    const hit = (fmt: 'json' | 'zst', st: NonNullable<typeof zstInfo>) =>
      cached !== undefined && cached.format === fmt && cached.ino === st.ino && cached.size === st.size && cached.mtimeNs === st.mtimeNs && cached.ctimeNs === st.ctimeNs
    const fromEntry = (e: PersistedStateCacheEntry, z: boolean, j: boolean) => ({
      kind: 'header' as const, eventLogOffset: e.eventLogOffset, generation: e.generation,
      ...(e.contextControls === undefined ? {} : { contextControls: e.contextControls }), hasZst: z, hasJson: j,
    })
    if (hasZst && zstInfo) {
      if (hit('zst', zstInfo)) { this.rememberPersistedState(sessionId, cached!); return fromEntry(cached!, true, hasJson) }
      const zst = await readZstdSkippableHeader(zstPath)
      if (zst && typeof zst.generation === 'number' && Number.isFinite(zst.generation)) {
        const entry: PersistedStateCacheEntry = {
          format: 'zst', ino: zstInfo.ino, size: zstInfo.size, mtimeNs: zstInfo.mtimeNs, ctimeNs: zstInfo.ctimeNs,
          eventLogOffset: optNonNegInt(zst.event_log_offset) ?? 0, generation: intVal(zst.generation),
          ...(zst.context_controls === undefined ? {} : { contextControls: zst.context_controls }),
        }
        this.rememberPersistedState(sessionId, entry); return fromEntry(entry, true, hasJson)
      }
    }
    if (!hasJson || !jsonInfo) return { kind: 'fallback', hasZst, hasJson }
    if (!hasZst && hit('json', jsonInfo)) { this.rememberPersistedState(sessionId, cached!); return fromEntry(cached!, false, true) }
    const head = await readTranscriptHead(jsonPath)
    if (head.kind === 'missing') return { kind: 'missing', hasZst, hasJson: false }
    if (head.kind === 'unreadable') return { kind: 'fallback', hasZst, hasJson }
    const parsed = parseHeadJson(head.text)
    if (parsed.kind !== 'ok' || typeof parsed.raw.generation !== 'number' || !Number.isFinite(parsed.raw.generation)) return { kind: 'fallback', hasZst, hasJson }
    const contextControls = isRecord(parsed.raw.metadata) ? parsed.raw.metadata.context_controls : undefined
    const entry: PersistedStateCacheEntry = {
      format: 'json', ino: jsonInfo.ino, size: jsonInfo.size, mtimeNs: jsonInfo.mtimeNs, ctimeNs: jsonInfo.ctimeNs,
      eventLogOffset: optNonNegInt(parsed.raw.event_log_offset) ?? 0, generation: intVal(parsed.raw.generation),
      ...(contextControls === undefined ? {} : { contextControls }),
    }
    if (!hasZst) this.rememberPersistedState(sessionId, entry)
    return fromEntry(entry, hasZst, true)
  }

  private async readPersistedStateForSave(sessionId: string, expectedGeneration: number) {
    const fast = await this.readPersistedHeader(sessionId)
    if (fast.kind === 'missing') { this.onSaveReadMode?.('missing'); return { eventLogOffset: 0, generation: 0, messages: [] as readonly RawMessage[], hasZst: fast.hasZst, hasJson: fast.hasJson } }
    if (fast.kind === 'header' && fast.generation === expectedGeneration) {
      this.onSaveReadMode?.('header')
      return { eventLogOffset: fast.eventLogOffset, generation: fast.generation, messages: [] as readonly RawMessage[], ...(fast.contextControls === undefined ? {} : { contextControls: fast.contextControls }), hasZst: fast.hasZst, hasJson: fast.hasJson }
    }
    this.onSaveReadMode?.('full')
    try {
      const snapshotPath = await this.resolveSnapshotPath(sessionId)
      if (!snapshotPath) return { eventLogOffset: 0, generation: 0, messages: [] as readonly RawMessage[], hasZst: false, hasJson: false }
      const raw = await decodeTranscriptBufferAsync(await readFile(snapshotPath))
      return {
        eventLogOffset: isRecord(raw) ? optNonNegInt(raw.event_log_offset) ?? 0 : 0,
        generation: isRecord(raw) ? intVal(raw.generation) : 0,
        messages: isRecord(raw) && Array.isArray(raw.messages) ? raw.messages.filter(isRecord) : [],
        contextControls: isRecord(raw) && isRecord(raw.metadata) ? raw.metadata.context_controls : undefined,
        hasZst: fast.hasZst, hasJson: fast.hasJson,
      }
    } catch (e) { if (isMissing(e)) return { eventLogOffset: 0, generation: 0, messages: [] as readonly RawMessage[], hasZst: false, hasJson: false }; throw e }
  }

  private resolveMessages(transcript: DaemonTranscript, options: TranscriptSaveOptions, persisted: { readonly generation: number; readonly messages: readonly RawMessage[] }): readonly RawMessage[] {
    if (persisted.generation === options.expectedGeneration) return transcript.messages
    if (options.mode === 'rewrite') throw new ValidationError('transcript_generation', 'stale rewrite conflicts with persisted history', options.expectedGeneration)
    const baseCount = options.expectedMessageCount ?? transcript.messages.length
    if (baseCount > transcript.messages.length || !messagesEqual(normalizedPrefix(transcript.messages.slice(0, baseCount)), normalizedPrefix(persisted.messages.slice(0, baseCount)))) {
      throw new ValidationError('transcript_generation', 'divergent append conflicts with persisted history', options.expectedGeneration)
    }
    const suffix = transcript.messages.slice(baseCount)
    return suffix.length === 0 ? persisted.messages : [...persisted.messages, ...suffix]
  }

  private async acquireJournalLease(key: string, lockPath: string, journalPath: string, sessionId: string): Promise<JournalLease> {
    installExitCleanup()
    const existing = journalLeases.get(key)
    if (existing) {
      if (existing.timer !== undefined) { clearTimeout(existing.timer); existing.timer = undefined }
      if (performance.now() - existing.acquiredAt < existing.maxHoldMs) {
        const info = statSync(journalPath, { throwIfNoEntry: false })
        if (info && info.ino === existing.ino && info.size === existing.size) return existing
        if (existing.fd !== undefined) { try { closeSync(existing.fd) } catch {} existing.fd = undefined }
        const refreshed = await resolveJournalSeqAndFd(journalPath, sessionId)
        existing.fd = refreshed.fd; existing.ino = refreshed.ino; existing.size = refreshed.size; existing.seq = refreshed.seq
        return existing
      }
      closeLeaseSync(existing)
    }
    if (journalLeases.size >= MAX_JOURNAL_LEASES) { const oldest = journalLeases.values().next().value; if (oldest) closeLeaseSync(oldest) }
    const token = await acquireLockFile(lockPath, { staleMs: this.lockStaleMs, waitMs: this.lockWaitMs })
    try {
      const opened = await resolveJournalSeqAndFd(journalPath, sessionId)
      const lease: JournalLease = {
        key, lockPath, token, journalPath, fd: opened.fd, ino: opened.ino, size: opened.size, seq: opened.seq,
        acquiredAt: performance.now(),
        maxHoldMs: Math.min(50, Math.max(4, Math.floor(this.lockStaleMs / 3))),
        idleMs: Math.min(4, Math.max(1, Math.floor(this.lockStaleMs / 4))),
        timer: undefined,
      }
      journalLeases.set(key, lease); leasesByLockPath.set(lockPath, lease)
      return lease
    } catch (error) { removeOwnedLockSync(lockPath, token); throw error }
  }

  private armLeaseIdleTimer(lease: JournalLease): void {
    if (lease.timer !== undefined) clearTimeout(lease.timer)
    lease.timer = setTimeout(() => { if (journalLeases.get(lease.key) === lease) closeLeaseSync(lease) }, lease.idleMs)
    lease.timer.unref?.()
  }

  private eventLogSizeSync(sessionId: string): number {
    return statSync(this.journalPathFor(sessionId), { throwIfNoEntry: false })?.size ?? 0
  }

  private async queueByKey<T>(key: string, operation: () => Promise<T>): Promise<T> {
    const previous = transcriptWrites.get(key) ?? Promise.resolve()
    let release!: () => void
    const current = new Promise<void>(r => { release = r })
    transcriptWrites.set(key, current)
    await previous.catch(() => undefined)
    try { return await operation() } finally { release(); if (transcriptWrites.get(key) === current) transcriptWrites.delete(key) }
  }

  private async serializeTranscriptWrite<T>(sessionId: string, operation: () => Promise<T>): Promise<T> {
    const key = this.pathFor(sessionId)
    return this.queueByKey(key, async () => {
      releaseJournalLease(key)
      return withFileLock(`${key}.lock`, operation, { staleMs: this.lockStaleMs, waitMs: this.lockWaitMs })
    })
  }

  private async replayMessageJournal(sessionId: string, raw: unknown): Promise<void> {
    if (!isRecord(raw) || !Array.isArray(raw.messages)) return
    const journalPath = this.journalPathFor(sessionId)
    const fileSize = statSync(journalPath, { throwIfNoEntry: false })?.size
    if (fileSize === undefined) return
    const offset = optNonNegInt(raw.event_log_offset) ?? 0
    const safeOffset = offset <= fileSize ? offset : 0
    if (fileSize === 0 || safeOffset >= fileSize) return
    const slice = await readFileSlice(journalPath, safeOffset, fileSize - safeOffset)
    if (!slice || slice.byteLength === 0) return
    const appends = readTranscriptEventRecords(slice, sessionId, safeOffset).records.flatMap(r => r.event.type === 'message_appended'
      ? [{ index: r.event.index, endOffset: r.endOffset, message: r.event.message, cwd: r.event.cwd }] : [])
    const start = journalContinuation(appends, raw.messages as RawMessage[])
    if (start < 0) return
    const base = raw.messages.length
    let next = base, replayed = 0, coveredOffset = safeOffset, cwd: string | undefined
    for (const r of appends.slice(start)) {
      if (r.index === next) { raw.messages.push(storedMessage(r.message)); cwd = r.cwd ?? cwd; coveredOffset = r.endOffset; replayed += 1; next += 1 }
      else if (r.index < base || r.index >= next) break
    }
    if (cwd && !strVal(raw.cwd) && !strVal(raw.project_dir)) raw.cwd = cwd
    if (replayed > 0) { raw.event_log_offset = coveredOffset; console.warn(`Recovered ${replayed} unsaved message(s) for session ${sessionId} from its event log`) }
  }
}

async function readFileSlice(path: string, offset: number, length: number): Promise<Buffer | undefined> {
  try {
    const handle = await open(path, 'r')
    try {
      const buf = Buffer.allocUnsafe(length)
      let total = 0
      while (total < length) { const { bytesRead } = await handle.read(buf, total, length - total, offset + total); if (bytesRead === 0) break; total += bytesRead }
      return total === length ? buf : buf.subarray(0, total)
    } finally { await handle.close() }
  } catch { return undefined }
}

function parseHeadJson(head: string): { readonly kind: 'ok'; readonly raw: Record<string, unknown> } | { readonly kind: 'truncated' } | { readonly kind: 'unreadable' } {
  if (!head.trimStart().startsWith('{')) return { kind: 'unreadable' }
  const marker = head.indexOf(MESSAGES_KEY_MARKER)
  if (marker < 0) return { kind: 'truncated' }
  try {
    const raw = JSON.parse(`${head.slice(0, marker)}\n  "message_count_probe": 0\n}`) as unknown
    return isRecord(raw) ? { kind: 'ok', raw } : { kind: 'unreadable' }
  } catch { return { kind: 'unreadable' } }
}

async function readTranscriptHead(path: string): Promise<{ readonly kind: 'ok'; readonly text: string } | { readonly kind: 'missing' } | { readonly kind: 'unreadable' }> {
  const firstStep = TRANSCRIPT_HEAD_STEP_BYTES[0]!
  let fd: number | undefined
  try {
    fd = openSync(path, 'r')
    const chunk = Buffer.allocUnsafe(firstStep)
    let totalRead = 0
    while (totalRead < firstStep) {
      const n = readSync(fd, chunk, totalRead, firstStep - totalRead, totalRead)
      if (n === 0) break
      totalRead += n
    }
    const firstText = (totalRead === firstStep ? chunk : chunk.subarray(0, totalRead)).toString('utf8')
    if (!firstText.trimStart().startsWith('{')) return { kind: 'unreadable' }
    if (firstText.includes(MESSAGES_KEY_MARKER) || totalRead < firstStep) return { kind: 'ok', text: firstText }
    const chunks: Buffer[] = [chunk]
    let head = firstText
    for (let i = 1; i < TRANSCRIPT_HEAD_STEP_BYTES.length; i += 1) {
      const toRead = TRANSCRIPT_HEAD_STEP_BYTES[i]! - totalRead
      if (toRead <= 0) break
      const next = Buffer.allocUnsafe(toRead)
      let chunkRead = 0
      while (chunkRead < toRead) {
        const n = readSync(fd, next, chunkRead, toRead - chunkRead, totalRead + chunkRead)
        if (n === 0) break
        chunkRead += n
      }
      if (chunkRead > 0) { chunks.push(chunkRead === toRead ? next : next.subarray(0, chunkRead)); totalRead += chunkRead }
      head = Buffer.concat(chunks, totalRead).toString('utf8')
      if (head.includes(MESSAGES_KEY_MARKER) || chunkRead < toRead) break
    }
    return { kind: 'ok', text: head }
  } catch (e) { return isMissing(e) ? { kind: 'missing' } : { kind: 'unreadable' } }
  finally { if (fd !== undefined) { try { closeSync(fd) } catch {} } }
}

async function resolveJournalSeqAndFd(journalPath: string, sessionId: string): Promise<{ fd: number | undefined; ino: number; size: number; seq: number }> {
  const dir = dirname(journalPath)
  ensureDirSyncCached(dir)
  const info = statSync(journalPath, { throwIfNoEntry: false })
  let seq = 0
  if (info && info.size > 0) {
    const cached = journalSeqCache.get(journalPath)
    seq = cached && cached.ino === info.ino && cached.size === info.size ? cached.seq : (await scanNextEventSequence(journalPath, sessionId, info.size)) - 1
  }
  if (process.platform === 'win32') return { fd: undefined, ino: info?.ino ?? 0, size: info?.size ?? 0, seq }
  let fd: number
  try { fd = openSync(journalPath, 'a') } catch (e) {
    if (!isMissing(e)) throw e
    ensuredDirs.delete(dir); ensureDirSyncCached(dir); fd = openSync(journalPath, 'a')
  }
  const fInfo = fstatSync(fd)
  rememberJournalSeq(journalPath, { seq, size: fInfo.size, ino: fInfo.ino })
  return { fd, ino: fInfo.ino, size: fInfo.size, seq }
}

async function scanNextEventSequence(path: string, sessionId: string, size: number): Promise<number> {
  if (size === 0) return 1
  const win = Math.min(size, NEXT_SEQUENCE_TAIL_BYTES)
  const tail = await readFileSlice(path, size - win, win)
  if (tail) {
    const lines = tail.toString('utf8').split('\n').filter(l => l.trim())
    for (let i = lines.length - 1; i >= (win < size ? 1 : 0); i -= 1) {
      const seq = readTranscriptEventRecords(ENCODER.encode(`${lines[i]}\n`), sessionId).events[0]?.sequence
      if (seq !== undefined) return seq + 1
    }
  }
  let max = 0
  for (const ev of readTranscriptEventRecords(await readFile(path), sessionId).events) if (ev.sequence !== undefined) max = Math.max(max, ev.sequence)
  return max + 1
}

export function journalContinuation(appends: ReadonlyArray<{ readonly index: number; readonly message: RawMessage }>, messages: readonly RawMessage[]): number {
  const length = messages.length
  if (!appends.length) return -1
  if (appends[0]!.index === length) return 0
  const last = messages[length - 1]
  if (!last) return -1
  for (let i = appends.length - 1; i >= 0; i -= 1) {
    if (appends[i]!.index === length - 1 && sameMessage(appends[i]!.message, last)) return i + 1
  }
  return -1
}

function withoutPresentation(m: RawMessage): RawMessage {
  const s = { ...m }
  for (const f of PRESENTATION_FIELDS) delete s[f]
  return s
}

function storedMessage(m: RawMessage): RawMessage {
  if (m.role !== 'user' || typeof m.displayText !== 'string') return { ...m }
  const { displayText, ...rest } = m
  return { ...rest, text: displayText }
}

function sameMessage(journalled: RawMessage, stored: RawMessage): boolean {
  const left = withoutPresentation(journalled), right = withoutPresentation(stored)
  if (JSON.stringify(left) === JSON.stringify(right)) return true
  if (left.role !== right.role) return false
  if (left.role === 'tool' && typeof left.tool_call_id === 'string') return left.tool_call_id === right.tool_call_id
  const calls = (m: RawMessage): string => (Array.isArray(m.tool_calls) ? m.tool_calls : []).map(c => isRecord(c) ? String(c.id ?? '') : '').join('\n')
  if (calls(left) || calls(right)) return calls(left) === calls(right)
  return messagesEqual(normalizedPrefix([left]), normalizedPrefix([right]))
}

const messagesEqual = (l: readonly RawMessage[], r: readonly RawMessage[]): boolean =>
  l.length === r.length && l.every((m, i) => JSON.stringify(m) === JSON.stringify(r[i]))
const normalizedPrefix = (messages: readonly RawMessage[]): readonly RawMessage[] => repairResumedTranscript(messages).messages
const errorText = (e: unknown): string => e instanceof Error ? e.message : String(e)
const hasCode = (e: unknown, code: string): boolean => typeof e === 'object' && e !== null && 'code' in e && (e as { readonly code?: unknown }).code === code
const isMissing = (e: unknown): boolean => hasCode(e, 'ENOENT')
const isAlreadyExists = (e: unknown): boolean => hasCode(e, 'EEXIST')

async function acquireLockFile(path: string, options: FileLockOptions): Promise<string> {
  const dir = dirname(path)
  ensureDirSyncCached(dir)
  const deadline = performance.now() + options.waitMs
  for (;;) {
    const token = `${process.pid}-${Date.now().toString(36)}-${++atomicWriteSeq}`
    let fd: number
    try { fd = openSync(path, 'wx') } catch (error) {
      if (isMissing(error)) { ensuredDirs.delete(dir); ensureDirSyncCached(dir); continue }
      if (!isAlreadyExists(error)) throw error
      await removeAbandonedLock(path, options.staleMs)
      if (performance.now() >= deadline) throw new Error(`Timed out waiting for ${options.label ?? 'transcript'} lock ${path} after ${options.waitMs}ms`)
      await Bun.sleep(Math.min(5, Math.max(1, deadline - performance.now())))
      continue
    }
    try { writeSync(fd, `${JSON.stringify({ createdAt: Date.now(), pid: process.pid, token } satisfies FileLockMetadata)}\n`) } finally { closeSync(fd) }
    return token
  }
}

export async function withFileLock<T>(path: string, operation: () => Promise<T>, options: FileLockOptions): Promise<T> {
  releaseJournalLeaseByLockPath(path)
  const token = await acquireLockFile(path, options)
  const heartbeat = setInterval(() => {
    void readFile(path, 'utf8').then(c => lockMetadata(c)?.token === token ? utimes(path, new Date(), new Date()) : undefined).catch(() => {})
  }, Math.max(10, Math.floor(options.staleMs / 3)))
  heartbeat.unref?.()
  try { return await operation() } finally { clearInterval(heartbeat); removeOwnedLockSync(path, token) }
}

function removeOwnedLockSync(path: string, token: string): void {
  try { if (lockMetadata(readFileSync(path, 'utf8'))?.token === token) unlinkSync(path) }
  catch (e) { if (!isMissing(e)) throw e }
}

async function removeAbandonedLock(path: string, staleMs: number): Promise<void> {
  let observed: string, modifiedAt: number
  try { observed = await readFile(path, 'utf8'); modifiedAt = (await stat(path)).mtimeMs } catch { return }
  if (Date.now() - Math.max(modifiedAt, lockMetadata(observed)?.createdAt ?? 0) < staleMs) return
  const abandonedPath = `${path}.${crypto.randomUUID()}.abandoned`
  try { await rename(path, abandonedPath) } catch { return }
  try {
    if (await readFile(abandonedPath, 'utf8') !== observed) {
      try { await rename(abandonedPath, path) } catch { await rm(abandonedPath, { force: true }) }
      return
    }
    await rm(abandonedPath, { force: true })
  } catch (e) { await rm(abandonedPath, { force: true }); if (!isMissing(e)) throw e }
}

function lockMetadata(contents: string): FileLockMetadata | undefined {
  try {
    const v = JSON.parse(contents) as unknown
    if (!isRecord(v) || !Number.isSafeInteger(v.pid) || (v.pid as number) <= 0
      || typeof v.createdAt !== 'number' || !Number.isFinite(v.createdAt)
      || typeof v.token !== 'string' || !v.token) return undefined
    return { createdAt: v.createdAt, pid: v.pid as number, token: v.token }
  } catch { return undefined }
}

function serializeTranscriptForSave(
  t: DaemonTranscript, updatedAt: string, generation: number, eventLogOffset: number,
  messages: readonly RawMessage[], split: ReturnType<typeof splitMetadata>,
): string {
  const head: Record<string, unknown> = {
    ...t.extra, format: DAEMON_SESSION_FORMAT, schema_version: DAEMON_SESSION_SCHEMA_VERSION,
    session_id: t.sessionId, key: t.key, agent_id: t.agentId,
    ...(t.apiCallsComplete === undefined ? {} : { api_calls_complete: t.apiCallsComplete }),
    cwd: t.cwd, workspace: t.workspace, updated_at: updatedAt,
    generation, event_log_offset: eventLogOffset,
    turn_count: t.turnCount, message_count: messages.length, journal_base: messages.length,
    interaction_mode: t.interactionMode, plan_mode: t.planMode,
    ...(t.totalApiCalls === undefined ? {} : { total_api_calls: t.totalApiCalls }),
    total_input_tokens: t.totalInputTokens, total_output_tokens: t.totalOutputTokens,
    ...(t.usageComplete === undefined ? {} : { usage_complete: t.usageComplete }),
    metadata: split.metadata,
  }
  delete head[METADATA_SIDECAR_FIELD]
  // A Factory handoff can contain a full patch. Keep the listable header small.
  delete head.factory_v1
  const thinkingJson = t.thinkingContent.length === 0 ? '[]' : JSON.stringify(t.thinkingContent.slice(-32))
  const toolsJson = t.toolExecutions.length === 0 ? '[]' : JSON.stringify(t.toolExecutions.slice(-200).map(compactPersistedToolExecution))
  let out = `${JSON.stringify(head).slice(0, -1)},\n  "messages": ${JSON.stringify(messages)},\n  "thinking_content": ${thinkingJson},\n  "tool_executions": ${toolsJson}`
  if (t.extra.factory_v1 !== undefined) out += `,\n  "factory_v1": ${JSON.stringify(t.extra.factory_v1)}`
  if (Object.keys(split.refs).length > 0) out += `,\n  "${METADATA_SIDECAR_FIELD}": ${JSON.stringify(split.refs)}`
  return `${out}\n}\n`
}

function atomicWriteSync(path: string, dir: string, tmp: string, bytes: Uint8Array): void {
  ensureDirSyncCached(dir)
  let fd: number
  try { fd = openSync(tmp, 'w') } catch (e) {
    if (!isMissing(e)) throw e
    ensuredDirs.delete(dir); ensureDirSyncCached(dir); fd = openSync(tmp, 'w')
  }
  try {
    try {
      for (let offset = 0; offset < bytes.byteLength;) {
        const n = writeSync(fd, bytes, offset, bytes.byteLength - offset)
        if (n <= 0) throw new Error(`Short write to ${tmp}`)
        offset += n
      }
      fsyncSync(fd)
    } finally { closeSync(fd) }
    renameSync(tmp, path)
    if (process.platform !== 'win32') {
      const dfd = openSync(dir, 'r')
      try { fsyncSync(dfd) } finally { closeSync(dfd) }
    }
  } catch (e) { try { unlinkSync(tmp) } catch {}; throw e }
}

async function atomicWrite(path: string, content: string | Uint8Array): Promise<void> {
  const dir = dirname(path)
  const tmp = resolve(dir, `.${basename(path)}.${process.pid}.${Date.now().toString(36)}.${++atomicWriteSeq}.tmp`)
  const bytes = typeof content === 'string' ? Buffer.from(content, 'utf8') : content
  if (bytes.byteLength <= MAX_SYNC_ATOMIC_WRITE_BYTES) { atomicWriteSync(path, dir, tmp, bytes); return }
  await ensureDirCached(dir)
  try {
    let handle: Awaited<ReturnType<typeof open>>
    try { handle = await open(tmp, 'w') } catch (e) {
      if (!isMissing(e)) throw e
      ensuredDirs.delete(dir); await ensureDirCached(dir); handle = await open(tmp, 'w')
    }
    try {
      for (let offset = 0; offset < bytes.byteLength;) {
        const { bytesWritten } = await handle.write(bytes, offset, bytes.byteLength - offset)
        if (bytesWritten <= 0) throw new Error(`Short write to ${tmp}`)
        offset += bytesWritten
      }
      await handle.sync()
    } finally { await handle.close() }
    await rename(tmp, path)
    if (process.platform !== 'win32') {
      const dirHandle = await open(dir, 'r')
      try { await dirHandle.sync() } finally { await dirHandle.close() }
    }
  } catch (e) { await rm(tmp, { force: true }); throw e }
}

function normalizeProjectDirectory(value: string, fallback: string, workspaceRoot: string | undefined): string {
  const resolved = resolve(value)
  if (!workspaceRoot) return resolved
  const root = resolve(workspaceRoot)
  return resolved === root || resolved.startsWith(`${root}${sep}`) ? resolve(fallback) : resolved
}

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const timestampMillis = (v: string): number => { const p = Date.parse(v); return Number.isFinite(p) ? p : 0 }
const strVal = (v: unknown): string => typeof v === 'string' ? v : ''
const intVal = (v: unknown): number => typeof v === 'number' && Number.isFinite(v) ? Math.trunc(v) : 0
const positiveDuration = (v: number | undefined, fb: number): number => typeof v === 'number' && Number.isFinite(v) && v > 0 ? Math.trunc(v) : fb
const optInt = (v: unknown): number | undefined => typeof v === 'number' && Number.isFinite(v) ? Math.max(0, Math.trunc(v)) : undefined
const optNonNegInt = (v: unknown): number | undefined => typeof v === 'number' && Number.isSafeInteger(v) && v >= 0 ? v : undefined

function compactListingMetadata(metadata: Readonly<Record<string, unknown>>): Readonly<Record<string, unknown>> {
  const compact: Record<string, unknown> = {}
  for (const k of LISTING_METADATA_KEYS) if (Object.hasOwn(metadata, k)) compact[k] = metadata[k]
  if (isRecord(metadata.acp_binding)) {
    const b = metadata.acp_binding
    const trim = (v: unknown) => typeof v === 'string' ? v.trim() : ''
    const agentId = trim(b.agent_id), provider = trim(b.provider), transport = trim(b.transport), extId = trim(b.external_session_id)
    if (agentId || provider) {
      compact.acp_binding = {
        ...(agentId ? { agent_id: agentId } : {}), ...(provider ? { provider } : {}),
        ...(transport ? { transport } : {}), ...(extId ? { external_session_id: extId } : {}),
      }
    }
  }
  return compact
}
