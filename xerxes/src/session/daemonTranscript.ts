// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { appendFile, mkdir, open, readdir, readFile, rename, rm, stat, utimes } from 'node:fs/promises'
import { basename, dirname, join, resolve, sep } from 'node:path'

import { ValidationError } from '../core/errors.js'
import { foldGoalChanges, readGoalChanges } from '../runtime/goalDomain.js'
import { readGoalWake } from '../runtime/goalWake.js'
import {
  joinMetadataSidecar,
  METADATA_SIDECAR_FIELD,
  MetadataSidecarStore,
  recordWithSidecar,
  sidecarPathFor,
  splitMetadata,
} from './metadataSidecar.js'
import { inspectTranscriptEventLog, type TranscriptEventInspection } from './transcriptEventInspection.js'
import {
  RESUME_REPLAY_SENTINEL,
  repairResumedTranscript,
  type PendingResumeReplay,
} from './resumeRepair.js'
import {
  decodeTranscriptBuffer,
  encodeZstdTranscript,
  readZstdSkippableHeader,
  type ZstdTranscriptHeader,
} from './zstdTranscriptCodec.js'
import {
  encodeTranscriptEvent,
  readTranscriptEventRecords,
  transcriptMessageAppendedEvent,
  type TranscriptEvent,
  type TranscriptEventIdentity,
} from './transcriptEventLog.js'

export const DAEMON_SESSION_FORMAT = 'xerxes-daemon-session'
export const DAEMON_SESSION_SCHEMA_VERSION = 2
/** Explicit replay sentinel retained in persisted messages until a host replays the interrupted call. */
export const INTERRUPTED_TOOL_RESULT = RESUME_REPLAY_SENTINEL

export type RawMessage = Record<string, unknown>

/**
 * Bytes read from the front of a transcript when only its summary fields are
 * wanted. Everything a listing renders is serialized before `messages`, so a
 * bounded head read answers the question without paying for the history.
 */
const TRANSCRIPT_HEAD_BYTES = 32 * 1024
/**
 * Upper bound for progressive head reads when a session's `metadata` grows
 * past 32 KiB (for example long `file_reads` or `compaction_history` records).
 * Stops immediately once `MESSAGES_KEY_MARKER` or EOF is reached so large
 * sessions never fall back to full transcript + `.jsonl` replay during listing.
 */
const TRANSCRIPT_HEAD_STEP_BYTES: readonly number[] = [
  TRANSCRIPT_HEAD_BYTES,
  256 * 1024,
  1024 * 1024,
  4 * 1024 * 1024,
]
const MAX_LISTING_HEADER_CACHE = 2_048
const LISTING_METADATA_KEYS: readonly string[] = [
  'title',
  'title_derived',
  'project_root',
  'last_message_at',
  'parent_session_id',
  'root_session_id',
  'subagent_id',
  'session_kind',
  'model',
  'status',
  'goal_changes',
]

/**
 * `JSON.stringify(record, null, 2)` writes every top-level key behind a newline
 * and exactly two spaces. A real newline can never appear inside a JSON string
 * literal, so this sequence identifies the top-level `messages` key and not a
 * nested field or a transcript that merely talks about messages.
 */
const MESSAGES_KEY_MARKER = '\n  "messages": ['

/** Journal mutations are serialized by canonical transcript path across store instances. */
const transcriptWrites = new Map<string, Promise<void>>()

export const MAX_PERSISTED_EXEC_DIFF_TEXT_BYTES = 16 * 1024
export const MAX_PERSISTED_EXEC_DIFFS = 8
export const MAX_PERSISTED_EXEC_TOTAL_DIFFS_BYTES = 48 * 1024
export const MAX_PERSISTED_EXEC_CONTENT_BLOCKS = 8
export const MAX_PERSISTED_EXEC_CONTENT_BLOCK_BYTES = 4 * 1024
export const MAX_PERSISTED_EXEC_RESULT_BYTES = 32 * 1024
export const MAX_PERSISTED_EXEC_INPUTS_BYTES = 32 * 1024
const MAX_PERSISTED_EXEC_INPUT_STRING_BYTES = 8 * 1024
const PERSISTED_DIFF_CONTEXT_LINES = 3

function truncateUtf8ForTranscript(text: string, maxBytes: number): string {
  const totalBytes = Buffer.byteLength(text, 'utf8')
  if (totalBytes <= maxBytes) return text
  const marker = `\n… [truncated ${Math.max(1, Math.round((totalBytes - maxBytes) / 1024))} KB]`
  // Reserve 1 extra byte for the `\n` separator when a non-empty tail is appended.
  const budget = Math.max(64, maxBytes - Buffer.byteLength(marker, 'utf8') - 1)
  const headBudget = Math.floor(budget * 0.7)
  const tailBudget = Math.max(0, budget - headBudget)
  const buf = Buffer.from(text, 'utf8')
  const head = buf.subarray(0, headBudget).toString('utf8').replace(/\uFFFD+$/u, '')
  const tail = tailBudget > 0
    ? buf.subarray(Math.max(headBudget, buf.length - tailBudget)).toString('utf8').replace(/^\uFFFD+/u, '')
    : ''
  return tail ? `${head}${marker}\n${tail}` : `${head}${marker}`
}

/**
 * When a diff carries full-file before/after text that exceeds the persistence
 * budget, strip identical leading and trailing lines (preserving a small
 * context window) so the actual edit survives without storing megabytes of
 * unchanged file content on every tool execution.
 */
function trimUnchangedDiffPair(
  before: string,
  after: string,
  maxPerSideBytes: number,
): { readonly before: string; readonly after: string } {
  const beforeBytes = Buffer.byteLength(before, 'utf8')
  const afterBytes = Buffer.byteLength(after, 'utf8')
  if (beforeBytes <= maxPerSideBytes && afterBytes <= maxPerSideBytes) {
    return { before, after }
  }
  const beforeLines = before.split('\n')
  const afterLines = after.split('\n')
  const minLen = Math.min(beforeLines.length, afterLines.length)
  let prefix = 0
  while (prefix < minLen && beforeLines[prefix] === afterLines[prefix]) {
    prefix += 1
  }
  let suffix = 0
  while (
    suffix < minLen - prefix
    && beforeLines[beforeLines.length - 1 - suffix] === afterLines[afterLines.length - 1 - suffix]
  ) {
    suffix += 1
  }
  const start = Math.max(0, prefix - PERSISTED_DIFF_CONTEXT_LINES)
  const endBefore = Math.min(beforeLines.length, beforeLines.length - suffix + PERSISTED_DIFF_CONTEXT_LINES)
  const endAfter = Math.min(afterLines.length, afterLines.length - suffix + PERSISTED_DIFF_CONTEXT_LINES)
  const trimmedBefore = beforeLines.slice(start, endBefore).join('\n')
  const trimmedAfter = afterLines.slice(start, endAfter).join('\n')
  return {
    before: truncateUtf8ForTranscript(trimmedBefore, maxPerSideBytes),
    after: truncateUtf8ForTranscript(trimmedAfter, maxPerSideBytes),
  }
}

function compactPersistedDiff(diff: unknown, maxFieldBytes = MAX_PERSISTED_EXEC_DIFF_TEXT_BYTES): unknown {
  if (!isRecord(diff)) return diff
  const next: Record<string, unknown> = { ...diff }
  if (typeof next.old_text === 'string' && typeof next.new_text === 'string') {
    const trimmed = trimUnchangedDiffPair(next.old_text, next.new_text, maxFieldBytes)
    next.old_text = trimmed.before
    next.new_text = trimmed.after
  }
  if (typeof next.before === 'string' && typeof next.after === 'string') {
    const trimmed = trimUnchangedDiffPair(next.before, next.after, maxFieldBytes)
    next.before = trimmed.before
    next.after = trimmed.after
  }
  for (const field of ['old_text', 'new_text', 'before', 'after', 'patch', 'unified'] as const) {
    const raw = next[field]
    if (typeof raw === 'string' && Buffer.byteLength(raw, 'utf8') > maxFieldBytes) {
      next[field] = truncateUtf8ForTranscript(raw, maxFieldBytes)
    }
  }
  return next
}

function compactPersistedContentBlock(block: unknown): unknown {
  if (!isRecord(block)) return block
  const next: Record<string, unknown> = { ...block }
  for (const field of ['text', 'content', 'uri', 'data'] as const) {
    const raw = next[field]
    if (typeof raw === 'string' && Buffer.byteLength(raw, 'utf8') > MAX_PERSISTED_EXEC_CONTENT_BLOCK_BYTES) {
      const bytes = Buffer.byteLength(raw, 'utf8')
      next[field] = raw.startsWith('data:')
        ? `[omitted inline data: ${Math.max(1, Math.round(bytes / 1024))} KB]`
        : truncateUtf8ForTranscript(raw, MAX_PERSISTED_EXEC_CONTENT_BLOCK_BYTES)
    }
  }
  if (isRecord(next.resource)) {
    next.resource = compactPersistedContentBlock(next.resource)
  }
  return next
}

function compactPersistedValue(value: unknown, maxStringBytes: number, depth = 0): unknown {
  if (typeof value === 'string') {
    return Buffer.byteLength(value, 'utf8') > maxStringBytes
      ? truncateUtf8ForTranscript(value, maxStringBytes)
      : value
  }
  if (depth >= 4 || value === null || typeof value !== 'object') return value
  if (Array.isArray(value)) {
    return value.slice(0, 32).map(item => compactPersistedValue(item, maxStringBytes, depth + 1))
  }
  const out: Record<string, unknown> = {}
  for (const [key, entry] of Object.entries(value as Record<string, unknown>)) {
    out[key] = compactPersistedValue(entry, maxStringBytes, depth + 1)
  }
  return out
}

/**
 * Bound and deduplicate one tool execution record before keeping it in memory
 * or writing it to a transcript snapshot.
 *
 * Prevents megabyte full-file edits from bloating `tool_executions` (and from
 * being duplicated twice under both `diff` and `diffs: [diff]`).
 */
export function compactPersistedToolExecution(exec: unknown): unknown {
  if (!isRecord(exec)) return exec
  const next: Record<string, unknown> = { ...exec }
  if (typeof next.result === 'string' && Buffer.byteLength(next.result, 'utf8') > MAX_PERSISTED_EXEC_RESULT_BYTES) {
    next.result = truncateUtf8ForTranscript(next.result, MAX_PERSISTED_EXEC_RESULT_BYTES)
  }
  if (next.inputs !== undefined) {
    const compacted = compactPersistedValue(next.inputs, MAX_PERSISTED_EXEC_INPUT_STRING_BYTES)
    const bytes = Buffer.byteLength(JSON.stringify(compacted), 'utf8')
    next.inputs = bytes > MAX_PERSISTED_EXEC_INPUTS_BYTES
      ? { _truncated: `${Math.max(1, Math.round(bytes / 1024))} KB` }
      : compacted
  }
  const rawDiff = exec.diff
  if (Array.isArray(next.diffs)) {
    const sliced = next.diffs.slice(0, MAX_PERSISTED_EXEC_DIFFS)
    const perDiffFieldBytes = sliced.length > 1
      ? Math.min(MAX_PERSISTED_EXEC_DIFF_TEXT_BYTES, Math.max(2048, Math.floor(MAX_PERSISTED_EXEC_TOTAL_DIFFS_BYTES / (2 * sliced.length))))
      : MAX_PERSISTED_EXEC_DIFF_TEXT_BYTES
    const compactedDiffs = sliced.map(entry => compactPersistedDiff(entry, perDiffFieldBytes))
    if (compactedDiffs.length === 0) {
      delete next.diffs
      if (next.diff !== undefined) next.diff = compactPersistedDiff(next.diff)
    } else if (compactedDiffs.length === 1) {
      // Avoid 2x duplication: store a single diff under `diff` only.
      const sameRaw = rawDiff === sliced[0] || (rawDiff !== undefined && JSON.stringify(rawDiff) === JSON.stringify(sliced[0]))
      if (rawDiff === undefined || sameRaw) {
        next.diff = compactedDiffs[0]
        delete next.diffs
      } else {
        next.diff = compactPersistedDiff(rawDiff)
        if (JSON.stringify(next.diff) === JSON.stringify(compactedDiffs[0])) {
          delete next.diffs
        } else {
          next.diffs = compactedDiffs
        }
      }
    } else {
      next.diffs = compactedDiffs
      // Multi-file diff: drop redundant `diff` when it duplicates `diffs[0]`.
      const sameFirst = rawDiff === sliced[0]
        || (rawDiff !== undefined && JSON.stringify(rawDiff) === JSON.stringify(sliced[0]))
        || (rawDiff !== undefined && JSON.stringify(compactPersistedDiff(rawDiff, perDiffFieldBytes)) === JSON.stringify(compactedDiffs[0]))
      if (sameFirst) {
        delete next.diff
      } else if (rawDiff !== undefined) {
        next.diff = compactPersistedDiff(rawDiff, perDiffFieldBytes)
      }
    }
  } else if (next.diff !== undefined) {
    next.diff = compactPersistedDiff(next.diff)
  }
  if (Array.isArray(next.content_blocks)) {
    next.content_blocks = next.content_blocks
      .slice(0, MAX_PERSISTED_EXEC_CONTENT_BLOCKS)
      .map(compactPersistedContentBlock)
  }
  return next
}

export interface DaemonTranscript {
  readonly agentId: string
  /** False when imported history predates exact cumulative API-call accounting. */
  readonly apiCallsComplete?: boolean
  readonly cwd: string
  readonly extra: Readonly<Record<string, unknown>>
  readonly format: 'bun-v2' | 'legacy-v1'
  /** Monotonic persisted revision used to authorize transcript mutations. */
  readonly generation?: number
  /** Byte prefix of the append-only event log covered by this snapshot. */
  readonly eventLogOffset?: number
  readonly interactionMode: string
  readonly key: string
  readonly messages: readonly RawMessage[]
  readonly metadata: Readonly<Record<string, unknown>>
  /** Interrupted calls discovered while repairing the loaded transcript. */
  readonly pendingResumeReplays: readonly PendingResumeReplay[]
  readonly planMode: boolean
  /**
   * Length of the raw message list — including crash-journal replays — before
   * resume repair shrank it. Journal indexes are absolute positions against
   * that raw list, so journal retention is judged against this count rather
   * than the repaired length.
   */
  readonly rawMessageCount?: number
  readonly schemaVersion: number | undefined
  readonly sessionId: string
  readonly thinkingContent: readonly unknown[]
  readonly toolExecutions: readonly unknown[]
  /** Exact provider attempts, absent for transcripts written before this metric existed. */
  readonly totalApiCalls?: number
  readonly totalInputTokens: number
  readonly totalOutputTokens: number
  readonly turnCount: number
  readonly updatedAt: string
  /** False when token usage is partial; absent when an imported transcript cannot prove completeness. */
  readonly usageComplete?: boolean
  readonly workspace: string
}

export interface TranscriptLoadOptions {
  readonly currentProjectDirectory: string
  readonly requestedSessionKey: string
  readonly workspaceRoot?: string
}

export interface DaemonTranscriptStoreOptions {
  readonly currentProjectDirectory?: string
  readonly directory: string
  /** Write snapshots as Zstd-3 framed `.json.zst` with an RFC 8878 skippable header. */
  readonly compressSnapshots?: boolean
  /** Reclaim fully-covered `.jsonl` crash journals after an atomic snapshot commit. */
  readonly reclaimCoveredJournal?: boolean
  /** Maximum age before an unverifiable lock may be recovered. */
  readonly lockStaleMs?: number
  /** Maximum time a writer waits for an active cross-process owner. */
  readonly lockWaitMs?: number
  /** Optional diagnostic callback reporting whether save() used missing, header-only, or full read. */
  readonly onSaveReadMode?: (mode: 'missing' | 'header' | 'full') => void
  readonly workspaceRoot?: string
}

export interface TranscriptSaveOptions {
  /** Append preserves independently-added suffixes; rewrite replaces history exactly. */
  readonly mode: 'append' | 'rewrite'
  /** Generation observed when the caller loaded or last saved this transcript. */
  readonly expectedGeneration: number
  /** Message count at that generation; append treats everything after it as the caller's suffix. */
  readonly expectedMessageCount?: number
  /**
   * Whether `messages` holds every message journalled so far, so the snapshot
   * may claim the whole event log. Defaults to true for a rewrite and false
   * for an append. A caller must pass false while a turn is in flight: its
   * messages live only in the journal, and covering them makes a crash before
   * the turn's own save unrecoverable.
   */
  readonly coversEventLog?: boolean
  /** Receives the committed generation while the write is still serialized. */
  readonly onSavedGeneration?: (generation: number) => void
}


/** Per-read overrides supplied by a daemon connection during initialization. */
export interface DaemonTranscriptReadOptions {
  readonly currentProjectDirectory?: string
  readonly workspaceRoot?: string
}

/** Typed result that keeps absent history distinct from persisted bytes that cannot be resumed. */
export type DaemonTranscriptLoadResult =
  | { readonly kind: 'loaded'; readonly transcript: DaemonTranscript }
  | { readonly kind: 'missing' }
  | { readonly kind: 'corrupt' }

/** Only explicit resume IDs may load persisted state; slot keys always start fresh. */
export function looksLikeSessionId(value: string): boolean {
  return /^[0-9a-fA-F]{8,32}$/.test(value)
}

/** Normalize an unversioned Python transcript or a Bun v2 transcript without discarding unknown fields. */
export function normalizeDaemonTranscript(raw: unknown, options: TranscriptLoadOptions): DaemonTranscript | undefined {
  if (!isRecord(raw)) {
    return undefined
  }
  const messages = raw.messages
  if (!Array.isArray(messages)) {
    return undefined
  }
  // Journal indexes are absolute positions into this raw list (load() has
  // already spliced replayable entries onto it). Resume repair below may
  // shrink it, so the pre-repair length is captured here for journal
  // retention decisions; judging coverage by the repaired length would keep
  // already-covered entries and re-splice them as duplicates on the next load.
  const rawMessageCount = messages.length
  // One malformed entry must not destroy the whole transcript: drop it and
  // keep the rest, since load() returning undefined would let the next save
  // atomically overwrite the persisted history.
  const validMessages = messages.filter(isRecord)
  const droppedMessages = messages.length - validMessages.length
  if (droppedMessages > 0) {
    console.warn(`Skipping ${droppedMessages} malformed message(s) in transcript ${stringValue(raw.session_id) || options.requestedSessionKey}`)
  }
  const rawSessionId = stringValue(raw.session_id) || options.requestedSessionKey
  if (!rawSessionId) {
    return undefined
  }
  const format = raw.format === DAEMON_SESSION_FORMAT ? 'bun-v2' : 'legacy-v1'
  const knownKeys = new Set([
    'format', 'schema_version', 'session_id', 'key', 'agent_id', 'cwd', 'project_dir', 'workspace', 'updated_at', 'messages',
    'message_count', 'generation', 'event_log_offset', 'journal_base',
    'turn_count', 'interaction_mode', 'mode', 'plan_mode', 'api_calls_complete', 'total_api_calls', 'total_input_tokens',
    'total_output_tokens',
    'usage_complete', 'metadata',
    'thinking_content', 'tool_executions',
    // Resolved by the store before normalization; never round-tripped as an
    // unknown field, or a later save would carry stale references.
    METADATA_SIDECAR_FIELD,
  ])
  const extra = Object.fromEntries(Object.entries(raw).filter(([key]) => !knownKeys.has(key)))
  const cwd = normalizeProjectDirectory(
    stringValue(raw.cwd) || stringValue(raw.project_dir) || options.currentProjectDirectory,
    options.currentProjectDirectory,
    options.workspaceRoot,
  )
  const repair = repairResumedTranscript(validMessages)
  const totalApiCalls = optionalIntegerValue(raw.total_api_calls)
  const eventLogOffset = optionalNonNegativeInteger(raw.event_log_offset)
  const metadata = isRecord(raw.metadata) ? raw.metadata : {}
  validateGoalMetadata(metadata)
  readGoalWake(metadata, rawSessionId)
  return {
    format,
    schemaVersion: numberValue(raw.schema_version),
    generation: integerValue(raw.generation),
    ...(eventLogOffset === undefined ? {} : { eventLogOffset }),
    sessionId: rawSessionId,
    // Resume always binds to the caller's requested ID, never stale slot keys stored on disk.
    key: options.requestedSessionKey,
    agentId: stringValue(raw.agent_id) || 'default',
    ...(typeof raw.api_calls_complete === 'boolean' ? { apiCallsComplete: raw.api_calls_complete } : {}),
    cwd,
    workspace: stringValue(raw.workspace),
    updatedAt: stringValue(raw.updated_at),
    messages: repair.messages,
    pendingResumeReplays: repair.pendingReplays,
    rawMessageCount,
    turnCount: integerValue(raw.turn_count),
    interactionMode: stringValue(raw.interaction_mode) || stringValue(raw.mode) || 'code',
    planMode: booleanValue(raw.plan_mode),
    ...(totalApiCalls === undefined ? {} : { totalApiCalls }),
    totalInputTokens: integerValue(raw.total_input_tokens),
    totalOutputTokens: integerValue(raw.total_output_tokens),
    ...(typeof raw.usage_complete === 'boolean' ? { usageComplete: raw.usage_complete } : {}),
    metadata,
    thinkingContent: Array.isArray(raw.thinking_content) ? raw.thinking_content.slice(-32) : [],
    toolExecutions: Array.isArray(raw.tool_executions)
      ? raw.tool_executions.slice(-200).map(compactPersistedToolExecution)
      : [],
    extra,
  }
}

/** Return repaired messages only when a legacy caller does not need replay descriptors. */
export function repairToolPairs(messages: readonly RawMessage[]): RawMessage[] {
  return [...repairResumedTranscript(messages).messages]
}

/**
 * Serialize v2 as a Python-readable superset of the legacy transcript shape.
 *
 * Every field a session listing renders is emitted before `messages` so a
 * reader that only wants the summary can stop at the head of the file. The
 * order is the only thing that changed for existing readers: they look fields
 * up by key, and `message_count` is additive.
 */
export function daemonTranscriptRecord(transcript: DaemonTranscript): Record<string, unknown> {
  return {
    ...transcript.extra,
    format: DAEMON_SESSION_FORMAT,
    schema_version: DAEMON_SESSION_SCHEMA_VERSION,
    session_id: transcript.sessionId,
    key: transcript.key,
    agent_id: transcript.agentId,
    ...(transcript.apiCallsComplete === undefined ? {} : { api_calls_complete: transcript.apiCallsComplete }),
    cwd: transcript.cwd,
    workspace: transcript.workspace,
    updated_at: transcript.updatedAt || new Date().toISOString(),
    generation: transcript.generation ?? 0,
    ...(transcript.eventLogOffset === undefined ? {} : { event_log_offset: transcript.eventLogOffset }),
    turn_count: transcript.turnCount,
    message_count: transcript.messages.length,
    // Journal coverage watermark: the number of raw-list positions this
    // snapshot subsumes. Journal indexes are absolute against that raw list,
    // so a save that shrinks history must publish the new base or later
    // entries numbered from it would be misjudged as covered and deleted
    // before their messages were ever persisted. Unknown to older readers,
    // which look fields up by key.
    journal_base: transcript.messages.length,
    interaction_mode: transcript.interactionMode,
    plan_mode: transcript.planMode,
    ...(transcript.totalApiCalls === undefined ? {} : { total_api_calls: transcript.totalApiCalls }),
    total_input_tokens: transcript.totalInputTokens,
    total_output_tokens: transcript.totalOutputTokens,
    ...(transcript.usageComplete === undefined ? {} : { usage_complete: transcript.usageComplete }),
    metadata: transcript.metadata,
    messages: transcript.messages,
    thinking_content: transcript.thinkingContent.slice(-32),
    tool_executions: transcript.toolExecutions.slice(-200).map(compactPersistedToolExecution),
  }
}

/** Summary fields of one transcript, read without parsing its message history. */
export interface DaemonTranscriptHeader {
  readonly agentId: string
  readonly cwd: string
  readonly key: string
  readonly messageCount: number
  readonly metadata: Readonly<Record<string, unknown>>
  readonly sessionId: string
  readonly turnCount: number
  readonly updatedAt: string
}

/**
 * Outcome of a head read.
 *
 * `truncated` is not a failure: the record is well-formed but its summary
 * fields do not all fit in the head — a transcript written before the field
 * reorder, or one whose unknown-field prefix is unusually wide. The caller
 * falls back to a full load for those. `unreadable` means the bytes on disk
 * are not a transcript at all.
 */
export type DaemonTranscriptHeaderResult =
  | { readonly header: DaemonTranscriptHeader; readonly kind: 'header' }
  | { readonly kind: 'truncated' }
  | { readonly kind: 'unreadable' }

/** One transcript file as seen by `stat` alone. */
export interface DaemonTranscriptEntry {
  readonly modifiedAtMillis: number
  readonly path: string
  readonly sessionId: string
  readonly sizeBytes: number
}

/** Record one persisted message in the crash journal. Never throws. */
export type TranscriptMessageJournalAppend = (message: RawMessage, index: number) => void

export function transcriptHasHistory(transcript: Pick<DaemonTranscript, 'messages' | 'turnCount'> & {
  readonly metadata?: Readonly<Record<string, unknown>>
}): boolean {
  const hasGoalHistory = transcript.metadata === undefined
    ? false
    : validateGoalMetadata(transcript.metadata)
  const hasImportedOrigin = Boolean(
    transcript.metadata
    && typeof transcript.metadata.imported_from === 'object'
    && transcript.metadata.imported_from !== null,
  )
  if (transcript.turnCount > 0 || hasImportedOrigin) return true
  // A completed exchange requires at least one assistant message. User-only
  // transcripts are dead attempts — a prompt whose turn never produced a
  // reply — and must neither persist nor list as sessions, or every failed
  // launch litters the session list with phantom rows.
  return transcript.messages.some(message => message.role === 'assistant') || hasGoalHistory
}

/** Validate goal metadata and recognize even a cleared goal as durable history. */
function validateGoalMetadata(metadata: Readonly<Record<string, unknown>>): boolean {
  const raw = metadata.goal_changes
  if (!Array.isArray(raw) || raw.length === 0) return false
  const changes = readGoalChanges(metadata)
  if (changes.length === 0) return false
  foldGoalChanges(changes)
  return true
}

/** Filesystem store for legacy-compatible daemon transcripts. */
export class DaemonTranscriptStore {
  private readonly currentProjectDirectory: string
  private readonly directory: string
  private readonly compressSnapshots: boolean
  private readonly reclaimCoveredJournal: boolean
  private readonly sidecars = new MetadataSidecarStore()
  private readonly listingHeaderCache = new Map<string, {
    readonly modifiedAtMillis: number
    readonly sizeBytes: number
    readonly result: DaemonTranscriptHeaderResult
  }>()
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
    if (!looksLikeSessionId(sessionKey)) {
      return undefined
    }
    const raw = await this.readReplayedRecord(sessionKey)
    if (raw === undefined) return undefined
    const workspaceRoot = options.workspaceRoot ?? this.workspaceRoot
    return normalizeDaemonTranscript(raw, {
      currentProjectDirectory: options.currentProjectDirectory ?? this.currentProjectDirectory,
      requestedSessionKey: sessionKey,
      ...(workspaceRoot ? { workspaceRoot } : {}),
    })
  }

  /** Load while preserving the security-relevant distinction between absent and corrupt history. */
  async loadResult(
    sessionKey: string,
    options: DaemonTranscriptReadOptions = {},
  ): Promise<DaemonTranscriptLoadResult> {
    const transcript = await this.load(sessionKey, options)
    if (transcript) return { kind: 'loaded', transcript }
    if (!looksLikeSessionId(sessionKey)) return { kind: 'missing' }
    const existingPath = await this.resolveSnapshotPath(sessionKey)
    if (existingPath) return { kind: 'corrupt' }
    return { kind: 'missing' }
  }

  /**
   * Read only the fields a listing renders, without parsing the history.
   *
   * Reports why it could not answer rather than returning undefined: a caller
   * that cannot tell "wide record" from "corrupt file" either drops real
   * sessions or reloads every file to be safe.
   */
  async readHeader(sessionId: string): Promise<DaemonTranscriptHeaderResult> {
    const zstPath = this.zstdPathFor(sessionId)
    const zstHeader = await readZstdSkippableHeader(zstPath)
    if (zstHeader) {
      return this.headerFromZstd(zstHeader, sessionId)
    }
    let head = ''
    try {
      const handle = await open(this.pathFor(sessionId), 'r')
      try {
        let totalRead = 0
        const chunks: Buffer[] = []
        for (const targetBytes of TRANSCRIPT_HEAD_STEP_BYTES) {
          const toRead = targetBytes - totalRead
          if (toRead <= 0) break
          const chunk = Buffer.allocUnsafe(toRead)
          let chunkRead = 0
          while (chunkRead < toRead) {
            const { bytesRead } = await handle.read(chunk, chunkRead, toRead - chunkRead, totalRead + chunkRead)
            if (bytesRead === 0) break
            chunkRead += bytesRead
          }
          if (chunkRead > 0) {
            chunks.push(chunkRead === toRead ? chunk : chunk.subarray(0, chunkRead))
            totalRead += chunkRead
          }
          head = chunks.length === 1 ? chunks[0]!.toString('utf8') : Buffer.concat(chunks, totalRead).toString('utf8')
          if (!head.trimStart().startsWith('{')) {
            return { kind: 'unreadable' }
          }
          if (head.includes(MESSAGES_KEY_MARKER) || chunkRead < toRead) {
            break
          }
        }
      } finally {
        await handle.close()
      }
    } catch (error) {
      // A session whose first turn never reached a snapshot exists only as its
      // journal; the full load can still answer for it.
      if (isMissing(error) && await this.hasEventLog(sessionId)) return { kind: 'truncated' }
      return { kind: 'unreadable' }
    }
    return this.parseHeader(head, sessionId)
  }

  /**
   * Read a compact, `mtime+size`-validated header for session listings.
   * Strips bulky non-listing metadata keys (`file_reads`, `compaction_history`,
   * subagent snapshots) before caching in a bounded LRU so listing thousands
   * of sessions stays fast and never pins megabytes of metadata in RAM.
   */
  async readListingHeader(
    sessionId: string,
    hint?: Pick<DaemonTranscriptEntry, 'modifiedAtMillis' | 'sizeBytes'>,
  ): Promise<DaemonTranscriptHeaderResult> {
    if (hint) {
      const cached = this.listingHeaderCache.get(sessionId)
      if (cached && cached.modifiedAtMillis === hint.modifiedAtMillis && cached.sizeBytes === hint.sizeBytes) {
        this.listingHeaderCache.delete(sessionId)
        this.listingHeaderCache.set(sessionId, cached)
        return cached.result
      }
    }
    const rawResult = await this.readHeader(sessionId)
    const compactResult: DaemonTranscriptHeaderResult = rawResult.kind === 'header'
      ? {
          kind: 'header',
          header: {
            ...rawResult.header,
            metadata: compactListingMetadata(rawResult.header.metadata),
          },
        }
      : rawResult
    if (hint) {
      this.listingHeaderCache.delete(sessionId)
      this.listingHeaderCache.set(sessionId, {
        modifiedAtMillis: hint.modifiedAtMillis,
        sizeBytes: hint.sizeBytes,
        result: compactResult,
      })
      while (this.listingHeaderCache.size > MAX_LISTING_HEADER_CACHE) {
        const oldest = this.listingHeaderCache.keys().next().value
        if (oldest === undefined) break
        this.listingHeaderCache.delete(oldest)
      }
    }
    return compactResult
  }

  /** Enumerate transcript files by `stat` alone, newest modification first. */
  async listEntries(): Promise<DaemonTranscriptEntry[]> {
    let entries: string[]
    try {
      entries = await readdir(this.directory)
    } catch {
      return []
    }
    const zstIds = new Set(entries.filter(entry => entry.endsWith('.json.zst')).map(entry => basename(entry, '.json.zst')))
    const jsonIds = new Set(entries.filter(entry => entry.endsWith('.json')).map(entry => basename(entry, '.json')))
    const snapshots = new Set([...zstIds, ...jsonIds])
    // A journal with no snapshot beside it is a session whose first turn never
    // finished saving; it lists through its journal until the first save.
    const orphanedJournals = entries
      .filter(entry => entry.endsWith('.jsonl') && !snapshots.has(basename(entry, '.jsonl')))
      .map(entry => basename(entry, '.jsonl'))
      .filter(looksLikeSessionId)
    const stats = await Promise.all(
      [...[...snapshots].filter(looksLikeSessionId).map(sessionId => ({ sessionId, orphaned: false, compressed: zstIds.has(sessionId) })),
        ...orphanedJournals.map(sessionId => ({ sessionId, orphaned: true, compressed: false }))]
        .map(async ({ sessionId, orphaned, compressed }): Promise<DaemonTranscriptEntry | undefined> => {
          const path = orphaned
            ? this.journalPathFor(sessionId)
            : compressed
              ? this.zstdPathFor(sessionId)
              : this.pathFor(sessionId)
          try {
            const info = await stat(path)
            return { modifiedAtMillis: info.mtimeMs, path, sessionId, sizeBytes: info.size }
          } catch {
            return undefined
          }
        }),
    )
    return stats
      .filter((entry): entry is DaemonTranscriptEntry => entry !== undefined)
      .sort((left, right) => right.modifiedAtMillis - left.modifiedAtMillis)
  }

  /**
   * Keep a live copy that lost a save conflict before the daemon drops it.
   *
   * The daemon evicts a session whose save conflicts with disk and reloads
   * the disk copy. When the disk copy is the stale one, that eviction threw
   * away every message since — a remote session lost an hour of work and
   * reopened as it stood before its last compaction. The copy lands beside
   * the transcripts, outside the listing, so it can be restored by hand.
   */
  async preserveDivergent(sessionId: string, record: Record<string, unknown>, reason: string): Promise<string> {
    const directory = join(this.directory, 'divergent')
    await mkdir(directory, { recursive: true })
    const path = join(directory, `${sessionId}-${new Date().toISOString().replace(/[:.]/g, '-')}.json`)
    await atomicJsonWrite(path, { ...record, session_id: sessionId, divergent_reason: reason, preserved_at: new Date().toISOString() })
    return path
  }

  /** Sidecar holding messages persisted since the last full save. */
  journalPathFor(sessionId: string): string {
    return `${this.pathFor(sessionId)}l`
  }

  /**
   * Append one message to the crash journal.
   *
   * A plain append with no fsync: the point is to survive a process crash for
   * the price of a `write(2)`, not to survive power loss. A torn final line is
   * expected and is discarded on replay.
   */
  async appendMessage(sessionId: string, message: RawMessage, index: number, cwd?: string): Promise<void> {
    await this.appendEvent(sessionId, identity => transcriptMessageAppendedEvent(sessionId, index, message, identity, cwd))
  }

  /** Append any typed session event with one lock-authorized identity. */
  async appendEvent(
    sessionId: string,
    create: (identity: TranscriptEventIdentity) => TranscriptEvent,
  ): Promise<TranscriptEvent> {
    return this.serializeTranscriptWrite(sessionId, async () => {
      const path = this.journalPathFor(sessionId)
      await mkdir(dirname(path), { recursive: true })
      const identity = { eventId: crypto.randomUUID(), sequence: await this.nextEventSequence(sessionId) }
      const event = create(identity)
      if (event.sessionId !== sessionId || event.eventId !== identity.eventId || event.sequence !== identity.sequence) {
        throw new ValidationError('transcript_event', 'event factory must preserve its allocated session identity')
      }
      await appendFile(path, encodeTranscriptEvent(event), 'utf8')
      return event
    })
  }

  /**
   * A journal-append callback for a message-producing loop.
   *
   * Handed out as a plain function so the streaming library never imports
   * daemon storage, and swallowing so a failing sidecar can never abort the
   * turn whose durability it exists to improve.
   */
  journalAppender(sessionId: string, cwd?: string): TranscriptMessageJournalAppend {
    return (message, index) => {
      void this.appendMessage(sessionId, message, index, cwd).catch((error: unknown) => {
        console.warn(`Could not journal message ${index} of session ${sessionId}: ${errorText(error)}`)
      })
    }
  }

  async save(
    transcript: DaemonTranscript,
    options: TranscriptSaveOptions = {
      mode: 'append',
      expectedGeneration: transcript.generation ?? 0,
      expectedMessageCount: transcript.messages.length,
    },
  ): Promise<void> {
    readGoalWake(transcript.metadata, transcript.sessionId)
    if (!transcriptHasHistory(transcript)) {
      // Never delete a persisted transcript as a side effect of saving an
      // empty in-memory session. Several paths can briefly hold an empty
      // session bound to a persisted id (a failed or skipped resume, a stale
      // duplicate copy, an undo down to zero turns), and one routine save —
      // after a turn, on `/save`, or during the shutdown flush — would
      // otherwise erase the on-disk history silently. Deletion stays
      // explicit through remove().
      return
    }
    return this.serializeTranscriptWrite(transcript.sessionId, async () => {
      const persisted = await this.readPersistedStateForSave(transcript.sessionId, options.expectedGeneration)
      if (persisted.generation !== options.expectedGeneration
        && JSON.stringify(persisted.contextControls ?? null) !== JSON.stringify(transcript.metadata.context_controls ?? null)) {
        throw new ValidationError('context_controls', 'changed in another writer; reload the session before saving', options.expectedGeneration)
      }
      const messages = this.resolveMessages(transcript, options, persisted)
      const generation = persisted.generation + 1
      const inheritedOffset = Math.max(persisted.eventLogOffset, transcript.eventLogOffset ?? 0)
      // Keep the journal until snapshot and journal reclamation can be committed
      // together. Clearing it first loses recovered messages if this save fails.
      //
      // An append that merged another writer's history cannot vouch for that
      // writer's journal rows, so only a save against the generation it read
      // may cover the log. Leaving the watermark behind after an ordinary
      // turn-end save forced every later crash recovery onto the anchor
      // search, which fails whenever the snapshot's last message was never
      // journalled (a steer saved for the next turn, a failed setup's prompt).
      const coversEventLog = (options.coversEventLog ?? options.mode === 'rewrite')
        && persisted.generation === options.expectedGeneration
      const coveredOffset = coversEventLog
        ? await this.eventLogSize(transcript.sessionId)
        : inheritedOffset
      const path = this.pathFor(transcript.sessionId)
      const zstPath = this.zstdPathFor(transcript.sessionId)
      const sidecarPath = sidecarPathFor(path)
      // Growing metadata (agents, goal history, workflow runs) is stored once
      // per element in the sidecar. Its new elements must be durable before a
      // transcript that names them exists, so they are appended first.
      const split = splitMetadata(transcript.metadata)
      await this.sidecars.append(sidecarPath, split.entries)
      const updatedAt = transcript.updatedAt || new Date().toISOString()
      const finalRecord = recordWithSidecar(
        daemonTranscriptRecord({ ...transcript, updatedAt, generation, eventLogOffset: coveredOffset, messages }),
        split,
      )
      if (this.compressSnapshots) {
        const zstdHeader: ZstdTranscriptHeader = {
          v: 3,
          session_id: transcript.sessionId,
          key: transcript.key,
          agent_id: transcript.agentId,
          cwd: transcript.cwd,
          workspace: transcript.workspace,
          updated_at: updatedAt,
          generation,
          event_log_offset: coveredOffset,
          turn_count: transcript.turnCount,
          message_count: messages.length,
          ...(transcript.metadata.context_controls !== undefined ? { context_controls: transcript.metadata.context_controls } : {}),
          metadata: compactListingMetadata(transcript.metadata),
        }
        await atomicBinaryWrite(zstPath, encodeZstdTranscript(finalRecord, zstdHeader))
        await rm(path, { force: true })
      } else {
        await atomicJsonWrite(path, finalRecord)
        await rm(zstPath, { force: true })
      }
      if (this.reclaimCoveredJournal && coversEventLog && coveredOffset > 0) {
        // Snapshot is already durably fsynced and renamed; unlink the covered
        // crash journal so multi-compaction sessions never leave 50-130 MiB
        // `.jsonl` files behind. Any subsequent turn starts a fresh journal.
        await rm(this.journalPathFor(transcript.sessionId), { force: true }).catch(() => undefined)
      }
      // Superseded versions (an agent's earlier progress) are reclaimed only
      // once the transcript naming the live set is on disk.
      await this.sidecars.compact(sidecarPath, new Set(split.entries.keys())).catch((error: unknown) => {
        console.warn(`Could not compact the metadata of session ${transcript.sessionId}: ${errorText(error)}`)
      })
      // The snapshot above covers only events the caller actually loaded into
      // `messages`. Events appended concurrently or after that load remain
      // beyond its inherited byte watermark and replay on the next resume.
      this.listingHeaderCache.delete(transcript.sessionId)
      options.onSavedGeneration?.(generation)
    })
  }

  /**
   * Load one transcript the way a listing needs it: bound to the slot key
   * stored on disk rather than to a caller's resume id.
   *
   * `load` deliberately does the opposite, because a resume must never adopt a
   * stale slot key.
   */
  async loadForListing(sessionId: string): Promise<DaemonTranscript | undefined> {
    const raw = await this.readReplayedRecord(sessionId)
    if (raw === undefined) return undefined
    const workspaceRoot = this.workspaceRoot
    return normalizeDaemonTranscript(raw, {
      currentProjectDirectory: this.currentProjectDirectory,
      requestedSessionKey: isRecord(raw) ? stringValue(raw.key) || sessionId : sessionId,
      ...(workspaceRoot ? { workspaceRoot } : {}),
    })
  }

  /**
   * Fully parse every transcript in the directory.
   *
   * Costs one full read, parse and resume repair per file, so callers that
   * only render a bounded number of rows should walk `listEntries` and
   * `readHeader` instead.
   */
  async list(): Promise<DaemonTranscript[]> {
    const entries = await this.listEntries()
    const transcripts = await Promise.all(entries.map(entry => this.loadForListing(entry.sessionId)))
    return transcripts
      .filter((transcript): transcript is DaemonTranscript => transcript !== undefined && transcriptHasHistory(transcript))
      .sort((left, right) => timestampMillis(right.updatedAt) - timestampMillis(left.updatedAt))
  }

  /** Inspect event-log integrity without mutating persisted history. */
  async inspectEventLog(sessionId: string): Promise<
    | { readonly kind: 'inspected'; readonly report: TranscriptEventInspection }
    | { readonly kind: 'missing'; readonly sessionId: string }
  > {
    let bytes: Uint8Array
    try {
      bytes = await readFile(this.journalPathFor(sessionId))
    } catch (error) {
      if (isMissing(error)) return { kind: 'missing', sessionId }
      throw error
    }
    return { kind: 'inspected', report: inspectTranscriptEventLog(bytes, sessionId) }
  }

  /** Remove one persisted transcript by its canonical resume id. */
  async remove(sessionId: string): Promise<boolean> {
    return this.serializeTranscriptWrite(sessionId, async () => {
      this.listingHeaderCache.delete(sessionId)
      const path = this.pathFor(sessionId)
      const zstPath = this.zstdPathFor(sessionId)
      // An orphaned journal would resurrect the deleted history the next time
      // this id is opened, so it goes with the snapshot. A journal alone is a
      // session too (one whose first turn never saved), so removing it counts.
      const hadJournal = await this.hasEventLog(sessionId)
      await rm(this.journalPathFor(sessionId), { force: true })
      await this.sidecars.remove(sidecarPathFor(path))
      // Also clean up pre-compaction archives so deleted sessions leave zero orphans.
      const precompactBase = `${path.replace(/\.json$/u, '')}.precompact.jsonl`
      await rm(precompactBase, { force: true })
      await rm(`${precompactBase}.zst`, { force: true })
      let removedSnapshot = false
      for (const candidate of [zstPath, path]) {
        try {
          await rm(candidate)
          removedSnapshot = true
        } catch (error) {
          if (!isMissing(error)) throw error
        }
      }
      return removedSnapshot || hadJournal
    })
  }

  pathFor(sessionId: string): string {
    if (!looksLikeSessionId(sessionId)) {
      throw new ValidationError('session_id', 'must be an 8-32 character hexadecimal resume ID', sessionId)
    }
    return resolve(this.directory, `${sessionId}.json`)
  }

  zstdPathFor(sessionId: string): string {
    if (!looksLikeSessionId(sessionId)) {
      throw new ValidationError('session_id', 'must be an 8-32 character hexadecimal resume ID', sessionId)
    }
    return resolve(this.directory, `${sessionId}.json.zst`)
  }

  /**
   * Safely compact an existing legacy `.json` transcript into Zstd-3 `.json.zst`
   * and reclaim its fully-covered `.jsonl` crash journal, under the per-session lock.
   */
  async compactTranscriptOnDisk(sessionId: string): Promise<{ readonly bytesBefore: number; readonly bytesAfter: number; readonly compacted: boolean }> {
    return this.serializeTranscriptWrite(sessionId, async () => {
      const jsonPath = this.pathFor(sessionId)
      const zstPath = this.zstdPathFor(sessionId)
      const journalPath = this.journalPathFor(sessionId)
      const jsonInfo = await stat(jsonPath).catch(() => undefined)
      const zstInfo = await stat(zstPath).catch(() => undefined)
      const journalInfo = await stat(journalPath).catch(() => undefined)
      const bytesBefore = (jsonInfo?.size ?? 0) + (zstInfo?.size ?? 0) + (journalInfo?.size ?? 0)

      let raw: unknown
      let converted = false
      if (jsonInfo?.isFile()) {
        try {
          raw = decodeTranscriptBuffer(await readFile(jsonPath))
        } catch {
          return { bytesBefore, bytesAfter: bytesBefore, compacted: false }
        }
        if (!isRecord(raw)) return { bytesBefore, bytesAfter: bytesBefore, compacted: false }
        const metadata = isRecord(raw.metadata) ? raw.metadata : {}
        const zstdHeader: ZstdTranscriptHeader = {
          v: 3,
          session_id: stringValue(raw.session_id) || sessionId,
          key: stringValue(raw.key) || sessionId,
          agent_id: stringValue(raw.agent_id) || 'default',
          cwd: stringValue(raw.cwd) || stringValue(raw.project_dir) || this.currentProjectDirectory,
          workspace: stringValue(raw.workspace) || '',
          updated_at: stringValue(raw.updated_at) || new Date(jsonInfo.mtimeMs).toISOString(),
          generation: integerValue(raw.generation),
          event_log_offset: optionalNonNegativeInteger(raw.event_log_offset) ?? 0,
          turn_count: integerValue(raw.turn_count),
          message_count: Array.isArray(raw.messages) ? raw.messages.length : integerValue(raw.message_count),
          ...(metadata.context_controls !== undefined ? { context_controls: metadata.context_controls } : {}),
          metadata: compactListingMetadata(metadata),
        }
        await atomicBinaryWrite(zstPath, encodeZstdTranscript(raw, zstdHeader))
        await utimes(zstPath, new Date(jsonInfo.atimeMs), new Date(jsonInfo.mtimeMs)).catch(() => undefined)
        await rm(jsonPath, { force: true })
        this.listingHeaderCache.delete(sessionId)
        converted = true
      }

      // Reclaim covered `.jsonl` crash journal if snapshot offset >= journal size.
      let journalReclaimed = false
      if (journalInfo?.isFile() && journalInfo.size > 0) {
        const header = await readZstdSkippableHeader(zstPath)
        const coveredOffset = header?.event_log_offset
          ?? (isRecord(raw) ? optionalNonNegativeInteger(raw.event_log_offset) ?? 0 : 0)
        if (coveredOffset >= journalInfo.size) {
          await rm(journalPath, { force: true }).catch(() => undefined)
          journalReclaimed = true
        }
      }

      const nextZst = await stat(zstPath).catch(() => undefined)
      const nextJson = await stat(jsonPath).catch(() => undefined)
      const nextJournal = await stat(journalPath).catch(() => undefined)
      const bytesAfter = (nextZst?.size ?? 0) + (nextJson?.size ?? 0) + (nextJournal?.size ?? 0)
      return { bytesBefore, bytesAfter, compacted: converted || journalReclaimed }
    })
  }

  private async resolveSnapshotPath(sessionId: string): Promise<string | undefined> {
    for (const candidate of [this.zstdPathFor(sessionId), this.pathFor(sessionId)]) {
      const info = await stat(candidate).catch(() => undefined)
      if (info?.isFile()) return candidate
    }
    return undefined
  }

  private headerFromZstd(header: ZstdTranscriptHeader, sessionId: string): DaemonTranscriptHeaderResult {
    const cwdRaw = header.cwd || this.currentProjectDirectory
    return {
      kind: 'header',
      header: {
        agentId: header.agent_id || 'default',
        cwd: normalizeProjectDirectory(cwdRaw, this.currentProjectDirectory, this.workspaceRoot),
        key: header.key || sessionId,
        messageCount: integerValue(header.message_count),
        metadata: isRecord(header.metadata) ? header.metadata : {},
        sessionId: header.session_id || sessionId,
        turnCount: integerValue(header.turn_count),
        updatedAt: header.updated_at || '',
      },
    }
  }

  /**
   * The persisted record with its uncovered journal spliced on, or undefined
   * when there is neither a readable snapshot nor journalled history.
   *
   * A session's first snapshot is written only once its first turn ends: the
   * store refuses to persist history without a reply, and a runner-managed
   * turn leaves the session empty until then. A crash, quit or restart during
   * that first turn — which a goal round can keep running for hours — left the
   * prompt and all completed work in a journal nothing read, and the session
   * vanished. With no snapshot, the journal alone is the record.
   */
  private async readReplayedRecord(sessionId: string): Promise<unknown> {
    const sidecarPath = sidecarPathFor(this.pathFor(sessionId))
    let raw: unknown
    let orphaned = false
    // Reads take no lock. A writer can compact the sidecar between our read
    // of an older transcript and our read of the sidecar, so a transcript
    // whose records are missing is read once more: the second read sees the
    // transcript that matches the compacted sidecar.
    for (let attempt = 0; ; attempt += 1) {
      orphaned = false
      try {
        const snapshotPath = await this.resolveSnapshotPath(sessionId)
        if (!snapshotPath) {
          if (!(await this.hasEventLog(sessionId))) return undefined
          raw = { session_id: sessionId, messages: [] }
          orphaned = true
        } else {
          raw = decodeTranscriptBuffer(await readFile(snapshotPath))
        }
      } catch (error) {
        if (!isMissing(error) || !(await this.hasEventLog(sessionId))) return undefined
        raw = { session_id: sessionId, messages: [] }
        orphaned = true
      }
      if (!isRecord(raw)) break
      const missing = await joinMetadataSidecar(raw, sidecarPath, this.sidecars)
      if (missing === 0) break
      if (attempt >= 1) {
        console.warn(`Session ${sessionId} references ${missing} metadata record(s) missing from ${sidecarPath}`)
        break
      }
    }
    // Replay before normalization so journalled messages go through the same
    // resume repair as persisted ones: a crash between two tool calls leaves
    // an unanswered call in the journal exactly as it would in the snapshot.
    await this.replayMessageJournal(sessionId, raw)
    if (orphaned && isRecord(raw) && Array.isArray(raw.messages) && raw.messages.length === 0) return undefined
    return raw
  }

  private async hasEventLog(sessionId: string): Promise<boolean> {
    try {
      return (await stat(this.journalPathFor(sessionId))).isFile()
    } catch (error) {
      if (isMissing(error)) return false
      throw error
    }
  }

  /**
   * Read only the persisted header (generation, event_log_offset, metadata)
   * without reading or parsing the `messages` array. Returns `fallback` when
   * the file was written compactly, pre-hoist, or exceeds the head window.
   */
  private async readPersistedHeader(
    sessionId: string,
  ): Promise<
    | { readonly kind: 'missing' }
    | { readonly kind: 'header'; readonly eventLogOffset: number; readonly generation: number; readonly contextControls?: unknown }
    | { readonly kind: 'fallback' }
  > {
    const zstHeader = await readZstdSkippableHeader(this.zstdPathFor(sessionId))
    if (zstHeader && typeof zstHeader.generation === 'number' && Number.isFinite(zstHeader.generation)) {
      return {
        kind: 'header',
        eventLogOffset: optionalNonNegativeInteger(zstHeader.event_log_offset) ?? 0,
        generation: integerValue(zstHeader.generation),
        ...(zstHeader.context_controls !== undefined ? { contextControls: zstHeader.context_controls } : {}),
      }
    }
    let head = ''
    try {
      const handle = await open(this.pathFor(sessionId), 'r')
      try {
        let totalRead = 0
        const chunks: Buffer[] = []
        for (const targetBytes of TRANSCRIPT_HEAD_STEP_BYTES) {
          const toRead = targetBytes - totalRead
          if (toRead <= 0) break
          const chunk = Buffer.allocUnsafe(toRead)
          let chunkRead = 0
          while (chunkRead < toRead) {
            const { bytesRead } = await handle.read(chunk, chunkRead, toRead - chunkRead, totalRead + chunkRead)
            if (bytesRead === 0) break
            chunkRead += bytesRead
          }
          if (chunkRead > 0) {
            chunks.push(chunkRead === toRead ? chunk : chunk.subarray(0, chunkRead))
            totalRead += chunkRead
          }
          head = chunks.length === 1 ? chunks[0]!.toString('utf8') : Buffer.concat(chunks, totalRead).toString('utf8')
          if (!head.trimStart().startsWith('{')) {
            return { kind: 'fallback' }
          }
          if (head.includes(MESSAGES_KEY_MARKER) || chunkRead < toRead) {
            break
          }
        }
      } finally {
        await handle.close()
      }
    } catch (error) {
      if (isMissing(error)) return { kind: 'missing' }
      return { kind: 'fallback' }
    }
    const marker = head.indexOf(MESSAGES_KEY_MARKER)
    if (marker < 0) return { kind: 'fallback' }
    let raw: unknown
    try {
      raw = JSON.parse(`${head.slice(0, marker)}\n  "message_count_probe": 0\n}`) as unknown
    } catch {
      return { kind: 'fallback' }
    }
    if (!isRecord(raw) || typeof raw.generation !== 'number' || !Number.isFinite(raw.generation)) {
      return { kind: 'fallback' }
    }
    return {
      kind: 'header',
      eventLogOffset: optionalNonNegativeInteger(raw.event_log_offset) ?? 0,
      generation: integerValue(raw.generation),
      ...(isRecord(raw.metadata) && raw.metadata.context_controls !== undefined
        ? { contextControls: raw.metadata.context_controls }
        : {}),
    }
  }

  /**
   * Fast-path persistence check for save(): when the header's generation
   * matches `expectedGeneration`, `resolveMessages()` returns `transcript.messages`
   * untouched and never inspects `persisted.messages` — avoiding a full-file
   * read and `JSON.parse()` of multi-megabyte session histories.
   */
  private async readPersistedStateForSave(
    sessionId: string,
    expectedGeneration: number,
  ): Promise<{ readonly eventLogOffset: number; readonly generation: number; readonly messages: readonly RawMessage[]; readonly contextControls?: unknown }> {
    const fast = await this.readPersistedHeader(sessionId)
    if (fast.kind === 'missing') {
      this.onSaveReadMode?.('missing')
      return { eventLogOffset: 0, generation: 0, messages: [] }
    }
    if (fast.kind === 'header' && fast.generation === expectedGeneration) {
      this.onSaveReadMode?.('header')
      return {
        eventLogOffset: fast.eventLogOffset,
        generation: fast.generation,
        messages: [],
        ...(fast.contextControls === undefined ? {} : { contextControls: fast.contextControls }),
      }
    }
    this.onSaveReadMode?.('full')
    return this.readPersistedState(sessionId)
  }

  private async readPersistedState(
    sessionId: string,
  ): Promise<{ readonly eventLogOffset: number; readonly generation: number; readonly messages: readonly RawMessage[]; readonly contextControls?: unknown }> {
    try {
      const snapshotPath = await this.resolveSnapshotPath(sessionId)
      if (!snapshotPath) return { eventLogOffset: 0, generation: 0, messages: [] }
      const raw = decodeTranscriptBuffer(await readFile(snapshotPath))
      return {
        eventLogOffset: isRecord(raw) ? optionalNonNegativeInteger(raw.event_log_offset) ?? 0 : 0,
        generation: isRecord(raw) ? integerValue(raw.generation) : 0,
        messages: isRecord(raw) && Array.isArray(raw.messages) ? raw.messages.filter(isRecord) : [],
        contextControls: isRecord(raw) && isRecord(raw.metadata) ? raw.metadata.context_controls : undefined,
      }
    } catch (error) {
      if (isMissing(error)) return { eventLogOffset: 0, generation: 0, messages: [] }
      throw error
    }
  }

  private resolveMessages(
    transcript: DaemonTranscript,
    options: TranscriptSaveOptions,
    persisted: { readonly generation: number; readonly messages: readonly RawMessage[] },
  ): readonly RawMessage[] {
    if (persisted.generation === options.expectedGeneration) return transcript.messages
    if (options.mode === 'rewrite') {
      throw new ValidationError('transcript_generation', 'stale rewrite conflicts with persisted history', options.expectedGeneration)
    }
    const baseCount = options.expectedMessageCount ?? transcript.messages.length
    // Both sides are compared after the same resume repair: a loaded
    // transcript has provider markers stripped from assistant content, so a
    // raw persisted prefix differs from it cosmetically while meaning the
    // same history. Stringifying raw bytes here used to fabricate divergent
    // append conflicts for legitimate marker-stripped resumes.
    if (baseCount > transcript.messages.length || !messagesEqual(
      normalizedPrefix(transcript.messages.slice(0, baseCount)),
      normalizedPrefix(persisted.messages.slice(0, baseCount)),
    )) {
      throw new ValidationError('transcript_generation', 'divergent append conflicts with persisted history', options.expectedGeneration)
    }
    const suffix = transcript.messages.slice(baseCount)
    if (suffix.length === 0) return persisted.messages
    return [...persisted.messages, ...suffix]
  }

  /**
   * Allocate the next journal sequence by reading the tail, not the whole log.
   *
   * This used to read and JSON-parse the entire journal on every append, so
   * journalling a session was quadratic in its own length and a long chat
   * re-parsed a growing sidecar on every single message. The log is append-only
   * with monotonic sequences, so the highest one is in the last complete line;
   * a bounded tail read answers the same question in constant time.
   *
   * Deliberately still reading from disk rather than caching in memory: the
   * journal is a crash-recovery artifact and another writer on the same file
   * must not be allocated a colliding sequence. The full-log fallback covers a
   * final line torn by a crash mid-append, and a window too small to hold one
   * complete record.
   */
  private async nextEventSequence(sessionId: string): Promise<number> {
    const path = this.journalPathFor(sessionId)
    let size: number
    try {
      size = (await stat(path)).size
    } catch (error) {
      if (isMissing(error)) return 1
      throw error
    }
    if (size === 0) return 1

    const window = Math.min(size, NEXT_SEQUENCE_TAIL_BYTES)
    const handle = await open(path, 'r')
    let tail: Buffer
    try {
      tail = Buffer.alloc(window)
      await handle.read(tail, 0, window, size - window)
    } finally {
      await handle.close()
    }
    const highest = highestSequenceIn(tail, sessionId, window < size)
    if (highest !== undefined) return highest + 1

    // Nothing usable in the tail: fall back to the exhaustive read this
    // replaced, so a damaged or unexpectedly shaped log still allocates safely.
    const contents = await readFile(path)
    const decoded = readTranscriptEventRecords(contents, sessionId)
    let maximum = 0
    for (const event of decoded.events) {
      if (event.sequence !== undefined) maximum = Math.max(maximum, event.sequence)
    }
    return maximum + 1
  }

  private async eventLogSize(sessionId: string): Promise<number> {
    try {
      return (await stat(this.journalPathFor(sessionId))).size
    } catch (error) {
      if (isMissing(error)) return 0
      throw error
    }
  }

  private async serializeTranscriptWrite<T>(sessionId: string, operation: () => Promise<T>): Promise<T> {
    const key = this.pathFor(sessionId)
    const previous = transcriptWrites.get(key) ?? Promise.resolve()
    let release!: () => void
    const current = new Promise<void>(resolveOperation => { release = resolveOperation })
    transcriptWrites.set(key, current)
    await previous.catch(() => undefined)
    try {
      return await withFileLock(`${key}.lock`, operation, {
        staleMs: this.lockStaleMs,
        waitMs: this.lockWaitMs,
      })
    } finally {
      release()
      if (transcriptWrites.get(key) === current) transcriptWrites.delete(key)
    }
  }

  private parseHeader(head: string, sessionId: string): DaemonTranscriptHeaderResult {
    if (!head.trimStart().startsWith('{')) {
      return { kind: 'unreadable' }
    }
    const marker = head.indexOf(MESSAGES_KEY_MARKER)
    if (marker < 0) {
      return { kind: 'truncated' }
    }
    // The cut always lands right after a `{` or a `,`, so one synthetic member
    // closes the object into parseable JSON.
    let raw: unknown
    try {
      raw = JSON.parse(`${head.slice(0, marker)}\n  "message_count_probe": 0\n}`) as unknown
    } catch {
      return { kind: 'unreadable' }
    }
    if (!isRecord(raw) || typeof raw.message_count !== 'number') {
      // Written before the summary fields were hoisted above `messages`: the
      // metadata and turn count are still behind the history.
      return { kind: 'truncated' }
    }
    return {
      kind: 'header',
      header: {
        agentId: stringValue(raw.agent_id) || 'default',
        cwd: normalizeProjectDirectory(
          stringValue(raw.cwd) || stringValue(raw.project_dir) || this.currentProjectDirectory,
          this.currentProjectDirectory,
          this.workspaceRoot,
        ),
        key: stringValue(raw.key) || sessionId,
        messageCount: integerValue(raw.message_count),
        metadata: isRecord(raw.metadata) ? raw.metadata : {},
        sessionId: stringValue(raw.session_id) || sessionId,
        turnCount: integerValue(raw.turn_count),
        updatedAt: stringValue(raw.updated_at),
      },
    }
  }

  /** Splice uncovered append-only message events onto a freshly parsed snapshot. */
  private async replayMessageJournal(sessionId: string, raw: unknown): Promise<void> {
    if (!isRecord(raw) || !Array.isArray(raw.messages)) return
    const journalPath = this.journalPathFor(sessionId)
    let fileSize: number
    try {
      fileSize = (await stat(journalPath)).size
    } catch {
      return
    }
    if (fileSize === 0) return
    const offset = optionalNonNegativeInteger(raw.event_log_offset) ?? 0
    const safeOffset = offset <= fileSize ? offset : 0
    // Common case: snapshot already covers the entire event log. Skip reading
    // what can be a 50-130 MiB `.jsonl` file into RAM just to slice 0 bytes.
    if (safeOffset >= fileSize) return
    const remaining = fileSize - safeOffset
    let slice: Buffer
    try {
      const handle = await open(journalPath, 'r')
      try {
        const buffer = Buffer.allocUnsafe(remaining)
        let totalRead = 0
        while (totalRead < remaining) {
          const { bytesRead } = await handle.read(buffer, totalRead, remaining - totalRead, safeOffset + totalRead)
          if (bytesRead === 0) break
          totalRead += bytesRead
        }
        slice = totalRead === remaining ? buffer : buffer.subarray(0, totalRead)
      } finally {
        await handle.close()
      }
    } catch {
      return
    }
    if (slice.byteLength === 0) return
    const decoded = readTranscriptEventRecords(slice, sessionId, safeOffset)

    const appends = decoded.records.flatMap(record => record.event.type === 'message_appended'
      ? [{ index: record.event.index, endOffset: record.endOffset, message: record.event.message, cwd: record.event.cwd }]
      : [])
    const start = journalContinuation(appends, raw.messages as RawMessage[])
    if (start < 0) return

    // Indexes are absolute positions in the message list. The watermark moves
    // only through the contiguous records actually projected into messages;
    // gaps, malformed lines, and torn tails stay uncovered for later repair.
    const base = raw.messages.length
    let next = base
    let replayed = 0
    let coveredOffset = safeOffset
    let cwd: string | undefined
    for (const record of appends.slice(start)) {
      if (record.index === next) {
        raw.messages.push(storedMessage(record.message))
        cwd = record.cwd ?? cwd
        coveredOffset = record.endOffset
        replayed += 1
        next += 1
        continue
      }
      // The first durable append for an index wins. A retry cannot rewrite
      // logical history merely by appending another row with the same index.
      if (record.index >= base && record.index < next) continue
      // A gap, or indexes restarting lower: that is a later compaction
      // generation, which this snapshot is not the base of.
      break
    }
    // A record with no directory of its own (a journal with no snapshot) takes
    // the one its messages were written in. Left blank, it fell back to the
    // daemon's default project: listed under the wrong workspace and rebound
    // to whichever directory opened it.
    if (cwd && !stringValue(raw.cwd) && !stringValue(raw.project_dir)) raw.cwd = cwd
    if (replayed > 0) {
      raw.event_log_offset = coveredOffset
      console.warn(`Recovered ${replayed} unsaved message(s) for session ${sessionId} from its event log`)
    }
  }
}

/**
 * Where, in the journal's message appends, the snapshot's history continues;
 * -1 when nothing provably does.
 *
 * The journal is never truncated, and compaction restarts message indexes
 * lower, so one index names a different message in every compaction
 * generation. Taking the first append at each index past the snapshot's end
 * spliced messages from older generations onto the compacted session — a
 * restart turned a 200-message session into 384, burying the latest exchange
 * under stale turns. A continuation must instead start where the snapshot
 * provably ends: a run that begins exactly at its length when the whole
 * scanned tail lies past the covered watermark, or the newest append that
 * reproduces its last message.
 */
export function journalContinuation(
  appends: ReadonlyArray<{ readonly index: number; readonly message: RawMessage }>,
  messages: readonly RawMessage[],
): number {
  const length = messages.length
  if (!appends.length) return -1
  if (appends[0]!.index === length) return 0
  const last = messages[length - 1]
  if (!last) return -1
  for (let position = appends.length - 1; position >= 0; position -= 1) {
    const append = appends[position]!
    if (append.index === length - 1 && sameMessage(append.message, last)) return position + 1
  }
  return -1
}

/**
 * Fields the daemon adds to a stored message after the loop pushed it, and so
 * after the journal recorded it: the turn outcome, the typed text of a
 * rewritten prompt, its harness origin, a subagent checkpoint flag.
 */
const PRESENTATION_FIELDS = ['turn_outcome', 'text', 'displayText', 'origin', 'checkpoint_partial', 'xerxes_actor', 'xerxes_interaction'] as const

function withoutPresentation(message: RawMessage): RawMessage {
  const stripped = { ...message }
  for (const field of PRESENTATION_FIELDS) delete stripped[field]
  return stripped
}

/**
 * A journalled loop message in the shape a stored transcript holds it.
 *
 * The loop keeps a prompt's typed text as `displayText`; the transcript stores
 * it as `text`, and only `text` is read back when a session resumes.
 */
function storedMessage(message: RawMessage): RawMessage {
  if (message.role !== 'user' || typeof message.displayText !== 'string') return { ...message }
  const { displayText, ...rest } = message
  return { ...rest, text: displayText }
}

/**
 * One logical message, allowing for the marker stripping a resume applies and
 * for the presentation fields only the stored copy carries. Comparing those
 * fields made every turn-end snapshot unmatchable — its last message carries a
 * turn outcome its journal row never had — so a crash lost the running turn.
 */
function sameMessage(journalled: RawMessage, stored: RawMessage): boolean {
  const left = withoutPresentation(journalled)
  const right = withoutPresentation(stored)
  if (JSON.stringify(left) === JSON.stringify(right)) return true
  if (left.role !== right.role) return false
  // A tool call ID names exactly one invocation and its result.
  if (left.role === 'tool' && typeof left.tool_call_id === 'string') return left.tool_call_id === right.tool_call_id
  const calls = (message: RawMessage): string => (Array.isArray(message.tool_calls) ? message.tool_calls : [])
    .map(call => isRecord(call) ? String(call.id ?? '') : '').join('\n')
  if (calls(left) || calls(right)) return calls(left) === calls(right)
  return messagesEqual(normalizedPrefix([left]), normalizedPrefix([right]))
}

function messagesEqual(left: readonly RawMessage[], right: readonly RawMessage[]): boolean {
  return left.length === right.length
    && left.every((message, index) => JSON.stringify(message) === JSON.stringify(right[index]))
}

/** Normalize a message slice through the same resume repair a load applies. */
function normalizedPrefix(messages: readonly RawMessage[]): readonly RawMessage[] {
  return repairResumedTranscript(messages).messages
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/** Tail window for sequence allocation; comfortably larger than one record. */
const NEXT_SEQUENCE_TAIL_BYTES = 64 * 1024

/**
 * Highest sequence among the complete lines in a tail buffer.
 *
 * `partialLeadingLine` drops the first line when the window starts mid-record,
 * which would otherwise be parsed as garbage. Scans from the end and returns the
 * first line that yields a sequence, so a torn final line is skipped rather than
 * treated as the answer.
 */
function highestSequenceIn(
  tail: Buffer,
  sessionId: string,
  partialLeadingLine: boolean,
): number | undefined {
  const lines = tail.toString('utf8').split('\n').filter(line => line.trim())
  const usable = partialLeadingLine ? lines.slice(1) : lines
  for (let index = usable.length - 1; index >= 0; index -= 1) {
    const decoded = readTranscriptEventRecords(new TextEncoder().encode(`${usable[index]}\n`), sessionId)
    const sequence = decoded.events[0]?.sequence
    if (sequence !== undefined) return sequence
  }
  return undefined
}

function isMissing(error: unknown): boolean {
  return typeof error === 'object'
    && error !== null
    && 'code' in error
    && (error as { readonly code?: unknown }).code === 'ENOENT'
}

export interface FileLockOptions {
  /** Owner description used in wait-timeout errors; defaults to 'transcript'. */
  readonly label?: string
  readonly staleMs: number
  readonly waitMs: number
}

interface FileLockMetadata {
  readonly createdAt: number
  readonly pid: number
  readonly token: string
}

/**
 * Exclusive cross-process lock file protocol, shared by the transcript store,
 * the SQLite session store, and agent self-memory: an exclusive `'wx'`
 * creation loop with a bounded wait deadline, stale-owner takeover based on a
 * metadata heartbeat rather than PID liveness, and token-checked cleanup so a
 * deposed owner can never delete a replacement lock.
 */
export async function withFileLock<T>(path: string, operation: () => Promise<T>, options: FileLockOptions): Promise<T> {
  await mkdir(dirname(path), { recursive: true })
  const deadline = performance.now() + options.waitMs
  for (;;) {
    const token = crypto.randomUUID()
    let handle
    try {
      handle = await open(path, 'wx')
    } catch (error) {
      if (!isAlreadyExists(error)) throw error
      await removeAbandonedLock(path, options.staleMs)
      if (performance.now() >= deadline) {
        throw new Error(`Timed out waiting for ${options.label ?? 'transcript'} lock ${path} after ${options.waitMs}ms`)
      }
      await Bun.sleep(Math.min(5, Math.max(1, deadline - performance.now())))
      continue
    }
    const metadata: FileLockMetadata = { createdAt: Date.now(), pid: process.pid, token }
    try {
      await handle.writeFile(`${JSON.stringify(metadata)}\n`, 'utf8')
    } finally {
      await handle.close()
    }
    // Age is based on a heartbeat rather than PID liveness. This handles PID
    // reuse while ensuring a genuinely active long operation is never reaped.
    const heartbeat = setInterval(() => {
      void refreshOwnedLock(path, token)
    }, Math.max(10, Math.floor(options.staleMs / 3)))
    heartbeat.unref?.()
    try {
      return await operation()
    } finally {
      clearInterval(heartbeat)
      await removeOwnedLock(path, token)
    }
  }
}

function isAlreadyExists(error: unknown): boolean {
  return typeof error === 'object'
    && error !== null
    && 'code' in error
    && (error as { readonly code?: unknown }).code === 'EEXIST'
}

async function refreshOwnedLock(path: string, token: string): Promise<void> {
  try {
    if (lockToken(await readFile(path, 'utf8')) !== token) return
    const now = new Date()
    await utimes(path, now, now)
  } catch {
    // A heartbeat is best effort. The token check in cleanup prevents this
    // owner from deleting a replacement if its lock was externally removed.
  }
}

async function removeOwnedLock(path: string, token: string): Promise<void> {
  try {
    if (lockToken(await readFile(path, 'utf8')) === token) await rm(path)
  } catch (error) {
    if (!isMissing(error)) throw error
  }
}

async function removeAbandonedLock(path: string, staleMs: number): Promise<void> {
  let observed: string
  let modifiedAt: number
  try {
    observed = await readFile(path, 'utf8')
    modifiedAt = (await stat(path)).mtimeMs
  } catch {
    return
  }
  const metadata = lockMetadata(observed)
  const lastEvidence = Math.max(modifiedAt, metadata?.createdAt ?? 0)
  if (Date.now() - lastEvidence < staleMs) return

  // Rename first so cleanup applies to the exact lock we inspected. If its
  // contents changed during inspection, put it back rather than deleting a
  // newly initialized or refreshed owner.
  const abandonedPath = `${path}.${crypto.randomUUID()}.abandoned`
  try {
    await rename(path, abandonedPath)
  } catch {
    return
  }
  try {
    if (await readFile(abandonedPath, 'utf8') !== observed) {
      try {
        await rename(abandonedPath, path)
      } catch {
        // Another contender already established a lock; retain neither a
        // misleading lock at the canonical path nor an unbounded side file.
        await rm(abandonedPath, { force: true })
      }
      return
    }
    await rm(abandonedPath, { force: true })
  } catch (error) {
    await rm(abandonedPath, { force: true })
    if (!isMissing(error)) throw error
  }
}

function lockMetadata(contents: string): FileLockMetadata | undefined {
  try {
    const value = JSON.parse(contents) as unknown
    if (!isRecord(value)
      || !Number.isSafeInteger(value.pid) || (value.pid as number) <= 0
      || typeof value.createdAt !== 'number' || !Number.isFinite(value.createdAt)
      || typeof value.token !== 'string' || value.token.length === 0) return undefined
    return { createdAt: value.createdAt, pid: value.pid as number, token: value.token }
  } catch {
    return undefined
  }
}

function lockToken(contents: string): string | undefined {
  return lockMetadata(contents)?.token
}

async function atomicJsonWrite(path: string, value: Record<string, unknown>): Promise<void> {
  await atomicTextWrite(path, `${JSON.stringify(value, null, 2)}\n`)
}

async function atomicBinaryWrite(path: string, bytes: Uint8Array): Promise<void> {
  await mkdir(dirname(path), { recursive: true })
  const temporaryPath = resolve(dirname(path), `.${basename(path)}.${crypto.randomUUID()}.tmp`)
  try {
    const handle = await open(temporaryPath, 'w')
    try {
      await handle.writeFile(bytes)
      await handle.sync()
    } finally {
      await handle.close()
    }
    await rename(temporaryPath, path)
    if (process.platform !== 'win32') {
      const directoryHandle = await open(dirname(path), 'r')
      try {
        await directoryHandle.sync()
      } finally {
        await directoryHandle.close()
      }
    }
  } catch (error) {
    await rm(temporaryPath, { force: true })
    throw error
  }
}

async function atomicTextWrite(path: string, contents: string): Promise<void> {
  await mkdir(dirname(path), { recursive: true })
  const temporaryPath = resolve(dirname(path), `.${basename(path)}.${crypto.randomUUID()}.tmp`)
  try {
    const handle = await open(temporaryPath, 'w')
    try {
      await handle.writeFile(contents, 'utf8')
      await handle.sync()
    } finally {
      await handle.close()
    }
    await rename(temporaryPath, path)
    // Directory fsync flushes the rename's directory entry on POSIX. Windows
    // cannot fsync a directory handle (EPERM); the rename itself is already
    // durable enough there, so the best-effort flush is POSIX-only.
    if (process.platform !== 'win32') {
      const directoryHandle = await open(dirname(path), 'r')
      try {
        await directoryHandle.sync()
      } finally {
        await directoryHandle.close()
      }
    }
  } catch (error) {
    await rm(temporaryPath, { force: true })
    throw error
  }
}

function normalizeProjectDirectory(value: string, fallback: string, workspaceRoot: string | undefined): string {
  const resolved = resolve(value)
  if (!workspaceRoot) {
    return resolved
  }
  const resolvedWorkspace = resolve(workspaceRoot)
  return resolved === resolvedWorkspace || resolved.startsWith(`${resolvedWorkspace}${sep}`) ? resolve(fallback) : resolved
}

function functionName(value: unknown): string {
  return isRecord(value) ? stringValue(value.name) : ''
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/** Malformed timestamps sort as the epoch instead of producing NaN orderings. */
function timestampMillis(value: string): number {
  const parsed = Date.parse(value)
  return Number.isFinite(parsed) ? parsed : 0
}

function stringValue(value: unknown): string {
  return typeof value === 'string' ? value : ''
}

function integerValue(value: unknown): number {
  return typeof value === 'number' && Number.isFinite(value) ? Math.trunc(value) : 0
}

function positiveDuration(value: number | undefined, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? Math.trunc(value) : fallback
}

function optionalIntegerValue(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? Math.max(0, Math.trunc(value)) : undefined
}

function optionalNonNegativeInteger(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : undefined
}

function numberValue(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined
}

function compactListingMetadata(metadata: Readonly<Record<string, unknown>>): Readonly<Record<string, unknown>> {
  const compact: Record<string, unknown> = {}
  for (const key of LISTING_METADATA_KEYS) {
    if (Object.hasOwn(metadata, key)) {
      compact[key] = metadata[key]
    }
  }
  if (isRecord(metadata.acp_binding)) {
    const binding = metadata.acp_binding
    const agentId = typeof binding.agent_id === 'string' ? binding.agent_id.trim() : ''
    const provider = typeof binding.provider === 'string' ? binding.provider.trim() : ''
    const transport = typeof binding.transport === 'string' ? binding.transport.trim() : ''
    const externalSessionId = typeof binding.external_session_id === 'string' ? binding.external_session_id.trim() : ''
    if (agentId || provider) {
      compact.acp_binding = {
        ...(agentId ? { agent_id: agentId } : {}),
        ...(provider ? { provider } : {}),
        ...(transport ? { transport } : {}),
        ...(externalSessionId ? { external_session_id: externalSessionId } : {}),
      }
    }
  }
  return compact
}

function booleanValue(value: unknown): boolean {
  return value === true
}
