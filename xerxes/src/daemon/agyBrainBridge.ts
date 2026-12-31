// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Strictly read-only disk projection and live watcher bridging Antigravity ACP (`agy acp`)
 * brain directories into Xerxes Immortals Swarm, Artifacts, Subagents, and Background Tasks.
 * Never writes, renames, or deletes anything inside an Antigravity brain directory.
 */

import { closeSync, constants, existsSync, openSync, readdirSync, readSync, statSync, watch, type FSWatcher, type Stats } from 'node:fs'
import { open, readdir, readFile, realpath, stat } from 'node:fs/promises'
import { homedir } from 'node:os'
import { basename, dirname, extname, isAbsolute, join, resolve } from 'node:path'

import { splitCommandString } from '../acp/externalAgents.js'
import { describedTimerSeconds } from '../client/firedTimers.js'
import { expandHome } from '../core/atomicFs.js'
import { ValidationError } from '../core/errors.js'
import { sniffImageMediaType } from '../core/multimodal.js'
import { finiteNumber, isRecord, optionalString } from '../core/parse.js'
import type { JsonRpcPayload } from '../protocol/jsonRpc.js'
import { MAX_ARTIFACT_CONTENT_BYTES, MAX_ARTIFACT_TITLE_CHARS, type Artifact, type ArtifactKind, type ArtifactSummary } from '../session/artifacts.js'
import {
  COORDINATOR_NAME, MAIN_CHANNEL, SWARM_OPEN_BOARD_MARKDOWN,
  type SwarmBoardMessage, type SwarmBoardMessageKind, type SwarmChannelSummary, type SwarmInspectMessage,
  type SwarmLifecycleEvent, type SwarmMemberActivitySnapshot, type SwarmMemberInspectResult,
  type SwarmMemberRole, type SwarmMemberSnapshot, type SwarmMemberState, type SwarmOverviewSnapshot,
  type SwarmStatusSnapshot, type SwarmWorkerToolActivity, type SwarmWorkspaceMode,
} from '../swarm/types.js'
import { sessionHistoryPage } from './historyPage.js'
import type { DaemonSession } from './runtime.js'

const EXTERNAL_SESSION_ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/
const AGY_ARTIFACT_FILENAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._ -]{0,200}\.(?:md|markdown|html|htm|png|jpe?g|gif|webp|svg)$/i
const AGY_IMAGE_ARTIFACT_EXT_RE = /\.(?:png|jpe?g|gif|webp|svg)$/i
const MAX_AGY_IMAGE_ARTIFACT_BYTES = 4 * 1024 * 1024
// Self-contained charts include scripts and inline images. Leave room for the
// JSON-RPC envelope within the 16 MiB socket frame, even after JSON escaping.
const MAX_AGY_HTML_BYTES = 12 * 1024 * 1024, MAX_AGY_ENCODED_HTML_BYTES = 15 * 1024 * 1024
const HTML_TITLE_PREFIX_BYTES = 16 * 1024
const AGY_SVG_ROOT_RE = /<svg[\s>]/i
const AGY_TASK_LOG_FILENAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.log$/
const AGY_ARTIFACT_PREFIX = 'agy:'
export const AGY_TASK_ID_PREFIX = 'agy-task:'
const MAX_BG_TRANSCRIPT_BYTES = 2 * 1024 * 1024
const MAX_BG_LOG_INSPECT_CHARS = 200_000
const CHANNEL_MENTION_REGEX = /(?:^|(?<=[\s([{"',;:]))@#([a-z0-9][a-z0-9_-]{0,31})(?=$|[^a-z0-9_-])/gi
const MEMBER_MENTION_REGEX = /(?:^|(?<=[\s([{"',;:]))@([a-z0-9][a-z0-9_-]{0,23})(?=$|[^a-z0-9_-])/gi
const MONITOR_ROLE_PATTERN = /^monitor(?:-\d+)?$/i
const NARRATOR_ROLE_PATTERN = /^narrator(?:-\d+)?$/i
const SWARM_WORKER_ROLE_PATTERN = /^swarm\s+worker\b/i
const GROUP_SUFFIX_PATTERN = /^([a-z0-9][a-z0-9_-]*)-(\d+)$/i
const LEADING_AGY_TOOL_TIMESTAMPS_RE = /^(?:\s*(?:Created|Completed)\s+At:\s*[^\r\n]*(?:\r?\n|$))+/i
const SUBAGENT_SYSTEM_ERROR_RE = /subagent\b[^"]*?\bwith id "([A-Za-z0-9._-]+)" encountered an error[^:]*:\s*([\s\S]+)/i

const DEFAULT_INSPECT_LIMIT = 100, MAX_INSPECT_LIMIT = 200, MAX_RECENT_TOOLS = 8
const MAX_INSPECT_TRANSCRIPT_BYTES = 1024 * 1024, MAX_ACTIVITY_TRANSCRIPT_BYTES = 64 * 1024
const MAX_BOARD_FILE_BYTES = 8 * 1024 * 1024, MAX_JSON_SYNC_BYTES = 2 * 1024 * 1024, MAX_SYSTEM_ERROR_MESSAGE_BYTES = 16 * 1024
const MAX_RESULT_PREVIEW_CHARS = 240, MAX_LIVE_TEXT_CHARS = 240, MAX_INSPECT_MESSAGE_CHARS = 12_000, MAX_ARGS_PREVIEW_CHARS = 220
const DEFAULT_WATCH_DEBOUNCE_MS = 120, DEFAULT_WORKING_POLL_INTERVAL_MS = 1500, MAX_SUBAGENT_HISTORY_TEXT_CHARS = 32_000

const HTML_ENTITIES: Readonly<Record<string, string>> = {
  '&quot;': '"', '&apos;': "'", '&amp;': '&', '&lt;': '<', '&gt;': '>', '&nbsp;': ' ',
  '&mdash;': '—', '&ndash;': '–', '&rarr;': '→', '&larr;': '←', '&harr;': '↔',
  '&hellip;': '…', '&times;': '×', '&middot;': '·', '&bull;': '•',
}

const OVERVIEW_SECTIONS: ReadonlyArray<readonly [string, string]> = [
  ['goal', 'Goal'], ['now', 'Now'], ['running_summary', 'Summary'], ['attention', 'Attention'],
  ['workstreams', 'Workstreams'], ['threads', 'Threads'], ['milestones', 'Milestones'],
  ['risks', 'Risks'], ['feedback_ack', 'Feedback'],
]

export interface AgyBrainLocation {
  readonly brainRoot: string; readonly externalSessionId: string; readonly logsDir: string
  readonly messagesDir: string; readonly sessionDir: string; readonly subagentsDir: string
  readonly swarmDir: string; readonly tasksDir: string
}

export interface AgyBackgroundTaskSnapshot {
  readonly id: string; readonly rawTaskId: string; readonly kind: 'shell' | 'schedule' | 'task'
  readonly title: string; readonly label: string; readonly detail: string
  readonly state: 'running' | 'scheduled' | 'completed' | 'failed' | 'cancelled'
  readonly startedAt: number | null; readonly endedAt: number | null; readonly exitCode: number | null
  readonly nextRunAt: string | null; readonly durationSeconds?: number; readonly cronExpression?: string
  readonly isDaemon?: boolean; readonly logFileName?: string; readonly outputPreview?: string
}

export interface ResolveAgyBrainOptions {
  readonly bindingCommand?: string; readonly env?: Readonly<Record<string, string | undefined>>
  readonly externalSessionId: string; readonly homeDir?: string
}

export interface AgyBrainBridgeOptions {
  readonly debounceMs?: number; readonly env?: Readonly<Record<string, string | undefined>>
  readonly homeDir?: string; readonly pollIntervalMs?: number
}

export interface AgyWatchSessionParams {
  readonly bindingCommand?: string; readonly externalSessionId: string
  readonly modelDisplayMap?: ReadonlyMap<string, string>; readonly onBackgroundChange?: () => void
  readonly onSwarmEvent: (event: SwarmLifecycleEvent, workspaceDir: string) => void
  readonly sessionId: string; readonly workspaceDir: string
}

export interface AgyReadBoardOptions {
  readonly channel?: string; readonly limit?: number; readonly seqs?: readonly number[]; readonly since?: number
}

export interface AgyInspectMemberOptions {
  readonly limit?: number; readonly modelDisplayMap?: ReadonlyMap<string, string>
}

export interface AgySubagentInspectResult {
  readonly agent: JsonRpcPayload; readonly history?: JsonRpcPayload; readonly history_session_id?: string
}

export interface AgyTranscriptStepItem {
  readonly id: string; readonly content: string; readonly status: 'pending' | 'in_progress' | 'completed'
}

interface ParsedTranscriptStep {
  readonly cacheReadTokens: number; readonly content: string; readonly createdAt: string; readonly error?: string
  readonly inputTokens: number; readonly model?: string; readonly outputTokens: number; readonly source: string
  readonly status: string; readonly stepIndex: number; readonly thinking: string
  readonly toolCalls: ReadonlyArray<{ readonly args: unknown; readonly name: string }>; readonly type: string
}

interface TranscriptAnalysis {
  readonly activity: SwarmMemberActivitySnapshot; readonly apiCalls: number; readonly currentActivity?: string
  readonly firstCreatedAt?: string; readonly inputTokens: number; readonly lastAssistantText?: string
  readonly lastCreatedAt?: string; readonly lastError?: string; readonly lastModel?: string
  readonly lastStepError?: string; readonly lastStepStatus?: string; readonly lastStepToolCallCount: number
  readonly lastStepType?: string; readonly lastUserPrompt?: string; readonly messages: readonly SwarmInspectMessage[]
  readonly outputTokens: number; readonly toolCount: number; readonly totalMessages: number
}

interface SubagentSystemErrorInfo { readonly error: string; readonly timestampMs: number }
interface CachedBackgroundTasksEntry { readonly mtimeMs: number; readonly size: number; readonly taskFilesSig: string; readonly tasks: readonly AgyBackgroundTaskSnapshot[] }
interface CachedSubagentErrorsEntry { readonly dirMtimeMs: number; readonly entryCount: number; readonly errorsByConvId: ReadonlyMap<string, SubagentSystemErrorInfo> }
interface CachedTranscriptEntry { readonly analysis: TranscriptAnalysis; readonly maxBytes: number; readonly mtimeMs: number; readonly size: number }
interface FileStatInfo { readonly mtimeMs: number; readonly size: number }

interface RawAgyMember {
  readonly added_by?: string; readonly applied_model?: string; readonly channels?: readonly string[]
  readonly conversation_id?: string; readonly desired_model?: string; readonly desired_state?: string
  readonly error?: string; readonly group?: string; readonly killed?: boolean; readonly last_read_seq?: number
  readonly model?: string; readonly model_display_name?: string; readonly phase?: string; readonly role?: string
  readonly wait_since?: number; readonly wake_mode?: string; readonly workspace_mode?: string; readonly workspace_path?: string
}

interface ParsedSwarmDiskState {
  readonly activitiesByMember: ReadonlyMap<string, SwarmMemberActivitySnapshot>
  readonly exists: boolean; readonly messages: readonly SwarmBoardMessage[]
  readonly narratorConvId?: string; readonly status: SwarmStatusSnapshot
}

type WatchSlot = 'swarm' | 'narrator' | 'tasks' | 'logs'

interface WatchedSessionState {
  debounceTimer: ReturnType<typeof setTimeout> | undefined; pollTimer: ReturnType<typeof setInterval> | undefined
  lastActivities: ReadonlyMap<string, string>; lastBackgroundSig: string; lastBoardSeq: number
  lastSnapshot: SwarmStatusSnapshot | undefined; readonly location: AgyBrainLocation
  modelDisplayMap: ReadonlyMap<string, string> | undefined; onBackgroundChange: (() => void) | undefined
  readonly onSwarmEvent: (event: SwarmLifecycleEvent, workspaceDir: string) => void
  refreshing: boolean; refreshQueued: boolean; readonly sessionId: string; readonly workspaceDir: string
  readonly watchers: Map<WatchSlot, { readonly dir: string; readonly watcher: FSWatcher }>
}

// ── Shared Primitives, Bounded Cache & Read-Only FS Helpers ──────────────────

function setCacheBounded<K, V>(cache: Map<K, V>, max: number, key: K, value: V): void {
  if (cache.size >= max && !cache.has(key)) {
    const oldest = cache.keys().next().value
    if (oldest !== undefined) cache.delete(oldest)
  }
  cache.set(key, value)
}

const isSafeId = (id: string): boolean => Boolean(id && EXTERNAL_SESSION_ID_PATTERN.test(id) && id !== '.' && id !== '..' && !id.includes('..'))
const clipText = (value: string, maxChars: number): string => value.length <= maxChars ? value : `${value.slice(0, Math.max(1, maxChars - 1))}…`
const parseIsoEpochMs = (raw: string | undefined): number | null => { if (!raw) return null; const n = Date.parse(raw); return Number.isFinite(n) ? n : null }

// Minimal consolidated sync FS primitives (6 call sites total; used ONLY by sync exported methods).
const pathExistsSync = (p: string): boolean => { try { return existsSync(p) } catch { return false } }
const safeStatSync = (p: string): Stats | null => { try { return statSync(p) } catch { return null } }
const safeReaddirSync = (p: string): string[] => { try { return readdirSync(p) } catch { return [] } }

function readTailBoundedUtf8Sync(filePath: string, maxBytes: number, existingStat?: Stats | null): string | undefined {
  const st = existingStat ?? safeStatSync(filePath)
  if (!st?.isFile()) return undefined
  if (st.size === 0) return ''
  let fd: number | undefined
  try {
    fd = openSync(filePath, 'r')
    const len = Math.min(st.size, maxBytes), offset = st.size <= maxBytes ? 0 : st.size - maxBytes
    const buf = Buffer.allocUnsafe(len)
    const raw = buf.subarray(0, readSync(fd, buf, 0, len, offset)).toString('utf8')
    if (offset === 0) return raw
    const nl = raw.indexOf('\n')
    return nl >= 0 ? raw.slice(nl + 1) : ''
  } catch { return undefined }
  finally { if (fd !== undefined) try { closeSync(fd) } catch { /* ignore */ } }
}

function readJsonFileSafeSync(filePath: string, existingStat?: Stats | null): Record<string, unknown> | undefined {
  const raw = readTailBoundedUtf8Sync(filePath, MAX_JSON_SYNC_BYTES, existingStat)
  if (!raw) return undefined
  try { const p: unknown = JSON.parse(raw); return isRecord(p) ? p : undefined } catch { return undefined }
}

async function readJsonFileSafe(filePath: string): Promise<Record<string, unknown> | undefined> {
  try { const p: unknown = JSON.parse(await readFile(filePath, 'utf8')); return isRecord(p) ? p : undefined } catch { return undefined }
}

async function readTailBoundedUtf8(filePath: string, maxBytes: number): Promise<string | undefined> {
  try {
    const st = await stat(filePath)
    if (!st.isFile() || st.size === 0) return ''
    if (st.size <= maxBytes) return await readFile(filePath, 'utf8')
    const handle = await open(filePath, 'r')
    try {
      const buf = Buffer.alloc(maxBytes)
      const { bytesRead } = await handle.read(buf, 0, maxBytes, st.size - maxBytes)
      const raw = buf.subarray(0, bytesRead).toString('utf8'), nl = raw.indexOf('\n')
      return nl >= 0 ? raw.slice(nl + 1) : ''
    } finally { await handle.close() }
  } catch { return undefined }
}

async function firstExistingDirAsync(candidates: readonly string[]): Promise<string | undefined> {
  for (const dir of candidates) {
    try { if ((await stat(dir)).isDirectory()) return dir } catch { /* continue */ }
  }
  return undefined
}

// ── Path Resolution, Validation & Mention Extraction ─────────────────────────

function makeBrainLocation(brainRoot: string, externalSessionId: string): AgyBrainLocation {
  const sessionDir = join(brainRoot, externalSessionId)
  const sys = join(sessionDir, '.system_generated')
  return {
    brainRoot, externalSessionId, sessionDir,
    swarmDir: join(sys, 'swarm'), subagentsDir: join(sys, 'subagents'),
    logsDir: join(sys, 'logs'), messagesDir: join(sys, 'messages'), tasksDir: join(sys, 'tasks'),
  }
}

/** Extract `--gemini-dir` and `--app-data-dir` overrides from a binding command string. */
export function parseAgyDirFlags(command: string | undefined): { readonly appDataDir?: string; readonly geminiDir?: string } {
  if (!command?.trim()) return {}
  const tokens = splitCommandString(command)
  let geminiDir: string | undefined, appDataDir: string | undefined
  for (let i = 0; i < tokens.length; i += 1) {
    const tok = tokens[i] ?? ''
    if (tok === '--gemini-dir' && i + 1 < tokens.length) { geminiDir = tokens[++i]?.trim() || undefined }
    else if (tok.startsWith('--gemini-dir=')) { geminiDir = tok.slice(13).trim() || undefined }
    else if (tok === '--app-data-dir' && i + 1 < tokens.length) { appDataDir = tokens[++i]?.trim() || undefined }
    else if (tok.startsWith('--app-data-dir=')) { appDataDir = tok.slice(15).trim() || undefined }
  }
  return { ...(geminiDir ? { geminiDir } : {}), ...(appDataDir ? { appDataDir } : {}) }
}

/** Resolve Antigravity brain root & session paths, honoring explicit CLI flags and antigravity-cli -> antigravity fallback. */
export function resolveAgyBrainLocation(options: ResolveAgyBrainOptions): AgyBrainLocation | undefined {
  const externalSessionId = options.externalSessionId.trim()
  if (!isSafeId(externalSessionId)) return undefined
  const homeDir = resolve(options.homeDir ?? options.env?.HOME ?? homedir())
  const flags = parseAgyDirFlags(options.bindingCommand)
  if (flags.geminiDir || flags.appDataDir) {
    const gRaw = expandHome((flags.geminiDir ?? '.gemini').trim(), homeDir)
    const gBase = isAbsolute(gRaw) ? gRaw : join(homeDir, gRaw)
    const aRaw = expandHome((flags.appDataDir ?? 'antigravity-cli').trim(), homeDir)
    const aBase = isAbsolute(aRaw) ? aRaw : join(gBase, aRaw)
    return makeBrainLocation(resolve(join(aBase, 'brain')), externalSessionId)
  }
  const candidates = [
    resolve(join(homeDir, '.gemini', 'antigravity-cli', 'brain')),
    resolve(join(homeDir, '.gemini', 'antigravity', 'brain')),
  ]
  const chosen =
    candidates.find(r => pathExistsSync(join(r, externalSessionId, '.system_generated', 'swarm'))) ??
    candidates.find(r => pathExistsSync(join(r, externalSessionId))) ??
    candidates[0]!
  return makeBrainLocation(chosen, externalSessionId)
}

/** Parse and validate an `agy:<filename>` artifact ID into a safe basename. */
export function parseAgyArtifactFilename(id: string): string | undefined {
  const t = id.trim()
  if (!t.startsWith(AGY_ARTIFACT_PREFIX)) return undefined
  const f = t.slice(AGY_ARTIFACT_PREFIX.length)
  return isValidAgyArtifactFilename(f) ? f : undefined
}

/** True if a basename is a valid top-level Antigravity artifact file (no path separators/traversal). */
export function isValidAgyArtifactFilename(filename: string): boolean {
  if (!filename || filename.includes('/') || filename.includes('\\') || filename.includes('\0')) return false
  if (filename === '.' || filename === '..' || filename.startsWith('.') || filename.includes('..')) return false
  return AGY_ARTIFACT_FILENAME_PATTERN.test(filename)
}

/** Resolve an `agy:<filename>` ID if `rawPath` points to a top-level artifact file inside `location.sessionDir`. */
export function artifactIdForAgyPath(location: AgyBrainLocation, rawPath: string): string | undefined {
  const t = rawPath.trim()
  if (!t) return undefined
  const rp = resolve(t)
  if (dirname(rp) !== resolve(location.sessionDir)) return undefined
  const file = basename(rp)
  return isValidAgyArtifactFilename(file) ? `${AGY_ARTIFACT_PREFIX}${file}` : undefined
}

/** Safely extract `@mentions`, `@#channel` mentions, and `@all` broadcast from external AGY board text. */
export function parseExternalBoardMentions(text: string): { readonly broadcast: boolean; readonly channel_mentions: string[]; readonly mentions: string[] } {
  const channelMentions: string[] = [], seenCh = new Set<string>()
  for (const m of text.matchAll(CHANNEL_MENTION_REGEX)) {
    const ch = m[1]?.toLowerCase()
    if (ch && !seenCh.has(ch)) { seenCh.add(ch); channelMentions.push(ch) }
  }
  let broadcast = false
  const mentions: string[] = [], seenM = new Set<string>()
  for (const m of text.matchAll(MEMBER_MENTION_REGEX)) {
    const tok = m[1]?.toLowerCase()
    if (!tok) continue
    if (tok === 'all') { broadcast = true; continue }
    if (!seenM.has(tok)) { seenM.add(tok); mentions.push(tok) }
  }
  return { mentions, channel_mentions: channelMentions, broadcast }
}

// ── Swarm Board, Overview & Member State Projection ──────────────────────────

function inferAgyMemberRole(name: string, rawRole?: string): SwarmMemberRole {
  if (name === COORDINATOR_NAME || rawRole === 'coordinator') return 'coordinator'
  if (NARRATOR_ROLE_PATTERN.test(name) || rawRole === 'narrator') return 'narrator'
  if (MONITOR_ROLE_PATTERN.test(name) || rawRole === 'monitor') return 'monitor'
  return 'worker'
}

function mapAgyMemberState(raw: RawAgyMember): { readonly killed: boolean; readonly mentions_only?: boolean; readonly parked_since?: number; readonly state: SwarmMemberState } {
  const phase = raw.phase?.trim().toUpperCase() ?? '', desired = raw.desired_state?.trim().toUpperCase() ?? '', wake = raw.wake_mode?.trim().toLowerCase() ?? ''
  if (raw.killed === true || phase === 'KILLED') return { state: 'killed', killed: true }
  if (phase === 'STOPPED' || desired === 'STOPPED') return { state: 'stopped', killed: false }
  if (wake === 'working') return { state: 'working', killed: false }
  if (wake === 'mentions' || wake === 'all') {
    const waitSince = finiteNumber(raw.wait_since)
    return {
      state: 'waiting', killed: false, mentions_only: wake === 'mentions',
      ...(waitSince !== undefined ? { parked_since: Math.max(0, Math.trunc(waitSince)) } : {}),
    }
  }
  return { state: phase === 'RUNNING' && !wake ? 'working' : 'waiting', killed: false }
}

const normalizeWorkspaceMode = (raw?: string): SwarmWorkspaceMode => (raw === 'share' || raw === 'branch' ? raw : 'inherit')
const normalizeBoardKind = (raw: unknown): SwarmBoardMessageKind | undefined =>
  raw === 'brief' || raw === 'message' || raw === 'feedback' || raw === 'system' ? raw : undefined

function parseBoardMessagesFromText(raw: string): SwarmBoardMessage[] {
  const bySeq = new Map<number, SwarmBoardMessage>()
  for (const line of raw.split('\n')) {
    const t = line.trim()
    if (!t) continue
    let parsed: unknown
    try { parsed = JSON.parse(t) } catch { continue }
    if (!isRecord(parsed)) continue
    const seq = finiteNumber(parsed.seq), agent = optionalString(parsed.agent), text = typeof parsed.text === 'string' ? parsed.text : undefined
    if (seq === undefined || seq < 1 || !agent || text === undefined) continue
    const seqInt = Math.trunc(seq), kind = normalizeBoardKind(parsed.kind), pm = parseExternalBoardMentions(text)
    bySeq.set(seqInt, {
      seq: seqInt, agent, channel: optionalString(parsed.channel) ?? MAIN_CHANNEL, text,
      mentions: pm.mentions, channel_mentions: pm.channel_mentions, broadcast: pm.broadcast,
      time: optionalString(parsed.time) ?? '', ...(kind ? { kind } : {}),
    })
  }
  return [...bySeq.values()].sort((a, b) => a.seq - b.seq)
}

function renderOverviewValue(value: unknown, depth = 0): string {
  if (typeof value === 'string') return value.trim()
  if (typeof value === 'number' || typeof value === 'boolean') return String(value)
  if (Array.isArray(value)) {
    const indent = '  '.repeat(depth), lines: string[] = []
    for (const item of value) {
      if (typeof item === 'string' && item.trim()) { lines.push(`${indent}- ${item.trim()}`); continue }
      if (!isRecord(item)) continue
      const title = optionalString(item.title) ?? optionalString(item.name) ?? optionalString(item.id) ?? optionalString(item.label)
      const status = optionalString(item.status) ?? optionalString(item.state) ?? optionalString(item.phase)
      const detail = optionalString(item.summary) ?? optionalString(item.line) ?? optionalString(item.detail) ?? optionalString(item.description) ?? optionalString(item.text) ?? optionalString(item.goal)
      const owner = optionalString(item.owner) ?? optionalString(item.agent)
      const parts: string[] = []
      if (title) parts.push(`**${title}**`)
      if (status) parts.push(`[${status}]`)
      if (owner) parts.push(`(@${owner})`)
      if (detail) parts.push(parts.length > 0 ? `— ${detail}` : detail)
      if (parts.length > 0) lines.push(`${indent}- ${parts.join(' ')}`)
      else {
        const kv = Object.entries(item).filter(([, v]) => typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean').map(([k, v]) => `${k}: ${String(v)}`).join(', ')
        if (kv) lines.push(`${indent}- ${kv}`)
      }
    }
    return lines.join('\n')
  }
  if (isRecord(value)) {
    const title = optionalString(value.title), line = optionalString(value.line) ?? optionalString(value.summary) ?? optionalString(value.text)
    if (title && line) return `**${title}** — ${line}`
    if (title) return `**${title}**`
    if (line) return line
    return Object.entries(value).map(([k, v]) => { const r = renderOverviewValue(v, depth + 1); return r ? `- **${k}**: ${r}` : '' }).filter(Boolean).join('\n')
  }
  return ''
}

function synthesizeSwarmOverview(view: Record<string, unknown> | undefined, plan: Record<string, unknown> | undefined, narratorName?: string): SwarmOverviewSnapshot | null {
  const sections: string[] = []
  let summary: string | undefined, updatedAt: string | undefined, author: string | undefined
  if (view) {
    author = narratorName ?? 'narrator'
    updatedAt = optionalString(view.updated_at)
    const headline = optionalString(view.headline), phase = optionalString(view.phase)
    summary = headline ?? (typeof view.running_summary === 'string' ? view.running_summary.trim() : undefined)
    if (headline) sections.push(`## ${headline}${phase ? ` (${phase})` : ''}`)
    else if (phase) sections.push(`**Phase:** ${phase}`)
    for (const [key, label] of OVERVIEW_SECTIONS) {
      const rendered = renderOverviewValue(view[key])
      if (rendered) sections.push(`### ${label}\n${rendered}`)
    }
  }
  if (plan && sections.length === 0) {
    author = author ?? COORDINATOR_NAME
    const goalObj = isRecord(plan.goal) ? plan.goal : undefined
    const goalTitle = optionalString(goalObj?.title)
    const goalLine = optionalString(goalObj?.line) ?? (typeof plan.goal === 'string' ? plan.goal.trim() : undefined)
    summary = summary ?? goalTitle ?? goalLine
    if (goalTitle) sections.push(`## ${goalTitle}`)
    if (goalLine) sections.push(goalLine)
    if (isRecord(plan.tasks)) {
      const taskLines = Object.entries(plan.tasks).filter(([, v]) => typeof v === 'string' && v.trim()).map(([n, d]) => `- **@${n}**: ${String(d).trim()}`)
      if (taskLines.length > 0) sections.push(`### Tasks\n${taskLines.join('\n')}`)
    }
    const threads = renderOverviewValue(plan.threads)
    if (threads) sections.push(`### Threads\n${threads}`)
  }
  const markdown = sections.join('\n\n').trim()
  if (!markdown && !summary) return null
  return {
    markdown: markdown || summary || '',
    ...(summary ? { summary: summary.slice(0, 280) } : {}),
    ...(updatedAt ? { updated_at: updatedAt } : {}),
    ...(author ? { author } : {}),
  }
}

// ── Transcript Parsing, Step Extraction & Subagent Status ────────────────────

function unwrapDoubleEncodedString(value: unknown): unknown {
  if (typeof value !== 'string') return value
  const t = value.trim()
  if (t.length >= 2 && t.startsWith('"') && t.endsWith('"')) {
    try { const p: unknown = JSON.parse(t); if (typeof p === 'string') return p } catch { return value }
  }
  return value
}

function formatArgsPreview(rawArgs: unknown): string {
  if (rawArgs === undefined || rawArgs === null) return ''
  if (typeof rawArgs === 'string') return clipText(String(unwrapDoubleEncodedString(rawArgs)).replace(/\s+/g, ' ').trim(), MAX_ARGS_PREVIEW_CHARS)
  if (isRecord(rawArgs)) {
    const norm: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(rawArgs)) norm[k] = unwrapDoubleEncodedString(v)
    const pref = optionalString(norm.toolSummary) ?? optionalString(norm.CommandLine) ?? optionalString(norm.Path) ?? optionalString(norm.path) ?? optionalString(norm.query) ?? optionalString(norm.action)
    if (pref) return clipText(pref.replace(/\s+/g, ' ').trim(), MAX_ARGS_PREVIEW_CHARS)
    try { return clipText(JSON.stringify(norm), MAX_ARGS_PREVIEW_CHARS) } catch { return '' }
  }
  return String(rawArgs).slice(0, MAX_ARGS_PREVIEW_CHARS)
}

const stripAgyToolTimestamps = (content: string): string => content.replace(LEADING_AGY_TOOL_TIMESTAMPS_RE, '').trim()

function stripSystemMessageEnvelope(content: string): string {
  const t = content.trim()
  if (!t) return ''
  const m = /<SYSTEM_MESSAGE>\s*([\s\S]*?)\s*<\/SYSTEM_MESSAGE>/i.exec(t)
  const inner = m ? (m[1] ?? '').trim() : /^<SYSTEM_MESSAGE>/i.test(t) ? t.replace(/^<SYSTEM_MESSAGE>\s*/i, '').replace(/\s*<\/SYSTEM_MESSAGE>\s*$/i, '').trim() : undefined
  if (inner === undefined) return t
  const idx = inner.indexOf('content=')
  return idx >= 0 && /^\[Message\]/i.test(inner) ? inner.slice(idx + 8).trim() : inner
}

function firstHeadingOrLine(text: string): string | undefined {
  for (const rawLine of text.split(/\r?\n/)) {
    const c = rawLine.trim().replace(/^#+\s*/, '').replace(/^\*\*|\*\*$/g, '').trim()
    if (c) return clipText(c, 100)
  }
  return undefined
}

function parseTranscriptSteps(raw: string): ParsedTranscriptStep[] {
  const steps: ParsedTranscriptStep[] = []
  let fallbackIdx = 0
  for (const line of raw.split('\n')) {
    const t = line.trim()
    if (!t) continue
    let parsed: unknown
    try { parsed = JSON.parse(t) } catch { continue }
    if (!isRecord(parsed)) continue
    const stepIndex = finiteNumber(parsed.step_index) ?? fallbackIdx
    fallbackIdx = stepIndex + 1
    const toolCalls: Array<{ readonly args: unknown; readonly name: string }> = []
    if (Array.isArray(parsed.tool_calls)) {
      for (const item of parsed.tool_calls) {
        if (!isRecord(item)) continue
        const name = optionalString(item.name)
        if (name) toolCalls.push({ name, args: item.args })
      }
    }
    const errStr = optionalString(parsed.error), modelStr = optionalString(parsed.model)
    steps.push({
      stepIndex, source: optionalString(parsed.source) ?? '', type: optionalString(parsed.type) ?? '',
      status: (optionalString(parsed.status) ?? 'DONE').toUpperCase(), createdAt: optionalString(parsed.created_at) ?? '',
      ...(modelStr ? { model: modelStr } : {}),
      inputTokens: Math.max(0, Math.trunc(finiteNumber(parsed.input_tokens) ?? 0)),
      cacheReadTokens: Math.max(0, Math.trunc(finiteNumber(parsed.cache_read_tokens) ?? 0)),
      outputTokens: Math.max(0, Math.trunc(finiteNumber(parsed.output_tokens) ?? 0)),
      thinking: typeof parsed.thinking === 'string' ? parsed.thinking : '',
      content: typeof parsed.content === 'string' ? parsed.content : '',
      toolCalls, ...(errStr ? { error: errStr } : {}),
    })
  }
  return steps
}

function normalizeTranscriptStepStatus(raw: unknown): 'pending' | 'in_progress' | 'completed' {
  const l = typeof raw === 'string' ? raw.trim().toLowerCase() : ''
  if (l === 'done' || l === 'completed' || l === 'finished' || l === 'skipped') return 'completed'
  if (l === 'in_progress' || l === 'in-progress' || l === 'running' || l === 'active') return 'in_progress'
  return 'pending'
}

const parseJsonSafe = (v: unknown): unknown => { if (typeof v !== 'string') return v; const t = v.trim(); if (!t) return undefined; try { return JSON.parse(t) } catch { return undefined } }

export function extractLatestUpdateStepsFromSteps(steps: readonly ParsedTranscriptStep[]): readonly AgyTranscriptStepItem[] {
  for (let i = steps.length - 1; i >= 0; i -= 1) {
    const step = steps[i]
    if (!step || step.type !== 'PLANNER_RESPONSE' || step.toolCalls.length === 0) continue
    for (let j = step.toolCalls.length - 1; j >= 0; j -= 1) {
      const tc = step.toolCalls[j]
      if (!tc || (tc.name.split(/[.:/]/).pop() ?? tc.name).trim().toLowerCase() !== 'update_steps') continue
      const parsedArgs = isRecord(tc.args) ? tc.args : parseJsonSafe(tc.args)
      if (!isRecord(parsedArgs)) continue
      let rawSteps: unknown = parsedArgs.steps
      if (typeof rawSteps === 'string') { rawSteps = parseJsonSafe(rawSteps); if (typeof rawSteps === 'string') rawSteps = parseJsonSafe(rawSteps) }
      if (!Array.isArray(rawSteps)) continue
      const items: AgyTranscriptStepItem[] = []
      for (const entry of rawSteps) {
        if (!isRecord(entry)) continue
        const title = optionalString(entry.title) ?? optionalString(entry.content) ?? optionalString(entry.text)
        if (title) items.push({ id: `plan-${items.length + 1}`, content: title, status: normalizeTranscriptStepStatus(entry.status) })
      }
      return items
    }
  }
  return []
}

function analyzeTranscriptSteps(steps: readonly ParsedTranscriptStep[], memberState: SwarmMemberState): TranscriptAnalysis {
  const messages: SwarmInspectMessage[] = [], recentTools: SwarmWorkerToolActivity[] = []
  const pendingTools: Array<{ readonly id: string; readonly name: string; readonly startedAt: string; readonly summary?: string }> = []
  let inputTokens = 0, outputTokens = 0, apiCalls = 0, toolCount = 0
  let lastModel: string | undefined, lastAssistantText: string | undefined, lastUserPrompt: string | undefined
  let lastNonSystemError: string | undefined, lastCreatedAt: string | undefined, firstCreatedAt: string | undefined
  let lastStep: ParsedTranscriptStep | undefined, lastChrono: ParsedTranscriptStep | undefined

  for (const step of steps) {
    lastChrono = step
    if (step.createdAt) { if (!firstCreatedAt) firstCreatedAt = step.createdAt; lastCreatedAt = step.createdAt }
    if (step.model) lastModel = step.model
    inputTokens += step.inputTokens + step.cacheReadTokens
    outputTokens += step.outputTokens

    if (step.type === 'USER_INPUT' || step.type === 'SYSTEM_MESSAGE') {
      const cleaned = stripSystemMessageEnvelope(step.content)
      if (!cleaned) continue
      if ((step.type === 'USER_INPUT' || !lastUserPrompt) && !cleaned.startsWith('[swarm] new board message #')) lastUserPrompt = cleaned
      if (step.type === 'SYSTEM_MESSAGE' && /^\[swarm\] new board message #\d+$/i.test(cleaned)) continue
      messages.push({ index: messages.length, role: 'user', text: clipText(cleaned, MAX_INSPECT_MESSAGE_CHARS) })
      continue
    }
    if (step.type === 'PLANNER_RESPONSE') {
      apiCalls += 1; lastStep = step
      lastNonSystemError = step.status === 'ERROR' && step.error ? clipText(step.error, 240) : undefined
      pendingTools.length = 0
      const formattedCalls = step.toolCalls.map((call, idx) => {
        const id = `step-${step.stepIndex}-tc-${idx + 1}`, argsPreview = formatArgsPreview(call.args)
        toolCount += 1
        pendingTools.push({ id, name: call.name, ...(argsPreview ? { summary: argsPreview } : {}), startedAt: step.createdAt })
        return { id, name: call.name, args_preview: argsPreview }
      })
      const displayText = step.content.trim() || step.thinking.trim()
      if (step.content.trim()) lastAssistantText = step.content.trim()
      if (displayText || formattedCalls.length > 0) {
        messages.push({ index: messages.length, role: 'assistant', text: clipText(displayText, MAX_INSPECT_MESSAGE_CHARS), ...(formattedCalls.length > 0 ? { tool_calls: formattedCalls } : {}) })
      }
      continue
    }
    lastStep = step
    const matched = pendingTools.shift(), isErr = step.status === 'ERROR' || Boolean(step.error)
    const rawResult = stripAgyToolTimestamps(step.error || step.content || '')
    const resultPreview = rawResult ? clipText(rawResult.replace(/\s+/g, ' ').trim(), MAX_RESULT_PREVIEW_CHARS) : undefined
    lastNonSystemError = isErr && rawResult ? clipText(rawResult.replace(/\s+/g, ' ').trim(), 240) : isErr ? lastNonSystemError : undefined
    const toolName = matched?.name ?? 'tool', toolId = matched?.id ?? `step-${step.stepIndex}`
    recentTools.push({
      id: toolId, name: toolName, ...(matched?.summary ? { summary: matched.summary } : {}),
      status: isErr ? 'error' : 'done', started_at: matched?.startedAt || step.createdAt,
      ...(step.createdAt ? { finished_at: step.createdAt } : {}), ...(resultPreview ? { result_preview: resultPreview } : {}),
    })
    if (recentTools.length > MAX_RECENT_TOOLS) recentTools.splice(0, recentTools.length - MAX_RECENT_TOOLS)
    messages.push({ index: messages.length, role: 'tool', tool_name: toolName, text: clipText(rawResult.trim() || (isErr ? 'Tool failed' : '(empty output)'), MAX_INSPECT_MESSAGE_CHARS) })
  }

  const activeTools: SwarmWorkerToolActivity[] = memberState === 'working'
    ? pendingTools.map(i => ({ id: i.id, name: i.name, ...(i.summary ? { summary: i.summary } : {}), status: 'running', started_at: i.startedAt }))
    : []
  let phase: SwarmMemberActivitySnapshot['phase'] = 'idle', summary: string | undefined, liveTextPreview: string | undefined
  if (memberState === 'working') {
    const running = activeTools.at(-1)
    if (running) { phase = 'tool'; summary = running.summary ? `${running.name}: ${clipText(running.summary, 90)}` : `Running ${running.name}…` }
    else if (lastStep?.type === 'PLANNER_RESPONSE') {
      if (lastStep.content.trim()) { phase = 'responding'; summary = 'Responding…'; liveTextPreview = lastStep.content.trim().slice(-MAX_LIVE_TEXT_CHARS) }
      else { phase = 'thinking'; summary = lastStep.thinking.trim() ? (firstHeadingOrLine(lastStep.thinking) ?? 'Thinking…') : 'Working…' }
    } else {
      const lastRecent = recentTools.at(-1)
      phase = 'thinking'; summary = lastRecent ? `After ${lastRecent.name}…` : 'Working…'
    }
  }
  const activity: SwarmMemberActivitySnapshot = {
    phase, ...(summary ? { summary } : {}), active_tools: activeTools, recent_tools: recentTools,
    ...(liveTextPreview ? { live_text_preview: liveTextPreview } : {}), ...(lastCreatedAt ? { updated_at: lastCreatedAt } : {}),
  }
  return {
    activity, ...(summary ? { currentActivity: summary } : {}), messages, totalMessages: messages.length,
    inputTokens, outputTokens, apiCalls, toolCount,
    ...(lastModel ? { lastModel } : {}), ...(lastAssistantText ? { lastAssistantText } : {}),
    ...(lastUserPrompt ? { lastUserPrompt } : {}), ...(lastNonSystemError ? { lastError: lastNonSystemError } : {}),
    ...(firstCreatedAt ? { firstCreatedAt } : {}), ...(lastCreatedAt ? { lastCreatedAt } : {}),
    ...(lastChrono?.type ? { lastStepType: lastChrono.type } : {}), ...(lastChrono?.status ? { lastStepStatus: lastChrono.status } : {}),
    lastStepToolCallCount: lastChrono?.toolCalls.length ?? 0,
    ...(lastChrono?.error ? { lastStepError: clipText(lastChrono.error.replace(/\s+/g, ' ').trim(), 240) } : {}),
  }
}

const activitySignatureOf = (a: SwarmMemberActivitySnapshot): string => {
  const last = a.recent_tools.at(-1)
  return `${a.phase}|${a.summary ?? ''}|${a.live_text_preview ?? ''}|${a.active_tools.map(i => `${i.id}:${i.status}`).join(',')}|${last ? `${a.recent_tools.length}:${last.id}:${last.status}` : '0'}`
}

const memberSignatureOf = (m: SwarmMemberSnapshot): string => JSON.stringify({
  state: m.state, killed: m.killed, model: m.model, workspace: m.workspace, last_read_seq: m.last_read_seq,
  last_post_seq: m.last_post_seq, parked_since: m.parked_since, mentions_only: m.mentions_only, error: m.error, channels: m.channels,
})

function decodeHtmlTitleEntities(raw: string): string {
  return raw.replace(
    /&(?:#(\d+)|#x([0-9a-fA-F]+)|quot|apos|amp|lt|gt|nbsp|mdash|ndash|rarr|larr|harr|hellip|times|middot|bull);/gi,
    (full, dec?: string, hex?: string) => {
      if (dec || hex) {
        const cp = Number.parseInt((dec ?? hex)!, dec ? 10 : 16)
        return Number.isFinite(cp) && cp >= 0 && cp <= 0x10ffff ? String.fromCodePoint(cp) : full
      }
      return HTML_ENTITIES[full.toLowerCase()] ?? full
    },
  )
}

function humanizeArtifactTitle(filename: string, content: string, kind: ArtifactKind): string {
  if (kind === 'markdown') {
    for (const line of content.split(/\r?\n/).slice(0, 20)) {
      const h = /^#\s+(.+)$/.exec(line.trim())?.[1]?.trim()
      if (h) return h.slice(0, MAX_ARTIFACT_TITLE_CHARS)
    }
  } else if (kind === 'html') {
    const t = /<title[^>]*>([^<]+)<\/title>/i.exec(content.slice(0, 4096))?.[1]?.trim()
    if (t) return decodeHtmlTitleEntities(t).replace(/\s+/g, ' ').slice(0, MAX_ARTIFACT_TITLE_CHARS)
  }
  const words = filename.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').replace(/\s+/g, ' ').trim()
  return words ? words.replace(/\b[a-z]/g, c => c.toUpperCase()).slice(0, MAX_ARTIFACT_TITLE_CHARS) : filename
}

function artifactKindFromFilename(filename: string): ArtifactKind {
  const ext = extname(filename).toLowerCase()
  return ext === '.html' || ext === '.htm' ? 'html' : AGY_IMAGE_ARTIFACT_EXT_RE.test(ext) ? 'image' : 'markdown'
}

/** Resolve the bound session itself, not another brain reached via a directory link. */
async function artifactDirectory(location: AgyBrainLocation): Promise<string | undefined> {
  try {
    const root = await realpath(location.brainRoot), dir = await realpath(location.sessionDir)
    if (isSafeId(location.externalSessionId) && dir === join(root, location.externalSessionId)) return dir
  } catch { /* the session may not have written any artifacts yet */ }
  return undefined
}

// Read the checked descriptor, never a link or an unbounded, still-growing file.
async function artifactFile(path: string, limit: number, prefix = limit): Promise<{ st: Stats; bytes?: Buffer } | undefined> {
  const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK).catch(() => undefined)
  if (!file) return undefined
  try {
    const st = await file.stat()
    if (!st.isFile() || st.nlink !== 1 || await realpath(path) !== path) return undefined
    if (st.size > limit) return { st }
    const bytes = Buffer.alloc(Math.min(st.size, prefix))
    for (let offset = 0; offset < bytes.length;) {
      const { bytesRead } = await file.read(bytes, offset, bytes.length - offset, offset)
      if (!bytesRead) return undefined
      offset += bytesRead
    }
    const end = await file.stat()
    return end.size === st.size && end.mtimeMs === st.mtimeMs ? { st, bytes } : undefined
  } catch { return undefined } finally { await file.close() }
}

async function artifactMetadata(path: string): Promise<Record<string, unknown> | undefined> {
  const bytes = (await artifactFile(`${path}.metadata.json`, MAX_JSON_SYNC_BYTES))?.bytes
  if (!bytes) return undefined
  try { const parsed: unknown = JSON.parse(bytes.toString('utf8')); return isRecord(parsed) ? parsed : undefined }
  catch { return undefined }
}

const normalizeIsoTimestamp = (value: unknown, fallback: string): string => {
  if (typeof value === 'string' && value.trim()) { const ms = Date.parse(value); if (Number.isFinite(ms)) return new Date(ms).toISOString() }
  return fallback
}

function mapSubagentState(rawState: string | undefined): 'running' | 'completed' | 'failed' | 'cancelled' {
  const n = (rawState ?? '').trim().toUpperCase()
  if (n.includes('ALIVE') || n.includes('RUNNING') || n.includes('ACTIVE')) return 'running'
  if (n.includes('FAIL') || n.includes('ERROR')) return 'failed'
  if (n.includes('CANCEL') || n.includes('KILL') || n.includes('ABORT')) return 'cancelled'
  return 'completed'
}

function resolveAgySubagentStatus(input: {
  readonly rawState: string | undefined; readonly analysis: TranscriptAnalysis | undefined
  readonly undeliveredMtimeMs: number | undefined; readonly systemError: SubagentSystemErrorInfo | undefined
}): { readonly status: 'running' | 'completed' | 'failed' | 'cancelled'; readonly error?: string } {
  const base = mapSubagentState(input.rawState)
  if (base !== 'running') return { status: base }
  const lastTranscriptMs = parseIsoEpochMs(input.analysis?.lastCreatedAt)
  if (input.systemError) {
    const recoveredByTranscript = lastTranscriptMs !== null && lastTranscriptMs > input.systemError.timestampMs + 1_000
    const recoveredByMsg = input.undeliveredMtimeMs !== undefined && input.undeliveredMtimeMs > input.systemError.timestampMs + 5_000
    if (!recoveredByTranscript && !recoveredByMsg) return { status: 'failed', error: input.systemError.error }
  }
  if (input.undeliveredMtimeMs !== undefined && (lastTranscriptMs === null || input.undeliveredMtimeMs >= lastTranscriptMs - 1_000)) return { status: 'running' }
  const lastType = input.analysis?.lastStepType
  if (!lastType) return { status: 'running' }
  const lastStatus = (input.analysis?.lastStepStatus ?? 'DONE').toUpperCase()
  if (lastStatus === 'RUNNING' || lastStatus === 'PENDING' || lastStatus === 'IN_PROGRESS') return { status: 'running' }
  if (lastType === 'PLANNER_RESPONSE' && (input.analysis?.lastStepToolCallCount ?? 0) === 0) {
    if (lastStatus === 'ERROR' || input.analysis?.lastStepError) {
      const err = input.analysis?.lastStepError ?? input.analysis?.lastError
      return err ? { status: 'failed', error: err } : { status: 'failed' }
    }
    return { status: lastStatus === 'CANCELLED' || lastStatus === 'CANCELED' ? 'cancelled' : 'completed' }
  }
  return { status: 'running' }
}

function recordSystemErrorEntry(
  record: Record<string, unknown> | undefined,
  fileMtimeMs: number,
  out: Map<string, SubagentSystemErrorInfo>,
): void {
  if (!record || optionalString(record.sender)?.toLowerCase() !== 'system') return
  const content = typeof record.content === 'string' ? record.content : ''
  const match = content ? SUBAGENT_SYSTEM_ERROR_RE.exec(content) : null
  const convId = match?.[1]?.trim(), errDetail = match?.[2]?.replace(/\s+/g, ' ').trim()
  if (!convId || !errDetail) return
  const timestampMs = parseIsoEpochMs(optionalString(record.timestamp)) ?? fileMtimeMs
  const prev = out.get(convId)
  if (!prev || timestampMs >= prev.timestampMs) out.set(convId, { error: clipText(errDetail, 240), timestampMs })
}

function buildSubagentDaemonMessages(steps: readonly ParsedTranscriptStep[]): {
  readonly messages: DaemonSession['messages']; readonly thinkingContent: string[]; readonly toolExecutions: Array<Record<string, unknown>>
} {
  const messages: DaemonSession['messages'] = [], thinkingContent: string[] = [], toolExecutions: Array<Record<string, unknown>> = []
  const pending: Array<{ readonly args: Record<string, unknown>; readonly id: string; readonly name: string }> = []
  for (const step of steps) {
    if (step.type === 'USER_INPUT' || step.type === 'SYSTEM_MESSAGE') {
      const cleaned = stripSystemMessageEnvelope(step.content)
      if (cleaned) messages.push({ role: 'user', content: clipText(cleaned, MAX_SUBAGENT_HISTORY_TEXT_CHARS) })
      continue
    }
    if (step.type === 'PLANNER_RESPONSE') {
      pending.length = 0
      const toolCalls = step.toolCalls.map((call, idx) => {
        const id = `agy-step-${step.stepIndex}-tc-${idx + 1}`
        pending.push({ id, name: call.name, args: isRecord(call.args) ? call.args : {} })
        return { id, type: 'function', function: { name: call.name, arguments: formatArgsPreview(call.args) } }
      })
      const thinking = step.thinking.trim()
      if (thinking) thinkingContent.push(clipText(thinking, MAX_SUBAGENT_HISTORY_TEXT_CHARS))
      messages.push({
        role: 'assistant', content: clipText(step.content, MAX_SUBAGENT_HISTORY_TEXT_CHARS),
        ...(thinking ? { thinking: clipText(thinking, MAX_SUBAGENT_HISTORY_TEXT_CHARS) } : {}),
        ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
      })
      continue
    }
    const matched = pending.shift(), toolCallId = matched?.id ?? `agy-step-${step.stepIndex}`, toolName = matched?.name ?? 'tool'
    const resultText = clipText(stripAgyToolTimestamps(step.error || step.content || ''), MAX_SUBAGENT_HISTORY_TEXT_CHARS)
    const isErr = step.status === 'ERROR' || Boolean(step.error)
    messages.push({ role: 'tool', tool_call_id: toolCallId, name: toolName, content: resultText })
    toolExecutions.push({
      toolCallId, name: toolName, inputs: matched?.args ?? {}, result: resultText, permitted: true, durationMs: 0,
      ...(isErr ? { error: resultText.slice(0, 240) || 'Tool execution failed' } : {}),
    })
  }
  return { messages, thinkingContent, toolExecutions }
}

function buildSubagentPayload(input: {
  readonly convId: string; readonly role: string; readonly typeName: string; readonly status: 'running' | 'completed' | 'failed' | 'cancelled'
  readonly error: string | undefined; readonly analysis: TranscriptAnalysis | undefined; readonly fileMtimeIso?: string
  readonly includeDetails?: boolean
}): JsonRpcPayload {
  const { convId, role, typeName, status, analysis, fileMtimeIso, includeDetails } = input
  const title = role || typeName || convId.slice(0, 8)
  const prompt = (analysis?.lastUserPrompt ?? '').slice(0, 16_000), output = (analysis?.lastAssistantText ?? '').slice(0, 16_000)
  const summary = (status === 'running' ? analysis?.currentActivity : undefined)
    ?? ((includeDetails ? output : analysis?.lastAssistantText) ? clipText((includeDetails ? output : analysis!.lastAssistantText!).replace(/\s+/g, ' '), 180) : undefined)
  const errorText = input.error ?? analysis?.lastError
  const createdAt = analysis?.firstCreatedAt ?? fileMtimeIso, updatedAt = analysis?.lastCreatedAt ?? fileMtimeIso
  return {
    id: convId, status, name: title, title, agent_id: typeName, history_session_id: convId,
    ...(analysis?.lastModel ? { model: analysis.lastModel } : {}),
    ...(summary ? { summary } : {}), ...(errorText ? { error: errorText } : {}),
    ...(createdAt ? { created_at: createdAt } : {}), ...(updatedAt ? { updated_at: updatedAt } : {}),
    ...(analysis ? { api_calls: analysis.apiCalls, tool_count: analysis.toolCount, input_tokens: analysis.inputTokens, output_tokens: analysis.outputTokens } : {}),
    ...(includeDetails ? { prompt, output, retained: true } : {}),
  }
}

const emptySwarmStatus = (sessionId: string): SwarmStatusSnapshot => ({
  active: false, session_id: sessionId, title: '', board: 'local', open_board: SWARM_OPEN_BOARD_MARKDOWN,
  head: 0, tail_from_seq: 1, overview: null,
  channels: [{ name: MAIN_CHANNEL, topic: '', created_by: COORDINATOR_NAME, archived: false, subscriber_count: 0 }],
  members: [],
})

const formatTaskFilesSig = (names: readonly string[], stats: ReadonlyMap<string, FileStatInfo>): string =>
  names.map(n => `${n}:${stats.get(n)?.size ?? 0}:${Math.trunc(stats.get(n)?.mtimeMs ?? 0)}`).join(',')

// ── AgyBrainBridge Class ─────────────────────────────────────────────────────

/** Read-only Antigravity brain filesystem bridge for Xerxes DaemonServer. */
export class AgyBrainBridge {
  private readonly options: AgyBrainBridgeOptions
  private readonly transcriptCache = new Map<string, CachedTranscriptEntry>()
  private readonly backgroundTasksCache = new Map<string, CachedBackgroundTasksEntry>()
  private readonly subagentErrorsCache = new Map<string, CachedSubagentErrorsEntry>()
  private readonly stepsCache = new Map<string, { readonly mtimeMs: number; readonly size: number; readonly items: readonly AgyTranscriptStepItem[] }>()
  private readonly swarmConvIdsCache = new Map<string, { readonly mtimeMs: number; readonly size: number; readonly ids: ReadonlySet<string> }>()
  private readonly subagentJsonCache = new Map<string, { readonly mtimeMs: number; readonly size: number; readonly record: Record<string, unknown> }>()
  private readonly undeliveredCache = new Map<string, { readonly dirMtimeMs: number; readonly entryCount: number; readonly latestMs: number | undefined }>()
  private readonly watches = new Map<string, WatchedSessionState>()
  private readonly pinnedArtifactsBySession = new Map<string, Set<string>>()
  private readonly artifactVersions = new Map<string, number>()

  constructor(options: AgyBrainBridgeOptions = {}) { this.options = options }

  resolveLocation(input: { readonly bindingCommand?: string; readonly externalSessionId: string }): AgyBrainLocation | undefined {
    return resolveAgyBrainLocation({
      externalSessionId: input.externalSessionId,
      ...(input.bindingCommand ? { bindingCommand: input.bindingCommand } : {}),
      ...(this.options.homeDir ? { homeDir: this.options.homeDir } : {}),
      ...(this.options.env ? { env: this.options.env } : {}),
    })
  }

  hasSwarmData(location: AgyBrainLocation): boolean {
    return ['swarm.json', 'members.json', 'board.jsonl'].some(f => pathExistsSync(join(location.swarmDir, f)))
  }

  listProtectedBrainRoots(): string[] {
    const homeDir = resolve(this.options.homeDir ?? this.options.env?.HOME ?? homedir())
    const roots: string[] = []
    const push = (c: string) => { const n = resolve(c); if (!roots.includes(n)) roots.push(n) }
    const explicit = this.options.env?.XERXES_AGY_BRAIN_ROOT?.trim()
    if (explicit) push(expandHome(explicit, homeDir))
    push(join(homeDir, '.gemini', 'antigravity-cli', 'brain'))
    push(join(homeDir, '.gemini', 'antigravity', 'brain'))
    return roots
  }

  async listAllowedPreviewRoots(location: AgyBrainLocation): Promise<string[]> {
    const roots: string[] = [], seen = new Set<string>(), resolvedRoot = resolve(location.brainRoot)
    let realRoot: string
    try { realRoot = await realpath(resolvedRoot) } catch { return roots }
    const pushIfDirectChild = async (candidateDir: string): Promise<void> => {
      const resolvedCandidate = resolve(candidateDir)
      if (dirname(resolvedCandidate) !== resolvedRoot) return
      try {
        const realCandidate = await realpath(resolvedCandidate)
        if (dirname(realCandidate) !== realRoot || !(await stat(realCandidate)).isDirectory()) return
        if (!seen.has(realCandidate)) { seen.add(realCandidate); roots.push(realCandidate) }
      } catch { /* missing/unreadable cannot authorize preview reads */ }
    }
    await pushIfDirectChild(location.sessionDir)
    const membersDoc = await readJsonFileSafe(join(location.swarmDir, 'members.json'))
    const rawMembers = membersDoc && isRecord(membersDoc.members) ? membersDoc.members : undefined
    if (rawMembers) {
      for (const value of Object.values(rawMembers)) {
        if (!isRecord(value)) continue
        const convId = optionalString(value.conversation_id)
        if (convId && isSafeId(convId)) await pushIfDirectChild(join(location.brainRoot, convId))
      }
    }
    return roots
  }

  watchedSessionCount(): number { return this.watches.size }

  activeTimerCount(): number {
    let count = 0
    for (const s of this.watches.values()) {
      if (s.debounceTimer !== undefined) count += 1
      if (s.pollTimer !== undefined) count += 1
    }
    return count
  }

  async readSwarmStatus(sessionId: string, location: AgyBrainLocation, modelDisplayMap?: ReadonlyMap<string, string>): Promise<SwarmStatusSnapshot> {
    return (await this.readSwarmDiskState(sessionId, location, modelDisplayMap)).status
  }

  async readSwarmBoard(location: AgyBrainLocation, options: AgyReadBoardOptions = {}): Promise<{ readonly head: number; readonly messages: SwarmBoardMessage[] }> {
    const rawBoard = await readTailBoundedUtf8(join(location.swarmDir, 'board.jsonl'), MAX_BOARD_FILE_BYTES)
    const all = rawBoard ? parseBoardMessagesFromText(rawBoard) : []
    const head = all.at(-1)?.seq ?? 0
    let filtered = all
    if (options.seqs?.length) {
      const wanted = new Set(options.seqs)
      filtered = all.filter(m => wanted.has(m.seq))
    } else {
      if (options.channel && options.channel !== '*') filtered = filtered.filter(m => m.channel === options.channel)
      if (options.since !== undefined) filtered = filtered.filter(m => m.seq > options.since!)
      if (options.limit !== undefined && options.limit > 0) {
        filtered = options.since !== undefined ? filtered.slice(0, options.limit) : filtered.slice(-options.limit)
      }
    }
    return { head, messages: filtered }
  }

  async inspectSwarmMember(sessionId: string, location: AgyBrainLocation, memberName: string, options: AgyInspectMemberOptions = {}): Promise<SwarmMemberInspectResult | undefined> {
    const cleanName = memberName.trim()
    if (!cleanName) throw new ValidationError('name', 'member name must not be empty')
    const parsed = await this.readSwarmDiskState(sessionId, location, options.modelDisplayMap)
    const member = parsed.status.members.find(m => m.name === cleanName)
    if (!member) return undefined
    const limit = typeof options.limit === 'number' && Number.isFinite(options.limit)
      ? Math.min(MAX_INSPECT_LIMIT, Math.max(1, Math.trunc(options.limit))) : DEFAULT_INSPECT_LIMIT
    const conversationId = member.conversation_id || location.externalSessionId
    const analysis = await this.readTranscriptAnalysis(location.brainRoot, conversationId, member.state, MAX_INSPECT_TRANSCRIPT_BYTES)
    const allMessages = analysis?.messages ?? [], startOffset = Math.max(0, allMessages.length - limit)
    return {
      session_id: sessionId, conversation_id: conversationId,
      member: {
        ...member,
        ...(analysis?.currentActivity ? { current_activity: analysis.currentActivity } : {}),
        ...(!member.error && analysis?.lastError ? { error: analysis.lastError } : {}),
      },
      activity: analysis?.activity ?? { phase: member.state === 'working' ? 'thinking' : 'idle', ...(member.state === 'working' ? { summary: 'Working…' } : {}), active_tools: [], recent_tools: [] },
      messages: allMessages.slice(startOffset).map((m, i) => ({ ...m, index: startOffset + i })),
      total_messages: allMessages.length,
    }
  }

  watchSession(params: AgyWatchSessionParams): void {
    const location = this.resolveLocation({ externalSessionId: params.externalSessionId, ...(params.bindingCommand ? { bindingCommand: params.bindingCommand } : {}) })
    if (!location) return
    const existing = this.watches.get(params.sessionId)
    if (existing && existing.location.sessionDir === location.sessionDir && existing.workspaceDir === params.workspaceDir) {
      existing.modelDisplayMap = params.modelDisplayMap
      if (params.onBackgroundChange) existing.onBackgroundChange = params.onBackgroundChange
      void this.ensureDirectoryWatchers(existing)
      return
    }
    if (existing) this.unwatchSession(params.sessionId)
    const state: WatchedSessionState = {
      sessionId: params.sessionId, workspaceDir: params.workspaceDir, location,
      modelDisplayMap: params.modelDisplayMap, onBackgroundChange: params.onBackgroundChange, onSwarmEvent: params.onSwarmEvent,
      lastSnapshot: undefined, lastBackgroundSig: '', lastBoardSeq: 0, lastActivities: new Map(),
      watchers: new Map(), debounceTimer: undefined, pollTimer: undefined, refreshing: false, refreshQueued: false,
    }
    this.watches.set(params.sessionId, state)
    void this.ensureDirectoryWatchers(state)
    void this.refreshWatchedSession(state)
  }

  refreshSession(sessionId: string): void {
    const state = this.watches.get(sessionId)
    if (!state) return
    void this.ensureDirectoryWatchers(state)
    this.scheduleWatchedRefresh(state)
  }

  unwatchSession(sessionId: string): void {
    const state = this.watches.get(sessionId)
    if (!state) return
    this.watches.delete(sessionId)
    if (state.debounceTimer !== undefined) { clearTimeout(state.debounceTimer); state.debounceTimer = undefined }
    if (state.pollTimer !== undefined) { clearInterval(state.pollTimer); state.pollTimer = undefined }
    for (const entry of state.watchers.values()) { try { entry.watcher.close() } catch { /* ignore */ } }
    state.watchers.clear()
  }

  dispose(): void {
    for (const id of [...this.watches.keys()]) this.unwatchSession(id)
    for (const c of [this.transcriptCache, this.backgroundTasksCache, this.subagentErrorsCache, this.stepsCache, this.swarmConvIdsCache, this.subagentJsonCache, this.undeliveredCache]) c.clear()
  }

  // ── Artifacts (strictly read-only) ────────────────────────────────────────

  setSessionPinnedArtifactIds(sessionId: string, pinnedIds: Iterable<string>): void {
    const set = new Set<string>()
    for (const id of pinnedIds) if (parseAgyArtifactFilename(id)) set.add(id)
    if (set.size > 0) this.pinnedArtifactsBySession.set(sessionId, set); else this.pinnedArtifactsBySession.delete(sessionId)
  }
  getSessionPinnedArtifactIds(sessionId: string): string[] { return [...(this.pinnedArtifactsBySession.get(sessionId) ?? [])] }
  private ensurePinnedLoaded(sessionId: string, persisted?: readonly string[]): void {
    if (persisted && !this.pinnedArtifactsBySession.has(sessionId)) this.setSessionPinnedArtifactIds(sessionId, persisted)
  }

  async listArtifacts(sessionId: string, location: AgyBrainLocation, persistedPinnedIds?: readonly string[]): Promise<readonly ArtifactSummary[]> {
    this.ensurePinnedLoaded(sessionId, persistedPinnedIds)
    const dir = await artifactDirectory(location)
    if (!dir) return []
    let entries: string[]
    try { entries = await readdir(dir) } catch { return [] }
    const summaries: ArtifactSummary[] = []
    for (const f of entries) {
      if (!isValidAgyArtifactFilename(f)) continue
      const row = await this.projectArtifact(sessionId, dir, f, 'list')
      if (row) summaries.push(row.summary)
    }
    return summaries.sort(compareArtifactSummaries)
  }

  async readArtifact(sessionId: string, location: AgyBrainLocation, id: string, persistedPinnedIds?: readonly string[]): Promise<Artifact | undefined> {
    this.ensurePinnedLoaded(sessionId, persistedPinnedIds)
    const f = parseAgyArtifactFilename(id)
    const dir = f && await artifactDirectory(location)
    const doc = f && dir ? await this.projectArtifact(sessionId, dir, f, 'read') : undefined
    if (doc?.content === undefined) return undefined
    const { size: _size, ...metadata } = doc.summary
    return { ...metadata, content: doc.content }
  }

  async pinArtifact(sessionId: string, location: AgyBrainLocation, id: string, pinned: boolean, persistedPinnedIds?: readonly string[]): Promise<ArtifactSummary | undefined> {
    this.ensurePinnedLoaded(sessionId, persistedPinnedIds)
    const f = parseAgyArtifactFilename(id), dir = f && await artifactDirectory(location)
    const existing = f && dir ? (await this.projectArtifact(sessionId, dir, f, 'pin'))?.summary : undefined
    if (!existing) return undefined
    let set = this.pinnedArtifactsBySession.get(sessionId)
    if (!set) { set = new Set(); this.pinnedArtifactsBySession.set(sessionId, set) }
    if (pinned) set.add(existing.id); else set.delete(existing.id)
    return { ...existing, pinned }
  }

  // ── Background Tasks, Schedules & Live Logs ──────────────────────────────

  private lookupBgCache(sessionDir: string, mtimeMs: number, size: number, taskFilesSig: string): readonly AgyBackgroundTaskSnapshot[] | undefined {
    const c = this.backgroundTasksCache.get(sessionDir)
    return c && c.mtimeMs === mtimeMs && c.size === size && c.taskFilesSig === taskFilesSig ? c.tasks : undefined
  }

  private commitBgCache(location: AgyBrainLocation, cwd: string, mtimeMs: number, size: number, taskFilesSig: string, taskFileStats: ReadonlyMap<string, FileStatInfo>, raw: string | undefined): readonly AgyBackgroundTaskSnapshot[] {
    const tasks = projectAgyBackgroundTasksFromSteps(raw ? parseTranscriptSteps(raw) : [], location, taskFileStats, cwd)
    setCacheBounded(this.backgroundTasksCache, 64, location.sessionDir, { mtimeMs, size, taskFilesSig, tasks })
    return tasks
  }

  /** Async background task projection using `fs/promises`, sharing `backgroundTasksCache` with the sync API. */
  async listBackgroundTasks(location: AgyBrainLocation, cwd = ''): Promise<readonly AgyBackgroundTaskSnapshot[]> {
    const transcriptPath = join(location.logsDir, 'transcript.jsonl')
    let mtimeMs = 0, size = 0
    try { const st = await stat(transcriptPath); mtimeMs = st.mtimeMs; size = st.size } catch { /* absent */ }
    const taskFileStats = new Map<string, FileStatInfo>()
    let taskFileNames: string[] = []
    try {
      taskFileNames = (await readdir(location.tasksDir)).filter(isValidAgyTaskLogFilename).sort()
      await Promise.all(taskFileNames.map(async name => {
        try { const st = await stat(join(location.tasksDir, name)); taskFileStats.set(name, { mtimeMs: st.mtimeMs, size: st.size }) } catch { /* vanished */ }
      }))
    } catch { taskFileNames = [] }
    const sig = formatTaskFilesSig(taskFileNames, taskFileStats)
    return this.lookupBgCache(location.sessionDir, mtimeMs, size, sig)
      ?? this.commitBgCache(location, cwd, mtimeMs, size, sig, taskFileStats, mtimeMs > 0 ? await readTailBoundedUtf8(transcriptPath, MAX_BG_TRANSCRIPT_BYTES) : undefined)
  }

  listBackgroundTasksSync(location: AgyBrainLocation, cwd = ''): readonly AgyBackgroundTaskSnapshot[] {
    const transcriptPath = join(location.logsDir, 'transcript.jsonl'), tStat = safeStatSync(transcriptPath)
    const mtimeMs = tStat?.mtimeMs ?? 0, size = tStat?.size ?? 0
    const taskFileNames = safeReaddirSync(location.tasksDir).filter(isValidAgyTaskLogFilename).sort()
    const taskFileStats = new Map<string, FileStatInfo>()
    for (const name of taskFileNames) { const st = safeStatSync(join(location.tasksDir, name)); if (st) taskFileStats.set(name, { mtimeMs: st.mtimeMs, size: st.size }) }
    const sig = formatTaskFilesSig(taskFileNames, taskFileStats)
    return this.lookupBgCache(location.sessionDir, mtimeMs, size, sig)
      ?? this.commitBgCache(location, cwd, mtimeMs, size, sig, taskFileStats, mtimeMs > 0 ? readTailBoundedUtf8Sync(transcriptPath, MAX_BG_TRANSCRIPT_BYTES, tStat) : undefined)
  }

  readLatestUpdateStepsSync(location: AgyBrainLocation): readonly AgyTranscriptStepItem[] {
    const transcriptPath = join(location.logsDir, 'transcript.jsonl'), st = safeStatSync(transcriptPath)
    if (!st || st.mtimeMs <= 0 || st.size <= 0) return []
    const cached = this.stepsCache.get(location.sessionDir)
    if (cached && cached.mtimeMs === st.mtimeMs && cached.size === st.size) return cached.items
    const raw = readTailBoundedUtf8Sync(transcriptPath, MAX_BG_TRANSCRIPT_BYTES, st)
    const items = extractLatestUpdateStepsFromSteps(raw ? parseTranscriptSteps(raw) : [])
    setCacheBounded(this.stepsCache, 64, location.sessionDir, { mtimeMs: st.mtimeMs, size: st.size, items })
    return items
  }

  inspectBackgroundTask(location: AgyBrainLocation, taskId: string, maxOutputChars = 24_000, cwd = '', fallbackTask?: AgyBackgroundTaskSnapshot): JsonRpcPayload | undefined {
    const cleanId = taskId.trim(), rawTarget = cleanId.startsWith(AGY_TASK_ID_PREFIX) ? cleanId.slice(AGY_TASK_ID_PREFIX.length) : cleanId
    if (!rawTarget) return undefined
    const matched = this.listBackgroundTasksSync(location, cwd).find(t => t.id === cleanId || t.rawTaskId === rawTarget) ?? fallbackTask
    const inferredLog = matched?.logFileName ?? inferAgyTaskLogFilename(rawTarget)
    let output = '', truncated = false
    if (inferredLog && isValidAgyTaskLogFilename(inferredLog)) {
      const cap = Math.max(1024, Math.min(maxOutputChars, MAX_BG_LOG_INSPECT_CHARS))
      const raw = readTailBoundedUtf8Sync(join(location.tasksDir, inferredLog), cap * 2)
      if (raw !== undefined) { truncated = raw.length > cap; output = truncated ? raw.slice(raw.length - cap) : raw }
    }
    if (!output && matched?.outputPreview) output = matched.outputPreview
    if (!matched && !output) return undefined
    const title = matched?.title || rawTarget, running = matched ? matched.state === 'running' || matched.state === 'scheduled' : false
    return {
      id: matched?.id ?? `${AGY_TASK_ID_PREFIX}${rawTarget}`,
      kind: matched?.isDaemon ? 'daemon' : matched?.kind === 'schedule' ? 'schedule' : 'background',
      label: matched?.label || title.slice(0, 120), command: title, cwd: cwd || matched?.detail || '',
      running, startedAt: matched?.startedAt ?? Date.now(), ...(matched?.endedAt ? { endedAt: matched.endedAt } : {}),
      exitCode: matched?.exitCode ?? null, outputChars: output.length, output, outputTruncated: truncated,
      canWrite: false, canInterrupt: running, canKill: running, source: 'antigravity', rawTaskId: matched?.rawTaskId ?? rawTarget,
    }
  }

  // ── Non-Swarm Subagents ───────────────────────────────────────────────────

  private async readSubagentSystemErrors(messagesDir: string): Promise<ReadonlyMap<string, SubagentSystemErrorInfo>> {
    let dirMtimeMs: number, entries: string[]
    try { dirMtimeMs = (await stat(messagesDir)).mtimeMs; entries = await readdir(messagesDir) } catch { return new Map() }
    const hit = this.subagentErrorsCache.get(messagesDir)
    if (hit && hit.dirMtimeMs === dirMtimeMs && hit.entryCount === entries.length) return hit.errorsByConvId
    const out = new Map<string, SubagentSystemErrorInfo>()
    for (const name of entries) {
      if (!name.endsWith('.json') || name === 'read.json') continue
      const p = join(messagesDir, name)
      try { const st = await stat(p); if (st.isFile() && st.size > 0 && st.size <= MAX_SYSTEM_ERROR_MESSAGE_BYTES) recordSystemErrorEntry(await readJsonFileSafe(p), st.mtimeMs, out) } catch { /* skip */ }
    }
    setCacheBounded(this.subagentErrorsCache, 64, messagesDir, { dirMtimeMs, entryCount: entries.length, errorsByConvId: out })
    return out
  }

  private readSubagentSystemErrorsSync(messagesDir: string): ReadonlyMap<string, SubagentSystemErrorInfo> {
    const dirStat = safeStatSync(messagesDir)
    if (!dirStat) return new Map()
    const entries = safeReaddirSync(messagesDir), hit = this.subagentErrorsCache.get(messagesDir)
    if (hit && hit.dirMtimeMs === dirStat.mtimeMs && hit.entryCount === entries.length) return hit.errorsByConvId
    const out = new Map<string, SubagentSystemErrorInfo>()
    for (const name of entries) {
      if (!name.endsWith('.json') || name === 'read.json') continue
      const p = join(messagesDir, name), st = safeStatSync(p)
      if (st?.isFile() && st.size > 0 && st.size <= MAX_SYSTEM_ERROR_MESSAGE_BYTES) recordSystemErrorEntry(readJsonFileSafeSync(p, st), st.mtimeMs, out)
    }
    setCacheBounded(this.subagentErrorsCache, 64, messagesDir, { dirMtimeMs: dirStat.mtimeMs, entryCount: entries.length, errorsByConvId: out })
    return out
  }

  private async latestUndeliveredMessageMtimeMs(brainRoot: string, conversationId: string): Promise<number | undefined> {
    if (!EXTERNAL_SESSION_ID_PATTERN.test(conversationId)) return undefined
    const dir = join(brainRoot, conversationId, '.system_generated', 'messages', 'undelivered')
    let dirMtimeMs: number, entries: string[]
    try { dirMtimeMs = (await stat(dir)).mtimeMs; entries = await readdir(dir) } catch { return undefined }
    const hit = this.undeliveredCache.get(dir)
    if (hit && hit.dirMtimeMs === dirMtimeMs && hit.entryCount === entries.length) return hit.latestMs
    let latestMs: number | undefined
    for (const name of entries) {
      if (!name || name.startsWith('.')) continue
      try { const st = await stat(join(dir, name)); if (st.isFile() && (latestMs === undefined || st.mtimeMs > latestMs)) latestMs = st.mtimeMs } catch { /* skip */ }
    }
    setCacheBounded(this.undeliveredCache, 128, dir, { dirMtimeMs, entryCount: entries.length, latestMs })
    return latestMs
  }

  private latestUndeliveredMessageMtimeMsSync(brainRoot: string, conversationId: string): number | undefined {
    if (!EXTERNAL_SESSION_ID_PATTERN.test(conversationId)) return undefined
    const dir = join(brainRoot, conversationId, '.system_generated', 'messages', 'undelivered'), dirStat = safeStatSync(dir)
    if (!dirStat) return undefined
    const entries = safeReaddirSync(dir), hit = this.undeliveredCache.get(dir)
    if (hit && hit.dirMtimeMs === dirStat.mtimeMs && hit.entryCount === entries.length) return hit.latestMs
    let latestMs: number | undefined
    for (const name of entries) {
      if (!name || name.startsWith('.')) continue
      const st = safeStatSync(join(dir, name))
      if (st?.isFile() && (latestMs === undefined || st.mtimeMs > latestMs)) latestMs = st.mtimeMs
    }
    setCacheBounded(this.undeliveredCache, 128, dir, { dirMtimeMs: dirStat.mtimeMs, entryCount: entries.length, latestMs })
    return latestMs
  }

  private readCachedSubagentJsonSync(fullPath: string, st: Stats): Record<string, unknown> | undefined {
    const hit = this.subagentJsonCache.get(fullPath)
    if (hit && hit.mtimeMs === st.mtimeMs && hit.size === st.size) return hit.record
    const record = readJsonFileSafeSync(fullPath, st)
    if (record) setCacheBounded(this.subagentJsonCache, 256, fullPath, { mtimeMs: st.mtimeMs, size: st.size, record })
    return record
  }

  private readSwarmConversationIdsSync(location: AgyBrainLocation): ReadonlySet<string> {
    const membersPath = join(location.swarmDir, 'members.json'), st = safeStatSync(membersPath)
    if (!st?.isFile()) return new Set()
    const hit = this.swarmConvIdsCache.get(membersPath)
    if (hit && hit.mtimeMs === st.mtimeMs && hit.size === st.size) return hit.ids
    const ids = new Set<string>(), doc = readJsonFileSafeSync(membersPath, st)
    if (doc && isRecord(doc.members)) {
      for (const v of Object.values(doc.members)) { const id = isRecord(v) ? optionalString(v.conversation_id) : undefined; if (id) ids.add(id) }
    }
    setCacheBounded(this.swarmConvIdsCache, 64, membersPath, { mtimeMs: st.mtimeMs, size: st.size, ids })
    return ids
  }

  listSubagentSnapshotsSync(location: AgyBrainLocation): JsonRpcPayload[] {
    const entries = safeReaddirSync(location.subagentsDir)
    if (entries.length === 0) return []
    const swarmConvIds = this.readSwarmConversationIdsSync(location), systemErrors = this.readSubagentSystemErrorsSync(location.messagesDir)
    const rows: JsonRpcPayload[] = []
    for (const filename of entries.sort()) {
      if (!filename.endsWith('.json')) continue
      const fullPath = join(location.subagentsDir, filename), st = safeStatSync(fullPath)
      const record = st?.isFile() ? this.readCachedSubagentJsonSync(fullPath, st) : undefined
      if (!record || !st) continue
      const convId = optionalString(record.conversationId) ?? optionalString(record.conversation_id)
      if (!convId || !EXTERNAL_SESSION_ID_PATTERN.test(convId)) continue
      const desc = isRecord(record.subagentDescriptor) ? record.subagentDescriptor : undefined
      const role = optionalString(desc?.role) ?? '', typeName = optionalString(desc?.typeName) ?? 'subagent'
      if (SWARM_WORKER_ROLE_PATTERN.test(role) || swarmConvIds.has(convId)) continue
      const rawState = optionalString(record.state), rawStatus = mapSubagentState(rawState)
      const analysis = this.readTranscriptAnalysisSync(location.brainRoot, convId, rawStatus === 'running' ? 'working' : 'waiting', MAX_ACTIVITY_TRANSCRIPT_BYTES)
      const resolved = resolveAgySubagentStatus({
        rawState, analysis, systemError: systemErrors.get(convId),
        undeliveredMtimeMs: rawStatus === 'running' ? this.latestUndeliveredMessageMtimeMsSync(location.brainRoot, convId) : undefined,
      })
      rows.push(buildSubagentPayload({ convId, role, typeName, status: resolved.status, error: resolved.error, analysis, fileMtimeIso: st.mtime.toISOString() }))
    }
    return rows
  }

  async inspectSubagent(location: AgyBrainLocation, taskId: string, options: { readonly before?: unknown; readonly limit?: number } = {}): Promise<AgySubagentInspectResult | undefined> {
    const cleanId = taskId.trim()
    if (!cleanId || !EXTERNAL_SESSION_ID_PATTERN.test(cleanId)) return undefined
    const record = await readJsonFileSafe(join(location.subagentsDir, `${cleanId}.json`))
    if (!record) return undefined
    const convId = optionalString(record.conversationId) ?? optionalString(record.conversation_id) ?? cleanId
    const desc = isRecord(record.subagentDescriptor) ? record.subagentDescriptor : undefined
    const role = optionalString(desc?.role) ?? ''
    if (SWARM_WORKER_ROLE_PATTERN.test(role)) return undefined
    const typeName = optionalString(desc?.typeName) ?? 'subagent', rawState = optionalString(record.state), rawStatus = mapSubagentState(rawState)
    const [raw, systemErrors, undeliveredMtimeMs] = await Promise.all([
      readTailBoundedUtf8(join(location.brainRoot, convId, '.system_generated', 'logs', 'transcript.jsonl'), MAX_INSPECT_TRANSCRIPT_BYTES),
      this.readSubagentSystemErrors(location.messagesDir),
      rawStatus === 'running' ? this.latestUndeliveredMessageMtimeMs(location.brainRoot, convId) : Promise.resolve(undefined),
    ])
    const steps = raw ? parseTranscriptSteps(raw) : [], analysis = analyzeTranscriptSteps(steps, rawStatus === 'running' ? 'working' : 'waiting')
    const resolved = resolveAgySubagentStatus({ rawState, analysis: steps.length > 0 ? analysis : undefined, undeliveredMtimeMs, systemError: systemErrors.get(convId) })
    const agent = buildSubagentPayload({ convId, role, typeName, status: resolved.status, error: resolved.error, analysis, includeDetails: true })
    if (options.limit === undefined) return { agent }
    const syn = buildSubagentDaemonMessages(steps)
    const page = sessionHistoryPage({ id: convId, messages: syn.messages, toolExecutions: syn.toolExecutions, thinkingContent: syn.thinkingContent }, options.limit, options.before)
    return { agent, history_session_id: convId, history: page as unknown as JsonRpcPayload }
  }

  // ── Internal Read-Only Helpers ────────────────────────────────────────────

  private async projectArtifact(sessionId: string, dir: string, filename: string, mode: 'list' | 'read' | 'pin'): Promise<{ summary: ArtifactSummary; content?: string } | undefined> {
    const filePath = join(dir, filename), kind = artifactKindFromFilename(filename)
    const limit = kind === 'html' ? MAX_AGY_HTML_BYTES : kind === 'image' ? MAX_AGY_IMAGE_ARTIFACT_BYTES : MAX_ARTIFACT_CONTENT_BYTES
    // The panel polls the list. Only a read needs the entire interactive document.
    const headerOnly = kind === 'html' && mode !== 'read'
    const file = await artifactFile(filePath, limit, headerOnly ? HTML_TITLE_PREFIX_BYTES : limit)
    if (!file) return undefined
    const { st, bytes } = file
    if (kind === 'html' && st.size === 0) {
      if (mode === 'list') return undefined
      throw new Error('This Antigravity document is empty. Retry when it finishes saving.')
    }
    if (!bytes) {
      if (mode === 'list') return undefined
      throw new Error(`This Antigravity artifact exceeds the ${limit / 1024 / 1024} MiB preview limit. Reduce the file size and retry.`)
    }
    let content: string
    if (kind === 'image') {
      if (bytes.length === 0) return undefined
      if (extname(filename).toLowerCase() === '.svg') {
        try { if (!AGY_SVG_ROOT_RE.test(new TextDecoder('utf-8', { fatal: true }).decode(bytes))) return undefined } catch { return undefined }
        content = `data:image/svg+xml;base64,${bytes.toString('base64')}`
      } else {
        const sniffed = sniffImageMediaType(bytes)
        if (!sniffed) return undefined
        content = `data:${sniffed};base64,${bytes.toString('base64')}`
      }
    } else {
      content = bytes.toString('utf8')
      if (kind === 'html' && mode === 'read' && bytes.length > MAX_ARTIFACT_CONTENT_BYTES && Buffer.byteLength(JSON.stringify(content)) > MAX_AGY_ENCODED_HTML_BYTES) {
        throw new Error('This Antigravity preview exceeds 15 MiB when encoded for transfer. Reduce the HTML size and retry.')
      }
    }
    const meta = await artifactMetadata(filePath), id = `${AGY_ARTIFACT_PREFIX}${filename}`, metaTitle = optionalString(meta?.title)
    const summary: ArtifactSummary = {
      id, kind, size: headerOnly ? st.size : Buffer.byteLength(content), title: metaTitle ? metaTitle.slice(0, MAX_ARTIFACT_TITLE_CHARS) : humanizeArtifactTitle(filename, content, kind),
      created_at: (st.birthtimeMs > 0 ? st.birthtime : st.mtime).toISOString(),
      updated_at: normalizeIsoTimestamp(meta?.updatedAt, st.mtime.toISOString()),
      pinned: this.pinnedArtifactsBySession.get(sessionId)?.has(id) === true,
      version: this.artifactVersions.get(`${sessionId}:${id}`) ?? 1,
    }
    return mode === 'read' ? { summary, content } : { summary }
  }

  private async readSwarmDiskState(sessionId: string, location: AgyBrainLocation, modelDisplayMap?: ReadonlyMap<string, string>): Promise<ParsedSwarmDiskState> {
    const [swarmDoc, membersDoc, planDoc, rawBoard] = await Promise.all([
      readJsonFileSafe(join(location.swarmDir, 'swarm.json')),
      readJsonFileSafe(join(location.swarmDir, 'members.json')),
      readJsonFileSafe(join(location.swarmDir, 'plan.json')),
      readTailBoundedUtf8(join(location.swarmDir, 'board.jsonl'), MAX_BOARD_FILE_BYTES),
    ])
    if (!swarmDoc && !membersDoc && !(rawBoard && rawBoard.length > 0)) {
      return { exists: false, status: emptySwarmStatus(sessionId), messages: [], activitiesByMember: new Map() }
    }
    const messages = rawBoard ? parseBoardMessagesFromText(rawBoard) : []
    const lastPostByAgent = new Map<string, { readonly seq: number; readonly time: string }>()
    const briefAuthorByTarget = new Map<string, string>()
    const channelNames = new Set<string>([MAIN_CHANNEL])
    for (const msg of messages) {
      channelNames.add(msg.channel)
      lastPostByAgent.set(msg.agent, { seq: msg.seq, time: msg.time })
      if (msg.kind === 'brief' && msg.mentions.length > 0) {
        const target = /^@([a-z0-9][a-z0-9_-]{0,23})\b/i.exec(msg.text.trim())?.[1]?.toLowerCase() ?? msg.mentions[0]
        if (target && !briefAuthorByTarget.has(target)) briefAuthorByTarget.set(target, msg.agent)
      }
    }

    const rawMembersRecord = membersDoc && isRecord(membersDoc.members) ? membersDoc.members : {}
    const memberNames = Object.keys(rawMembersRecord)
    const groupCounts = new Map<string, number>()
    for (const name of memberNames) {
      const p = GROUP_SUFFIX_PATTERN.exec(name)?.[1]?.toLowerCase()
      if (p) groupCounts.set(p, (groupCounts.get(p) ?? 0) + 1)
    }
    const orderedNames = [...memberNames].sort((a, b) => (a === COORDINATOR_NAME ? -1 : b === COORDINATOR_NAME ? 1 : a.localeCompare(b)))

    let narratorConvId: string | undefined, narratorName: string | undefined
    const activitiesByMember = new Map<string, SwarmMemberActivitySnapshot>(), memberSnapshots: SwarmMemberSnapshot[] = []
    let maxObservedSeq = messages.at(-1)?.seq ?? 0

    for (const name of orderedNames) {
      const rawValue = rawMembersRecord[name]
      if (!isRecord(rawValue)) continue
      const raw = rawValue as unknown as RawAgyMember
      const role = inferAgyMemberRole(name, optionalString(raw.role)), mapped = mapAgyMemberState(raw)
      const convId = optionalString(raw.conversation_id) ?? (role === 'coordinator' ? location.externalSessionId : undefined)
      if (role === 'narrator' && convId && !narratorConvId) { narratorConvId = convId; narratorName = name }
      const model = optionalString(raw.applied_model) ?? optionalString(raw.model) ?? optionalString(raw.desired_model) ?? ''
      const modelDisplayName = (model ? modelDisplayMap?.get(model) : undefined) ?? optionalString(raw.model_display_name) ?? model
      const memberChannels = Array.isArray(raw.channels) ? raw.channels.filter((i): i is string => typeof i === 'string' && i.trim().length > 0) : [MAIN_CHANNEL]
      for (const ch of memberChannels) channelNames.add(ch)
      const lastReadSeq = Math.max(0, Math.trunc(finiteNumber(raw.last_read_seq) ?? 0)), lastPost = lastPostByAgent.get(name)
      maxObservedSeq = Math.max(maxObservedSeq, lastReadSeq, lastPost?.seq ?? 0, mapped.parked_since ?? 0)

      let currentActivity: string | undefined, transcriptError: string | undefined
      if (convId && mapped.state === 'working') {
        const analysis = await this.readTranscriptAnalysis(location.brainRoot, convId, mapped.state, MAX_ACTIVITY_TRANSCRIPT_BYTES)
        if (analysis) { activitiesByMember.set(name, analysis.activity); currentActivity = analysis.currentActivity; transcriptError = analysis.lastError }
      }
      const grpPrefix = GROUP_SUFFIX_PATTERN.exec(name)?.[1]?.toLowerCase()
      const inferredGroup = optionalString(raw.group) ?? (grpPrefix && (groupCounts.get(grpPrefix) ?? 0) >= 2 ? grpPrefix : undefined)
      const addedBy = optionalString(raw.added_by) ?? (role !== 'coordinator' ? briefAuthorByTarget.get(name.toLowerCase()) : undefined)
      const workspacePath = optionalString(raw.workspace_path), memberError = optionalString(raw.error) ?? transcriptError

      memberSnapshots.push({
        name, role, model, model_display_name: modelDisplayName,
        workspace: normalizeWorkspaceMode(optionalString(raw.workspace_mode)),
        channels: memberChannels.length > 0 ? memberChannels : [MAIN_CHANNEL],
        state: mapped.state, killed: mapped.killed, last_read_seq: lastReadSeq,
        ...(inferredGroup ? { group: inferredGroup } : {}), ...(addedBy ? { added_by: addedBy } : {}),
        ...(workspacePath ? { workspace_path: workspacePath } : {}), ...(convId ? { conversation_id: convId } : {}),
        ...(currentActivity ? { current_activity: currentActivity } : {}),
        ...(mapped.parked_since !== undefined ? { parked_since: mapped.parked_since } : {}),
        ...(mapped.mentions_only !== undefined ? { mentions_only: mapped.mentions_only } : {}),
        ...(lastPost ? { last_post_seq: lastPost.seq, last_post_time: lastPost.time } : {}),
        ...(memberError ? { error: memberError } : {}),
      })
    }

    const viewDoc = (narratorConvId ? await readJsonFileSafe(join(location.brainRoot, narratorConvId, 'swarm_view', 'view.json')) : undefined)
      ?? (await readJsonFileSafe(join(location.sessionDir, 'swarm_view', 'view.json')))
    const channels: SwarmChannelSummary[] = [...channelNames]
      .sort((a, b) => (a === MAIN_CHANNEL ? -1 : b === MAIN_CHANNEL ? 1 : a.localeCompare(b)))
      .map(name => ({ name, topic: '', created_by: COORDINATOR_NAME, archived: false, subscriber_count: memberSnapshots.filter(m => !m.killed && m.channels.includes(name)).length }))

    return {
      exists: true, messages, activitiesByMember, ...(narratorConvId ? { narratorConvId } : {}),
      status: {
        active: memberSnapshots.length > 0 || messages.length > 0, session_id: sessionId,
        title: optionalString(membersDoc?.title) ?? '', board: 'local', open_board: SWARM_OPEN_BOARD_MARKDOWN,
        head: maxObservedSeq, tail_from_seq: 1, overview: synthesizeSwarmOverview(viewDoc, planDoc, narratorName),
        channels, members: memberSnapshots,
      },
    }
  }

  private lookupTranscriptCache(cacheKey: string, st: Stats, maxBytes: number): TranscriptAnalysis | undefined {
    const c = this.transcriptCache.get(cacheKey)
    return c && c.mtimeMs === st.mtimeMs && c.size === st.size && c.maxBytes >= maxBytes ? c.analysis : undefined
  }

  private commitTranscriptAnalysis(key: string, st: Stats, maxBytes: number, memberState: SwarmMemberState, raw: string | undefined): TranscriptAnalysis | undefined {
    if (raw === undefined) return undefined
    const analysis = analyzeTranscriptSteps(parseTranscriptSteps(raw), memberState)
    setCacheBounded(this.transcriptCache, 128, key, { mtimeMs: st.mtimeMs, size: st.size, maxBytes, analysis })
    return analysis
  }

  private async readTranscriptAnalysis(brainRoot: string, conversationId: string, memberState: SwarmMemberState, maxBytes: number): Promise<TranscriptAnalysis | undefined> {
    if (!EXTERNAL_SESSION_ID_PATTERN.test(conversationId)) return undefined
    const p = join(brainRoot, conversationId, '.system_generated', 'logs', 'transcript.jsonl')
    let st: Stats
    try { st = await stat(p) } catch { return undefined }
    if (!st.isFile()) return undefined
    const key = `${p}|${memberState}`
    return this.lookupTranscriptCache(key, st, maxBytes) ?? this.commitTranscriptAnalysis(key, st, maxBytes, memberState, await readTailBoundedUtf8(p, maxBytes))
  }

  private readTranscriptAnalysisSync(brainRoot: string, conversationId: string, memberState: SwarmMemberState, maxBytes: number): TranscriptAnalysis | undefined {
    if (!EXTERNAL_SESSION_ID_PATTERN.test(conversationId)) return undefined
    const p = join(brainRoot, conversationId, '.system_generated', 'logs', 'transcript.jsonl'), st = safeStatSync(p)
    if (!st?.isFile()) return undefined
    const key = `${p}|${memberState}`
    return this.lookupTranscriptCache(key, st, maxBytes) ?? this.commitTranscriptAnalysis(key, st, maxBytes, memberState, readTailBoundedUtf8Sync(p, maxBytes, st))
  }

  private syncWatcherSlot(state: WatchedSessionState, slot: WatchSlot, desiredDir: string | undefined): void {
    if (this.watches.get(state.sessionId) !== state || !desiredDir) return
    const cur = state.watchers.get(slot)
    if (cur?.dir === desiredDir) return
    if (cur) { try { cur.watcher.close() } catch { /* ignore */ }; state.watchers.delete(slot) }
    try {
      const watcher = watch(desiredDir, () => this.scheduleWatchedRefresh(state))
      watcher.on('error', () => { if (state.watchers.get(slot)?.watcher === watcher) { try { watcher.close() } catch { /* ignore */ }; state.watchers.delete(slot) } })
      state.watchers.set(slot, { dir: desiredDir, watcher })
    } catch { /* fallback polling handles unavailable fs.watch */ }
  }

  private async ensureDirectoryWatchers(state: WatchedSessionState, narratorConvId?: string): Promise<void> {
    if (this.watches.get(state.sessionId) !== state) return
    const [swarmDir, tasksDir, logsDir, narratorDir] = await Promise.all([
      firstExistingDirAsync([state.location.swarmDir, join(state.location.sessionDir, '.system_generated'), state.location.sessionDir]),
      firstExistingDirAsync([state.location.tasksDir]), firstExistingDirAsync([state.location.logsDir]),
      narratorConvId ? firstExistingDirAsync([join(state.location.brainRoot, narratorConvId, 'swarm_view'), join(state.location.brainRoot, narratorConvId)]) : Promise.resolve(undefined),
    ])
    if (this.watches.get(state.sessionId) !== state) return
    this.syncWatcherSlot(state, 'swarm', swarmDir); this.syncWatcherSlot(state, 'tasks', tasksDir); this.syncWatcherSlot(state, 'logs', logsDir)
    if (narratorConvId) this.syncWatcherSlot(state, 'narrator', narratorDir)
  }

  private scheduleWatchedRefresh(state: WatchedSessionState): void {
    if (this.watches.get(state.sessionId) !== state) return
    if (state.debounceTimer !== undefined) clearTimeout(state.debounceTimer)
    state.debounceTimer = setTimeout(() => { state.debounceTimer = undefined; void this.refreshWatchedSession(state) }, this.options.debounceMs ?? DEFAULT_WATCH_DEBOUNCE_MS)
    state.debounceTimer.unref?.()
  }

  private syncWorkingPollTimer(state: WatchedSessionState, hasWorking: boolean): void {
    if (this.watches.get(state.sessionId) !== state) return
    if (hasWorking) {
      if (state.pollTimer === undefined) {
        state.pollTimer = setInterval(() => { void this.refreshWatchedSession(state) }, this.options.pollIntervalMs ?? DEFAULT_WORKING_POLL_INTERVAL_MS)
        state.pollTimer.unref?.()
      }
    } else if (state.pollTimer !== undefined) { clearInterval(state.pollTimer); state.pollTimer = undefined }
  }

  private async refreshWatchedSession(state: WatchedSessionState): Promise<void> {
    if (this.watches.get(state.sessionId) !== state) return
    if (state.refreshing) { state.refreshQueued = true; return }
    state.refreshing = true
    try {
      const [parsed, bgTasks] = await Promise.all([this.readSwarmDiskState(state.sessionId, state.location, state.modelDisplayMap), this.listBackgroundTasks(state.location)])
      if (this.watches.get(state.sessionId) !== state) return
      void this.ensureDirectoryWatchers(state, parsed.narratorConvId)
      const nextStatus = parsed.status, bgSig = bgTasks.map(t => `${t.id}:${t.state}:${t.endedAt ?? ''}:${t.exitCode ?? ''}`).join('|')
      if (bgSig !== state.lastBackgroundSig) {
        const hadPrev = state.lastBackgroundSig !== '' || bgTasks.length > 0
        state.lastBackgroundSig = bgSig
        if (hadPrev) state.onBackgroundChange?.()
      }
      this.syncWorkingPollTimer(state, (nextStatus.active && nextStatus.members.some(m => m.state === 'working')) || bgTasks.some(t => t.state === 'running' || t.state === 'scheduled'))
      const nextActSigs = new Map<string, string>()
      for (const [name, act] of parsed.activitiesByMember) nextActSigs.set(name, activitySignatureOf(act))
      const prevStatus = state.lastSnapshot, prevBoardSeq = state.lastBoardSeq, prevActSigs = state.lastActivities
      state.lastSnapshot = nextStatus; state.lastBoardSeq = Math.max(prevBoardSeq, parsed.messages.at(-1)?.seq ?? prevBoardSeq); state.lastActivities = nextActSigs
      const notify = (kind: SwarmLifecycleEvent['kind'], extra: Partial<SwarmLifecycleEvent> = {}): void => {
        if (this.watches.get(state.sessionId) !== state) return
        try { state.onSwarmEvent({ session_id: state.sessionId, kind, head: nextStatus.head, status: nextStatus, ...extra }, state.workspaceDir) } catch { /* isolate */ }
      }
      if (!prevStatus) { if (nextStatus.active) notify('activated'); return }
      if (!prevStatus.active && nextStatus.active) notify('activated')
      if (nextStatus.active && nextStatus.title && nextStatus.title !== prevStatus.title) notify('titled')
      const prevMembers = new Map(prevStatus.members.map(m => [m.name, m]))
      for (const member of nextStatus.members) {
        const prev = prevMembers.get(member.name)
        if (!prev) { notify('member_added', { member }); continue }
        if (!prev.killed && member.killed) { notify('member_killed', { member }); continue }
        if (memberSignatureOf(prev) !== memberSignatureOf(member)) { notify('member_updated', { member }); continue }
        const nextSig = nextActSigs.get(member.name)
        if (nextSig && nextSig !== prevActSigs.get(member.name)) { const activity = parsed.activitiesByMember.get(member.name); if (activity) notify('member_activity', { member, activity }) }
      }
      for (const message of parsed.messages) if (message.seq > prevBoardSeq) notify('message_posted', { message })
      if (nextStatus.overview !== null && JSON.stringify(prevStatus.overview) !== JSON.stringify(nextStatus.overview)) notify('overview_updated')
    } finally {
      state.refreshing = false
      if (state.refreshQueued && this.watches.get(state.sessionId) === state) { state.refreshQueued = false; void this.refreshWatchedSession(state) }
    }
  }
}

// ── Exported Task Log Helpers & Background Task Projection ───────────────────

function compareArtifactSummaries(a: ArtifactSummary, b: ArtifactSummary): number {
  if (a.pinned !== b.pinned) return a.pinned ? -1 : 1
  if (a.updated_at !== b.updated_at) return a.updated_at < b.updated_at ? 1 : -1
  return a.id < b.id ? -1 : a.id > b.id ? 1 : 0
}

export const isValidAgyTaskLogFilename = (f: string): boolean =>
  Boolean(f && !f.includes('/') && !f.includes('\\') && !f.includes('\0') && !f.includes('..') && AGY_TASK_LOG_FILENAME_PATTERN.test(f))

export const inferAgyTaskLogFilename = (rawTaskId: string): string | undefined => {
  const c = /(?:^|\/)(task-[A-Za-z0-9._-]+)$/i.exec(rawTaskId.trim())?.[1]
  return c && isValidAgyTaskLogFilename(`${c}.log`) ? `${c}.log` : undefined
}

export const extractAgyTaskIdFromText = (text: string): string | undefined =>
  (/background task with task id:\s*([^\s"'<>]+)/i.exec(text)
    ?? /TaskId["']?\s*[:=]\s*["']?([^\s"'<>]+)/i.exec(text)
    ?? /task[_\s-]*id["']?\s*[:=]\s*["']?([A-Za-z0-9._-]+\/task-[A-Za-z0-9._-]+|task-[A-Za-z0-9._-]+)/i.exec(text))?.[1]?.replace(/[.,;:]+$/, '').trim() || undefined

export const extractAgyLogFileNameFromText = (text: string): string | undefined => {
  const c = /\/\.system_generated\/tasks\/([A-Za-z0-9._-]+\.log)\b/i.exec(text)?.[1]?.trim()
  return c && isValidAgyTaskLogFilename(c) ? c : undefined
}

export const parseAgyExitCodeFromText = (text: string): number | null => {
  const m = /Command exited with code\s+(-?\d+)/i.exec(text) ?? /exit[_\s]+code\s*[:=]\s*(-?\d+)/i.exec(text)
  const code = m ? Number(m[1]) : Number.NaN
  return Number.isFinite(code) ? code : null
}

/** transcript.jsonl stores every argument as JSON text: "90" for 90, and quotes inside the quotes for a string. */
function decodedAgyArgs(args: Record<string, unknown>): Record<string, unknown> {
  return Object.fromEntries(Object.entries(args).map(([key, value]) => {
    if (typeof value !== 'string' || !/^\s*(?:"[^]*|-?\d+(?:\.\d+)?|true|false)\s*$/.test(value)) return [key, value]
    // Long values are cut mid-string and end in a note about it. Drop the note and close the quote again.
    const cut = value.replace(/\n?<truncated \d+ bytes>\s*$/, '')
    for (const text of [value, `${cut}"`, `${cut.replace(/\\(?:u[\da-f]{0,3})?$/i, '')}"`]) {
      try { return [key, JSON.parse(text) as unknown] } catch { /* not JSON text as written */ }
    }
    return [key, value]
  }))
}

function projectAgyBackgroundTasksFromSteps(
  steps: readonly ParsedTranscriptStep[], location: AgyBrainLocation,
  taskFileStats: ReadonlyMap<string, FileStatInfo>, cwd: string,
): AgyBackgroundTaskSnapshot[] {
  type MutableTask = { -readonly [K in keyof AgyBackgroundTaskSnapshot]: AgyBackgroundTaskSnapshot[K] }
  const byRawId = new Map<string, MutableTask>()
  const pendingCalls: Array<{ readonly name: string; readonly args: Record<string, unknown>; readonly createdAt: number | null }> = []
  const normTool = (name: string): string => (name.split(/[.:/]/).pop() ?? name).trim().toLowerCase()

  for (const step of steps) {
    const stepMs = parseIsoEpochMs(step.createdAt)
    if (step.type === 'PLANNER_RESPONSE' && step.toolCalls.length > 0) {
      for (const tc of step.toolCalls) {
        const norm = normTool(tc.name), args = isRecord(tc.args) ? decodedAgyArgs(tc.args) : {}
        if (norm === 'manage_task') {
          const action = (optionalString(args.Action) ?? optionalString(args.action) ?? '').toLowerCase()
          const targetId = optionalString(args.TaskId) ?? optionalString(args.task_id) ?? ''
          const existing = action === 'kill' && targetId ? byRawId.get(targetId) : undefined
          if (existing) { existing.state = 'cancelled'; existing.endedAt = stepMs ?? Date.now() }
        } else if (norm === 'run_command' || norm === 'schedule' || norm === 'run_workflow') {
          pendingCalls.push({ name: norm, args, createdAt: stepMs })
        }
      }
      continue
    }

    if (step.type === 'GENERIC' && step.content) {
      const taskId = extractAgyTaskIdFromText(step.content)
      const logFileName = extractAgyLogFileNameFromText(step.content) ?? (taskId ? inferAgyTaskLogFilename(taskId) : undefined)
      if (!taskId && !/Tool is running as a background task|Scheduled (?:timer|cron|task)/i.test(step.content)) {
        if (pendingCalls.length > 0 && /Command exited with code/i.test(step.content)) pendingCalls.shift()
        continue
      }
      // The confirmation names what it started. A command still waiting for its own must not take a timer's.
      const isTimer = /Task Description:\s*"?(?:Timer|Cron)\b|Scheduled (?:timer|cron)/i.test(step.content)
      const byKind = isTimer || /Task Description:/i.test(step.content) ? pendingCalls.findIndex(i => (i.name === 'schedule') === isTimer) : -1
      const callIdx = byKind >= 0 ? byKind : pendingCalls.findIndex(i =>
        i.name === 'schedule' ? /schedule|timer|cron/i.test(step.content) || Boolean(i.args.DurationSeconds ?? i.args.CronExpression) : !isTimer,
      )
      const matched = callIdx >= 0 ? pendingCalls.splice(callIdx, 1)[0] : undefined
      const rawTaskId = taskId ?? `step-${step.stepIndex}`, startedAt = matched?.createdAt ?? stepMs ?? Date.now()
      const args = matched?.args ?? {}, statusUpper = step.status.toUpperCase()
      const isDaemon = args.IsDaemon === true || args.is_daemon === true

      if (matched ? matched.name === 'schedule' : isTimer || /\b(?:DurationSeconds|CronExpression|timer|cron)\b/i.test(step.content)) {
        const described = /Task Description:\s*(.+)/i.exec(step.content)?.[1]?.trim()
        const durSec = finiteNumber(args.DurationSeconds ?? args.duration_seconds) ?? describedTimerSeconds(described)
        const cronExpr = optionalString(args.CronExpression ?? args.cron_expression)
        const prompt = optionalString(args.Prompt ?? args.prompt) ?? described?.replace(/^Timer:[^,]*,\s*Prompt:\s*/i, '') ?? 'Scheduled task'
        byRawId.set(rawTaskId, {
          id: `${AGY_TASK_ID_PREFIX}${rawTaskId}`, rawTaskId, kind: 'schedule', title: prompt.slice(0, 2000),
          label: cronExpr ? `Cron · ${cronExpr}` : durSec !== undefined ? `Timer · in ${durSec}s` : 'Schedule',
          detail: cronExpr ? `Antigravity cron · ${cronExpr}${isDaemon ? ' · daemon' : ''}` : durSec !== undefined ? `Antigravity timer · ${durSec}s` : 'Antigravity schedule',
          state: statusUpper === 'ERROR' ? 'failed' : statusUpper === 'CANCELLED' ? 'cancelled' : 'scheduled',
          startedAt, endedAt: null, exitCode: null,
          nextRunAt: durSec !== undefined && durSec > 0 ? new Date(startedAt + durSec * 1000).toISOString() : null,
          ...(durSec !== undefined ? { durationSeconds: durSec } : {}), ...(cronExpr ? { cronExpression: cronExpr } : {}),
          ...(isDaemon ? { isDaemon: true } : {}), ...(logFileName ? { logFileName } : {}),
        })
      } else {
        const cmd = optionalString(args.CommandLine ?? args.command ?? args.cmd) ?? /Task Description:\s*(.+)/i.exec(step.content)?.[1]?.trim() ?? rawTaskId
        const summary = optionalString(args.toolSummary ?? args.Description ?? args.description) ?? cmd.slice(0, 120)
        const logOut = /Log output:\s*\n([\s\S]*)$/i.exec(step.content)?.[1]?.trim()
        byRawId.set(rawTaskId, {
          id: `${AGY_TASK_ID_PREFIX}${rawTaskId}`, rawTaskId, kind: matched?.name === 'run_workflow' ? 'task' : 'shell',
          title: cmd.slice(0, 2000), label: summary.slice(0, 200), detail: cwd || location.sessionDir,
          state: statusUpper === 'ERROR' ? 'failed' : statusUpper === 'CANCELLED' ? 'cancelled' : 'running',
          startedAt, endedAt: null, exitCode: null, nextRunAt: null,
          ...(isDaemon ? { isDaemon: true } : {}), ...(logFileName ? { logFileName } : {}),
          ...(logOut ? { outputPreview: logOut.slice(0, 8000) } : {}),
        })
      }
      continue
    }

    if (step.type === 'SYSTEM_MESSAGE' && step.content) {
      const sender = /\bsender=([^\s\]]+)/.exec(step.content)?.[1]?.trim()
      const existing = sender ? byRawId.get(sender) : undefined
      if (!existing) continue
      const msgMs = parseIsoEpochMs(/\btimestamp=([^\s\]]+)/.exec(step.content)?.[1]) ?? stepMs ?? Date.now()
      const exitCode = parseAgyExitCodeFromText(step.content)
      if (existing.kind === 'schedule' && existing.cronExpression) {
        if (/stopped|completed|cancelled|finished/i.test(step.content)) {
          existing.state = /cancelled/i.test(step.content) ? 'cancelled' : 'completed'
          existing.endedAt = msgMs
        }
      } else {
        existing.endedAt = msgMs; existing.exitCode = exitCode
        existing.state = /cancelled|killed/i.test(step.content) ? 'cancelled'
          : (exitCode !== null && exitCode !== 0) || (/\bfailed\b|\berror\b/i.test(step.content) && exitCode === null && existing.kind !== 'schedule') ? 'failed' : 'completed'
      }
    }
  }

  for (const [fileName, fileStat] of taskFileStats) {
    const stem = fileName.replace(/\.log$/i, ''), fullRawId = `${location.externalSessionId}/${stem}`
    if (byRawId.has(fullRawId) || byRawId.has(stem)) continue
    const recent = Date.now() - fileStat.mtimeMs < 15_000
    byRawId.set(fullRawId, {
      id: `${AGY_TASK_ID_PREFIX}${fullRawId}`, rawTaskId: fullRawId, kind: 'shell', title: stem,
      label: `Background task · ${stem}`, detail: cwd || location.tasksDir,
      state: recent ? 'running' : 'completed', startedAt: Math.trunc(fileStat.mtimeMs),
      endedAt: recent ? null : Math.trunc(fileStat.mtimeMs), exitCode: null, nextRunAt: null, logFileName: fileName,
    })
  }
  return [...byRawId.values()]
}
