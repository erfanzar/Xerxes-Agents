// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Application store: one plain observable object, read by React through
 * `useSyncExternalStore`. All daemon interaction lives here as actions; the
 * transcript fold lives in a BlockBuilder and is exposed as part of the
 * snapshot. No React state, no effect cascades.
 *
 * Beyond the transcript, the store folds the same event stream into the
 * workspace surfaces: a per-file changes accumulator (edit-family tool calls
 * carry real old/new strings), a bounded raw-event ring for the Log tab, a
 * plan capture driven by plan-mode agent output, a steering queue mirrored
 * from `turn.steer` acceptances, and failed-turn state keyed off error
 * notifications (a provider failure arrives as text, never as silence).
 */

import { useRef, useSyncExternalStore } from 'react'

import { factoryThreadStatus, parseFactoryRun, type FactoryAction, type FactoryRun } from '../../client/factory.js'
import { parseFactoryBoard, type FactoryBoardRow } from '../../client/factoryBoard.js'
import { rememberFactoryBrief, unnamedFactoryTitle } from './factoryView.js'
import { LEGACY_RETRY_LABEL, retryProgressFrom, retryProgressLabel, type RetryProgress } from '../../client/retryProgress.js'
import { todoItemsOf, todosFromResult, type TodoItem } from './todoState.js'
import { pageIsBackground, pageIsInactive } from './pageVisibility.js'
import { allowProfileNavigation } from './profileNavigation.js'
import { hideWorkspaceInState, normalizeWorkspacePath, setThreadInboxState, unhideWorkspaceInState } from './threadInbox.js'
import type { WorkspaceContext } from '../main/contextNavigation.js'
import type { ComposerImage, FreshDraft, FreshTaskOptions, TaskTemplate, WorkspaceWindowOptions } from '../freshTask.js'
import { composerDraft, draftKey, updateDraftImages, writeDraft } from './drafts.js'
import {
  BlockBuilder,
  blocksFromStoredMessages,
  editStatsOf,
  normalizeToolName,
  parseArgs,
  parseStructuredDiff,
  parseStructuredDiffs,
  toolFailureText,
  trimmedChangedLines,
  type StructuredDiffPayload,
  type ToolPushMeta,
} from './blocks.js'
import {
  daemonCompatibilityWarning,
  DESKTOP_DAEMON_PROTOCOL,
  DESKTOP_VERSION,
  EXPECTED_DAEMON_BUILD_ID,
} from './buildInfo.js'
import { sessionToMarkdown, type ExportSession } from './exportMarkdown.js'
import { selectedSession, rememberSession } from './sessionPreference.js'
import { historyBlocks, readHistoryPage, type HistoryPage } from './history.js'
import { connectionFailureKind } from './connectionFailure.js'
import { desktopCall, desktopError, text } from './desktopRpc.js'
import { isVscodeHost } from './host.js'
import { legacyMcpConfig, parseLegacyMcpStatus, parseMcpConfigSnapshot, type McpConfigSnapshot } from './mcpStatus.js'
import { learningCounts, readLearningList, type LearningAction, type LearningCounts, type LearningList, type LearningResult, type LearningTarget } from './learning.js'
import { validWorkflowDraft, validWorkflowName, workflowProposal, type WorkflowDraft } from '../../runtime/workflowLearning.js'
import {
  applySwarmStatusDelta,
  mergeSwarmMessages,
  parseSwarmBoard,
  parseSwarmEvent,
  parseSwarmMemberInspect,
  parseSwarmMessage,
  parseSwarmSlashCommand,
  parseSwarmStatus,
  type SwarmBoardMessage,
  type SwarmMemberInspectResult,
  type SwarmStatusSnapshot,
} from './swarmState.js'
import {
  applyBtwEventPayload,
  parseSideQuestionSlashCommand,
  settleSideQuestionTools,
  type SideQuestionTurn,
} from './sideQuestionState.js'
import { agentGroupOf, foldAgentEvent } from './agentEvents.js'
import { parseGoal } from './goalText.js'
import { agentStatusOf, syncAgentMembers } from './agentMembers.js'
import type {
  AgentMember,
  AgentPreset,
  Approval,
  ApprovalResponse,
  BackgroundJob,
  Block,
  CachedModel,
  ChannelRow,
  ChannelStatus,
  CreatorTrace,
  DaemonEvent,
  DiffFile,
  DiffLine,
  FailedTurn,
  LogEntry,
  McpServerStatus,
  ModelChoice,
  PermissionMode,
  PlanItem,
  PlanState,
  ProviderRow,
  ProviderTypeRow,
  LocalSetupView,
  RunModeName,
  RunModeView,
  QueueItem,
  SessionRow,
  SessionSearchHit,
  SessionSearchStats,
  SettingsTab,
  SkillSuggestion,
  TaskQuestion,
  TerminalDetail,
  TerminalRow,
  WorkspaceTab,
} from './types.js'
import { harnessOriginOf } from './types.js'
import { localSetupJobView, localStatusView, runModeView } from './runModeView.js'
import { isLegacyHarnessPrompt, withoutTurnContext } from './transcriptContent.js'

export type Connection = 'connecting' | 'online' | 'offline'

const STREAM_THINKING_KEY = 'xerxes.streamThinking'
const SIDE_QUESTION_MODEL_KEY = 'xerxes.sideQuestion.model'

function readStorage(key: string): string | null {
  try { return typeof localStorage === 'undefined' ? null : localStorage.getItem(key) } catch { return null }
}
function writeStorage(key: string, value: string | null): void {
  try { if (value === null) localStorage?.removeItem(key); else localStorage?.setItem(key, value) } catch {}
}
const readStreamThinking = (): boolean => readStorage(STREAM_THINKING_KEY) !== '0'
const writeStreamThinking = (v: boolean): void => writeStorage(STREAM_THINKING_KEY, v ? '1' : '0')
const readSideQuestionModel = (): string => readStorage(SIDE_QUESTION_MODEL_KEY)?.trim() ?? ''
const writeSideQuestionModel = (m: string): void => writeStorage(SIDE_QUESTION_MODEL_KEY, m || null)

const recOf = (v: unknown): Readonly<Record<string, unknown>> | null => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Readonly<Record<string, unknown>>) : null)
const optStr = (r: Readonly<Record<string, unknown>>, ...keys: string[]): string | undefined => {
  for (const k of keys) { const v = r[k]; if (typeof v === 'string' && v.trim()) return v.trim() }
  return undefined
}
const optRec = (r: Readonly<Record<string, unknown>>, ...keys: string[]): Readonly<Record<string, unknown>> | null => {
  for (const k of keys) { const v = recOf(r[k]); if (v) return v }
  return null
}
const strArr = (v: unknown, trim = false): string[] | undefined =>
  Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string' && (!trim || x.trim().length > 0)).map(x => (trim ? x.trim() : x)) : undefined
const strEnv = (v: unknown): Record<string, string> | undefined => {
  const rec = recOf(v)
  if (!rec) return undefined
  const pairs = Object.entries(rec).filter((p): p is [string, string] => typeof p[1] === 'string')
  return pairs.length > 0 ? Object.fromEntries(pairs) : undefined
}
const rpcErr = (res: Readonly<Record<string, unknown>>, fallback: string): string | null =>
  res.ok === false || res.kind === 'error' ? (str(res.error) || str(res.message) || fallback) : null

export type AcpAgentProvider = 'xerxes' | 'claude-code' | 'antigravity' | 'codex' | 'acp'
export type AcpAgentTransport = 'native' | 'acp' | 'claude-stream-json' | 'codex-exec-json'
export function isCompanionAgent(id: string): boolean { return id === 'antigravity' || id === 'claude-code' || id === 'codex' }

export interface ExternalImportableSessionRow {
  readonly id: string; readonly runtimeId: string; readonly runtimeName: string; readonly provider: AcpAgentProvider
  readonly title: string; readonly cwd: string; readonly updatedAt: string; readonly preview?: string
  readonly model?: string; readonly thoughtLevel?: string; readonly turnCount?: number; readonly messageCount?: number
  readonly source?: string; readonly alreadyImported?: boolean
}
export interface ExternalImportableRuntimeSummary { readonly id: string; readonly name: string; readonly provider: AcpAgentProvider; readonly available: boolean; readonly count: number }
export interface AcpExternalAgentInfo {
  readonly models?: readonly AcpExternalModelOption[]
  readonly id: string; readonly name: string; readonly provider: AcpAgentProvider; readonly transport: AcpAgentTransport
  readonly available: boolean; readonly command?: string; readonly args?: readonly string[]; readonly binaryPath?: string
  readonly version?: string; readonly installHint?: string; readonly description: string
}
export interface AcpExternalModelOption { readonly id: string; readonly name: string; readonly description?: string }
export interface AcpExternalModeOption { readonly id: string; readonly name: string; readonly description?: string }
export interface AcpExternalThoughtLevelOption { readonly id: string; readonly name: string; readonly description?: string }
export interface AcpConfigSelectOption { readonly value: string; readonly name: string; readonly description?: string; readonly group?: string }
export interface AcpConfigOption {
  readonly id: string; readonly name: string; readonly description?: string; readonly category?: string
  readonly type: string; readonly current_value: string | boolean; readonly options: readonly AcpConfigSelectOption[]
}
export interface AcpAuthMethodInfo {
  readonly id: string; readonly name: string; readonly description?: string; readonly type?: string
  readonly args?: readonly string[]; readonly env?: Readonly<Record<string, string>>; readonly meta?: Readonly<Record<string, unknown>>
}
export interface AcpExternalSessionInfo { readonly session_id: string; readonly cwd?: string; readonly title?: string; readonly updated_at?: string }
export interface AcpSessionsResult { readonly ok: boolean; readonly sessions: readonly AcpExternalSessionInfo[]; readonly next_cursor?: string; readonly error?: string }
export interface AcpAuthenticateResult {
  readonly ok: boolean; readonly mode?: 'agent' | 'terminal'; readonly command?: string
  readonly args?: readonly string[]; readonly env?: Readonly<Record<string, string>>; readonly label?: string; readonly error?: string
}
export type AcpLoginPhase = 'starting' | 'awaiting_code' | 'waiting_browser' | 'verifying' | 'done' | 'error' | 'cancelled'
export interface AcpLoginStatus { readonly ok: boolean; readonly login_id: string; readonly phase: AcpLoginPhase; readonly needs_code: boolean; readonly authorization_url?: string; readonly error?: string }

const ACP_LOGIN_PHASES = new Set<string>(['starting', 'awaiting_code', 'waiting_browser', 'verifying', 'done', 'error', 'cancelled'])
export function parseAcpLoginStatus(value: unknown): AcpLoginStatus {
  const row = recOf(value)
  if (!row) return { ok: false, login_id: '', phase: 'error', needs_code: false, error: 'Invalid login response' }
  const rawPhase = str(row.phase)
  const phase = (ACP_LOGIN_PHASES.has(rawPhase) ? rawPhase : row.ok === false ? 'error' : 'starting') as AcpLoginPhase
  const authUrl = optStr(row, 'authorization_url'), error = optStr(row, 'error')
  return { ok: row.ok !== false && phase !== 'error', login_id: optStr(row, 'login_id') ?? '', phase, needs_code: row.needs_code === true, ...(authUrl ? { authorization_url: authUrl } : {}), ...(error ? { error } : {}) }
}

export interface AcpRuntimeCapabilities {
  readonly prompt: { readonly image: boolean; readonly audio: boolean; readonly embedded_context: boolean }
  readonly session: { readonly load: boolean; readonly resume: boolean; readonly list: boolean; readonly fork: boolean; readonly close: boolean; readonly additional_directories: boolean }
  readonly mcp: { readonly http: boolean; readonly sse: boolean }
  readonly auth_methods: readonly AcpAuthMethodInfo[]; readonly meta?: Readonly<Record<string, unknown>>
}
export interface AcpAvailableCommand { readonly name: string; readonly description?: string; readonly input_hint?: string; readonly kind?: 'command' | 'skill'; readonly source?: string }
export interface AcpDiscoveredSkill { readonly name: string; readonly description?: string; readonly source?: string; readonly path?: string; readonly slash_command?: string }
export interface AcpCatalogResult {
  readonly ok: boolean; readonly connected: boolean; readonly binding?: AcpSessionBinding | null
  readonly commands: readonly AcpAvailableCommand[]; readonly skills: readonly AcpDiscoveredSkill[]
  readonly capabilities?: AcpRuntimeCapabilities; readonly config_options: readonly AcpConfigOption[]
}
export interface ApprovalDiff { readonly path: string; readonly oldText?: string; readonly newText?: string }
export interface ApprovalOption { readonly optionId: string; readonly name: string; readonly kind: string; readonly warning?: string }
export interface DesktopApproval extends Approval { readonly canDelegatePlan?: boolean; readonly planId?: string; readonly reviewingPlan?: boolean; readonly allowPermanent?: boolean; readonly diff?: ApprovalDiff; readonly diffs?: readonly ApprovalDiff[]; readonly options?: readonly ApprovalOption[] }
export interface CompletionHintItem { readonly value: string; readonly label: string; readonly meta: string; readonly kind: 'command' | 'skill'; readonly badge?: string; readonly runtimeProvider?: string }
export interface AcpSessionBinding {
  readonly session_id: string; readonly agent_id: string; readonly name: string; readonly provider: AcpAgentProvider
  readonly transport: AcpAgentTransport; readonly cwd: string; readonly external_session_id?: string; readonly connected: boolean
  readonly command?: string; readonly error?: string; readonly agent_version?: string; readonly agent_title?: string
  readonly capabilities?: AcpRuntimeCapabilities; readonly current_model?: string; readonly current_model_name?: string
  readonly current_model_unavailable?: true; readonly models?: readonly AcpExternalModelOption[]
  readonly current_mode?: string; readonly current_mode_name?: string; readonly modes?: readonly AcpExternalModeOption[]
  readonly model_config_id?: string; readonly mode_config_id?: string; readonly config_options?: readonly AcpConfigOption[]
  readonly thought_level?: string; readonly thought_levels?: readonly AcpExternalThoughtLevelOption[]; readonly thought_level_config_id?: string
  readonly available_commands?: readonly AcpAvailableCommand[]; readonly discovered_skills?: readonly AcpDiscoveredSkill[]
  readonly additional_directories?: readonly string[]; readonly sandbox?: boolean; readonly agent_override?: string; readonly mcp_server_names?: readonly string[]
}

const parseAcpProvider = (v: unknown): AcpAgentProvider =>
  v === 'xerxes' || v === 'claude-code' || v === 'antigravity' || v === 'codex' || v === 'acp' ? v : 'acp'
const parseAcpTransport = (v: unknown): AcpAgentTransport =>
  v === 'native' || v === 'acp' || v === 'claude-stream-json' || v === 'codex-exec-json' ? v : 'acp'

export function parseAcpExternalAgent(value: unknown): AcpExternalAgentInfo | null {
  const row = recOf(value), id = row ? optStr(row, 'id') : undefined
  if (!row || !id) return null
  const command = optStr(row, 'command'), args = strArr(row.args), binaryPath = optStr(row, 'binaryPath', 'binary_path')
  const version = optStr(row, 'version'), installHint = optStr(row, 'installHint', 'install_hint')
  const models = parseAcpExternalOptions(row.models)
  return {
    ...(models?.length ? { models } : {}),
    id, name: optStr(row, 'name') ?? id, provider: parseAcpProvider(row.provider), transport: parseAcpTransport(row.transport),
    available: row.available === true, description: typeof row.description === 'string' ? row.description.trim() : '',
    ...(command ? { command } : {}), ...(args ? { args } : {}), ...(binaryPath ? { binaryPath } : {}),
    ...(version ? { version } : {}), ...(installHint ? { installHint } : {}),
  }
}

export function parseAcpExternalAgents(value: unknown): readonly AcpExternalAgentInfo[] {
  return Array.isArray(value) ? value.map(parseAcpExternalAgent).filter((x): x is AcpExternalAgentInfo => x !== null) : []
}

function parseAcpExternalOptions(value: unknown): readonly AcpExternalModelOption[] | undefined {
  if (!Array.isArray(value)) return undefined
  const seen = new Set<string>(), out: AcpExternalModelOption[] = []
  for (const item of value) {
    const row = recOf(item), id = row ? optStr(row, 'id', 'modelId', 'value') : undefined
    if (!row || !id || seen.has(id)) continue
    seen.add(id)
    const description = optStr(row, 'description')
    out.push({ id, name: optStr(row, 'name') ?? id, ...(description ? { description } : {}) })
  }
  return out.length > 0 ? out : undefined
}

function parseAcpConfigOptions(value: unknown): readonly AcpConfigOption[] | undefined {
  if (!Array.isArray(value)) return undefined
  const parsed: AcpConfigOption[] = [], seen = new Set<string>()
  for (const item of value) {
    const row = recOf(item), id = row ? optStr(row, 'id') : undefined
    if (!row || !id || seen.has(id)) continue
    seen.add(id)
    const type = optStr(row, 'type') ?? 'select', rawCur = row.current_value ?? row.currentValue
    const current_value: string | boolean = typeof rawCur === 'boolean' ? rawCur
      : type === 'boolean' ? (typeof rawCur === 'string' ? rawCur.trim().toLowerCase() === 'true' : Boolean(rawCur))
      : typeof rawCur === 'string' && rawCur.trim() ? rawCur.trim() : typeof rawCur === 'number' ? String(rawCur) : ''
    const options: AcpConfigSelectOption[] = [], seenOpts = new Set<string>()
    const pushOpt = (opt: Readonly<Record<string, unknown>>, fallbackGroup?: string): void => {
      const val = optStr(opt, 'value', 'id')
      if (!val || seenOpts.has(val)) return
      seenOpts.add(val)
      const desc = optStr(opt, 'description'), group = optStr(opt, 'group') ?? fallbackGroup
      options.push({ value: val, name: optStr(opt, 'name') ?? val, ...(desc ? { description: desc } : {}), ...(group ? { group } : {}) })
    }
    for (const rawOpt of Array.isArray(row.options) ? row.options : []) {
      const opt = recOf(rawOpt)
      if (!opt) continue
      if (Array.isArray(opt.options)) {
        const grp = optStr(opt, 'name', 'group')
        for (const nested of opt.options) { const n = recOf(nested); if (n) pushOpt(n, grp) }
      } else pushOpt(opt)
    }
    const description = optStr(row, 'description'), category = optStr(row, 'category')
    parsed.push({ id, name: optStr(row, 'name') ?? id, ...(description ? { description } : {}), ...(category ? { category } : {}), type, current_value, options })
  }
  return parsed.length > 0 ? parsed : undefined
}

function parseAcpAvailableCommands(value: unknown): readonly AcpAvailableCommand[] | undefined {
  if (!Array.isArray(value)) return undefined
  const seen = new Set<string>(), parsed: AcpAvailableCommand[] = []
  for (const item of value) {
    const row = recOf(item), rawName = row ? optStr(row, 'name')?.replace(/^\/+/, '') : undefined
    if (!row || !rawName) continue
    const key = rawName.toLowerCase()
    if (seen.has(key)) continue
    seen.add(key)
    const inputObj = recOf(row.input)
    const input_hint = optStr(row, 'input_hint', 'inputHint') ?? (inputObj ? optStr(inputObj, 'hint') : undefined)
    const description = optStr(row, 'description'), source = optStr(row, 'source')
    const kind = row.kind === 'skill' || row.kind === 'command' ? row.kind : undefined
    parsed.push({ name: rawName, ...(description ? { description } : {}), ...(input_hint ? { input_hint } : {}), ...(kind ? { kind } : {}), ...(source ? { source } : {}) })
  }
  return parsed.length > 0 ? parsed : undefined
}

function parseAcpDiscoveredSkills(value: unknown): readonly AcpDiscoveredSkill[] | undefined {
  if (!Array.isArray(value)) return undefined
  const seen = new Set<string>(), parsed: AcpDiscoveredSkill[] = []
  for (const item of value) {
    const row = recOf(item), rawName = row ? optStr(row, 'name')?.replace(/^\/+/, '') : undefined
    if (!row || !rawName) continue
    const key = rawName.toLowerCase()
    if (seen.has(key)) continue
    seen.add(key)
    const description = optStr(row, 'description'), source = optStr(row, 'source'), path = optStr(row, 'path')
    const rawSlash = optStr(row, 'slash_command', 'slashCommand')
    const slash_command = rawSlash ? (rawSlash.startsWith('/') ? rawSlash : `/${rawSlash}`) : undefined
    parsed.push({ name: rawName, ...(description ? { description } : {}), ...(source ? { source } : {}), ...(path ? { path } : {}), ...(slash_command ? { slash_command } : {}) })
  }
  return parsed.length > 0 ? parsed : undefined
}

function costUsdFromPayload(payload: Readonly<Record<string, unknown>>): number | null {
  for (const cand of [payload.cost_usd, payload.costUsd, payload.cost]) {
    if (typeof cand === 'number' && Number.isFinite(cand) && cand >= 0) return cand
  }
  const rec = recOf(payload.cost)
  if (rec && typeof rec.amount === 'number' && Number.isFinite(rec.amount) && rec.amount >= 0) {
    const cur = str(rec.currency).trim().toUpperCase()
    if (!cur || cur === 'USD') return rec.amount
  }
  return null
}

export function parseAcpAuthMethods(value: unknown): readonly AcpAuthMethodInfo[] {
  if (!Array.isArray(value)) return []
  const out: AcpAuthMethodInfo[] = [], seen = new Set<string>()
  for (const item of value) {
    const auth = recOf(item), id = auth ? optStr(auth, 'id') : undefined
    if (!auth || !id || seen.has(id)) continue
    seen.add(id)
    const description = optStr(auth, 'description'), type = optStr(auth, 'type')
    const args = strArr(auth.args), env = strEnv(auth.env), meta = optRec(auth, 'meta', '_meta')
    out.push({ id, name: optStr(auth, 'name') ?? id, ...(description ? { description } : {}), ...(type ? { type } : {}), ...(args?.length ? { args } : {}), ...(env ? { env } : {}), ...(meta ? { meta } : {}) })
  }
  return out
}

function parseAcpRuntimeCapabilities(value: unknown): AcpRuntimeCapabilities | undefined {
  const row = recOf(value)
  if (!row) return undefined
  const promptObj = optRec(row, 'prompt', 'promptCapabilities'), sessionObj = optRec(row, 'session', 'sessionCapabilities'), mcpObj = optRec(row, 'mcp', 'mcpCapabilities'), meta = optRec(row, 'meta', '_meta')
  const flag = (obj: Readonly<Record<string, unknown>> | null, ...keys: string[]): boolean => Boolean(obj && keys.some(k => obj[k] === true || recOf(obj[k]) !== null))
  return {
    prompt: { image: flag(promptObj, 'image'), audio: flag(promptObj, 'audio'), embedded_context: flag(promptObj, 'embedded_context', 'embeddedContext') },
    session: { load: flag(sessionObj, 'load') || row.loadSession === true, resume: flag(sessionObj, 'resume'), list: flag(sessionObj, 'list'), fork: flag(sessionObj, 'fork'), close: flag(sessionObj, 'close'), additional_directories: flag(sessionObj, 'additional_directories', 'additionalDirectories') },
    mcp: { http: flag(mcpObj, 'http'), sse: flag(mcpObj, 'sse') },
    auth_methods: parseAcpAuthMethods(row.auth_methods ?? row.authMethods),
    ...(meta ? { meta } : {}),
  }
}

const XERXES_NATIVE_ONLY_SKILLS = new Set(['immortals-coordinator', 'immortals-monitor', 'immortals-narrator', 'xerxes-plugin-creator'])

export function isXerxesNativeOnlySkill(name: string, source?: string): boolean {
  const clean = name.trim().replace(/^\/+/, '').toLowerCase()
  return Boolean(clean && (XERXES_NATIVE_ONLY_SKILLS.has(clean) || clean.startsWith('immortals-') || (source && /xerxes[-_\s]?bundled/i.test(source))))
}

export function resolveExternalAcpCatalog(binding: AcpSessionBinding | null | undefined): { readonly commands: readonly AcpAvailableCommand[]; readonly skills: readonly AcpDiscoveredSkill[] } {
  if (!binding?.connected || binding.transport === 'native') return { commands: [], skills: [] }
  const skillByKey = new Map<string, AcpDiscoveredSkill>()
  for (const skill of binding.discovered_skills ?? []) {
    if (isXerxesNativeOnlySkill(skill.name, skill.source)) continue
    const key = skill.name.trim().toLowerCase()
    if (!key || skillByKey.has(key)) continue
    skillByKey.set(key, { ...skill, slash_command: skill.slash_command?.startsWith('/') ? skill.slash_command : `/${skill.slash_command ?? skill.name}` })
  }
  const commands: AcpAvailableCommand[] = [], seenCmd = new Set<string>()
  for (const cmd of binding.available_commands ?? []) {
    const cleanName = cmd.name.trim().replace(/^\/+/, ''), key = cleanName.toLowerCase()
    if (!key || isXerxesNativeOnlySkill(cleanName, cmd.source)) continue
    if (cmd.kind === 'skill') {
      if (!skillByKey.has(key)) skillByKey.set(key, { name: cleanName, ...(cmd.description ? { description: cmd.description } : {}), ...(cmd.source ? { source: cmd.source } : {}), slash_command: `/${cleanName}` })
      continue
    }
    if (skillByKey.has(key) || seenCmd.has(key)) continue
    seenCmd.add(key)
    commands.push({ ...cmd, name: cleanName })
  }
  return { commands, skills: [...skillByKey.values()] }
}

export function showsImmortalsForSession(snap: Pick<Snapshot, 'acpBinding' | 'swarm'>): boolean {
  const b = snap.acpBinding
  if (!(b?.connected && b.transport !== 'native')) return true
  return Boolean(snap.swarm?.active || b.provider === 'antigravity' || b.available_commands?.some(c => c.name.trim().replace(/^\/+/, '').toLowerCase() === 'swarm'))
}

export function shouldForwardSlashToAcp(text: string, binding: AcpSessionBinding | null | undefined): boolean {
  if (!binding?.connected || binding.transport === 'native') return false
  const trimmed = text.trim()
  if (/^\/xerxes\s+learn(?:\s|$)/iu.test(trimmed)) return false
  if (!trimmed.startsWith('/')) return false
  const bare = (trimmed.split(/\s+/)[0] ?? '').replace(/^\/+/, '').toLowerCase()
  if (!bare || bare === 'acp' || bare === 'immortals') return false
  if (bare === 'swarm') {
    const swarmCmd = parseSwarmSlashCommand(trimmed)
    if (swarmCmd && swarmCmd.kind !== 'activate_task') return false
  }
  return Boolean(
    binding.available_commands?.some(c => c.name.trim().replace(/^\/+/, '').toLowerCase() === bare)
    || binding.discovered_skills?.some(s => s.name.trim().replace(/^\/+/, '').toLowerCase() === bare || s.slash_command?.trim().replace(/^\/+/, '').toLowerCase() === bare),
  )
}

export function parseAcpSessionBinding(value: unknown): AcpSessionBinding | null {
  const row = recOf(value), agentId = row ? optStr(row, 'agent_id') : undefined
  if (!row || !agentId) return null
  const capabilities = parseAcpRuntimeCapabilities(row.capabilities)
  const configOptions = parseAcpConfigOptions(row.config_options ?? row.configOptions)
  const cfgOpts = (c: AcpConfigOption | undefined): readonly AcpExternalModelOption[] | undefined =>
    c?.options.length ? c.options.map(o => ({ id: o.value, name: o.name, ...(o.description ? { description: o.description } : {}) })) : undefined
  const cfgVal = (c: AcpConfigOption | undefined): string | undefined => typeof c?.current_value === 'string' && c.current_value ? c.current_value : undefined
  const modelCfg = configOptions?.find(o => o.category === 'model' || o.id === 'model')
  const modeCfg = configOptions?.find(o => o.category === 'mode' || o.id === 'mode')
  const thoughtCfg = configOptions?.find(o => o.category === 'thought_level') ?? configOptions?.find(o => ['thought_level', 'reasoning_effort', 'thinking_level', 'thinking'].includes(o.id))
  const currentModel = optStr(row, 'current_model', 'model_id') ?? cfgVal(modelCfg)
  const models = parseAcpExternalOptions(row.models) ?? cfgOpts(modelCfg)
  const currentModelName = optStr(row, 'current_model_name') ?? (currentModel ? models?.find(o => o.id === currentModel)?.name : undefined)
  const currentMode = optStr(row, 'current_mode', 'mode_id') ?? cfgVal(modeCfg)
  const modes = parseAcpExternalOptions(row.modes) ?? cfgOpts(modeCfg)
  const currentModeName = optStr(row, 'current_mode_name') ?? (currentMode ? modes?.find(o => o.id === currentMode)?.name : undefined)
  const modelConfigId = optStr(row, 'model_config_id') ?? modelCfg?.id
  const modeConfigId = optStr(row, 'mode_config_id') ?? modeCfg?.id
  const thoughtLevel = optStr(row, 'thought_level') ?? cfgVal(thoughtCfg)
  const thoughtLevels = parseAcpExternalOptions(row.thought_levels) ?? cfgOpts(thoughtCfg)
  const thoughtLevelConfigId = optStr(row, 'thought_level_config_id') ?? thoughtCfg?.id
  const extId = optStr(row, 'external_session_id'), command = optStr(row, 'command'), error = optStr(row, 'error')
  const agentVersion = optStr(row, 'agent_version', 'agentVersion'), agentTitle = optStr(row, 'agent_title', 'agentTitle')
  const availableCommands = parseAcpAvailableCommands(row.available_commands ?? row.availableCommands)
  const discoveredSkills = parseAcpDiscoveredSkills(row.discovered_skills ?? row.discoveredSkills)
  const additionalDirectories = strArr(row.additional_directories, true)
  const agentOverride = optStr(row, 'agent_override'), mcpServerNames = strArr(row.mcp_server_names, true)
  return {
    session_id: optStr(row, 'session_id') ?? '', agent_id: agentId, name: optStr(row, 'name', 'agent_name') ?? agentId,
    provider: parseAcpProvider(row.provider), transport: parseAcpTransport(row.transport), cwd: str(row.cwd), connected: row.connected === true,
    ...(extId ? { external_session_id: extId } : {}), ...(command ? { command } : {}), ...(error ? { error } : {}),
    ...(agentVersion ? { agent_version: agentVersion } : {}), ...(agentTitle ? { agent_title: agentTitle } : {}),
    ...(capabilities ? { capabilities } : {}), ...(currentModel ? { current_model: currentModel } : {}),
    ...(row.current_model_unavailable === true && row.provider === 'codex' && currentModel ? { current_model_unavailable: true as const } : {}),
    ...(currentModelName ? { current_model_name: currentModelName } : {}), ...(models ? { models } : {}),
    ...(currentMode ? { current_mode: currentMode } : {}), ...(currentModeName ? { current_mode_name: currentModeName } : {}), ...(modes ? { modes } : {}),
    ...(modelConfigId ? { model_config_id: modelConfigId } : {}), ...(modeConfigId ? { mode_config_id: modeConfigId } : {}),
    ...(configOptions ? { config_options: configOptions } : {}), ...(thoughtLevel ? { thought_level: thoughtLevel } : {}),
    ...(thoughtLevels ? { thought_levels: thoughtLevels } : {}), ...(thoughtLevelConfigId ? { thought_level_config_id: thoughtLevelConfigId } : {}),
    ...(availableCommands ? { available_commands: availableCommands } : {}), ...(discoveredSkills ? { discovered_skills: discoveredSkills } : {}),
    ...(additionalDirectories?.length ? { additional_directories: additionalDirectories } : {}),
    ...(row.sandbox === true ? { sandbox: true } : {}), ...(agentOverride ? { agent_override: agentOverride } : {}),
    ...(mcpServerNames?.length ? { mcp_server_names: mcpServerNames } : {}),
  }
}

export function parseAcpCatalogResult(value: unknown, fallbackBinding: AcpSessionBinding | null = null): AcpCatalogResult | null {
  const row = recOf(value)
  if (!row) return null
  const binding = parseAcpSessionBinding(row.binding) ?? fallbackBinding
  const connected = typeof row.connected === 'boolean' ? row.connected : Boolean(binding?.connected)
  const capabilities = parseAcpRuntimeCapabilities(row.capabilities) ?? binding?.capabilities
  const config_options = parseAcpConfigOptions(row.config_options ?? row.configOptions) ?? binding?.config_options ?? []
  const rawCommands = parseAcpAvailableCommands(row.commands ?? row.available_commands ?? row.availableCommands)
  const rawSkills = parseAcpDiscoveredSkills(row.skills ?? row.discovered_skills ?? row.discoveredSkills)
  const merged: AcpSessionBinding | null = binding
    ? { ...binding, ...(capabilities ? { capabilities } : {}), ...(config_options.length ? { config_options } : {}), ...(rawCommands ? { available_commands: rawCommands } : {}), ...(rawSkills ? { discovered_skills: rawSkills } : {}) }
    : null
  const resolved = resolveExternalAcpCatalog(merged)
  return { ok: row.ok !== false, connected, ...(merged ? { binding: merged } : {}), commands: resolved.commands, skills: resolved.skills, ...(capabilities ? { capabilities } : {}), config_options }
}

const FLEET_POLL_MS = 2_000
const AGENT_FAMILY_TOOLS = new Set([
  'agent', 'agenttool', 'spawnagents', 'workflow', 'run_workflow', 'runworkflow', 'invoke_subagent', 'invokesubagent',
  'manage_subagents', 'managesubagents', 'handoff', 'handofftool', 'sendmessage', 'sendmessagetool',
  'taskcreate', 'taskcreatetool', 'taskstop', 'taskstoptool', 'taskupdate', 'taskupdatetool', 'awaitagents', 'resetagent',
])
const SPAWN_TOOLS = new Set(['agent', 'agenttool', 'spawnagents', 'workflow', 'run_workflow', 'runworkflow', 'invoke_subagent', 'invokesubagent', 'taskcreate', 'taskcreatetool', 'handoff', 'handofftool'])
const toolMatchesSet = (name: unknown, set: ReadonlySet<string>): boolean => {
  if (typeof name !== 'string' || !name) return false
  const tail = (name.split(/[.:/]/).pop() ?? name).trim().toLowerCase()
  return set.has(tail) || set.has(tail.replace(/[_-]+/g, ''))
}
export const isAgentFamilyTool = (name: unknown): boolean => toolMatchesSet(name, AGENT_FAMILY_TOOLS)
export const isSpawnTool = (name: unknown): boolean => toolMatchesSet(name, SPAWN_TOOLS)
const isRunWorkflowTool = (name: unknown): boolean => {
  if (typeof name !== 'string' || !name) return false
  const tail = (name.split(/[.:/]/).pop() ?? name).trim().toLowerCase()
  return tail === 'run_workflow' || tail === 'runworkflow'
}
function workflowOutputText(value: unknown): string {
  if (typeof value === 'string') return value
  const rec = recOf(value)
  return rec ? (optStr(rec, 'output', 'message', 'text', 'content', 'summary') ?? '') : ''
}
function extractWorkflowBackgroundTask(value: unknown): { readonly taskId: string; readonly shortId: string } | null {
  const raw = workflowOutputText(value)
  if (!raw || !/background task|task id:/i.test(raw)) return null
  const taskId = /(?:task id:\s*|task[_\s]?id["']?\s*[:=]\s*["']?)([^\s"'`,;)}\]]+)/i.exec(raw)?.[1]?.trim()
  return taskId ? { taskId, shortId: taskId.split('/').pop() || taskId } : null
}
const GOAL_WRITE_TOOLS = new Set(['create_goal', 'update_goal'])

export interface AppUpdateView {
  readonly phase: 'checking' | 'current' | 'available' | 'downloading' | 'restarting' | 'error'
  readonly version?: string; readonly notes?: string; readonly pageUrl?: string; readonly publishedAt?: string
  readonly installable?: boolean; readonly reason?: string; readonly received?: number; readonly total?: number; readonly message?: string
}
const UPDATE_PHASES = new Set<string>(['checking', 'current', 'available', 'downloading', 'restarting', 'error'])
export function appUpdateView(value: unknown): AppUpdateView | null {
  const state = recOf(value)
  if (!state || typeof state.phase !== 'string' || !UPDATE_PHASES.has(state.phase)) return null
  const rel = recOf(state.release) ?? {}, txt = (f: unknown) => (typeof f === 'string' ? f : undefined)
  const view: Record<string, unknown> = { phase: state.phase }
  for (const [k, v] of [['version', txt(rel.version) ?? txt(state.version)], ['notes', txt(rel.notes)], ['pageUrl', txt(rel.pageUrl)], ['publishedAt', txt(rel.publishedAt)], ['reason', txt(state.reason)], ['message', txt(state.message)]] as const) if (v !== undefined) view[k] = v
  if (typeof state.installable === 'boolean') view.installable = state.installable
  for (const k of ['received', 'total'] as const) { const n = num(state[k]); if (n !== null) view[k] = n }
  return view as unknown as AppUpdateView
}

export interface ProviderRelayView {
  readonly bound: boolean; readonly live: boolean; readonly destination?: string; readonly profile?: string; readonly model?: string
  readonly requests: number; readonly inFlight: number; readonly lastAt?: number; readonly lastError?: string; readonly expiresAt?: number
  readonly reconnecting?: boolean; readonly lastFailure?: string; readonly onHost?: { readonly profile: string; readonly model: string }
}
export function runsOnThisComputer(frame: { readonly storageScope?: string }, row: { readonly signsIn: boolean; readonly ready?: boolean } | undefined): boolean {
  return Boolean(frame.storageScope?.startsWith('ssh:') && row?.signsIn && row.ready !== true)
}
export function canRemoveProviderProfile(row: ProviderRow): boolean {
  return !row.active && !(row.signsIn && (row.name === 'codex' || row.name === 'claude-code'))
}
export function providerRowState(frame: Pick<Snapshot, 'storageScope' | 'providerRelay'>, row: { readonly name: string; readonly active: boolean; readonly signsIn: boolean }): { inUse: boolean; viaMac: boolean; chip: string | null; status: string } {
  const viaMac = runsOnThisComputer(frame, row), relay = frame.providerRelay
  if (relay?.bound) {
    if (relay.profile === row.name) return { inUse: true, viaMac: true, chip: relay.live ? 'via this Mac' : relay.reconnecting ? 'reconnecting' : 'Mac not connected', status: relay.live ? 'in use' : relay.reconnecting ? 'reconnecting to this computer' : 'needs this computer' }
    return { inUse: false, viaMac, chip: row.active ? 'host default' : null, status: viaMac ? 'runs on this Mac' : 'saved' }
  }
  if (row.active && !viaMac) return { inUse: true, viaMac: false, chip: 'active', status: 'in use' }
  return { inUse: false, viaMac, chip: row.active ? 'host default' : null, status: viaMac ? 'runs on this Mac' : 'saved' }
}
export function providerRelayView(value: unknown): ProviderRelayView | null {
  const row = recOf(value)
  if (!row) return null
  const host = recOf(row.onHost), hostProfile = host ? optStr(host, 'profile') : undefined, hostModel = host ? optStr(host, 'model') : undefined
  if (row.ok === true && row.bound !== true && hostProfile && hostModel) {
    const dest = optStr(row, 'destination')
    return { bound: false, live: true, requests: 0, inFlight: 0, profile: hostProfile, model: hostModel, onHost: { profile: hostProfile, model: hostModel }, ...(dest ? { destination: dest } : {}) }
  }
  if (row.ok !== true || row.bound !== true) return null
  const cnt = (f: unknown) => (typeof f === 'number' && Number.isFinite(f) && f >= 0 ? f : undefined)
  const view: Record<string, unknown> = { bound: true, live: row.live === true, requests: cnt(row.requests) ?? 0, inFlight: cnt(row.inFlight) ?? 0 }
  for (const k of ['destination', 'profile', 'model', 'lastError', 'lastFailure'] as const) { const v = typeof row[k] === 'string' && row[k] ? row[k] : undefined; if (v) view[k] = v }
  if (row.reconnecting === true && row.live !== true) view.reconnecting = true
  for (const k of ['lastAt', 'expiresAt'] as const) { const n = cnt(row[k]); if (n !== undefined) view[k] = n }
  return view as unknown as ProviderRelayView
}

const delegationModeValue = (v: unknown): 'off' | 'auto' | 'eager' => (v === 'off' || v === 'eager' ? v : 'auto')
type HarnessMode = 'lean' | 'full'
const harnessModeValue = (v: unknown): HarnessMode | null => v === 'lean' || v === 'full' ? v : null
const REVEAL_USER_MESSAGE_MAX_PAGES = 20
const STREAM_FRAME_MS = 50
const RUNNING_ELSEWHERE = /still running a turn under another connection/i

export function spawnMembersOf(name: unknown, args: unknown, callId: string): AgentMember[] {
  if (typeof name === 'string' && /(^|[.:])workflow$/i.test(name)) return []
  const parsed = parseArgs(args)
  const promptOf = (v: Readonly<Record<string, unknown>>) => str(v.prompt) || str(v.Prompt) || str(v.task) || str(v.Task)
  const baseOf = (v: Readonly<Record<string, unknown>>) => str(v.subagent_type) || str(v.subagent_name) || str(v.SubagentName) || str(v.TypeName) || str(v.type_name) || str(v.Role) || str(v.role) || str(v.target_agent) || str(v.agent)
  const labelOf = (v: Readonly<Record<string, unknown>>, idx: number) => str(v.title) || str(v.Title) || str(v.name) || str(v.Name) || str(v.subagent_name) || str(v.SubagentName) || str(v.Role) || str(v.role) || str(v.description) || str(v.Description) || str(v.TypeName) || str(v.type_name) || promptOf(v).slice(0, 60) || `agent ${idx + 1}`
  const toMember = (r: Readonly<Record<string, unknown>>, idx: number, preferAgent: boolean): AgentMember => ({
    key: `${callId}:${idx}`, title: labelOf(r, idx), status: 'working',
    baseAgent: (preferAgent ? str(r.agent) : '') || baseOf(r), prompt: promptOf(r),
    model: str(r.model) || str(r.Model), providerProfile: str(r.provider_profile), reasoningEffort: str(r.reasoning_effort),
  })
  if (Array.isArray(parsed.agents) && parsed.agents.length) return parsed.agents.map((item, idx) => toMember(recOf(item) ?? {}, idx, true))
  return isSpawnTool(name) ? [toMember(parsed, 0, false)] : []
}

function agentReceiptRows(value: unknown): Record<string, unknown>[] {
  if (typeof value === 'string') { try { value = JSON.parse(value) } catch { return [] } }
  if (!value || typeof value !== 'object') return []
  const obj = value as Record<string, unknown>
  const rows = Array.isArray(value) ? value : Array.isArray(obj.agents) ? obj.agents : (obj.id || obj.conversation_id || obj.conversationId) ? [obj] : []
  return rows.filter((r): r is Record<string, unknown> => recOf(r) !== null)
}

export interface SessionMenuState { readonly id: string; readonly key: string; readonly title: string; readonly x: number; readonly y: number; readonly renaming?: boolean; readonly pending?: boolean; readonly error?: string }
export interface ReasoningLevelRow { readonly effort: string; readonly description: string }
export interface ContextBreakdown { readonly systemPromptTokens: number; readonly toolsTokens: number; readonly messagesTokens: number; readonly totalTokens: number; readonly contextLimit: number }

export interface PickerProfile {
  readonly name: string
  readonly label: string
  readonly provider: string
  readonly active: boolean
  readonly models: readonly ModelChoice[]
  readonly warning?: string
}

const MODEL_FALLBACK_PREFIX = "Model capability discovery incomplete, using the profile's configured models: "
function confirmedModelIds(result: Readonly<Record<string, unknown>>, profile?: string): string[] {
  if (result.ok !== true || result.warning || result.error ||
      (profile !== undefined && result.profile !== undefined && result.profile !== profile)) return []
  const source = result.source
  if (source !== undefined && source !== 'remote' && source !== 'provider' &&
      !(profile === undefined && source === 'approved_local_setup')) return []
  return [...new Set(strArr(result.models, true))]
}

interface FactoryBoardState {
  readonly open: boolean
  readonly rows: readonly FactoryBoardRow[] | null
  readonly truncated: boolean
  readonly error: string
}

interface FactoryState {
  readonly selected: boolean
  readonly run: FactoryRun | null
  readonly busy: boolean
  readonly error: string
  readonly actionError?: string
}
type FactoryRequest = FactoryAction | { action: 'draft'; text: string; images?: readonly ComposerImage[] }
  | { action: 'status' } | { action: 'discuss'; text: string }

export interface Snapshot {
  readonly swarm?: SwarmStatusSnapshot | null; readonly swarmMessages?: readonly SwarmBoardMessage[]
  readonly swarmInspect?: SwarmMemberInspectResult | null; readonly swarmInspectTarget?: string
  readonly swarmLoading?: boolean; readonly swarmError?: string | null; readonly swarmOpen?: boolean; readonly swarmOpenRevision?: number
  readonly sideQuestionTurns?: readonly SideQuestionTurn[]; readonly sideQuestionStreaming?: boolean; readonly sideQuestionError?: string | null
  readonly sideQuestionOpen?: boolean; readonly sideQuestionOpenRevision?: number; readonly sideQuestionModel?: string
  readonly acpAgents?: readonly AcpExternalAgentInfo[]; readonly acpBinding?: AcpSessionBinding | null; readonly savedAcpBinding?: AcpSessionBinding | null
  /** This thread's folder was renamed, moved or deleted. */
  readonly cwdMissing?: boolean
  readonly acpConnecting?: boolean; readonly acpError?: string | null; readonly acpAuthRequired?: boolean; readonly acpAuthMethods?: readonly AcpAuthMethodInfo[]
  readonly learning?: LearningList | null; readonly learningCounts?: LearningCounts; readonly learningLoading?: boolean; readonly learningError?: string
  readonly learningReviewBusy?: boolean; readonly learningResults?: Readonly<Record<string, LearningResult>>
  readonly learningOpen?: boolean; readonly learningOpenRevision?: number; readonly learningProposalId?: string
  readonly connection: Connection; readonly noWorkspace: boolean; readonly submissionPending?: boolean
  readonly personalizationSupported?: boolean
  readonly factory?: FactoryState | null
  readonly factoryBoard?: FactoryBoardState | null
  /** Private names of Darius jobs by thread. The shared thread list never carries them. */
  readonly factoryNames?: Readonly<Record<string, string>>
  readonly factoryHints?: readonly { readonly id: string; readonly cwd: string; readonly waiting: boolean; readonly title?: string }[]
  readonly voiceChatSupported?: boolean
  readonly steeringPending?: boolean
  readonly cwd: string; readonly model: string; readonly currentAgentPreset: string; readonly agentPresets: readonly AgentPreset[]; readonly agentPresetsError: string | null
  readonly channels: readonly ChannelRow[]; readonly channelsAvailable: boolean; readonly channelsConfigured: boolean; readonly channelsLoading?: boolean; readonly channelsError?: string
  readonly terminals: readonly TerminalRow[]; readonly terminalsLoading: boolean; readonly terminalsError: string | null
  readonly searchOpen: boolean; readonly searchQuery?: string; readonly searchResults: readonly SessionSearchHit[]; readonly searchStats: SessionSearchStats | null; readonly searchSearching: boolean; readonly searchError: string | null
  readonly branch: string; readonly daemonWarning: string | null
  readonly runtimeUpdate?: 'checking' | 'waiting' | 'restarting' | 'failed'; readonly runtimeUpdateMessage?: string; readonly runtimeBlockers?: readonly string[]
  readonly costUsd: number | null; readonly costBasis: 'subscription' | null; readonly mcpStatus: Readonly<Record<string, McpServerStatus>>
  readonly mcpConfig?: McpConfigSnapshot | null | undefined
  readonly models: readonly ModelChoice[]; readonly contextTokens: number | null; readonly contextMax: number | null
  readonly ttftMs: number | null; readonly tokensPerSecond: number | null; readonly llmDurationMs: number; readonly llmSteps: number
  readonly toolDurationMs: number; readonly toolSteps: number; readonly inputTokens: number; readonly outputTokens: number
  readonly metricPhase: 'llm' | 'tool' | null; readonly metricPhaseStartedAt: number | null
  readonly cacheHitRate: number | null; readonly cacheReadTokens: number | null; readonly cacheWriteTokens: number | null
  readonly sessions: readonly SessionRow[]; readonly live: readonly SessionRow[]; readonly fleet: readonly SessionRow[]
  readonly skillSuggestions: readonly SkillSuggestion[]; readonly creatorTrace: readonly CreatorTrace[]; readonly backgroundJobs: readonly BackgroundJob[]
  readonly currentId: string; readonly sessionOpenRevision: number; readonly currentTitle: string; readonly sessionKey: string; readonly goal: string
  readonly waitingInteractions?: readonly (DesktopApproval | import('./types.js').TaskQuestion)[]
  readonly approval: DesktopApproval | null; readonly question: import('./types.js').TaskQuestion | null; readonly interactionHidden: boolean
  readonly planMode: boolean; readonly turnActive: boolean; readonly networkRetrying?: boolean; readonly retryProgress?: RetryProgress | null; readonly liveFocus?: string | null; readonly compacting?: string
  readonly turnFailed: boolean; readonly turnSeconds: number; readonly turnStartedAt?: number | null
  readonly blocks: readonly Block[]; readonly historyMore?: boolean; readonly historyLoading?: boolean; readonly historyError?: string | null
  readonly error: string | null; readonly tab: WorkspaceTab; readonly turnCount: number; readonly queue: readonly QueueItem[]
  readonly changes: readonly DiffFile[]; readonly changesKept: boolean; readonly changesFocus?: { readonly path: string; readonly at: number } | null
  readonly todos: readonly TodoItem[] | null; readonly plan: PlanState | null; readonly log: readonly LogEntry[]; readonly failed: FailedTurn | null; readonly stopArmed: boolean
  readonly settingsOpen: boolean; readonly settingsTab: SettingsTab; readonly paletteOpen: boolean; readonly pickerOpen: boolean; readonly modelMenuOpen: boolean
  readonly appUpdate: AppUpdateView | null; readonly providerRelay: ProviderRelayView | null; readonly terminalFocus?: { readonly id: string; readonly revision: number }
  readonly delegationMode: 'off' | 'auto' | 'eager'; readonly delegationMenuOpen: boolean
  readonly harnessMode: HarnessMode | null; readonly harnessModePending: boolean; readonly harnessModeError: string | null
  readonly contextMenuOpen: boolean; readonly contextBreakdown: ContextBreakdown | null; readonly contextBreakdownLoading: boolean
  readonly reasoningPickerOpen: boolean; readonly reasoningEffort: string; readonly reasoningLevels: readonly ReasoningLevelRow[]; readonly reasoningDefault: string; readonly reasoningNote: string; readonly reasoningLoading: boolean
  readonly wsMenuOpen: boolean; readonly wsMenuIntent?: 'switch' | 'new-thread'
  readonly taskTemplate?: TaskTemplate | null
  readonly workspaceDirectories?: readonly string[]; readonly sessionActivity?: Readonly<Record<string, number>>
  readonly contexts?: readonly WorkspaceContext[]; readonly storageScope?: string; readonly contextHost?: string
  readonly workspaceBusy: boolean; readonly workspaceError: string | null; readonly sessionMenu: SessionMenuState | null
  readonly streamThinking: boolean; readonly taskModalOpen: boolean
  readonly providers: readonly ProviderRow[]; readonly providerError: string; readonly navigating: 'session' | 'fresh' | null
  readonly providersLoading: boolean; readonly modelsLoading: boolean; readonly modelsError: string | null
  readonly modelCatalogRevision?: number
  readonly providerSwitching: string | null; readonly providerSwitchError: string | null
  readonly runMode: RunModeView | null; readonly runModeError: string; readonly runModeSaving: boolean; readonly localSetup: LocalSetupView
  readonly providerModels: Readonly<Record<string, readonly CachedModel[]>>; readonly providerModelLoading: readonly string[]; readonly providerModelWarnings: Readonly<Record<string, string>>
  readonly providerTypes: readonly ProviderTypeRow[]; readonly commands: readonly { readonly name: string; readonly description: string }[]
  readonly permissionMode: string; readonly permissionUpdating: boolean; readonly permissionError: string | null; readonly snippets: Readonly<Record<string, string>>
}

const str = (value: unknown): string => (typeof value === 'string' ? value : '')

const num = (value: unknown): number | null => (typeof value === 'number' && Number.isFinite(value) ? value : null)

function cachedModelsFromResult(result: Record<string, unknown>): CachedModel[] {
  const byId = new Map<string, CachedModel>()
  for (const value of Array.isArray(result.catalog) ? result.catalog : []) {
    const r = recOf(value), id = r ? str(r.id).trim() : ''
    if (!r || !id) continue
    const cl = num(r.context_limit), mo = num(r.max_output_tokens), cs = capabilitySource(r.context_source), os = capabilitySource(r.output_source)
    byId.set(id, { id, ...(cl === null ? {} : { contextLimit: cl }), ...(cs === undefined ? {} : { contextSource: cs }), ...(mo === null ? {} : { maxOutputTokens: mo }), ...(os === undefined ? {} : { outputSource: os }), overridden: r.overridden === true })
  }
  for (const id of Array.isArray(result.models) ? result.models.map(v => str(v).trim()).filter(Boolean) : []) {
    if (!byId.has(id)) byId.set(id, { id, overridden: false })
  }
  return [...byId.values()]
}

function agentPresetsFromResult(result: Record<string, unknown>): AgentPreset[] {
  const out: AgentPreset[] = []
  for (const value of Array.isArray(result.presets) ? result.presets : []) {
    const row = recOf(value), id = row ? str(row.id).trim() : ''
    if (!row || !id) continue
    const tv = str(row.trust), trust: AgentPreset['trust'] = tv === 'system' || tv === 'project' ? tv : 'user', broken = str(row.broken)
    out.push({ id, name: str(row.name) || id, description: str(row.description), trust, isDefault: row.is_default === true, manageable: row.manageable === true, ...(broken ? { broken } : {}) })
  }
  return out
}

const capabilitySource = (v: unknown): CachedModel['contextSource'] | undefined =>
  v === 'catalog' || v === 'override' || v === 'provider' || v === 'unknown' ? v : undefined

function channelStatusFrom(result: Record<string, unknown>): ChannelStatus {
  const channels: ChannelRow[] = []
  for (const value of Array.isArray(result.channels) ? result.channels : []) {
    const row = recOf(value), name = row ? str(row.name).trim() : ''
    if (!row || !name) continue
    const op = str(row.last_operation), err = str(row.last_error)
    channels.push({ name, adapterName: str(row.adapter_name) || name, enabled: row.enabled === true, ...(op ? { lastOperation: op } : {}), ...(err ? { lastError: err } : {}) })
  }
  return { channels, available: result.channels_available === true, configured: result.channels_configured === true }
}

function terminalRowOf(value: unknown): TerminalRow | null {
  const row = recOf(value), id = row ? str(row.id).trim() : ''
  if (!row || !id) return null
  const pid = num(row.pid), endedAt = num(row.endedAt)
  return {
    id, kind: str(row.kind) || 'background', label: str(row.label), command: str(row.command), cwd: str(row.cwd),
    ...(pid === null ? {} : { pid }), running: row.running === true, startedAt: Math.max(0, num(row.startedAt) ?? 0),
    ...(endedAt === null ? {} : { endedAt }), exitCode: typeof row.exitCode === 'number' ? row.exitCode : null,
    outputChars: Math.max(0, num(row.outputChars) ?? 0), canWrite: row.canWrite === true, canInterrupt: row.canInterrupt === true, canKill: row.canKill === true,
  }
}

const terminalsFromResult = (result: Record<string, unknown>): TerminalRow[] =>
  (Array.isArray(result.terminals) ? result.terminals : []).map(terminalRowOf).filter((r): r is TerminalRow => r !== null)

function terminalDetailOf(value: unknown): TerminalDetail | null {
  const row = terminalRowOf(value)
  if (!row) return null
  const r = (value ?? {}) as Record<string, unknown>
  return { ...row, output: str(r.output), outputTruncated: r.outputTruncated === true }
}

function searchHitOf(value: unknown): SessionSearchHit | null {
  const row = recOf(value), sessionId = row ? str(row.session_id).trim() : ''
  return row && sessionId ? { sessionId, messageIndex: Math.max(0, num(row.message_index) ?? 0), role: str(row.role), excerpt: str(row.excerpt), title: str(row.title), updatedAt: str(row.updated_at) } : null
}

function searchStatsOf(value: unknown): SessionSearchStats | null {
  const row = recOf(value)
  return row ? { sessions: Math.max(0, num(row.sessions) ?? 0), indexedMessages: Math.max(0, num(row.indexed_messages) ?? 0), searchableMessages: Math.max(0, num(row.searchable_messages) ?? 0) } : null
}

export type { ComposerImage }

export const isEmptyConversation = (snap: Snapshot): boolean =>
  snap.connection === 'online' && !snap.factory?.run && !snap.turnActive && !snap.approval && !snap.question && !snap.failed && !snap.historyMore && !snap.historyError
  && snap.blocks.every(b => (b.kind === 'notice' && !b.error) || (!snap.streamThinking && b.kind === 'thinking'))

export const isBlankTask = (snap: Snapshot): boolean =>
  snap.tab === 'activity' && isEmptyConversation(snap) && !parseGoal(snap.goal) && !snap.fleet.length && !snap.todos?.length && !snap.plan

export const canDraftFactory = (snap: Snapshot): boolean => Boolean(snap.factory && snap.personalizationSupported === true &&
  !snap.planMode && !snap.acpConnecting && !snap.navigating && !snap.submissionPending && !snap.steeringPending && !snap.compacting && !snap.turnCount && isBlankTask(snap))

export const canViewFactoryBoard = (snap: Snapshot): boolean => Boolean(snap.factory?.selected && snap.personalizationSupported === true &&
  !isVscodeHost() && snap.storageScope === '' && !snap.noWorkspace && snap.cwd && snap.currentId && snap.sessionKey &&
  snap.connection === 'online' && !snap.navigating && !snap.acpConnecting &&
  (!snap.acpBinding || snap.acpBinding.transport === 'native') && (!snap.savedAcpBinding || snap.savedAcpBinding.transport === 'native') &&
  (snap.factory.run ? snap.factory.run.sessionId === snap.currentId : canDraftFactory(snap)))

// The brief can reuse an explicit Jobs visit, never stale rows kept for retry.
export function factoryPeerJobs(snap: Snapshot): readonly FactoryBoardRow[] | undefined {
  const board = snap.factoryBoard, run = snap.factory?.run
  if (!run || !board?.rows || board.error || !canViewFactoryBoard(snap)) return
  return board.rows.filter(row => row.sessionId !== run.sessionId && row.id !== run.id)
}

const clientHandshake = (): Record<string, unknown> => ({
  client_version: DESKTOP_VERSION, client_protocol: DESKTOP_DAEMON_PROTOCOL,
  ...(EXPECTED_DAEMON_BUILD_ID ? { expected_daemon_build_id: EXPECTED_DAEMON_BUILD_ID } : {}),
})

function epochMsOf(when: unknown): number | undefined {
  if (typeof when === 'number' && Number.isFinite(when) && when > 0) return when > 1e11 ? Math.round(when) : Math.round(when * 1000)
  if (typeof when === 'string') { const parsed = Date.parse(when); if (!Number.isNaN(parsed)) return parsed }
  return undefined
}

export function ageOf(when: unknown): string {
  const ms = epochMsOf(when)
  if (ms === undefined) return ''
  const minutes = Math.floor((Date.now() - ms) / 60_000)
  if (minutes < 1) return 'now'
  if (minutes < 60) return `${minutes}m`
  const hours = Math.floor(minutes / 60)
  return hours < 24 ? `${hours}h` : `${Math.floor(hours / 24)}d`
}

export function providerOf(id: string): string {
  const slashed = id.split('/')[0]
  return slashed && id.includes('/') ? slashed : 'Models'
}

function toChoices(ids: readonly string[], catalog?: unknown, group = ''): ModelChoice[] {
  const entries = new Map<string, Record<string, unknown>>()
  if (Array.isArray(catalog)) {
    for (const item of catalog) { const r = recOf(item); if (r && typeof r.id === 'string') entries.set(r.id, r) }
  }
  return ids.filter(Boolean).map(id => {
    const entry = entries.get(id), label = str(entry?.display_name), hint = str(entry?.description)
    return { id, provider: group || providerOf(id), ...(label ? { label } : {}), ...(hint ? { hint } : {}) }
  })
}

function skillSuggestionOf(value: unknown): SkillSuggestion | null {
  const row = recOf(value), skillName = row ? str(row.skill_name ?? row.skillName) : ''
  if (!row || !skillName) return null
  const rawTools = row.unique_tools ?? row.uniqueTools
  return { skillName, description: str(row.description), version: str(row.version), sourcePath: str(row.source_path ?? row.sourcePath), toolCount: num(row.tool_count ?? row.toolCount) ?? 0, uniqueTools: Array.isArray(rawTools) ? rawTools.map(str).filter(Boolean) : [] }
}

function creatorTraceOf(value: unknown): CreatorTrace | null {
  const row = recOf(value), action = row ? str(row.action) : '', status = row?.status === 'error' ? 'error' : row?.status === 'ok' ? 'ok' : null
  return row && action && status ? { action, status, name: str(row.name), version: str(row.version), detail: str(row.detail), at: str(row.at) } : null
}

function wireProviderOf(row: Record<string, unknown>): string | undefined {
  const binding = recOf(row.acp_binding) ?? recOf(row.saved_acp_binding)
  if (binding && str(binding.transport).toLowerCase() === 'native') return undefined
  const clean = ((binding ? (str(binding.provider) || str(binding.agent_id)) : '') || str(row.acp_provider) || str(row.acp_agent_id) || str(row.provider)).trim().toLowerCase()
  return clean && clean !== 'xerxes' && clean !== 'native' ? clean : undefined
}

const wireRow = (row: Record<string, unknown>, currentId: string): SessionRow | null => {
  const id = str(row.id ?? row.session_id ?? row.key)
  if (!id) return null
  const status = (num(row.pending_interaction_count) ?? 0) > 0 || row.status === 'waiting' ? 'waiting' : row.active_turn_id || str(row.status) === 'working' || str(row.status) === 'acting' ? 'working' : str(row.status) || ''
  const activeAt = epochMsOf(row.updated_at ?? row.last_active)
  const turnStartedAt = status === 'working' ? (inflightStartedAtMs(row.inflight) ?? epochMsOf(row.turn_started_at)) : undefined
  const provider = wireProviderOf(row), branch = str(row.branch) || undefined, parentId = str(row.parent_session_id)
  return {
    id, key: str(row.key) || id, title: str(row.title) || `#${id.slice(0, 6)}`, status, age: ageOf(row.updated_at ?? row.last_active),
    ...(activeAt === undefined ? {} : { activeAt }), ...(turnStartedAt === undefined || turnStartedAt === null ? {} : { turnStartedAt }),
    ...(provider === undefined ? {} : { provider }), ...(branch === undefined ? {} : { branch }),
    ...(parentId ? { parentId } : {}), ...(row.last_stop_reason === 'provider_failed' || row.last_stop_reason === 'turn_failed' ? { failed: true as const } : {}),
    current: id === currentId, kind: str(row.kind ?? row.session_kind) === 'subagent' ? 'subagent' : 'main',
    turns: num(row.turn_count) ?? 0, messages: num(row.message_count) ?? num(row.messages) ?? 0, cwd: str(row.cwd), untitled: !str(row.title),
  } satisfies SessionRow
}

function normalize(rows: unknown, currentId: string): SessionRow[] {
  if (!Array.isArray(rows)) return []
  const out: SessionRow[] = []
  for (const raw of rows) { const r = recOf(raw), mapped = r ? wireRow(r, currentId) : null; if (mapped) out.push(mapped) }
  return out
}

function planItemsOf(markdown: string): PlanItem[] {
  const items: PlanItem[] = []
  for (const line of markdown.split('\n')) {
    const match = /^\s*[-*]\s+\[([ xX])]\s*(.+)$/.exec(line)
    if (match) items.push({ done: match[1]!.toLowerCase() === 'x', text: match[2]!.trim() })
  }
  return items
}

export function isPlanReview(question: import('./types.js').TaskQuestion): boolean {
  if (question.items.length !== 1) return false
  const only = question.items[0]!
  if (only.allowFreeform === false) return false
  const haystack = `${only.question} ${only.options.join(' ')}`.toLowerCase()
  return haystack.includes('plan') && (haystack.includes('approve') || haystack.includes('accept'))
}

export function inflightStartedAtMs(inflight: unknown): number | null {
  const r = recOf(inflight), sec = r ? num(r.started_at) : null
  return sec !== null && sec > 0 ? Math.round(sec * 1000) : null
}

// Native inflight.assistant flattens every text delta across tool calls. Match
// whole stored messages, allowing whitespace differences only at their edges.
function legacyAssistantTail(assistant: string, parts: readonly string[], paged: boolean): string {
  const first = parts[0]?.trim()
  if (!first || /… \[truncated \d+ KB in history preview\] …/.test(assistant)) return assistant
  let cursor = 0
  if (paged) {
    // The prompt and start of the reply fell off the page. A shared call ID
    // identifies the turn, but a repeated fragment cannot identify its offset.
    // Prefer the entire visible run: a board link may occur many times.
    const run = parts.join('').trim()
    const anchor = assistant.includes(run) ? run : first
    cursor = assistant.indexOf(anchor)
    if (cursor < 0 || assistant.lastIndexOf(anchor) !== cursor) return assistant
    if (cursor && /[\p{L}\p{N}]$/u.test(assistant.slice(0, cursor)) && /^[\p{L}\p{N}]/u.test(anchor)) return assistant
  }
  for (const raw of parts) {
    if (assistant.startsWith(raw, cursor)) { cursor += raw.length; continue }
    while (cursor < assistant.length && /\s/.test(assistant[cursor]!)) cursor++
    const text = raw.trim()
    if (!assistant.startsWith(text, cursor)) return assistant
    cursor += text.length
  }
  const rest = assistant.slice(cursor)
  return rest.trim() ? rest : ''
}

export function applyInflightTurn(builder: BlockBuilder, inflight: unknown): { readonly user?: string; readonly startedAtMs?: number } | null {
  const record = recOf(inflight)
  if (!record) return null
  const rawUser = str(record.user).trim(), thinking = str(record.thinking), assistant = str(record.assistant)
  const tools = Array.isArray(record.tools) ? record.tools : [], startedAtMs = inflightStartedAtMs(record)
  let hydratedUser: string | undefined
  const existingBlocks = builder.snapshot(true), existingToolIds = new Set<string>(), existingToolBlockIndex = new Map<string, number>()
  for (let i = 0; i < existingBlocks.length; i += 1) {
    const block = existingBlocks[i]!
    if (block.kind === 'tools') {
      for (const item of block.items) if (item.id) { existingToolIds.add(item.id); if (!existingToolBlockIndex.has(item.id)) existingToolBlockIndex.set(item.id, i) }
    }
  }
  const sliceTurnTail = (firstUser: string, toolIds: readonly string[], agentTexts: ReadonlySet<string>, thinkTexts: ReadonlySet<string>) => {
    let anchor = -1, earliest = -1
    for (const id of toolIds) { const idx = existingToolBlockIndex.get(id); if (idx !== undefined && (earliest === -1 || idx < earliest)) earliest = idx }
    if (earliest >= 0) {
      if (firstUser) for (let i = earliest - 1; i >= 0; i -= 1) {
        const block = existingBlocks[i]!
        if (block.kind === 'user' && block.text.trim() === firstUser) { anchor = i; break }
      }
      if (anchor < 0) for (let i = earliest - 1; i >= 0; i -= 1) if (existingBlocks[i]!.kind === 'user') { anchor = i; break }
      if (anchor < 0) anchor = earliest
    } else if (firstUser) {
      let lastUserIdx = -1
      for (let i = existingBlocks.length - 1; i >= 0; i -= 1) if (existingBlocks[i]!.kind === 'user') { lastUserIdx = i; break }
      const ub = lastUserIdx >= 0 ? existingBlocks[lastUserIdx] : undefined
      if (ub?.kind === 'user' && ub.text.trim() === firstUser) {
        const after = existingBlocks.slice(lastUserIdx + 1), agents = after.filter(b => b.kind === 'agent')
        if (!agents.length || agents.every(b => agentTexts.has(b.text.trim())) || after.some(b => b.kind === 'thinking' && thinkTexts.has(b.text.trim()))) anchor = lastUserIdx
      }
    }
    const tail = anchor >= 0 ? existingBlocks.slice(anchor) : []
    const agentParts = tail.filter(b => b.kind === 'agent').map(b => b.text)
    return {
      agentParts, startsAtTool: earliest >= 0 && anchor === earliest,
      users: tail.filter(b => b.kind === 'user').map(b => b.text.trim()),
      thinking: new Set(tail.filter(b => b.kind === 'thinking').map(b => b.text.trim())),
      agents: new Set(agentParts.map(t => t.trim())),
    }
  }
  const replayTools = (chronological = false): void => {
    for (const [toolIndex, rawTool] of tools.entries()) {
      const tool = recOf(rawTool), name = tool ? str(tool.name).trim() : ''
      if (!tool || !name) continue
      const id = str(tool.id).trim() || `inflight-${toolIndex}`
      const existing = existingToolIds.has(id)
      // A compact transcript can omit the newest pending call. Do not replay older completed calls out of order.
      if (chronological && !existing && (typeof tool.ok === 'boolean' || typeof tool.duration_ms === 'number' || typeof tool.error === 'string')) continue
      if (existing && !builder.resumeUnansweredTool(existingToolBlockIndex.get(id), id)) continue
      existingToolIds.add(id)
      const rawArgs = typeof tool.arguments === 'string' ? tool.arguments.trim() : '', context = str(tool.context).trim()
      let toolArgs: unknown = tool.arguments
      if (rawArgs && context) {
        try { if (!recOf(JSON.parse(rawArgs))) toolArgs = context } catch { toolArgs = context }
      } else if (!rawArgs && context) toolArgs = context
      if (!existing) builder.push('tool_call', { id, tool_call_id: id, name, ...(toolArgs !== undefined ? { arguments: toolArgs } : {}) })
      if (typeof tool.ok === 'boolean' || typeof tool.duration_ms === 'number' || typeof tool.error === 'string') {
        const errorText = str(tool.error) || (tool.ok === false ? 'Tool execution failed.' : '')
        builder.push('tool_result', { id, tool_call_id: id, name, ...(typeof tool.duration_ms === 'number' ? { duration_ms: tool.duration_ms } : {}), ...(typeof tool.output_preview === 'string' ? { return_value: tool.output_preview } : {}), ...(errorText ? { error: errorText } : {}) })
      }
    }
  }
  if (Array.isArray(record.messages) && record.messages.length > 0) {
    const chronological = blocksFromStoredMessages(record.messages, { executions: Array.isArray(record.executions) ? record.executions : [], live: true })
    let firstUser = '', userCursor = 0
    const chronoToolIds: string[] = [], chronoAgents = new Set<string>(), chronoThink = new Set<string>()
    for (const block of chronological) {
      if (block.kind === 'user' && !firstUser) { const c = withoutTurnContext(block.text).trim(); if (c) firstUser = c }
      else if (block.kind === 'tools') { for (const item of block.items) if (item.id) chronoToolIds.push(item.id) }
      else if (block.kind === 'agent' && block.text.trim()) chronoAgents.add(block.text.trim())
      else if (block.kind === 'thinking' && block.text.trim()) chronoThink.add(block.text.trim())
    }
    const seen = sliceTurnTail(firstUser, chronoToolIds, chronoAgents, chronoThink)
    for (const block of chronological) {
      if (block.kind === 'user') {
        const clean = withoutTurnContext(block.text).trim()
        if (!clean) continue
        if (!hydratedUser) hydratedUser = clean
        const nextMatch = seen.users.indexOf(clean, userCursor)
        if (nextMatch >= 0) userCursor = nextMatch + 1
        else builder.pushUser(clean, block.contextSummary === true, block.images)
      } else if (block.kind === 'thinking') {
        const clean = block.text.trim()
        if (clean && !seen.thinking.has(clean)) { seen.thinking.add(clean); builder.push('think_part', { think: block.text }) }
      } else if (block.kind === 'tools') {
        for (const item of block.items) {
          const existing = !!item.id && existingToolIds.has(item.id)
          if (existing && !builder.resumeUnansweredTool(existingToolBlockIndex.get(item.id), item.id)) continue
          if (item.id) existingToolIds.add(item.id)
          if (!existing) builder.push('tool_call', { id: item.id, tool_call_id: item.id, name: item.name || item.verb, arguments: item.arg, ...(item.title ? { title: item.title } : {}), ...(item.kind ? { kind: item.kind } : {}) })
          if (item.state !== 'working') {
            builder.push('tool_result', { id: item.id, tool_call_id: item.id, name: item.verb, ...(item.output ? { return_value: item.output } : {}), ...(item.state === 'failed' ? { error: item.error || item.output || 'Tool execution failed.' } : {}), ...(item.diff ? { diff: item.diff } : {}), ...(item.diffs ? { diffs: item.diffs } : {}) })
          }
        }
      } else if (block.kind === 'agent') {
        const clean = block.text.trim()
        if (block.text && !seen.agents.has(clean)) { seen.agents.add(clean); builder.push('text_part', { text: block.text }) }
      }
    }
    replayTools(true)
    return { ...(hydratedUser ? { user: hydratedUser } : {}), ...(startedAtMs !== null ? { startedAtMs } : {}) }
  }
  const cleanRawUser = rawUser && !isLegacyHarnessPrompt(rawUser) ? withoutTurnContext(rawUser).trim() : ''
  let sharedCall = false
  const legacyToolIds = tools.map((rt, idx) => {
    const t = recOf(rt)
    if (!t || !str(t.name).trim()) return ''
    const id = str(t.id).trim()
    if (id && existingToolIds.has(id)) sharedCall = true
    return id || `inflight-${idx}`
  }).filter(Boolean)
  const seen = sliceTurnTail(cleanRawUser, legacyToolIds, new Set(assistant.trim() ? [assistant.trim()] : []), new Set(thinking.trim() ? [thinking.trim()] : []))
  const paged = sharedCall && seen.startsAtTool
  let userCursor = 0
  if (cleanRawUser) {
    hydratedUser = cleanRawUser
    const nextMatch = seen.users.indexOf(cleanRawUser, userCursor)
    if (nextMatch >= 0) userCursor = nextMatch + 1
    else if (!paged) builder.pushUser(cleanRawUser)
  }
  if (thinking.trim() && !seen.thinking.has(thinking.trim())) { seen.thinking.add(thinking.trim()); builder.push('think_part', { think: thinking }) }
  replayTools()
  if (assistant && !seen.agents.has(assistant.trim())) {
    const anchored = sharedCall && (paged || !cleanRawUser || userCursor > 0)
    // A long turn can have more history actions than IDs in inflight.tools.
    // Include visible messages before the first shared call for paged matches.
    const parts = paged ? existingBlocks.filter(b => b.kind === 'agent').map(b => b.text) : seen.agentParts
    const rest = anchored ? legacyAssistantTail(assistant, parts, paged)
      : parts.join('').replace(/\s+/g, '') === assistant.replace(/\s+/g, '') ? '' : assistant
    if (rest) builder.push('text_part', { text: rest })
  }
  for (const rawSteer of Array.isArray(record.steers) ? record.steers.filter((v): v is string => typeof v === 'string') : []) {
    const cleanSteer = withoutTurnContext(rawSteer).trim()
    if (!cleanSteer) continue
    const nextMatch = seen.users.indexOf(cleanSteer, userCursor)
    if (nextMatch >= 0) userCursor = nextMatch + 1
    else builder.pushFollowUp(cleanSteer)
  }
  return { ...(hydratedUser ? { user: hydratedUser } : {}), ...(startedAtMs !== null ? { startedAtMs } : {}) }
}

export const LOG_CAP = 300
export const SLICE_TRANSCRIPT = 1 << 0
export const SLICE_TELEMETRY = 1 << 1
export const SLICE_SIDEBAR = 1 << 2
export const SLICE_SWARM = 1 << 3
export const SLICE_OVERLAY = 1 << 4
export const SLICE_CONNECTION = 1 << 5
export const SLICE_SIDE_Q = 1 << 6
export const SLICE_COMPOSER = 1 << 7
export const SLICE_LOG = 1 << 8
export const SLICE_ALL = 0x1ff

const FIELD_CHANNEL: Readonly<Record<string, number>> = {
  blocks: SLICE_TRANSCRIPT, log: SLICE_LOG, turnActive: SLICE_TRANSCRIPT | SLICE_COMPOSER | SLICE_TELEMETRY,
  compacting: SLICE_COMPOSER,
  turnFailed: SLICE_TRANSCRIPT | SLICE_SIDEBAR, failed: SLICE_TRANSCRIPT, turnCount: SLICE_TRANSCRIPT | SLICE_TELEMETRY,
  turnSeconds: SLICE_TELEMETRY, turnStartedAt: SLICE_TELEMETRY | SLICE_TRANSCRIPT, liveFocus: SLICE_TRANSCRIPT | SLICE_TELEMETRY,
  ttftMs: SLICE_TELEMETRY, tokensPerSecond: SLICE_TELEMETRY, llmDurationMs: SLICE_TELEMETRY, llmSteps: SLICE_TELEMETRY,
  toolDurationMs: SLICE_TELEMETRY, toolSteps: SLICE_TELEMETRY, inputTokens: SLICE_TELEMETRY, outputTokens: SLICE_TELEMETRY,
  metricPhase: SLICE_TELEMETRY, metricPhaseStartedAt: SLICE_TELEMETRY, cacheHitRate: SLICE_TELEMETRY,
  cacheReadTokens: SLICE_TELEMETRY, cacheWriteTokens: SLICE_TELEMETRY, contextTokens: SLICE_TELEMETRY | SLICE_COMPOSER,
  contextMax: SLICE_TELEMETRY | SLICE_COMPOSER, costUsd: SLICE_TELEMETRY, costBasis: SLICE_TELEMETRY,
  sessions: SLICE_SIDEBAR, live: SLICE_SIDEBAR, fleet: SLICE_SIDEBAR | SLICE_TRANSCRIPT, snippets: SLICE_SIDEBAR,
  backgroundJobs: SLICE_SIDEBAR, workspaceDirectories: SLICE_SIDEBAR, contexts: SLICE_SIDEBAR,
  swarm: SLICE_SWARM, swarmMessages: SLICE_SWARM, swarmInspect: SLICE_SWARM, swarmInspectTarget: SLICE_SWARM,
  swarmLoading: SLICE_SWARM, swarmError: SLICE_SWARM, swarmOpen: SLICE_SWARM | SLICE_OVERLAY, swarmOpenRevision: SLICE_SWARM | SLICE_OVERLAY,
  sideQuestionTurns: SLICE_SIDE_Q, sideQuestionStreaming: SLICE_SIDE_Q, sideQuestionError: SLICE_SIDE_Q,
  sideQuestionOpen: SLICE_SIDE_Q | SLICE_OVERLAY, sideQuestionModel: SLICE_SIDE_Q,
  settingsOpen: SLICE_OVERLAY, settingsTab: SLICE_OVERLAY, paletteOpen: SLICE_OVERLAY, pickerOpen: SLICE_OVERLAY | SLICE_COMPOSER,
  modelMenuOpen: SLICE_OVERLAY | SLICE_COMPOSER, delegationMenuOpen: SLICE_OVERLAY | SLICE_COMPOSER,
  contextMenuOpen: SLICE_OVERLAY | SLICE_COMPOSER, reasoningPickerOpen: SLICE_OVERLAY | SLICE_COMPOSER,
  wsMenuOpen: SLICE_OVERLAY | SLICE_SIDEBAR, sessionMenu: SLICE_OVERLAY | SLICE_SIDEBAR, taskModalOpen: SLICE_OVERLAY,
  searchOpen: SLICE_OVERLAY, learningOpen: SLICE_OVERLAY,
  connection: SLICE_CONNECTION | SLICE_COMPOSER, noWorkspace: SLICE_CONNECTION, daemonWarning: SLICE_CONNECTION,
  personalizationSupported: SLICE_CONNECTION | SLICE_COMPOSER, voiceChatSupported: SLICE_CONNECTION | SLICE_COMPOSER,
  factory: SLICE_COMPOSER | SLICE_TRANSCRIPT | SLICE_SIDEBAR, factoryHints: SLICE_SIDEBAR, factoryNames: SLICE_SIDEBAR, factoryBoard: SLICE_TRANSCRIPT,
  networkRetrying: SLICE_CONNECTION | SLICE_TRANSCRIPT | SLICE_COMPOSER, retryProgress: SLICE_TRANSCRIPT | SLICE_COMPOSER,
  error: SLICE_CONNECTION | SLICE_TRANSCRIPT,
  waitingInteractions: SLICE_COMPOSER, approval: SLICE_COMPOSER | SLICE_TRANSCRIPT, question: SLICE_COMPOSER | SLICE_TRANSCRIPT, interactionHidden: SLICE_COMPOSER | SLICE_TRANSCRIPT,
  queue: SLICE_TRANSCRIPT, planMode: SLICE_COMPOSER, stopArmed: SLICE_COMPOSER, model: SLICE_COMPOSER | SLICE_TELEMETRY,
  permissionMode: SLICE_COMPOSER, delegationMode: SLICE_COMPOSER, reasoningEffort: SLICE_COMPOSER,
  harnessMode: SLICE_COMPOSER, harnessModePending: SLICE_COMPOSER, harnessModeError: SLICE_COMPOSER,
  changes: SLICE_TRANSCRIPT | SLICE_SIDEBAR, changesKept: SLICE_TRANSCRIPT | SLICE_SIDEBAR,
  todos: SLICE_COMPOSER | SLICE_TRANSCRIPT, plan: SLICE_TRANSCRIPT,
}

function channelsForPatch(merge: Record<string, unknown>): number {
  let mask = 0
  for (const key in merge) {
    mask |= FIELD_CHANNEL[key] ?? SLICE_ALL
    if (mask === SLICE_ALL) return SLICE_ALL
  }
  return mask
}
const SNIPPET_CAP = 64
const SNIPPET_MAP_CAP = 128
const MAX_DIFF_LINES_PER_FILE = 1_200
const MAX_AGENT_TEXT_CHARS = 256_000
const BACKGROUND_STREAM_FRAME_MS = 250
const SWARM_INSPECT_THROTTLE_MS = 750
const HEARTBEAT_MS = 5_000
/** Remote SSH views refresh session lists less frequently on idle heartbeats (live events still update instantly). */
const REMOTE_HEARTBEAT_LIST_REFRESH_MS = 15_000
/** Reuse cached external ACP agent list across same-daemon chat switches for this window. */
const ACP_AGENTS_CACHE_MS = 60_000
/** A visible but unfocused window refreshes its session lists this often. */
const UNFOCUSED_LIST_REFRESH_MS = 60_000
/** How long a first Escape over a running turn waits for the second that stops it. */
export const STOP_CONFIRM_MS = 2_000


const SUMMARY_KEYS = ['model', 'text', 'think', 'title', 'body', 'message', 'error', 'name', 'status', 'plan_mode', 'context_tokens', 'duration_ms', 'tool_name', 'action']

/** Compact one-line summary of an event for the Log tab. */
function summarize(type: string, payload: Readonly<Record<string, unknown>>): string {
  if (type === 'status_update' && payload.kind === 'network_retry') {
    const retry = retryProgressFrom(payload, 0)
    return retry ? retryProgressLabel(retry) : LEGACY_RETRY_LABEL
  }
  if (type === 'text_part') {
    const t = payload.text
    return typeof t === 'string' && t ? (t.length > 120 ? `text=${t.slice(0, 120)}` : `text=${t}`) : '{}'
  }
  if (type === 'think_part') {
    const t = payload.think ?? payload.text
    return typeof t === 'string' && t ? (t.length > 120 ? `think=${t.slice(0, 120)}` : `think=${t}`) : '{}'
  }
  let out = ''
  for (let i = 0; i < SUMMARY_KEYS.length; i += 1) {
    const key = SUMMARY_KEYS[i]!
    const value = payload[key]
    if (typeof value === 'string' && value) out += (out ? ' ' : '') + `${key}=${value.length > 120 ? value.slice(0, 120) : value}`
    else if (typeof value === 'number' || typeof value === 'boolean') out += (out ? ' ' : '') + `${key}=${String(value)}`
  }
  return out || '{}'
}

interface RawLogEntry { readonly id: number; readonly turn: number; readonly type: string; readonly summary: string | null; readonly rawText?: string }
const EMPTY_LOG: readonly LogEntry[] = []

export class Store {
  private listeners = new Set<() => void>()
  private channelListeners = new Set<{ readonly mask: number; readonly fn: () => void }>()
  private logChannelSubscribers = 0
  private dirtyChannels = 0
  private batchDepth = 0
  private metricPhaseValue: 'llm' | 'tool' | null = null
  private lastRelayRefreshAt = 0
  private baseFrame: Record<string, unknown>
  private frame: Snapshot
  private builder = new BlockBuilder()
  private tick: NodeJS.Timeout | null = null
  private heartbeat: NodeJS.Timeout | null = null
  private updatingRuntime = false
  private terminalsLoadVersion = 0
  private channelsLoadVersion = 0
  private learningLoadVersion = 0
  private learningReviewToken: object | null = null
  /** In-flight agent-family tool calls; the fleet poll lives while any do. */
  private readonly pendingAgentCalls = new Set<string>()
  private fleetPoll: NodeJS.Timeout | null = null
  /** The turn's agents-card members by local key — merged into the builder. */
  private readonly agentMembers = new Map<string, AgentMember>()
  /** Titles the current card shows, for fleet-snapshot status matching. */
  private started = false
  private sessionKey = `desktop-${Math.random().toString(36).slice(2, 10)}`
  private voicePinned = false
  // Reinitializing this socket for another thread revokes its Factory grant.
  private get factoryPinned(): boolean {
    const state = this.frame.factory
    return !!state?.busy || factoryThreadStatus(state?.run) === 'working'
  }
  private voiceMirror = false
  setVoiceMirror(active: boolean): void { this.voiceMirror = active }

  /** Keep this renderer and its event connection attached to the original
   * session. Other chats use the same navigation path as a running turn. */
  pinVoiceChat(): () => void {
    if (this.frame.factory?.selected) throw new Error('Start a Harness thread to use live voice.')
    if (this.voicePinned || this.openingSession || this.openingFreshTask) throw new Error('Wait for the chat to open before starting live voice.')
    this.voicePinned = true
    return () => { this.voicePinned = false }
  }
  private historyBefore: string | null = null
  private historyGeneration = 0
  private historySeen = new Set<string>()
  private legacyHistory: Block[] = []
  private historyActions: HistoryPage['actions'] = []
  private historyBlockIds = new Map<string, number>()
  private unsubEvents: (() => void) | null = null

  // ── workspace folds (not part of the transcript) ──
  private queue: QueueItem[] = []
  private changes = new Map<string, DiffFile>()
  /** Edit totals when the current turn began — a checkpoint marks only this turn's change. */
  private turnStartTotals = { adds: 0, dels: 0 }
  private logBuf: Array<RawLogEntry | undefined> = new Array(LOG_CAP)
  private logHead = 0
  private logCount = 0
  private logView: readonly LogEntry[] = EMPTY_LOG
  private logDirty = false
  private pendingPatch: Record<string, unknown> | null = null
  private frameDirty = false
  private lastSwarmInspectAt = 0
  private swarmInspectTimer: ReturnType<typeof setTimeout> | null = null
  private planState: PlanState | null = null
  private failure: FailedTurn | null = null
  private turnCount = 0
  private seq = 1
  private turnError: string | null = null
  private agentText = ''
  private lastUser = ''
  private preparingSubmissions = new Map<string, object>()
  private optimisticSubmissions = new Map<string, { text: string; id: number; acknowledged: boolean }>()
  /** `images` are the data URLs shown with the message, whichever path shows it first. */
  private pendingSteers = new Map<string, { session: string; text: string; images: readonly string[]; shown: boolean; echoed: boolean; applied: boolean; rpcSettled: boolean; turnEnded?: boolean; blockId?: number }>()
  private slashResult: { sessionKey: string; text: string } | null = null
  private snippets: Record<string, string> = {}
  private enriching = new Set<string>()
  private snippetRetryAt = new Map<string, number>()
  /** Latest session-search request; stale responses must not win. */
  private searchSeq = 0
  private swarmLoadVersion = 0
  private acpLoadVersion = 0
  private lastAcpAgentsLoadedAt = 0
  private lastAcpConnect: {
    readonly additionalDirectories?: readonly string[]
    readonly agent?: string
    readonly agentId: string
    readonly custom?: { readonly command: string; readonly args?: readonly string[] }
    readonly modeId?: string
    readonly resumeSessionId?: string
    readonly sandbox?: boolean
  } | null = null
  private foldedToolIds = new Set<string>()
  private pendingChangeDeltas = new Map<string, Array<{
    readonly path: string
    readonly previous: DiffFile | undefined
  }>>()
  private ttftTotalMs = 0
  private ttftSamples = 0
  private activeMetricTools = new Set<string>()

  constructor() {
    this.baseFrame = {
      swarm: null, swarmMessages: [], swarmInspect: null, swarmInspectTarget: '', swarmLoading: false, swarmError: null, swarmOpen: false, swarmOpenRevision: 0,
      sideQuestionModel: readSideQuestionModel(),
      acpAgents: [], acpBinding: null, savedAcpBinding: null, acpConnecting: false, acpError: null, acpAuthRequired: false, acpAuthMethods: [],
      connection: 'connecting', noWorkspace: false, cwd: '', model: '', currentAgentPreset: 'default', agentPresets: [], agentPresetsError: null,
      channels: [], channelsAvailable: false, channelsConfigured: false, terminals: [], terminalsLoading: false, terminalsError: null,
      searchOpen: false, searchResults: [], searchStats: null, searchSearching: false, searchError: null,
      branch: '', daemonWarning: null, costUsd: null, costBasis: null, mcpStatus: {}, models: [], contextTokens: null, contextMax: null,
      ttftMs: null, tokensPerSecond: null, llmDurationMs: 0, llmSteps: 0, toolDurationMs: 0, toolSteps: 0, inputTokens: 0, outputTokens: 0,
      metricPhase: null, metricPhaseStartedAt: null, cacheHitRate: null, cacheReadTokens: null, cacheWriteTokens: null,
      sessions: [], live: [], fleet: [], skillSuggestions: [], creatorTrace: [], backgroundJobs: [],
      currentId: '', sessionOpenRevision: 0, currentTitle: '', sessionKey: '', goal: '',
      approval: null, question: null, waitingInteractions: [], interactionHidden: false, planMode: false, turnActive: false, networkRetrying: false, retryProgress: null, liveFocus: null,
      turnFailed: false, turnSeconds: 0, turnStartedAt: null, blocks: [], error: null, tab: 'activity', turnCount: 0,
      queue: [], changes: [], changesKept: false, plan: null, todos: null, log: EMPTY_LOG, failed: null, stopArmed: false,
      settingsOpen: false, settingsTab: 'general', paletteOpen: false, pickerOpen: false, modelMenuOpen: false,
      delegationMode: 'auto', delegationMenuOpen: false, appUpdate: null, providerRelay: null,
      harnessMode: null, harnessModePending: false, harnessModeError: null,
      contextMenuOpen: false, contextBreakdown: null, contextBreakdownLoading: false,
      reasoningPickerOpen: false, reasoningEffort: '', reasoningLevels: [], reasoningDefault: '', reasoningNote: '', reasoningLoading: false,
      wsMenuOpen: false, workspaceBusy: false, workspaceError: null, sessionMenu: null, streamThinking: readStreamThinking(), taskModalOpen: false,
      providers: [], providerError: '', navigating: null, providersLoading: false, modelsLoading: false, modelsError: null,
      providerSwitching: null, providerSwitchError: null, runMode: null, runModeError: '', runModeSaving: false,
      localSetup: { status: null, job: null, error: '', loading: false },
      providerModels: {}, providerModelLoading: [], providerModelWarnings: {}, providerTypes: [], commands: [],
      permissionMode: '', permissionUpdating: false, permissionError: null, snippets: {},
    }
    this.frame = this.frozen(this.baseFrame)
  }

  subscribe = (listener: () => void): (() => void) => { this.listeners.add(listener); return () => this.listeners.delete(listener) }
  subscribeChannels = (mask: number, listener: () => void): (() => void) => {
    const entry = { mask, fn: listener }, wantsLog = (mask & SLICE_LOG) !== 0 && (mask & SLICE_TRANSCRIPT) === 0
    this.channelListeners.add(entry)
    if (wantsLog) this.logChannelSubscribers += 1
    return () => { if (this.channelListeners.delete(entry) && wantsLog) this.logChannelSubscribers -= 1 }
  }
  subscribeSlice = <T>(selector: (snap: Snapshot) => T, listener: () => void, mask = SLICE_ALL, eq: (a: T, b: T) => boolean = Object.is): (() => void) => {
    let prev = selector(this.getSnapshot())
    return this.subscribeChannels(mask, () => { const next = selector(this.getSnapshot()); if (!eq(prev, next)) { prev = next; listener() } })
  }
  getSnapshot = (): Snapshot => (this.frameDirty ? this.materializeFrame() : this.frame)
  private peek<K extends keyof Snapshot>(key: K): Snapshot[K] { return this.pendingPatch && key in this.pendingPatch ? this.pendingPatch[key] as Snapshot[K] : this.frame[key] }
  flush = (): void => { if (this.frameDirty) this.materializeFrame(); this.emit(true) }

  // ── Actions ──────────────────────────────────────────────────────────

  openLearning(proposalId = ''): void { this.patch({ learningOpen: true, learningProposalId: proposalId, learningOpenRevision: (this.frame.learningOpenRevision ?? 0) + 1 }) }
  closeLearning(): void { this.patch({ learningOpen: false }) }

  openSwarmBoard(inspectMember?: string): void {
    const cleanMember = inspectMember?.trim() ?? ''
    this.patch({ swarmOpen: true, swarmOpenRevision: (this.frame.swarmOpenRevision ?? 0) + 1, ...(cleanMember ? { swarmInspectTarget: cleanMember } : {}) })
    if (this.frame.connection === 'online') { void this.refreshSwarm(); if (cleanMember) void this.inspectSwarmMember(cleanMember) }
  }
  closeSwarmBoard(): void { if (this.frame.swarmOpen || this.frame.swarmInspectTarget) this.patch({ swarmOpen: false, swarmInspectTarget: '' }) }

  async openSwarmConversation(conversationId: string): Promise<boolean> {
    const needle = conversationId.trim().toLowerCase()
    const find = () => this.frame.swarm?.members.find(m => m.conversation_id?.trim().toLowerCase() === needle || m.name.trim().toLowerCase() === needle)
    let matched = needle ? find() : undefined
    if (!matched && needle && this.frame.connection === 'online') { await this.refreshSwarm({ silent: true }); matched = find() }
    this.openSwarmBoard(matched?.name)
    return Boolean(matched)
  }

  openSideQuestion(): void { this.patch({ sideQuestionOpen: true, sideQuestionOpenRevision: (this.frame.sideQuestionOpenRevision ?? 0) + 1 }) }
  closeSideQuestion(): void { if (this.frame.sideQuestionOpen) this.patch({ sideQuestionOpen: false }) }
  toggleSideQuestion(): void { if (this.frame.sideQuestionOpen) this.closeSideQuestion(); else this.openSideQuestion() }
  clearSideQuestion(): void { this.patch({ sideQuestionTurns: [], sideQuestionStreaming: false, sideQuestionError: null }) }
  setSideQuestionModel(model: string): void { const clean = model.trim(); writeSideQuestionModel(clean); this.patch({ sideQuestionModel: clean }) }

  async askSideQuestion(question: string, model?: string): Promise<boolean> {
    const clean = question.trim()
    this.openSideQuestion()
    if (!clean) return true
    const { isCurrent } = this.captureSessionRequest()
    const priorTurns = this.frame.sideQuestionTurns ?? []
    const history = priorTurns.filter(t => t.status === 'done' && t.answer.trim().length > 0).flatMap(t => [{ role: 'user' as const, content: t.question }, { role: 'assistant' as const, content: t.answer }])
    const activeAcp = this.isExternalAcpConnected() ? this.frame.acpBinding! : null
    const savedSideModel = (this.frame.sideQuestionModel ?? '').trim()
    const savedMatchesAcp = !activeAcp || !savedSideModel || savedSideModel === activeAcp.current_model || Boolean(activeAcp.models?.some(e => e.id === savedSideModel))
    const requestedModel = (model !== undefined ? model : savedMatchesAcp ? savedSideModel : '').trim()
    const requestId = crypto.randomUUID()
    const optimistic: SideQuestionTurn = { requestId, startedAt: Date.now(), question: clean, answer: '', model: requestedModel || activeAcp?.current_model || this.frame.model, status: 'streaming' }
    this.patch({ sideQuestionTurns: [...priorTurns, optimistic], sideQuestionStreaming: true, sideQuestionError: null })
    const settleTurn = (status: 'done' | 'error', opts: { answer?: string; model?: string; error?: string }) => {
      const updated = (this.frame.sideQuestionTurns ?? []).map(t => {
        if (t.requestId !== requestId) return t
        const tools = settleSideQuestionTools(t.tools, status)
        return { ...t, ...(status === 'done' ? { answer: opts.answer || t.answer } : opts.answer ? { answer: opts.answer } : {}), ...(opts.model ? { model: opts.model } : {}), ...(tools ? { tools } : {}), status, ...(opts.error ? { error: opts.error } : {}) }
      })
      this.patch({ sideQuestionTurns: updated, sideQuestionStreaming: updated.some(t => t.status === 'streaming'), sideQuestionError: opts.error ?? null })
    }
    try {
      const result = await this.bridge.call('session.side_question', this.swarmParams({ request_id: requestId, question: clean, ...(requestedModel ? { model: requestedModel } : {}), ...(history.length > 0 ? { history } : {}) }))
      if (!isCurrent()) return result.ok !== false
      const answer = str(result.answer), resolvedModel = str(result.model)
      if (result.ok === false) { settleTurn('error', { ...(answer ? { answer } : {}), ...(resolvedModel ? { model: resolvedModel } : {}), error: str(result.error) || 'Side question failed' }); return false }
      settleTurn('done', { ...(answer ? { answer } : {}), ...(resolvedModel ? { model: resolvedModel } : {}) })
      return true
    } catch (error) {
      if (isCurrent()) settleTurn('error', { error: desktopError(error) })
      return false
    }
  }

  clearAcpError(): void { if (this.frame.acpError || this.frame.acpAuthRequired || (this.frame.acpAuthMethods?.length ?? 0) > 0) this.patch({ acpError: null, acpAuthRequired: false, acpAuthMethods: [] }) }
  dismissSavedAcpBinding(): void { if (this.frame.savedAcpBinding) this.patch({ savedAcpBinding: null }) }
  hasRetryableAcpTarget(): boolean { return Boolean(this.lastAcpConnect || this.frame.savedAcpBinding || (this.frame.acpBinding && this.frame.acpBinding.transport !== 'native')) }

  async refreshAcpAgents(options: { readonly silent?: boolean; readonly preserveBinding?: boolean; readonly includeModels?: boolean } = {}): Promise<void> {
    const { isCurrent } = this.captureSessionRequest(), version = ++this.acpLoadVersion
    const current = (): boolean => isCurrent() && version === this.acpLoadVersion
    try {
      const raw = await this.bridge.call('acp.agents', this.swarmParams(options.includeModels ? { include_models: true } : {}))
      if (!current()) return
      const err = rpcErr(raw, 'acp.agents failed')
      if (err) { if (!options.silent) this.patch({ acpError: err }); return }
      const agents = parseAcpExternalAgents(raw.agents)
      this.lastAcpAgentsLoadedAt = Date.now()
      if (options.preserveBinding) { this.patch({ acpAgents: agents }); return }
      const active = parseAcpSessionBinding(raw.active)
      this.patch({ acpAgents: agents, acpBinding: active, ...(active?.connected ? { savedAcpBinding: null } : {}), acpError: null })
    } catch (error) {
      if (!current()) return
      const msg = desktopError(error)
      if (!options.silent && !/unknown method|not found/i.test(msg)) this.patch({ acpError: msg })
    }
  }

  async connectAcpAgent(agentId: string, custom?: { readonly command: string; readonly args?: readonly string[] }, options?: { readonly additionalDirectories?: readonly string[]; readonly agent?: string; readonly modeId?: string; readonly resumeSessionId?: string; readonly sandbox?: boolean }): Promise<boolean> {
    if (this.frame.factory?.selected) return false
    const cleanId = agentId.trim()
    if (!cleanId) return false
    if (cleanId === 'xerxes') return this.disconnectAcpAgent()
    const resumeSessionId = options?.resumeSessionId?.trim() || undefined
    const additionalDirectories = options?.additionalDirectories?.map(d => d.trim()).filter(Boolean)
    const sandbox = options?.sandbox, agentOverride = options?.agent !== undefined ? options.agent.trim() : undefined
    const savedMode = !options?.modeId && this.frame.savedAcpBinding?.agent_id === cleanId ? this.frame.savedAcpBinding.current_mode?.trim() || undefined : undefined
    const modeId = options?.modeId?.trim() || savedMode || (cleanId === 'antigravity' ? 'turbo' : undefined)
    this.lastAcpConnect = { agentId: cleanId, ...(custom ? { custom } : {}), ...(modeId ? { modeId } : {}), ...(resumeSessionId ? { resumeSessionId } : {}), ...(additionalDirectories !== undefined ? { additionalDirectories } : {}), ...(sandbox !== undefined ? { sandbox } : {}), ...(agentOverride !== undefined ? { agent: agentOverride } : {}) }
    const { isCurrent } = this.captureSessionRequest()
    this.acpLoadVersion += 1
    this.patch({ acpConnecting: true, acpError: null, acpAuthRequired: false, acpAuthMethods: [] })
    const isAutoInstallableBuiltIn = !custom && isCompanionAgent(cleanId)
    const cachedAgent = this.frame.acpAgents?.find(i => i.id === cleanId)
    let ensuredProviderClis = false
    const tryEnsureHostProviderClis = async (): Promise<void> => {
      if (ensuredProviderClis || !isAutoInstallableBuiltIn || !this.bridge.remote) return
      ensuredProviderClis = true
      await this.bridge.remote('provider-setup', {}).catch(() => undefined)
      await this.refreshAcpAgents({ silent: true, preserveBinding: true })
    }
    const callConnect = () => this.bridge.call('acp.connect', this.swarmParams({
      agent_id: cleanId, ...(this.frame.cwd ? { cwd: this.frame.cwd } : {}), ...(custom?.command?.trim() ? { command: custom.command.trim() } : {}),
      ...(custom?.args?.length ? { args: [...custom.args] } : {}), ...(modeId ? { mode_id: modeId } : {}), ...(resumeSessionId ? { resume_session_id: resumeSessionId } : {}),
      ...(additionalDirectories !== undefined ? { additional_directories: [...additionalDirectories] } : {}), ...(sandbox !== undefined ? { sandbox } : {}), ...(agentOverride !== undefined ? { agent: agentOverride } : {}),
    }))
    try {
      if (isAutoInstallableBuiltIn && cachedAgent && !cachedAgent.available) { await tryEnsureHostProviderClis(); if (!isCurrent()) return false }
      let result = await callConnect()
      if (!isCurrent()) return result.ok === true
      if ((result.ok === false || result.kind === 'error') && isAutoInstallableBuiltIn && !ensuredProviderClis && /not installed|unavailable on path|not found/i.test(str(result.error) || str(result.message))) {
        await tryEnsureHostProviderClis()
        if (!isCurrent()) return false
        result = await callConnect()
        if (!isCurrent()) return result.ok === true
      }
      const err = rpcErr(result, `Could not connect to ${cleanId}`)
      if (err && result.code === 'project-missing') {
        this.patch({ acpConnecting: false, acpError: null, cwdMissing: true })
        return false
      }
      if (err) {
        const hint = str(result.install_hint) || str(result.installHint)
        const redundantHint = Boolean(hint) && (err.includes(hint) || (/agy acp --login/i.test(err) && /agy acp --login/i.test(hint)))
        const authMethods = parseAcpAuthMethods(result.auth_methods ?? result.authMethods)
        this.patch({ acpConnecting: false, acpError: hint && !redundantHint ? `${err} — ${hint}` : err, acpAuthRequired: result.auth_required === true || result.authRequired === true || authMethods.length > 0, acpAuthMethods: authMethods })
        return false
      }
      const binding = parseAcpSessionBinding(result.binding)
      const updatedAgents = binding?.connected && cachedAgent && !cachedAgent.available && this.frame.acpAgents ? this.frame.acpAgents.map(i => (i.id === cleanId ? { ...i, available: true } : i)) : undefined
      this.acpLoadVersion += 1
      const ext = Boolean(binding?.connected && binding.transport !== 'native')
      this.patch({
        acpBinding: binding, ...(updatedAgents ? { acpAgents: updatedAgents } : {}), ...(binding?.connected ? { savedAcpBinding: null } : {}),
        acpConnecting: false, acpError: null, acpAuthRequired: false, acpAuthMethods: [], cwdMissing: false,
        ...(ext ? { providerRelay: null, modelMenuOpen: false, pickerOpen: false, reasoningPickerOpen: false, delegationMenuOpen: false, skillSuggestions: [], swarm: null, swarmMessages: [], swarmInspect: null, swarmInspectTarget: null } : {}),
      })
      if (ext) { void this.refreshSwarm({ silent: true }); this.refreshProviderRelay() }
      return true
    } catch (error) { if (isCurrent()) this.patch({ acpConnecting: false, acpError: desktopError(error) }); return false }
  }

  async reconnectSavedAcp(): Promise<boolean> {
    const saved = this.frame.savedAcpBinding
    if (!saved?.agent_id) return false
    const custom = !isCompanionAgent(saved.agent_id) && saved.command ? { command: saved.command } : undefined
    const opts = { ...(saved.external_session_id ? { resumeSessionId: saved.external_session_id } : {}), ...(saved.current_mode ? { modeId: saved.current_mode } : {}), ...(saved.additional_directories?.length ? { additionalDirectories: saved.additional_directories } : {}), ...(saved.sandbox ? { sandbox: true } : {}), ...(saved.agent_override ? { agent: saved.agent_override } : {}) }
    if (!await this.connectAcpAgent(saved.agent_id, custom, Object.keys(opts).length ? opts : undefined)) return false
    if (saved.current_model && this.frame.acpBinding?.current_model !== saved.current_model) await this.setAcpModel(saved.current_model)
    if (saved.thought_level && this.frame.acpBinding?.thought_level !== saved.thought_level) await this.setAcpThoughtLevel(saved.thought_level)
    return true
  }

  async retryAcpConnect(): Promise<boolean> {
    if (this.lastAcpConnect) {
      const { agentId, custom, modeId, resumeSessionId, additionalDirectories, sandbox, agent } = this.lastAcpConnect
      const saved = this.frame.savedAcpBinding?.agent_id === agentId ? this.frame.savedAcpBinding : undefined
      const effMode = saved?.current_mode || modeId, effResume = saved?.external_session_id || resumeSessionId
      const opts = { ...(effResume ? { resumeSessionId: effResume } : {}), ...(effMode ? { modeId: effMode } : {}), ...(additionalDirectories !== undefined ? { additionalDirectories } : {}), ...(sandbox !== undefined ? { sandbox } : {}), ...(agent !== undefined ? { agent } : {}) }
      return this.connectAcpAgent(agentId, custom, Object.keys(opts).length ? opts : undefined)
    }
    if (this.frame.savedAcpBinding) return this.reconnectSavedAcp()
    const active = this.frame.acpBinding
    if (active && active.transport !== 'native') {
      const opts = { ...(active.external_session_id ? { resumeSessionId: active.external_session_id } : {}), ...(active.current_mode ? { modeId: active.current_mode } : {}) }
      return this.connectAcpAgent(active.agent_id, undefined, Object.keys(opts).length ? opts : undefined)
    }
    const err = this.frame.acpError ?? ''
    if (/\b(antigravity|agy)\b/i.test(err)) return this.connectAcpAgent('antigravity')
    if (/\bclaude\b/i.test(err)) return this.connectAcpAgent('claude-code')
    return false
  }

  private async acpMutate(method: string, params: Record<string, unknown>, fallbackError: string, fallbackUpdate?: (prev: AcpSessionBinding) => AcpSessionBinding): Promise<boolean> {
    const { isCurrent } = this.captureSessionRequest()
    this.acpLoadVersion += 1
    this.patch({ acpError: null })
    try {
      const result = await this.bridge.call(method, this.swarmParams(params))
      if (!isCurrent()) return result.ok === true
      const err = rpcErr(result, fallbackError)
      if (err) { this.patch({ acpError: err }); return false }
      const parsed = parseAcpSessionBinding(result.binding)
      if (parsed) this.patch({ acpBinding: parsed, acpError: null })
      else if (this.frame.acpBinding && fallbackUpdate) this.patch({ acpBinding: fallbackUpdate(this.frame.acpBinding), acpError: null })
      return true
    } catch (error) { if (isCurrent()) this.patch({ acpError: desktopError(error) }); return false }
  }

  async setAcpConfigOption(configId: string, value: string | boolean): Promise<boolean> {
    const cleanId = configId.trim(), isBool = typeof value === 'boolean', cleanVal = isBool ? value : value.trim()
    if (!cleanId || (!isBool && !cleanVal)) return false
    return this.acpMutate('acp.set_config_option', { config_id: cleanId, value: cleanVal, ...(isBool ? { type: 'boolean' } : {}) }, `Could not update ${cleanId} to ${String(cleanVal)}`, prev => {
      const updatedConfigs = prev.config_options?.map(o => (o.id === cleanId ? { ...o, current_value: cleanVal } : o))
      const sv = typeof cleanVal === 'string' ? cleanVal : undefined
      const hasCat = (cat: string, defId: string) => sv !== undefined && (cleanId === defId || Boolean(prev.config_options?.some(o => o.id === cleanId && o.category === cat)))
      return {
        ...prev, ...(updatedConfigs ? { config_options: updatedConfigs } : {}),
        ...(hasCat('thought_level', prev.thought_level_config_id ?? 'thought_level') && sv !== undefined ? { thought_level: sv } : {}),
        ...(hasCat('model', prev.model_config_id ?? 'model') && sv !== undefined ? { current_model: sv, current_model_name: prev.models?.find(m => m.id === sv)?.name ?? sv } : {}),
        ...(hasCat('mode', prev.mode_config_id ?? 'mode') && sv !== undefined ? { current_mode: sv, current_mode_name: prev.modes?.find(m => m.id === sv)?.name ?? sv } : {}),
      }
    })
  }
  async setAcpThoughtLevel(level: string): Promise<boolean> { return this.setAcpConfigOption(this.frame.acpBinding?.thought_level_config_id || 'thought_level', level) }
  async setAcpModel(modelId: string): Promise<boolean> { const c = modelId.trim(); return c ? this.acpMutate('acp.set_model', { model_id: c }, `Could not switch external model to ${c}`, p => ({ ...p, current_model: c, current_model_name: p.models?.find(m => m.id === c)?.name ?? c })) : false }
  async setAcpMode(modeId: string): Promise<boolean> { const c = modeId.trim(); return c ? this.acpMutate('acp.set_mode', { mode_id: c }, `Could not switch external mode to ${c}`, p => ({ ...p, current_mode: c, current_mode_name: p.modes?.find(m => m.id === c)?.name ?? c })) : false }

  async disconnectAcpAgent(): Promise<boolean> {
    const { isCurrent } = this.captureSessionRequest()
    this.acpLoadVersion += 1
    this.patch({ acpConnecting: true, acpError: null, acpAuthRequired: false, acpAuthMethods: [] })
    try {
      const result = await this.bridge.call('acp.disconnect', this.swarmParams())
      if (!isCurrent()) return result.ok !== false
      const err = rpcErr(result, 'Could not disconnect external agent')
      if (err) { this.patch({ acpConnecting: false, acpError: err }); return false }
      this.acpLoadVersion += 1; this.lastAcpConnect = null
      this.patch({ acpBinding: null, savedAcpBinding: null, acpConnecting: false, acpError: null, acpAuthRequired: false, acpAuthMethods: [], approval: null, question: null, waitingInteractions: [], swarm: null, swarmMessages: [], swarmInspect: null, swarmInspectTarget: null })
      void this.refreshSwarm({ silent: true }); this.refreshProviderRelay()
      return true
    } catch (error) { if (isCurrent()) this.patch({ acpConnecting: false, acpError: desktopError(error) }); return false }
  }

  async acpSessions(options: { readonly cwd?: string; readonly cursor?: string; readonly agentId?: string } = {}): Promise<AcpSessionsResult> {
    try {
      const result = await this.bridge.call('acp.sessions', this.swarmParams({ ...(options.cwd?.trim() ? { cwd: options.cwd.trim() } : {}), ...(options.cursor?.trim() ? { cursor: options.cursor.trim() } : {}), ...(options.agentId?.trim() ? { agent_id: options.agentId.trim() } : {}) }))
      const err = rpcErr(result, 'Could not list external ACP sessions')
      if (err) return { ok: false, sessions: [], error: err }
      const sessions: AcpExternalSessionInfo[] = []
      for (const entry of Array.isArray(result.sessions) ? result.sessions : []) {
        const row = recOf(entry), session_id = row ? (str(row.session_id) || str(row.sessionId) || str(row.id)) : ''
        if (!row || !session_id) continue
        const cwd = str(row.cwd), title = str(row.title), updated_at = str(row.updated_at) || str(row.updatedAt)
        sessions.push({ session_id, ...(cwd ? { cwd } : {}), ...(title ? { title } : {}), ...(updated_at ? { updated_at } : {}) })
      }
      const next_cursor = str(result.next_cursor) || str(result.nextCursor)
      return { ok: true, sessions, ...(next_cursor ? { next_cursor } : {}) }
    } catch (error) { return { ok: false, sessions: [], error: desktopError(error) } }
  }

  async forkAcpSession(options: { readonly cwd?: string; readonly additionalDirectories?: readonly string[] } = {}): Promise<boolean> {
    return this.acpMutate('acp.fork', { ...(options.cwd?.trim() ? { cwd: options.cwd.trim() } : {}), ...(options.additionalDirectories?.length ? { additional_directories: [...options.additionalDirectories] } : {}) }, 'Could not fork ACP session')
  }

  async authenticateAcp(methodId: string, agentId?: string): Promise<AcpAuthenticateResult> {
    const cleanMethodId = methodId.trim()
    if (!cleanMethodId) return { ok: false, error: 'Authentication method ID is required' }
    const targetAgentId = agentId?.trim() || this.lastAcpConnect?.agentId || this.frame.acpBinding?.agent_id || this.frame.savedAcpBinding?.agent_id
    const { isCurrent } = this.captureSessionRequest()
    try {
      const result = await this.bridge.call('acp.authenticate', this.swarmParams({ method_id: cleanMethodId, ...(targetAgentId ? { agent_id: targetAgentId } : {}) }))
      const err = rpcErr(result, `Authentication failed for ${cleanMethodId}`)
      if (err) { if (isCurrent()) this.patch({ acpError: err }); return { ok: false, error: err } }
      if (result.mode !== 'terminal') { if (isCurrent()) this.patch({ acpError: null, acpAuthRequired: false, acpAuthMethods: [] }); return { ok: true, mode: 'agent' } }
      const command = str(result.command), args = strArr(result.args), env = strEnv(result.env), label = str(result.label)
      return { ok: true, mode: 'terminal', ...(command ? { command } : {}), ...(args?.length ? { args } : {}), ...(env ? { env } : {}), ...(label ? { label } : {}) }
    } catch (error) { const err = desktopError(error); if (isCurrent()) this.patch({ acpError: err }); return { ok: false, error: err } }
  }

  private async acpLoginCall(action: string, params: Record<string, unknown>, loginId = ''): Promise<AcpLoginStatus> {
    try { return parseAcpLoginStatus(await this.bridge.call('acp.login', this.swarmParams({ action, ...params }))) }
    catch (error) { return { ok: false, login_id: loginId, phase: 'error', needs_code: false, error: desktopError(error) } }
  }
  async startAcpLogin(agentId = 'antigravity'): Promise<AcpLoginStatus> { return this.acpLoginCall('start', { agent_id: agentId, ...(this.frame.cwd ? { cwd: this.frame.cwd } : {}) }) }
  async pollAcpLogin(loginId: string): Promise<AcpLoginStatus> { const id = loginId.trim(); return id ? this.acpLoginCall('status', { login_id: id }, id) : { ok: false, login_id: '', phase: 'error', needs_code: false, error: 'Missing login session id' } }
  async submitAcpLoginCode(loginId: string, code: string): Promise<AcpLoginStatus> { const id = loginId.trim(); return id ? this.acpLoginCall('submit', { login_id: id, code }, id) : { ok: false, login_id: '', phase: 'error', needs_code: false, error: 'Missing login session id' } }
  async cancelAcpLogin(loginId: string): Promise<void> { const id = loginId.trim(); if (id) await this.bridge.call('acp.login', this.swarmParams({ action: 'cancel', login_id: id })).catch(() => undefined) }

  async loadAcpCatalog(options: { readonly silent?: boolean } = {}): Promise<AcpCatalogResult | null> {
    const fb = this.frame.acpBinding
    const fallback = (): AcpCatalogResult | null => {
      if (!fb?.connected || fb.transport === 'native') return null
      const r = resolveExternalAcpCatalog(fb)
      return { ok: true, connected: true, binding: fb, commands: r.commands, skills: r.skills, ...(fb.capabilities ? { capabilities: fb.capabilities } : {}), config_options: fb.config_options ?? [] }
    }
    const { isCurrent } = this.captureSessionRequest()
    try {
      const raw = await this.bridge.call('acp.catalog', this.swarmParams())
      if (!isCurrent()) return null
      const err = rpcErr(raw, 'acp.catalog failed')
      if (err) { if (!options.silent && !/unknown method|not found/i.test(err)) this.patch({ acpError: err }); return fallback() }
      const parsed = parseAcpCatalogResult(raw, this.frame.acpBinding ?? null)
      if (!parsed) return fallback()
      if (parsed.connected && parsed.binding && parsed.binding.transport !== 'native') this.patch({ acpBinding: parsed.binding })
      return parsed
    } catch (error) {
      if (!isCurrent()) return null
      const msg = desktopError(error)
      if (!options.silent && !/unknown method|not found/i.test(msg)) this.patch({ acpError: msg })
      return fallback()
    }
  }

  private applyBtwEvent(payload: Readonly<Record<string, unknown>>): void {
    const folded = applyBtwEventPayload(this.peek('sideQuestionTurns') ?? [], payload)
    if (!folded) return
    const update = { sideQuestionTurns: folded.turns, sideQuestionStreaming: folded.streaming, sideQuestionError: folded.error }
    const kind = str(payload.kind)
    if (folded.streaming && !folded.error && (kind === 'delta' || kind === 'text' || kind === 'think' || kind === 'thinking' || kind === 'text_part' || kind === 'think_part')) this.patchSoft(update)
    else this.patch(update)
  }

  private swarmParams(extra: Record<string, unknown> = {}): Record<string, unknown> {
    const currentId = this.peek('currentId')
    return { ...(this.sessionKey ? { session_key: this.sessionKey } : {}), ...(currentId ? { session_id: currentId } : {}), ...extra }
  }

  async refreshSwarm(options: { channel?: string; silent?: boolean } = {}): Promise<void> {
    const { isCurrent } = this.captureSessionRequest(), version = ++this.swarmLoadVersion
    const current = (): boolean => isCurrent() && version === this.swarmLoadVersion
    if (!options.silent) this.patch({ swarmLoading: true, swarmError: null })
    try {
      const rawStatus = await this.bridge.call('swarm.status', this.swarmParams())
      if (!current()) return
      const err = rpcErr(rawStatus, 'swarm.status failed')
      if (err) { if (options.silent && /unknown method/i.test(err)) return; throw new Error(err) }
      const status = parseSwarmStatus(rawStatus)
      if (!status) { if (!options.silent) this.patch({ swarmLoading: false }); return }
      let messages = this.frame.swarmMessages ?? []
      if (status.active || status.head > 0 || !options.silent) {
        const rawBoard = await this.bridge.call('swarm.board', this.swarmParams({ limit: 200, ...(options.channel && options.channel !== '*' ? { channel: options.channel } : {}) }))
        if (!current()) return
        const bErr = rpcErr(rawBoard, 'swarm.board failed')
        if (bErr) { if (!options.silent || !/unknown method/i.test(bErr)) throw new Error(bErr) }
        else { const board = parseSwarmBoard(rawBoard); if (board) messages = mergeSwarmMessages(messages, board.messages) }
      }
      if (current()) this.patch({ swarm: status, swarmMessages: messages, swarmLoading: false, swarmError: null })
    } catch (error) {
      if (!current()) return
      const msg = desktopError(error)
      if (!options.silent || !/unknown method/i.test(msg)) this.patch({ swarmLoading: false, swarmError: msg })
    }
  }

  private async swarmAction(method: string, params: Record<string, unknown>, fallbackErr: string, opts: { refresh?: boolean; failHard?: boolean } = {}): Promise<Record<string, unknown> | null> {
    const { isCurrent } = this.captureSessionRequest()
    this.patch({ swarmError: null })
    try {
      const result = await this.bridge.call(method, this.swarmParams(params))
      const err = rpcErr(result, fallbackErr)
      if (err) throw new Error(err)
      if (isCurrent() && opts.refresh) await this.refreshSwarm({ silent: true })
      return isCurrent() ? result : null
    } catch (error) {
      if (isCurrent()) { if (opts.failHard) this.fail(error); else this.patch({ swarmError: desktopError(error) }) }
      return null
    }
  }

  async postToSwarm(input: { readonly text: string; readonly channel?: string; readonly asFeedback?: boolean }): Promise<boolean> {
    const clean = input.text.trim()
    if (!clean) return false
    const result = await this.swarmAction('swarm.post', { text: clean, channel: input.channel && input.channel !== '*' ? input.channel : 'main', ...(input.asFeedback ? { as_feedback: true } : {}) }, 'Could not post to Immortals Board')
    if (!result) return false
    const echoed = parseSwarmMessage(result.message)
    if (echoed) this.patch({ swarmMessages: mergeSwarmMessages(this.frame.swarmMessages ?? [], [echoed]), ...(this.frame.swarm ? { swarm: { ...this.frame.swarm, head: Math.max(this.frame.swarm.head, echoed.seq) } } : {}) })
    void this.refreshSwarm({ silent: true })
    return true
  }
  async killSwarmMember(name: string): Promise<boolean> { const c = name.trim(); return c ? (await this.swarmAction('swarm.kill', { name: c }, `Could not stop ${c}`, { refresh: true })) !== null : false }
  async switchSwarmMemberModel(name: string, model?: string): Promise<boolean> { const c = name.trim(), m = model?.trim(); return c ? (await this.swarmAction('swarm.model', { name: c, ...(m ? { model: m } : {}) }, `Could not switch model for ${c}`, { refresh: true })) !== null : false }
  async activateSwarm(enabled = true): Promise<boolean> { return (await this.swarmAction('swarm.activate', { enabled }, 'Could not activate Immortals mode', { failHard: true })) !== null }

  async inspectSwarmMember(name: string, limit = 60): Promise<SwarmMemberInspectResult | null> {
    const clean = name.trim()
    if (!clean) { this.patch({ swarmInspect: null }); return null }
    const { isCurrent } = this.captureSessionRequest()
    try {
      const result = await this.bridge.call('swarm.inspect', this.swarmParams({ name: clean, limit }))
      const err = rpcErr(result, `Could not inspect @${clean}`)
      if (err) throw new Error(err)
      const parsed = parseSwarmMemberInspect(result)
      if (isCurrent() && parsed) this.patch({ swarmInspect: parsed })
      return parsed
    } catch (error) {
      if (isCurrent() && !/unknown method/i.test(desktopError(error))) this.patch({ swarmError: desktopError(error) })
      return null
    }
  }
  closeSwarmInspect(): void { if (this.frame.swarmInspect || this.frame.swarmInspectTarget) this.patch({ swarmInspect: null, swarmInspectTarget: '' }) }

  private scheduleSwarmInspectRefresh(memberName: string): void {
    const now = Date.now(), wait = SWARM_INSPECT_THROTTLE_MS - (now - this.lastSwarmInspectAt)
    if (wait <= 0) { this.lastSwarmInspectAt = now; void this.inspectSwarmMember(memberName); return }
    if (this.swarmInspectTimer) return
    this.swarmInspectTimer = setTimeout(() => {
      this.swarmInspectTimer = null
      if (this.getSnapshot().swarmInspect?.member.name === memberName) { this.lastSwarmInspectAt = Date.now(); void this.inspectSwarmMember(memberName) }
    }, wait)
  }

  private applySwarmEvent(payload: Readonly<Record<string, unknown>>): void {
    const parsed = parseSwarmEvent(payload)
    if (!parsed) return
    const curSwarm = this.peek('swarm'), curMessages = this.peek('swarmMessages') ?? [], openInspect = this.peek('swarmInspect')
    const isActivityTick = parsed.kind === 'member_activity'
    const nextStatus = parsed.status ?? (curSwarm ? applySwarmStatusDelta(curSwarm, parsed) : undefined)
    const statusChanged = nextStatus !== undefined && nextStatus !== curSwarm
    const nextMessages = parsed.message ? mergeSwarmMessages(curMessages, [parsed.message]) : undefined
    const targetName = parsed.member?.name ?? parsed.member_name
    const updatedInspectMember = openInspect ? (parsed.member?.name === openInspect.member.name ? parsed.member : nextStatus?.members.find(m => m.name === openInspect.member.name)) : undefined
    const inspectMemberChanged = Boolean(updatedInspectMember && updatedInspectMember !== openInspect?.member)
    const inspectActivityApplies = Boolean(openInspect && parsed.activity && (!targetName || targetName === openInspect.member.name))
    const nextInspect = openInspect && (inspectMemberChanged || inspectActivityApplies) ? { ...openInspect, ...(updatedInspectMember ? { member: updatedInspectMember } : {}), ...(inspectActivityApplies && parsed.activity ? { activity: parsed.activity } : {}) } : undefined
    if (statusChanged || nextMessages !== undefined || nextInspect !== undefined) {
      const update = { ...(statusChanged && nextStatus !== undefined ? { swarm: nextStatus } : {}), ...(nextMessages !== undefined ? { swarmMessages: nextMessages } : {}), ...(nextInspect !== undefined ? { swarmInspect: nextInspect } : {}) }
      if (isActivityTick && nextMessages === undefined) this.patchSoft(update); else this.patch(update)
    }
    if (openInspect && (isActivityTick || parsed.kind === 'member_updated') && (!targetName || targetName === openInspect.member.name)) {
      if (isActivityTick) this.scheduleSwarmInspectRefresh(openInspect.member.name); else void this.inspectSwarmMember(openInspect.member.name)
    }
    if (!parsed.status && !parsed.message && !parsed.member && !(isActivityTick && curSwarm)) void this.refreshSwarm({ silent: true })
  }

  async refreshLearning(): Promise<void> {
    const key = this.sessionKey, revision = this.peek('sessionOpenRevision'), version = ++this.learningLoadVersion
    const current = () => key === this.sessionKey && revision === this.peek('sessionOpenRevision') && version === this.learningLoadVersion
    this.patch({ learningLoading: true, learningError: '' })
    try {
      const result = readLearningList(await this.bridge.call('learning.list', { session_key: key }))
      if (current()) this.patch({ learning: result, learningCounts: result.counts })
    } catch (error) { if (current()) this.patch({ learningError: desktopError(error) }) }
    finally { if (current()) this.patch({ learningLoading: false }) }
  }

  private async workflowRequest(name: string, options: string): Promise<Record<string, unknown>> {
    if (!validWorkflowName(name)) throw new Error('Use a lowercase skill name with single hyphens between words.')
    if (this.frame.turnActive || this.frame.connection !== 'online' || !this.frame.personalizationSupported || this.frame.storageScope?.startsWith('ssh:')
      || this.isExternalAcpConnected() || (this.frame.savedAcpBinding && this.frame.savedAcpBinding.transport !== 'native')) throw new Error('Finish a task in a private local Desktop chat first.')
    const { sessionKey, isCurrent } = this.captureSessionRequest()
    const result = await this.bridge.call('slash', { session_key: sessionKey, command: `/xerxes learn ${name} ${options}` })
    if (!isCurrent()) throw new Error('The active chat changed. Reopen the task to continue.')
    if (result.ok !== true) throw new Error(text(result.error) || 'The runtime could not learn this task.')
    return result
  }

  async previewWorkflow(name: string): Promise<WorkflowDraft> {
    const result = await this.workflowRequest(name, '--preview')
    if (!validWorkflowDraft(result)) throw new Error('Invalid workflow preview. Refresh and retry.')
    return { source: result.source, steps: result.steps }
  }

  async proposeWorkflow(name: string, draft: WorkflowDraft, modes: string): Promise<void> {
    if (!validWorkflowDraft(draft)) throw new Error('Preview the task again.')
    workflowProposal(name, draft.steps, modes)
    const result = await this.workflowRequest(name, `--source ${draft.source} --modes ${modes}`)
    const record = recOf(result.proposal)
    if (record?.status !== 'pending' || record.trigger !== 'user_workflow' || typeof record.id !== 'string' || recOf(record.proposal)?.target !== name) throw new Error('Refresh learned items to check whether the proposal was saved.')
    this.openLearning(record.id)
  }

  async reviewLearning(target: LearningTarget, id: string, action: LearningAction, reason = ''): Promise<void> {
    if (this.learningReviewToken) return
    const resultKey = `${target}:${id}`, show = (result: LearningResult) => this.patch({ learningResults: { ...this.frame.learningResults, [resultKey]: result } })
    const proposal = this.frame.learning?.proposals.find(r => r.id === id), lesson = this.frame.learning?.lessons.find(r => r.id === id)
    if (action !== 'approve' && !reason.trim()) { show({ report: '', error: 'A reason is required.' }); return }
    if (action === 'rollback' && (target !== 'lesson' || lesson?.reviewStatus !== 'approved')) { show({ report: '', error: 'Only an approved lesson can be rolled back.' }); return }
    if (target === 'proposal' && proposal?.status !== 'pending') { show({ report: '', error: 'This proposal is not pending in the current workspace. Refresh to see its outcome.' }); return }
    if (target === 'lesson' && action !== 'rollback' && lesson?.reviewStatus !== 'pending') { show({ report: '', error: 'Only pending lessons can be approved or rejected.' }); return }
    const token = {}, key = this.sessionKey, revision = this.frame.sessionOpenRevision
    this.learningReviewToken = token
    const current = () => token === this.learningReviewToken && key === this.sessionKey && revision === this.frame.sessionOpenRevision
    this.patch({ learningReviewBusy: true }); show({ report: '', error: '' })
    try {
      const result = await this.bridge.call('learning.review', { session_key: key, target, id, action, ...(action === 'approve' ? {} : { reason: reason.trim() }) })
      if (typeof result.report !== 'string') throw new Error(text(result.error) || 'The runtime did not return a review report. Refresh to check the outcome before reviewing again.')
      if (current()) show({ report: result.report, error: result.ok === true ? '' : text(result.error) || 'The review was not accepted.' })
    } catch (error) { if (current()) show({ report: '', error: desktopError(error) }) }
    finally { if (current()) { await this.refreshLearning(); if (current()) { this.learningReviewToken = null; this.patch({ learningReviewBusy: false }) } } }
  }

  async reviewAllLearning(target: LearningTarget): Promise<{ approved: number; failed: number }> {
    if (this.learningReviewToken || this.frame.learningLoading || this.frame.connection !== 'online') return { approved: 0, failed: 0 }
    const pending = target === 'lesson' ? (this.frame.learning?.lessons.filter(l => l.reviewStatus === 'pending') ?? []) : (this.frame.learning?.proposals.filter(p => p.status === 'pending' && p.trigger !== 'user_workflow') ?? [])
    if (!pending.length) return { approved: 0, failed: 0 }
    const token = {}, key = this.sessionKey, revision = this.frame.sessionOpenRevision
    this.learningReviewToken = token
    const current = () => token === this.learningReviewToken && key === this.sessionKey && revision === this.frame.sessionOpenRevision
    const results: Record<string, LearningResult> = { ...this.frame.learningResults }
    let approved = 0, failed = 0
    this.patch({ learningReviewBusy: true, learningError: '' })
    try {
      for (const item of pending) {
        if (!current()) break
        const resultKey = `${target}:${item.id}`
        try {
          const result = await this.bridge.call('learning.review', { session_key: key, target, id: item.id, action: 'approve' })
          if (result.ok !== true || typeof result.report !== 'string') { failed += 1; results[resultKey] = { report: text(result.report), error: text(result.error) || 'The approval was not accepted.' } }
          else { approved += 1; results[resultKey] = { report: result.report, error: '' } }
        } catch (error) { failed += 1; results[resultKey] = { report: '', error: desktopError(error) } }
      }
      if (current()) this.patch({ learningResults: results })
    } finally {
      if (current()) {
        await this.refreshLearning()
        if (current()) { this.learningReviewToken = null; this.patch({ learningReviewBusy: false, learningError: failed ? `${approved} approved; ${failed} failed. Review the individual outcomes below.` : '' }) }
      }
    }
    return { approved, failed }
  }

  start(bridge?: XerxesLike): void {
    if (this.started || typeof window === 'undefined') return
    this.started = true
    if (bridge) this.bridge = bridge
    this.unsubEvents = window.xerxes.onEvent(event => this.onEvent(event))
    this.bridge.onAppUpdate?.(state => this.patch({ appUpdate: appUpdateView(state) }))
    void this.bridge.appUpdate?.('state').then(state => this.patch({ appUpdate: appUpdateView(state) })).catch(() => undefined)
    window.xerxes.onProviderRelay?.(() => this.refreshProviderRelay())
    const gate = (this.bridge as XerxesLike & { getWorkspace?: () => Promise<string | null> }).getWorkspace?.()
    void Promise.all([Promise.resolve(gate), this.bridge.getContextScope?.()]).then(([saved, scope]) => {
      this.patch({ storageScope: scope && scope !== 'local' ? scope + ':' : '' })
      if (saved === null) { this.patch({ noWorkspace: true, connection: 'offline' }); return }
      this.initializeLive(typeof saved === 'string' ? saved : '')
    }).catch(error => this.wentOffline(error))
    void this.bridge.getContextHost?.().then(host => { if (typeof host === 'string' && host.trim()) this.patch({ contextHost: host.trim().slice(0, 128) }) }).catch(() => undefined)
    void this.refreshContexts()
    this.heartbeat = setInterval(() => void this.beat(), HEARTBEAT_MS)
    this.heartbeat.unref?.()
    if (typeof document !== 'undefined') {
      const catchUp = () => { if (!pageIsBackground()) void this.beat(true) }
      document.addEventListener('visibilitychange', catchUp)
      if (typeof MutationObserver !== 'undefined') new MutationObserver(catchUp).observe(document.documentElement, { attributes: true, attributeFilter: ['data-occluded'] })
    }
  }

  private initializeLive(workspace: string): void {
    this.patch({ cwd: workspace })
    void Promise.all([this.bridge.getResumeSession?.(), this.bridge.startsFresh?.(), this.bridge.freshPreset?.().catch(() => null), this.bridge.freshDraft?.()]).then(async ([explicitId, fresh, preset, draft]) => {
      const id = explicitId || (workspace && !fresh ? selectedSession((this.frame.storageScope ?? '') + workspace) : null)
      if (id) this.patch({ navigating: 'session' })
      const start: Record<string, unknown> = id ? { resume_session_id: id } : fresh && preset ? { agent_id: preset } : {}
      try {
        const incoming = fresh && !id ? draft : null
        const result = await this.initializeSelfHealing(start, incoming)
        if (incoming?.kind === 'template') this.openTaskModal(incoming)
        return result
      } catch (error) {
        if (!id || connectionFailureKind(error instanceof Error ? error.message : String(error)) !== 'session') throw error
        this.sessionKey = `desktop-${Math.random().toString(36).slice(2, 10)}`
        const result = await this.initialize({})
        this.builder.push('notification', { severity: 'warning', message: 'The saved session belongs to another workspace. Opened a new session here; the original conversation is unchanged and remains available in its workspace.' })
        this.notify()
        return result
      }
    }).then(() => { void this.refreshGoal(); void this.refreshSessions(); void this.loadRunMode() }, error => this.wentOffline(error))
  }

  private refreshingContexts = false
  private lastListRefresh = 0
  private lastRemoteListRefresh = 0
  private stopArmTimer: ReturnType<typeof setTimeout> | undefined
  private async refreshContexts(): Promise<void> {
    if (!this.bridge.getContexts || this.refreshingContexts) return
    this.refreshingContexts = true
    try {
      const contexts = await this.bridge.getContexts()
      if (JSON.stringify(this.getSnapshot().contexts) !== JSON.stringify(contexts)) this.patch({ contexts })
    } catch (error) { this.patch({ workspaceError: desktopError(error) }) }
    finally { this.refreshingContexts = false }
  }

  async activateContext(id: number, sessionId?: string): Promise<void> {
    try { await this.bridge.activateContext?.(id, sessionId) }
    catch (error) { this.patch({ error: desktopError(error), workspaceError: desktopError(error) }) }
  }

  private async initializeSelfHealing(extra: Record<string, unknown> = {}, draft?: FreshDraft | null): Promise<Record<string, unknown>> {
    try { return await this.initialize(extra, draft) }
    catch (error) {
      const message = error instanceof Error ? error.message : String(error)
      if (typeof extra.resume_session_id === 'string' && RUNNING_ELSEWHERE.test(message)) {
        const attached = await this.attachRunningSession(extra.resume_session_id)
        if (attached) return attached
      }
      const missing = Boolean(extra.resume_session_id && /saved conversation is missing/i.test(message))
      if (!missing && !/transcript_generation|divergent append/i.test(message)) throw error
      const hadConversation = missing && this.builder.some(b => b.kind === 'user' || b.kind === 'agent')
      this.sessionKey = `desktop-${Math.random().toString(36).slice(2, 10)}`
      this.patch({ currentId: '', sessionKey: this.sessionKey })
      this.builder.reset()
      const result = await this.initialize({}, draft)
      if (hadConversation) {
        this.builder.push('notification', { severity: 'warning', message: 'The previous conversation is no longer saved in this workspace, so a new one was started. Open older conversations from the sidebar.' })
        this.notify()
      }
      return result
    }
  }

  selectFactory(snap: Snapshot, selected: boolean): void {
    const state = this.frame.factory
    if (!state || state !== snap.factory || state.busy || state.run || this.voicePinned || (selected && !canDraftFactory(this.frame))) return
    this.patch({ factory: { ...state, selected, error: '' }, factoryBoard: null })
  }

  // This view belongs to a single initialized, private thread. Its reads never
  // patch FactoryState: an open board must not invalidate a worker's decisions.
  private boardRead: FactoryBoardState | null = null

  private currentBoard(snap: Snapshot): boolean {
    const live = this.getSnapshot()
    return canViewFactoryBoard(snap) && canViewFactoryBoard(live) && !this.voicePinned && !this.openingSession && this.sessionKey === live.sessionKey &&
      live.factoryBoard === snap.factoryBoard && live.cwd === snap.cwd && live.currentId === snap.currentId &&
      live.sessionKey === snap.sessionKey && live.sessionOpenRevision === snap.sessionOpenRevision
  }

  showFactoryBoard(snap: Snapshot, open: boolean): void {
    if (!this.currentBoard(snap) || (open && (snap.factory !== this.frame.factory || snap.factory?.busy)) || Boolean(snap.factoryBoard?.open) === open) return
    const board = snap.factoryBoard ?? { rows: null, truncated: false, error: '' }
    this.patch({ factoryBoard: { ...board, open } })
  }

  async refreshFactoryBoard(snap: Snapshot): Promise<boolean> {
    const board = snap.factoryBoard
    if (!board?.open || !this.currentBoard(snap) || this.boardRead === board) return false
    this.boardRead = board
    try {
      const result = await this.bridge.call('factory.run', { action: 'board', session_key: snap.sessionKey, session_id: snap.currentId })
      if (!this.currentBoard(snap)) return false
      if (result.ok !== true) throw new Error(str(result.error) || 'Could not load jobs')
      const rows = parseFactoryBoard(result.board)
      if (!rows || typeof result.truncated !== 'boolean' || new Set(rows.map(row => row.id)).size !== rows.length) {
        throw new Error('Invalid jobs response. Refresh to try again.')
      }
      const owner = this.frame.factory?.run
      const previous = new Map(board.rows?.map(row => [row.id, row]))
      for (const row of rows) {
        const known = previous.get(row.id)
        if ((row.sessionId === snap.currentId && (row.id !== owner?.id || row.revision < owner.revision)) ||
            (owner?.id === row.id && row.sessionId !== snap.currentId) ||
            (known && (known.sessionId !== row.sessionId || known.revision > row.revision))) {
          throw new Error('Jobs changed while loading. Refresh to try again.')
        }
      }
      if (board.error || board.truncated !== result.truncated || JSON.stringify(board.rows) !== JSON.stringify(rows)) {
        this.patch({ factoryBoard: { open: true, rows, truncated: result.truncated, error: '' } })
      }
      return true
    } catch (error) {
      const message = desktopError(error)
      if (this.currentBoard(snap) && this.frame.factory === snap.factory && board.error !== message) {
        this.patch({ factoryBoard: { ...board, error: message } })
      }
      return false
    } finally { if (this.boardRead === board) this.boardRead = null }
  }

  async openFactoryJob(snap: Snapshot, row: FactoryBoardRow): Promise<void> {
    if (!this.currentBoard(snap) || !snap.factoryBoard?.open || snap.factoryBoard.error || !snap.factoryBoard.rows?.includes(row)) return
    if (row.sessionId === snap.currentId) { this.showFactoryBoard(snap, false); return }
    // The host focuses the matching sibling or opens a saved thread. Do not
    // reinitialize this socket, even for an empty composer or a paused build.
    await this.requestWorkspace(async () => {
      if (!this.bridge.openWorkspaceWindow) throw new Error('Reopen this job from the sidebar.')
      await this.bridge.openWorkspaceWindow(snap.cwd, row.sessionId)
    })
  }

  async newFactoryJob(snap: Snapshot, text = ''): Promise<void> {
    if (!this.currentBoard(snap) || !snap.factoryBoard?.open) return
    await this.openFreshWorkspace(snap.cwd, { draft: { kind: 'factory', text } })
  }

  private factoryRead: FactoryState | null = null

  // The rendered state is the request token. Each initialize and each mutation
  // replaces it, so neither a stale button nor a delayed poll can change a newer run.
  async requestFactory(snap: Snapshot, input: FactoryRequest): Promise<boolean> {
    const live = this.frame, state = live.factory
    if (!state?.selected || state !== snap.factory || state.busy || live.connection !== 'online' || live.navigating || live.acpConnecting ||
        !live.personalizationSupported || this.sessionKey !== live.sessionKey || this.voicePinned) return false
    const { run } = state, read = input.action === 'status'
    let params: Record<string, unknown>
    if (input.action === 'draft') {
      if (!canDraftFactory(live) || !input.text.trim()) return false
      // A build from this app always runs until its checks pass or the user stops it.
      params = { action: input.action, text: input.text.trim(), window: 'open',
        ...(input.images?.length ? { images: input.images.map(img => ({ media_type: img.mediaType, data: img.data })) } : {}) }
    } else {
      if (!run || (read && this.factoryRead?.run?.sessionId === run.sessionId && this.factoryRead.run.id === run.id)) return false
      if (input.action === 'discuss' && (!input.text.trim() || factoryThreadStatus(run) === 'working')) return false
      params = read ? { action: 'status' } : { ...input, id: run.id, revision: run.revision }
    }
    const pending = read ? state : { ...state, busy: true, error: '' }
    if (read) this.factoryRead = state
    else this.patch({ factory: pending })
    try {
      const send = (): Promise<Record<string, unknown>> => this.bridge.call('factory.run', { ...params, session_key: live.sessionKey, session_id: live.currentId })
      let result = await send()
      if (this.frame.factory !== pending) return false
      // A runtime older than this app has no open-ended builds. It rejects the option before starting, so ask for its longest one.
      if (result.ok !== true && params.window === 'open' && result.error === 'Choose a build duration.') {
        params = { ...params, window: 'extended' }
        result = await send()
        if (this.frame.factory !== pending) return false
      }
      if (result.ok !== true) throw new Error(str(result.error) || 'Build request failed')
      const next = parseFactoryRun(result.run)
      if (!next || next.sessionId !== live.currentId || (run && (run.id !== next.id || next.revision < run.revision))) throw new Error('Unexpected build response. Reopen this thread to refresh.')
      // Stop can be undone with Reopen brief. The draft is valid only for the unchanged proposal.
      const retryPlanner = input.action === 'continue' && run?.stage === 'brief' && run.status === 'ready' && run.proposal && next.revision > run.revision
      const editable = next.proposal ?? next.brief
      if (next.stage !== 'brief' || input.action === 'revise' || retryPlanner) rememberFactoryBrief(next, null)
      else if (input.action === 'editChecks' && run?.status === 'blocked' && editable) {
        // The new brief no longer carries receipts. Open the failed (or first unrun) command, without submitting it.
        const passed = new Set(run.evidence.filter(e => e.exitCode === 0).map(e => e.command))
        const failed = editable.checks.findIndex(check => !passed.has(check.command))
        rememberFactoryBrief(next, editable, { failedCheck: Math.max(0, failed) })
      }
      const actionError = read && next.status === run?.status ? state.actionError : undefined
      if (!read || next.revision !== run?.revision || next.updatedAt !== run.updatedAt || next.status !== run.status || state.error !== (actionError ?? '')) {
        this.patch({ factory: { selected: true, run: next, busy: false, error: actionError ?? '', ...(actionError ? { actionError } : {}) } })
        if (!run || run.status !== next.status) this.refreshSessions()
      }
      return true
    } catch (error) {
      const message = desktopError(error)
      if (this.frame.factory === pending) this.patch({ factory: { ...state, busy: false, error: message, ...(!read ? { actionError: message } : {}) } })
      return false
    } finally { if (read && this.factoryRead === state) this.factoryRead = null }
  }

  private async submitPrompt(promptText: string, display?: string, images: readonly ComposerImage[] = [], origin?: 'composer'): Promise<boolean> {
    if (this.frame.factory?.selected) return false
    const trimmed = promptText.trim()
    if (!trimmed) return false
    const shown = display?.trim() || trimmed
    if (this.frame.turnActive) return this.steer(trimmed, images)
    const sessionKey = this.sessionKey
    if (this.preparingSubmissions.has(sessionKey)) return false
    if (!this.isExternalAcpConnected() && this.frame.savedAcpBinding && this.frame.savedAcpBinding.transport !== 'native') {
      if (!await this.reconnectSavedAcp() || this.sessionKey !== sessionKey) return false
    }
    if (this.frame.acpBinding?.current_model_unavailable) { this.patch({ pickerOpen: true }); return false }
    this.lastUser = shown
    const optimistic = { text: shown, id: this.builder.pushUser(shown, false, images.map(img => `data:${img.mediaType};base64,${img.data}`)), acknowledged: false }
    this.optimisticSubmissions.set(sessionKey, optimistic)
    this.preparingSubmissions.set(sessionKey, optimistic)
    this.flushSync()
    try {
      const result = await this.bridge.call('turn.submit', {
        session_key: sessionKey, text: trimmed, submission_id: crypto.randomUUID(),
        ...(origin === 'composer' && this.frame.personalizationSupported === true && !this.isExternalAcpConnected() ? { personalization_input: true } : {}),
        ...(shown === trimmed ? {} : { display_text: shown }),
        ...(images.length ? { images: images.map(img => ({ media_type: img.mediaType, data: img.data })) } : {}),
      })
      if (result.ok === false) throw new Error(str(result.error) || 'Submission refused')
      if (this.sessionKey === sessionKey) this.cameOnline()
      return true
    } catch (error) {
      if (this.preparingSubmissions.get(sessionKey) === optimistic) this.preparingSubmissions.delete(sessionKey)
      if (this.optimisticSubmissions.get(sessionKey) === optimistic) this.optimisticSubmissions.delete(sessionKey)
      if (this.sessionKey === sessionKey) { if (!optimistic.acknowledged) this.builder.rollbackUser(shown); this.fail(error) }
      return optimistic.acknowledged
    } finally { this.notify() }
  }

  private flushSync(): void { this.frameDirty = true; this.materializeFrame(); this.emit(true) }

  async submit(text: string, display?: string, images: readonly ComposerImage[] = [], origin?: 'composer'): Promise<boolean> {
    if (this.frame.factory?.selected) return false
    const trimmed = text.trim()
    if (!trimmed) return false
    // Provenance is opt-in. Synthetic helpers, slash expansions, retries and queued
    // steers use the ordinary submission path, even if they have no display alias.
    if (!trimmed.startsWith('/')) return this.submitPrompt(trimmed, display, images, display === undefined ? origin : undefined)
    if (shouldForwardSlashToAcp(trimmed, this.frame.acpBinding)) return this.submitPrompt(trimmed, display, images)
    const sideCmd = parseSideQuestionSlashCommand(trimmed)
    if (sideCmd) return sideCmd.kind === 'open' ? (this.openSideQuestion(), true) : this.askSideQuestion(sideCmd.question, sideCmd.model)
    const swarmCmd = parseSwarmSlashCommand(trimmed)
    if (swarmCmd) {
      if (swarmCmd.kind === 'open_board') { this.openSwarmBoard(); return true }
      if (swarmCmd.kind === 'kill') {
        if (!await this.killSwarmMember(swarmCmd.target)) { this.fail(new Error(this.frame.swarmError || `Could not stop ${swarmCmd.target}`)); return false }
        this.builder.push('notification', { severity: 'info', message: swarmCmd.target === 'all' ? 'Stopped all Immortals workers.' : `Stopped Immortals member @${swarmCmd.target}.` })
        this.notify(); return true
      }
      if (swarmCmd.kind === 'activate_task') {
        if (!await this.activateSwarm(true)) return false
        this.openSwarmBoard()
        return this.submitPrompt(swarmCmd.task, undefined, images)
      }
    }
    if (trimmed === '/goal' || trimmed.startsWith('/goal ')) {
      const r = await this.setGoal(trimmed.slice(5).trim())
      if (!r.ok) this.fail(new Error(r.text))
      return r.ok
    }
    if (trimmed === '/plan' || trimmed.startsWith('/plan ') || trimmed === '/plan off') {
      const rest = trimmed.slice(5).trim(), acpPlan = this.acpPlanModePair()
      if (acpPlan && (!rest || rest === 'off' || rest === 'on')) return this.setAcpMode(rest === 'off' ? acpPlan.defaultId : rest === 'on' ? acpPlan.planId : acpPlan.isPlan ? acpPlan.defaultId : acpPlan.planId)
      return !rest || rest === 'off' ? this.setPlanMode(!this.frame.planMode) : this.steer(rest)
    }
    const [command = '', ...args] = trimmed.split(/\s+/)
    if (command === '/new' || command === '/reset') { this.newChat(); return true }
    if (command === '/xerxes' && !args.length) { this.openLearning(); return true }
    if (command === '/resume' && args.length) return this.resumeMatching(args.join(' '))
    const sessionKey = this.sessionKey, previousResult = this.slashResult
    const alreadyReported = (msg: string) => {
      const cur = this.slashResult
      if (!cur || cur === previousResult || cur.sessionKey !== sessionKey) return false
      const norm = (v: string) => v.trim().replace(/^Unknown slash command:/, 'Unknown command:').replace(/ \(type \/help\)\.$/, '')
      return norm(cur.text) === norm(msg)
    }
    try {
      const result = await this.bridge.call('slash', { command: trimmed })
      if (this.sessionKey !== sessionKey) return result.ok === true
      if (result.ok === true && /^\/xerxes\s+learn(?:\s|$)/iu.test(trimmed)) {
        const proposal = recOf(result.proposal)
        if (proposal?.trigger === 'user_workflow' && typeof proposal.id === 'string') this.openLearning(proposal.id)
        else if (typeof result.report === 'string') this.builder.push('notification', { severity: 'info', message: result.report })
      }
      const message = str(result.output) || str(result.error) || (result.ok === true ? 'ok' : 'command failed')
      const emitted = this.slashResult !== previousResult && this.slashResult?.sessionKey === sessionKey
      if (!alreadyReported(message) && !(result.ok === true && !result.output && emitted)) this.builder.push('notification', { severity: result.ok === true ? 'info' : 'error', message })
      this.notify()
      if (trimmed.startsWith('/permissions')) void this.loadProviders()
      if (trimmed === '/acp' || trimmed.startsWith('/acp ')) void this.refreshAcpAgents({ silent: true })
      void this.refreshSessions()
      return result.ok === true
    } catch (error) {
      if (this.sessionKey === sessionKey && !alreadyReported(desktopError(error))) this.fail(error)
      return false
    }
  }

  private createPendingSteer(session: string, text: string, images: readonly string[]) {
    const steerId = crypto.randomUUID()
    const pending: { session: string; text: string; images: readonly string[]; shown: boolean; echoed: boolean; applied: boolean; rpcSettled: boolean; turnEnded?: boolean; blockId?: number } = { session, text, images, shown: false, echoed: false, applied: false, rpcSettled: false }
    this.pendingSteers.set(steerId, pending)
    return { steerId, pending }
  }

  async steer(text: string, images: readonly ComposerImage[] = []): Promise<boolean> {
    if (this.frame.factory?.selected) return false
    const cleaned = text.trim()
    if (!cleaned && !images.length) return false
    const sessionKey = this.sessionKey, shownImages = images.map(img => `data:${img.mediaType};base64,${img.data}`)
    const { steerId, pending } = this.createPendingSteer(sessionKey, cleaned, shownImages)
    try {
      const result = await this.bridge.call('turn.steer', { session_key: sessionKey, content: cleaned, client_steer_id: steerId, ...(images.length ? { images: images.map(img => ({ media_type: img.mediaType, data: img.data })) } : {}) })
      if (result.ok !== true) { this.pendingSteers.delete(steerId); if (this.sessionKey === sessionKey) this.fail(new Error(str(result.error) || 'steering refused')); return false }
      pending.rpcSettled = true
      if (this.sessionKey !== sessionKey) { this.pendingSteers.delete(steerId); return true }
      const appliedLive = this.frame.turnActive && (result.disposition === 'live_steer' || pending.applied)
      if (!pending.shown) { pending.blockId = this.builder.pushFollowUp(cleaned, shownImages); pending.shown = true }
      if (cleaned) this.recentSteerTexts.add(cleaned)
      if (appliedLive || (!this.frame.turnActive && (result.disposition === 'live_steer' || result.disposition === 'queued_steer'))) {
        if (pending.echoed && pending.applied) this.pendingSteers.delete(steerId)
        this.flushSync()
      } else if (this.frame.turnActive) {
        this.queue = [...this.queue, { id: this.seq++, text: cleaned, ...(pending.blockId !== undefined ? { blockId: pending.blockId } : {}), ...(images.length ? { images } : {}) }]
        this.patch({ queue: this.queue })
      } else {
        this.pendingSteers.delete(steerId)
        this.builder.push('notification', { severity: 'info', message: 'The task finished before this message reached it. It is saved and goes with your next message.' })
        this.notify()
      }
      return true
    } catch (error) {
      this.pendingSteers.delete(steerId)
      if (this.sessionKey === sessionKey) this.fail(error)
      return false
    }
  }

  private interruption: { session: string; queued: readonly QueueItem[] } | null = null
  private readonly recentSteerTexts = new Set<string>()

  private waitForTurnState(sessionKey: string, targetActive: boolean, timeoutMs: number): Promise<boolean> {
    if (this.sessionKey !== sessionKey) return Promise.resolve(false)
    if (this.frame.turnActive === targetActive) return Promise.resolve(true)
    return new Promise<boolean>(resolve => {
      let done = false, timer: ReturnType<typeof setTimeout> | undefined
      const finish = (ok: boolean) => { if (done) return; done = true; if (timer !== undefined) clearTimeout(timer); unsubscribe(); resolve(ok) }
      const unsubscribe = this.subscribe(() => { if (this.sessionKey !== sessionKey) finish(false); else if (this.frame.turnActive === targetActive) finish(true) })
      timer = setTimeout(() => finish(this.sessionKey === sessionKey && this.frame.turnActive === targetActive), timeoutMs)
    })
  }

  async steerNow(text: string, images: readonly ComposerImage[] = [], promoted?: QueueItem): Promise<boolean> {
    if (this.frame.factory?.selected) return false
    const cleaned = text.trim()
    if (!cleaned && !images.length) return false
    const state = this.getSnapshot()
    if (state.connection !== 'online' || state.compacting || state.submissionPending || this.interruption) return false
    if (!state.turnActive) return this.submit(cleaned, undefined, images)
    const sessionKey = this.sessionKey
    const interruption = { session: sessionKey, queued: this.queue }
    this.interruption = interruption
    this.notify(SLICE_COMPOSER)
    const hadPendingInteraction = Boolean(this.frame.approval || this.frame.question)
    try {
      if (this.stopArmTimer !== undefined) { clearTimeout(this.stopArmTimer); this.stopArmTimer = undefined }
      if (this.frame.stopArmed) this.patch({ stopArmed: false })
      const hasRunningTool = this.builder.snapshot(true).some(b => b.kind === 'tools' && b.items.some(i => i.state === 'working'))
      if (!promoted && !hadPendingInteraction && !hasRunningTool && this.isAntigravityConnected()) {
        const shownImages = images.map(img => `data:${img.mediaType};base64,${img.data}`)
        const { steerId, pending } = this.createPendingSteer(sessionKey, cleaned, shownImages)
        const liveRes = await this.bridge.call('turn.steer', { session_key: sessionKey, content: cleaned, live: true, client_steer_id: steerId, ...(images.length ? { images: images.map(img => ({ media_type: img.mediaType, data: img.data })) } : {}) })
        if (liveRes.ok === true && liveRes.disposition === 'live_steer') {
          pending.rpcSettled = true
          if (this.sessionKey === sessionKey) {
            if (!pending.shown) { pending.blockId = this.builder.pushFollowUp(cleaned, shownImages); pending.shown = true }
            if (cleaned) this.recentSteerTexts.add(cleaned)
            if (pending.echoed && pending.applied) this.pendingSteers.delete(steerId)
            this.flushSync()
          } else this.pendingSteers.delete(steerId)
          return true
        }
        this.pendingSteers.delete(steerId)
        if (pending.shown && pending.blockId !== undefined && this.sessionKey === sessionKey) { this.builder.removeBlockById(pending.blockId); this.notify() }
      }
      const cancel = await this.bridge.call('turn.cancel', { session_key: sessionKey, drop_pending_steers: true })
      if (cancel.ok === false) throw new Error(str(cancel.error) || 'Could not stop the current step.')
      const settled = await this.waitForTurnState(sessionKey, false, 8000)
      if (this.sessionKey !== sessionKey) return false
      if (!settled) {
        this.fail(new Error('Current step is still stopping — try Steer now again in a moment.'))
        return false
      }
      // Delivery receipts may have arrived while cancellation was in flight.
      // Only move the messages that were still waiting at the turn boundary.
      const pending = interruption.queued
      const remaining = pending.filter(item => item.id !== promoted?.id)
      const alreadyDelivered = promoted !== undefined && !pending.includes(promoted)
      for (const item of pending) if (item.blockId !== undefined) this.builder.removeBlockById(item.blockId)
      const ok = alreadyDelivered || await this.submit(cleaned, undefined, images)
      if (sessionKey !== this.sessionKey) return ok
      if (!ok) {
        for (const item of pending) this.builder.pushUnsent(item)
        this.flushSync()
        return false
      }
      if (remaining.length && !alreadyDelivered) await this.waitForTurnState(sessionKey, true, 1500)
      for (const item of remaining) {
        if (sessionKey !== this.sessionKey) break
        if (!await this.submit(item.text, undefined, item.images ?? []) && sessionKey === this.sessionKey) {
          this.builder.pushUnsent(item)
          this.flushSync()
        }
      }
      return ok
    } catch (error) {
      if (this.sessionKey === sessionKey) this.fail(error)
      return false
    } finally { this.interruption = null; this.notify(SLICE_COMPOSER) }
  }

  async promoteQueued(id: number): Promise<boolean> {
    const item = this.queue.find(e => e.id === id)
    return item ? this.steerNow(item.text, item.images ?? [], item) : false
  }

  async retryFollowUp(blockId: number): Promise<void> {
    const block = this.builder.snapshot(true).find(b => b.id === blockId)
    if (block?.kind !== 'user' || !block.unsent || this.interruption) return
    const session = this.sessionKey, item = block.unsent
    if (!this.builder.removeBlockById(blockId)) return
    if (!await this.submit(item.text, undefined, item.images ?? []) && session === this.sessionKey) {
      this.builder.pushUnsent(item)
      this.flushSync()
    }
  }

  escapeStop(): void {
    if (this.stopArmTimer !== undefined) clearTimeout(this.stopArmTimer)
    if (this.frame.stopArmed) { this.stopArmTimer = undefined; this.patch({ stopArmed: false }); this.cancel(); return }
    this.patch({ stopArmed: true })
    this.stopArmTimer = setTimeout(() => { this.stopArmTimer = undefined; this.patch({ stopArmed: false }) }, STOP_CONFIRM_MS)
  }

  cancel(): void {
    if (this.stopArmTimer !== undefined) { clearTimeout(this.stopArmTimer); this.stopArmTimer = undefined }
    if (this.frame.stopArmed) this.patch({ stopArmed: false })
    const sessionId = this.frame.currentId, externalConnected = Boolean(this.frame.acpBinding?.connected && sessionId)
    void this.bridge.call('turn.cancel', { session_key: this.sessionKey }).then(result => {
      if (result?.ok === false && externalConnected && this.frame.currentId === sessionId) return this.bridge.call('acp.cancel', { session_id: sessionId })
      return undefined
    }).catch(error => this.fail(error))
  }

  dismissInteraction(): void { if (this.frame.approval || this.frame.question) this.patch({ interactionHidden: true }) }
  showInteraction(): void { if (this.frame.interactionHidden) this.patch({ interactionHidden: false }) }
  restartRuntimeNow(): Promise<void> { return this.restartDaemon(true, true) }

  async restartDaemon(allowLegacy = true, force = false, purpose: 'update' | 'mode' = 'update'): Promise<void> {
    if (this.updatingRuntime) return
    if (this.frame.daemonWarning?.startsWith('The app is older')) {
      this.patch({ runtimeUpdate: 'failed', runtimeUpdateMessage: 'Update and relaunch the desktop app. Its bundled runtime is older than the running runtime.' })
      return
    }
    this.updatingRuntime = true
    this.patch({ runtimeUpdate: 'checking', runtimeUpdateMessage: force ? 'Stopping running work and restarting…' : purpose === 'mode' ? 'Applying the new mode: checking for running work…' : 'Checking for running work…' })
    const goalWasActive = force && parseGoal(this.frame.goal)?.phase === 'active'
    try {
      const result = await this.bridge.call('desktop.restartRuntime', { session_key: this.sessionKey, allow_legacy: allowLegacy, ...(force ? { force: true } : {}) })
      if (result.ok !== true) {
        if (result.busy === true) {
          const blockers = Array.isArray(result.blockers) ? result.blockers.filter((i): i is string => typeof i === 'string') : []
          this.patch({ runtimeUpdate: 'waiting', runtimeBlockers: blockers, runtimeUpdateMessage: result.waiting_for_goal_round === true ? 'Update queued. It installs when the current goal round ends, and the goal continues after the restart.' : purpose === 'mode' ? 'Mode saved. It applies when all running work finishes.' : 'Update queued. It will install automatically when all running work finishes.' })
          return
        }
        throw new Error(str(result.error) || 'This runtime cannot update automatically. Restart the workspace runtime from its terminal, then reopen the app.')
      }
      this.patch({ runtimeUpdate: 'restarting', runtimeUpdateMessage: purpose === 'mode' ? 'Restarting the runtime with the new mode…' : 'Reconnecting to the updated runtime…' })
      await this.initialize(this.frame.currentId ? { resume_session_id: this.frame.currentId } : {})
      if (this.frame.daemonWarning) throw new Error('The runtime restarted, but its build still differs. Quit and relaunch the latest app; check any custom runtime path.')
      this.patch({ runtimeUpdate: undefined, runtimeUpdateMessage: undefined, runtimeBlockers: [] })
      if (purpose === 'mode') { void this.loadRunMode(); void this.loadProviders() }
      if (result.legacy_forced === true && goalWasActive) await this.submit('/goal resume')
    } catch (error) {
      this.patch({ runtimeUpdate: 'failed', runtimeUpdateMessage: error instanceof Error ? error.message : String(error) })
    } finally { this.updatingRuntime = false }
  }

  private sessionNavigation: Promise<void> = Promise.resolve()
  private sessionNavigationVersion = 0
  private openingSession = false
  private sessionNavigationNeedsRestore = false

  openSession(id: string, known?: SessionRow): Promise<void> {
    const previousVersion = this.sessionNavigationVersion, version = ++this.sessionNavigationVersion
    this.openingSession = true
    const pending = this.sessionNavigation.then(async () => {
      if (version !== this.sessionNavigationVersion) return
      let navigated = false
      try {
        navigated = await this.openSessionNow(id, version, known)
        if (!navigated && version === this.sessionNavigationVersion) await this.restoreSupersededNavigation()
      } finally {
        if (version === this.sessionNavigationVersion) {
          if (!navigated) this.sessionNavigationVersion = previousVersion
          this.openingSession = false
          if (this.frame.connection === 'connecting') this.patch({ connection: 'online' })
        }
      }
    })
    this.sessionNavigation = pending
    return pending
  }

  private async restoreSupersededNavigation(): Promise<void> {
    if (!this.sessionNavigationNeedsRestore || !this.frame.currentId) return
    try { await this.initialize({ resume_session_id: this.frame.currentId }); this.sessionNavigationNeedsRestore = false }
    catch (error) { this.fail(error) }
  }

  private async openSessionNow(id: string, version: number, known?: SessionRow): Promise<boolean> {
    const cleanCwd = (v: string): string => v.replace(/\/+$/, '') || '/'
    const findRow = () => [...this.frame.sessions, ...this.frame.live].find(s => s.id === id) ?? known
    const pinnedBuild = this.factoryPinned
    try {
      const row = findRow()
      // Route back to an existing owner view rather than opening a second copy
      // that cannot answer the original window's pending approvals.
      if ((this.voiceMirror || (this.frame.factory && !pinnedBuild && !this.frame.turnActive && !this.voicePinned)) && id !== this.frame.currentId) {
        try {
          if (await this.bridge.openWorkspaceWindow?.(row?.cwd || this.frame.cwd, id, { existingOnly: true })) return false
        } catch (error) {
          if (version === this.sessionNavigationVersion) this.patch({ workspaceError: desktopError(error) })
          return false
        }
      }
      if (version !== this.sessionNavigationVersion) return false
      if (this.frame.turnActive || this.voicePinned || this.factoryPinned) {
        if (id === this.frame.currentId) { this.patch({ sessionOpenRevision: this.frame.sessionOpenRevision + 1 }); return false }
        if (!this.bridge.openWorkspaceWindow) throw new Error('This desktop build cannot open another session window. Relaunch the updated app.')
        await this.bridge.openWorkspaceWindow(row?.cwd || this.frame.cwd, id); return false
      }
      if (row?.cwd && cleanCwd(row.cwd) !== cleanCwd(this.frame.cwd)) {
        if (!this.bridge.useWorkspace) throw new Error('This host cannot switch workspaces. Open the session from its project folder.')
        await this.bridge.useWorkspace(row.cwd, id); return false
      }
      this.patch({ connection: 'connecting', navigating: 'session' })
      const result = await this.callInitialize({ session_key: `${this.sessionKey}-r${id.slice(-8)}`, resume_session_id: id })
      if (version !== this.sessionNavigationVersion) { if (result.ok !== false) this.sessionNavigationNeedsRestore = true; return true }
      if (result.ok === false) throw new Error(str(result.error) || 'Session initialization was rejected')
      this.sessionNavigationNeedsRestore = false
      this.applyInitializedSession(result, { resume_session_id: id }, true, { sessionOpenRevision: this.peek('sessionOpenRevision') + 1 })
      void this.refreshGoal(); void this.refreshSessions()
      return true
    } catch (error) {
      if (version !== this.sessionNavigationVersion) return true
      if (pinnedBuild || this.factoryPinned) { this.patch({ workspaceError: desktopError(error) }); return false }
      if (RUNNING_ELSEWHERE.test(error instanceof Error ? error.message : String(error))) {
        try {
          const row = findRow()
          if (this.frame.storageScope?.startsWith('ssh:') && await this.bridge.openWorkspaceWindow?.(row?.cwd || this.frame.cwd, id, { existingOnly: true })) {
            if (this.sessionNavigationNeedsRestore && this.frame.currentId) { await this.initialize({ resume_session_id: this.frame.currentId }); this.sessionNavigationNeedsRestore = false }
            return false
          }
        } catch { /* attach in place */ }
        try {
          const attached = await this.attachRunningSession(id)
          if (attached && version === this.sessionNavigationVersion) {
            this.sessionNavigationNeedsRestore = false
            this.patch({ sessionOpenRevision: this.frame.sessionOpenRevision + 1 })
            void this.refreshGoal(); void this.refreshSessions()
            return true
          }
        } catch { /* ordinary failure below */ }
      }
      if (this.sessionNavigationNeedsRestore && this.frame.currentId) {
        try { await this.initialize({ resume_session_id: this.frame.currentId }); this.sessionNavigationNeedsRestore = false }
        catch (restoreError) { this.fail(restoreError); return true }
      }
      if (this.frame.turnActive) this.patch({ navigating: null, error: error instanceof Error ? error.message : String(error) })
      else { this.patch({ navigating: null }); this.fail(error) }
      return true
    }
  }

  private async attachRunningSession(id: string): Promise<Record<string, unknown> | null> {
    const listed = await this.bridge.call('session.active_list', { history_limit: 0 })
    const rows = Array.isArray(listed.sessions) ? listed.sessions as Record<string, unknown>[] : []
    const key = str(rows.find(row => str(row.id) === id)?.key)
    return key ? this.initialize(key === id ? { resume_session_id: id } : { session_key: key }) : null
  }

  private async resumeMatching(query: string): Promise<boolean> {
    const needle = query.trim().toLowerCase(), currentId = this.frame.currentId
    let saved: SessionRow[]
    try {
      const listed = await this.bridge.call('session.list', { kind: 'main', scope: 'global', query: needle })
      if (listed.ok === false) throw new Error(str(listed.error) || 'Saved sessions could not be listed')
      saved = normalize(listed.sessions, currentId)
    } catch (error) { this.fail(error); return false }
    const matches = new Map<string, SessionRow | undefined>()
    for (const row of [...this.frame.live, ...saved]) {
      if (row.id.toLowerCase().startsWith(needle) || row.key.toLowerCase() === needle || row.title.toLowerCase() === needle) matches.set(row.id, row)
    }
    if (currentId && currentId.toLowerCase().startsWith(needle) && !matches.has(currentId)) matches.set(currentId, undefined)
    if (matches.size !== 1) {
      const message = matches.size ? `Multiple sessions match \`${query}\`; use a longer id prefix.` : `No saved session matches \`${query}\`.`
      this.patch({ error: message }); this.builder.push('notification', { severity: 'error', message }); this.notify(); return false
    }
    const [id, row] = [...matches][0]!
    if (id === currentId) { this.builder.push('notification', { severity: 'info', message: 'Already in this session.' }); this.notify(); return true }
    await this.openSession(id, row)
    return true
  }

  newChatIn(cwd: string): void {
    if (!cwd || cwd === this.frame.cwd) { this.newChat(); return }
    void this.openFreshWorkspace(cwd)
  }

  private newThreadOptions(): FreshTaskOptions {
    const { storageScope, cwd, currentId, sessionKey, currentAgentPreset } = this.frame
    const draft = composerDraft(draftKey((storageScope ?? '') + cwd, currentId || sessionKey))
    return { ...(draft ? { draft } : {}), ...(currentAgentPreset === 'creator' ? { agentPreset: 'creator' } : {}) }
  }

  private openFreshWorkspace(directory?: string, options: FreshTaskOptions = {}): Promise<void> {
    return this.requestWorkspace(async () => {
      if (!this.bridge.openWorkspaceWindow) throw new Error('This host cannot start a new thread in another workspace.')
      const picked = await this.bridge.openWorkspaceWindow(directory, undefined, { fresh: true, ...options })
      if (picked === null) return
      const path = typeof picked === 'string' ? picked : directory
      if (path && options.contextId === undefined && (!directory || !this.frame.storageScope?.startsWith('ssh:'))) {
        setThreadInboxState(c => unhideWorkspaceInState(c, path))
      }
      if (options.draft?.kind === 'template') this.closeTaskModal()
    })
  }

  private startOrOpenFresh(agentPreset?: string): void {
    if (this.frame.connection !== 'online') { this.patch({ workspaceError: 'Not connected to this workspace yet.' }); return }
    if (this.frame.turnActive || this.voicePinned || this.factoryPinned) {
      void this.openFreshWorkspace(this.frame.cwd || undefined, agentPreset ? { agentPreset } : {})
      return
    }
    void this.beginFreshTask(agentPreset)
  }
  newChat(): void { this.startOrOpenFresh() }
  startCreatorMode(): void { this.startOrOpenFresh('creator') }

  private beginFreshTask(agentPreset?: string): Promise<boolean> {
    if (this.openingSession || this.openingFreshTask || this.frame.turnActive || this.factoryPinned || this.frame.connection !== 'online') return Promise.resolve(false)
    const version = ++this.sessionNavigationVersion, sessionKey = `desktop-${Math.random().toString(36).slice(2, 10)}`
    this.openingFreshTask = true
    this.patch({ connection: 'connecting', navigating: 'fresh', wsMenuOpen: false })
    const run = this.initialize({ session_key: sessionKey, ...(agentPreset ? { agent_id: agentPreset } : {}) })
      .then(() => { if (version !== this.sessionNavigationVersion) return false; void this.refreshGoal(); void this.refreshSessions(); return true })
      .catch(error => { if (version === this.sessionNavigationVersion) { this.patch({ connection: 'online', navigating: null }); this.fail(error) } return false })
      .finally(() => { if (version === this.sessionNavigationVersion) this.openingFreshTask = false })
    this.sessionNavigation = run.then(() => undefined, () => undefined)
    return run
  }

  private readonly submittingInteractions = new WeakSet<object>()

  private enqueueInteraction(request: DesktopApproval | import('./types.js').TaskQuestion): void {
    const approval = this.peek('approval'), question = this.peek('question')
    const waiting = this.peek('waitingInteractions') ?? []
    // A review can escalate while an unrelated approval is in front of it.
    if ('requestId' in request && request.needsOwner && waiting.some(q => 'requestId' in q && q.requestId === request.requestId && q.replyState === 'reviewing')) {
      this.patch({ waitingInteractions: waiting.map(q => 'requestId' in q && q.requestId === request.requestId ? request : q) })
      return
    }
    // A real request can arrive after a summary during reconnect.
    if ('requestId' in request && question && question.requestId === request.requestId &&
        (question.replyState === 'unavailable' || question.replyState === 'checking' || question.replyState === 'locked' ||
         question.replyState === 'stopping' || (question.replyState === 'reviewing' && request.needsOwner)) &&
        (!question.toolCallId || question.toolCallId === request.toolCallId)) {
      this.patch({ question: request, interactionHidden: false })
      return
    }
    const duplicate = 'requestId' in request
      ? question?.requestId === request.requestId || waiting.some(q => 'requestId' in q && q.requestId === request.requestId)
      : approval?.id === request.id || waiting.some(a => 'id' in a && a.id === request.id)
    if (duplicate) return
    if (approval || question) this.patch({ waitingInteractions: [...waiting, request], interactionHidden: false })
    else this.patch('requestId' in request ? { question: request, interactionHidden: false } : { approval: request, interactionHidden: false })
  }

  private resolveInteraction(kind: 'approval' | 'question', id: string, elicitationId = ''): void {
    const matches = (entry: DesktopApproval | import('./types.js').TaskQuestion): boolean =>
      'requestId' in entry ? kind === 'question' && (id ? entry.requestId === id : Boolean(elicitationId && entry.elicitationId === elicitationId))
        : kind === 'approval' && entry.id === id
    const active = this.peek('approval') ?? this.peek('question')
    const waiting = this.peek('waitingInteractions') ?? []
    if (active && matches(active)) {
      const [next, ...rest] = waiting
      this.patch({ approval: next && 'id' in next ? next : null, question: next && 'requestId' in next ? next : null, waitingInteractions: rest, interactionHidden: false })
    } else if (waiting.some(matches)) this.patch({ waitingInteractions: waiting.filter(q => !matches(q)) })
  }


  approvePlan(requestId: string, mode?: 'accept-all' | 'manual'): void {
    if (mode && this.isExternalAcpConnected()) return
    const pending = this.frame.approval
    if (pending?.id === requestId && /^ExitPlanMode(Tool)?$/.test(pending.toolName || pending.action)) this.respondApproval(requestId, 'allow_once', mode)
  }
  revisePlan(requestId: string, feedback: string): void {
    const pending = this.frame.approval
    if (!feedback.trim() || pending?.id !== requestId || !/^ExitPlanMode(Tool)?$/.test(pending.toolName || pending.action)) return
    const steer = this.isExternalAcpConnected() ? feedback : `Keep planning; do not execute yet. Revise the plan with this feedback: ${feedback}`
    this.respondApproval(requestId, 'deny', undefined, steer)
  }
  approve(requestId: string, response: ApprovalResponse): void { this.respondApproval(requestId, response) }

  approveWithOption(requestId: string, optionId: string, decision?: 'approve' | 'approve_for_session' | 'reject'): void {
    const cleanOptionId = optionId.trim(), pending = this.frame.approval
    if (!cleanOptionId || pending?.id !== requestId) return
    const matched = pending.options?.find(o => o.optionId === cleanOptionId)
    if (!matched || (matched.kind === 'allow_always' && pending.allowPermanent === false)) return
    const wire = (matched.kind === 'allow_always' ? 'approve_for_session' : matched?.kind === 'reject_once' || matched?.kind === 'reject_always' ? 'reject' : 'approve')
    if (decision && decision !== wire) return
    this.sendPermissionResponse(requestId, wire, cleanOptionId)
  }

  private respondApproval(requestId: string, response: ApprovalResponse, planMode?: 'accept-all' | 'manual', planFeedback?: string): void {
    const pending = this.frame.approval
    if (pending?.id !== requestId || (response === 'allow_session' && pending.allowPermanent === false)) return
    const wire = response === 'allow_once' ? 'approve' : response === 'allow_session' ? 'approve_for_session' : 'reject'
    const matched = pending.options?.find(o => response === 'allow_once' ? o.kind === 'allow_once' : response === 'allow_session' ? o.kind === 'allow_always' : o.kind === 'reject_once' || o.kind === 'reject_always')
    this.sendPermissionResponse(requestId, wire, matched?.optionId, planMode, planFeedback)
  }

  private sendPermissionResponse(requestId: string, wire: 'approve' | 'approve_for_session' | 'reject', optionId?: string, planMode?: 'accept-all' | 'manual', planFeedback?: string): void {
    const pending = this.frame.approval
    if (pending?.id !== requestId) return
    if (this.submittingInteractions.has(pending)) return
    this.submittingInteractions.add(pending)
    const sessionKey = this.sessionKey, sessionId = this.frame.currentId
    const isCurrent = () => this.sessionKey === sessionKey && this.frame.currentId === sessionId && this.frame.approval === pending
    const send = async () => {
      // Tighten the policy before releasing a plan. Never grant broader access on a failed approval.
      if (planMode === 'manual') {
        const mode = await this.bridge.call('slash', { command: '/permissions manual', session_key: sessionKey })
        if (!isCurrent()) return
        if (mode.ok !== true || mode.permission_mode !== 'manual') throw new Error(str(mode.error) || 'Could not enable manual approval. The plan is still waiting.')
        this.patch({ permissionMode: 'manual' })
      }
      const result = await this.bridge.call('permission_response', { request_id: requestId, response: wire, ...(optionId ? { option_id: optionId } : {}) })
      // Only the winner may follow up; the response event can precede this RPC reply.
      if (result.ok === true && this.sessionKey === sessionKey && this.frame.currentId === sessionId) {
        if (planMode === 'accept-all') this.setPermissionMode(planMode)
        if (planFeedback) void this.steer(planFeedback)
      }
      if (!isCurrent()) return
      if (result.ok !== true) { this.builder.push('notification', { severity: 'error', message: str(result.error) || 'approval refused' }); this.notify() }
      else this.resolveInteraction('approval', requestId)
    }
    void send().catch(error => { if (isCurrent()) this.fail(error) }).finally(() => this.submittingInteractions.delete(pending))
  }

  // Some older runtimes keep a question on the live board but omit its event on
  // reconnect. History supplies display text only. Never use a tool id as a reply id.
  private async restoreUnansweredQuestion(): Promise<void> {
    if (!this.peek('turnActive') || this.peek('question') || this.peek('approval') || this.isExternalAcpConnected()) return
    const active = this.builder.snapshot(true).flatMap(b => b.kind === 'tools'
      ? b.items.filter(t => t.state === 'working' && ['AskUserQuestionTool', 'ask_user', 'clarify'].includes(t.name)) : [])
    if (active.length !== 1) return
    const tool = active[0]!, args = parseArgs(tool.input)
    const { sessionKey, isCurrent } = this.captureSessionRequest()
    const turn = this.turnCount
    const current = () => isCurrent() && turn === this.turnCount && this.peek('turnActive') && !this.peek('question') && !this.peek('approval')
      && !this.isExternalAcpConnected() && this.builder.snapshot(true).some(b => b.kind === 'tools' && b.items.some(t => t.id === tool.id && t.state === 'working'))
    const rows = Array.isArray(args.questions) ? args.questions.map(recOf) : [args]
    try {
      const result = await desktopCall(this.bridge, sessionKey, 'run.list')
      if (!current()) return
      const attention = Array.isArray(result.attention) ? result.attention.map(recOf) : []
      const pending = attention.filter(r => r?.kind === 'question' && str(r.id))
      if (pending.length === 1 && result.attention_total === attention.length) {
        const live = pending[0]!
        const matches = rows.filter(row => row && str(row.question).trim() && str(row.question).trim() === live.title)
        if (matches.length === 1) {
          const item = matches[0]!
          this.enqueueInteraction({
            // initialize already asked for this window's authorized frames.
            // A summary without a frame is read-only, even after repeated lookups.
            requestId: str(live.id), toolCallId: tool.id, replyState: 'locked',
            items: [{ id: str(item.id) || 'answer', question: str(item.question), options: [], allowFreeform: false }],
          })
          return
        }
      }
      this.builder.push('notification', { message: 'Could not restore the answer controls. ' +
        (pending.length ? 'The runtime has a different pending question.' : attention.length ? 'The runtime is waiting for approval.' : 'The runtime returned no pending request.') })
    } catch (error) {
      if (!current()) return
      this.builder.push('notification', { message: 'Could not check the pending question. ' + desktopError(error) })
    }
    this.notify()
  }

  // A run summary can outlive its owner. Only a matching frame from the
  // attached session can bring back the answer controls.
  async checkQuestionAccess(requestId: string, recovery?: 'stop' | 'ask'): Promise<void> {
    const pending = this.peek('question')
    if (!pending || pending.requestId !== requestId || pending.replyState !== (recovery ? 'locked' : 'unavailable')) return
    const { sessionKey, isCurrent } = this.captureSessionRequest(), sessionId = this.frame.currentId, turn = this.turnCount
    const currentThread = () => isCurrent() && this.turnCount === turn
    const checking: TaskQuestion = { ...pending, replyState: 'checking' }
    this.patch({ question: checking })
    const current = () => currentThread() && this.peek('question') === checking
    try {
      if (this.frame.connection !== 'online') throw new Error('Reconnect to this workspace first.')
      const result = await desktopCall(this.bridge, sessionKey, 'session.open', { history_limit: 0 })
      if (!current()) return
      const session = recOf(result.session)
      if (!sessionId || session?.id !== sessionId || session.key !== sessionKey) throw new Error('The runtime did not reconnect to this thread.')
      const frames = Array.isArray(result.pending_interactions) ? result.pending_interactions : []
      for (const raw of frames) {
        const frame = recOf(raw), payload = recOf(frame?.payload)
        if (frame?.type !== 'question_request' || !payload || (str(payload.id) || str(payload.request_id)) !== requestId) continue
        if (pending.toolCallId && payload.tool_call_id !== pending.toolCallId) continue
        this.onEvent({ type: 'question_request', payload })
        if (!current()) return
      }
      const resultList = await desktopCall(this.bridge, sessionKey, 'run.list')
      if (!current()) return
      const attention = Array.isArray(resultList.attention) ? resultList.attention.map(recOf) : []
      if (!Array.isArray(resultList.attention) || resultList.attention_total !== attention.length || attention.some(r => !r?.id)) {
        throw new Error('The runtime returned an incomplete list of requests.')
      }
      const live = attention.find(r => r?.id === requestId && r.kind === 'question')
      if (!live) { this.resolveInteraction('question', requestId); return }
      if (!recovery) {
        this.patch({ question: { ...pending, replyState: 'locked', replyError: 'Answer not sent. Another connection owns this request.' } })
        return
      }
      // Never stop a different turn, submit to a provider, or discard a queued reply.
      if (!this.frame.turnActive || !str(session.active_turn_id) || this.isExternalAcpConnected() || pending.mode ||
          (this.frame.savedAcpBinding && this.frame.savedAcpBinding.transport !== 'native') ||
          frames.length || attention.length !== 1 || this.queue.length || this.frame.waitingInteractions?.length ||
          [...this.pendingSteers.values()].some(steer => steer.session === sessionKey && !steer.applied)) {
        throw new Error('This turn changed or has other pending work. Review the thread before stopping it.')
      }
      await this.stopLockedQuestion(checking, sessionId, sessionKey, currentThread, recovery)
    } catch (error) {
      if (current()) this.patch({ question: { ...pending, replyError: (recovery ? 'Could not verify the request. ' : 'Answer not sent. ') + desktopError(error) } })
    } finally {
      if (this.peek('question') === checking) this.patch({ question: pending })
    }
  }

  private async stopLockedQuestion(question: TaskQuestion, sessionId: string, key: string, currentThread: () => boolean, recovery: 'stop' | 'ask'): Promise<void> {
    const stopping: TaskQuestion = { ...question, replyState: 'stopping' }
    this.patch({ question: stopping })
    try {
      const result = await desktopCall(this.bridge, key, 'turn.cancel', { expected_question_id: question.requestId, expected_session_id: sessionId })
      if (result.ok !== true) throw new Error('The runtime did not confirm the stop. No new question was sent.')
      if (!currentThread()) return
      // An older daemon may send turn_end only to the disconnected owner.
      // Reconcile from the actual session before offering or sending a new turn.
      if (!await this.waitForTurnState(key, false, 600)) {
        if (!currentThread() || this.peek('question') !== stopping) return
        const resumed = await this.callInitialize({ session_key: key, resume_session_id: sessionId })
        if (!currentThread() || this.peek('question') !== stopping) return
        const session = recOf(resumed.session)
        if (resumed.ok === false || session?.id !== sessionId || session.key !== key || session.active_turn_id) {
          throw new Error('The runtime has not confirmed that this turn stopped. No new question was sent.')
        }
        // Adopting history can update turnCount when the runtime counts the
        // cancelled turn on completion. Identity was checked just above.
        this.applyInitializedSession(resumed, { resume_session_id: sessionId })
      } else if (!currentThread()) return
      if (recovery !== 'ask' || this.sessionKey !== key || this.frame.currentId !== sessionId ||
          this.frame.turnActive || this.frame.question || this.frame.approval || this.frame.connection !== 'online' ||
          this.isExternalAcpConnected() || (this.frame.savedAcpBinding && this.frame.savedAcpBinding.transport !== 'native')) return
      await this.submitPrompt('Ask me the last unanswered question again here. Wait for my answer before continuing. This message does not grant permission to act.')
    } catch (error) {
      if (currentThread() && this.peek('question') === stopping) {
        this.patch({ question: { ...question, replyState: 'locked', replyError: desktopError(error) } })
      }
    }
  }

  async askPlanReview(requestId: string): Promise<boolean> {
    const plan = this.frame.approval
    if (!plan?.canDelegatePlan || plan.toolName !== 'ExitPlanModeTool' || plan.id !== requestId || this.isExternalAcpConnected()) throw new Error('This plan needs your decision.')
    const reviewing = { ...plan, reviewingPlan: true }
    this.patch({ approval: reviewing })
    let accepted = false
    try {
      const result = await this.bridge.call('superagent.send', { plan_request_id: requestId, session_id: this.frame.currentId, session_key: this.sessionKey })
      if (result.ok !== true) throw new Error(str(result.error) || 'Xerxes could not review this plan.')
      accepted = result.accepted === true
      return accepted
    } finally {
      if (!accepted && this.peek('approval') === reviewing) this.patch({ approval: plan })
    }
  }

  async askSuperagent(requestId: string): Promise<void> {
    const question = this.frame.question
    if (!question?.canDelegate || question.replyState || question.requestId !== requestId || this.isExternalAcpConnected()) throw new Error('This question needs your answer.')
    const result = await this.bridge.call('superagent.send', { question_request_id: requestId, session_id: this.frame.currentId, session_key: this.sessionKey })
    if (result.ok !== true || result.accepted !== true) throw new Error(str(result.error) || 'Superagent could not take this question.')
  }

  answerQuestion(requestId: string, answers: Record<string, string>): void {
    const pending = this.frame.question
    if (!pending || pending.requestId !== requestId || pending.replyState) return
    const sending = { ...pending, replyState: 'sending' as const }
    this.patch({ question: sending })
    const failed = (message: string) => {
      if (this.peek('question') !== sending) return
      if (/owned by another connection/i.test(message)) {
        this.patch({ question: { ...pending, replyState: 'unavailable', replyError: 'Answer not sent. Another connection owns this question.' } })
        void this.checkQuestionAccess(requestId)
      } else if (/no pending|not found|expired|already resolved/i.test(message)) {
        this.resolveInteraction('question', requestId)
        this.builder.push('notification', { severity: 'error', message }); this.notify()
      } else this.patch({ question: { ...pending, replyError: message } })
    }
    void this.bridge.call('question_response', { request_id: requestId, answers }).then(result => {
      if (this.peek('question') !== sending) return
      if (result.ok === true) this.resolveInteraction('question', requestId)
      else failed(str(result.error) || 'The runtime rejected the answer. Please try again.')
    }).catch(error => failed(desktopError(error)))
  }

  private readonly pickerCache = new Map<string, { expires: number; models: readonly ModelChoice[] }>()

  /** Read the session's allowed routes first. Never enumerate host profiles for a local relay. */
  async loadPickerProfiles(signal: AbortSignal, publish: (profiles: readonly PickerProfile[]) => void, refresh = false): Promise<void> {
    const { sessionKey, isCurrent } = this.captureSessionRequest()
    const native = this.nativeModelPicker(), revision = this.peek('modelCatalogRevision')
    const current = (): boolean => !signal.aborted && isCurrent() && native === this.nativeModelPicker() && revision === this.peek('modelCatalogRevision')
    const params = { session_key: sessionKey, for_model_selection: true }
    const result = await this.bridge.call('provider_list', params)
    if (!current()) return
    if (result.ok === false) throw new Error(str(result.error) || 'Could not list providers')
    // Older runtimes may only expose the unscoped fetch_models list.
    if (native && !Array.isArray(result.profiles) && result.local_setup !== true) return
    const profiles = new Map<string, PickerProfile>()
    const pending: { name: string; key: string }[] = []
    for (const [k, item] of this.pickerCache) if (item.expires <= Date.now()) this.pickerCache.delete(k)
    for (const item of Array.isArray(result.profiles) ? result.profiles : []) {
      const row = recOf(item), name = row && optStr(row, 'name')
      if (!row || !name) continue
      const label = optStr(row, 'label') ?? name, provider = str(row.provider), model = str(row.model)
      const existing = profiles.get(name)
      const configured = existing?.models ?? []
      const models = (!native || result.local_setup === true) && model && !configured.some(m => m.id === model) ? [...configured, { id: model, provider: label }] : configured
      const profile = { name, label, provider, active: row.active === true || Boolean(existing?.active), models }
      profiles.set(name, profile)
      if (result.local_setup === true || existing) continue
      // A previous successful open doesn't confirm what a native provider serves now.
      const key = JSON.stringify([this.frame.storageScope, name, provider, row.base_url, model, label])
      const cached = !native && !refresh && this.pickerCache.get(key)
      if (cached) profiles.set(name, { ...profile, models: cached.models })
      else pending.push({ name, key })
    }
    const update = (): void => publish([...profiles.values()].filter(p => !native || p.models.length).sort((a, b) => Number(b.active) - Number(a.active)))
    update()
    // Publish each confirmed route without waiting for slower endpoints.
    const worker = async (): Promise<void> => {
      while (current()) {
        const job = pending.shift()
        if (!job) return
        const { name, key } = job, profile = profiles.get(name)!
        try {
          const found = await this.bridge.call('fetch_models', { ...params, profile_name: name, ...(refresh ? { refresh: true } : {}) })
          if (!current()) return
          if (found.ok === false) throw new Error(str(found.error) || 'Could not load models')
          const ids = native ? confirmedModelIds(found, name)
            : [...new Set([...(strArr(found.models, true) ?? []), ...profile.models.map(m => m.id)])]
          const models = toChoices(ids, found.catalog, profile.label)
          const warning = str(found.warning) || (!models.length ? 'No models reported' : '')
          profiles.set(name, { ...profile, models, ...(warning ? { warning } : {}) })
          if (!native && !warning) this.pickerCache.set(key, { models, expires: Date.now() + 60_000 })
        } catch (error) {
          if (!current()) return
          profiles.set(name, { ...profile, warning: desktopError(error) })
        }
        update()
      }
    }
    await Promise.all(Array.from({ length: Math.min(3, pending.length) }, worker))
  }

  async pickProfileModel(profile: PickerProfile, model: string): Promise<boolean> {
    if (this.frame.turnActive || this.frame.acpConnecting || !profile.models.some(m => m.id === model)) return false
    const { sessionKey, isCurrent } = this.captureSessionRequest()
    const binding = this.frame.acpBinding ?? this.frame.savedAcpBinding
    if (binding && binding.transport !== 'native' && !await this.disconnectAcpAgent()) return false
    if (!isCurrent() || this.frame.turnActive) return false
    const result = await this.bridge.call('set_model', { session_key: sessionKey, provider_profile: profile.name, model, session_only: true, remember: true })
    if (!isCurrent()) return false
    if (result.ok !== true) throw new Error(str(result.error) || 'Could not switch models')
    this.patch({ model: str(result.model) || model, models: profile.models, modelsError: null })
    this.loadReasoningLevels({ silent: true })
    return true
  }

  loadModels(force = false): void {
    if ((!force && this.frame.models.length) || this.frame.modelsLoading) return
    const { isCurrent } = this.captureSessionRequest()
    const native = this.nativeModelPicker(), revision = this.peek('modelCatalogRevision')
    const current = (): boolean => {
      if (revision !== this.peek('modelCatalogRevision')) return false
      if (isCurrent() && native === this.nativeModelPicker()) return true
      this.patch({ modelsLoading: false })
      return false
    }
    this.patch({ modelsLoading: true, modelsError: null, ...(native ? { models: [] } : {}) })
    void this.bridge.call('fetch_models', { for_model_selection: true }).then(result => {
      if (!current()) return
      if (result.ok === false) {
        const message = str(result.error) || 'model discovery failed'
        this.patch({ modelsLoading: false, modelsError: message })
        this.builder.push('notification', { severity: 'error', message }); this.notify(); return
      }
      const ids = native ? confirmedModelIds(result) : strArr(result.models) ?? []
      this.patch({ models: toChoices(ids, result.catalog, str(result.profile_label)), modelsLoading: false, modelsError: null })
    }).catch(error => {
      if (!current()) return
      this.patch({ modelsLoading: false, modelsError: desktopError(error) }); this.fail(error)
    })
  }

  loadProviderModels(profileName: string, force = false): void {
    const name = profileName.trim()
    if (!name || this.frame.providerModelLoading.includes(name) || (!force && this.frame.providerModels[name])) return
    this.patch({ providerModelLoading: [...this.frame.providerModelLoading, name] })
    void this.bridge.call('provider_models', { profile_name: name }).then(result => {
      const loading = this.frame.providerModelLoading.filter(e => e !== name)
      if (result.ok === false) { this.patch({ providerModelLoading: loading, providerModelWarnings: { ...this.frame.providerModelWarnings, [name]: str(result.error) || 'model discovery failed' } }); return }
      const warnings = { ...this.frame.providerModelWarnings }, warning = str(result.warning)
      if (warning) warnings[name] = warning; else delete warnings[name]
      this.patch({ providerModelLoading: loading, providerModels: { ...this.frame.providerModels, [name]: cachedModelsFromResult(result) }, providerModelWarnings: warnings })
    }).catch(error => this.patch({ providerModelLoading: this.frame.providerModelLoading.filter(e => e !== name), providerModelWarnings: { ...this.frame.providerModelWarnings, [name]: error instanceof Error ? error.message : String(error) } }))
  }

  saveModelCapabilities(profileName: string, model: string, contextLimit: number | null, maxOutputTokens: number | null): void {
    const name = profileName.trim(), id = model.trim()
    if (!name || !id) return
    void this.bridge.call('provider_model_override', { profile_name: name, model: id, context_limit: contextLimit, max_output_tokens: maxOutputTokens }).then(result => {
      if (result.ok === false) { this.builder.push('notification', { severity: 'error', message: str(result.error) || 'model capacity update refused' }); this.notify(); return }
      this.loadProviderModels(name, true)
      if (this.frame.providers.some(p => p.name === name && p.active)) this.loadModels(true)
      this.builder.push('notification', { severity: 'info', message: `model capacities updated for \`${id}\`` }); this.notify()
    }).catch(error => this.fail(error))
  }

  async saveProvider(profile: { name: string; baseUrl: string; model: string; provider?: string; apiKey?: string; responsesApi?: boolean }): Promise<string | null> {
    const name = profile.name.trim(), baseUrl = profile.baseUrl.trim(), model = profile.model.trim(), provider = profile.provider?.trim()
    const knownDefault = this.frame.providerTypes.find(t => t.name === provider)?.baseUrl ?? ''
    if (!name || (!baseUrl && !knownDefault)) {
      this.builder.push('notification', { severity: 'error', message: knownDefault ? 'name is required' : 'name and base_url are required' }); this.notify()
      return knownDefault ? 'Name is required.' : 'Name and base URL are required.'
    }
    if (this.frame.turnActive) return 'Wait for the current turn to finish before changing providers.'
    const { sessionKey, isCurrent } = this.captureSessionRequest(), external = this.externalChatAgent()
    const params: Record<string, unknown> = { name, ...(model ? { model } : {}), ...(baseUrl ? { base_url: baseUrl } : {}), ...(provider ? { provider } : {}), ...(profile.apiKey?.trim() ? { api_key: profile.apiKey.trim() } : {}), ...(typeof profile.responsesApi === 'boolean' ? { responses_api: profile.responsesApi } : {}) }
    return this.bridge.call('provider_save', params).then(async result => {
      if (result.ok === false) {
        if (isCurrent()) this.builder.push('notification', { severity: 'error', message: str(result.error) || 'provider save refused' })
        this.notify(); return str(result.error) || 'Provider save refused.'
      }
      const saved = recOf(result.profile) ?? {}
      void this.loadProviders(); this.loadModels(true)
      // An external agent only accepts its own models, so its chat is left alone.
      if (external) {
        if (isCurrent()) { this.builder.push('notification', { severity: 'info', message: `provider \`${name}\` saved for new chats; this chat stays on ${external}` }); this.notify() }
        return null
      }
      try {
        const applied = await this.bridge.call('set_model', { session_key: sessionKey, model: str(saved.model) || model, provider_profile: name })
        if (applied.ok === false) throw new Error(str(applied.error) || 'Model change was refused')
        if (isCurrent()) {
          this.patch({ model: str(applied.model) || str(saved.model) || model })
          this.builder.push('notification', { severity: 'info', message: `provider \`${name}\` saved and activated` }); this.notify()
        }
      } catch (error) { return `Provider saved, but its model could not be applied to the original chat: ${desktopError(error)}` }
      return null
    }).catch(error => { if (isCurrent()) this.fail(error); return desktopError(error) })
  }

  deleteProvider(name: string): void {
    const row = this.frame.providers.find(e => e.name === name)
    if (!row || !canRemoveProviderProfile(row) || this.frame.turnActive) return
    const { isCurrent } = this.captureSessionRequest()
    this.patch({ providerSwitchError: null })
    void this.bridge.call('provider_delete', { name }).then(result => {
      if (!isCurrent()) return
      if (result.ok === false) { this.patch({ providerSwitchError: str(result.error) || 'Could not remove the provider profile.' }); void this.loadProviders(); return }
      void this.loadProviders()
      if (!this.isExternalAcpConnected()) this.loadModels(true)
    }).catch(error => { if (isCurrent()) this.patch({ providerSwitchError: desktopError(error) }) })
  }

  loadCommands(): void {
    if (this.frame.commands.length) return
    void this.bridge.call('commands.catalog', {}).then(result => {
      const commands = (Array.isArray(result.pairs) ? result.pairs : []).flatMap(pair => {
        const entry = Array.isArray(pair) ? pair : [], name = str(entry[0]).replace(/^\//, '')
        return name ? [{ name, description: str(entry[1]) }] : []
      })
      this.patch({ commands })
    }).catch(() => {})
  }

  async completeText(text: string): Promise<CompletionHintItem[]> {
    const binding = this.frame.acpBinding, isSlashPrefix = /^\/[^\s]*$/.test(text)
    if (binding?.connected && binding.transport !== 'native') {
      const { commands, skills } = resolveExternalAcpCatalog(binding)
      const acpNames = new Set<string>([...commands.map(c => c.name.toLowerCase()), ...skills.flatMap(s => [s.name.toLowerCase(), (s.slash_command ?? s.name).replace(/^\/+/, '').toLowerCase()])])
      const matches = (needle: string, name: string, desc?: string, source?: string) => !needle || name.toLowerCase().includes(needle) || (desc?.toLowerCase().includes(needle) ?? false) || (source?.toLowerCase().includes(needle) ?? false)
      const toSkillItem = (s: typeof skills[number], badgeFallback: string): CompletionHintItem => {
        const slash = s.slash_command?.startsWith('/') ? s.slash_command : `/${s.name}`
        return { value: slash, label: slash, meta: s.description || `${binding.name} skill`, kind: 'skill', badge: s.source || badgeFallback, runtimeProvider: binding.provider }
      }
      const skillPrefix = /^\/skill\s+(.*)$/i.exec(text)
      if (skillPrefix) {
        const needle = skillPrefix[1]!.trim().toLowerCase()
        return skills.filter(s => matches(needle, s.name, s.description, s.source)).map(s => toSkillItem(s, binding.name))
      }
      if (/^\/acp\s/i.test(text)) {
        const res = await this.bridge.call('complete', { text })
        return (Array.isArray(res.completions) ? res.completions : []).flatMap(i => { const r = recOf(i), v = r ? str(r.value) : ''; return r && v ? [{ value: v, label: str(r.label) || v, meta: str(r.meta), kind: 'command' as const, badge: 'Host' }] : [] })
      }
      if (!isSlashPrefix) return []
      const needle = text.slice(1).toLowerCase()
      const acpCommands: CompletionHintItem[] = commands.filter(c => matches(needle, c.name, c.description, c.source)).map(c => ({ value: `/${c.name}`, label: `/${c.name}`, meta: c.description || `${binding.name} command`, kind: 'command', badge: c.source || binding.name, runtimeProvider: binding.provider }))
      const acpSkills: CompletionHintItem[] = skills.filter(s => matches(needle, s.name, s.description, s.source)).map(s => toSkillItem(s, 'Skill'))
      const hostItems: CompletionHintItem[] = []
      if (matches(needle, 'acp', 'Switch or manage ACP runtime', 'host')) hostItems.push({ value: '/acp', label: '/acp', meta: 'Switch or manage ACP runtime', kind: 'command', badge: 'Host' })
      if (needle.length > 0) {
        for (const h of [{ name: 'new', meta: 'Start a new conversation' }, { name: 'clear', meta: 'Clear the current conversation' }, { name: 'export', meta: 'Export conversation transcript' }]) {
          if (!acpNames.has(h.name) && matches(needle, h.name, h.meta, 'host')) hostItems.push({ value: `/${h.name}`, label: `/${h.name}`, meta: h.meta, kind: 'command', badge: 'Host' })
        }
      }
      const seen = new Set<string>()
      return [...acpCommands, ...acpSkills, ...hostItems].filter(e => { const k = `${e.kind}:${e.value.trim().toLowerCase()}`; if (seen.has(k)) return false; seen.add(k); return true })
    }
    const queries = isSlashPrefix && text !== '/skill' ? [text, '/skill ' + text.slice(1)] : [text]
    const results = await Promise.all(queries.map(q => this.bridge.call('complete', { text: q })))
    const mapped: CompletionHintItem[] = results.flatMap(r => Array.isArray(r.completions) ? r.completions : []).flatMap(raw => {
      const e = recOf(raw), v = e ? str(e.value) : ''
      return e && v ? [{ value: v, label: str(e.label) || v, meta: str(e.meta), kind: (e.category !== undefined ? 'command' : 'skill') as 'command' | 'skill' }] : []
    })
    const seen = new Set<string>()
    return [...mapped.filter(e => e.kind === 'command'), ...mapped.filter(e => e.kind === 'skill')].filter(e => {
      const k = e.kind === 'skill' ? 'skill:' + e.label.replace(/^\/+/, '').trim().toLowerCase() : 'cmd:' + e.value.trim().toLowerCase()
      if (seen.has(k)) return false; seen.add(k); return true
    })
  }

  chooseWorkspace(): Promise<void> {
    return this.requestWorkspace(async () => {
      if (!this.bridge.chooseWorkspace) throw new Error('This host cannot open a workspace folder.')
      const picked = await this.bridge.chooseWorkspace()
      if (typeof picked === 'string' && picked) setThreadInboxState(c => unhideWorkspaceInState(c, picked))
    })
  }
  openWorkspaceWindow(directory?: string): Promise<void> {
    return this.requestWorkspace(async () => {
      if (!this.bridge.openWorkspaceWindow) throw new Error('This desktop build cannot open additional windows. Relaunch the updated app.')
      if (directory) setThreadInboxState(c => unhideWorkspaceInState(c, directory))
      await this.bridge.openWorkspaceWindow(directory)
    })
  }
  canLocateFolder(): boolean { return typeof window !== 'undefined' && Boolean(window.xerxes?.relocateWorkspace) && !this.frame.storageScope?.startsWith('ssh:') }
  /** Ask where this thread's folder is now. The host reloads the thread there. */
  async locateFolder(): Promise<string> {
    try { await this.bridge.relocateWorkspace?.(this.frame.cwd); return '' }
    catch (error) { return desktopError(error) }
  }
  /** The same for a project picked from the workspace menu. */
  locateWorkspace(cwd: string): Promise<void> {
    return this.requestWorkspace(async () => { if (await this.bridge.relocateWorkspace?.(cwd)) void this.refreshSessions() })
  }
  enterWorkspace(cwd: string): Promise<void> {
    if (!cwd) return Promise.resolve()
    setThreadInboxState(c => unhideWorkspaceInState(c, cwd))
    return this.requestWorkspace(async () => { if (!this.bridge.useWorkspace) throw new Error('This host cannot switch workspace folders.'); await this.bridge.useWorkspace(cwd) })
  }
  removeWorkspace(cwd: string): Promise<void> {
    const clean = normalizeWorkspacePath(cwd)
    if (!clean) return Promise.resolve()
    setThreadInboxState(c => hideWorkspaceInState(c, clean))
    return this.requestWorkspace(async () => {
      const remaining = this.bridge.removeWorkspace ? await this.bridge.removeWorkspace(clean) : (this.frame.workspaceDirectories ?? []).filter(d => normalizeWorkspacePath(d) !== clean)
      this.patch({ workspaceDirectories: remaining })
      if (normalizeWorkspacePath(this.frame.cwd) === clean) {
        const fallback = remaining.find(d => normalizeWorkspacePath(d) !== clean)
        if (fallback && this.bridge.useWorkspace) { setThreadInboxState(c => unhideWorkspaceInState(c, fallback)); await this.bridge.useWorkspace(fallback) }
      }
    })
  }
  restoreWorkspace(cwd: string): Promise<void> {
    const clean = normalizeWorkspacePath(cwd)
    if (!clean) return Promise.resolve()
    setThreadInboxState(c => unhideWorkspaceInState(c, clean))
    return this.requestWorkspace(async () => {
      const directories = this.bridge.restoreWorkspace ? await this.bridge.restoreWorkspace(clean) : [...new Set([...(this.frame.workspaceDirectories ?? []), clean])]
      this.patch({ workspaceDirectories: directories })
    })
  }
  removeRemoteHost(alias: string): Promise<void> {
    const clean = alias.trim()
    if (!clean) return Promise.resolve()
    return this.requestWorkspace(async () => { if (!this.bridge.remote) throw new Error('This host cannot remove SSH workspaces.'); await this.bridge.remote('remove', { alias: clean }); await this.refreshContexts() })
  }
  clearWorkspaceError(): void { this.patch({ workspaceError: null }) }

  private async requestWorkspace(action: () => Promise<void>): Promise<void> {
    if (this.frame.workspaceBusy) return
    this.patch({ wsMenuOpen: false, workspaceBusy: true, workspaceError: null })
    try { await action() } catch (error) { this.patch({ workspaceError: desktopError(error) }) }
    finally { this.patch({ workspaceBusy: false }) }
  }

  private captureSessionRequest(): { sessionKey: string; isCurrent: () => boolean } {
    const sessionKey = this.sessionKey, sessionId = this.peek('currentId'), navigation = this.sessionNavigationVersion
    return { sessionKey, isCurrent: () => this.sessionKey === sessionKey && this.peek('currentId') === sessionId && this.sessionNavigationVersion === navigation }
  }

  pickModel(modelId: string): void {
    if (!modelId || this.frame.turnActive) return
    const { sessionKey, isCurrent } = this.captureSessionRequest()
    void this.bridge.call('slash', { command: `/model ${modelId}`, session_key: sessionKey }).then(result => {
      if (!isCurrent()) return
      if (result.ok === false) { this.builder.push('notification', { severity: 'error', message: str(result.error) || 'model change rejected' }); this.notify(); return }
      const applied = str(result.model)
      if (applied) this.patch({ model: applied })
      this.loadReasoningLevels({ silent: true })
    }).catch(error => { if (isCurrent()) this.fail(error) })
  }

  selectProvider(name: string): void {
    if (this.frame.turnActive || this.frame.providerSwitching) return
    const target = this.frame.providers.find(r => r.name === name)
    if (!target || target.active) return
    if (runsOnThisComputer(this.frame, target)) { this.useLocalProvider(name); return }
    const { isCurrent } = this.captureSessionRequest()
    this.patch({ providerSwitching: name, providerSwitchError: null })
    void this.bridge.call('provider_select', { name }).then(result => {
      if (result.ok === false) { this.patch({ providerSwitchError: str(result.error) || 'Provider switch was refused. Select a provider to retry.' }); return }
      if (isCurrent() && target.model && !this.externalChatAgent()) this.patch({ model: target.model })
      void this.loadProviders(); this.loadModels(true)
    }).catch(error => this.patch({ providerSwitchError: desktopError(error) })).finally(() => this.patch({ providerSwitching: null }))
  }

  private switchRemoteProvider(name: string, action: 'provider-use-host' | 'provider-use-local', fallbackErr: string): void {
    if (this.frame.turnActive || this.frame.providerSwitching || !window.xerxes.remote) return
    this.patch({ providerSwitching: name, providerSwitchError: null })
    void window.xerxes.remote(action, { profile: name }).then(result => {
      const row = recOf(result) ?? {}
      if (row.ok === false) { this.patch({ providerSwitchError: str(row.error) || fallbackErr }); return }
      this.refreshProviderRelay(); void this.loadProviders(); this.loadModels(true)
    }).catch(error => this.patch({ providerSwitchError: desktopError(error) })).finally(() => this.patch({ providerSwitching: null }))
  }
  useHostProvider(name: string): void { this.switchRemoteProvider(name, 'provider-use-host', 'Could not run that provider on the host.') }
  useLocalProvider(name: string): void { this.switchRemoteProvider(name, 'provider-use-local', 'Could not use that provider on this computer.') }

  setPlanMode(next: boolean): Promise<boolean> {
    const { sessionKey, isCurrent } = this.captureSessionRequest()
    return this.bridge.call('set_plan_mode', { session_key: sessionKey, enabled: next }).then(result => {
      if (!isCurrent()) return result.ok !== false
      if (result.ok === false) { this.fail(new Error(str(result.error) || 'plan mode refused')); return false }
      this.patch({ planMode: next }); return true
    }).catch(error => { if (isCurrent()) this.fail(error); return false })
  }

  private acpPlanModePair(): { readonly planId: string; readonly defaultId: string; readonly isPlan: boolean } | null {
    const b = this.frame.acpBinding
    if (!b?.connected || b.transport === 'native' || !b.modes?.length) return null
    const planMode = b.modes.find(m => m.id.toLowerCase() === 'plan') ?? b.modes.find(m => m.id.toLowerCase() === 'planning')
    if (!planMode) return null
    const defaultMode = b.modes.find(m => m.id.toLowerCase() === 'default') ?? b.modes.find(m => m.id !== planMode.id)
    return defaultMode ? { planId: planMode.id, defaultId: defaultMode.id, isPlan: (b.current_mode ?? '').toLowerCase() === planMode.id.toLowerCase() } : null
  }

  togglePlanMode(): void { const p = this.acpPlanModePair(); if (p) void this.setAcpMode(p.isPlan ? p.defaultId : p.planId); else void this.setPlanMode(!this.frame.planMode) }

  private relayPending = false
  private relayAgain = false
  refreshProviderRelay(): void {
    if (!this.frame.storageScope?.startsWith('ssh:') || !window.xerxes.remote) { if (this.frame.providerRelay) this.patch({ providerRelay: null }); return }
    if (this.relayPending) { this.relayAgain = true; return }
    this.relayPending = true
    void window.xerxes.remote('provider-activity', {}).then(v => this.patch({ providerRelay: providerRelayView(v) })).catch(() => undefined).finally(() => {
      this.relayPending = false
      if (this.relayAgain) { this.relayAgain = false; this.refreshProviderRelay() }
    })
  }

  async appUpdateAction(action: 'check' | 'install' | 'skip' | 'dismiss' | 'open-release'): Promise<void> {
    try { const s = await this.bridge.appUpdate?.(action); if (s !== undefined) this.patch({ appUpdate: appUpdateView(s) }) }
    catch (error) { this.patch({ appUpdate: { phase: 'error', message: desktopError(error) } }) }
  }

  toggleDelegationMenu(): void { this.patch({ delegationMenuOpen: !this.frame.delegationMenuOpen, modelMenuOpen: false, pickerOpen: false, reasoningPickerOpen: false }) }
  closeDelegationMenu(): void { this.patch({ delegationMenuOpen: false }) }

  private harnessRequest = 0
  async setHarnessMode(mode: HarnessMode): Promise<void> {
    const { connection, currentId, harnessMode, harnessModePending, acpConnecting, savedAcpBinding } = this.frame
    if (connection !== 'online' || !currentId || !harnessMode || harnessModePending || acpConnecting ||
        this.isExternalAcpConnected() || (savedAcpBinding && savedAcpBinding.transport !== 'native')) return
    // Choosing the effective default explicitly pins it for this chat, even across model changes.
    const { sessionKey, isCurrent } = this.captureSessionRequest(), request = ++this.harnessRequest
    this.patch({ harnessModePending: true, harnessModeError: null })
    try {
      const result = await this.bridge.call('set_harness_mode', { session_key: sessionKey, harness_mode: mode })
      if (request !== this.harnessRequest || !isCurrent()) return
      if (result.ok !== true || result.harness_mode !== mode) throw new Error(str(result.error) || 'The runtime did not confirm the harness mode.')
      this.patch({ harnessMode: mode })
    } catch (error) {
      if (request === this.harnessRequest && isCurrent()) this.patch({ harnessModeError: desktopError(error) })
    } finally {
      if (request === this.harnessRequest) this.patch({ harnessModePending: false })
    }
  }

  async setDelegationMode(mode: 'off' | 'auto' | 'eager'): Promise<void> {
    const previous = this.frame.delegationMode, sessionKey = this.sessionKey
    this.patch({ delegationMode: mode, delegationMenuOpen: false })
    try {
      const result = await this.bridge.call('slash', { command: `/delegate ${mode}` })
      if (result.ok !== true && this.sessionKey === sessionKey) { this.patch({ delegationMode: previous }); this.fail(new Error(str(result.error) || 'The runtime did not accept the agents setting')) }
    } catch (error) { if (this.sessionKey === sessionKey) { this.patch({ delegationMode: previous }); this.fail(error) } }
  }

  // ── Overlay + tab actions ────────────────────────────────────────────

  setTab(tab: WorkspaceTab): void { this.patch({ tab }) }
  openChange(path: string): void { this.patch({ tab: 'changes', changesFocus: { path, at: Date.now() } }) }

  private canLeaveSettings(): boolean {
    return !this.frame.settingsOpen || this.frame.settingsTab !== 'personalization' || allowProfileNavigation()
  }
  openSettings(tab?: SettingsTab): void {
    if (tab && tab !== this.frame.settingsTab && !this.canLeaveSettings()) return
    this.patch({ settingsOpen: true, paletteOpen: false, ...(tab ? { settingsTab: tab } : {}) })
    this.loadModels(); void this.loadProviders(); void this.loadRunMode(); void this.loadAgentPresets()
    if (tab === 'models') void this.loadLocalSetup()
    if (tab === 'channels') this.loadChannels()
    if (tab === 'terminals') this.loadTerminals()
  }
  closeSettings(): void { if (this.canLeaveSettings()) this.patch({ settingsOpen: false }) }
  setSettingsTab(tab: SettingsTab): void {
    if (tab !== this.frame.settingsTab && !this.canLeaveSettings()) return
    this.patch({ settingsTab: tab })
    if (tab === 'agents') void this.loadAgentPresets()
    if (tab === 'models') { this.loadModels(); void this.loadProviders(); void this.loadRunMode(); void this.loadLocalSetup() }
    if (tab === 'channels') this.loadChannels()
    if (tab === 'terminals') this.loadTerminals()
  }
  togglePalette(): void { this.patch({ paletteOpen: !this.frame.paletteOpen }); this.loadModels(); this.loadCommands() }
  closePalette(): void { this.patch({ paletteOpen: false }) }
  openPicker(): void { if (!this.canLeaveSettings()) return; this.patch({ pickerOpen: true, settingsOpen: false, paletteOpen: false, modelMenuOpen: false }); this.loadModels() }
  closePicker(): void { this.patch({ pickerOpen: false }) }
  syncBranch(branch: string | null | undefined): void { const clean = typeof branch === 'string' ? branch.trim() : ''; if (clean !== this.frame.branch) this.patch({ branch: clean }) }

  private branchRefreshPending = false
  private supportsGitBranch = true

  async refreshBranch(): Promise<void> {
    if (this.branchRefreshPending || this.frame.connection !== 'online' || !this.frame.cwd) return
    const { sessionKey, isCurrent } = this.captureSessionRequest()
    this.branchRefreshPending = true
    try {
      if (this.supportsGitBranch) {
        try {
          const result = await this.bridge.call('git.branch', { session_key: sessionKey })
          if (!isCurrent()) return
          if (result.ok !== false && typeof result.branch === 'string') { this.syncBranch(result.branch); return }
          if (result.code === 'git-unknown-method' || /unknown git method/i.test(str(result.error))) this.supportsGitBranch = false
          else return
        } catch { this.supportsGitBranch = false }
      }
      const status = await this.bridge.call('git.status', { session_key: sessionKey })
      if (!isCurrent() || status.ok === false || !('repository' in status)) return
      const repo = recOf(status.repository)
      if (repo) this.syncBranch(typeof repo.branch === 'string' ? repo.branch : '')
      else if (status.repository === null) this.syncBranch('')
    } catch { /* ignore outside git repo */ }
    finally { this.branchRefreshPending = false }
  }

  loadReasoningLevels(options: { readonly silent?: boolean } = {}): void {
    const silent = options.silent === true
    if (silent && this.frame.connection !== 'online') return
    const { sessionKey, isCurrent } = this.captureSessionRequest()
    if (!silent) this.patch({ reasoningLoading: true })
    void this.bridge.call('reasoning_levels', { session_key: sessionKey }).then(result => {
      if (!isCurrent()) return
      if (result.ok === false) {
        if (!silent) { this.builder.push('notification', { severity: 'error', message: str(result.error) || 'reasoning levels unavailable' }); this.patch({ reasoningLoading: false }); this.notify() }
        return
      }
      const levels = (Array.isArray(result.levels) ? result.levels : []).flatMap(e => { const r = recOf(e), eff = r ? str(r.effort) : ''; return r && eff ? [{ effort: eff, description: str(r.description) }] : [] })
      const current = str(result.current)
      this.patch({ ...(!silent ? { reasoningLoading: false } : {}), reasoningLevels: levels, reasoningDefault: str(result.default), reasoningNote: str(result.note), ...(current ? { reasoningEffort: current } : {}) })
    }).catch(error => { if (isCurrent() && !silent) { this.patch({ reasoningLoading: false }); this.fail(error) } })
  }

  openReasoningPicker(): void { if (!this.canLeaveSettings()) return; this.patch({ reasoningPickerOpen: true, settingsOpen: false, paletteOpen: false, pickerOpen: false, modelMenuOpen: false, wsMenuOpen: false }); this.loadReasoningLevels({ silent: false }) }
  closeReasoningPicker(): void { this.patch({ reasoningPickerOpen: false }) }
  toggleReasoningPicker(): void { if (this.frame.reasoningPickerOpen) this.closeReasoningPicker(); else this.openReasoningPicker() }

  pickReasoning(effort: string): void {
    const { sessionKey, isCurrent } = this.captureSessionRequest(), trimmed = effort.trim()
    this.patch({ reasoningPickerOpen: false })
    if (!trimmed) return
    void this.bridge.call('slash', { command: `/thinking ${trimmed}`, session_key: sessionKey }).then(result => {
      if (!isCurrent()) return
      if (result.ok === false) { this.builder.push('notification', { severity: 'error', message: str(result.error) || 'reasoning effort rejected' }); this.notify(); return }
      const applied = str(result.reasoning_effort)
      if (applied) this.patch({ reasoningEffort: applied })
    }).catch(error => { if (isCurrent()) this.fail(error) })
  }

  togglePicker(): void { this.patch({ pickerOpen: !this.frame.pickerOpen, modelMenuOpen: false }); this.loadModels() }
  toggleModelMenu(): void { this.patch({ modelMenuOpen: !this.frame.modelMenuOpen, pickerOpen: false, reasoningPickerOpen: false, paletteOpen: false, wsMenuOpen: false, contextMenuOpen: false }) }
  closeModelMenu(): void { this.patch({ modelMenuOpen: false }) }

  toggleContextMenu(): void {
    if (this.frame.contextMenuOpen) { this.patch({ contextMenuOpen: false }); return }
    const { sessionKey, isCurrent } = this.captureSessionRequest()
    this.patch({ contextMenuOpen: true, modelMenuOpen: false, pickerOpen: false, reasoningPickerOpen: false, paletteOpen: false, wsMenuOpen: false, contextBreakdownLoading: true })
    void this.bridge.call('context_breakdown', { session_key: sessionKey }).then(result => {
      if (!isCurrent()) return
      if (result.ok === false) { this.patch({ contextBreakdownLoading: false, contextBreakdown: null }); return }
      this.patch({ contextBreakdownLoading: false, contextBreakdown: { systemPromptTokens: Math.max(0, num(result.system_prompt_tokens) ?? 0), toolsTokens: Math.max(0, num(result.tools_tokens) ?? 0), messagesTokens: Math.max(0, num(result.messages_tokens) ?? 0), totalTokens: Math.max(0, num(result.total_tokens) ?? 0), contextLimit: Math.max(0, num(result.context_limit) ?? 0) } })
    }).catch(() => { if (isCurrent()) this.patch({ contextBreakdownLoading: false, contextBreakdown: null }) })
  }
  closeContextMenu(): void { this.patch({ contextMenuOpen: false }) }
  toggleWorkspaceMenu(): void { if (this.frame.wsMenuOpen) this.closeWorkspaceMenu(); else this.openWorkspaceMenu() }
  openWorkspaceMenu(intent: 'switch' | 'new-thread' = 'switch'): void { this.patch({ wsMenuOpen: true, wsMenuIntent: intent, paletteOpen: false, pickerOpen: false }) }
  closeWorkspaceMenu(): void { this.patch({ wsMenuOpen: false }) }

  async selectWorkspace(choice?: { cwd: string; contextId?: number }): Promise<void> {
    const { wsMenuOpen, wsMenuIntent } = this.frame
    if (!wsMenuOpen) return
    this.closeWorkspaceMenu()
    if (wsMenuIntent !== 'new-thread') {
      if (!choice) return this.chooseWorkspace()
      return choice.contextId === undefined ? this.enterWorkspace(choice.cwd) : this.activateContext(choice.contextId)
    }
    if (!isBlankTask(this.frame)) return
    const contextId = choice?.contextId
    const options = this.newThreadOptions()
    return contextId === undefined ? this.openFreshWorkspace(choice?.cwd, options) : this.openFreshWorkspace(undefined, { ...options, contextId })
  }

  chooseTaskFolder(draft: TaskTemplate): Promise<void> { return this.openFreshWorkspace(undefined, { draft }) }
  setStreamThinking(value: boolean): void { this.patch({ streamThinking: value }); writeStreamThinking(value) }

  openTaskModal(template?: TaskTemplate): void {
    if (this.frame.turnActive) { this.patch({ workspaceError: 'Finish or stop the current task before starting a new one.' }); return }
    if (this.frame.connection !== 'online') { this.patch({ workspaceError: 'Not connected to this workspace yet.' }); return }
    this.patch({ taskModalOpen: true, taskTemplate: template ?? null, workspaceError: null, paletteOpen: false, wsMenuOpen: false, sessionMenu: null })
    void this.loadAgentPresets(); this.loadModels()
  }
  closeTaskModal(): void { this.patch({ taskModalOpen: false, taskTemplate: null }) }

  async startTask(objective: string, planFirst: boolean, agentPreset?: string, model?: string): Promise<void> {
    if (this.frame.turnActive || this.frame.connection !== 'online') return
    if (this.voicePinned || this.factoryPinned) {
      await this.openFreshWorkspace(this.frame.cwd, { draft: { kind: 'template', objective, planFirst,
        agentPreset: agentPreset || 'default', model: model ?? '' } })
      return
    }
    this.patch({ error: null })
    if (!await this.beginFreshTask(agentPreset)) return
    const { sessionKey, isCurrent } = this.captureSessionRequest()
    try {
      if (model) {
        const result = await this.bridge.call('slash', { session_key: sessionKey, command: `/model ${model}` })
        if (!isCurrent()) return
        if (result.ok === false) throw new Error(str(result.error) || 'Model change rejected')
        this.patch({ model: str(result.model) || model })
      }
      if (planFirst !== this.frame.planMode) {
        const result = await this.bridge.call('set_plan_mode', { session_key: sessionKey, enabled: planFirst })
        if (!isCurrent()) return
        if (result.ok === false) throw new Error(str(result.error) || 'Plan mode could not be enabled')
        this.patch({ planMode: planFirst })
      }
      this.closeTaskModal()
      const text = objective.trim()
      if (text) await this.submit(text)
    } catch (error) { if (isCurrent()) this.fail(error) }
  }

  openSessionMenu(row: { id: string; key: string; title: string }, x: number, y: number): void {
    const vw = typeof window === 'object' && Number.isFinite(window.innerWidth) && window.innerWidth > 0 ? window.innerWidth : 4000
    const vh = typeof window === 'object' && Number.isFinite(window.innerHeight) && window.innerHeight > 0 ? window.innerHeight : 4000
    this.patch({ sessionMenu: { id: row.id, key: row.key, title: row.title, x: Math.min(Math.max(0, x), Math.max(0, vw - 232)), y: Math.min(Math.max(0, y), Math.max(0, vh - 150)) }, wsMenuOpen: false })
  }
  closeSessionMenu(): void { this.patch({ sessionMenu: null }) }

  async renameSession(key: string, title: string): Promise<void> {
    const clean = title.trim(), anchor = this.frame.sessionMenu
    if (anchor?.pending) return
    if (!clean) { this.closeSessionMenu(); return }
    const pending = anchor ? { ...anchor, title: clean, renaming: true, pending: true, error: '' } : null
    if (pending) this.patch({ sessionMenu: pending })
    try {
      await desktopCall(this.bridge, key, 'session.title', { title: clean })
      if (this.frame.sessionMenu === pending) this.closeSessionMenu()
      this.refreshSessions()
    } catch (error) {
      if (pending && this.frame.sessionMenu === pending) this.patch({ sessionMenu: { ...pending, pending: false, error: desktopError(error) } })
      else if (!anchor) this.fail(new Error(`Rename failed: ${desktopError(error)}`))
    }
  }

  async deleteSession(id: string): Promise<void> {
    const anchor = this.frame.sessionMenu
    if (anchor?.pending) return
    const pending = anchor ? { ...anchor, pending: true, error: '' } : null
    if (pending) this.patch({ sessionMenu: pending })
    try {
      const result = await this.bridge.call('session.delete', { session_id: id })
      if (result.ok === false) throw new Error(str(result.error) || 'The chat could not be deleted')
      if (!pending || this.frame.sessionMenu === pending) this.patch({ sessionMenu: null })
      if (id === this.frame.currentId && this.frame.connection === 'online') await this.beginFreshTask()
      this.refreshSessions()
    } catch (error) {
      if (pending && this.frame.sessionMenu === pending) this.patch({ sessionMenu: { ...pending, pending: false, error: desktopError(error) } })
      else this.fail(new Error(`Delete failed: ${desktopError(error)}`))
    }
  }

  async exportSessionTranscript(key: string): Promise<void> {
    this.patch({ sessionMenu: null })
    try { await this.downloadSessionTranscript(key) } catch (error) { this.fail(new Error(`export failed: ${String(error)}`)) }
  }

  async downloadSessionTranscript(key: string): Promise<void> {
    if (typeof document === 'undefined') throw new Error('Transcript downloads require a desktop or browser window')
    const result = await desktopCall(this.bridge, key, 'session.status')
    const record = (this.sessionOf(result) ?? result) as unknown as ExportSession
    const anchor = document.createElement('a')
    anchor.href = URL.createObjectURL(new Blob([sessionToMarkdown(record)], { type: 'text/markdown' }))
    anchor.download = `${(str(record.title) || str(record.id) || 'session').replace(/[^\w-]+/g, '-').slice(0, 64) || 'session'}.md`
    document.body.appendChild(anchor); anchor.click(); anchor.remove()
    setTimeout(() => URL.revokeObjectURL(anchor.href), 5_000)
  }

  async undoChanges(path: string | null): Promise<void> {
    try {
      const result = await this.bridge.call('changes.undo', { session_key: this.sessionKey, ...(path ? { path } : {}) })
      if (result.ok === false && !Array.isArray(result.results)) { this.builder.push('notification', { severity: 'error', message: str(result.error) || 'undo failed' }); this.notify(); return }
      const results = Array.isArray(result.results) ? result.results : []
      const undone = new Set(results.filter(r => recOf(r)?.ok === true).map(r => str((r as Record<string, unknown>).path)))
      const failures = results.filter(r => { const rec = recOf(r); return rec && rec.ok !== true })
      this.patch({ changes: this.frame.changes.filter(c => !undone.has(c.path)) })
      const reverted = typeof result.reverted === 'number' ? result.reverted : 0
      if (failures.length) this.builder.push('notification', { severity: 'error', message: `Undo refused: ${str((failures[0] as Record<string, unknown>).error) || 'unknown refusal'}` })
      else if (reverted > 0) this.builder.push('notification', { severity: 'info', message: `Undid ${reverted} edit${reverted === 1 ? '' : 's'}${path ? ` in ${path}` : ''}` })
      this.notify()
    } catch (error) { this.fail(error) }
  }

  async createWorktree(name: string, draft?: TaskTemplate): Promise<void> {
    const { isCurrent } = this.captureSessionRequest()
    try {
      const result = await this.bridge.call('workspace.worktree', { action: 'create', name })
      if (!isCurrent()) return
      if (result.ok === false) throw new Error(str(result.error) || 'Worktree refused')
      const path = str(result.path)
      if (!path) throw new Error('The new worktree has no workspace path.')
      await this.openFreshWorkspace(path, draft ? { draft } : isBlankTask(this.frame) ? this.newThreadOptions() : {})
    } catch (error) { if (isCurrent()) this.patch({ workspaceError: desktopError(error) }) }
  }

  /** The agent this chat belongs to when that is not Xerxes, connected or only saved. */
  private externalChatAgent(): string | null {
    const binding = [this.frame.acpBinding, this.frame.savedAcpBinding].find(b => b && b.transport !== 'native')
    return binding?.name ?? null
  }

  private isExternalAcpConnected(): boolean { return Boolean(this.frame.acpBinding?.connected && this.frame.acpBinding.transport !== 'native') }
  private isAntigravityConnected(): boolean { return Boolean(this.frame.acpBinding?.connected && this.frame.acpBinding.provider === 'antigravity') }

  retryFailed(): void {
    const failed = this.frame.failed
    if (!failed) return
    this.failure = null
    this.patch({ failed: null, turnFailed: false, tab: 'activity' })
    if (this.isExternalAcpConnected() || Boolean(this.frame.savedAcpBinding && this.frame.savedAcpBinding.transport !== 'native')) { void this.submit('Continue'); return }
    void this.submit(`Continue. Your previous reply was cut off by an error (${failed.error.slice(0, 300)}). Pick up where you stopped; do not repeat steps that already finished.`, 'Continue')
  }

  async retryCompaction(): Promise<void> {
    const key = this.sessionKey, failed = this.frame.failed
    if (!failed || this.frame.turnActive) return
    try {
      const result = await this.bridge.call('slash', { session_key: key, command: '/compact' })
      if (key !== this.sessionKey || this.frame.failed !== failed) return
      if (result.ok !== true) throw new Error(str(result.error) || str(result.output) || 'Compaction failed')
      this.resolveFailure()
      this.builder.push('notification', { severity: 'info', message: str(result.output) || 'Conversation compacted. You can now continue the task.' }); this.notify()
    } catch (error) {
      if (key !== this.sessionKey || this.frame.failed !== failed) return
      this.failure = { ...failed, error: `Automatic context compaction failed: ${error instanceof Error ? error.message : String(error)}. Original conversation retained.` }
      this.patch({ failed: this.failure })
    }
  }
  resolveFailure(): void { this.failure = null; this.patch({ failed: null, turnFailed: false }) }

  async rewindToMessage(target?: { readonly messageIndex?: number; readonly text?: string; readonly inclusive?: boolean }): Promise<{ readonly ok: boolean; readonly error?: string; readonly restoredPrompt?: string; readonly externalAcp?: boolean; readonly superseded?: boolean }> {
    if (this.frame.turnActive) return { ok: false, error: 'Stop the active turn before rewinding.' }
    if (this.openingSession) return { ok: false, superseded: true }
    const key = this.sessionKey, { isCurrent } = this.captureSessionRequest()
    try {
      const result = await this.bridge.call('session.rewind', { session_key: key, ...(target?.messageIndex !== undefined ? { message_index: target.messageIndex } : {}), ...(target?.text ? { match_text: target.text } : {}), ...(target?.inclusive !== undefined ? { inclusive: target.inclusive } : {}) })
      if (!isCurrent()) return { ok: false, superseded: true }
      if (result.ok !== true) return { ok: false, error: str(result.error) || 'Could not rewind this conversation.' }
      this.failure = null; this.lastUser = ''
      const session = recOf(result.session)
      if (session) this.adoptHistory(session, false)
      else if (this.frame.currentId) await this.openSession(this.frame.currentId)
      this.patch({ failed: null, turnFailed: false, error: null }); this.notify(); void this.refreshSessions()
      const restoredPrompt = typeof result.restored_prompt === 'string' && result.restored_prompt.trim() ? result.restored_prompt : undefined
      return { ok: true, ...(restoredPrompt !== undefined ? { restoredPrompt } : {}), ...(result.external_acp === true ? { externalAcp: true } : {}) }
    } catch (error) { return isCurrent() ? { ok: false, error: desktopError(error) } : { ok: false, superseded: true } }
  }

  async listImportableExternalSessions(params: { readonly runtime?: string; readonly allProjects?: boolean; readonly query?: string; readonly limit?: number } = {}): Promise<{ readonly ok: boolean; readonly error?: string; readonly cwd?: string; readonly sessions: readonly ExternalImportableSessionRow[]; readonly runtimes: readonly ExternalImportableRuntimeSummary[] }> {
    try {
      const result = await this.bridge.call('acp.importable_sessions', { ...(this.frame.cwd ? { cwd: this.frame.cwd } : {}), ...(params.runtime ? { runtime: params.runtime } : {}), ...(params.allProjects ? { all_projects: true } : {}), ...(params.query ? { query: params.query } : {}), ...(params.limit !== undefined ? { limit: params.limit } : {}) })
      if (result.ok === false) return { ok: false, error: str(result.error) || 'Could not list external runtime chats.', sessions: [], runtimes: [] }
      const sessions: ExternalImportableSessionRow[] = []
      for (const item of Array.isArray(result.sessions) ? result.sessions : []) {
        const r = recOf(item), id = r ? str(r.id) : '', runtimeId = r ? str(r.runtime_id) : ''
        if (!r || !id || !runtimeId) continue
        sessions.push({
          id, runtimeId, runtimeName: str(r.runtime_name) || runtimeId, provider: parseAcpProvider(r.provider), title: str(r.title) || `${runtimeId} ${id.slice(0, 8)}`, cwd: str(r.cwd), updatedAt: str(r.updated_at),
          ...(str(r.preview) ? { preview: str(r.preview) } : {}), ...(str(r.model) ? { model: str(r.model) } : {}), ...(str(r.thought_level) ? { thoughtLevel: str(r.thought_level) } : {}),
          ...(typeof r.turn_count === 'number' ? { turnCount: r.turn_count } : {}), ...(typeof r.message_count === 'number' ? { messageCount: r.message_count } : {}), ...(str(r.source) ? { source: str(r.source) } : {}), ...(r.already_imported === true ? { alreadyImported: true } : {}),
        })
      }
      const runtimes: ExternalImportableRuntimeSummary[] = []
      for (const item of Array.isArray(result.runtimes) ? result.runtimes : []) {
        const r = recOf(item), id = r ? str(r.id) : ''
        if (r && id) runtimes.push({ id, name: str(r.name) || id, provider: parseAcpProvider(r.provider), available: r.available === true, count: typeof r.count === 'number' ? r.count : 0 })
      }
      const cwd = str(result.cwd)
      return { ok: true, ...(cwd ? { cwd } : {}), sessions, runtimes }
    } catch (error) { return { ok: false, error: desktopError(error), sessions: [], runtimes: [] } }
  }

  async importExternalSession(params: { readonly runtimeId: string; readonly externalSessionId: string; readonly cwd?: string; readonly title?: string; readonly source?: string; readonly connect?: boolean }): Promise<{ readonly ok: boolean; readonly error?: string; readonly sessionId?: string; readonly title?: string; readonly importedTurns?: number; readonly connected?: boolean; readonly warning?: string }> {
    try {
      const result = await this.bridge.call('acp.import_session', { runtime_id: params.runtimeId, external_session_id: params.externalSessionId, ...(params.cwd ? { cwd: params.cwd } : this.frame.cwd ? { cwd: this.frame.cwd } : {}), ...(params.title ? { title: params.title } : {}), ...(params.source ? { source: params.source } : {}), ...(params.connect !== undefined ? { connect: params.connect } : {}) })
      if (result.ok !== true) return { ok: false, error: str(result.error) || 'Could not import chat from external runtime.' }
      const sessionId = str(result.session_id), title = str(result.title), importedCwd = str(result.cwd)
      await this.refreshSessions()
      if (sessionId) {
        const cleanCwd = (v: string) => v.replace(/\/+$/, '') || '/'
        const switchesWorkspace = Boolean(importedCwd && this.frame.cwd && cleanCwd(importedCwd) !== cleanCwd(this.frame.cwd))
        this.patch({ error: null })
        await this.openSession(sessionId, { id: sessionId, key: str(result.session_key) || sessionId, kind: 'main', title: title || sessionId, status: 'idle', age: 'now', current: false, turns: typeof result.imported_turns === 'number' ? result.imported_turns : 0, messages: typeof result.imported_messages === 'number' ? result.imported_messages : 0, cwd: importedCwd || this.frame.cwd, untitled: false })
        if (!switchesWorkspace && this.frame.error && this.frame.currentId !== sessionId) return { ok: false, error: this.frame.error }
      }
      return { ok: true, ...(sessionId ? { sessionId } : {}), ...(title ? { title } : {}), ...(typeof result.imported_turns === 'number' ? { importedTurns: result.imported_turns } : {}), ...(typeof result.connected === 'boolean' ? { connected: result.connected } : {}), ...(str(result.warning) ? { warning: str(result.warning) } : {}) }
    } catch (error) { return { ok: false, error: desktopError(error) } }
  }

  loadSkillSuggestions(): void {
    void this.bridge.call('skill_suggestions', { session_key: this.sessionKey }).then(r => {
      if (r.ok !== false) this.patch({ skillSuggestions: (Array.isArray(r.suggestions) ? r.suggestions : []).map(skillSuggestionOf).filter((x): x is SkillSuggestion => x !== null) })
    }).catch(() => {})
  }
  loadCreatorTrace(): void {
    void this.bridge.call('creator_trace', { session_key: this.sessionKey }).then(r => {
      if (r.ok !== false) this.patch({ creatorTrace: (Array.isArray(r.trace) ? r.trace : []).map(creatorTraceOf).filter((x): x is CreatorTrace => x !== null) })
    }).catch(() => {})
  }
  clearAgentPresetError(): void { this.patch({ agentPresetsError: null }) }

  private async presetCall(method: string, params: Record<string, unknown>, fallbackErr: string, reload = true): Promise<Record<string, unknown> | null> {
    this.patch({ agentPresetsError: null })
    try {
      const result = await this.bridge.call(method, params)
      if (result.ok === false) throw new Error(str(result.error) || fallbackErr)
      if (reload) await this.loadAgentPresets()
      return result
    } catch (error) { this.patch({ agentPresetsError: desktopError(error) }); return null }
  }
  async loadAgentPresets(): Promise<void> {
    const r = await this.presetCall('agentPreset.list', {}, 'could not load agent presets', false)
    if (r) this.patch({ agentPresets: agentPresetsFromResult(r) })
  }
  async setDefaultAgentPreset(id: string): Promise<void> { await this.presetCall('agentPreset.setDefault', { agent_preset: id }, 'could not set default agent preset') }
  async copyAgentPreset(from: string, id: string, name?: string): Promise<boolean> { return (await this.presetCall('agentPreset.copy', { from, agent_preset: id, ...(name?.trim() ? { name: name.trim() } : {}) }, 'could not duplicate agent preset')) !== null }
  async removeAgentPreset(id: string): Promise<void> { await this.presetCall('agentPreset.remove', { agent_preset: id }, 'could not remove agent preset') }
  async readAgentPreset(id: string): Promise<string> {
    const r = await this.bridge.call('agentPreset.read', { agent_preset: id })
    if (r.ok === false) throw new Error(str(r.error) || 'could not read agent preset')
    return str(r.content)
  }
  async writeAgentPreset(id: string, content: string): Promise<boolean> { return (await this.presetCall('agentPreset.write', { agent_preset: id, content }, 'could not save agent preset')) !== null }
  async selectAgentPreset(id: string): Promise<boolean> {
    if (!this.frame.currentId || this.frame.turnActive) return false
    const r = await this.presetCall('agentPreset.select', { agent_preset: id, session_key: this.sessionKey }, 'could not select agent preset', false)
    if (!r) return false
    const applied = str(r.agent_preset)
    if (applied) this.patch({ currentAgentPreset: applied })
    return true
  }
  async openAgentPresetLocation(id: string): Promise<void> {
    this.patch({ agentPresetsError: null })
    try {
      const result = await this.bridge.call('agentPreset.openDocument', { agent_preset: id })
      if (result.ok === false) throw new Error(str(result.error) || 'could not open agent preset')
      const path = str(result.path)
      if (!path) throw new Error('The runtime did not return a preset location')
      if (!window.xerxes.openPath) throw new Error('Opening preset folders requires the desktop host')
      if (!await window.xerxes.openPath(path)) throw new Error('The system file manager could not open this preset folder')
    } catch (error) { this.patch({ agentPresetsError: desktopError(error) }) }
  }
  async draftAgentPreset(): Promise<void> {
    if (!this.canLeaveSettings()) return
    this.patch({ settingsOpen: false })
    await this.startTask('Help me create a custom Xerxes agent preset. Ask what behavior and capabilities I want, then duplicate a suitable preset, author it, and validate it.', false, 'creator')
  }

  loadChannels(): void {
    const version = ++this.channelsLoadVersion, key = this.sessionKey, current = () => version === this.channelsLoadVersion && key === this.sessionKey
    this.patch({ channelsLoading: true, channelsError: '' })
    void this.bridge.call('channel.list', {}).then(result => {
      if (!current()) return
      if (!Array.isArray(result.channels) || typeof result.channels_available !== 'boolean') throw new Error(text(result.error) || 'The runtime returned an invalid channel list.')
      this.applyChannelStatus(channelStatusFrom(result))
    }).catch(error => { if (current()) this.patch({ channelsError: desktopError(error) }) }).finally(() => { if (current()) this.patch({ channelsLoading: false }) })
  }
  private applyChannelStatus(s: ChannelStatus): void { this.patch({ channels: s.channels, channelsAvailable: s.available, channelsConfigured: s.configured }) }
  setChannelEnabled(name: string, enabled: boolean): Promise<void> {
    return this.bridge.call(enabled ? 'channel.enable' : 'channel.disable', { name }).then(result => {
      if (result.ok === false) throw new Error(str(result.error) || `could not ${enabled ? 'enable' : 'disable'} ${name}`)
      this.patch({ channels: channelStatusFrom(result).channels }); this.loadChannels()
    })
  }

  loadTerminals(): void {
    const sessionKey = this.sessionKey, version = ++this.terminalsLoadVersion, current = () => sessionKey === this.sessionKey && version === this.terminalsLoadVersion
    this.patch({ terminalsLoading: true, terminalsError: null })
    void this.bridge.call('terminal.list', { session_key: sessionKey }).then(result => {
      if (!current()) return
      if (result.ok === false) throw new Error(str(result.error) || 'Could not list terminals')
      this.patch({ terminals: terminalsFromResult(result), terminalsLoading: false })
    }).catch(error => { if (current()) this.patch({ terminalsLoading: false, terminalsError: desktopError(error) }) })
  }
  async inspectTerminal(id: string): Promise<TerminalDetail | null> {
    const result = await this.bridge.call('terminal.inspect', { terminal_id: id, session_key: this.sessionKey, max_output_chars: 24_000 })
    if (result.ok === false) throw new Error(str(result.error) || 'could not inspect terminal')
    return terminalDetailOf(result.terminal)
  }
  async runInTerminal(command: string): Promise<string> {
    let result: Record<string, unknown>
    try { result = await this.bridge.call('terminal.run', { session_key: this.sessionKey, command }) } catch (error) { throw new Error(desktopError(error)) }
    if (result.ok === false) {
      const message = str(result.error)
      throw new Error(/Unknown method: terminal\.run/.test(message) ? "This workspace's runtime is older than the app. Update it from the runtime status to run commands from the chat." : message || 'Could not run the command')
    }
    const id = str(result.terminal_id)
    if (!id) throw new Error('The runtime did not say which shell ran it')
    this.patch({ terminalFocus: { id, revision: (this.frame.terminalFocus?.revision ?? 0) + 1 } })
    return id
  }
  async controlTerminal(id: string, action: 'write' | 'interrupt' | 'kill', chars?: string): Promise<void> {
    const result = await this.bridge.call('terminal.control', { action, terminal_id: id, session_key: this.sessionKey, ...(action === 'write' ? { chars: chars ?? '' } : {}) })
    if (result.ok === false) throw new Error(str(result.error) || `terminal ${action} refused`)
    const detail = terminalDetailOf(result.terminal)
    this.patch({ terminals: detail ? this.frame.terminals.map(row => (row.id === id ? detail : row)) : this.frame.terminals })
  }

  openSessionSearch(query = ''): void {
    if (!this.canLeaveSettings()) return
    this.searchSeq += 1
    this.patch({ searchOpen: true, searchQuery: query, searchResults: [], searchStats: null, searchSearching: query.trim().length >= 2, searchError: null, paletteOpen: false, settingsOpen: false, taskModalOpen: false })
  }
  closeSessionSearch(): void { this.searchSeq += 1; this.patch({ searchOpen: false, searchQuery: '', searchResults: [], searchStats: null, searchSearching: false, searchError: null }) }
  setSessionSearchQuery(query: string): void { this.searchSeq += 1; this.patch({ searchQuery: query, searchResults: [], searchStats: null, searchSearching: query.trim().length >= 2, searchError: null }) }

  runSessionSearch(query: string): void {
    const needle = query.trim()
    if (needle.length < 2) { this.searchSeq += 1; this.patch({ searchResults: [], searchStats: null, searchSearching: false, searchError: null }); return }
    const seq = ++this.searchSeq
    this.patch({ searchResults: [], searchStats: null, searchSearching: true, searchError: null })
    void this.bridge.call('session.search', { query: needle, limit: 24 }).then(result => {
      if (seq !== this.searchSeq) return
      if (result.ok === false) { this.patch({ searchResults: [], searchStats: null, searchSearching: false, searchError: str(result.error) || 'search failed' }); return }
      const rows = Array.isArray(result.results) ? result.results : []
      this.patch({ searchResults: rows.map(searchHitOf).filter((r): r is SessionSearchHit => r !== null), searchStats: searchStatsOf(result.stats), searchSearching: false, searchError: null })
    }).catch(error => { if (seq === this.searchSeq) this.patch({ searchResults: [], searchStats: null, searchSearching: false, searchError: error instanceof Error ? error.message : String(error) }) })
  }

  async loadRunMode(): Promise<void> {
    try {
      const result = await this.bridge.call('run_mode.get', {})
      if (result.ok === false) { this.patch({ runMode: null, runModeError: result.code === 'unsupported' || str(result.error).startsWith('Unknown method') ? '' : str(result.error) }); return }
      this.patch({ runMode: runModeView(result), runModeError: '' })
    } catch (error) { const m = desktopError(error); this.patch({ runModeError: /unknown method/i.test(m) ? '' : m }) }
  }

  async setRunMode(mode: RunModeName, options: { workerProfile?: string } = {}): Promise<{ ok: boolean; code?: string }> {
    if (this.frame.runModeSaving || this.frame.turnActive) return { ok: false, code: 'busy' }
    this.patch({ runModeSaving: true, runModeError: '' })
    try {
      const result = await this.bridge.call('run_mode.set', { mode, ...(options.workerProfile === undefined ? {} : { worker_profile: options.workerProfile }) })
      if (result.ok === false) {
        const code = str(result.code)
        if (code !== 'needs_local_setup' && code !== 'needs_cloud_profile') this.patch({ runModeError: str(result.error) || 'The mode could not be changed.' })
        return { ok: false, code }
      }
      const view = runModeView(result)
      this.patch({ runMode: view }); void this.loadProviders(); this.loadModels(true)
      if (view.restartPending) void this.restartDaemon(false, false, 'mode')
      return { ok: true }
    } catch (error) { this.patch({ runModeError: desktopError(error) }); return { ok: false } }
    finally { this.patch({ runModeSaving: false }) }
  }

  async loadLocalSetup(): Promise<void> {
    this.patch({ localSetup: { ...this.frame.localSetup, loading: true } })
    try {
      const result = await this.bridge.call('local.status', {}), job = localSetupJobView(result.job)
      if (result.ok === false) {
        const unsupported = result.code === 'unsupported' || str(result.error).startsWith('Unknown method')
        this.patch({ localSetup: { ...this.frame.localSetup, job: job ?? this.frame.localSetup.job, error: unsupported ? '' : str(result.error), loading: false } })
        return
      }
      this.patch({ localSetup: { status: localStatusView(result.status), job: job ?? this.frame.localSetup.job, error: '', loading: false } })
    } catch (error) { this.patch({ localSetup: { ...this.frame.localSetup, error: desktopError(error), loading: false } }) }
  }

  async startLocalSetup(thenMode?: 'private' | 'hybrid', lead?: string): Promise<void> {
    try {
      const params = thenMode === undefined ? {} : { then_mode: thenMode, ...(thenMode === 'hybrid' && lead ? { then_worker_profile: lead } : {}) }
      const result = await this.bridge.call('local.setup', params), job = localSetupJobView(result.job)
      this.patch({ localSetup: { ...this.frame.localSetup, ...(job ? { job } : {}), error: result.ok === false ? str(result.error) || 'Setup could not start.' : '' } })
    } catch (error) { this.patch({ localSetup: { ...this.frame.localSetup, error: desktopError(error) } }) }
  }
  cancelLocalSetup(): void { void this.bridge.call('local.setup.cancel', {}).catch(() => {}) }
  private async localSetupFinished(): Promise<void> {
    await Promise.all([this.loadLocalSetup(), this.loadProviders(), this.loadRunMode()])
    this.loadModels(true)
    if (this.frame.runMode?.restartPending) await this.restartDaemon(false, false, 'mode')
  }

  async loadProviders(): Promise<void> {
    this.patch({ providerError: '', providersLoading: true })
    const providers = this.bridge.call('provider_list', this.frame.storageScope?.startsWith('ssh:') ? { with_readiness: true } : {}).then(result => {
      if (result.ok === false) throw new Error(str(result.error) || 'Could not load provider profiles')
      return (Array.isArray(result.profiles) ? result.profiles : []).flatMap(raw => {
        const r = recOf(raw), name = r ? str(r.name) : ''
        if (!r || !name) return []
        return [{ name, label: str(r.label) || name, provider: str(r.provider), signsIn: r.signs_in === true, ...(r.ready === true ? { ready: true as boolean } : {}), model: str(r.model), active: r.active === true && result.active_chosen !== false, baseUrl: str(r.base_url), ...(typeof r.local === 'boolean' ? { local: r.local } : {}), ...(typeof r.responses_api === 'boolean' ? { responsesApi: r.responses_api } : {}) } satisfies ProviderRow]
      })
    }).catch(error => { this.patch({ providerError: error instanceof Error ? error.message : String(error) }); return null })
    const types = this.bridge.call('provider_types', {}).then(result =>
      (Array.isArray(result.types) ? result.types : []).flatMap(raw => { const r = recOf(raw), name = r ? str(r.name) : ''; return r && name ? [{ name, baseUrl: str(r.base_url), apiKeyEnv: str(r.api_key_env) } satisfies ProviderTypeRow] : [] }),
    ).catch(() => null)
    const status = this.bridge.call('runtime.status', {}).then(r => ({ permissionMode: str(r.permission_mode), model: str(r.model) })).catch(() => null)
    const [rows, typeRows, state] = await Promise.all([providers, types, status])
    this.patch({ providersLoading: false, ...(rows ? { providers: rows } : {}), ...(typeRows ? { providerTypes: typeRows } : {}), ...(state?.permissionMode && !this.frame.permissionMode ? { permissionMode: state.permissionMode } : {}) })
  }

  setPermissionMode(mode: PermissionMode): void {
    if (this.frame.permissionUpdating) return
    const { sessionKey, isCurrent } = this.captureSessionRequest()
    this.patch({ permissionUpdating: true, permissionError: null })
    void this.bridge.call('slash', { command: `/permissions ${mode}`, session_key: sessionKey }).then(result => {
      if (!isCurrent()) return
      if (result.ok === false) { this.patch({ permissionError: str(result.error) || 'Permission change was refused. The previous mode is still active.' }); return }
      const pinned = str(result.permission_mode)
      if (pinned) this.patch({ permissionMode: pinned })
      void this.loadProviders()
    }).catch(error => { if (isCurrent()) this.patch({ permissionError: desktopError(error) }) }).finally(() => { if (isCurrent()) this.patch({ permissionUpdating: false }) })
  }

  private reconnecting = false
  private openingFreshTask = false
  private supportsConnectionLease = false
  async retryConnection(): Promise<void> {
    if (this.reconnecting || this.openingFreshTask || this.openingSession || this.updatingRuntime) return
    this.reconnecting = true
    this.patch({ connection: 'connecting', navigating: null })
    await this.initializeSelfHealing(this.frame.currentId ? { resume_session_id: this.frame.currentId } : {})
      .then(() => { void this.refreshGoal(); void this.refreshSessions() }, error => this.wentOffline(error))
      .finally(() => { this.reconnecting = false })
  }

  private cameOnline(): void { if (this.frame.connection !== 'online') this.patch({ connection: 'online', error: null }) }

  private wentOffline(error?: unknown): void {
    this.lastAcpAgentsLoadedAt = 0
    this.invalidateMcpStatus()
    this.preparingSubmissions.delete(this.sessionKey)
    if (this.frame.navigating) this.patch({ navigating: null })
    if (error !== undefined) this.patch({ error: error instanceof Error ? error.message : String(error) })
    if (this.supportsConnectionLease) { this.patch({ connection: 'offline', networkRetrying: false, retryProgress: null }); return }
    if (this.frame.connection !== 'offline' && this.frame.turnActive) {
      this.stopTick(); this.pendingAgentCalls.clear(); this.stopFleetPoll(); this.builder.finalize()
      this.patch({ connection: 'offline', turnActive: false, networkRetrying: false, retryProgress: null, turnSeconds: 0 }); return
    }
    if (this.frame.connection !== 'offline') this.patch({ connection: 'offline' })
  }

  private async beat(shown = false): Promise<void> {
    if (!shown && pageIsBackground()) return
    const now = Date.now()
    if (!shown && pageIsInactive() && now - this.lastListRefresh < UNFOCUSED_LIST_REFRESH_MS && this.frame.connection === 'online') return
    this.lastListRefresh = now
    void this.refreshContexts()
    if (this.frame.noWorkspace || this.updatingRuntime || this.openingFreshTask || this.openingSession) return
    if (this.frame.connection === 'online') {
      const isRemote = Boolean(this.frame.storageScope?.startsWith('ssh:'))
      if (shown || !isRemote || now - this.lastRemoteListRefresh >= REMOTE_HEARTBEAT_LIST_REFRESH_MS) { this.lastRemoteListRefresh = now; this.refreshSessions() }
      if (this.frame.daemonWarning && !this.frame.daemonWarning.startsWith('The app is older') && this.frame.runtimeUpdate === 'waiting') await this.restartDaemon(false)
      return
    }
    void this.bridge.getWorkspaceDirectories?.().then(workspaceDirectories => {
      if (JSON.stringify(this.getSnapshot().workspaceDirectories) !== JSON.stringify(workspaceDirectories)) this.patch({ workspaceDirectories })
    }).catch(error => this.patch({ workspaceError: desktopError(error) }))
    if (connectionFailureKind(this.frame.error) === 'transport') await this.retryConnection()
  }

  private bridge: XerxesLike = {
    call: (method, params) => window.xerxes.call(method, params),
    getContextScope: () => window.xerxes.getContextScope?.() ?? Promise.resolve('local'),
    getContextHost: () => window.xerxes.getContextHost?.() ?? Promise.resolve(null),
    getContexts: () => window.xerxes.getContexts?.() ?? Promise.resolve([]),
    activateContext: (id, sessionId) => window.xerxes.activateContext?.(id, sessionId) ?? Promise.reject(new Error('Update the desktop app to switch contexts.')),
    getWorkspaceDirectories: () => window.xerxes.getWorkspaceDirectories?.() ?? Promise.resolve([]),
    removeWorkspace: dir => window.xerxes.removeWorkspace?.(dir) ?? Promise.resolve([]),
    restoreWorkspace: dir => window.xerxes.restoreWorkspace?.(dir) ?? Promise.resolve([]),
    relocateWorkspace: dir => window.xerxes.relocateWorkspace?.(dir) ?? Promise.reject(new Error('This host cannot move a project folder.')),
    remote: (action, params) => window.xerxes.remote?.(action, params) ?? Promise.reject(new Error('This host cannot manage remote workspaces.')),
    appUpdate: action => window.xerxes.appUpdate?.(action) ?? Promise.reject(new Error('Update the desktop app to check for updates.')),
    onAppUpdate: handler => window.xerxes.onAppUpdate?.(handler) ?? (() => {}),
    openWorkspaceWindow: (directory, resumeSessionId, options) => {
      if (window.xerxes.openWorkspaceWindow) return window.xerxes.openWorkspaceWindow(directory, resumeSessionId, options)
      if (options?.existingOnly) return Promise.resolve(null)
      return Promise.reject(new Error('This desktop build cannot open additional windows. Relaunch the updated app.'))
    },
    startsFresh: () => window.xerxes.startsFresh?.() ?? Promise.resolve(false),
    freshPreset: () => window.xerxes.freshPreset?.() ?? Promise.resolve(null),
    freshDraft: () => window.xerxes.freshDraft?.() ?? Promise.resolve(null),
    chooseWorkspace: () => window.xerxes.chooseWorkspace?.() ?? Promise.resolve(null),
    useWorkspace: (dir, resumeSessionId) => window.xerxes.useWorkspace?.(dir, resumeSessionId) ?? Promise.resolve(null),
    getWorkspace: () => window.xerxes.getWorkspace?.() ?? Promise.resolve(''),
    getResumeSession: () => window.xerxes.getResumeSession?.() ?? Promise.resolve(null),
  }

  private sessionOf(result: Record<string, unknown>): Record<string, unknown> { return recOf(result.session) ?? {} }

  private telemetryFromSession(session: Record<string, unknown>): Partial<Snapshot> {
    const executions = (Array.isArray(session.tool_executions) ? session.tool_executions : []).filter((v): v is Record<string, unknown> => recOf(v) !== null)
    const storedToolDuration = executions.reduce((t, r) => t + Math.max(0, num(r.duration_ms) ?? 0), 0)
    const activeTurn = str(session.active_turn_id) !== '', inflightRecord = activeTurn ? recOf(session.inflight) : null
    const inflightTools = inflightRecord && Array.isArray(inflightRecord.tools) ? inflightRecord.tools.filter((v): v is Record<string, unknown> => recOf(v) !== null) : []
    const inflightToolDuration = inflightTools.reduce((t, r) => t + Math.max(0, num(r.duration_ms) ?? 0), 0)
    const inflightHasWorkingTool = inflightTools.some(r => typeof r.ok !== 'boolean' && typeof r.duration_ms !== 'number' && typeof r.error !== 'string')
    const inflightStart = activeTurn ? inflightStartedAtMs(inflightRecord) : null, storedLlmDuration = Math.max(0, num(session.llm_duration_ms) ?? 0)
    this.ttftSamples = Math.max(0, Math.trunc(num(session.ttft_samples) ?? 0))
    this.ttftTotalMs = Math.max(0, num(session.ttft_total_ms) ?? 0)
    this.turnCount = Math.max(Math.max(0, Math.trunc(num(session.turn_count) ?? 0)), activeTurn ? 1 : 0)
    const ttftAverage = num(session.ttft_avg_ms) ?? (this.ttftSamples > 0 ? this.ttftTotalMs / this.ttftSamples : null)
    const tokensPerSecond = num(session.tokens_per_second), cacheHitRate = num(session.cache_hit_rate), now = Date.now()
    const totalToolSteps = Math.max(0, Math.trunc(num(session.tool_steps) ?? 0), executions.length + inflightTools.length)
    return {
      turnCount: this.turnCount, llmDurationMs: storedLlmDuration,
      llmSteps: Math.max(0, Math.trunc(num(session.llm_steps) ?? num(session.calls) ?? 0), activeTurn ? Math.max(1, totalToolSteps || 1) : 0),
      toolDurationMs: Math.max(0, num(session.tool_duration_ms) ?? 0, storedToolDuration + inflightToolDuration), toolSteps: totalToolSteps,
      inputTokens: Math.max(0, num(session.input_tokens) ?? 0), outputTokens: Math.max(0, num(session.output_tokens) ?? 0),
      metricPhase: activeTurn ? (inflightHasWorkingTool ? 'tool' : 'llm') : null,
      metricPhaseStartedAt: activeTurn ? (inflightStart !== null && storedLlmDuration === 0 ? Math.min(now, inflightStart + inflightToolDuration) : now) : null,
      tokensPerSecond: tokensPerSecond === null ? null : Math.max(0, tokensPerSecond),
      cacheHitRate: cacheHitRate === null ? null : Math.max(0, Math.min(1, cacheHitRate)),
      cacheReadTokens: num(session.cache_read_tokens), cacheWriteTokens: num(session.cache_write_tokens),
      ttftMs: ttftAverage === null ? null : Math.max(0, ttftAverage),
    }
  }

  private adoptHistory(session: Record<string, unknown>, preserve = false): void {
    const page = readHistoryPage(session.history), previousCursor = this.historyBefore
    this.historyGeneration++
    if (!preserve) this.historyBlockIds.clear()
    this.legacyHistory = []
    if (page) {
      const overlap = preserve && page.actions.length ? this.historyActions.findIndex(a => a.id === page.actions[0]!.id && JSON.stringify(a) === JSON.stringify(page.actions[0])) : -1
      const older = overlap > 0 ? this.historyActions.slice(0, overlap) : []
      this.historyActions = [...older, ...page.actions]
      this.historyBefore = older.length ? previousCursor : page.before
      this.historySeen = new Set(this.historyActions.map(a => a.id))
      this.builder.reset(historyBlocks({ ...page, actions: this.historyActions }, this.historyBlockIds))
    } else {
      const blocks = blocksFromStoredMessages(session.transcript ?? session.messages, { executions: session.tool_executions, thinking: session.thinking_content })
      this.legacyHistory = blocks.slice(0, -100)
      this.builder.reset(blocks.slice(-100))
      this.historyActions = []; this.historyBefore = null; this.historySeen.clear()
    }
    const activeTurn = str(session.active_turn_id) !== ''
    if (activeTurn && session.inflight) { const h = applyInflightTurn(this.builder, session.inflight); if (h?.user) this.lastUser = h.user }
    this.fillLastUserFromBlocks(activeTurn)
    this.patch({ historyMore: Boolean(this.historyBefore || this.legacyHistory.length), historyLoading: false, historyError: null })
    this.refoldChangesFromHistory(session, preserve)
    if (!preserve) void this.revealLatestUserMessage()
  }

  private fillLastUserFromBlocks(live: boolean): void {
    if (this.lastUser) return
    const blocks = this.builder.snapshot(live)
    for (let i = blocks.length - 1; i >= 0; i -= 1) {
      const b = blocks[i]!
      if (b.kind === 'user' && b.text.trim()) { this.lastUser = b.text.trim(); break }
    }
  }

  private async revealLatestUserMessage(): Promise<void> {
    const generation = this.historyGeneration
    for (let page = 0; page < REVEAL_USER_MESSAGE_MAX_PAGES; page++) {
      if (generation !== this.historyGeneration || this.peek('historyError') || !this.peek('historyMore') || this.builder.some(b => b.kind === 'user')) return
      await this.loadOlderHistory()
    }
  }

  private refoldChangesFromHistory(session: Readonly<Record<string, unknown>>, preserve = false): void {
    const legacy = Array.isArray(session.tool_executions) ? session.tool_executions : []
    const executions = legacy.length > 0 ? legacy : this.historyActions.flatMap(a => a.executions)
    if (!executions.length) return
    let clearedForPreserve = false, folded = false
    const clearBeforeFold = () => { if (preserve && !clearedForPreserve) { clearedForPreserve = true; this.changes.clear(); this.foldedToolIds.clear() } }
    for (const raw of executions) {
      const ex = recOf(raw)
      if (!ex || ex.permitted === false || ex.error || toolFailureText(ex)) continue
      const args = parseArgs(ex.arguments ?? ex.inputs ?? ex.input), diffs = parseStructuredDiffs(ex.diffs, ex.diff)
      if (diffs.length > 1) {
        for (const entry of diffs) { const s = editStatsOf(ex.name, {}, entry, ex.locations); if (s) { clearBeforeFold(); this.foldChange(s, {}, str(ex.name), entry); folded = true } }
      } else {
        const s = editStatsOf(ex.name, args, diffs[0] ?? null, ex.locations)
        if (s) { clearBeforeFold(); this.foldChange(s, args, str(ex.name), diffs[0] ?? null); folded = true }
      }
    }
    if (folded) this.patch({ changes: [...this.changes.values()].sort((a, b) => a.path.localeCompare(b.path)) })
  }

  async loadOlderHistory(): Promise<void> {
    if (this.peek('historyLoading') || !this.peek('historyMore')) return
    const generation = this.historyGeneration, key = this.sessionKey
    this.patch({ historyLoading: true, historyError: null })
    const formatHistoryError = (error: unknown) => desktopError(error).replace(/^Validation error for [^:]+:\s*/i, '')
    const prependPage = (page: HistoryPage) => {
      this.builder.prepend(historyBlocks(page, this.historyBlockIds))
      this.historyActions = [...page.actions, ...this.historyActions]
      for (const a of page.actions) this.historySeen.add(a.id)
      this.historyBefore = page.before
    }
    const resyncCurrentHistory = async (): Promise<boolean> => {
      if (this.frame.turnActive) return false
      const latest = await this.callHistoryPage(key, null)
      if (generation !== this.historyGeneration || key !== this.sessionKey || this.frame.turnActive) return true
      if (latest.ok !== true) throw new Error(str(latest.error) || 'Could not reload session history')
      const fresh = readHistoryPage(latest.history)
      if (!fresh) throw new Error('Could not reload session history')
      this.historyBlockIds.clear(); this.historyActions = [...fresh.actions]; this.historySeen = new Set(fresh.actions.map(a => a.id)); this.historyBefore = fresh.before
      this.builder.reset(historyBlocks(fresh, this.historyBlockIds))
      let hasMore = fresh.has_more
      if (fresh.has_more && fresh.before) {
        const olderResult = await this.callHistoryPage(key, fresh.before)
        if (generation !== this.historyGeneration || key !== this.sessionKey) return true
        const olderPage = olderResult.ok === true ? readHistoryPage(olderResult.history) : null
        if (olderPage && olderPage.before !== this.historyBefore && !olderPage.actions.some(a => this.historySeen.has(a.id))) { prependPage(olderPage); hasMore = olderPage.has_more }
      }
      this.patch({ historyMore: hasMore, historyError: null })
      return true
    }
    try {
      if (this.legacyHistory.length) {
        this.builder.prepend(this.legacyHistory.splice(-100))
        this.patch({ historyMore: this.legacyHistory.length > 0 })
      } else {
        let staleCursor = false
        try {
          const result = await this.callHistoryPage(key, this.historyBefore)
          if (generation !== this.historyGeneration || key !== this.sessionKey) return
          if (result.ok !== true) throw new Error(str(result.error) || 'Could not load older history')
          const page = readHistoryPage(result.history)
          if (!page || page.before === this.historyBefore) throw new Error('History page did not advance')
          if (page.actions.some(a => this.historySeen.has(a.id))) staleCursor = true
          else { prependPage(page); this.patch({ historyMore: page.has_more }) }
        } catch (error) {
          if (generation !== this.historyGeneration || key !== this.sessionKey) return
          if (!/history changed|invalid history cursor/i.test(formatHistoryError(error))) throw error
          staleCursor = true
        }
        if (staleCursor && !await resyncCurrentHistory()) throw new Error('History updated while a turn is active. Try again once the turn finishes.')
      }
      this.fillLastUserFromBlocks(this.frame.turnActive)
    } catch (error) {
      if (generation === this.historyGeneration && key === this.sessionKey) this.patch({ historyError: formatHistoryError(error) })
    } finally {
      if (generation === this.historyGeneration && key === this.sessionKey) this.patch({ historyLoading: false })
    }
  }

  private async callWithHistoryLimit(method: string, params: Record<string, unknown>, limits: readonly number[]): Promise<Record<string, unknown>> {
    let lastError: unknown
    for (let i = 0; i < limits.length; i += 1) {
      try { return await this.bridge.call(method, { history_limit: limits[i]!, ...params }) }
      catch (error) {
        lastError = error
        if (!/response exceeds socket output limit/i.test(error instanceof Error ? error.message : String(error)) || i === limits.length - 1) throw error
      }
    }
    throw lastError
  }
  private callInitialize(params: Record<string, unknown>): Promise<Record<string, unknown>> { return this.callWithHistoryLimit('initialize', { ...params, ...(params.resume_session_id ? {} : { last_model: true }), ...clientHandshake() }, [100, 25, 5, 1, 0]) }
  private callHistoryPage(sessionKey: string, before: string | null): Promise<Record<string, unknown>> { return this.callWithHistoryLimit('session.history', { session_key: sessionKey, ...(before !== null ? { before } : {}) }, [100, 25, 5, 1]) }

  private async initialize(extra: Record<string, unknown>, draft?: FreshDraft | null): Promise<Record<string, unknown>> {
    const result = await this.callInitialize({ session_key: this.sessionKey, ...extra })
    if (result.ok === false) throw new Error(str(result.error) || 'Session initialization was rejected')
    if (draft?.kind === 'factory') {
      // Resolve private-thread and ACP eligibility before the composer first reads its draft.
      return this.batch(() => {
        this.applyInitializedSession(result, extra)
        const snap = this.getSnapshot(), key = draftKey(snap.cwd, snap.currentId)
        if (snap.factory && !snap.factory.selected && !composerDraft(key)) {
          this.selectFactory(snap, true)
          if (this.peek('factory')?.selected) {
            if (draft.text) writeDraft(key, draft.text)
            return result
          }
        }
        this.patch({ workspaceError: 'Could not open a Darius Immortals draft here. Return to Jobs and try again.' })
        return result
      })
    }
    if (draft?.kind === 'composer') {
      const session = this.sessionOf(result)
      const key = draftKey((this.frame.storageScope ?? '') + str(result.cwd ?? session.cwd), str(result.session_id ?? session.id) || str(session.key) || this.sessionKey)
      writeDraft(key, draft.text)
      updateDraftImages(key, () => draft.images)
    }
    return this.applyInitializedSession(result, extra)
  }

  /** A job that stopped only because its window closed carries on once the thread is open again. */
  async resumeInterruptedFactory(): Promise<boolean> {
    const snap = this.frame
    return snap.factory?.run?.interrupted === true && this.requestFactory(snap, { action: 'resume' })
  }

  private applyInitializedSession(result: Record<string, unknown>, extra: Record<string, unknown>, explicitNavigation = false, extraPatch?: Partial<Snapshot>): Record<string, unknown> {
    let shouldRefreshAcpAgents = false
    this.batch(() => {
      this.supportsConnectionLease = result.connection_lease_supported === true
      const session = this.sessionOf(result), replay = Array.isArray(result.reconnect_events) ? result.reconnect_events : null
      const sessionId = str(result.session_id ?? session.id)
      const leaving = this.peek('factory')?.run
      const previousFactory = this.peek('currentId') === sessionId ? this.peek('factory') : null
      const sessionMetadata = recOf(session.metadata)
      const supportsFactory = result.factory_supported === true && result.personalization_supported === true && !isVscodeHost() &&
        this.peek('storageScope') === '' && !this.peek('noWorkspace') && str(result.cwd ?? session.cwd) && sessionId &&
        (session.kind ?? session.session_kind ?? sessionMetadata?.session_kind ?? 'main') === 'main' && !sessionMetadata?.shared && !sessionMetadata?.parent_session_id
      const restored = supportsFactory ? parseFactoryRun(result.factory_run) : undefined
      const run = restored?.sessionId === sessionId ? restored : null
      const invalid = result.factory_run != null && !run
      // Session lists deliberately contain no private build state. Keep just
      // a bounded hint in this window while the owner visits other threads.
      const hints = supportsFactory ? (this.peek('factoryHints') ?? []).filter(h => h.id !== sessionId && h.id !== leaving?.sessionId) : []
      if (supportsFactory && leaving && leaving.sessionId !== sessionId) {
        hints.push({ id: leaving.sessionId, cwd: this.peek('cwd'), waiting: factoryThreadStatus(leaving) === 'waiting',
          ...(leaving.title ? { title: leaving.title } : {}) })
      }
      if (sessionId !== this.peek('currentId') || str(result.cwd ?? session.cwd) !== this.peek('cwd')) this.invalidateMcpStatus()
      const preserveLiveTranscript = !explicitNavigation && replay !== null && this.peek('currentId') === sessionId
      const adoptedKey = str(session.key) || (typeof extra.session_key === 'string' ? extra.session_key : '')
      if (!extra.resume_session_id && adoptedKey && adoptedKey !== this.sessionKey) {
        this.sessionKey = adoptedKey; this.resetWorkspaceFolds()
        this.patch({ goal: '', approval: null, question: null, waitingInteractions: [], failed: null, compacting: undefined })
      }
      const boundKey = str(session.key) || str(result.session_id)
      if (extra.resume_session_id && boundKey) {
        this.sessionKey = boundKey
        if (!preserveLiveTranscript) {
          const sameSession = !explicitNavigation && this.peek('currentId') === sessionId
          this.adoptHistory(session, sameSession)
          if (sameSession) this.resetInFlightRequests(); else this.resetWorkspaceFolds()
        }
      }
      if (!extra.resume_session_id && !preserveLiveTranscript) this.adoptHistory(session)
      if (!preserveLiveTranscript) { this.preparingSubmissions.clear(); this.optimisticSubmissions.clear() }
      const reportedContextLimit = num(result.context_limit), contextLimit = reportedContextLimit !== null && reportedContextLimit > 0 ? reportedContextLimit : null
      // Restore outstanding requests first. Replay may resolve one or add another.
      this.patch({ currentId: sessionId, approval: null, question: null, waitingInteractions: [], interactionHidden: false,
        factoryHints: this.sessionKey ? hints.slice(-64) : [], factoryBoard: null,
        factory: supportsFactory && this.sessionKey ? {
          selected: Boolean(run || invalid || previousFactory?.selected), run, busy: false,
          error: invalid ? 'Could not load this build. Reopen the thread to refresh.' : '',
        } : null,
      })
      for (const raw of Array.isArray(result.pending_interactions) ? result.pending_interactions : []) {
        const r = recOf(raw), payload = r && recOf(r.payload)
        if (r && payload && (r.type === 'approval_request' || r.type === 'question_request')) this.onEvent({ type: r.type, payload })
      }
      if (preserveLiveTranscript && replay) {
        for (const raw of replay) {
          const f = recOf(raw), p = f && recOf(f.params), payload = p && recOf(p.payload)
          if (f?.method === 'event' && p && typeof p.type === 'string' && payload) this.onEvent({ type: p.type, payload })
        }
      }
      const daemonInTurn = str(session.active_turn_id) !== '', inflightStartedAt = daemonInTurn ? inflightStartedAtMs(session.inflight) : null
      const curTurnActive = this.peek('turnActive')
      if (daemonInTurn) this.preparingSubmissions.delete(this.sessionKey)
      if (daemonInTurn && !curTurnActive) this.startTurn(inflightStartedAt ?? undefined)
      if (!daemonInTurn) {
        if (curTurnActive) { this.stopTick(); this.builder.finalize() }
        this.queue = []; this.pendingSteers.clear(); this.pendingAgentCalls.clear(); this.activeMetricTools.clear()
      }
      const resolvedTurnStartedAt = daemonInTurn ? (inflightStartedAt ?? this.peek('turnStartedAt') ?? Date.now()) : null
      const resolvedTurnSeconds = resolvedTurnStartedAt !== null ? Math.max(0, Math.floor((Date.now() - resolvedTurnStartedAt) / 1000)) : 0
      this.harnessRequest++
      this.patch({
        connection: 'online', navigating: null, error: null, currentId: sessionId, currentTitle: str(session.title), sessionKey: this.sessionKey,
        personalizationSupported: result.personalization_supported === true,
        voiceChatSupported: result.voice_chat_supported === true,
        cwd: str(result.cwd ?? session.cwd), cwdMissing: result.cwd_missing === true, model: str(result.model ?? session.model), planMode: (result.plan_mode ?? session.plan_mode) === true,
        delegationMode: delegationModeValue(result.delegation_mode ?? session.delegation_mode),
        harnessMode: harnessModeValue(result.harness_mode ?? session.harness_mode), harnessModePending: false, harnessModeError: null,
        ...(str(result.reasoning_effort) ? { reasoningEffort: str(result.reasoning_effort) } : {}),
        currentAgentPreset: str(result.agent_name ?? session.agent_id) || this.peek('currentAgentPreset'), branch: str(result.branch),
        daemonWarning: daemonCompatibilityWarning(result), costUsd: costUsdFromPayload(result),
        costBasis: (result.cost_basis ?? session.cost_basis) === 'subscription' ? 'subscription' : null, contextMax: contextLimit,
        ...(this.peek('currentId') !== sessionId ? { goal: '' } : {}),
        ...(daemonInTurn ? { turnStartedAt: resolvedTurnStartedAt, turnSeconds: resolvedTurnSeconds } : { turnActive: false, turnSeconds: 0, turnStartedAt: null, queue: this.queue, liveFocus: null, networkRetrying: false, retryProgress: null, ...(session.status !== 'working' ? { compacting: undefined } : {}) }),
        ...(str(result.permission_mode) ? { permissionMode: str(result.permission_mode) } : {}),
        ...this.telemetryFromSession(session),
      })
      this.adoptFleet(session); this.adoptTodos(session)
      const inlineSwarm = parseSwarmStatus(result.swarm ?? session.swarm)
      if (explicitNavigation || !preserveLiveTranscript) {
        this.swarmLoadVersion++
        this.patch({ swarm: inlineSwarm, swarmMessages: [], swarmInspect: null, swarmInspectTarget: '', swarmLoading: false, swarmError: null, swarmOpen: false })
      } else if (inlineSwarm) this.patch({ swarm: inlineSwarm })
      const rawLiveAcp = parseAcpSessionBinding(result.acp_binding ?? session.acp_binding), rawSavedAcp = parseAcpSessionBinding(result.saved_acp_binding ?? session.saved_acp_binding), rawMetaAcp = parseAcpSessionBinding(sessionMetadata?.acp_binding)
      const inlineAcpBinding = rawLiveAcp?.connected ? rawLiveAcp : !rawLiveAcp && !rawSavedAcp && rawMetaAcp?.connected ? rawMetaAcp : null
      const savedAcpBinding = inlineAcpBinding ? null : rawSavedAcp ? { ...rawSavedAcp, connected: false } : rawLiveAcp && !rawLiveAcp.connected ? rawLiveAcp : rawMetaAcp && !rawMetaAcp.connected ? rawMetaAcp : null
      if (explicitNavigation || !preserveLiveTranscript) {
        this.acpLoadVersion++
        this.patch({ acpBinding: inlineAcpBinding, savedAcpBinding, acpConnecting: false, acpError: rawLiveAcp?.error ?? null, acpAuthRequired: false, acpAuthMethods: [] })
      } else if (inlineAcpBinding || savedAcpBinding) {
        this.patch(inlineAcpBinding ? { acpBinding: inlineAcpBinding, savedAcpBinding: null } : { savedAcpBinding })
      }
      shouldRefreshAcpAgents = !(explicitNavigation && (this.peek('acpAgents')?.length ?? 0) > 0 && Date.now() - this.lastAcpAgentsLoadedAt < ACP_AGENTS_CACHE_MS)
      this.learningReviewToken = null; this.learningLoadVersion++
      this.patch({ learning: null, learningCounts: { pending_proposals: 0, pending_lessons: 0 }, learningResults: {}, learningReviewBusy: false, learningOpen: false, ...(extraPatch ?? {}) })
    })
    void this.restoreUnansweredQuestion()
    this.loadSkillSuggestions(); this.loadCreatorTrace()
    void this.refreshSwarm({ silent: true })
    if (shouldRefreshAcpAgents) void this.refreshAcpAgents({ silent: true })
    void this.refreshLearning()
    return result
  }

  private adoptTodos(session: Readonly<Record<string, unknown>>): void {
    const structured = todoItemsOf(session.todos)
    if (structured !== null) { this.patch({ todos: structured }); return }
    if (!Array.isArray(session.tool_executions)) return
    for (const ex of [...session.tool_executions].reverse()) {
      if (!ex || ex.permitted === false || ex.error) continue
      const todos = todosFromResult(ex.name, ex.result ?? ex.return_value)
      if (todos !== null) { this.patch({ todos }); return }
    }
  }

  private fleetRevision: { readonly key: string; readonly revision: string } | null = null

  private adoptFleet(session: Readonly<Record<string, unknown>>, requestedAt = Date.now()): void {
    if (session.subagent_snapshots_unchanged === true) return
    const revision = str(session.subagent_revision)
    this.fleetRevision = revision ? { key: this.sessionKey, revision } : null
    const raw = Array.isArray(session.subagent_snapshots) ? session.subagent_snapshots : []
    const curFleet = this.peek('fleet')
    const previousById = new Map(curFleet.map(a => [a.id, a] as const))
    const cnt = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : undefined)
    const fleet: SessionRow[] = []
    for (const item of raw) {
      const row = recOf(item), id = row ? str(row.id) : ''
      if (!row || !id) continue
      const prev = previousById.get(id), updatedAt = Date.parse(str(row.updated_at))
      const liveWins = (prev?.agentDetails?.lastEventAt !== undefined && (!Number.isFinite(updatedAt) || updatedAt <= prev.agentDetails.lastEventAt)) || (prev?.agentDetails?.lastReceiptAt !== undefined && requestedAt <= prev.agentDetails.lastReceiptAt)
      const group = agentGroupOf(row.group) ?? prev?.agentDetails?.group
      fleet.push({
        id, key: id, title: str(row.title) || str(row.name) || str(row.agent_id) || `#${id.slice(0, 6)}`,
        status: liveWins ? prev!.status : str(row.status) || 'running', age: '', current: false, kind: 'subagent', turns: 0, messages: 0, cwd: '', untitled: false,
        agentDetails: {
          ...prev?.agentDetails, ...(group ? { group } : {}), summary: str(row.summary), error: str(row.error), model: str(row.model),
          baseAgent: str(row.agent_id) || prev?.agentDetails?.baseAgent || '', parentId: str(row.parent_id) || str(row.creator_id),
          providerProfile: str(row.provider_profile) || prev?.agentDetails?.providerProfile || '', reasoningEffort: str(row.reasoning_effort) || prev?.agentDetails?.reasoningEffort || '',
          toolCount: cnt(row.tool_count), inputTokens: cnt(row.input_tokens), outputTokens: cnt(row.output_tokens),
          filesRead: strArr(row.files_read) ?? [], filesWritten: strArr(row.files_written) ?? [], ...(liveWins ? prev!.agentDetails : {}),
        },
      })
    }
    const merged = [...fleet, ...curFleet.filter(r => (r.agentDetails?.lastEventAt !== undefined || r.agentDetails?.lastReceiptAt !== undefined) && !fleet.some(s => s.id === r.id))]
    this.patch({ fleet: merged }); this.syncAgentMembersFromFleet(merged)
  }

  private foldWorkflowResult(value: unknown): void {
    let parsed: unknown = value
    if (typeof parsed === 'string') { try { parsed = JSON.parse(parsed) } catch { return } }
    const run = recOf(parsed), id = run ? str(run.workflow_id) : ''
    const known = typeof run?.cost_usd === 'number' ? run.cost_usd : typeof run?.cost_usd_known === 'number' ? run.cost_usd_known : undefined
    if (!run || !id || known === undefined) return
    const partial = typeof run.unpriced_agents === 'number' && run.unpriced_agents > 0
    let touched = false
    for (const [key, member] of this.agentMembers) {
      if (member.group?.id !== id) continue
      this.agentMembers.set(key, { ...member, group: { ...member.group, costUsd: known, ...(partial ? { costPartial: true } : {}) } }); touched = true
    }
    if (touched) { this.builder.pushAgents([...this.agentMembers.values()]); this.notify() }
  }

  /** A new turn keeps the agents that are still running, with the rest of their workflow, in one live card. */
  private carryRunningAgents(): void {
    const all = [...this.agentMembers.values()], running = all.filter(m => m.status === 'working')
    const groups = new Set(running.flatMap(m => m.group ? [m.group.id] : []))
    const carried = all.filter(m => m.status === 'working' || (m.group && groups.has(m.group.id)))
    this.builder.closeAgentsCard(new Set(carried.map(m => m.key)))
    this.agentMembers.clear()
    for (const m of carried) this.agentMembers.set(m.key, m)
    if (carried.length) this.builder.pushAgents(carried)
  }

  private syncAgentMembersFromFleet(fleet: readonly SessionRow[]): void {
    if (!syncAgentMembers(this.agentMembers, fleet)) return
    const members = [...this.agentMembers.values()]
    this.builder.pushAgents(members)
    if (members.some(m => m.status === 'working' && !m.backgroundTaskId)) this.startFleetPoll()
    this.notify()
  }

  private async syncWorkflowMembersFromBackground(): Promise<void> {
    const tracked = [...this.agentMembers.entries()].filter(([, m]) => Boolean(m.backgroundTaskId) && m.status === 'working')
    if (!tracked.length) return
    const key = this.sessionKey
    try {
      const result = await this.bridge.call('session.background', { session_key: key })
      if (key !== this.sessionKey) return
      const rows = (Array.isArray(result.items) ? result.items : Array.isArray(result.jobs) ? result.jobs : Array.isArray(result.tasks) ? result.tasks : [])
      let touched = false
      for (const [memberKey, member] of tracked) {
        const bgId = member.backgroundTaskId!, shortId = bgId.split('/').pop() || bgId
        const match = rows.find(raw => { const item = recOf(raw); if (!item) return false; const id = str(item.id), rti = str(item.rawTaskId) || str(item.raw_task_id); return id === `agy-task:${bgId}` || id === bgId || rti === bgId || id.endsWith(`/${shortId}`) || rti.endsWith(`/${shortId}`) }) as Record<string, unknown> | undefined
        if (!match) continue
        const state = str(match.state).toLowerCase()
        if (state === 'completed' || state === 'done') { this.agentMembers.set(memberKey, { ...member, status: 'completed', finishedAt: Date.now(), summary: str(match.outputPreview).trim().split('\n')[0]?.slice(0, 140) || `Background workflow ${shortId} finished.` }); touched = true }
        else if (state === 'failed' || state === 'error') { this.agentMembers.set(memberKey, { ...member, status: 'failed', finishedAt: Date.now(), error: str(match.outputPreview).trim().slice(0, 400) || `Background workflow ${shortId} failed.` }); touched = true }
        else if (state === 'cancelled' || state === 'stopped') { this.agentMembers.set(memberKey, { ...member, status: 'cancelled', finishedAt: Date.now() }); touched = true }
      }
      if (touched) { this.builder.pushAgents([...this.agentMembers.values()]); this.notify() }
    } catch { /* best-effort */ }
  }

  private onBackgroundEvent(type: string, payload: Readonly<Record<string, unknown>>, sessionId: string): void {
    if (type === 'approval_request' || type === 'question_request' || type === 'question_response' || type === 'approval_response' || type === 'question_resolved') { this.refreshSessions(); return }
    if (type === 'turn_begin') this.patch({ backgroundJobs: [...this.frame.backgroundJobs.filter(j => j.id !== sessionId), { id: sessionId, title: (str(payload.user_input) || str(payload.text) || 'background task').slice(0, 80), status: 'working' }] })
    else if (type === 'session_title') { const t = str(payload.title); if (t) this.patch({ backgroundJobs: this.frame.backgroundJobs.map(j => (j.id === sessionId ? { ...j, title: t } : j)) }) }
    else if (type === 'turn_end') { this.patch({ backgroundJobs: this.frame.backgroundJobs.filter(j => j.id !== sessionId) }); void this.refreshSessions() }
  }

  private seedBackgroundJobs(rows: unknown): void {
    if (!Array.isArray(rows)) return
    const seeded: BackgroundJob[] = []
    for (const raw of rows) {
      const row = recOf(raw), id = row ? str(row.id ?? row.session_id) : ''
      if (row && id && id !== this.frame.currentId && str(row.key).startsWith('bg-') && str(row.active_turn_id)) seeded.push({ id, title: str(row.title) || 'background task', status: 'working' })
    }
    const merged = [...seeded, ...this.frame.backgroundJobs.filter(j => !seeded.some(s => s.id === j.id))]
    if (merged.length !== this.frame.backgroundJobs.length || merged.some((j, i) => j.id !== this.frame.backgroundJobs[i]?.id || j.status !== this.frame.backgroundJobs[i]?.status)) this.patch({ backgroundJobs: merged })
  }

  private async refreshGoal(): Promise<void> {
    const key = this.sessionKey
    try { const r = await this.bridge.call('session.goal', { session_key: key, input: '' }); if (key === this.sessionKey) this.patch({ goal: str(r.text) }) } catch { /* best-effort */ }
  }

  async stopAllAgents(): Promise<string> {
    const key = this.sessionKey, result = await desktopCall(this.bridge, key, 'subagent.interrupt', {})
    const stopped = typeof result.interrupted === 'number' ? result.interrupted : 0
    if (key === this.sessionKey) this.refreshFleet()
    return result.found !== true || stopped === 0 ? 'No agents were running.' : `Stopping ${stopped} agent${stopped === 1 ? '' : 's'}.`
  }

  async controlAgent(id: string, action: 'stop' | 'retry', message = ''): Promise<string> {
    if (!this.frame.fleet.some(r => r.id === id)) throw new Error('This agent is no longer in the current session')
    const key = this.sessionKey, started = Date.now()
    const result = await desktopCall(this.bridge, key, action === 'retry' ? 'subagent.retry' : 'subagent.interrupt', { task: id, ...(message.trim() ? { message: message.trim() } : {}) })
    if (action === 'stop' && result.found !== true) throw new Error('The runtime did not confirm the stop request')
    if (action === 'retry' && result.ok !== true) throw new Error('The runtime did not confirm the retry')
    if (key === this.sessionKey) {
      if (action === 'retry') {
        this.patch({ fleet: this.frame.fleet.map(row => row.id === id && (row.agentDetails?.lastEventAt ?? 0) <= started ? { ...row, status: 'running', ...(row.agentDetails ? { agentDetails: { ...row.agentDetails, error: '', summary: '', toolCalls: [], thinking: [], notes: [], startedAt: Date.now(), lastEventAt: undefined } } : {}) } : row) })
        this.syncAgentMembersFromFleet(this.frame.fleet); this.startFleetPoll()
      }
      this.refreshFleet()
    }
    return action === 'retry' ? 'Retry accepted. Waiting for agent progress.' : 'Stop requested. Waiting for the runtime to confirm it ended.'
  }

  async steerAgent(id: string, message: string): Promise<string> {
    const cleaned = message.trim()
    if (!cleaned) throw new Error('Type a message to send')
    if (!this.frame.fleet.some(r => r.id === id)) throw new Error('This agent is no longer in the current session')
    const key = this.sessionKey, result = await desktopCall(this.bridge, key, 'subagent.steer', { task: id, message: cleaned })
    if (result.ok !== true) throw new Error(text(result.error) || 'The runtime rejected the message')
    if (result.delivered !== true) throw new Error('This agent is no longer running, so the message was not delivered')
    if (key === this.sessionKey) this.refreshFleet()
    return 'Sent. The agent reads it at its next step.'
  }

  private fleetRead: { again: boolean } | null = null
  private refreshFleet(): void {
    if (this.fleetRead) { this.fleetRead.again = true; return }
    const read = { again: false }; this.fleetRead = read
    const key = this.sessionKey, requestedAt = Date.now(), revision = this.frame.sessionOpenRevision
    const known = this.fleetRevision?.key === key ? this.fleetRevision.revision : undefined
    void this.bridge.call('session.status', { session_key: key, history_limit: 0, ...(known ? { subagent_revision: known } : {}) }).then(result => {
      if (key !== this.sessionKey || revision !== this.frame.sessionOpenRevision) return
      const session = this.sessionOf(result)
      this.adoptFleet(Object.keys(session).length ? session : result, requestedAt)
    }).catch(() => {}).finally(() => { if (this.fleetRead === read) this.fleetRead = null; if (read.again) this.refreshFleet() })
  }

  private startFleetPoll(): void {
    if (this.fleetPoll) return
    this.fleetPoll = setInterval(() => {
      if (this.pendingAgentCalls.size === 0 && ![...this.agentMembers.values()].some(m => m.status === 'working')) { this.stopFleetPoll(); return }
      if (!pageIsInactive()) this.refreshFleet()
    }, FLEET_POLL_MS)
  }
  private stopFleetPoll(): void { if (this.fleetPoll) { clearInterval(this.fleetPoll); this.fleetPoll = null } }

  private mcpRequestVersion = 0

  private invalidateMcpStatus(): void {
    this.mcpRequestVersion++
    if (this.peek('mcpConfig') !== undefined || Object.keys(this.peek('mcpStatus')).length) this.patch({ mcpConfig: undefined, mcpStatus: {} })
  }

  async refreshMcpStatus(reconnect = false): Promise<void> {
    const request = this.captureSessionRequest(), version = ++this.mcpRequestVersion
    const { cwd, sessionOpenRevision, connection, storageScope, currentId, sessionKey } = this.frame
    const current = () => request.isCurrent() && version === this.mcpRequestVersion && this.peek('cwd') === cwd && this.peek('storageScope') === storageScope &&
      this.peek('sessionOpenRevision') === sessionOpenRevision && connection === 'online' && this.peek('connection') === 'online'
    if (!current()) return
    let reconnectFailed = false
    if (reconnect) {
      const config = this.peek('mcpConfig')
      if (!config?.hasManager || config.reloadBlocked) throw new Error('Reconnect is unavailable. Check MCP settings and refresh first.')
      try {
        const reply = await desktopCall(this.bridge, sessionKey, 'slash', { command: '/reload-mcp' })
        reconnectFailed = reply.configured !== true || !Array.isArray(reply.servers)
      } catch { reconnectFailed = true }
      if (!current()) return
    }
    try {
      const result = await desktopCall(this.bridge, sessionKey, 'mcp.status').catch(() => null)
      if (!current()) return
      const config = result && parseMcpConfigSnapshot(result)
      if (config) this.patch({ mcpConfig: config, mcpStatus: {} })
      else {
        if (!sessionKey) throw new Error('No workspace session')
        // Old mcp.settings.get isn't workspace-scoped on the daemon. Only use its global user
        // file for a positively matched local native session, and never trust its manager state.
        const session = await desktopCall(this.bridge, request.sessionKey, 'session.status', { history_limit: 0 })
        if (!current()) return
        const info = this.sessionOf(session), runtime = parseLegacyMcpStatus(info.mcp_status ?? session.mcp_status)
        const legacyScope = () => !!request.sessionKey && request.sessionKey === this.peek('sessionKey') && !!currentId && !!cwd &&
          !storageScope && !isVscodeHost() && !this.peek('acpBinding') && !info.acp_binding && !info.saved_acp_binding &&
          info.id === currentId && info.key === request.sessionKey && info.cwd === cwd
        const settings = legacyScope() ? await desktopCall(this.bridge, request.sessionKey, 'mcp.settings.get').catch(() => null) : undefined
        if (!current()) return
        this.patch(settings !== undefined && legacyScope()
          ? { mcpConfig: legacyMcpConfig(settings, runtime), mcpStatus: {} }
          : { mcpConfig: null, mcpStatus: runtime })
      }
    } catch {
      if (!current()) return
      throw new Error(reconnectFailed
        ? 'MCP reconnect failed and server status could not be refreshed. Check the daemon connection and mcp.json, then retry.'
        : 'Could not refresh MCP server status. Check the daemon connection and try again.')
    }
    if (reconnectFailed) throw new Error('Some MCP servers could not reconnect. Check the saved settings and the daemon logs.')
  }

  reloadMcp(): Promise<void> { return this.refreshMcpStatus(true) }

  private sessionsRefresh = 0
  private sessionsRead: { again: boolean } | null = null

  private refreshSessions(): void {
    if (this.sessionsRead) { this.sessionsRead.again = true; return }
    const read = { again: false }; this.sessionsRead = read; const revision = ++this.sessionsRefresh
    void this.bridge.getWorkspaceDirectories?.().then(wd => { if (JSON.stringify(this.getSnapshot().workspaceDirectories) !== JSON.stringify(wd)) this.patch({ workspaceDirectories: wd }) }).catch(e => this.patch({ workspaceError: desktopError(e) }))
    const saved = this.bridge.call('session.list', { kind: 'main', scope: 'global', limit: 60 }).then(r => normalize(r.sessions, this.frame.currentId)).catch(() => null)
    const active = this.bridge.call('session.active_list', { history_limit: 0 }).then(r => { this.seedBackgroundJobs(r.sessions); return normalize(r.sessions, this.frame.currentId) }).catch(() => null)
    void Promise.all([saved, active]).then(([savedRows, activeRows]) => {
      if (revision !== this.sessionsRefresh || (!savedRows && !activeRows)) return
      const currentId = this.frame.currentId, all = activeRows ?? this.frame.live, savedById = new Map((savedRows ?? []).map(r => [r.id, r]))
      const live = all.filter(r => r.kind === 'main' && r.id !== currentId && !(r.turns === 0 && r.untitled && r.status !== 'waiting')).map(row => {
        const sr = savedById.get(row.id)
        if (!sr) return row
        const provider = row.provider ?? sr.provider, branch = row.branch ?? sr.branch, activeAt = row.activeAt ?? sr.activeAt
        return provider === row.provider && branch === row.branch && activeAt === row.activeAt ? row : { ...row, ...(provider !== undefined ? { provider } : {}), ...(branch !== undefined ? { branch } : {}), ...(activeAt !== undefined ? { activeAt } : {}) }
      })
      const liveIds = new Set(live.map(r => r.id)), history = (savedRows ?? this.frame.sessions).filter(r => !liveIds.has(r.id) && r.id !== currentId)
      const sessionActivity: Record<string, number> = { ...this.frame.sessionActivity }
      for (const row of [...(savedRows ?? []), ...all]) if (row.activeAt !== undefined) sessionActivity[row.id] = Math.max(sessionActivity[row.id] ?? 0, row.activeAt)
      const prev = this.getSnapshot()
      if (JSON.stringify(prev.live) !== JSON.stringify(live) || JSON.stringify(prev.sessions) !== JSON.stringify(history) || JSON.stringify(prev.sessionActivity) !== JSON.stringify(sessionActivity)) this.patch({ live, sessions: history, sessionActivity })
      this.enrichUntitled(history)
      void this.readFactoryNames([...live, ...history])
    }).finally(() => { if (this.sessionsRead === read) this.sessionsRead = null; if (read.again) this.refreshSessions() })
  }

  private factoryNamesRead = 0
  private factoryNamesMissed = 0

  /** Asks only when the list shows a Darius job without its name, and at most twice a minute. */
  private async readFactoryNames(rows: readonly SessionRow[]): Promise<void> {
    const unnamed = (known: Readonly<Record<string, string>>) => rows.some(row => !row.provider && !known[row.id] && unnamedFactoryTitle(row.title))
    const known = this.peek('factoryNames') ?? {}
    if (!unnamed(known) || Date.now() - this.factoryNamesRead < 30_000 || this.peek('storageScope') !== '' || isVscodeHost()) return
    this.factoryNamesRead = Date.now()
    try {
      const result = await this.bridge.call('factory.names', {}), names = result.ok === true ? recOf(result.names) : null
      const next = { ...known, ...Object.fromEntries(Object.entries(names ?? {}).filter((entry): entry is [string, string] => typeof entry[1] === 'string' && !unnamedFactoryTitle(entry[1]))) }
      if (JSON.stringify(next) !== JSON.stringify(known)) this.patch({ factoryNames: next })
      if (!unnamed(next)) { this.factoryNamesMissed = 0; return }
    } catch { /* The list keeps the shared name. */ }
    // A runtime that has just started may not know every job yet. An older one never answers, so stop after a few tries.
    if (++this.factoryNamesMissed > 3) return
    const retry = setTimeout(() => { this.factoryNamesRead = 0; void this.readFactoryNames([...this.frame.live, ...this.frame.sessions]) }, 3_000 * this.factoryNamesMissed) as unknown as { unref?: () => void }
    retry.unref?.()
  }

  private enrichUntitled(rows: readonly SessionRow[]): void {
    for (const row of rows) {
      if (this.enriching.size >= 4) break
      if (!row.untitled || this.snippets[row.id] || this.enriching.has(row.id) || (this.snippetRetryAt.get(row.id) ?? 0) > Date.now()) continue
      this.enriching.add(row.id)
      let changed = false
      void this.bridge.call('session.status', { session_key: row.key, history_limit: 0 }).then(result => {
        const session = this.sessionOf(result)
        if (typeof session.preview === 'string' && session.preview.trim()) { this.snippets = { ...this.snippets, [row.id]: session.preview.slice(0, SNIPPET_CAP) }; changed = true; return }
        const transcript = session.transcript ?? session.messages
        if (!Array.isArray(transcript)) return
        for (const msg of transcript as unknown[]) {
          const r = recOf(msg)
          if (!r || r.role !== 'user') continue
          const c = r.content
          const rawText = typeof c === 'string' ? c : Array.isArray(c) ? c.map(p => (typeof recOf(p)?.text === 'string' ? (p as Record<string, unknown>).text as string : '')).join('') : ''
          const cleaned = rawText.replace(/\s+/g, ' ').trim()
          if (cleaned) { this.snippets = { ...this.snippets, [row.id]: cleaned.length > SNIPPET_CAP ? `${cleaned.slice(0, SNIPPET_CAP - 1)}…` : cleaned }; changed = true; break }
        }
      }).catch(() => {}).finally(() => {
        this.enriching.delete(row.id)
        if (!changed) { this.snippetRetryAt.delete(row.id); this.snippetRetryAt.set(row.id, Date.now() + 60_000); if (this.snippetRetryAt.size > 256) this.snippetRetryAt.delete(this.snippetRetryAt.keys().next().value!) }
        else { this.snippetRetryAt.delete(row.id); this.notify() }
      })
    }
  }

  private async setGoal(input: string): Promise<{ ok: boolean; text: string }> {
    try {
      const key = this.sessionKey, result = await this.bridge.call('session.goal', { session_key: key, input })
      const ok = result.ok === true, msg = str(result.text) || (ok ? 'ok' : 'command failed')
      if (key === this.sessionKey) this.patch({ goal: ok ? msg : this.frame.goal })
      this.builder.push('notification', { severity: ok ? 'info' : 'error', message: msg }); this.notify()
      return { ok, text: msg }
    } catch (error) { const msg = error instanceof Error ? error.message : String(error); this.fail(error); return { ok: false, text: msg } }
  }

  // ── Event stream ─────────────────────────────────────────────────────

  private matchesSession(payload: Readonly<Record<string, unknown>>, extraId = ''): boolean {
    const sid = str(payload.session_id)
    if (!sid) return true
    const known = [this.frame.currentId, this.sessionKey, extraId].filter(Boolean)
    return !known.length || known.includes(sid)
  }

  private foldToolPushChanges(id: string, payload: Readonly<Record<string, unknown>>, meta: ToolPushMeta | null | undefined, recordRollback: boolean): void {
    if (!meta || (meta.diffs.length === 0 && !meta.stats)) return
    if (meta.diffs.length > 1) {
      let foldedAny = false
      const rollback: Array<{ readonly path: string; readonly previous: DiffFile | undefined }> = []
      for (const entry of meta.diffs) {
        const entryStats = editStatsOf(payload.name, {}, entry, payload.locations)
        if (!entryStats) continue
        foldedAny = true
        if (recordRollback) rollback.push({ path: entryStats.path, previous: this.changes.get(entryStats.path) })
        this.foldChange(entryStats, {}, str(payload.name), entry)
      }
      if (foldedAny && id) { this.foldedToolIds.add(id); if (recordRollback) this.pendingChangeDeltas.set(id, rollback) }
    } else if (meta.stats) {
      if (id) { this.foldedToolIds.add(id); if (recordRollback) this.pendingChangeDeltas.set(id, [{ path: meta.stats.path, previous: this.changes.get(meta.stats.path) }]) }
      this.foldChange(meta.stats, meta.args as Record<string, unknown>, str(payload.name), meta.diffs[0] ?? null)
    }
  }

  private nativeModelPicker(): boolean {
    return !isVscodeHost() && ![this.peek('acpBinding'), this.peek('savedAcpBinding')].some(b => b && b.transport !== 'native')
  }

  private isModelFallbackWarning(payload: Readonly<Record<string, unknown>>): boolean {
    const message = str(payload.message)
    if (!message.startsWith(MODEL_FALLBACK_PREFIX) || (payload.severity ?? payload.level) !== 'warning' ||
        payload.category || payload.type || payload.body || payload.error || payload.skill || !this.nativeModelPicker()) return false
    // Match Composer: preserve notifications on older layouts.
    const root = typeof document !== 'undefined' ? document.documentElement : undefined
    const style = root?.getAttribute?.('data-style') ?? root?.dataset.style
    return style === 'vibes' || style === 'neo' || Boolean(this.peek('factory')?.selected)
  }

  private onEvent(event: DaemonEvent): void {
    const { type, payload } = event
    if (type === 'desktop_connection') {
      if (payload.online === false) this.wentOffline(new Error('Connection lost. Reconnecting to your session.'))
      else if (payload.online === true && this.frame.connection !== 'online' && !this.frame.noWorkspace) this.retryConnection()
      return
    }
    if (type === 'session_attention') { void this.refreshSessions(); return }
    if (type === 'notification' && this.isModelFallbackWarning(payload)) {
      if (this.matchesSession(payload)) this.patch({ models: [], modelsLoading: false, modelCatalogRevision: (this.peek('modelCatalogRevision') ?? 0) + 1 })
      return
    }
    this.pushLog(type, payload)
    if (type === 'learning_changed') {
      if (str(payload.workspace) !== (this.frame.learning?.workspace ?? this.frame.cwd)) return
      try { this.patch({ learningCounts: learningCounts(payload.counts) }) } catch (e) { this.patch({ learningError: desktopError(e) }) }
      void this.refreshLearning(); return
    }
    if (type === 'swarm_event') { if (this.matchesSession(payload, this.frame.swarm?.session_id ?? '')) this.applySwarmEvent(payload); return }
    if (type === 'btw_event') { if (this.matchesSession(payload)) this.applyBtwEvent(payload); return }
    if (type === 'acp_status') {
      if (!this.matchesSession(payload)) return
      const binding = parseAcpSessionBinding(payload.binding), agents = Array.isArray(payload.agents) ? parseAcpExternalAgents(payload.agents) : undefined
      const wasExternal = this.isExternalAcpConnected(), isConnectedExternal = Boolean(binding?.connected && binding.transport !== 'native')
      const runtimeTransitioned = wasExternal !== isConnectedExternal, statusError = binding?.error ?? (str(payload.error) || null)
      const statusAuthMethods = parseAcpAuthMethods(payload.auth_methods ?? payload.authMethods)
      const statusAuthRequired = !isConnectedExternal && (payload.auth_required === true || payload.authRequired === true || statusAuthMethods.length > 0)
      const fallbackSaved = !isConnectedExternal && binding && binding.transport !== 'native' ? { ...binding, connected: false } : !isConnectedExternal && statusError && this.frame.acpBinding && this.frame.acpBinding.transport !== 'native' ? { ...this.frame.acpBinding, connected: false } : undefined
      this.acpLoadVersion += 1
      this.patch({
        acpBinding: isConnectedExternal ? binding : null,
        ...(isConnectedExternal ? { savedAcpBinding: null, providerRelay: null, modelMenuOpen: false, pickerOpen: false, reasoningPickerOpen: false, delegationMenuOpen: false, skillSuggestions: [] } : fallbackSaved !== undefined ? { savedAcpBinding: fallbackSaved } : {}),
        acpConnecting: false, acpError: statusError, acpAuthRequired: statusAuthRequired, acpAuthMethods: statusAuthRequired ? statusAuthMethods : [],
        ...(!isConnectedExternal && wasExternal ? { approval: null, question: null, waitingInteractions: [] } : {}), ...(agents ? { acpAgents: agents } : {}),
        ...(runtimeTransitioned ? { swarm: null, swarmMessages: [], swarmInspect: null, swarmInspectTarget: null } : {}),
      })
      if (runtimeTransitioned) { void this.refreshSwarm({ silent: true }); this.refreshProviderRelay() }
      return
    }
    // Session adoption and its pending interactions are delivered in one batch.
    const eventSession = str(payload.session_id), currentId = this.peek('currentId')
    if (eventSession && currentId && eventSession !== currentId) { this.onBackgroundEvent(type, payload, eventSession); return }
    switch (type) {
      case 'subagent_event': {
        const fleet = foldAgentEvent(this.peek('fleet'), payload), status = str(payload.status).toLowerCase()
        if (status === 'completed' || status === 'succeeded' || status === 'failed' || status === 'cancelled' || status === 'interrupted') this.patch({ fleet })
        else this.patchSoft({ fleet })
        this.syncAgentMembersFromFleet(fleet); return
      }
      case 'turn_begin': {
        this.turnCount += 1; this.turnStartTotals = this.changeTotals(); this.failure = null; this.turnError = null; this.builder.finalize()
        const user = typeof payload.user_input === 'string' ? payload.user_input : typeof payload.text === 'string' ? payload.text : ''
        if (user) {
          const cleanUser = withoutTurnContext(user).trim(), unprefixed = /^user:\s+/i.test(cleanUser) ? cleanUser.replace(/^user:\s+/i, '').trim() : ''
          const lines = cleanUser.includes('\n') ? cleanUser.split('\n').map(l => l.trim()).filter(Boolean) : []
          const matchesJoined = lines.length > 1 && lines.every(l => { const s = /^user:\s+/i.test(l) ? l.replace(/^user:\s+/i, '').trim() : l; return this.recentSteerTexts.has(l) || this.recentSteerTexts.has(s) })
          const matchesRecent = Boolean(matchesJoined || (cleanUser && this.recentSteerTexts.has(cleanUser)) || (unprefixed && this.recentSteerTexts.has(unprefixed)))
          const displayUser = unprefixed && matchesRecent ? unprefixed : cleanUser
          this.lastUser = displayUser
          const currentBlocks = this.builder.snapshot(this.peek('turnActive')), last = currentBlocks.at(-1), opt = this.optimisticSubmissions.get(this.sessionKey)
          const matchesOpt = Boolean(opt && (opt.text === user || opt.text === displayUser))
          const alreadyShown = matchesOpt && currentBlocks.some(b => b.kind === 'user' && b.id === opt!.id && (b.text === user || b.text === displayUser))
          if (matchesOpt && opt) { opt.acknowledged = true; this.optimisticSubmissions.delete(this.sessionKey) }
          const alreadyAtTail = Boolean(last?.kind === 'user' && (last.text === user || last.text === displayUser || (unprefixed && last.text === unprefixed)))
          const alreadyNearTail = Boolean(matchesJoined || ((matchesRecent || Boolean(unprefixed)) && currentBlocks.slice(-8).some(b => b.kind === 'user' && (b.text === displayUser || (unprefixed && b.text === unprefixed)))))
          if (matchesRecent) {
            this.recentSteerTexts.delete(displayUser); if (cleanUser) this.recentSteerTexts.delete(cleanUser)
            for (const l of lines) { this.recentSteerTexts.delete(l); this.recentSteerTexts.delete(/^user:\s+/i.test(l) ? l.replace(/^user:\s+/i, '').trim() : l) }
          }
          if (!alreadyShown && !harnessOriginOf(payload.origin) && !alreadyAtTail && !alreadyNearTail) {
            const turnImages = safeDataImageUrls(payload.images), blockId = this.builder.pushUser(displayUser, false, turnImages)
            if (typeof payload.image_count === 'number' && payload.image_count > turnImages.length) void this.hydrateRemoteUserImages(blockId, displayUser)
          }
        }
        this.preparingSubmissions.delete(this.sessionKey)
        for (const [id, steer] of this.pendingSteers) if (steer.session === this.sessionKey && steer.turnEnded) this.pendingSteers.delete(id)
        this.builder.finalize(); this.carryRunningAgents()
        this.startTurn(); this.refreshFleet(); return
      }
      case 'text_part': {
        this.setMetricPhase('llm', true)
        const t = payload.text
        if (typeof t === 'string' && t.length > 0) { const rem = MAX_AGENT_TEXT_CHARS - this.agentText.length; if (rem > 0) this.agentText += t.length <= rem ? t : t.slice(0, rem) }
        this.builder.push(type, payload); this.notify(SLICE_TRANSCRIPT); return
      }
      case 'think_part':
        this.setMetricPhase('llm', true); this.builder.push(type, payload); this.notify(SLICE_TRANSCRIPT); return
      case 'notification': {
        const approval = this.peek('approval')
        if (payload.category === 'plan_review' && approval?.reviewingPlan && approval.id === payload.request_id) this.patch({ approval: { ...approval, reviewingPlan: false } })
        if (payload.category === 'reflection' && payload.type === 'proposal') void this.refreshLearning()
        if (payload.category === 'slash' && payload.type === 'result') this.slashResult = { sessionKey: this.sessionKey, text: str(payload.body) || str(payload.message) }
        const suggestion = skillSuggestionOf(payload.skill)
        if (suggestion) this.patch({ skillSuggestions: [...this.peek('skillSuggestions').filter(r => r.skillName !== suggestion.skillName), suggestion].slice(-32) })
        const body = str(payload.body) || str(payload.message)
        if (body.startsWith('Resume repaired this transcript:')) { const tail = this.builder.snapshot(this.frame.turnActive).at(-1); if (tail?.kind === 'notice' && tail.text === body) return }
        const severity = String(payload.severity ?? payload.level ?? 'info').toLowerCase()
        if (body && (severity.includes('error') || severity.includes('fatal'))) { this.preparingSubmissions.delete(this.sessionKey); if (this.frame.turnActive) this.turnError = body }
        this.builder.push(type, payload); this.notify(SLICE_TRANSCRIPT); return
      }
      case 'tool_result': {
        const okResult = payload.permitted !== false && !payload.error && !toolFailureText(payload), name = str(payload.name)
        if (okResult) {
          const todos = todosFromResult(payload.name, payload.return_value)
          if (todos !== null) this.patch({ todos })
          if (Array.isArray(payload.display_blocks)) { for (const b of payload.display_blocks) if (b?.type === 'todo') { const t = todoItemsOf(b.items); if (t !== null) this.patch({ todos: t }) } }
        }
        if (GOAL_WRITE_TOOLS.has(name)) void this.refreshGoal()
        if (/(^|[.:/])(swarm|post_message|swarm_overview)$/i.test(name)) void this.refreshSwarm({ silent: true })
        if (/(^|[.:])workflow$/i.test(name)) this.foldWorkflowResult(payload.return_value ?? payload.result)
        const meta = this.builder.push('tool_result', payload), id = meta?.id || str(payload.tool_call_id) || str(payload.id)
        if (id) {
          this.pendingAgentCalls.delete(id); this.activeMetricTools.delete(id)
          if (!okResult) {
            const snapshots = this.pendingChangeDeltas.get(id)
            if (snapshots) {
              this.pendingChangeDeltas.delete(id); this.foldedToolIds.delete(id)
              for (let i = snapshots.length - 1; i >= 0; i -= 1) { const s = snapshots[i]!; if (s.previous) this.changes.set(s.path, s.previous); else this.changes.delete(s.path) }
              this.patch({ changes: [...this.changes.values()].sort((a, b) => a.path.localeCompare(b.path)) })
            }
          } else this.pendingChangeDeltas.delete(id)
        }
        if (okResult && (!id || !this.foldedToolIds.has(id))) this.foldToolPushChanges(id, payload, meta, false)
        const durationMs = Math.max(0, num(payload.duration_ms) ?? 0), enterLlm = this.activeMetricTools.size === 0 && this.metricPhaseValue !== 'llm'
        if (enterLlm) this.metricPhaseValue = 'llm'
        this.patchSoft({ toolDurationMs: this.peek('toolDurationMs') + durationMs, toolSteps: this.peek('toolSteps') + 1, ...(enterLlm ? { metricPhase: 'llm' as const, metricPhaseStartedAt: Date.now() } : {}) })
        if (isAgentFamilyTool(payload.name)) {
          const reports = agentReceiptRows(payload.return_value ?? payload.result), members = [...this.agentMembers.values()].filter(m => m.key.startsWith(`${id}:`))
          for (const [index, value] of reports.entries()) {
            const report = recOf(value) ?? {}, runtimeId = str(report.id) || str(report.conversation_id) || str(report.conversationId)
            if (!runtimeId || !str(report.status)) continue
            const member = members[index], curFleet = this.peek('fleet'), prev = curFleet.find(r => r.id === runtimeId), title = str(report.title) || prev?.title || member?.title || runtimeId
            if (member) this.agentMembers.set(member.key, { ...member, runtimeId, title, status: agentStatusOf(str(report.status)) })
            const row: SessionRow = {
              ...(prev ?? { id: runtimeId, key: runtimeId, age: '', current: false, kind: 'subagent', turns: 0, messages: 0, cwd: '', untitled: false }), title, status: str(report.status),
              agentDetails: { filesRead: [], filesWritten: [], ...prev?.agentDetails, summary: str(report.summary), error: str(report.error), model: str(report.model) || prev?.agentDetails?.model || '', baseAgent: str(report.agent_id) || member?.baseAgent || prev?.agentDetails?.baseAgent || '', goal: member?.prompt || prev?.agentDetails?.goal || '', requestKey: member?.key || prev?.agentDetails?.requestKey || '', lastReceiptAt: Date.now() },
            }
            this.patch({ fleet: [...curFleet.filter(r => r.id !== runtimeId), row] })
          }
          if (reports.length) this.builder.pushAgents([...this.agentMembers.values()])
          this.refreshFleet()
        }
        const spawnError = meta?.error ?? toolFailureText(payload)
        if (id && this.agentMembers.size > 0 && (spawnError || isRunWorkflowTool(payload.name))) {
          const rawVal = payload.return_value ?? payload.result, bg = spawnError ? null : extractWorkflowBackgroundTask(rawVal)
          const firstLine = spawnError ? '' : (workflowOutputText(rawVal).trim().split('\n')[0]?.slice(0, 140) || '')
          let touched = false
          for (const [key, m] of this.agentMembers) {
            if (!key.startsWith(`${id}:`) || m.runtimeId || m.status !== 'working') continue
            this.agentMembers.set(key, spawnError ? { ...m, status: 'failed', error: spawnError } : bg ? { ...m, backgroundTaskId: bg.taskId, activity: `Running in Activity (${bg.shortId})`, summary: `Background workflow ${bg.shortId} is running in Activity.` } : { ...m, status: 'completed', finishedAt: Date.now(), ...(firstLine ? { summary: firstLine } : {}) })
            touched = true
          }
          if (touched) this.builder.pushAgents([...this.agentMembers.values()])
        }
        if (this.pendingAgentCalls.size === 0 && ![...this.agentMembers.values()].some(m => m.status === 'working' && !m.backgroundTaskId)) this.stopFleetPoll()
        this.notify(SLICE_TRANSCRIPT | SLICE_TELEMETRY); return
      }
      case 'tool_update': {
        const tid = str(payload.tool_call_id) || str(payload.id)
        if (tid) this.activeMetricTools.add(tid)
        this.setMetricPhase('tool', true); this.builder.push('tool_update', payload); this.notify(SLICE_TRANSCRIPT); return
      }
      case 'tool_call': {
        const meta = this.builder.push('tool_call', payload), tid = meta?.id || str(payload.tool_call_id) || str(payload.id)
        this.foldToolPushChanges(tid, payload, meta, true)
        if (tid) this.activeMetricTools.add(tid)
        this.setMetricPhase('tool', true)
        if (isAgentFamilyTool(payload.name)) {
          const id = str(payload.tool_call_id) || str(payload.id)
          if (id) this.pendingAgentCalls.add(id)
          if (id && isSpawnTool(payload.name)) {
            for (const m of spawnMembersOf(payload.name, meta?.args ?? payload.arguments, id)) this.agentMembers.set(m.key, m)
            this.builder.pushAgents([...this.agentMembers.values()])
          }
          this.refreshFleet(); this.startFleetPoll()
        }
        this.notify(SLICE_TRANSCRIPT); return
      }
      case 'steer_applied': {
        const contents = Array.isArray(payload.contents) ? payload.contents.filter((v): v is string => typeof v === 'string') : []
        if (!contents.length) break
        const isExpanded = (raw: string, applied: string) => raw !== '' && (
          (applied.startsWith('<attached_files>\n') && applied.endsWith(`</attached_files>\n\n${raw}`)) ||
          (applied.startsWith('[Immortals Coordinator ACTIVE') && applied.endsWith(`\n\n${raw}`)))
        let queue = this.queue, shownOther = false
        const attachments = Array.isArray(payload.attachments) ? payload.attachments.map(recOf) : []
        for (const [position, content] of contents.entries()) {
          const clean = content.trim(), attached = attachments.find(a => a?.index === position) ?? (contents.length === 1 ? payload : {})
          const appliedImages = safeDataImageUrls(attached.images)
          if (clean) this.recentSteerTexts.add(clean)
          let ours = false, index = queue.findIndex(i => i.text === clean)
          if (index < 0) index = queue.findIndex(i => isExpanded(i.text, clean))
          if (index >= 0) { queue = [...queue.slice(0, index), ...queue.slice(index + 1)]; ours = true }
          const pendings = [...this.pendingSteers.entries()].filter(([, s]) => s.session === this.sessionKey && !s.applied)
          const matched = pendings.find(([, s]) => s.text === clean) ?? pendings.find(([, s]) => isExpanded(s.text, clean))
          if (matched) {
            const [id, s] = matched; s.applied = true; ours = true
            if (!s.shown && clean) { s.blockId = this.builder.pushFollowUp(s.text, s.images); s.shown = true; shownOther = true }
            if (s.rpcSettled && (s.echoed || s.turnEnded) && s.applied) this.pendingSteers.delete(id)
          }
          if (!ours && (clean || appliedImages.length)) {
            const tail = this.getSnapshot().blocks.at(-1)
            if (!(tail?.kind === 'user' && tail.text.trim() === clean)) {
              const blockId = this.builder.pushFollowUp(clean, appliedImages); shownOther = true
              if (typeof attached.image_count === 'number' && attached.image_count > appliedImages.length) void this.hydrateRemoteUserImages(blockId, clean)
            }
          }
        }
        if (queue !== this.queue) { this.queue = queue; this.patch({ queue }) }
        else if (shownOther) this.flushSync()
        return
      }
      case 'steer_input': {
        const content = str(payload.content), trimmed = content.trim()
        if (!trimmed) return
        const id = str(payload.client_steer_id), byId = id ? this.pendingSteers.get(id) : undefined
        const matched = byId && byId.session === this.sessionKey ? ([id, byId] as const) : [...this.pendingSteers.entries()].find(([, i]) => i.session === this.sessionKey && i.text === trimmed && !i.echoed)
        const pending = matched?.[1]
        if (pending) pending.echoed = true
        if (!pending?.shown) {
          const blockId = this.builder.pushFollowUp(content, pending?.images ?? safeDataImageUrls(payload.images))
          if (pending) { pending.shown = true; pending.blockId = blockId }
          this.flushSync()
        }
        if (matched && pending && pending.rpcSettled && pending.echoed && pending.applied) this.pendingSteers.delete(matched[0])
        return
      }
      case 'background_changed': if (payload.interactions_changed === true) this.refreshSessions(); else void this.syncWorkflowMembersFromBackground(); return
      case 'session_title': { const t = str(payload.title); if (t && (!payload.session_id || str(payload.session_id) === this.frame.currentId)) this.patch({ currentTitle: t }); return }
      case 'agent_preset_selected': { const s = str(payload.agent_preset); if (s) this.patch({ currentAgentPreset: s }); return }
      case 'channel_status': this.applyChannelStatus(channelStatusFrom(payload)); return
      case 'status_update': {
        const now = Date.now()
        if ('model' in payload || payload.turn_count !== undefined || now - this.lastRelayRefreshAt >= 3_000) { this.lastRelayRefreshAt = now; this.refreshProviderRelay() }
        const curCompacting = this.peek('compacting'), curLlmSteps = this.peek('llmSteps'), curLlmDuration = this.peek('llmDurationMs')
        const patch: Record<string, unknown> = {}
        let structural = false
        if (payload.kind === 'compressing') { patch.compacting = str(payload.text) || 'Compacting the conversation…'; structural = true }
        else if (curCompacting && (payload.kind === 'compaction' || payload.turn_count !== undefined)) { patch.compacting = undefined; structural = true }
        if (payload.kind === 'network_retry' && this.peek('turnActive')) {
          patch.networkRetrying = true; patch.retryProgress = retryProgressFrom(payload, now); structural = true
        }
        if (typeof payload.cwd_missing === 'boolean' && payload.cwd_missing !== (this.peek('cwdMissing') === true)) { patch.cwdMissing = payload.cwd_missing; structural = true }
        if (payload.kind === 'provider_ready') { patch.networkRetrying = false; patch.retryProgress = null; structural = true }
        if (payload.kind === 'plan') { const t = todoItemsOf(payload.todos); if (t !== null) { patch.todos = t; structural = true } }
        if (payload.kind === 'focus') patch.liveFocus = str(payload.text).trim() || null
        if (typeof payload.model === 'string' && payload.model) { patch.model = payload.model; structural = true }
        if (typeof payload.context_tokens === 'number') patch.contextTokens = payload.context_tokens
        if (typeof payload.max_context === 'number') patch.contextMax = payload.max_context > 0 ? payload.max_context : null
        const cumulative = payload.llm_steps !== undefined || payload.turn_count !== undefined
        if (cumulative) structural = true
        if (typeof payload.llm_duration_ms === 'number' && Number.isFinite(payload.llm_duration_ms)) {
          if (cumulative) { patch.llmDurationMs = Math.max(0, payload.llm_duration_ms); patch.llmSteps = Math.max(0, Math.trunc(typeof payload.llm_steps === 'number' ? payload.llm_steps : curLlmSteps)) }
          else { patch.llmDurationMs = curLlmDuration + Math.max(0, payload.llm_duration_ms); patch.llmSteps = curLlmSteps + 1; patch.metricPhase = 'llm'; patch.metricPhaseStartedAt = now; this.metricPhaseValue = 'llm' }
        }
        if (typeof payload.ttft_ms === 'number' && Number.isFinite(payload.ttft_ms)) { this.ttftSamples += 1; this.ttftTotalMs += Math.max(0, payload.ttft_ms); patch.ttftMs = this.ttftTotalMs / this.ttftSamples }
        const inToks = num(payload.total_input_tokens) ?? num(payload.input_tokens), outToks = num(payload.total_output_tokens) ?? num(payload.output_tokens)
        if (inToks !== null) patch.inputTokens = Math.max(0, inToks)
        if (outToks !== null) patch.outputTokens = Math.max(0, outToks)
        if (typeof payload.tokens_per_second === 'number' && Number.isFinite(payload.tokens_per_second)) patch.tokensPerSecond = payload.tokens_per_second
        const cr = num(payload.cache_read_tokens), cw = num(payload.cache_creation_tokens)
        if (cr !== null) patch.cacheReadTokens = cr
        if (cw !== null) patch.cacheWriteTokens = cw
        if (typeof payload.cache_hit_rate === 'number' && Number.isFinite(payload.cache_hit_rate)) patch.cacheHitRate = Math.max(0, Math.min(1, payload.cache_hit_rate))
        else { const pt = (cr ?? 0) + (cw ?? 0) + (inToks ?? 0); if ((cr !== null || cw !== null) && inToks !== null && pt > 0) patch.cacheHitRate = (cr ?? 0) / pt }
        const cost = costUsdFromPayload(payload); if (cost !== null) patch.costUsd = cost
        if ('model' in payload) { patch.costBasis = payload.cost_basis === 'subscription' ? 'subscription' : null; structural = true }
        if (typeof payload.plan_mode === 'boolean') { patch.planMode = payload.plan_mode; structural = true }
        if (payload.delegation_mode === 'off' || payload.delegation_mode === 'auto' || payload.delegation_mode === 'eager') { patch.delegationMode = payload.delegation_mode; structural = true }
        const harnessMode = harnessModeValue(payload.harness_mode)
        if (harnessMode) { patch.harnessMode = harnessMode; structural = true }
        if (typeof payload.reasoning_effort === 'string' && payload.reasoning_effort) { patch.reasoningEffort = payload.reasoning_effort; structural = true }
        if (typeof payload.permission_mode === 'string' && payload.permission_mode) { patch.permissionMode = payload.permission_mode; structural = true }
        if (structural) this.patch(patch); else this.patchSoft(patch)
        return
      }
      case 'usage': {
        const patch: Record<string, unknown> = {}, used = num(payload.context_tokens) ?? num(payload.used), max = num(payload.max_context) ?? num(payload.size)
        const inT = num(payload.total_input_tokens) ?? num(payload.input_tokens), outT = num(payload.total_output_tokens) ?? num(payload.output_tokens)
        const cr = num(payload.cache_read_tokens), cw = num(payload.cache_creation_tokens), cost = costUsdFromPayload(payload)
        if (used !== null) patch.contextTokens = Math.max(0, used)
        if (max !== null) patch.contextMax = max > 0 ? max : null
        if (inT !== null) patch.inputTokens = Math.max(0, inT)
        if (outT !== null) patch.outputTokens = Math.max(0, outT)
        if (cr !== null) patch.cacheReadTokens = Math.max(0, cr)
        if (cw !== null) patch.cacheWriteTokens = Math.max(0, cw)
        if (cost !== null) patch.costUsd = cost
        if (Object.keys(patch).length > 0) this.patchSoft(patch)
        return
      }
      case 'approval_request': {
        const id = str(payload.id) || str(payload.request_id)
        if (!id || this.peek('approval')?.id === id) return
        const inputs = recOf(payload.inputs) ?? recOf(payload.arguments), diffs = parseStructuredDiffs(payload.diffs, payload.diff), diff = diffs[0] ?? null
        const options: ApprovalOption[] = (Array.isArray(payload.options) ? payload.options : []).flatMap(raw => {
          const r = recOf(raw), optionId = r ? (str(r.option_id) || str(r.optionId)) : '', warning = r ? str(r.warning) : ''
          return r && optionId ? [{ optionId, name: str(r.name) || optionId, kind: str(r.kind) || 'unknown', ...(warning ? { warning } : {}) }] : []
        })
        const allowPermanent = typeof payload.allow_permanent === 'boolean' ? payload.allow_permanent : options.length > 0 ? options.some(o => o.kind === 'allow_always') : undefined
        const toolName = str(payload.tool_name) || str(payload.name)
        this.enqueueInteraction({
            id, action: str(payload.action),
            ...(payload.tool_name === 'ExitPlanModeTool' && payload.can_delegate_plan === true && !this.isExternalAcpConnected() ? { canDelegatePlan: true, ...(str(payload.plan_id) ? { planId: str(payload.plan_id) } : {}) } : {}),
            description: str(payload.description) || `${str(payload.name)} ${str(JSON.stringify(payload.arguments ?? ''))}`.trim(),
            ...(str(payload.tool_call_id) ? { toolCallId: str(payload.tool_call_id) } : {}), ...(toolName ? { toolName } : {}), ...(inputs ? { inputs } : {}),
            ...(str(payload.cwd) ? { cwd: str(payload.cwd) } : {}), ...(str(payload.reason) ? { reason: str(payload.reason) } : {}),
            ...(str(payload.permission_mode) ? { permissionMode: str(payload.permission_mode) } : {}), ...(allowPermanent !== undefined ? { allowPermanent } : {}),
            ...(diff ? { diff } : {}), ...(diffs.length ? { diffs } : {}), ...(options.length ? { options } : {}),
        })
        return
      }
      case 'question_request': {
        const requestId = str(payload.id) || str(payload.request_id), mode: 'form' | 'url' | undefined = payload.mode === 'url' ? 'url' : payload.mode === 'form' ? 'form' : undefined
        const url = str(payload.url) || undefined, elicitationId = str(payload.elicitation_id) || str(payload.elicitationId) || undefined, message = str(payload.message) || undefined
        const parsedItems = (Array.isArray(payload.questions) ? payload.questions : mode === 'url' ? [] : [{ ...payload, id: str(payload.question_id) || 'answer' }]).map(raw => {
          const item = recOf(raw) ?? {}
          return { id: str(item.id) || 'answer', question: str(item.question) || str(item.prompt) || str(item.message), options: Array.isArray(item.options) ? item.options.map(o => str(o) || str(recOf(o)?.label)).filter(Boolean) : [], allowFreeform: (item.allow_free_form ?? item.allow_freeform ?? item.allowFreeform) !== false, ...(item.multi_select === true || item.multiSelect === true ? { multiSelect: true } : {}), ...(str(item.placeholder) ? { placeholder: str(item.placeholder) } : {}) }
        }).filter(i => i.question)
        const items = parsedItems.length ? parsedItems : mode === 'url' && url ? [{ id: 'url_consent', question: message || 'Open external link to continue', options: ['Open link & continue', 'Decline'], allowFreeform: false }] : []
        if (!requestId || !items.length) return
        const local = !mode && !this.isExternalAcpConnected()
        const review = local && payload.superagent_review === 'needs_user' ? { needsOwner: true }
          : local && payload.can_delegate === true ? (payload.superagent_review === 'reviewing' ? { replyState: 'reviewing' as const } : { canDelegate: true }) : {}
        const question = { requestId, toolCallId: str(payload.tool_call_id), items, ...review, ...(mode ? { mode } : {}), ...(url ? { url } : {}), ...(elicitationId ? { elicitationId } : {}), ...(message ? { message } : {}) }
        this.enqueueInteraction(question)
        if (mode !== 'url' && isPlanReview(question) && this.agentText.trim()) this.capturePlan(this.agentText)
        return
      }
      case 'question_response':
      case 'question_resolved': {
        const id = str(payload.id) || str(payload.request_id)
        if (payload.answered_by === 'superagent') {
          const values = Object.values(recOf(payload.answers) ?? {}).filter(v => typeof v === 'string').join(' · ')
          this.builder.push('notification', { message: values ? `Superagent answered “${values}”` : 'Superagent answered this question.' })
          this.notify()
        }
        this.resolveInteraction('question', id, str(payload.elicitation_id) || str(payload.elicitationId))
        return
      }
      case 'approval_response': {
        const id = str(payload.request_id) || str(payload.id), decision = payload.plan_decision
        if (payload.decided_by === 'xerxes' && (decision === 'continue' || decision === 'revise')) {
          const pending = [this.peek('approval'), ...(this.peek('waitingInteractions') ?? [])]
          if (pending.some(item => item && 'id' in item && item.id === id && item.toolName === 'ExitPlanModeTool')) {
            this.builder.pushPlanDecision(decision, str(payload.feedback))
            this.notify()
          }
        }
        this.resolveInteraction('approval', id)
        return
      }
      case 'turn_end': {
        // Factory decisions belong to the worker, not a parent prompt. Only a
        // matching response may dismiss them, including during lease replay.
        if (this.peek('factory')?.run && !this.peek('turnActive')) return
        if (payload.unstarted === true && (this.peek('question') || this.peek('approval'))) return
        const stopReason = typeof payload.stop_reason === 'string' ? payload.stop_reason : ''
        for (const [id, steer] of this.pendingSteers) {
          if (steer.session !== this.sessionKey || !steer.rpcSettled) continue
          if (steer.applied || stopReason === 'cancelled') this.pendingSteers.delete(id); else steer.turnEnded = true
        }
        this.preparingSubmissions.delete(this.sessionKey)
        if (this.frame.planMode && this.agentText.trim()) this.capturePlan(this.agentText)
        this.agentText = ''; this.builder.finalize()
        const totals = this.changeTotals()
        if (totals.adds !== this.turnStartTotals.adds || totals.dels !== this.turnStartTotals.dels) this.builder.pushCheckpoint(this.turnCount, totals)
        const turnEndError = typeof payload.error === 'string' && payload.error.trim() ? payload.error.trim() : ''
        const turnEndFailed = payload.failed === true || stopReason === 'provider_failed' || stopReason === 'turn_failed'
        const failureError = turnEndError || this.turnError || (turnEndFailed ? (stopReason === 'provider_failed' ? 'The provider request failed.' : 'Turn failed.') : '')
        if (failureError) this.failure = { error: failureError, turn: this.turnCount, lastUser: this.lastUser }
        if (this.interruption?.session === this.sessionKey) this.interruption.queued = this.queue
        this.turnError = null; this.stopTick(); this.queue = []; this.pendingAgentCalls.clear(); this.activeMetricTools.clear()
        if (![...this.agentMembers.values()].some(m => m.status === 'working' && !m.backgroundTaskId)) this.stopFleetPoll()
        const elapsedSeconds = this.frame.turnStartedAt != null ? Math.max(this.frame.turnSeconds, Math.floor((Date.now() - this.frame.turnStartedAt) / 1000)) : this.frame.turnSeconds
        this.patch({ turnActive: false, compacting: undefined, networkRetrying: false, retryProgress: null, liveFocus: null, turnSeconds: elapsedSeconds, turnStartedAt: null, turnFailed: this.failure !== null, failed: this.failure, queue: this.queue, metricPhase: null, metricPhaseStartedAt: null, approval: null, question: null, waitingInteractions: [] })
        void this.refreshGoal(); this.refreshFleet(); this.loadSkillSuggestions(); this.loadCreatorTrace(); void this.refreshSessions(); return
      }
      case 'local_setup': {
        const job = localSetupJobView(payload.job)
        if (!job) break
        this.patch({ localSetup: { ...this.frame.localSetup, job } })
        if (job.state === 'done') void this.localSetupFinished()
        return
      }
      default: break
    }
    this.notify()
  }

  private foldChange(stats: { path: string; adds: number; dels: number; isNew: boolean }, args: Record<string, unknown>, name: string, structuredDiff?: StructuredDiffPayload | null): void {
    const previous = this.changes.get(stats.path)
    const strField = (...keys: string[]) => { for (const k of keys) if (typeof args[k] === 'string') return args[k] as string; return undefined }
    const argOld = strField('old_string', 'Target', 'old_text', 'oldText'), argNew = strField('new_string', 'Replacement', 'new_text', 'newText', 'content', 'Content')
    const splitDiffLines = (s: string | undefined) => (s ? s.replace(/\r\n/g, '\n').replace(/\n$/, '').split('\n') : [])
    let oldLines: readonly string[] = [], newLines: readonly string[] = []
    if (argOld !== undefined || argNew !== undefined) { oldLines = splitDiffLines(argOld); newLines = splitDiffLines(argNew) }
    else if (structuredDiff) {
      if (structuredDiff.oldText && structuredDiff.newText) { const span = trimmedChangedLines(structuredDiff.oldText, structuredDiff.newText, 0); oldLines = span.before; newLines = span.after }
      else { oldLines = splitDiffLines(structuredDiff.oldText); newLines = splitDiffLines(structuredDiff.newText) }
    }
    const hunk: DiffLine[] = [{ kind: 'hunk', text: `@@ ${stats.path} @@` }]
    for (const line of oldLines) hunk.push({ kind: 'del', text: line })
    for (const line of newLines) hunk.push({ kind: 'add', text: line })
    const combinedHunks = [...(previous?.hunks ?? []), ...hunk]
    const boundedHunks = combinedHunks.length > MAX_DIFF_LINES_PER_FILE ? [...combinedHunks.slice(0, MAX_DIFF_LINES_PER_FILE - 1), { kind: 'hunk' as const, text: `@@ … (${combinedHunks.length - MAX_DIFF_LINES_PER_FILE + 1} lines truncated) @@` }] : combinedHunks
    const prevTurns = previous ? (previous.turns ?? [previous.turn]) : []
    this.changes.set(stats.path, {
      path: stats.path, adds: (previous?.adds ?? 0) + stats.adds, dels: (previous?.dels ?? 0) + stats.dels,
      isNew: previous?.isNew ?? (stats.isNew || normalizeToolName(name) === 'writefile'), hunks: boundedHunks,
      turn: this.turnCount, turns: prevTurns.includes(this.turnCount) ? prevTurns : [...prevTurns, this.turnCount],
    })
    this.patch({ changes: [...this.changes.values()].sort((a, b) => a.path.localeCompare(b.path)), changesKept: false })
  }

  ackChanges(): void { this.patch({ changesKept: true }) }
  private changeTotals(): { adds: number; dels: number } { let adds = 0, dels = 0; for (const f of this.changes.values()) { adds += f.adds; dels += f.dels }; return { adds, dels } }
  private capturePlan(markdown: string): void { const cleaned = markdown.trim(); this.planState = { markdown: cleaned, items: planItemsOf(cleaned), turn: this.turnCount }; this.patch({ plan: this.planState }) }

  private pushLog(type: string, payload: Readonly<Record<string, unknown>>): void {
    let entry: RawLogEntry
    if (type === 'text_part' || type === 'think_part') {
      const t = type === 'text_part' ? payload.text : (payload.think ?? payload.text)
      entry = { id: this.seq++, turn: this.turnCount, type, summary: null, ...(typeof t === 'string' && t ? { rawText: t.length > 120 ? t.slice(0, 120) : t } : {}) }
    } else {
      entry = { id: this.seq++, turn: this.turnCount, type, summary: summarize(type, payload) }
    }
    if (this.logCount < LOG_CAP) { this.logBuf[(this.logHead + this.logCount) % LOG_CAP] = entry; this.logCount += 1 }
    else { this.logBuf[this.logHead] = entry; this.logHead = (this.logHead + 1) % LOG_CAP }
    this.logDirty = true
    if (this.logChannelSubscribers > 0) this.dirtyChannels |= SLICE_LOG
  }

  private materializeLog(): readonly LogEntry[] {
    const n = this.logCount
    if (n === 0) return EMPTY_LOG
    const out: LogEntry[] = new Array(n), head = this.logHead
    for (let i = 0; i < n; i += 1) {
      const e = this.logBuf[(head + i) % LOG_CAP]!
      const summary = e.summary !== null ? e.summary : e.rawText ? `${e.type === 'text_part' ? 'text' : 'think'}=${e.rawText}` : '{}'
      out[i] = { id: e.id, turn: e.turn, type: e.type, summary }
    }
    return out
  }

  private readLogView(): readonly LogEntry[] {
    if (this.logDirty) { this.logView = this.materializeLog(); this.logDirty = false }
    return this.logView
  }

  private resetInFlightRequests(): void {
    this.preparingSubmissions.clear(); this.optimisticSubmissions.clear()
    this.patch({ reasoningPickerOpen: false, reasoningLoading: false, contextMenuOpen: false, contextBreakdownLoading: false, permissionUpdating: false, permissionError: null })
  }

  private resetWorkspaceFolds(): void {
    this.resetInFlightRequests()
    this.invalidateMcpStatus()
    this.queue = []; this.pendingSteers.clear(); this.recentSteerTexts.clear(); this.changes.clear(); this.foldedToolIds.clear(); this.pendingChangeDeltas.clear()
    this.turnStartTotals = { adds: 0, dels: 0 }; this.logBuf.fill(undefined); this.logHead = 0; this.logCount = 0; this.logView = []; this.logDirty = false; this.metricPhaseValue = null
    if (this.swarmInspectTimer) { clearTimeout(this.swarmInspectTimer); this.swarmInspectTimer = null }
    this.lastSwarmInspectAt = 0; this.planState = null; this.failure = null; this.turnCount = 0; this.agentText = ''; this.lastUser = ''; this.turnError = null; this.ttftTotalMs = 0; this.ttftSamples = 0; this.activeMetricTools.clear()
    const snippetKeys = Object.keys(this.snippets)
    if (snippetKeys.length > SNIPPET_MAP_CAP) { const keep: Record<string, string> = {}; for (const key of snippetKeys.slice(-SNIPPET_MAP_CAP)) keep[key] = this.snippets[key]!; this.snippets = keep }
    this.stopFleetPoll(); this.agentMembers.clear(); this.pendingAgentCalls.clear()
    this.patch({
      wsMenuOpen: false, reasoningPickerOpen: false, reasoningLoading: false, reasoningLevels: [], reasoningDefault: '', reasoningNote: '',
      contextMenuOpen: false, contextBreakdownLoading: false, contextBreakdown: null, permissionUpdating: false, permissionError: null,
      fleet: [], queue: this.queue, changes: [], changesKept: false, log: this.logView, plan: null, todos: null, liveFocus: null, compacting: undefined, failed: null,
      turnCount: 0, turnFailed: false, networkRetrying: false, retryProgress: null, turnSeconds: 0, turnStartedAt: null, ttftMs: null, tokensPerSecond: null,
      llmDurationMs: 0, llmSteps: 0, toolDurationMs: 0, toolSteps: 0, inputTokens: 0, outputTokens: 0, metricPhase: null, metricPhaseStartedAt: null,
      cacheHitRate: null, cacheReadTokens: null, cacheWriteTokens: null, skillSuggestions: [], creatorTrace: [],
      swarm: null, swarmMessages: [], swarmInspect: null, swarmInspectTarget: '', swarmLoading: false, swarmError: null, swarmOpen: false,
      sideQuestionTurns: [], sideQuestionStreaming: false, sideQuestionError: null, sideQuestionOpen: false,
      acpBinding: null, acpConnecting: false, acpError: null, acpAuthRequired: false, acpAuthMethods: [], tab: 'activity',
    })
  }

  private setMetricPhase(phase: 'llm' | 'tool', soft = false): void {
    if (this.metricPhaseValue === phase) return
    this.metricPhaseValue = phase
    const update = { metricPhase: phase, metricPhaseStartedAt: Date.now() }
    if (soft) this.queuePatch(update); else this.patch(update)
  }

  private startTurn(startedAt?: number): void {
    this.activeMetricTools.clear(); this.stopTick(); this.metricPhaseValue = 'llm'
    const now = Date.now(), anchor = typeof startedAt === 'number' && Number.isFinite(startedAt) && startedAt > 0 ? Math.min(now, startedAt) : now
    this.patch({ turnActive: true, compacting: undefined, networkRetrying: false, retryProgress: null, liveFocus: null, failed: null, turnFailed: false, turnSeconds: Math.max(0, Math.floor((now - anchor) / 1000)), turnStartedAt: anchor, metricPhase: 'llm', metricPhaseStartedAt: now })
  }

  private stopTick(): void { if (this.tick) { clearInterval(this.tick); this.tick = null } }

  private fail(error: unknown): void {
    const message = error instanceof Error ? error.message : String(error)
    if (/connect|socket|offline|disposed|closed|not ready|launch/i.test(message)) { this.wentOffline(error); return }
    this.builder.push('notification', { severity: 'error', message }); this.patch({ error: message })
  }

  private materializeFrame(): Snapshot {
    const merge = this.pendingPatch
    this.pendingPatch = null; this.frameDirty = false
    const base = this.baseFrame
    if (merge) {
      Object.assign(base, merge)
      if (base.factory && ('acpBinding' in merge || 'savedAcpBinding' in merge) &&
          [base.acpBinding, base.savedAcpBinding].some(binding => binding && recOf(binding)?.transport !== 'native')) {
        base.factory = null
        base.factoryHints = []
        this.dirtyChannels |= SLICE_COMPOSER | SLICE_TRANSCRIPT | SLICE_SIDEBAR
      }
      if (base.factoryBoard && (!base.factory || base.connection !== 'online' || base.personalizationSupported !== true ||
          base.cwd !== this.frame.cwd || base.sessionKey !== this.frame.sessionKey || base.currentId !== this.frame.currentId ||
          base.storageScope !== '' || base.noWorkspace || base.acpConnecting || base.navigating)) {
        base.factoryBoard = null
        this.dirtyChannels |= SLICE_TRANSCRIPT
      }
      if ('metricPhase' in merge) this.metricPhaseValue = (merge.metricPhase as 'llm' | 'tool' | null) ?? null
    }
    const nextTurnActive = base.turnActive === true
    const nextKey = String(base.sessionKey ?? this.sessionKey)
    const eagerLog = this.logDirty && (base.tab === 'log' || this.logChannelSubscribers > 0)
    if (eagerLog) { this.logView = this.materializeLog(); this.logDirty = false }
    base.blocks = this.builder.snapshot(nextTurnActive)
    base.log = this.logDirty ? EMPTY_LOG : this.logView
    base.turnCount = this.turnCount
    base.snippets = this.snippets
    // These flags are derived, not event patch fields. Even a transcript-only
    // notification can settle a pending submit and must wake the composer.
    const submissionPending = this.preparingSubmissions.has(nextKey), steeringPending = this.interruption?.session === nextKey
    if (submissionPending !== base.submissionPending || steeringPending !== base.steeringPending) this.dirtyChannels |= SLICE_COMPOSER
    base.submissionPending = submissionPending; base.steeringPending = steeringPending
    const next = { ...base } as unknown as Snapshot
    if (this.logDirty) Object.defineProperty(next, 'log', { enumerable: true, configurable: true, get: () => this.readLogView() })
    this.frame = next
    if (merge) {
      if ('currentId' in merge || 'cwd' in merge) rememberSession((next.storageScope ?? '') + next.cwd, next.currentId)
    }
    return next
  }

  private batch<T>(fn: () => T): T {
    this.batchDepth += 1
    try { return fn() }
    finally {
      this.batchDepth -= 1
      if (this.batchDepth === 0 && this.frameDirty) { this.materializeFrame(); this.emit(true) }
    }
  }

  private queuePatch(rec: Record<string, unknown>): void {
    if ('metricPhase' in rec) this.metricPhaseValue = (rec.metricPhase as 'llm' | 'tool' | null) ?? null
    this.dirtyChannels |= channelsForPatch(rec)
    if (this.pendingPatch) Object.assign(this.pendingPatch, rec); else this.pendingPatch = { ...rec }
    this.frameDirty = true
  }
  private patch(merge: Partial<Snapshot> | Record<string, unknown>): void {
    this.queuePatch(merge as Record<string, unknown>)
    if (this.batchDepth > 0) return
    this.materializeFrame(); this.emit(true)
  }
  private patchSoft(merge: Partial<Snapshot> | Record<string, unknown>): void { this.queuePatch(merge as Record<string, unknown>); if (this.batchDepth === 0) this.emit(false) }
  private notify(channels = SLICE_TRANSCRIPT): void { this.dirtyChannels |= channels; this.frameDirty = true; if (this.batchDepth === 0) this.emit(false) }
  private frozen(value: Snapshot | Record<string, unknown>): Snapshot { return { ...value, submissionPending: this.preparingSubmissions.has(String(value.sessionKey ?? this.sessionKey)) } as Snapshot }

  private emitScheduled: ReturnType<typeof setTimeout> | null = null
  private emitRafId: number | null = null
  private emitToken = 0
  private lastEmitAt = 0

  private cancelScheduledEmit(): void {
    this.emitToken += 1
    if (this.emitScheduled !== null) { clearTimeout(this.emitScheduled); this.emitScheduled = null }
    if (this.emitRafId !== null) { if (typeof cancelAnimationFrame === 'function') cancelAnimationFrame(this.emitRafId); this.emitRafId = null }
  }

  // Two full-size images can exceed the socket's pending output budget together.
  private imageRead: Promise<void> = Promise.resolve()
  async loadTranscriptImage(ref: string): Promise<string> {
    const { sessionKey, isCurrent } = this.captureSessionRequest(), sessionId = this.peek('currentId')
    if (!sessionId) throw new Error('Session is not open')
    const request = this.imageRead.then(() => {
      if (!isCurrent()) throw new Error('Session changed')
      return this.bridge.call('session.image', { session_key: sessionKey, session_id: sessionId, ref })
    })
    // Keep the queue usable after a failed read. The caller handles the original rejection.
    this.imageRead = request.then(() => undefined, () => undefined)
    const result = await request
    if (!isCurrent() || result.ok !== true || result.session_id !== sessionId || typeof result.url !== 'string' ||
        !SAFE_DESKTOP_IMAGE_DATA_URL.test(result.url)) throw new Error('Image unavailable in this session')
    return result.url
  }

  private async hydrateRemoteUserImages(blockId: number, expectedText: string): Promise<void> {
    const { sessionKey, isCurrent } = this.captureSessionRequest(), sessionId = this.peek('currentId')
    if (!sessionKey) return
    try {
      // The agent may already have started answering since turn_begin.
      const res = await this.bridge.call('session.history', { session_key: sessionKey, history_limit: 5 })
      if (!isCurrent() || (sessionId && res.session_id !== sessionId)) return
      const actions = Array.isArray((res.history as { actions?: unknown[] } | undefined)?.actions) ? (res.history as { actions: Array<{ messages?: Array<Record<string, unknown>> }> }).actions : []
      for (let ai = actions.length - 1; ai >= 0; ai -= 1) {
        const messages = Array.isArray(actions[ai]?.messages) ? actions[ai]!.messages! : []
        for (let mi = messages.length - 1; mi >= 0; mi -= 1) {
          const msg = messages[mi]
          if (!msg || msg.role !== 'user') continue
          const block = blocksFromStoredMessages([msg])[0]
          if (block?.kind !== 'user' || !block.images?.length || block.text.trim() !== expectedText.trim()) return
          const urls = block.images.filter(image => typeof image !== 'string' || SAFE_DESKTOP_IMAGE_DATA_URL.test(image))
          if (this.builder.setUserImages(blockId, urls)) this.flushSync()
          return
        }
      }
    } catch { /* best-effort */ }
  }

  private flushListeners(): void {
    if (this.frameDirty) this.materializeFrame()
    const mask = this.dirtyChannels || SLICE_ALL
    this.dirtyChannels = 0; this.lastEmitAt = Date.now()
    for (const listener of this.listeners) listener()
    if (this.channelListeners.size > 0) for (const entry of this.channelListeners) if ((entry.mask & mask) !== 0) entry.fn()
  }

  private emit(immediate = false): void {
    if (immediate) { this.cancelScheduledEmit(); this.flushListeners(); return }
    if (this.emitScheduled !== null || this.emitRafId !== null) return
    if (typeof requestAnimationFrame !== 'function') { this.flushListeners(); return }
    const wait = Math.max(0, (pageIsBackground() ? BACKGROUND_STREAM_FRAME_MS : STREAM_FRAME_MS) - (Date.now() - this.lastEmitAt)), token = ++this.emitToken
    const dispatch = (): void => { if (token !== this.emitToken) return; this.emitScheduled = null; this.emitRafId = null; this.flushListeners() }
    if (wait === 0 && !pageIsBackground()) { this.emitRafId = requestAnimationFrame(dispatch); return }
    this.emitScheduled = setTimeout(() => {
      if (token !== this.emitToken) return
      this.emitScheduled = null
      if (!pageIsBackground() && typeof requestAnimationFrame === 'function') this.emitRafId = requestAnimationFrame(dispatch)
      else dispatch()
    }, wait)
  }
}

const SAFE_DESKTOP_IMAGE_DATA_URL = /^data:image\/(?:png|jpeg|jpg|webp|gif);base64,[A-Za-z0-9+/=]+$/
const safeDataImageUrls = (value: unknown): string[] => Array.isArray(value) ? value.filter((i): i is string => typeof i === 'string' && SAFE_DESKTOP_IMAGE_DATA_URL.test(i)) : []

export interface XerxesLike {
  appUpdate?(action: 'state' | 'check' | 'install' | 'skip' | 'dismiss' | 'open-release'): Promise<unknown>
  onAppUpdate?(handler: (state: unknown) => void): () => void
  getContextScope?(): Promise<string>; getContextHost?(): Promise<string | null>; getContexts?(): Promise<WorkspaceContext[]>
  activateContext?(id: number, sessionId?: string): Promise<void>
  call(method: string, params?: Record<string, unknown>): Promise<Record<string, unknown>>
  chooseWorkspace?(): Promise<unknown>; getWorkspaceDirectories?(): Promise<string[]>; removeWorkspace?(dir: string): Promise<string[]>; restoreWorkspace?(dir: string): Promise<string[]>
  relocateWorkspace?(dir: string): Promise<string | null>
  remote?(action: string, params?: Record<string, unknown>): Promise<unknown>
  openWorkspaceWindow?(dir?: string, resumeSessionId?: string, options?: WorkspaceWindowOptions): Promise<unknown>
  freshDraft?(): Promise<FreshDraft | null>
  useWorkspace?(dir: string, resumeSessionId?: string): Promise<unknown>; getWorkspace?(): Promise<string | null>; getResumeSession?(): Promise<string | null>
  startsFresh?(): Promise<boolean>; freshPreset?(): Promise<string | null>
}

export const store = new Store()

export function useStoreSlice<T>(selector: (snap: Snapshot) => T, mask = SLICE_ALL, eq: (a: T, b: T) => boolean = Object.is, target: Store = store): T {
  const selectorRef = useRef(selector), eqRef = useRef(eq), lastRef = useRef<{ readonly value: T } | null>(null)
  selectorRef.current = selector; eqRef.current = eq
  const get = (): T => {
    const next = selectorRef.current(target.getSnapshot())
    if (lastRef.current !== null && eqRef.current(lastRef.current.value, next)) return lastRef.current.value
    lastRef.current = { value: next }; return next
  }
  return useSyncExternalStore(
    onChange => target.subscribeChannels(mask, () => {
      const next = selectorRef.current(target.getSnapshot())
      if (lastRef.current === null || !eqRef.current(lastRef.current.value, next)) { lastRef.current = { value: next }; onChange() }
    }),
    get, get,
  )
}
