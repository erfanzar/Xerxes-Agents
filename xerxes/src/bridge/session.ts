// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import {
  DAEMON_SESSION_SCHEMA_VERSION, daemonTranscriptRecord, normalizeDaemonTranscript,
  type DaemonTranscript, type RawMessage,
} from '../session/daemonTranscript.js'
import { repairResumedTranscript, type PendingResumeReplay, type ResumeRepairResult } from '../session/resumeRepair.js'
import { stripAssistantToolCallMarkers } from '../streaming/toolMarkers.js'

export interface BridgeSessionStore {
  read(sessionId: string): Promise<unknown | undefined> | unknown | undefined
  write(sessionId: string, record: Readonly<Record<string, unknown>>): Promise<void> | void
}
export interface BridgeSessionOptions {
  readonly clock: () => Date; readonly cwd: string; readonly sessionId: string; readonly store: BridgeSessionStore
  readonly agentId?: string; readonly interactionMode?: string; readonly metadata?: Readonly<Record<string, unknown>>
  readonly model?: string; readonly planMode?: boolean; readonly workspace?: string; readonly workspaceRoot?: string
}
export interface BridgeSessionSnapshot {
  readonly agentId: string; readonly apiCallsComplete?: boolean; readonly createdAt: string; readonly cwd: string
  readonly extra: Readonly<Record<string, unknown>>; readonly interactionMode: string; readonly messages: readonly RawMessage[]
  readonly metadata: Readonly<Record<string, unknown>>; readonly model: string; readonly pendingResumeReplays: readonly PendingResumeReplay[]
  readonly planMode: boolean; readonly sessionId: string; readonly thinkingContent: readonly unknown[]; readonly toolExecutions: readonly unknown[]
  readonly totalApiCalls?: number; readonly totalInputTokens: number; readonly totalOutputTokens: number
  readonly turnCount: number; readonly updatedAt: string; readonly usageComplete?: boolean; readonly workspace: string
}
export type BridgeSessionUpdate = Partial<Omit<BridgeSessionSnapshot, 'createdAt' | 'pendingResumeReplays' | 'sessionId' | 'updatedAt'>>
export interface BridgeHistoryReplayRecord {
  readonly body: string; readonly category: 'history'; readonly severity: 'info'
  readonly type: 'replay_assistant' | 'replay_user' | 'resumed'
}
export interface BridgeSessionResumeResult {
  readonly history: readonly BridgeHistoryReplayRecord[]
  readonly pendingResumeReplays: readonly PendingResumeReplay[]
  readonly status: 'invalid' | 'missing' | 'resumed'
}

type BridgeSessionState = {
  -readonly [K in keyof BridgeSessionSnapshot]:
    K extends 'extra' | 'metadata' ? Record<string, unknown>
    : K extends 'messages' ? RawMessage[]
    : K extends 'pendingResumeReplays' ? PendingResumeReplay[]
    : K extends 'thinkingContent' | 'toolExecutions' ? unknown[]
    : BridgeSessionSnapshot[K]
}

export class BridgeSession {
  private readonly clock: () => Date
  private readonly store: BridgeSessionStore
  private readonly workspaceRoot: string | undefined
  private state: BridgeSessionState

  constructor(options: BridgeSessionOptions) {
    const now = timestamp(options.clock)
    this.clock = options.clock
    this.store = options.store
    this.workspaceRoot = options.workspaceRoot
    this.state = {
      agentId: options.agentId ?? 'default', apiCallsComplete: true, createdAt: now, cwd: requiredText(options.cwd, 'cwd'),
      extra: {}, interactionMode: options.interactionMode ?? 'code', messages: [], metadata: { ...options.metadata },
      model: options.model ?? '', pendingResumeReplays: [], planMode: options.planMode ?? false,
      sessionId: requiredText(options.sessionId, 'sessionId'), thinkingContent: [], toolExecutions: [],
      totalApiCalls: 0, totalInputTokens: 0, totalOutputTokens: 0, turnCount: 0, updatedAt: now, usageComplete: true, workspace: options.workspace ?? '',
    }
  }

  get snapshot(): BridgeSessionSnapshot {
    return cloneCommonFields(this.state, { createdAt: this.state.createdAt, extra: { ...this.state.extra } })
  }

  appendMessage(message: RawMessage): void { this.state.messages.push({ ...message }) }

  update(u: BridgeSessionUpdate): void {
    const s = this.state
    if (u.agentId !== undefined) s.agentId = u.agentId
    if (u.apiCallsComplete !== undefined) s.apiCallsComplete = u.apiCallsComplete
    if (u.cwd !== undefined) s.cwd = requiredText(u.cwd, 'cwd')
    if (u.extra !== undefined) s.extra = { ...u.extra }
    if (u.interactionMode !== undefined) s.interactionMode = u.interactionMode
    if (u.messages !== undefined) { s.messages = copyMessages(u.messages); s.pendingResumeReplays = [] }
    if (u.metadata !== undefined) s.metadata = { ...u.metadata }
    if (u.model !== undefined) s.model = u.model
    if (u.planMode !== undefined) s.planMode = u.planMode
    if (u.thinkingContent !== undefined) s.thinkingContent = [...u.thinkingContent]
    if (u.toolExecutions !== undefined) s.toolExecutions = [...u.toolExecutions]
    if (u.totalApiCalls !== undefined) s.totalApiCalls = counter(u.totalApiCalls, 'totalApiCalls')
    if (u.totalInputTokens !== undefined) s.totalInputTokens = counter(u.totalInputTokens, 'totalInputTokens')
    if (u.totalOutputTokens !== undefined) s.totalOutputTokens = counter(u.totalOutputTokens, 'totalOutputTokens')
    if (u.turnCount !== undefined) s.turnCount = counter(u.turnCount, 'turnCount')
    if (u.usageComplete !== undefined) s.usageComplete = u.usageComplete
    if (u.workspace !== undefined) s.workspace = u.workspace
  }

  repairInterruptedToolCalls(): readonly PendingResumeReplay[] {
    this.adoptRepair(repairResumedTranscript(this.state.messages))
    return copyReplays(this.state.pendingResumeReplays)
  }

  adoptRepair(repair: ResumeRepairResult): void {
    this.state.messages = copyMessages(repair.messages)
    this.state.pendingResumeReplays = copyReplays(repair.pendingReplays)
  }

  toRecord(): Record<string, unknown> {
    const s = this.state
    const transcript: DaemonTranscript = {
      ...cloneCommonFields(s, { extra: { ...s.extra, created_at: s.createdAt, model: s.model } }),
      format: 'bun-v2', key: s.sessionId, schemaVersion: DAEMON_SESSION_SCHEMA_VERSION,
    }
    return daemonTranscriptRecord(transcript)
  }

  async save(): Promise<Readonly<Record<string, unknown>>> {
    this.state.updatedAt = timestamp(this.clock)
    const record = this.toRecord()
    await this.store.write(this.state.sessionId, record)
    return record
  }

  async resume(sessionId: string): Promise<BridgeSessionResumeResult> {
    const requestedSessionId = requiredText(sessionId, 'sessionId')
    const raw = await this.store.read(requestedSessionId)
    if (raw === undefined) return { status: 'missing', history: [], pendingResumeReplays: [] }
    const transcript = normalizeDaemonTranscript(raw, {
      currentProjectDirectory: this.state.cwd, requestedSessionKey: requestedSessionId,
      ...(this.workspaceRoot === undefined ? {} : { workspaceRoot: this.workspaceRoot }),
    })
    if (transcript === undefined) return { status: 'invalid', history: [], pendingResumeReplays: [] }
    const extra = { ...transcript.extra }
    this.state = cloneCommonFields(transcript, {
      createdAt: str(extra.created_at) || this.state.createdAt, extra,
      model: str(extra.model) || this.state.model, updatedAt: transcript.updatedAt || this.state.updatedAt,
    })
    return { status: 'resumed', history: this.historyReplayRecords(), pendingResumeReplays: copyReplays(this.state.pendingResumeReplays) }
  }

  historyReplayRecords(): BridgeHistoryReplayRecord[] {
    return bridgeHistoryReplayRecords(this.state.messages, this.state.sessionId)
  }
}

export function bridgeHistoryReplayRecords(messages: readonly RawMessage[], sessionId: string): BridgeHistoryReplayRecord[] {
  const records: BridgeHistoryReplayRecord[] = []
  for (const message of messages) {
    const role = str(message.role).toLowerCase()
    const text = replayText(message.content).trim()
    if (!text) continue
    if (role === 'user') records.push({ category: 'history', type: 'replay_user', severity: 'info', body: `✨ ${text}` })
    else if (role === 'assistant') records.push({ category: 'history', type: 'replay_assistant', severity: 'info', body: stripAssistantToolCallMarkers(text) })
  }
  records.push({ category: 'history', type: 'resumed', severity: 'info', body: `── resumed session ${sessionId} (${records.length} messages) ──` })
  return records
}

function cloneCommonFields<Extra extends Record<string, unknown>>(
  src: Omit<BridgeSessionSnapshot, 'createdAt' | 'extra' | 'model'> & { readonly model?: string },
  overrides: Extra,
) {
  return {
    agentId: src.agentId,
    ...(src.apiCallsComplete === undefined ? {} : { apiCallsComplete: src.apiCallsComplete }),
    cwd: src.cwd, interactionMode: src.interactionMode, messages: copyMessages(src.messages),
    metadata: { ...src.metadata }, model: src.model ?? '', pendingResumeReplays: copyReplays(src.pendingResumeReplays),
    planMode: src.planMode, sessionId: src.sessionId, thinkingContent: [...src.thinkingContent], toolExecutions: [...src.toolExecutions],
    ...(src.totalApiCalls === undefined ? {} : { totalApiCalls: src.totalApiCalls }),
    totalInputTokens: src.totalInputTokens, totalOutputTokens: src.totalOutputTokens, turnCount: src.turnCount,
    updatedAt: src.updatedAt, ...(src.usageComplete === undefined ? {} : { usageComplete: src.usageComplete }), workspace: src.workspace,
    ...overrides,
  }
}

const copyMessages = (messages: readonly RawMessage[]): RawMessage[] => messages.map(m => ({ ...m }))
const copyReplays = (replays: readonly PendingResumeReplay[]): PendingResumeReplay[] => replays.map(r => ({ ...r }))
const str = (v: unknown): string => (typeof v === 'string' ? v : '')
const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const counter = (v: number, name: string): number => { if (!Number.isInteger(v) || v < 0) throw new TypeError(`${name} must be a non-negative integer`); return v }
const requiredText = (v: string, name: string): string => { const n = v.trim(); if (!n) throw new TypeError(`${name} must not be empty`); return n }
const timestamp = (clock: () => Date): string => {
  const v = clock()
  if (!(v instanceof Date) || Number.isNaN(v.valueOf())) throw new TypeError('clock must return a valid Date')
  return v.toISOString()
}
function replayText(content: unknown): string {
  if (Array.isArray(content)) return content.map(p => (isRecord(p) ? String(p.text ?? '') : String(p))).filter(Boolean).join('\n')
  if (isRecord(content)) return String(content.text ?? '')
  return content === null || content === undefined ? '' : String(content)
}
