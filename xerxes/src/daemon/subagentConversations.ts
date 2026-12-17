// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { compactionHistory } from '../context/compactionHistory.js'
import { COMPACTION_SUMMARY_MARKER } from '../context/compressor.js'
import type { DaemonTranscript, DaemonTranscriptStore, RawMessage } from '../session/daemonTranscript.js'
import { createAgentState, type AgentState } from '../streaming/events.js'
import type { PermissionMode } from '../streaming/permissions.js'
import { thinkingBlocksField, type ChatMessage, type MessageContent } from '../types/messages.js'
import type { ToolCall } from '../types/toolCalls.js'

export type PersistedSubagentStatus = 'cancelled' | 'completed' | 'error' | 'running'
export interface SubagentConversationCheckpoint { readonly content: string; readonly thinking: string }
export interface SubagentConversationContext {
  readonly agentId: string; readonly creatorAgentId?: string; readonly cwd: string; readonly handleId: string
  readonly historySessionId: string; readonly model: string; readonly parentAgentId?: string; readonly parentSessionId?: string
  readonly permissionCeiling: PermissionMode; readonly permissionMode: PermissionMode; readonly profile: string
  readonly projectRoot: string; readonly rules: readonly string[]; readonly title: string
  readonly toolsAllowed: readonly string[]; readonly toolsExcluded: readonly string[]
  readonly toolsWhitelist: readonly string[]; readonly toolsets: readonly string[]
}

const activeOwners = new Map<string, { direct: number; native: number }>()
const TERMINAL_STATUSES: ReadonlySet<PersistedSubagentStatus> = new Set(['cancelled', 'completed', 'error'])

export const claimSubagentConversation = (historySessionId: string): (() => void) => claimConversation(historySessionId, 'native')
export const isSubagentConversationActive = (historySessionId: string): boolean => activeOwners.has(historySessionId)

export function claimDirectSubagentConversation(historySessionId: string): () => void {
  const owners = activeOwners.get(historySessionId)
  if (owners && owners.direct + owners.native > 0) throw new Error('Subagent conversation is already active')
  return claimConversation(historySessionId, 'direct')
}

function claimConversation(id: string, owner: 'direct' | 'native'): () => void {
  const owners = activeOwners.get(id) ?? { direct: 0, native: 0 }
  if (owner === 'native' && owners.direct > 0) throw new Error('Subagent conversation is open as a direct session')
  owners[owner] += 1
  activeOwners.set(id, owners)
  let released = false
  return () => {
    if (released) return
    released = true
    const cur = activeOwners.get(id)
    if (!cur) return
    cur[owner] = Math.max(0, cur[owner] - 1)
    if (cur.direct + cur.native > 0) activeOwners.set(id, cur)
    else activeOwners.delete(id)
  }
}

export class SubagentConversationPersistence {
  private readonly states = new Map<string, Promise<AgentState>>()
  constructor(private readonly transcripts?: DaemonTranscriptStore) {}

  async stateFor(context: SubagentConversationContext): Promise<AgentState> {
    const existing = this.states.get(context.historySessionId)
    if (existing) return existing
    const loading = this.loadState(context)
    this.states.set(context.historySessionId, loading)
    try { return await loading } catch (e) { this.states.delete(context.historySessionId); throw e }
  }

  async save(
    context: SubagentConversationContext, state: AgentState, status: PersistedSubagentStatus,
    error?: unknown, checkpoint?: SubagentConversationCheckpoint,
  ): Promise<void> {
    if (!this.transcripts) return
    const history = compactionHistory(state.metadata)
    const metadata = {
      ...conversationMetadata(context, status, error),
      ...(history.length ? { compaction_history: history, last_compaction: history[history.length - 1] } : {}),
    }
    state.metadata = { ...state.metadata, ...metadata }
    const persisted = await this.transcripts.load(context.historySessionId, { currentProjectDirectory: context.projectRoot })
    await this.transcripts.save(transcriptFromState(context, state, metadata, checkpoint), {
      mode: 'rewrite', expectedGeneration: persisted?.generation ?? 0,
    })
    if (TERMINAL_STATUSES.has(status)) this.states.delete(context.historySessionId)
  }

  private async loadState(ctx: SubagentConversationContext): Promise<AgentState> {
    if (!this.transcripts) return createAgentState()
    const t = await this.transcripts.load(ctx.historySessionId, { currentProjectDirectory: ctx.projectRoot })
    const state = createAgentState(t?.messages.flatMap(rawMessageToChatMessage) ?? [])
    if (!t) return state
    return Object.assign(state, {
      apiCallsComplete: t.apiCallsComplete ?? t.turnCount === 0, metadata: { ...t.metadata },
      thinkingContent: t.thinkingContent.filter((v): v is string => typeof v === 'string'),
      toolExecutions: t.toolExecutions.filter(isToolExecutionRecord),
      totalApiCalls: t.totalApiCalls ?? 0, totalInputTokens: t.totalInputTokens,
      totalOutputTokens: t.totalOutputTokens, turnCount: t.turnCount, usageComplete: t.usageComplete ?? t.turnCount === 0,
    })
  }
}

function transcriptFromState(
  ctx: SubagentConversationContext, state: AgentState, metadata: Readonly<Record<string, unknown>>, checkpoint?: SubagentConversationCheckpoint,
): DaemonTranscript {
  const partial: RawMessage | undefined = checkpoint && (checkpoint.content || checkpoint.thinking)
    ? { role: 'assistant', content: checkpoint.content || '[interrupted while reasoning]', ...(checkpoint.thinking ? { thinking: checkpoint.thinking } : {}), checkpoint_partial: true }
    : undefined
  return {
    agentId: ctx.agentId, apiCallsComplete: state.apiCallsComplete, cwd: ctx.cwd, extra: {}, format: 'bun-v2', generation: 0,
    interactionMode: 'code', key: ctx.historySessionId,
    messages: [...state.messages.map(chatMessageToRawMessage), ...(partial ? [partial] : [])],
    metadata, pendingResumeReplays: [], planMode: false, schemaVersion: undefined, sessionId: ctx.historySessionId,
    thinkingContent: checkpoint?.thinking ? [...state.thinkingContent, checkpoint.thinking] : state.thinkingContent,
    toolExecutions: state.toolExecutions, totalApiCalls: state.totalApiCalls, totalInputTokens: state.totalInputTokens,
    totalOutputTokens: state.totalOutputTokens, turnCount: state.turnCount, updatedAt: new Date().toISOString(),
    usageComplete: state.usageComplete, workspace: '',
  }
}

function conversationMetadata(ctx: SubagentConversationContext, status: PersistedSubagentStatus, error: unknown): Record<string, unknown> {
  const parent = ctx.parentSessionId?.trim() || null
  return {
    session_kind: 'subagent', parent_session_id: parent, root_session_id: parent ?? ctx.historySessionId,
    subagent_id: ctx.handleId, subagent_handle_id: ctx.handleId, history_session_id: ctx.historySessionId,
    source_agent_id: parent, creator_agent_id: ctx.creatorAgentId ?? null, parent_agent_id: ctx.parentAgentId ?? null,
    agent_profile: ctx.profile, prompt_profile: ctx.profile, title: ctx.title, status, model: ctx.model,
    project_root: ctx.projectRoot, permission_mode: ctx.permissionMode, delegated_permission_mode: ctx.permissionMode,
    permission_ceiling: ctx.permissionCeiling, tools_allowed: [...ctx.toolsAllowed], tools_excluded: [...ctx.toolsExcluded],
    tools_whitelist: [...ctx.toolsWhitelist], rules: [...ctx.rules], toolsets: [...ctx.toolsets],
    tool_policy: { rules: [...ctx.rules], toolsets: [...ctx.toolsets] },
    last_error: error === undefined ? null : error instanceof Error ? error.message : String(error),
  }
}

function chatMessageToRawMessage(message: ChatMessage): RawMessage {
  if (message.role !== 'user' || !message.displayText) return { ...message }
  const { displayText, ...rest } = message
  return { ...rest, text: displayText }
}

function rawMessageToChatMessage(m: RawMessage): ChatMessage[] {
  const { role, content } = m
  const isContent = (v: unknown): v is MessageContent => typeof v === 'string' || Array.isArray(v)
  if (role === 'assistant' && isContent(content)) {
    return [{
      role, content,
      ...(typeof m.thinking === 'string' ? { thinking: m.thinking } : {}),
      ...(typeof m.thinking_signature === 'string' ? { thinking_signature: m.thinking_signature } : {}),
      ...thinkingBlocksField(m.thinking_blocks),
      ...(Array.isArray(m.tool_calls) ? { tool_calls: m.tool_calls.filter(isToolCall) } : {}),
    }]
  }
  if (role === 'system' && isContent(content)) return [{ role, content }]
  if (role === 'user' && isContent(content)) {
    return [{
      role, content, ...(typeof m.text === 'string' ? { displayText: m.text } : {}),
      ...(m[COMPACTION_SUMMARY_MARKER] === true ? { [COMPACTION_SUMMARY_MARKER]: true as const } : {}),
    }]
  }
  if (role === 'tool' && typeof content === 'string' && typeof m.tool_call_id === 'string') {
    return [{ role, content, tool_call_id: m.tool_call_id, ...(typeof m.name === 'string' ? { name: m.name } : {}), ...(m.is_error === true ? { is_error: true } : {}) }]
  }
  return []
}

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const isToolCall = (v: unknown): v is ToolCall => isObj(v) && typeof v.id === 'string' && v.type === 'function' && isObj(v.function) && typeof v.function.name === 'string'
const isToolExecutionRecord = (v: unknown): v is AgentState['toolExecutions'][number] =>
  isObj(v) && typeof v.durationMs === 'number' && typeof v.name === 'string' && typeof v.permitted === 'boolean' && typeof v.result === 'string' && typeof v.toolCallId === 'string' && isObj(v.inputs)
