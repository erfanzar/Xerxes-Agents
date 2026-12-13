// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { TurnOutcomeReason } from '../types/turnOutcome.js'
import type { AcpSessionBinding } from './gatewayTypes.js'

export interface ToolDiff { new_text?: string; old_text?: string; path: string }
export interface ToolLocation { line?: number; path: string }

export interface ActiveTool {
  context?: string; diff?: ToolDiff; diffs?: ToolDiff[]; id: string; inputs?: Record<string, unknown>
  kind?: string; locations?: ToolLocation[]; name: string; output?: string
  reasoning?: string; rawArgs?: string; startedAt?: number; status?: string; title?: string
}

export interface TodoItem { content: string; id: string; status: 'cancelled' | 'completed' | 'in_progress' | 'pending' }
export interface ActivityItem { id: number; text: string; tone: 'error' | 'info' | 'warn' }

export type SubagentStatus = 'completed' | 'error' | 'failed' | 'interrupted' | 'queued' | 'running' | 'timeout'

export interface SubagentProgress {
  group?: { id: string; label?: string; phase?: string }; providerProfile?: string; reasoningEffort?: string
  agentType?: string; name?: string; title?: string; apiCalls?: number; costUsd?: number; creatorId?: null | string
  depth: number; durationSeconds?: number; filesRead?: string[]; filesWritten?: string[]; goal: string
  id: string; index: number; inputTokens?: number; iteration?: number; model?: string; notes: string[]
  outputTail?: SubagentOutputEntry[]; outputTokens?: number; parentId: null | string
  cacheCreationTokens?: number; cacheReadTokens?: number; reasoningTokens?: number; rules?: string[]
  startedAt?: number; status: SubagentStatus; summary?: string; taskCount: number; thinking: string[]
  toolCalls?: SubagentToolCall[]; toolCount: number; tools: string[]; toolsets?: string[]
}

export interface SubagentToolCall {
  endedAt?: number; id: string; name: string; ok?: boolean; preview?: string; result?: string; startedAt: number
}

export interface SubagentOutputEntry { isError: boolean; preview: string; tool: string }
export interface SubagentNode { aggregate: SubagentAggregate; children: SubagentNode[]; item: SubagentProgress }

export interface SubagentAggregate {
  activeCount: number; costUsd: number; descendantCount: number; filesTouched: number; hotness: number
  inputTokens: number; maxDepthFromHere: number; outputTokens: number; totalDuration: number; totalTools: number
}

export interface DelegationStatus {
  active: {
    depth?: number; goal?: string; model?: null | string; parent_id?: null | string
    started_at?: number; status?: string; subagent_id?: string; tool_count?: number
  }[]
  max_concurrent_children?: number; max_spawn_depth?: number; paused: boolean
}

export interface ApprovalOption { kind: string; name: string; option_id: string; warning?: string }

export interface ApprovalReq {
  allowPermanent?: boolean; command: string; cwd?: string; description: string; diff?: ToolDiff
  diffs?: ToolDiff[]; inputs?: Record<string, unknown>; locations?: ToolLocation[]; options?: ApprovalOption[]; requestId: string
}

export interface ConfirmReq {
  cancelLabel?: string; confirmLabel?: string; danger?: boolean; detail?: string; onConfirm: () => void; title: string
}

export interface ClarifyQuestion {
  allowFreeform?: boolean; choices: string[] | null; id: string; multiSelect?: boolean; placeholder?: string; question: string
}

export type ClarifyAnswerValue = string | string[]
export type ClarifyAnswerPayload = ClarifyAnswerValue | Record<string, ClarifyAnswerValue>

export interface ClarifyReq {
  allowFreeform?: boolean; choices: string[] | null; elicitationId?: string; message?: string
  mode?: 'form' | 'url'; multiSelect?: boolean; placeholder?: string; question: string
  questionId?: string; questions?: ClarifyQuestion[]; requestId: string; source?: 'agent' | 'provider'
  toolId?: string; url?: string
}

export interface MsgImageAttachment { readonly mediaType?: string; readonly name: string; readonly size?: number }

export interface Msg {
  images?: readonly MsgImageAttachment[]; info?: SessionInfo
  kind?: 'compaction' | 'config' | 'diff' | 'intro' | 'panel' | 'slash' | 'trail' | 'outcome'
  outcome?: TurnOutcomeReason; checksFailing?: number; durationMs?: number; panelData?: PanelData
  role: Role; subagents?: SubagentProgress[]; text: string; thinking?: string
  thinkingTokens?: number; toolTokens?: number; tools?: string[]
  toolRecords?: Record<string, ToolCallRecord>; toolLineToId?: Record<string, string>
  todos?: TodoItem[]; todoIncomplete?: boolean; todoCollapsedByDefault?: boolean
}

export interface ToolCallRecord {
  args?: string; durationS?: number; error?: string; name: string; reasoning?: string; result?: string
}

export type Role = 'assistant' | 'system' | 'tool' | 'user'
export type DetailsMode = 'hidden' | 'collapsed' | 'expanded'
export type ThinkingMode = 'collapsed' | 'truncated' | 'full'
export type SectionName = 'thinking' | 'tools' | 'subagents' | 'activity'
export type SectionVisibility = Partial<Record<SectionName, DetailsMode>>

export interface McpServerStatus {
  connected: boolean; disabled?: boolean; status?: 'configured' | 'connecting' | 'connected' | 'disabled' | 'failed'
  name: string; tools: number; transport: string
}

export interface SessionInfo {
  acp_binding?: AcpSessionBinding | null; local_provider_label?: string
  remote_provider_bundle_supported?: boolean; remote_provider_binding_supported?: boolean
  cwd?: string; fast?: boolean; goal?: string; goal_phase?: string; head_hash?: string; lazy?: boolean
  mcp_servers?: McpServerStatus[]; model: string; permission_mode?: 'accept-all' | 'auto' | 'manual' | 'plan'
  profile_name?: string; reasoning_effort?: string; release_date?: string; service_tier?: string
  session_id?: string; mode?: string; skills: Record<string, string[]>; skillDescriptions?: Record<string, string>
  system_prompt?: string; tools: Record<string, string[]>; update_behind?: number | null
  update_command?: string; usage?: Usage; version?: string
}

export interface Usage {
  cache_read?: number; cache_write?: number; calls: number; compressions?: number
  context_max?: number; context_percent?: number; context_used?: number; cost_status?: string
  cost_usd?: number; dev_credits_spent_micros?: number; input: number; output: number; reasoning?: number
  total: number; turns?: number; llm_steps?: number; tool_steps?: number; llm_ms?: number; tool_ms?: number
  ttft_avg_ms?: number; ttft_samples?: number; ttft_total_ms?: number; tok_per_sec?: number; cache_hit_rate?: number
}

export interface SudoReq { requestId: string }
export interface SecretReq { envVar: string; prompt: string; requestId: string }
export interface PanelData { sections: PanelSection[]; title: string }

export interface PanelSection {
  items?: string[]; rows?: [string, string][]; text?: string; title?: string
  count?: string; heading?: PanelHeading; meters?: PanelMeter[]
}

export interface PanelHeading { label: string; notes?: string[]; right?: string; state?: 'active' | 'failed' | 'idle' }
export interface PanelMeter { label: string; percent: number; note?: string; right?: string }
export interface SlashCatalog { canon: Record<string, string>; categories: SlashCategory[]; pairs: [string, string][]; skillCount: number; sub: Record<string, string[]> }
export interface SlashCategory { name: string; pairs: [string, string][] }
