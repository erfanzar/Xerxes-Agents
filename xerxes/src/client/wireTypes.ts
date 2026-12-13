// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Browser-pure shared wire-snapshot types for Swarm, ACP, SideQuestion, and Superagent (`types: []` safe). */

// ── Swarm ───────────────────────────────────────────────────────────────

export type SwarmMemberRole = 'coordinator' | 'worker' | 'narrator' | 'monitor'
export type SwarmWorkspaceMode = 'inherit' | 'share' | 'branch'
export type SwarmMemberState = 'waiting' | 'working' | 'stopped' | 'killed'

export interface SwarmOverviewSnapshot { readonly markdown: string; readonly summary?: string; readonly updated_at?: string; readonly author?: string }
export interface SwarmChannelSnapshot { readonly name: string; readonly topic: string; readonly created_by: string; readonly archived: boolean; readonly subscriber_count: number }

export interface SwarmMemberSnapshot {
  readonly name: string; readonly group?: string; readonly role: SwarmMemberRole; readonly added_by?: string
  readonly model: string; readonly model_display_name: string; readonly workspace: SwarmWorkspaceMode; readonly workspace_path?: string
  readonly channels: readonly string[]; readonly state: SwarmMemberState; readonly killed: boolean
  readonly parked_since?: number; readonly mentions_only?: boolean; readonly last_read_seq: number
  readonly last_post_seq?: number; readonly last_post_time?: string; readonly current_activity?: string
  readonly conversation_id?: string; readonly error?: string
}

export interface SwarmWorkerToolActivity {
  readonly id: string; readonly name: string; readonly summary?: string
  readonly status: 'running' | 'done' | 'error'; readonly started_at: string; readonly finished_at?: string; readonly result_preview?: string
}

export interface SwarmMemberActivitySnapshot {
  readonly phase: 'idle' | 'thinking' | 'responding' | 'tool'; readonly summary?: string
  readonly active_tools: readonly SwarmWorkerToolActivity[]; readonly recent_tools: readonly SwarmWorkerToolActivity[]
  readonly live_text_preview?: string; readonly updated_at?: string
}

export interface SwarmStatusSnapshot {
  readonly active: boolean; readonly session_id: string; readonly title: string; readonly board: 'local'
  readonly open_board: string; readonly head: number; readonly overview: SwarmOverviewSnapshot | null
  readonly channels: readonly SwarmChannelSnapshot[]; readonly members: readonly SwarmMemberSnapshot[]
}

export interface SwarmBoardMessage {
  readonly seq: number; readonly agent: string; readonly channel: string; readonly text: string
  readonly mentions: readonly string[]; readonly channel_mentions: readonly string[]; readonly broadcast: boolean; readonly time: string
}

export interface SwarmEventPayload {
  readonly session_id: string; readonly kind: string; readonly head: number
  readonly status?: SwarmStatusSnapshot; readonly message?: SwarmBoardMessage; readonly member?: SwarmMemberSnapshot
  readonly member_name?: string; readonly member_state?: SwarmMemberState; readonly current_activity?: string; readonly activity?: SwarmMemberActivitySnapshot
}

export interface SwarmMemberCounts {
  readonly total: number; readonly working: number; readonly waiting: number; readonly stopped: number; readonly killed: number; readonly livingWorkers: number
}

// ── ACP ─────────────────────────────────────────────────────────────────

export type AcpAgentProvider = 'xerxes' | 'claude-code' | 'antigravity' | 'codex' | 'acp'
export type AcpAgentTransport = 'native' | 'acp' | 'claude-stream-json' | 'codex-exec-json'
export type AcpLoginPhase = 'starting' | 'awaiting_code' | 'waiting_browser' | 'verifying' | 'done' | 'error' | 'cancelled'

export interface AcpExternalAgentInfo {
  readonly id: string; readonly name: string; readonly provider: AcpAgentProvider; readonly transport: AcpAgentTransport
  readonly available: boolean; readonly command?: string; readonly args?: readonly string[]
  readonly binaryPath?: string; readonly version?: string; readonly installHint?: string; readonly description: string
}

export interface AcpExternalOption { readonly id: string; readonly name: string; readonly description?: string }
export type AcpExternalModelOption = AcpExternalOption
export type AcpExternalModeOption = AcpExternalOption
export type AcpExternalThoughtLevelOption = AcpExternalOption

export interface AcpConfigSelectOption { readonly value: string; readonly name: string; readonly description?: string; readonly group?: string }
export interface AcpConfigOption {
  readonly id: string; readonly name: string; readonly description?: string; readonly category?: string
  readonly type: string; readonly current_value: string | boolean; readonly options: readonly AcpConfigSelectOption[]
}

export interface AcpAuthMethodInfo {
  readonly id: string; readonly name: string; readonly description?: string; readonly type?: string
  readonly args?: readonly string[]; readonly env?: Readonly<Record<string, string>>; readonly meta?: Readonly<Record<string, unknown>>
}

export interface AcpLoginStatus {
  readonly ok: boolean; readonly login_id: string; readonly phase: AcpLoginPhase
  readonly needs_code: boolean; readonly authorization_url?: string; readonly error?: string
}

export interface AcpRuntimeCapabilities {
  readonly prompt: { readonly image: boolean; readonly audio: boolean; readonly embedded_context: boolean }
  readonly session: { readonly load: boolean; readonly resume: boolean; readonly list: boolean; readonly fork: boolean; readonly close: boolean; readonly additional_directories: boolean }
  readonly mcp: { readonly http: boolean; readonly sse: boolean }
  readonly auth_methods: readonly AcpAuthMethodInfo[]
  readonly meta?: Readonly<Record<string, unknown>>
}

export interface AcpAvailableCommand { readonly name: string; readonly description?: string; readonly input_hint?: string; readonly kind?: 'command' | 'skill'; readonly source?: string }
export interface AcpDiscoveredSkill { readonly name: string; readonly description?: string; readonly source?: string; readonly path?: string; readonly slash_command?: string }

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

export interface AcpCatalogResult {
  readonly ok: boolean; readonly connected: boolean; readonly binding?: AcpSessionBinding | null
  readonly commands: readonly AcpAvailableCommand[]; readonly skills: readonly AcpDiscoveredSkill[]
  readonly capabilities?: AcpRuntimeCapabilities; readonly config_options: readonly AcpConfigOption[]
}

// ── SideQuestion & Superagent ───────────────────────────────────────────

export interface SideQuestionToolEvent { readonly name: string; readonly target?: string; readonly status: 'running' | 'done' | 'error' }
export interface SideQuestionTurn {
  readonly startedAt?: number; readonly requestId: string; readonly question: string; readonly answer: string
  readonly model: string; readonly status: 'streaming' | 'done' | 'error'; readonly error?: string; readonly tools?: readonly SideQuestionToolEvent[]
}

export interface SuperagentDotEntry {
  readonly id: string; readonly name: string; readonly goal: string; readonly status: string
  readonly wakeCount: number; readonly memoryCount: number; readonly nextWakeAt?: string; readonly lastWakeAt?: string
  readonly lastOutcome?: string; readonly lastError?: string; readonly model?: string; readonly workspaceIds: readonly string[]
}

export interface SuperagentInboxEntry {
  readonly id: string; readonly kind: string; readonly title: string; readonly body: string
  readonly dotId?: string; readonly dotName?: string; readonly createdAt: string; readonly readAt?: string; readonly archived: boolean
}

export interface SuperagentWatchEntry {
  readonly id: string; readonly kind: string; readonly name: string; readonly target: string; readonly status: string
  readonly intervalSeconds: number; readonly lastCheckedAt?: string; readonly lastTriggeredAt?: string; readonly lastError?: string; readonly preview?: string
}

export interface SuperagentMemoryEntry { readonly id: string; readonly kind: string; readonly content: string; readonly scope?: string; readonly createdAt: string; readonly updatedAt?: string }

export interface SuperagentScheduleEntry {
  readonly id: string; readonly name: string; readonly cron?: string; readonly intervalSeconds?: number
  readonly prompt: string; readonly enabled: boolean; readonly nextRunAt?: string; readonly lastRunAt?: string
}

export interface SuperagentJobEntry {
  readonly id: string; readonly title: string; readonly status: string; readonly runtime?: string
  readonly workspaceId?: string; readonly summary?: string; readonly error?: string; readonly updatedAt?: string; readonly createdAt?: string
}
