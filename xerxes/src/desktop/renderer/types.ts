// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Shared types for the desktop app: the wire-facing event vocabulary the
 * daemon pushes (ui/PROTOCOL.md is the contract), the transcript block model
 * the renderer folds events into, the workspace surfaces (changes, plan, log)
 * folded from the same stream, and the `window.xerxes` bridge surface the
 * sandboxed renderer is allowed to see.
 */

// ── Bridge (preload ↔ main ↔ renderer) ──────────────────────────────────
import type { WorkspaceContext } from '../main/contextNavigation.js'
import type { ReflectionNotice } from './learning.js'
import type { CockpitProgress, HubSocketEvent } from '../hubShared.js'
import type { MacPermissionAction, MacPermissionsState } from '../macPermissionsShared.js'
import type { HubHealthAction, HubHealthState } from '../hubHealthShared.js'
import type { ChatImageRequestWire, ChatImageResult } from '../chatMediaShared.js'
import type { FileAction, FileActionResult } from '../fileActionShared.js'

/** A daemon event push after bridge sanitization. Payload is frozen. */
export interface DaemonEvent {
  readonly type: string
  readonly payload: Readonly<Record<string, unknown>>
}

export interface XerxesBridge {
  getWindowChrome?(): Promise<{ trafficLights: boolean }>
  onWindowChrome?(handler: (state: { trafficLights: boolean }) => void): () => void
  /** Menu items the main process routes to the focused shell. */
  onMenuCommand?(handler: (command: string) => void): () => void
  /** A clicked notification names a task and maybe an artifact to open. */
  onNavigate?(handler: (target: { sessionId?: string; panel?: 'docs'; artifactId?: string }) => void): () => void
  /** In-app alert toast mirrored from native notifications. */
  onToast?(handler: (toast: {
    readonly id: string
    readonly title: string
    readonly body: string
    readonly kind?: 'artifact' | 'attention' | 'finished' | 'stopped' | 'failed'
    readonly surfaceId?: number
    readonly target?: { readonly sessionId?: string; readonly panel?: 'docs'; readonly artifactId?: string }
  }) => void): () => void
  /** Jump to the workspace surface and task/artifact referenced by a notification toast. */
  activateToast?(surfaceId?: number, target?: { readonly sessionId?: string; readonly panel?: 'docs'; readonly artifactId?: string }): Promise<void>
  getContextScope?(): Promise<string>
  getContextHost?(): Promise<string | null>
  getContexts?(): Promise<WorkspaceContext[]>
  activateContext?(id: number, sessionId?: string): Promise<void>
  getResumeSession?(): Promise<string | null>
  voice?(action: string, params?: Record<string, unknown>): Promise<unknown>
  remote?(action: string, params?: Record<string, unknown>): Promise<unknown>
  /** create-gemini accepts user-entered label/apiKey/model only; replies never contain a key. */
  accounts?(action: 'list' | 'login' | 'relogin' | 'create-gemini' | 'copy-login-link' | 'activate' | 'usage' | 'sync-review' | 'sync' | 'remove' | 'agy-status' | 'agy-sync-review' | 'agy-sync', params?: Record<string, unknown>): Promise<unknown>
  onAccountLogin?(handler: (event: { type: 'authorization_url'; login_id: string; url: string }) => void): () => void
  /** Browser tab (sandboxed native view; on SSH workspaces its traffic leaves from the host) and port forwards. */
  browser?(action: 'state' | 'open' | 'back' | 'forward' | 'reload' | 'stop' | 'bounds' | 'external' | 'reset' | 'ports' | 'port-forward' | 'unforward', params?: Record<string, unknown>): Promise<unknown>
  onBrowserState?(handler: (state: unknown) => void): () => void
  /** Hub cockpit: link this Mac, pair a phone, sign in to the Hub (see hubShared.ts). */
  hubCockpit?(action: string, params?: Record<string, unknown>): Promise<unknown>
  onHubSocket?(handler: (event: HubSocketEvent) => void): () => void
  onHubProgress?(handler: (progress: CockpitProgress) => void): () => void
  /** The app's own update flow in the main process (see appUpdateController.ts). */
  appUpdate?(action: 'state' | 'check' | 'install' | 'skip' | 'dismiss' | 'open-release'): Promise<unknown>
  onAppUpdate?(handler: (state: unknown) => void): () => void
  onProviderRelay?(handler: () => void): () => void
  /** macOS privacy permissions in the main process (see main/macPermissions.ts); desktop app only. */
  macPermissions?(action: MacPermissionAction, params?: Record<string, unknown>): Promise<unknown>
  onMacPermissions?(handler: (state: MacPermissionsState) => void): () => void
  /** Hub health in the main process (see main/hubHealth.ts); desktop app only. */
  hubHealth?(action: HubHealthAction, params?: Record<string, unknown>): Promise<unknown>
  onHubHealth?(handler: (state: HubHealthState) => void): () => void
  /** VS Code host only. */
  openInEditor?(path: string, line?: number): Promise<boolean>
  openDiff?(path: string): Promise<boolean>
  pickFiles?(): Promise<string[]>
  showSourceControl?(): Promise<boolean>
  setStyle?(style: 'vibes' | 'neo'): Promise<boolean>
  onStyle?(handler: (style: 'vibes' | 'neo') => void): () => void
  call<T = Record<string, unknown>>(method: string, params?: Record<string, unknown>): Promise<T>
  onEvent(handler: (event: DaemonEvent) => void): () => void
  /** Present the folder picker; open independently of the current workspace. */
  chooseWorkspace?(): Promise<unknown>
  getWorkspaceDirectories?(): Promise<string[]>
  /** Remove a local folder from the remembered sidebar workspace list (never deletes files on disk). */
  removeWorkspace?(dir: string): Promise<string[]>
  /** Re-add a previously removed local folder to the remembered sidebar workspace list. */
  restoreWorkspace?(dir: string): Promise<string[]>
  /** existingOnly: bring forward a view already showing the session, else open nothing (resolves null). */
  openWorkspaceWindow?(dir?: string, resumeSessionId?: string, options?: { fresh?: boolean; existingOnly?: boolean; agentPreset?: string }): Promise<unknown>
  /** True once, for a window opened to start a fresh task. */
  startsFresh?(): Promise<boolean>
  /** The agent preset a fresh-task window was opened with, once; null otherwise. */
  freshPreset?(): Promise<string | null>
  /** UI scale: zoom this window's page (0.5–3). */
  setZoomFactor?(factor: number): void
  /** macOS: blur what is behind the window (native material) or show it clear. */
  setWindowBlur?(on: boolean): void
  /** A bundled background as a data URL (so its blur can be baked). */
  backgroundData?(name: string): Promise<string>
  /** Asked once as the page starts: is another workspace view covering it? */
  isOccluded?(): Promise<boolean>
  /** Whether another workspace view covers this page. */
  onOccluded?(handler: (occluded: boolean) => void): () => void
  /** Enter a workspace folder directly (no dialog). */
  useWorkspace?(dir: string, resumeSessionId?: string): Promise<unknown>
  /** Saved workspace folder, or null when the create-workspace gate shows. */
  getWorkspace?(): Promise<string | null>
  /** Ping for needs-input / artifact / task-finished moments. */
  setNotifications?(on: boolean): Promise<boolean>
  /** Send a test system notification to confirm OS banner permissions. */
  testNotification?(): Promise<boolean>
  /** Open the OS notification settings pane for Xerxes Agents. */
  openNotificationSettings?(): Promise<boolean>
  /** Launch-at-login registration (main-process login item). */
  getLoginItem?(): Promise<boolean>
  setLoginItem?(on: boolean): Promise<boolean>
  /** Reveal a daemon-resolved local preset directory in the OS file browser. */
  openPath?(path: string): Promise<boolean>
  /** Open an http, https or mailto link in the system browser or mail app (see chatMediaShared.ts). */
  openExternal?(url: string): Promise<boolean>
  /** An image file the chat shows, read by the host and returned as a data URL, or the reason it cannot be. */
  imageData?(request: ChatImageRequestWire): Promise<ChatImageResult>
  /** Real workspace logo / favicon discovered on disk as a bounded data URL, or null when absent. */
  projectIcon?(cwd: string): Promise<string | null>
  /** Open a workspace file in its default app (`open`) or show it in Finder (`reveal`); see fileActionShared.ts. */
  fileAction?(action: FileAction, path: string, cwd: string): Promise<FileActionResult>
}

declare global {
  interface Window {
    readonly xerxes: XerxesBridge
  }
}

// ── Transcript blocks ───────────────────────────────────────────────────

export interface ToolDiffEntry {
  readonly adds?: number
  readonly dels?: number
  readonly path?: string
  readonly old_text?: string
  readonly new_text?: string
  readonly oldText?: string
  readonly newText?: string
}

export type ToolContentBlock =
  | { readonly type: 'text'; readonly text: string }
  | { readonly type: 'image'; readonly data: string; readonly mime_type: string; readonly uri?: string }
  | { readonly type: 'audio'; readonly data: string; readonly mime_type: string }
  | { readonly type: 'resource'; readonly uri: string; readonly mime_type?: string; readonly text?: string; readonly blob?: string }
  | { readonly type: 'resource_link'; readonly uri: string; readonly name?: string; readonly title?: string; readonly description?: string; readonly mime_type?: string }
  | { readonly type: 'terminal'; readonly terminal_id: string }

export interface ToolItem {
  readonly id: string
  readonly verb: string
  readonly arg: string
  readonly dur: string
  readonly state: 'working' | 'done' | 'failed'
  /** Exact tool identifier plus unabridged request/result for inspection. */
  readonly name: string
  readonly title?: string
  readonly kind?: string
  readonly input: string
  readonly output: string
  readonly error?: string
  /** Workspace file the call touched, for edit-family tools. */
  readonly path?: string
  /** Line delta for edit-family calls, shown as `+a −d` on the trail row. */
  readonly diff?: {
    readonly adds: number
    readonly dels: number
    readonly path?: string
    readonly old_text?: string
    readonly new_text?: string
  }
  /** All structured file diffs attached to a multi-file tool call/update/result. */
  readonly diffs?: readonly ToolDiffEntry[]
  /** Rich structured content blocks (`image`, `resource`, `resource_link`, `terminal`, etc.). */
  readonly contentBlocks?: readonly ToolContentBlock[]
}

/** Who wrote a prompt the human did not: a goal round, a monitor, a schedule, a harness reminder. */
export type HarnessOrigin = 'goal' | 'monitor' | 'schedule' | 'harness'

/** Narrow an untrusted wire value to a harness origin. */
export function harnessOriginOf(value: unknown): HarnessOrigin | undefined {
  return value === 'goal' || value === 'monitor' || value === 'schedule' || value === 'harness' ? value : undefined
}

export type Block =
  | { kind: 'user'; id: number; text: string; contextSummary?: boolean; images?: readonly string[]; messageIndex?: number }
  | { kind: 'agent'; id: number; text: string; streaming: boolean }
  | { kind: 'thinking'; id: number; text: string; streaming: boolean }
  | { kind: 'tools'; id: number; items: readonly ToolItem[]; running: boolean }
  | { kind: 'notice'; id: number; error: boolean; text: string }
  | { kind: 'reflection'; id: number; reflection: ReflectionNotice }
  | { kind: 'checkpoint'; id: number; turn: number; adds: number; dels: number }
  | { kind: 'agents'; id: number; members: readonly AgentMember[] }

/** The workflow run and phase an agent was started in (daemon `group`). */
export interface AgentGroupInfo {
  readonly id: string
  readonly label?: string
  readonly phase?: string
  /** A finished run's published-price cost; `costPartial` when some agents had no price. */
  readonly costUsd?: number
  readonly costPartial?: boolean
}

/** One spawned subagent inside a turn's agents card (dsh in-chat batch). */
export interface AgentMember {
  readonly group?: AgentGroupInfo
  /** What it is doing right now ("Reading kda.py"), while it works. */
  readonly activity?: string
  /** Epoch ms it started, and when it settled; the row's clock. */
  readonly startedAt?: number
  readonly finishedAt?: number
  /** Fresh input + output tokens so far. */
  readonly tokens?: number
  /** First line of its result, once done. */
  readonly summary?: string
  /** Tool calls made so far, and the latest few as readable phrases (newest last). */
  readonly toolUses?: number
  readonly recentTools?: readonly string[]
  /** Store-local identity: spawn call id + index, or the daemon snapshot id. */
  readonly key: string
  readonly runtimeId?: string
  /** Antigravity background task id (`run_workflow`), tracked via Activity (`session.background`). */
  readonly backgroundTaskId?: string
  readonly baseAgent?: string
  readonly prompt?: string
  readonly model?: string
  readonly providerProfile?: string
  readonly reasoningEffort?: string
  readonly error?: string
  readonly title: string
  /** working | completed | failed | cancelled — snapshot statuses pass through mapped. */
  readonly status: string
}

/** A daemon-backgrounded turn (bg-* session) currently working. */
export interface BackgroundJob {
  readonly id: string
  readonly title: string
  readonly status: string
}

/** One runtime-observed repeatable workflow proposed as a reusable skill. */
export interface SkillSuggestion {
  readonly skillName: string
  readonly description: string
  readonly version: string
  readonly sourcePath: string
  readonly toolCount: number
  readonly uniqueTools: readonly string[]
}

/** One persisted action in the policy-gated declarative creator forge. */
export interface AgentPreset {
  readonly id: string
  readonly name: string
  readonly description: string
  readonly trust: 'project' | 'system' | 'user'
  readonly isDefault: boolean
  readonly manageable: boolean
  readonly broken?: string
}

export interface CreatorTrace {
  readonly action: string
  readonly name: string
  readonly version: string
  readonly status: 'ok' | 'error'
  readonly detail: string
  readonly at: string
}

// ── Session rows ────────────────────────────────────────────────────────

export interface SessionRow {
  readonly id: string
  /** Daemon session key — the lazy-enrichment handle for saved rows. */
  readonly key: string
  readonly title: string
  readonly status: string
  readonly age: string
  /** Epoch ms of the latest conversation message; the sidebar's sort key. */
  readonly activeAt?: number
  /** Epoch ms when the active turn started (for live elapsed timers across all rows). */
  readonly turnStartedAt?: number
  /** Normalized runtime/ACP provider (`antigravity`, `claude-code`, `codex`, `acp`, `xerxes`). */
  readonly provider?: string
  /** Last known git branch for this session's workspace. */
  readonly branch?: string
  readonly current: boolean
  readonly kind: 'main' | 'subagent'
  readonly turns: number
  readonly messages: number
  /** Project folder the chat ran in — the workspace grouping key. */
  readonly cwd: string
  /** No daemon-derived title — eligible for first-message enrichment. */
  readonly untitled: boolean
  /** Optional details reported by the parent daemon's subagent snapshot. */
  readonly agentDetails?: {
    readonly group?: AgentGroupInfo
    readonly provisional?: boolean
    readonly requestKey?: string
    readonly baseAgent?: string
    readonly providerProfile?: string
    readonly reasoningEffort?: string
    readonly lastReceiptAt?: number
    readonly summary: string
    readonly error: string
    readonly model: string
    readonly toolCount?: number | undefined
    readonly inputTokens?: number | undefined
    readonly outputTokens?: number | undefined
    readonly filesRead: readonly string[]
    readonly filesWritten: readonly string[]
    readonly goal?: string
    readonly parentId?: string
    readonly thinking?: readonly string[]
    readonly notes?: readonly string[]
    readonly toolCalls?: readonly ToolItem[]
    readonly startedAt?: number
    readonly lastEventAt?: number
    readonly durationSeconds?: number
  }
}

// ── Approval ────────────────────────────────────────────────────────────

export interface Approval {
  /** Desktop's absolute unattended-plan deadline, in Unix milliseconds. */
  readonly autoAcceptAt?: number
  readonly id: string
  readonly action: string
  readonly description: string
  /** The streamed tool call this decision attaches to, when known. */
  readonly toolCallId?: string
  readonly toolName?: string
  /** The effective policy that gated this particular call. */
  readonly permissionMode?: string
  /**
   * The tool's actual arguments. The daemon has always attached these; the
   * renderer used to drop them and re-stringify `arguments` into the
   * description instead, so an approval read `send_message(telegram)` while
   * the recipient and body sat unread on the wire.
   */
  readonly inputs?: Readonly<Record<string, unknown>>
  /** Working directory the call would run in, when the daemon reports one. */
  readonly cwd?: string
  /** Why the policy stopped here, in the daemon's words. */
  readonly reason?: string
}

export type ApprovalResponse = 'allow_once' | 'allow_session' | 'deny'

// ── User questions (daemon `question_request`) ─────────────────────────

export interface QuestionItem {
  readonly id: string
  readonly question: string
  readonly options: readonly string[]
  readonly allowFreeform: boolean
  readonly multiSelect?: boolean
  readonly placeholder?: string
}

export interface TaskQuestion {
  readonly requestId: string
  readonly toolCallId: string
  readonly items: readonly QuestionItem[]
  readonly mode?: 'form' | 'url'
  readonly url?: string
  readonly elicitationId?: string
  readonly message?: string
}

// ── Workspace tabs ──────────────────────────────────────────────────────

export type WorkspaceTab = 'activity' | 'changes' | 'plan' | 'log'

export type DiffLineKind = 'hunk' | 'ctx' | 'add' | 'del'

export interface DiffLine {
  readonly kind: DiffLineKind
  readonly text: string
}

/** One reviewed file: per-path fold of the edit-family calls this session. */
export interface DiffFile {
  readonly path: string
  readonly adds: number
  readonly dels: number
  readonly isNew: boolean
  readonly hunks: readonly DiffLine[]
  readonly turn: number
  /** Every turn in this session that edited this file, so earlier FilesChangedCards stay accurate. */
  readonly turns?: readonly number[]
}

export interface PlanItem {
  readonly text: string
  readonly done: boolean
}

/** The working plan: markdown captured from plan-mode agent output. */
export interface PlanState {
  readonly markdown: string
  readonly items: readonly PlanItem[]
  readonly turn: number
}

/** A steering message accepted by `turn.steer`, mirrored until consumed. */
export interface QueueItem {
  readonly id: number
  readonly text: string
  /** Transcript block id of the optimistic user bubble mirrored by `steer()`. */
  readonly blockId?: number
  readonly images?: ReadonlyArray<{
    readonly id: string
    readonly mediaType: string
    readonly data: string
    readonly name: string
  }>
}

/** One raw daemon event, kept in a bounded ring for the Log tab. */
export interface LogEntry {
  readonly id: number
  readonly turn: number
  readonly type: string
  readonly summary: string
}

export interface FailedTurn {
  readonly error: string
  readonly turn: number
  readonly lastUser: string
}

// ── Models & providers ──────────────────────────────────────────────────

export interface ModelChoice {
  readonly id: string
  /** Display grouping: the serving profile's label when the daemon sends it, else derived from the id. */
  readonly provider: string
  /** The provider's own name for the model, when it gives one. */
  readonly label?: string
  /** The provider's own one-line description. */
  readonly hint?: string
  /**
   * The model an alias stands for, by the provider's own name for it: Claude
   * Code's `default` is "Opus 5.5". Set only when the provider reports what
   * the id resolves to.
   */
  readonly resolvedName?: string
}

export interface CachedModel {
  readonly contextLimit?: number
  /** The provider's own name for the model, when it gives one. */
  readonly label?: string
  /** The model an alias stands for (Claude Code's `default` is "Opus 5.5"), when the provider says. */
  readonly resolvedName?: string
  readonly contextSource?: 'catalog' | 'override' | 'provider' | 'unknown'
  readonly id: string
  readonly maxOutputTokens?: number
  readonly outputSource?: 'catalog' | 'override' | 'provider' | 'unknown'
  readonly overridden: boolean
}

export interface ProviderRow {
  readonly name: string
  /** Display name ("Claude Code" for `claude-code`); `name` is the stored id. */
  readonly label: string
  readonly provider: string
  readonly model: string
  readonly active: boolean
  /** Stored endpoint — the Edit form prefills it; '' when none was sent. */
  readonly baseUrl: string
  /** The credential is a sign-in on each machine (ChatGPT/Codex, Claude Code), not a copyable key. */
  readonly signsIn: boolean
  /** An SSH host reported its own copy of this sign-in working; it then runs there, not through this computer. */
  readonly ready?: boolean
  /** Runs on the workspace host itself (data trust local): a Private or Hybrid worker. */
  readonly local?: boolean
}

/** Private, Hybrid or Cloud: how new tasks run (`run_mode.get`). */
export type RunModeName = 'private' | 'hybrid' | 'cloud'

/** Who leads a Hybrid task: the local model on this machine, or a cloud model. */
export type HybridLeadName = 'local' | 'cloud'

/**
 * Hybrid's privacy choices. `askScope`: with the local model leading, a yes on
 * the escalation card lasts one request or the rest of the task. `cloudResults`:
 * with a cloud lead, it gets short summaries from local agents, or only that
 * their work finished.
 */
export interface RunModePrivacyView {
  readonly askScope: 'request' | 'task'
  readonly cloudResults: 'summary' | 'withhold'
}

export interface RunModeView {
  /** Null until a main profile is chosen, or when the settings match no mode. */
  readonly mode: RunModeName | null
  /** The main agent: Bonsai in Private and in Hybrid led locally, the cloud lead or model otherwise. */
  readonly worker: { readonly profile: string; readonly model: string; readonly local: boolean } | null
  /** Who leads in Hybrid; null in the other modes. */
  readonly lead: HybridLeadName | null
  /** The cloud advisor Bonsai may ask, with your OK, when it leads Hybrid; null otherwise. */
  readonly advisor: { readonly profile: string; readonly model: string } | null
  /** Hybrid's privacy choices (`run_mode.get` `privacy`). */
  readonly privacy: RunModePrivacyView
  /** Saved, but the runtime applies it only after a restart. */
  readonly restartPending: boolean
  /** Environment variables that override the saved mode. */
  readonly lockedBy: readonly string[]
}

/** `local.status`: the engine, model and server for running Bonsai on the workspace host. */
export interface LocalStatusView {
  readonly ready: boolean
  readonly engine: { readonly name: string; readonly label: string; readonly found: boolean; readonly version: string | null; readonly newEnough: boolean | null }
  readonly model: { readonly id: string | null; readonly label: string | null; readonly bytes: number | null; readonly downloaded: boolean }
  readonly server: { readonly running: boolean; readonly port: number | null; readonly contextLength: number | null }
  readonly memoryBytes: number | null
  /** What must happen before setup can work; null when it can run. */
  readonly blocker: string | null
}

export interface LocalSetupJobView {
  readonly id: string
  readonly state: 'running' | 'done' | 'failed' | 'cancelled'
  readonly step: string
  readonly percent: number | null
  readonly error: string | null
}

export interface LocalSetupView {
  readonly status: LocalStatusView | null
  readonly job: LocalSetupJobView | null
  readonly error: string
  readonly loading: boolean
}

/**
 * One adapter the daemon's provider registry knows how to drive — the
 * add/edit form's Provider dropdown. `baseUrl` is the registry default
 * ('' → the type needs an explicit endpoint, e.g. custom); `apiKeyEnv` is
 * the environment variable a blank key falls back to ('' → none).
 */
export interface ProviderTypeRow {
  readonly name: string
  readonly baseUrl: string
  readonly apiKeyEnv: string
}

// ── Channels (daemon gateways: telegram, discord, slack, …) ─────────────

/** One messaging gateway the daemon's channel manager drives. */
export interface ChannelRow {
  readonly name: string
  readonly adapterName: string
  readonly enabled: boolean
  /** Last lifecycle op the gateway ran ('start' | 'stop' | …), when reported. */
  readonly lastOperation?: string
  /** Why the gateway is not up, when the daemon reports one. */
  readonly lastError?: string
}

/** Point-in-time channel-manager status shared by `channel.list` and the `channel_status` broadcast. */
export interface ChannelStatus {
  readonly channels: readonly ChannelRow[]
  /** False when the daemon runs without its channel manager at all. */
  readonly available: boolean
  /** False when no channel credentials are configured yet. */
  readonly configured: boolean
}

// ── Terminals (daemon-tracked shells the agents ran) ────────────────────

/** One daemon-registered terminal in list view — everything but the output. */
export interface TerminalRow {
  readonly id: string
  readonly kind: string
  readonly label: string
  readonly command: string
  readonly cwd: string
  readonly pid?: number
  readonly running: boolean
  /** Epoch ms. */
  readonly startedAt: number
  /** Epoch ms, absent while running. */
  readonly endedAt?: number
  readonly exitCode: number | null
  /** Total characters observed, including any dropped from the mirror. */
  readonly outputChars: number
  readonly canWrite: boolean
  readonly canInterrupt: boolean
  readonly canKill: boolean
}

/** Detail view: a row plus the retained tail of what it printed. */
export interface TerminalDetail extends TerminalRow {
  readonly output: string
  /** Older output was dropped from the mirror before this tail. */
  readonly outputTruncated: boolean
}

// ── Session search (`session.search` over the persisted transcripts) ────

/** One transcript message that matched a search query. */
export interface SessionSearchHit {
  readonly sessionId: string
  readonly messageIndex: number
  readonly role: string
  readonly excerpt: string
  readonly title: string
  readonly updatedAt: string
}

/** What the daemon's search index currently covers. */
export interface SessionSearchStats {
  readonly sessions: number
  readonly indexedMessages: number
  readonly searchableMessages: number
}

// ── Settings ────────────────────────────────────────────────────────────

export type SettingsTab = 'general' | 'models' | 'intelligence' | 'agents' | 'permissions' | 'mcp' | 'channels' | 'terminals' | 'lsp' | 'hub' | 'macos'

/** One MCP server's redacted status, straight from the daemon wire. */
export interface McpServerStatus {
  readonly connected: boolean
  readonly tools: number
  readonly resources: number
  readonly prompts: number
  readonly lastError?: string
}

export type PermissionMode = 'accept-all' | 'auto' | 'manual' | 'plan'
