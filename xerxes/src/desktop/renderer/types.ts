// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Shared desktop renderer types: wire events, transcript blocks, workspace surfaces, and `window.xerxes` bridge. */

import type { WorkspaceContext } from '../main/contextNavigation.js'
import type { WorkspaceAction } from '../artemis.js'
import type { VoiceView } from '../voiceView.js'
import type { FreshDraft, WorkspaceWindowOptions } from '../freshTask.js'
import type { AttachmentListener } from '../superagentDrop.js'
import type { ReflectionNotice } from './learning.js'
import type { CockpitProgress, HubSocketEvent } from '../hubShared.js'
import type { MacPermissionAction, MacPermissionsState } from '../macPermissionsShared.js'
import type { HubHealthAction, HubHealthState } from '../hubHealthShared.js'
import type { ChatImageRequestWire, ChatImageResult } from '../chatMediaShared.js'
import type { AttachFileResult } from '../attachFilesShared.js'
import type { FileAction, FileActionResult } from '../fileActionShared.js'
import type { VscodeAppearance, VscodeAppearancePatch } from '../vscodeAppearanceShared.js'
import type { ToolContentBlock } from '../../client/toolFormat.js'
import type { MadeFile } from '../../client/madeFiles.js'
import type { SentToCloud } from '../../client/sentToCloud.js'

export type { ToolContentBlock }

export interface DaemonEvent {
  readonly type: string
  readonly payload: Readonly<Record<string, unknown>>
}

type ToastTarget = { readonly sessionId?: string; readonly panel?: 'docs' | 'xerxes'; readonly artifactId?: string }

export interface XerxesBridge {
  onSuperagentFiles?(listener: AttachmentListener): () => void
  superagentCall?(method: string, params?: Record<string, unknown>): Promise<Record<string, unknown>>
  onSuperagentEvent?(handler: (event: DaemonEvent) => void): () => void
  getWindowChrome?(): Promise<{ trafficLights: boolean }>
  onWindowChrome?(handler: (state: { trafficLights: boolean }) => void): () => void
  onMenuCommand?(handler: (command: string) => void): () => void
  onArtemis?(handler: (command: WorkspaceAction) => void): () => void
  onNavigate?(handler: (target: { sessionId?: string; panel?: 'docs' | 'xerxes'; artifactId?: string }) => void): () => void
  onToast?(handler: (toast: {
    readonly id: string; readonly title: string; readonly body: string
    readonly kind?: 'artifact' | 'attention' | 'finished' | 'stopped' | 'failed'
    readonly surfaceId?: number; readonly target?: ToastTarget
  }) => void): () => void
  activateToast?(surfaceId?: number, target?: ToastTarget): Promise<void>
  getContextScope?(): Promise<string>
  getContextHost?(): Promise<string | null>
  getContexts?(): Promise<WorkspaceContext[]>
  activateContext?(id: number, sessionId?: string): Promise<void>
  getResumeSession?(): Promise<string | null>
  voice?(action: string, params?: Record<string, unknown>): Promise<unknown>
  onVoiceView?(handler: (view: VoiceView | null | 'end' | 'show' | 'hands-free' | 'reset-wake') => void): () => void
  remote?(action: string, params?: Record<string, unknown>): Promise<unknown>
  accounts?(action: 'list' | 'login' | 'relogin' | 'create-gemini' | 'cancel-login' | 'copy-login-link' | 'activate' | 'usage' | 'sync-review' | 'sync' | 'remove' | 'agy-status' | 'agy-sync-review' | 'agy-sync', params?: Record<string, unknown>): Promise<unknown>
  onAccountLogin?(handler: (event: { type: 'authorization_url'; login_id: string; url: string }) => void): () => void
  browser?(action: 'state' | 'open' | 'back' | 'forward' | 'reload' | 'stop' | 'bounds' | 'external' | 'reset' | 'ports' | 'port-forward' | 'unforward', params?: Record<string, unknown>): Promise<unknown>
  onBrowserState?(handler: (state: unknown) => void): () => void
  hubCockpit?(action: string, params?: Record<string, unknown>): Promise<unknown>
  onHubSocket?(handler: (event: HubSocketEvent) => void): () => void
  onHubProgress?(handler: (progress: CockpitProgress) => void): () => void
  appUpdate?(action: 'state' | 'check' | 'install' | 'skip' | 'dismiss' | 'open-release'): Promise<unknown>
  onAppUpdate?(handler: (state: unknown) => void): () => void
  onProviderRelay?(handler: () => void): () => void
  macPermissions?(action: MacPermissionAction, params?: Record<string, unknown>): Promise<unknown>
  onMacPermissions?(handler: (state: MacPermissionsState) => void): () => void
  hubHealth?(action: HubHealthAction, params?: Record<string, unknown>): Promise<unknown>
  onHubHealth?(handler: (state: HubHealthState) => void): () => void
  openInEditor?(path: string, line?: number): Promise<boolean>
  openDiff?(path: string): Promise<boolean>
  pickFiles?(): Promise<string[]>
  showSourceControl?(): Promise<boolean>
  setStyle?(style: 'vibes' | 'neo'): Promise<boolean>
  onStyle?(handler: (style: 'vibes' | 'neo') => void): () => void
  setAppearance?(patch: VscodeAppearancePatch): Promise<boolean>
  onAppearance?(handler: (appearance: VscodeAppearance) => void): () => void
  call<T = Record<string, unknown>>(method: string, params?: Record<string, unknown>): Promise<T>
  onEvent(handler: (event: DaemonEvent) => void): () => void
  chooseWorkspace?(): Promise<unknown>
  /** Asks for a folder and only answers which one; null when the person changed their mind. */
  chooseFolder?(): Promise<unknown>
  getWorkspaceDirectories?(): Promise<string[]>
  removeWorkspace?(dir: string): Promise<string[]>
  restoreWorkspace?(dir: string): Promise<string[]>
  openWorkspaceWindow?(dir?: string, resumeSessionId?: string, options?: WorkspaceWindowOptions): Promise<unknown>
  freshDraft?(): Promise<FreshDraft | null>
  startsFresh?(): Promise<boolean>
  freshPreset?(): Promise<string | null>
  setZoomFactor?(factor: number): void
  setWindowBlur?(on: boolean): void
  backgroundData?(name: string): Promise<string>
  isOccluded?(): Promise<boolean>
  onOccluded?(handler: (occluded: boolean) => void): () => void
  useWorkspace?(dir: string, resumeSessionId?: string): Promise<unknown>
  getWorkspace?(): Promise<string | null>
  setNotifications?(on: boolean): Promise<boolean>
  testNotification?(): Promise<boolean>
  getNotificationStatus?(): Promise<{
    readonly enabled: boolean; readonly supported: boolean
    readonly os?: {
      readonly permission: 'allowed' | 'disabled' | 'none_style' | 'not_determined' | 'unknown'
      readonly bundleId: string; readonly alertStyle?: 'banner' | 'alert' | 'none'; readonly message?: string
    }
  }>
  openNotificationSettings?(): Promise<boolean>
  getLoginItem?(): Promise<boolean>
  setLoginItem?(on: boolean): Promise<boolean>
  openPath?(path: string): Promise<boolean>
  openExternal?(url: string): Promise<boolean>
  imageData?(request: ChatImageRequestWire): Promise<ChatImageResult>
  projectIcon?(cwd: string): Promise<string | null>
  fileAction?(action: FileAction, path: string, cwd: string): Promise<FileActionResult>
  /** Desktop only: puts a dropped, pasted or chosen file where this chat can read it. */
  attachFile?(file: File, cwd: string, privateFolders?: readonly string[]): Promise<AttachFileResult>
}

declare global {
  interface Window { readonly xerxes: XerxesBridge }
}

export interface ToolDiffEntry {
  readonly adds?: number; readonly dels?: number; readonly path?: string
  readonly old_text?: string; readonly new_text?: string; readonly oldText?: string; readonly newText?: string
}

export interface ToolItem {
  readonly id: string; readonly verb: string; readonly arg: string; readonly dur: string
  readonly state: 'working' | 'done' | 'failed'
  readonly name: string; readonly title?: string; readonly kind?: string
  readonly input: string; readonly output: string; readonly error?: string; readonly path?: string
  readonly diff?: { readonly adds: number; readonly dels: number; readonly path?: string; readonly old_text?: string; readonly new_text?: string }
  readonly diffs?: readonly ToolDiffEntry[]
  readonly contentBlocks?: readonly ToolContentBlock[]
}

export type HarnessOrigin = 'goal' | 'monitor' | 'schedule' | 'harness'
export function harnessOriginOf(value: unknown): HarnessOrigin | undefined {
  return value === 'goal' || value === 'monitor' || value === 'schedule' || value === 'harness' ? value : undefined
}

export type TranscriptImage = string | { readonly ref: string }
export type Block =
  | { kind: 'user'; id: number; text: string; contextSummary?: boolean; followUp?: boolean; images?: readonly TranscriptImage[]; messageIndex?: number; unsent?: QueueItem }
  | { kind: 'agent'; id: number; text: string; streaming: boolean }
  | { kind: 'thinking'; id: number; text: string; streaming: boolean }
  | { kind: 'tools'; id: number; items: readonly ToolItem[]; running: boolean }
  | { kind: 'notice'; id: number; error: boolean; text: string; planDecision?: 'continue' | 'revise' }
  | { kind: 'reflection'; id: number; reflection: ReflectionNotice }
  | { kind: 'checkpoint'; id: number; turn: number; adds: number; dels: number }
  | { kind: 'agents'; id: number; members: readonly AgentMember[] }
  | { kind: 'files'; id: number; files: readonly MadeFile[] }
  | { kind: 'sent'; id: number; sent: readonly SentToCloud[] }

export interface AgentGroupInfo {
  readonly id: string; readonly label?: string; readonly phase?: string
  readonly costUsd?: number; readonly costPartial?: boolean
}

export interface AgentMember {
  readonly group?: AgentGroupInfo; readonly activity?: string
  readonly startedAt?: number; readonly finishedAt?: number
  readonly tokens?: number; readonly summary?: string
  readonly toolUses?: number; readonly recentTools?: readonly string[]
  readonly key: string; readonly runtimeId?: string; readonly backgroundTaskId?: string
  readonly baseAgent?: string; readonly prompt?: string; readonly model?: string
  readonly providerProfile?: string; readonly reasoningEffort?: string; readonly error?: string
  readonly title: string; readonly status: string
}

export interface BackgroundJob { readonly id: string; readonly title: string; readonly status: string }

export interface SkillSuggestion {
  readonly skillName: string; readonly description: string; readonly version: string
  readonly sourcePath: string; readonly toolCount: number; readonly uniqueTools: readonly string[]
}

export interface AgentPreset {
  readonly id: string; readonly name: string; readonly description: string
  readonly trust: 'project' | 'system' | 'user'
  readonly isDefault: boolean; readonly manageable: boolean; readonly broken?: string
}

export interface CreatorTrace {
  readonly action: string; readonly name: string; readonly version: string
  readonly status: 'ok' | 'error'; readonly detail: string; readonly at: string
}

export interface SessionRow {
  readonly id: string; readonly key: string; readonly title: string; readonly status: string; readonly age: string
  readonly activeAt?: number; readonly turnStartedAt?: number; readonly provider?: string; readonly branch?: string
  readonly current: boolean; readonly kind: 'main' | 'subagent'
  readonly turns: number; readonly messages: number; readonly cwd: string; readonly untitled: boolean
  readonly parentId?: string
  readonly agentDetails?: {
    readonly group?: AgentGroupInfo; readonly provisional?: boolean; readonly requestKey?: string
    readonly baseAgent?: string; readonly providerProfile?: string; readonly reasoningEffort?: string
    readonly lastReceiptAt?: number; readonly summary: string; readonly error: string; readonly model: string
    readonly toolCount?: number | undefined; readonly inputTokens?: number | undefined; readonly outputTokens?: number | undefined
    readonly filesRead: readonly string[]; readonly filesWritten: readonly string[]
    readonly goal?: string; readonly parentId?: string
    readonly thinking?: readonly string[]; readonly notes?: readonly string[]; readonly toolCalls?: readonly ToolItem[]
    readonly startedAt?: number; readonly lastEventAt?: number; readonly durationSeconds?: number
  }
}

export interface Approval {
  readonly id: string; readonly action: string; readonly description: string
  readonly toolCallId?: string; readonly toolName?: string; readonly permissionMode?: string
  readonly inputs?: Readonly<Record<string, unknown>>; readonly cwd?: string; readonly reason?: string
}

/** Files a cloud model wants to read that look sensitive, or what is in a `result` that waits to be sent. */
export interface SensitiveFilesView { readonly files: readonly { readonly name: string; readonly says: string }[]; readonly result: string }

export type ApprovalResponse = 'allow_once' | 'allow_session' | 'deny'

export interface QuestionItem {
  readonly id: string; readonly question: string; readonly options: readonly string[]
  readonly allowFreeform: boolean; readonly multiSelect?: boolean; readonly placeholder?: string
}

export interface TaskQuestion {
  readonly canDelegate?: boolean
  readonly replyState?: 'sending' | 'unavailable' | 'checking' | 'reviewing' | 'locked' | 'stopping'
  readonly needsOwner?: boolean
  readonly replyError?: string
  readonly requestId: string; readonly toolCallId: string; readonly items: readonly QuestionItem[]
  readonly mode?: 'form' | 'url'; readonly url?: string; readonly elicitationId?: string; readonly message?: string
}

export type WorkspaceTab = 'activity' | 'changes' | 'plan' | 'log'
export type DiffLineKind = 'hunk' | 'ctx' | 'add' | 'del'
export interface DiffLine { readonly kind: DiffLineKind; readonly text: string }

export interface DiffFile {
  readonly path: string; readonly adds: number; readonly dels: number; readonly isNew: boolean
  readonly hunks: readonly DiffLine[]; readonly turn: number; readonly turns?: readonly number[]
}

export interface PlanItem { readonly text: string; readonly done: boolean }
export interface PlanState { readonly markdown: string; readonly items: readonly PlanItem[]; readonly turn: number }

export interface QueueItem {
  readonly id: number; readonly text: string; readonly blockId?: number
  readonly images?: ReadonlyArray<{ readonly id: string; readonly mediaType: string; readonly data: string; readonly name: string }>
}

export interface LogEntry { readonly id: number; readonly turn: number; readonly type: string; readonly summary: string }
export interface FailedTurn { readonly error: string; readonly turn: number; readonly lastUser: string }

export interface ModelChoice {
  readonly id: string; readonly provider: string; readonly label?: string; readonly hint?: string
  /** The model an alias stands for, by the provider's own name (Claude Code's `default` is "Opus 5.5"); set only when the provider says. */
  readonly resolvedName?: string
  /** The id of that model, when the provider says. */
  readonly resolvedId?: string
}

export interface CachedModel {
  readonly contextLimit?: number; readonly contextSource?: 'catalog' | 'override' | 'provider' | 'unknown'
  /** The provider's own name for the model, and the model an alias stands for, when the provider says. */
  readonly label?: string; readonly resolvedName?: string
  readonly id: string; readonly maxOutputTokens?: number
  readonly outputSource?: 'catalog' | 'override' | 'provider' | 'unknown'; readonly overridden: boolean
}

export interface ProviderRow {
  readonly name: string; readonly label: string; readonly provider: string; readonly model: string
  readonly active: boolean; readonly baseUrl: string; readonly signsIn: boolean
  readonly ready?: boolean; readonly local?: boolean; readonly responsesApi?: boolean
}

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
  /** Hybrid keeps every file from the cloud model, not only the private folders. */
  readonly allFiles: boolean
  /** The cloud model asks before it opens a file that looks sensitive. */
  readonly askSensitive: boolean
}

export interface RunModeView {
  readonly mode: RunModeName | null
  /** The main agent: Bonsai in Private and in Hybrid led locally, the cloud lead or model otherwise. */
  readonly worker: { readonly profile: string; readonly model: string; readonly local: boolean } | null
  /** Who leads in Hybrid, the cloud advisor Bonsai may ask (with your OK) when it leads, and Hybrid's privacy choices. */
  readonly lead: HybridLeadName | null
  readonly advisor: { readonly profile: string; readonly model: string } | null
  readonly privacy: RunModePrivacyView
  /** Folders no cloud model opens, by their full path; null when the runtime is from before them. */
  readonly privateFolders: readonly string[] | null
  readonly restartPending: boolean; readonly lockedBy: readonly string[]
  /** The mode still at work while `restartPending`; otherwise the same as `mode`. */
  readonly runningMode: RunModeName | null
}

export interface LocalStatusView {
  readonly ready: boolean
  readonly engine: { readonly name: string; readonly label: string; readonly found: boolean; readonly version: string | null; readonly newEnough: boolean | null }
  readonly model: { readonly id: string | null; readonly label: string | null; readonly bytes: number | null; readonly downloaded: boolean }
  readonly server: { readonly running: boolean; readonly port: number | null; readonly contextLength: number | null }
  readonly memoryBytes: number | null; readonly blocker: string | null
}

export interface LocalSetupJobView {
  readonly id: string; readonly state: 'running' | 'done' | 'failed' | 'cancelled'
  readonly step: string; readonly percent: number | null; readonly error: string | null; readonly code: string
}

/** What a running setup switches to when it ends, or null when it only installs the model. */
export interface LocalSetupThenView {
  readonly mode: 'private' | 'hybrid'; readonly lead: HybridLeadName | null
  readonly profile: string | null; readonly model: string | null
}

export interface LocalSetupView {
  readonly status: LocalStatusView | null; readonly job: LocalSetupJobView | null
  /** `last` keeps what the latest setup was for, so a failed one can be tried again as it was. */
  readonly then: LocalSetupThenView | null; readonly last: LocalSetupThenView | null; readonly error: string; readonly loading: boolean
}

/** A message written before there is a model to answer it, sent once the local model is ready. */
export interface HeldMessage {
  readonly id: string; readonly text: string; readonly images: number
  /** The mode it was written for: only that one gets it without another click. */
  readonly mode: RunModeName
  readonly workspace: string; readonly sessionId: string
  /** Whether its chat already had messages. */
  readonly started: boolean
}

/** What connecting a source came to: its profile and models, or why it cannot be used. */
export type SourceConnection =
  | { readonly ok: true; readonly profile: string; readonly models: readonly ModelChoice[] }
  | { readonly ok: false; readonly problem: 'bad_key' | 'no_list' | 'unreachable' | 'failed'; readonly error: string }

export interface ProviderTypeRow { readonly name: string; readonly baseUrl: string; readonly apiKeyEnv: string }

export interface ChannelRow {
  readonly name: string; readonly adapterName: string; readonly enabled: boolean
  readonly lastOperation?: string; readonly lastError?: string
}

export interface ChannelStatus { readonly channels: readonly ChannelRow[]; readonly available: boolean; readonly configured: boolean }

export interface TerminalRow {
  readonly id: string; readonly kind: string; readonly label: string; readonly command: string; readonly cwd: string
  readonly pid?: number; readonly running: boolean; readonly startedAt: number; readonly endedAt?: number
  readonly exitCode: number | null; readonly outputChars: number
  readonly canWrite: boolean; readonly canInterrupt: boolean; readonly canKill: boolean
}

export interface TerminalDetail extends TerminalRow { readonly output: string; readonly outputTruncated: boolean }

export interface SessionSearchHit {
  readonly sessionId: string; readonly messageIndex: number; readonly role: string
  readonly excerpt: string; readonly title: string; readonly updatedAt: string
}

export interface SessionSearchStats { readonly sessions: number; readonly indexedMessages: number; readonly searchableMessages: number }

export type SettingsTab = 'general' | 'personalization' | 'voice' | 'models' | 'intelligence' | 'agents' | 'permissions' | 'mcp' | 'channels' | 'terminals' | 'lsp' | 'hub' | 'macos'

export interface McpServerStatus {
  readonly connected: boolean; readonly tools: number; readonly resources: number
  readonly prompts: number; readonly lastError?: string
}

export type PermissionMode = 'accept-all' | 'auto' | 'manual' | 'plan'
