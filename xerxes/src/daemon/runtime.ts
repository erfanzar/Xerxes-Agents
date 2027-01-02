// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join, resolve } from 'node:path';
import type { LspSettingsView } from '../lsp/settings.js';
import type { LspServerHealth } from '../lsp/manager.js';
import type { LspCompletionItem } from '../lsp/host.js';
import type { PythonCompletionRequest } from '../lsp/pythonCompletion.js';
import type { FormatRequest, FormatResult } from '../lsp/ruffFormat.js';
import { readTurnOutcome, turnOutcomeReason, type TurnOutcomeReason } from '../types/turnOutcome.js';
import { readContextControls, type ContextControls } from '../context/controls.js';
import type { PersonalizationStore, ProfileContext } from '../memory/personalization.js';
import { ValidationError } from '../core/errors.js';
import { optionalCompactionThreshold } from '../context/compactionThreshold.js';
import { warmMessageTokenStats } from '../context/tokenCounter.js';
import { XERXES_VERSION } from '../core/version.js';
import type { HookRunner } from '../extensions/hooks.js';
import { inspectWorkspaceHooks, type WorkspaceHookInspection } from '../extensions/workspaceHooks.js';
import { disarmGoal } from '../runtime/goalDomain.js';
import { GOAL_WAKE_KEY, readGoalWake } from '../runtime/goalWake.js';
import { normalizeInteractionMode } from '../runtime/interactionModes.js';
import { triggerSoftGc } from '../runtime/memoryGuard.js';
import type { WorkflowEvidence } from '../runtime/workflowLearning.js';
import { latestTodosFromExecutions, parseTodoList } from '../runtime/todoSnapshot.js';
import { appendContextDelta, contextDeltaFor } from '../runtime/contextDeltas.js';
import {
  compactPersistedToolExecution,
  DaemonTranscriptStore,
  looksLikeSessionId,
  transcriptHasHistory,
  type DaemonTranscript,
  type DaemonTranscriptEntry,
  type RawMessage,
  type TranscriptMessageJournalAppend,
} from '../session/daemonTranscript.js';
import type { JsonRpcPayload } from '../protocol/jsonRpc.js';
import { FILE_READS_METADATA_KEY, fileReadsForMetadata, hydrateFileReadsFromMetadata } from '../tools/fileState.js';
import { imageUrlContentParts, type TurnImage } from './images.js';
import type { FactoryWorkerControl } from './factoryWorker.js';
import type { FactoryBoardRow } from '../client/factoryBoard.js';
import { DEFAULT_PERMISSION_MODE } from '../streaming/permissions.js';
import { steerAttachments, steerMessage, steerText, type SteerAuthor, type SteerInput } from '../streaming/steer.js';
import type { LlmClient } from '../llms/client.js';
import type { XerxesActor } from '../types/messages.js';
import { applyInteractionRecords, authorSummary } from './collaboration.js';
import { resolveProjectDirectory, xerxesHome } from './paths.js';
import { movedExtra, movedMetadata, movedPath } from './projectMove.js';
import type { DaemonInteractionBoard } from './interactions.js';
import { claimDirectSubagentConversation, isSubagentConversationActive } from './subagentConversations.js';

export type CodeCompletionRequest = PythonCompletionRequest;
export interface CodeCompletionResult { readonly items: readonly LspCompletionItem[]; readonly incomplete: boolean }

export const DAEMON_PROTOCOL_VERSION = 35;
export { XERXES_VERSION };
export const BUN_DAEMON_BUILD_ID = process.env.XERXES_DAEMON_BUILD_ID?.trim() || `bun-runtime-v${XERXES_VERSION}`;
export const MAX_ACTIVE_TURN_STEERS = 64;
export const DEFAULT_MAX_LOADED_SESSIONS = 12;

const LOCAL_PROVIDER_BINDING = 'local_provider_binding';
const TITLE_MAX_CHARS = 60;
const LISTING_CONCURRENCY = 24;
const SAMPLING_KEYS = ['frequency_penalty', 'max_tokens', 'min_p', 'presence_penalty', 'repetition_penalty', 'temperature', 'thinking_budget', 'top_k', 'top_p'] as const;
const BOOLEAN_STATUS_KEYS = ['thinking', 'responses_api', 'auto_title', 'debug', 'fast_mode', 'nudge', 'verbose'] as const;

export interface DaemonEvent {
  readonly payload: JsonRpcPayload;
  readonly type: string;
}

export type DaemonTranscriptMessage = RawMessage & {
  readonly content?: unknown;
  readonly role: string;
  readonly text?: string;
};

export interface InflightSteerSnapshot {
  readonly text: string;
  readonly images?: readonly TurnImage[];
}

export interface InflightToolSnapshot {
  arguments?: string;
  context?: string;
  duration_ms?: number;
  error?: string;
  id?: string;
  name: string;
  ok?: boolean;
  output_preview?: string;
}

export interface DaemonSession {
  activeTurnId: string;
  agentId: string;
  apiCallsComplete?: boolean;
  cancelRequested: boolean;
  cwd: string;
  extra: Record<string, unknown>;
  readonly id: string;
  interactionMode: string;
  lastActive: number;
  inflightUser?: string;
  inflightSteers?: InflightSteerSnapshot[];
  inflightAssistant?: string;
  inflightStartedAt?: number;
  inflightThinking?: string;
  inflightTools?: InflightToolSnapshot[];
  inflightTodoResult?: string;
  messages: DaemonTranscriptMessage[];
  metadata: Record<string, unknown>;
  transcriptGeneration?: number;
  persistedMessageCount?: number;
  model: string;
  modelPinned?: boolean;
  reasoningEffort?: string;
  reasoningPinned?: boolean;
  permissionMode?: string;
  permissionPinned?: boolean;
  planMode: boolean;
  requestScaffold?: {
    readonly capturedAt?: number;
    readonly systemSegments?: readonly { readonly name: string; readonly text: string }[];
    readonly memorySources?: readonly { readonly scope: string; readonly path: string; readonly content: string }[];
    readonly systemPrompt?: string;
    readonly toolSchemas?: readonly Readonly<Record<string, unknown>>[];
  };
  /** The running turn's own message list. `messages` only catches up when the turn ends. Never saved. */
  liveContext?: {
    readonly messages: readonly Readonly<Record<string, unknown>>[];
    /** How many messages the turn started with, and the last of them, so a mid-turn summary can be noticed. */
    readonly startCount: number;
    readonly lastStart: object | undefined;
  };
  readonly sessionKey: string;
  status: 'idle' | 'starting' | 'waiting' | 'working';
  systemPromptAddendum?: string;
  thinkingContent: unknown[];
  toolExecutions: unknown[];
  totalApiCalls?: number;
  totalInputTokens: number;
  totalOutputTokens: number;
  turnCount: number;
  ultraMode?: boolean;
  usageComplete?: boolean;
  workspace: string;
}

export interface OpenSessionOptions {
  readonly expectedSessionId?: string;
  readonly cwd?: string;
  readonly preserveProject?: boolean;
  readonly model?: string;
  readonly resume?: boolean;
  readonly resumeSessionId?: string;
  readonly systemPromptAddendum?: string;
}

export interface SavedDaemonSession {
  readonly agentId: string;
  readonly cwd: string;
  readonly id: string;
  readonly key: string;
  readonly kind: 'main' | 'subagent';
  readonly messageCount: number;
  readonly model?: string;
  readonly acpProvider?: string;
  readonly acpAgentId?: string;
  readonly acpExternalSessionId?: string;
  readonly parentSessionId?: string;
  readonly path: string;
  readonly resumable: boolean;
  readonly rootSessionId?: string;
  readonly status?: string;
  readonly subagentId?: string;
  readonly title: string;
  readonly turnCount: number;
  readonly updatedAt: string;
}

export interface SavedSessionListOptions {
  readonly includeSubagents?: boolean;
  readonly kind?: 'all' | 'main' | 'subagent';
  readonly projectDirectory?: string;
}

export interface RuntimeToolInventoryEntry {
  readonly name: string;
  readonly description?: string;
  readonly exposure: 'loaded' | 'deferred' | 'filtered' | 'unexposed';
  readonly reason: string;
}

export interface RuntimeSwarmHooks {
  readonly ensureSession?: (session: DaemonSession) => Promise<void>;
  readonly sessionAdapter: (session: DaemonSession) => unknown;
}

export interface TurnRunner {
  toolInventory?(session: DaemonSession): readonly RuntimeToolInventoryEntry[];
  attachSwarmHooks?(hooks: RuntimeSwarmHooks): void;
  defaultLlmClient?(): LlmClient | undefined;
  liveMessages?(session: DaemonSession): readonly RawMessage[] | undefined;
  readonly managesSessionState?: boolean;
  dropSession?(sessionId: string): void;
  dropWorkspace?(cwd: string): void;
  run(session: DaemonSession, text: string, signal: AbortSignal, controls?: TurnRunControls): AsyncIterable<DaemonEvent>;
}

export type TurnOrigin = 'human' | 'schedule' | 'monitor' | 'agent';

/** Local human request capability. Never part of a session, replay or event. */
export interface PersonalTurn {
  readonly store: Pick<PersonalizationStore, 'get' | 'learn' | 'recordUsed' | 'remember'>;
  readonly text: string;
  readonly context: ProfileContext;
  readonly eligible: () => boolean;
}

export interface TurnRunControls {
  readonly factory?: FactoryWorkerControl;
  readonly localOwnerTurn?: true;
  readonly workflowEvidence?: WorkflowEvidence;
  readonly suppressWorkflowCapture?: true;
  readonly personalization?: PersonalTurn;
  readonly afterTurn?: (start: () => void) => void;
  readonly origin?: TurnOrigin;
  readonly actor?: XerxesActor;
  drainSteer?(boundary?: 'start' | 'final'): readonly SteerInput[];
  steerWake?(): AbortSignal;
  readonly displayText?: string;
  readonly images?: readonly TurnImage[];
  readonly journal?: TranscriptMessageJournalAppend;
  readonly goalRound?: number;
}

export interface SubmitTurnOptions {
  readonly workflowEvidence?: WorkflowEvidence;
  readonly suppressWorkflowCapture?: true;
  readonly personalization?: PersonalTurn;
  readonly origin?: TurnOrigin;
  readonly actor?: XerxesActor;
  readonly pullQueuedSteers?: () => readonly SteerInput[];
  readonly signal?: AbortSignal;
  readonly displayText?: string;
  readonly images?: readonly TurnImage[];
  readonly goalRound?: number;
  readonly announceSuppressedTurn?: boolean;
  readonly userAuthored?: boolean;
  /** Server-side transport check for interactive confirmation, not unattended authority. */
  readonly nativeSocketTurn?: true;
  readonly localSuperagentDelegated?: boolean;
}

export interface SubagentRetryRequest {
  readonly message?: string;
  readonly sessionKey?: string;
  readonly task: string;
}

export interface SubagentRetryResult {
  readonly agent?: Readonly<Record<string, unknown>>;
  readonly error?: string;
  readonly ok: boolean;
  readonly [key: string]: unknown;
}

export interface DaemonRuntime {
  /** Without a folder, the jobs of every project. */
  listSavedFactoryRows?(cwd: string | undefined, live: ReadonlySet<string>): Promise<FactoryBoardRow[]>;
  runFactoryWorker?(worker: FactoryWorkerControl, cwd: string, text: string, signal: AbortSignal, images: readonly TurnImage[]): AsyncIterable<DaemonEvent>;
  lspSettings?(): LspSettingsView | undefined;
  saveLspSettings?(request: unknown, signal?: AbortSignal): Promise<LspSettingsView | undefined>;
  releaseLsp?(sessionKey: string, name: string): Promise<boolean>;
  lspHealth?(sessionKey: string): Promise<readonly LspServerHealth[] | undefined>;
  completeCode?(sessionKey: string, request: CodeCompletionRequest, signal?: AbortSignal): Promise<CodeCompletionResult | undefined>;
  formatCode?(sessionKey: string, request: FormatRequest, signal?: AbortSignal): Promise<FormatResult | undefined>;
  cancelAllTurns(): number;
  cancelTurn(sessionKey: string): boolean;
  liveTurnMessages?(session: DaemonSession): readonly DaemonTranscriptMessage[] | undefined;
  retrySubagent?(request: SubagentRetryRequest): Promise<SubagentRetryResult>;
  interruptSubagent?(request: { sessionKey: string; task?: string }): Promise<{ ok: boolean; found?: boolean; interrupted?: number; error?: string }>;
  steerSubagent?(request: { sessionKey: string; task: string; message: string }): Promise<{ ok: boolean; delivered?: boolean; error?: string }>;
  dropWorkspace?(cwd: string): void;
  deleteSavedSession?(sessionId: string): Promise<boolean>;
  removeSavedTranscript?(sessionId: string): Promise<boolean>;
  moveProject?(from: string, to: string): Promise<{ readonly moved: number; readonly failed: number }>;
  hasRunningSubagents?(sessionId: string): boolean;
  evictSession(sessionKey: string): void;
  flushSessions(mode?: 'append' | 'rewrite', rewriteSessionKey?: string, onlySessionKey?: string): Promise<void>;
  saveSessionContextControls?(sessionKey: string, controls: ContextControls): Promise<void>;
  resetSavedTranscriptState?(): void;
  listSavedSessions(limit?: number, options?: SavedSessionListOptions): Promise<readonly SavedDaemonSession[]>;
  listSessions(): readonly DaemonSession[];
  messageJournal?(sessionId: string, cwd?: string): TranscriptMessageJournalAppend;
  openSession(sessionKey: string, agentId?: string, options?: OpenSessionOptions): Promise<DaemonSession>;
  reload(overrides?: JsonRpcPayload): JsonRpcPayload;
  settings?(): JsonRpcPayload;
  setSessionMode(sessionKey: string, mode: string, planMode?: boolean): Promise<DaemonSession | undefined>;
  setSessionHarnessMode?(sessionKey: string, mode: 'lean' | 'full'): Promise<DaemonSession | undefined>;
  selectSessionAgent?(sessionKey: string, agentId: string): Promise<DaemonSession | undefined>;
  setSessionModel?(sessionKey: string, model: string, providerProfile?: string, localProviderProfile?: string): Promise<DaemonSession | undefined>;
  setSessionReasoning?(sessionKey: string, effort: string): Promise<DaemonSession | undefined>;
  setSessionPermissionMode?(sessionKey: string, mode: string): Promise<DaemonSession | undefined>;
  setSessionUltra?(sessionKey: string, enabled: boolean): Promise<DaemonSession | undefined>;
  sessionStatus(sessionKey: string): DaemonSession | undefined;
  sessionById?(sessionId: string): DaemonSession | undefined;
  evictIdleSessions?(options?: { readonly maxLoaded?: number; readonly isPinned?: (session: DaemonSession) => boolean }): Promise<readonly string[]>;
  toolInventory?(sessionKey: string): readonly RuntimeToolInventoryEntry[] | undefined;
  attachSwarmHooks?(hooks: RuntimeSwarmHooks): void;
  defaultLlmClient?(): LlmClient | undefined;
  inspectHooks?(sessionKey: string): WorkspaceHookInspection | undefined;
  /** Run the hooks that want to know before a session is summarized. */
  beforeCompact?(session: DaemonSession, model: string, manual: boolean): Promise<void>;
  /** Read the hook configuration again. Returns false if this host has none. */
  reloadHooks?(): boolean;
  shutdown?(): Promise<void>;
  steerTurn(sessionKey: string, content: string, images?: readonly TurnImage[], author?: SteerAuthor): boolean;
  discardPendingSteers?(sessionKey: string): number;
  hasPendingSteer?(sessionKey: string): boolean;
  status(): JsonRpcPayload;
  submitTurn(sessionKey: string, text: string, emit: (event: DaemonEvent) => void, options?: SubmitTurnOptions): Promise<void>;
}

export interface DaemonBackgroundCommandLifecycle {
  disposeAll(): Promise<void>;
  disposeOwner(owner: string): Promise<void>;
}

export interface InMemoryDaemonRuntimeOptions {
  readonly lspSettings?: () => LspSettingsView;
  readonly saveLspSettings?: (request: unknown, signal?: AbortSignal) => Promise<LspSettingsView>;
  readonly releaseLsp?: (cwd: string, name: string) => Promise<void>;
  readonly lspHealth?: (cwd: string) => Promise<readonly LspServerHealth[]>;
  readonly completeCode?: (cwd: string, request: CodeCompletionRequest, signal?: AbortSignal) => Promise<CodeCompletionResult>;
  readonly formatCode?: (cwd: string, request: FormatRequest, signal?: AbortSignal) => Promise<FormatResult>;
  readonly backgroundCommands?: DaemonBackgroundCommandLifecycle;
  readonly baseUrl?: string;
  readonly buildId?: string;
  readonly currentProjectDirectory?: string;
  readonly hookRunner?: HookRunner;
  readonly hookRunnerForSession?: (session: DaemonSession) => HookRunner;
  readonly reloadHooks?: () => void;
  readonly model?: string;
  readonly permissionMode?: string;
  readonly interactions?: DaemonInteractionBoard;
  readonly runtimeSettings?: JsonRpcPayload;
  readonly maxLoadedSessions?: number;
  readonly isSessionPinned?: (session: DaemonSession) => boolean;
  readonly sessionDirectory?: string;
  readonly onSessionEvict?: (sessionId: string) => unknown;
  readonly liveSubagentIds?: () => readonly string[];
  readonly refreshSubagents?: (session: DaemonSession) => void;
  readonly runningSubagents?: (sessionId: string) => number;
  readonly subagentRetry?: (request: SubagentRetryRequest) => Promise<SubagentRetryResult>;
  readonly subagentSteer?: (request: { sessionKey: string; task: string; message: string }) => Promise<{ ok: boolean; delivered?: boolean; error?: string }>;
  readonly subagentInterrupt?: (request: { sessionKey: string; task?: string }) => Promise<{ ok: boolean; found?: boolean; interrupted?: number; error?: string }>;
  readonly onSessionModeChange?: (sessionId: string, mode: string) => void;
  readonly shutdown?: () => Promise<void> | void;
  readonly statusInventory?: () => { readonly activeSubagents?: number; readonly skills?: number; readonly tools?: number };
  readonly transcriptStore?: DaemonTranscriptStore;
  readonly turnRunnerFactory?: (settings: Readonly<JsonRpcPayload>) => TurnRunner | undefined;
  readonly workspaceRoot?: string;
}

/** Stateful Bun daemon runtime with transcript persistence and v35 lifecycle semantics. */
export class InMemoryDaemonRuntime implements DaemonRuntime {
  private readonly abortControllers = new Map<string, AbortController>();
  private readonly inFlightTurnRunners = new Map<string, TurnRunner>();
  private readonly backgroundOwnerCleanups = new Map<string, Promise<void>>();
  private readonly steerWakes = new Map<string, AbortController>();
  private readonly directSubagentClaims = new Map<string, () => void>();
  private readonly currentProjectDirectory: string;
  private readonly options: InMemoryDaemonRuntimeOptions;
  private readonly runtimeSettings: JsonRpcPayload;
  private readonly sessions = new Map<string, DaemonSession>();
  private readonly sessionsById = new Map<string, DaemonSession>();
  private readonly sessionLastTouched = new Map<string, number>();
  private touchCounter = 0;
  private readonly maxLoadedSessions: number;
  private idleSessionPinCheck: ((session: DaemonSession) => boolean) | undefined;
  private idleEvictionInFlight: Promise<string[]> | undefined;
  private readonly exclusiveSessionWrites = new Set<string>();
  private readonly sessionWrites = new WeakMap<DaemonSession, Promise<unknown>>();
  private readonly sessionOpenPromises = new Map<string, Promise<DaemonSession>>();
  private readonly sessionIdClaims = new Map<string, string>();
  private readonly pendingDefaultSessions = new Set<string>();
  private readonly savedSessionFingerprints = new WeakMap<DaemonSession, SessionSaveFingerprint>();
  private shutdownPromise: Promise<void> | undefined;
  private readonly steerQueues = new Map<string, SteerInput[]>();
  private readonly transcriptStore: DaemonTranscriptStore;
  private turnRunner: TurnRunner;
  private swarmHooks: RuntimeSwarmHooks | undefined;
  private readonly workspaceRoot: string;

  constructor(turnRunner: TurnRunner | undefined = undefined, options: InMemoryDaemonRuntimeOptions = {}) {
    const home = xerxesHome();
    this.options = options;
    this.runtimeSettings = {
      ...(options.runtimeSettings ?? {}),
      ...(options.model ? { model: options.model } : {}),
      ...(options.baseUrl ? { base_url: options.baseUrl } : {}),
      ...(options.permissionMode ? { permission_mode: options.permissionMode } : {}),
    };
    this.currentProjectDirectory = resolve(options.currentProjectDirectory ?? process.cwd());
    this.workspaceRoot = resolve(options.workspaceRoot ?? join(home, 'agents'));
    this.transcriptStore = options.transcriptStore ?? new DaemonTranscriptStore({
      directory: options.sessionDirectory ?? join(home, 'sessions'),
      currentProjectDirectory: this.currentProjectDirectory,
      workspaceRoot: this.workspaceRoot,
    });
    this.turnRunner = turnRunner ?? options.turnRunnerFactory?.(this.runtimeSettings) ?? new EchoTurnRunner();
    this.maxLoadedSessions = typeof options.maxLoadedSessions === 'number' && Number.isSafeInteger(options.maxLoadedSessions) && options.maxLoadedSessions >= 0
      ? options.maxLoadedSessions : DEFAULT_MAX_LOADED_SESSIONS;
    this.idleSessionPinCheck = options.isSessionPinned;
  }

  setIdleSessionPinCheck(check: ((session: DaemonSession) => boolean) | undefined): void { this.idleSessionPinCheck = check; }
  attachSwarmHooks(hooks: RuntimeSwarmHooks): void { this.swarmHooks = hooks; this.turnRunner.attachSwarmHooks?.(hooks); }
  defaultLlmClient(): LlmClient | undefined { return this.turnRunner.defaultLlmClient?.(); }
  dropWorkspace(cwd: string): void { this.turnRunner.dropWorkspace?.(cwd); }
  hasRunningSubagents(sessionId: string): boolean { return (this.options.runningSubagents?.(sessionId) ?? 0) > 0; }
  removeSavedTranscript(sessionId: string): Promise<boolean> { return this.transcriptStore.remove(sessionId); }
  messageJournal(sessionId: string, cwd?: string): TranscriptMessageJournalAppend { return this.transcriptStore.journalAppender(sessionId, cwd); }
  settings(): JsonRpcPayload { return { ...this.runtimeSettings }; }
  sessionById(sessionId: string): DaemonSession | undefined { return this.sessionsById.get(sessionId); }
  lspSettings(): LspSettingsView | undefined { return this.options.lspSettings?.(); }
  saveLspSettings(request: unknown, signal?: AbortSignal): Promise<LspSettingsView | undefined> { return Promise.resolve(this.options.saveLspSettings?.(request, signal)); }

  cancelAllTurns(): number {
    let cancelled = 0;
    for (const key of this.sessions.keys()) if (this.cancelTurn(key)) cancelled += 1;
    return cancelled;
  }

  retrySubagent(request: SubagentRetryRequest): Promise<SubagentRetryResult> {
    return this.options.subagentRetry ? this.options.subagentRetry(request) : Promise.resolve({ ok: false, error: 'This daemon runtime does not expose subagent retry.' });
  }
  interruptSubagent(request: { sessionKey: string; task?: string }): Promise<{ ok: boolean; found?: boolean; interrupted?: number; error?: string }> {
    return this.options.subagentInterrupt ? this.options.subagentInterrupt(request) : Promise.resolve({ ok: false, error: 'This daemon runtime does not expose subagent interrupt.' });
  }
  steerSubagent(request: { sessionKey: string; task: string; message: string }): Promise<{ ok: boolean; delivered?: boolean; error?: string }> {
    return this.options.subagentSteer ? this.options.subagentSteer(request) : Promise.resolve({ ok: false, error: 'This daemon runtime does not expose subagent steering.' });
  }

  liveTurnMessages(session: DaemonSession): readonly DaemonTranscriptMessage[] | undefined {
    return (this.inFlightTurnRunners.get(session.id) ?? this.turnRunner).liveMessages?.(session) as readonly DaemonTranscriptMessage[] | undefined;
  }

  cancelTurn(sessionKey: string): boolean {
    const controller = this.abortControllers.get(sessionKey);
    if (!controller) return false;
    const session = this.sessions.get(sessionKey);
    if (session) {
      session.cancelRequested = true;
      disarmGoal(session.id);
    }
    controller.abort(new Error('Turn cancelled'));
    return true;
  }

  async deleteSavedSession(sessionId: string): Promise<boolean> {
    if (this.exclusiveSessionWrites.has(sessionId)) throw new Error('A session persistence operation is already in progress');
    const active = this.sessionsById.get(sessionId);
    if (active?.activeTurnId) throw new Error('Cannot delete a session with an active turn');
    this.exclusiveSessionWrites.add(sessionId);
    try {
      const deleted = await this.transcriptStore.remove(sessionId);
      if (active) this.evictSession(active.sessionKey);
      return deleted || active !== undefined;
    } finally { this.exclusiveSessionWrites.delete(sessionId); }
  }

  /** Point every thread of a renamed or moved project at its new folder. The messages stay as they are. */
  async moveProject(from: string, to: string): Promise<{ readonly moved: number; readonly failed: number }> {
    const inside = (path: string): boolean => movedPath(path, from, to) !== undefined;
    let moved = 0, failed = 0;
    const attempt = async (sessionId: string, move: () => Promise<unknown>): Promise<void> => {
      try { await move(); moved += 1; }
      catch (error) { failed += 1; console.warn(`Could not move session ${sessionId} to ${to}: ${errorMessage(error)}`); }
    };
    const moveLive = async (session: DaemonSession): Promise<void> => {
      session.cwd = movedPath(session.cwd, from, to) ?? session.cwd;
      session.metadata = movedMetadata(session.metadata, from, to);
      session.extra = movedExtra(session.extra, from, to);
      await attempt(session.id, () => this.saveSession(session));
    };
    const live = [...this.sessions.values()].filter(s => inside(s.cwd) || inside(sessionProjectDirectory(s)));
    if (live.some(s => s.activeTurnId || this.hasRunningSubagents(s.id))) throw new Error('Work is still running in this project');
    for (const session of live) await moveLive(session);
    for (const entry of await this.transcriptStore.listEntries()) {
      if (this.sessionsById.has(entry.sessionId)) continue;
      const row = await this.savedSessionRow(entry, undefined);
      if (!row || !inside(row.cwd)) continue;
      const saved = await this.transcriptStore.load(entry.sessionId, { currentProjectDirectory: to, workspaceRoot: this.workspaceRoot });
      // Another window can open the thread while this loop reads. Its live copy is then the one to change.
      const opened = this.sessionsById.get(entry.sessionId);
      if (opened) { if (inside(opened.cwd)) await moveLive(opened); continue; }
      if (saved) await attempt(entry.sessionId, () => this.transcriptStore.save(
        { ...saved, cwd: movedPath(saved.cwd, from, to) ?? saved.cwd, metadata: movedMetadata(saved.metadata, from, to), extra: movedExtra(saved.extra, from, to) },
        { mode: 'append', expectedGeneration: saved.generation ?? 0, expectedMessageCount: saved.messages.length },
      ));
    }
    return { moved, failed };
  }

  evictSession(sessionKey: string): void {
    const session = this.sessions.get(sessionKey);
    const sessionId = session?.id ?? sessionKey;
    const hooks = session ? this.options.hookRunnerForSession?.(session) ?? this.options.hookRunner : undefined;
    if (session && hooks?.hasHooks('on_session_end')) {
      void hooks.run('on_session_end', { cwd: session.cwd, session_id: sessionId, turns: session.turnCount });
    }
    this.abortControllers.get(sessionKey)?.abort(new Error('Session evicted'));
    this.abortControllers.delete(sessionKey);
    this.options.interactions?.cancelSession(sessionId);
    this.queueBackgroundOwnerCleanup(sessionId);
    this.observeSessionCleanup(sessionId, () => this.options.onSessionEvict?.(sessionId));
    this.dropSessionFromMaps(sessionKey, session, sessionId);
  }

  private dropSessionFromMaps(sessionKey: string, session: DaemonSession | undefined, sessionId: string): void {
    this.turnRunner.dropSession?.(sessionId);
    const inFlightRunner = this.inFlightTurnRunners.get(sessionId);
    if (inFlightRunner && inFlightRunner !== this.turnRunner) inFlightRunner.dropSession?.(sessionId);
    this.steerQueues.delete(sessionKey);
    this.steerWakes.delete(sessionKey);
    this.pendingDefaultSessions.delete(sessionKey);
    this.directSubagentClaims.get(sessionKey)?.();
    this.directSubagentClaims.delete(sessionKey);
    this.sessions.delete(sessionKey);
    this.sessionLastTouched.delete(sessionKey);
    if (session && this.sessionsById.get(session.id) === session) this.sessionsById.delete(session.id);
  }

  async evictIdleSessions(options?: { readonly maxLoaded?: number; readonly isPinned?: (session: DaemonSession) => boolean }): Promise<string[]> {
    const limit = options?.maxLoaded ?? this.maxLoadedSessions;
    if (limit <= 0 || this.sessions.size <= limit) return [];
    if (this.idleEvictionInFlight && options === undefined) return this.idleEvictionInFlight;
    const pinCheck = options?.isPinned ?? this.idleSessionPinCheck;
    const isProtected = (key: string, session: DaemonSession): boolean =>
      Boolean(session.activeTurnId) || session.status !== 'idle' || this.abortControllers.has(key)
      || this.sessionOpenPromises.has(key) || this.exclusiveSessionWrites.has(session.id)
      || this.hasPendingSteer(key) || (this.options.runningSubagents?.(session.id) ?? 0) > 0 || pinCheck?.(session) === true;

    const run = (async (): Promise<string[]> => {
      const evictedIds: string[] = [];
      let releasedLarge = false;
      const candidates = [...this.sessions.entries()].sort(
        (a, b) => (this.sessionLastTouched.get(a[0]) ?? 0) - (this.sessionLastTouched.get(b[0]) ?? 0),
      );
      for (const [key, session] of candidates) {
        if (this.sessions.size <= limit) break;
        if (this.sessions.get(key) !== session || isProtected(key, session)) continue;
        if (transcriptHasHistory({ messages: session.messages, turnCount: session.turnCount, metadata: session.metadata })) {
          try { await this.saveSession(session, 'append'); } catch { continue; }
        }
        if (this.sessions.get(key) !== session || isProtected(key, session)) continue;
        if (session.messages.length >= 20) releasedLarge = true;
        this.dropSessionFromMaps(key, session, session.id);
        evictedIds.push(session.id);
      }
      if (releasedLarge) triggerSoftGc();
      return evictedIds;
    })();
    if (options === undefined) {
      this.idleEvictionInFlight = run.finally(() => { if (this.idleEvictionInFlight === run) this.idleEvictionInFlight = undefined; });
      return this.idleEvictionInFlight;
    }
    return run;
  }

  private touchSession(sessionKey: string): void { this.sessionLastTouched.set(sessionKey, ++this.touchCounter); }

  private queueBackgroundOwnerCleanup(sessionId: string): void {
    const disposeOwner = this.options.backgroundCommands?.disposeOwner;
    if (!disposeOwner) return;
    const pending = (this.backgroundOwnerCleanups.get(sessionId) ?? Promise.resolve())
      .catch(() => {}).then(() => disposeOwner.call(this.options.backgroundCommands, sessionId));
    this.backgroundOwnerCleanups.set(sessionId, pending);
    void pending
      .catch(error => { console.error(`Cleaning up resources for evicted session '${sessionId}' failed: ${errorMessage(error)}`); })
      .finally(() => { if (this.backgroundOwnerCleanups.get(sessionId) === pending) this.backgroundOwnerCleanups.delete(sessionId); });
  }

  private async awaitBackgroundOwnerCleanup(sessionId: string): Promise<void> {
    try { await this.backgroundOwnerCleanups.get(sessionId); } catch { /* already reported */ }
  }

  private observeSessionCleanup(sessionId: string, cleanup: () => unknown): void {
    try {
      const pending = cleanup();
      if (pending && typeof (pending as { catch?: unknown }).catch === 'function') {
        void (pending as Promise<unknown>).catch(error => {
          console.error(`Cleaning up resources for evicted session '${sessionId}' failed: ${errorMessage(error)}`);
        });
      }
    } catch (error) {
      console.error(`Cleaning up resources for evicted session '${sessionId}' failed: ${errorMessage(error)}`);
    }
  }

  async saveSessionContextControls(sessionKey: string, controls: ContextControls): Promise<void> {
    const session = this.sessions.get(sessionKey);
    if (!session || session.activeTurnId || session.status !== 'idle') throw new Error('An idle active session is required');
    if (this.exclusiveSessionWrites.has(session.id)) throw new Error('A session persistence operation is already in progress');
    if (!transcriptHasHistory({ messages: session.messages, turnCount: session.turnCount })) throw new Error('Complete a conversation turn before saving context controls');
    const next = readContextControls({ context_controls: controls });
    if (next.revision !== readContextControls(session.metadata).revision + 1) throw new Error('Context controls changed; refresh before saving');
    const previous = session.metadata;
    this.exclusiveSessionWrites.add(session.id);
    session.metadata = { ...previous, context_controls: next };
    try { await this.saveSession(session); }
    catch (error) { session.metadata = previous; throw error; }
    finally { this.exclusiveSessionWrites.delete(session.id); }
  }

  async flushSessions(mode: 'append' | 'rewrite' = 'append', rewriteSessionKey?: string, onlySessionKey?: string): Promise<void> {
    const targets = onlySessionKey !== undefined
      ? (() => { const m = this.sessions.get(onlySessionKey); return m ? [m] : []; })()
      : [...this.sessions.values()];
    for (const session of targets) {
      const sessionMode = mode === 'rewrite' && rewriteSessionKey !== undefined && session.sessionKey !== rewriteSessionKey ? 'append' : mode;
      try {
        await this.saveSession(session, sessionMode);
      } catch (error) {
        const message = errorMessage(error);
        if (session.activeTurnId || !message.includes('conflicts with persisted history')) throw error;
        const preserved = await this.transcriptStore.preserveDivergent(session.id, {
          key: session.sessionKey, cwd: session.cwd, turn_count: session.turnCount,
          transcript_generation: session.transcriptGeneration ?? 0, messages: session.messages,
          metadata: session.metadata, tool_executions: session.toolExecutions, thinking_content: session.thinkingContent,
        }, message);
        this.evictSession(session.sessionKey);
        try {
          await this.openSession(session.sessionKey, session.agentId, { cwd: sessionProjectDirectory(session), resume: true, resumeSessionId: session.id });
        } catch (reloadError) {
          console.warn(`Session ${session.id} conflicted with its saved transcript (${message}); kept the live copy at ${preserved}, but could not reload the saved one: ${errorMessage(reloadError)}`);
          continue;
        }
        console.warn(`Session ${session.id} conflicted with its saved transcript (${message}); kept the live copy at ${preserved} and reloaded the saved one`);
      }
    }
  }

  resetSavedTranscriptState(): void {
    for (const session of this.sessions.values()) {
      session.transcriptGeneration = 0;
      session.persistedMessageCount = 0;
      this.savedSessionFingerprints.delete(session);
    }
  }

  /** Private projection only; never join it into a SavedDaemonSession. */
  async listSavedFactoryRows(cwd: string | undefined, live: ReadonlySet<string>): Promise<FactoryBoardRow[]> {
    const { projectFactoryRow } = await import('./factoryBoard.js');
    return this.transcriptStore.listFactoryRows(cwd, live, projectFactoryRow);
  }

  async listSavedSessions(limit = 0, options: SavedSessionListOptions = {}): Promise<readonly SavedDaemonSession[]> {
    const projectDirectory = options.projectDirectory ? resolve(options.projectDirectory) : undefined;
    const entries = [...await this.transcriptStore.listEntries()].sort((a, b) => b.modifiedAtMillis - a.modifiedAtMillis);
    const summaries: SavedDaemonSession[] = [];
    for (let i = 0; i < entries.length; i += LISTING_CONCURRENCY) {
      const batch = entries.slice(i, i + LISTING_CONCURRENCY);
      const rows = await Promise.all(batch.map(entry => this.savedSessionRow(entry, projectDirectory)));
      for (const row of rows) if (row) summaries.push(row);
    }
    summaries.sort((left, right) => timestampMillis(right.updatedAt) - timestampMillis(left.updatedAt));
    return selectSavedSessionSummaries(summaries, limit, options);
  }

  private async savedSessionRow(entry: DaemonTranscriptEntry, projectDirectory: string | undefined): Promise<SavedDaemonSession | undefined> {
    const result = await this.transcriptStore.readListingHeader(entry.sessionId, entry);
    if (result.kind === 'header' && result.header.turnCount > 0) {
      if (projectDirectory !== undefined && sourceProjectDirectory(result.header.metadata, result.header.cwd) !== projectDirectory) return undefined;
      return savedSessionSummary({ ...result.header, path: entry.path });
    }
    if (result.kind === 'unreadable') return unreadableSavedSession(entry);
    const transcript = await this.transcriptStore.loadForListing(entry.sessionId);
    if (!transcript) return unreadableSavedSession(entry);
    if (!transcriptHasHistory(transcript)) return undefined;
    if (projectDirectory !== undefined && transcriptProjectDirectory(transcript) !== projectDirectory) return undefined;
    return savedSessionSummary({
      agentId: transcript.agentId, cwd: transcript.cwd, key: transcript.key,
      messageCount: transcript.messages.length, messages: transcript.messages,
      metadata: transcript.metadata, path: entry.path, sessionId: transcript.sessionId,
      turnCount: transcript.turnCount, updatedAt: transcript.updatedAt,
    });
  }

  listSessions(): readonly DaemonSession[] {
    return [...this.sessions.values()].sort((left, right) => right.lastActive - left.lastActive);
  }

  async openSession(sessionKey: string, agentId?: string, options: OpenSessionOptions = {}): Promise<DaemonSession> {
    const key = sessionKey || 'default';
    const previous = this.sessionOpenPromises.get(key);
    const opening = (async () => {
      if (previous) { try { await previous; } catch { /* failed opener must not poison key */ } }
      return this.initializeSession(key, agentId, options);
    })();
    this.sessionOpenPromises.set(key, opening);
    try { return await opening; }
    finally { if (this.sessionOpenPromises.get(key) === opening) this.sessionOpenPromises.delete(key); }
  }

  private async initializeSession(key: string, agentId?: string, options: OpenSessionOptions = {}): Promise<DaemonSession> {
    const existing = this.sessions.get(key);
    if (existing) {
      if (options.expectedSessionId !== undefined && existing.id !== options.expectedSessionId) throw new Error('Scheduled conversation identity changed');
      const existingIsSubagent = metadataIsSubagent(existing.metadata);
      const requestedCwd = options.cwd ? resolve(options.cwd) : undefined;
      if (options.preserveProject && requestedCwd && resolveProjectDirectory(existing.cwd) !== resolveProjectDirectory(requestedCwd)) {
        throw new ValidationError('session_id', 'belongs to another workspace; choose a separate session', key);
      }
      if (existingIsSubagent && requestedCwd && sessionProjectDirectory(existing) !== requestedCwd) {
        throw new ValidationError('session_id', 'belongs to a subagent history from a different project', key);
      }
      if (agentId && agentId !== existing.agentId) {
        if (existing.activeTurnId || existing.turnCount > 0 || existing.messages.length > 0) {
          throw new ValidationError('agent_preset', `session '${existing.id}' has already started; its agent preset is fixed`, agentId);
        }
        existing.agentId = agentId;
        existing.workspace = workspaceFor(this.workspaceRoot, agentId);
      }
      if (requestedCwd && !existingIsSubagent) existing.cwd = requestedCwd;
      if (options.model) { existing.model = options.model; existing.modelPinned = true; }
      applySystemPromptAddendum(existing, options.systemPromptAddendum);
      this.touchSession(key);
      return existing;
    }

    const cwd = resolve(options.cwd ?? this.currentProjectDirectory);
    const transcriptId = options.resumeSessionId ?? key;
    const shouldResume = options.resume ?? looksLikeSessionId(transcriptId);
    if (shouldResume && this.sessionsById.get(transcriptId)?.activeTurnId) {
      throw new ValidationError('session_id', 'is still running a turn under another connection; wait for it to finish before resuming it here', key);
    }
    if (shouldResume && isSubagentConversationActive(transcriptId)) {
      throw new ValidationError('session_id', 'is still owned by a running subagent; wait for it to finish before resuming its history', key);
    }
    const loadResult = shouldResume
      ? await this.transcriptStore.loadResult(transcriptId, { currentProjectDirectory: cwd, workspaceRoot: this.workspaceRoot })
      : ({ kind: 'missing' } as const);
    if (options.resume === true && loadResult.kind === 'missing') {
      throw new ValidationError('session_id', 'saved conversation is missing; use /resume to choose an existing conversation or /new to start one', key);
    }
    if (options.resume === true && loadResult.kind === 'corrupt') {
      throw new ValidationError('session_id', 'persisted transcript is corrupt or unreadable', key);
    }
    const transcript = loadResult.kind === 'loaded' ? loadResult.transcript : undefined;
    if (transcript && resolveProjectDirectory(transcriptProjectDirectory(transcript)) !== resolveProjectDirectory(cwd)) {
      const kind = transcriptIsSubagent(transcript) ? 'subagent history' : 'main session';
      throw new ValidationError('session_id', `belongs to a ${kind} from a different project`, key);
    }
    if (options.expectedSessionId !== undefined && transcript?.sessionId !== options.expectedSessionId) {
      throw new Error('Scheduled conversation is missing or its identity changed');
    }
    let effectiveTranscript = transcript;
    let session = effectiveTranscript
      ? sessionFromTranscript(effectiveTranscript, key, options.model ?? this.model(), this.workspaceRoot, stringValue(this.runtimeSettings.permission_mode))
      : freshSession(key, agentId ?? 'default', cwd, options.model ?? this.model(), this.workspaceRoot, options.model !== undefined);
    if (!effectiveTranscript && this.runtimeSettings.provider_profile && session.model === this.model()) {
      session.metadata.provider_profile = this.runtimeSettings.provider_profile;
      session.modelPinned = true;
    }
    if (effectiveTranscript) await warmMessageTokenStats(session.messages);
    const claimant = this.sessionIdClaims.get(session.id);
    if (claimant !== undefined && claimant !== key) {
      throw new ValidationError('session_id', 'is already being opened for another session key; retry once that open settles', key);
    }
    this.sessionIdClaims.set(session.id, key);
    const claimedId = session.id;
    try {
      const other = this.sessionsById.get(session.id);
      if (other && other.sessionKey !== key) {
        const otherKey = other.sessionKey;
        if (other.activeTurnId) {
          throw new ValidationError('session_id', 'is still running a turn under another connection; wait for it to finish before resuming it here', key);
        }
        await this.saveSession(other);
        if (other.activeTurnId) {
          throw new ValidationError('session_id', 'is still running a turn under another connection; wait for it to finish before resuming it here', key);
        }
        if (this.hasRunningSubagents(other.id)) {
          this.options.refreshSubagents?.(other);
          const migrated: DaemonSession = { ...other, sessionKey: key };
          this.sessions.delete(otherKey);
          this.sessionLastTouched.delete(otherKey);
          this.sessions.set(key, migrated);
          this.sessionsById.set(migrated.id, migrated);
          this.touchSession(key);
          return migrated;
        }
        this.evictSession(otherKey);
        const reloaded = await this.transcriptStore.load(transcriptId, { currentProjectDirectory: cwd, workspaceRoot: this.workspaceRoot });
        if (reloaded) {
          effectiveTranscript = reloaded;
          session = sessionFromTranscript(reloaded, key, options.model ?? this.model(), this.workspaceRoot);
        }
      }
      await this.awaitBackgroundOwnerCleanup(session.id);
      const releaseSubagentClaim = effectiveTranscript && transcriptIsSubagent(effectiveTranscript)
        ? claimDirectSubagentConversation(effectiveTranscript.sessionId) : undefined;
      applySystemPromptAddendum(session, options.systemPromptAddendum);
      if (effectiveTranscript) {
        const liveIds = this.options.liveSubagentIds?.();
        const saved = session.metadata.xerxes_subagent_snapshots_v1;
        if (liveIds && Array.isArray(saved)) {
          const live = new Set(liveIds);
          session.metadata.xerxes_subagent_snapshots_v1 = saved.map((value: unknown) => {
            if (!isRecord(value) || typeof value.id !== 'string' || typeof value.status !== 'string'
              || live.has(value.id) || !['running', 'pending', 'queued'].includes(value.status)) return value;
            return { ...value, status: 'interrupted', queue_size: 0, error: 'The previous worker is no longer owned by this daemon. Retry the agent to continue.' };
          });
        }
        disarmGoal(session.id);
      }
      this.sessions.set(key, session);
      this.sessionsById.set(session.id, session);
      this.touchSession(key);
      if (releaseSubagentClaim) this.directSubagentClaims.set(key, releaseSubagentClaim);
      if (this.maxLoadedSessions > 0 && this.sessions.size > this.maxLoadedSessions) {
        void this.evictIdleSessions().catch(() => undefined);
      }
      const hooks = this.options.hookRunnerForSession?.(session) ?? this.options.hookRunner;
      if (hooks?.hasHooks('on_session_start')) {
        hooks.startSession(session.id, { cwd: session.cwd, resumed: effectiveTranscript !== undefined });
      }
      return session;
    } finally {
      if (this.sessionIdClaims.get(claimedId) === key) this.sessionIdClaims.delete(claimedId);
    }
  }

  reload(overrides: JsonRpcPayload = {}): JsonRpcPayload {
    if (overrides.reflection !== undefined && overrides.reflection !== null && !['goals', 'all', 'off'].includes(String(overrides.reflection))) {
      throw new ValidationError('reflection', 'must be goals, all or off', overrides.reflection);
    }
    for (const [key, value] of Object.entries(overrides)) {
      if (value === undefined || value === '') continue;
      if (value === null) { delete this.runtimeSettings[key]; continue; }
      this.runtimeSettings[key] = value;
    }
    if (this.options.turnRunnerFactory) {
      this.turnRunner = this.options.turnRunnerFactory(this.runtimeSettings) ?? new EchoTurnRunner();
      if (this.swarmHooks) this.turnRunner.attachSwarmHooks?.(this.swarmHooks);
    }
    for (const [key, session] of this.sessions.entries()) {
      if (session.activeTurnId) { this.pendingDefaultSessions.add(key); continue; }
      this.applyDefaultSettings(session);
    }
    return this.status();
  }

  private applyDefaultSettings(session: DaemonSession): void {
    const model = this.model();
    const hasPinnedWork = Boolean(session.model) && (session.messages.length > 0 || session.turnCount > 0 || Boolean(stringValue(session.metadata.provider_profile)));
    const hasExternalAcp = isRecord(session.metadata.acp_binding)
      && stringValue(session.metadata.acp_binding.transport) !== 'native'
      && Boolean(stringValue(session.metadata.acp_binding.agent_id))
      && stringValue(session.metadata.acp_binding.agent_id) !== 'xerxes';
    if (!session.modelPinned && !hasPinnedWork && !hasExternalAcp) {
      const delta = contextDeltaFor(session.model, model, Date.now(), 'model');
      if (delta) appendContextDelta(session.metadata, delta);
      session.model = model;
    }
    if (!session.reasoningPinned && !Object.hasOwn(session.metadata, LOCAL_PROVIDER_BINDING)) {
      const effort = stringValue(this.runtimeSettings.reasoning_effort);
      if (effort) {
        const delta = contextDeltaFor(session.reasoningEffort, effort, Date.now(), 'reasoning');
        if (delta) appendContextDelta(session.metadata, delta);
        session.reasoningEffort = effort;
      }
    }
    if (!session.permissionPinned) {
      const permission = stringValue(this.runtimeSettings.permission_mode);
      if (permission) {
        const delta = contextDeltaFor(session.permissionMode, permission, Date.now(), 'permission');
        if (delta) appendContextDelta(session.metadata, delta);
        session.permissionMode = permission;
      }
    }
  }

  async selectSessionAgent(sessionKey: string, agentId: string): Promise<DaemonSession | undefined> {
    const session = this.sessions.get(sessionKey);
    if (!session) return undefined;
    if (session.activeTurnId || session.turnCount > 0 || session.messages.length > 0) {
      throw new ValidationError('agent_preset', `session '${session.id}' has already started; its agent preset is fixed`, agentId);
    }
    const chosen = agentId.trim();
    if (!chosen) return session;
    session.agentId = chosen;
    session.workspace = workspaceFor(this.workspaceRoot, chosen);
    session.lastActive = Date.now();
    return session;
  }

  private mutateSessionSetting(
    sessionKey: string,
    label: string,
    unchangedNoun: string,
    deltaKind: 'interaction-mode' | 'model' | 'reasoning' | 'permission' | null,
    previousValue: (s: DaemonSession) => string | undefined,
    nextValue: string,
    stage: (staged: DaemonSession) => void,
    commit: (session: DaemonSession) => void,
  ): Promise<DaemonSession | undefined> {
    const session = this.sessions.get(sessionKey);
    if (!session) return Promise.resolve(undefined);
    return this.serializeSessionWrite(session, async () => {
      if (this.sessions.get(sessionKey) !== session) {
        throw new Error(`The task changed before ${label} could be saved. Reopen the task and retry.`);
      }
      const changedAt = Date.now();
      const delta = deltaKind && contextDeltaFor(previousValue(session), nextValue, changedAt, deltaKind);
      const staged: DaemonSession = { ...session, metadata: { ...session.metadata }, lastActive: changedAt };
      stage(staged);
      if (delta) appendContextDelta(staged.metadata, delta);
      try { await this.writeSession(staged); }
      catch (cause) {
        throw new Error(`Could not save ${label}. The previous ${unchangedNoun} is unchanged. Check session storage permissions and free space, then retry.`, { cause });
      }
      commit(session);
      session.lastActive = Math.max(session.lastActive, changedAt);
      if (staged.transcriptGeneration !== undefined) session.transcriptGeneration = staged.transcriptGeneration;
      if (staged.persistedMessageCount !== undefined) session.persistedMessageCount = staged.persistedMessageCount;
      if (delta) appendContextDelta(session.metadata, delta);
      return session;
    });
  }

  async setSessionHarnessMode(sessionKey: string, mode: 'lean' | 'full'): Promise<DaemonSession | undefined> {
    if (mode !== 'lean' && mode !== 'full') throw new ValidationError('harness_mode', 'must be lean or full', mode);
    const apply = (session: DaemonSession) => { session.metadata.harness_mode = mode; };
    return this.mutateSessionSetting(sessionKey, 'harness mode', 'harness mode', null, () => undefined, mode, apply, apply);
  }

  async setSessionMode(sessionKey: string, mode: string, planMode?: boolean): Promise<DaemonSession | undefined> {
    const normalized = normalizeInteractionMode(mode, planMode ?? false);
    const nextPlan = planMode ?? normalized === 'plan';
    return this.mutateSessionSetting(
      sessionKey, 'mode', 'mode', 'interaction-mode', s => s.interactionMode, normalized,
      staged => { staged.interactionMode = normalized; staged.planMode = nextPlan; },
      session => { session.interactionMode = normalized; session.planMode = nextPlan; this.options.onSessionModeChange?.(session.id, normalized); },
    );
  }

  async setSessionModel(sessionKey: string, model: string, providerProfile?: string, localProviderProfile?: string): Promise<DaemonSession | undefined> {
    const session = this.sessions.get(sessionKey);
    if (!session) return undefined;
    const chosen = model.trim();
    if (!chosen) return session;
    return this.mutateSessionSetting(
      sessionKey, 'model', 'model', 'model', s => s.model, chosen,
      staged => {
        staged.model = chosen; staged.modelPinned = true;
        if (providerProfile !== undefined) staged.metadata.provider_profile = providerProfile;
        if (localProviderProfile !== undefined) staged.metadata.local_provider_profile = localProviderProfile;
      },
      s => {
        s.model = chosen; s.modelPinned = true;
        if (providerProfile !== undefined) s.metadata.provider_profile = providerProfile;
        if (localProviderProfile !== undefined) s.metadata.local_provider_profile = localProviderProfile;
      },
    );
  }

  async setSessionReasoning(sessionKey: string, effort: string): Promise<DaemonSession | undefined> {
    const session = this.sessions.get(sessionKey);
    if (!session) return undefined;
    const chosen = effort.trim();
    if (!chosen) return session;
    return this.mutateSessionSetting(
      sessionKey, 'reasoning', 'effort', 'reasoning', s => s.reasoningEffort, chosen,
      staged => { staged.reasoningEffort = chosen; staged.reasoningPinned = true; },
      s => { s.reasoningEffort = chosen; s.reasoningPinned = true; },
    );
  }

  async setSessionPermissionMode(sessionKey: string, mode: string): Promise<DaemonSession | undefined> {
    const session = this.sessions.get(sessionKey);
    if (!session) return undefined;
    const chosen = mode.trim();
    if (!chosen) return session;
    return this.mutateSessionSetting(
      sessionKey, 'permissions', 'policy', 'permission', s => s.permissionMode, chosen,
      staged => { staged.permissionMode = chosen; staged.permissionPinned = true; },
      s => { s.permissionMode = chosen; s.permissionPinned = true; },
    );
  }

  async setSessionUltra(sessionKey: string, enabled: boolean): Promise<DaemonSession | undefined> {
    const session = this.sessions.get(sessionKey);
    if (!session) return undefined;
    session.ultraMode = enabled;
    session.lastActive = Date.now();
    return session;
  }

  sessionStatus(sessionKey: string): DaemonSession | undefined {
    const session = this.sessions.get(sessionKey);
    if (session) { this.touchSession(sessionKey); this.options.refreshSubagents?.(session); }
    return session;
  }

  async releaseLsp(sessionKey: string, name: string): Promise<boolean> {
    const session = this.sessionStatus(sessionKey);
    if (!session || !this.options.releaseLsp) return false;
    await this.options.releaseLsp(session.cwd, name);
    return true;
  }
  async lspHealth(sessionKey: string): Promise<readonly LspServerHealth[] | undefined> {
    const session = this.sessionStatus(sessionKey);
    return session ? this.options.lspHealth?.(session.cwd) : undefined;
  }
  async completeCode(sessionKey: string, request: CodeCompletionRequest, signal?: AbortSignal): Promise<CodeCompletionResult | undefined> {
    const session = this.sessionStatus(sessionKey);
    return session && this.options.completeCode ? this.options.completeCode(session.cwd, request, signal) : undefined;
  }
  async formatCode(sessionKey: string, request: FormatRequest, signal?: AbortSignal): Promise<FormatResult | undefined> {
    const session = this.sessionStatus(sessionKey);
    return session && this.options.formatCode ? this.options.formatCode(session.cwd, request, signal) : undefined;
  }
  toolInventory(sessionKey: string): readonly RuntimeToolInventoryEntry[] | undefined {
    const session = this.sessionStatus(sessionKey);
    return session ? (this.inFlightTurnRunners.get(session.id) ?? this.turnRunner).toolInventory?.(session) : undefined;
  }
  async beforeCompact(session: DaemonSession, model: string, manual: boolean): Promise<void> {
    const hooks = this.options.hookRunnerForSession?.(session) ?? this.options.hookRunner;
    if (hooks?.hasHooks('on_compact')) await hooks.run('on_compact', { session_id: session.id, cwd: session.cwd, message_count: session.messages.length, model, trigger: manual ? 'manual' : 'context_limit' });
  }
  reloadHooks(): boolean {
    this.options.reloadHooks?.();
    return this.options.reloadHooks !== undefined;
  }
  inspectHooks(sessionKey: string): WorkspaceHookInspection | undefined {
    // Before the first chat is open, show what a chat in the current project would run.
    const session = this.sessionStatus(sessionKey) ?? freshSession(sessionKey, 'default', this.currentProjectDirectory, this.model(), this.workspaceRoot);
    const runner = this.options.hookRunnerForSession?.(session) ?? this.options.hookRunner;
    return runner ? inspectWorkspaceHooks(runner) : undefined;
  }

  async shutdown(): Promise<void> {
    this.shutdownPromise ??= Promise.allSettled([
      Promise.resolve().then(() => this.options.shutdown?.()),
      Promise.resolve().then(() => this.options.backgroundCommands?.disposeAll()),
    ]).then(results => {
      const failures = results.filter((r): r is PromiseRejectedResult => r.status === 'rejected').map(r => r.reason);
      if (failures.length === 1) throw failures[0];
      if (failures.length > 1) throw new AggregateError(failures, 'Daemon runtime shutdown cleanup failed');
    });
    try { await this.shutdownPromise; }
    finally { for (const release of this.directSubagentClaims.values()) release(); this.directSubagentClaims.clear(); }
  }

  steerTurn(sessionKey: string, content: string, images: readonly TurnImage[] = [], author?: SteerAuthor): boolean {
    const session = this.sessions.get(sessionKey);
    const cleaned = content.trim();
    if (!session || (!cleaned && !images.length)) return false;
    const steer: SteerInput = images.length || author
      ? { text: cleaned, images: imageUrlContentParts(images), ...(author ? { author } : {}) }
      : cleaned;
    if (this.abortControllers.has(sessionKey)) {
      const queue = this.steerQueues.get(sessionKey) ?? [];
      if (queue.length >= MAX_ACTIVE_TURN_STEERS) return false;
      queue.push(steer);
      this.steerQueues.set(sessionKey, queue);
      this.steerWakeController(sessionKey).abort(new Error('Steer received'));
      return true;
    }
    session.messages.push({ ...steerMessage('[steer from user]', steer)! });
    session.lastActive = Date.now();
    return true;
  }

  status(): JsonRpcPayload {
    const inventory = this.options.statusInventory?.() ?? {};
    const extras: JsonRpcPayload = {};
    for (const key of SAMPLING_KEYS) {
      const value = optionalFiniteNumber(this.runtimeSettings[key]);
      if (value !== undefined) extras[key] = value;
    }
    for (const key of BOOLEAN_STATUS_KEYS) {
      if (typeof this.runtimeSettings[key] === 'boolean') extras[key] = this.runtimeSettings[key];
    }
    const compactThreshold = optionalCompactionThreshold(this.runtimeSettings.auto_compact_threshold);
    if (compactThreshold !== undefined) extras.auto_compact_threshold = compactThreshold;
    return {
      ok: Boolean(this.model()),
      model: this.model(),
      base_url: stringValue(this.runtimeSettings.base_url),
      provider: stringValue(this.runtimeSettings.provider),
      permission_mode: stringValue(this.runtimeSettings.permission_mode) || DEFAULT_PERMISSION_MODE,
      ...extras,
      reflection: this.runtimeSettings.reflection === 'goals' || this.runtimeSettings.reflection === 'off' ? this.runtimeSettings.reflection : 'all',
      tools: inventoryCount(inventory.tools),
      skills: inventoryCount(inventory.skills),
      ...(inventory.activeSubagents === undefined ? {} : { active_subagents: inventoryCount(inventory.activeSubagents) }),
      reasoning_effort: stringValue(this.runtimeSettings.reasoning_effort),
      pid: process.pid,
      daemon_protocol: DAEMON_PROTOCOL_VERSION,
      daemon_build_id: this.options.buildId ?? BUN_DAEMON_BUILD_ID,
      channels: [],
      runtime: 'bun-typescript',
      session_count: this.sessions.size,
    };
  }

  /** Private, ephemeral turns: no transcript, agent address, turn queue, or permission upgrade. */
  async *runFactoryWorker(factory: FactoryWorkerControl, cwd: string, text: string, signal: AbortSignal, images: readonly TurnImage[]): AsyncGenerator<DaemonEvent> {
    const { owner } = factory, runner = this.turnRunner;
    if (runner instanceof EchoTurnRunner) throw new Error('Choose a configured Xerxes model before using Darius Immortals.');
    if (this.sessions.get(owner.sessionKey) !== owner || owner.activeTurnId) throw new Error('The build thread is no longer available.');
    const worker = freshSession(`factory:${crypto.randomUUID()}`, owner.agentId, cwd, owner.model, this.workspaceRoot, true);
    worker.activeTurnId = crypto.randomUUID();
    worker.interactionMode = owner.interactionMode;
    if (owner.permissionMode) worker.permissionMode = owner.permissionMode;
    if (owner.reasoningEffort) worker.reasoningEffort = owner.reasoningEffort;
    try {
      yield* runner.run(worker, text, signal, { factory, images, origin: 'agent', suppressWorkflowCapture: true });
    } finally {
      owner.totalApiCalls = (owner.totalApiCalls ?? 0) + (worker.totalApiCalls ?? 0);
      owner.totalInputTokens += worker.totalInputTokens;
      owner.totalOutputTokens += worker.totalOutputTokens;
      if (worker.usageComplete === false) owner.usageComplete = false;
      if (worker.apiCallsComplete === false) owner.apiCallsComplete = false;
      runner.dropSession?.(worker.id);
    }
  }

  async submitTurn(sessionKey: string, text: string, emit: (event: DaemonEvent) => void, options: SubmitTurnOptions = {}): Promise<void> {
    options.signal?.throwIfAborted();
    if (this.sessions.get(sessionKey)?.extra.factory_v1) throw new Error('Use the build conversation or open a new Harness thread.');
    if (options.origin !== undefined && !['human', 'schedule', 'monitor', 'agent'].includes(options.origin)) throw new Error('Invalid turn origin');
    if (options.origin && options.origin !== 'human' && options.goalRound !== undefined) throw new Error('Background turn cannot claim goal-round authority');
    if (this.abortControllers.has(sessionKey)) throw new Error('A turn is already active for this session');
    const pending = this.submitTurnOwned(sessionKey, text, emit, options);
    const controller = this.abortControllers.get(sessionKey);
    const cancel = (): void => { if (controller && this.abortControllers.get(sessionKey) === controller) this.cancelTurn(sessionKey); };
    options.signal?.addEventListener('abort', cancel, { once: true });
    if (options.signal?.aborted) cancel();
    try { await pending; } finally { options.signal?.removeEventListener('abort', cancel); }
  }

  private async submitTurnOwned(sessionKey: string, text: string, emit: (event: DaemonEvent) => void, options: SubmitTurnOptions): Promise<void> {
    if (this.abortControllers.has(sessionKey)) throw new Error('A turn is already active for this session');
    const controller = new AbortController();
    this.abortControllers.set(sessionKey, controller);
    let session: DaemonSession;
    try { session = await this.openSession(sessionKey); }
    catch (error) {
      if (this.abortControllers.get(sessionKey) === controller) this.abortControllers.delete(sessionKey);
      throw error;
    }
    if (controller.signal.aborted) {
      session.status = 'idle'; session.cancelRequested = true; session.lastActive = Date.now();
      if (this.abortControllers.get(sessionKey) === controller) this.abortControllers.delete(sessionKey);
      emit({ type: 'turn_end', payload: { cancelled: true, unstarted: true, session_id: session.id } });
      return;
    }
    session.status = 'working';
    session.cancelRequested = false;
    session.activeTurnId = newSessionId();
    session.lastActive = Date.now();
    if (session.model) session.modelPinned = true;
    if (!session.metadata.provider_profile && typeof this.runtimeSettings.provider_profile === 'string' && this.runtimeSettings.provider_profile.trim() && session.model === this.model()) {
      session.metadata.provider_profile = this.runtimeSettings.provider_profile.trim();
    }
    this.touchSession(sessionKey);
    const turnRunner = this.turnRunner;
    const runnerManagesState = turnRunner.managesSessionState === true;
    const assistantParts: string[] = [];
    const thinkingParts: string[] = [];
    let outcomeReason: TurnOutcomeReason | undefined;
    const turnCountBefore = session.turnCount;
    const displayText = options.displayText?.trim() || text;
    session.inflightUser = displayText;
    session.inflightAssistant = '';
    session.inflightStartedAt = Date.now();
    delete session.inflightSteers; delete session.inflightThinking; delete session.inflightTools; delete session.inflightTodoResult;

    const emitSessionEvent = (event: DaemonEvent): void => {
      if (event.type === 'status_update') outcomeReason = turnOutcomeReason(event.payload.stop_reason) ?? outcomeReason;
      recordInflightTrail(session, event);
      emit({ ...event, payload: { ...event.payload, session_id: session.id } });
    };
    const processed = await (await import('./atMentions.js')).processAtMentions(text, session.cwd);
    if (controller.signal.aborted) {
      session.status = 'idle'; session.activeTurnId = ''; session.lastActive = Date.now();
      emitSessionEvent({ type: 'turn_end', payload: { cancelled: true } });
      if (this.abortControllers.get(sessionKey) === controller) this.abortControllers.delete(sessionKey);
      return;
    }
    const providerText = processed.enhancedMessage;
    const images = options.images ?? [];
    const providerContent = images.length > 0 ? [{ type: 'text' as const, text: providerText }, ...imageUrlContentParts(images)] : providerText;
    if (!runnerManagesState) {
      session.messages.push({
        role: 'user', content: providerContent,
        ...(displayText === providerText && !images.length ? {} : { text: displayText }),
        ...(options.origin === 'agent' ? { origin: 'agent' } : {}),
        ...(options.actor ? { xerxes_actor: options.actor } : {}),
      });
      session.turnCount += 1;
      const index = session.messages.length - 1;
      const message = session.messages[index];
      if (message) this.messageJournal(session.id, session.cwd)(message, index);
    }
    const eventImages = options.images?.length ? imageUrlContentParts(options.images).map(part => part.image_url.url) : undefined;
    const inlineEventImages = eventImages && eventImages.reduce((sum, url) => sum + Buffer.byteLength(url, 'utf8'), 0) <= 180 * 1024 ? eventImages : undefined;
    emitSessionEvent({
      type: 'turn_begin',
      payload: {
        turn_id: session.activeTurnId, text: displayText,
        ...(options.images?.length ? { image_count: options.images.length } : {}),
        ...(inlineEventImages ? { images: inlineEventImages } : {}),
        ...(options.goalRound !== undefined ? { origin: 'goal', goal_round: options.goalRound }
          : options.origin && options.origin !== 'human' ? { origin: options.origin } : {}),
        ...(options.actor ? { author: authorSummary(options.actor) } : {}),
        ...(processed.mentionedFiles.length ? { mentioned_files: processed.mentionedFiles } : {}),
      },
    });
    const localOwnerTurn = options.nativeSocketTurn === true && options.userAuthored === true && !options.actor && !options.origin && !options.localSuperagentDelegated
      && options.goalRound === undefined;
    const releaseInteractions = this.options.interactions?.bind(session.id, emitSessionEvent, localOwnerTurn);
    const afterTurn: Array<() => void> = [];
    this.inFlightTurnRunners.set(session.id, turnRunner);
    try {
      for await (const event of turnRunner.run(session, providerText, controller.signal, {
        ...(localOwnerTurn ? { localOwnerTurn: true } : {}),
        ...(options.workflowEvidence ? { workflowEvidence: options.workflowEvidence } : {}),
        ...(options.suppressWorkflowCapture ? { suppressWorkflowCapture: true } : {}),
        ...(options.personalization && options.userAuthored === true && !options.actor && !options.origin && !options.localSuperagentDelegated
          && options.goalRound === undefined && options.personalization.context.sessionId === session.id
          ? { personalization: options.personalization } : {}),
        drainSteer: boundary => {
          const live = this.drainSteers(sessionKey);
          const queued = boundary === 'final' ? [] : options.pullQueuedSteers?.() ?? [];
          const drained = queued.length ? [...live, ...queued] : live;
          if (drained.length) {
            const appliedTexts = drained.map(steerText);
            const recorded = appliedTexts.map(e => e.trim()).filter(Boolean).map(e => ({ text: e }));
            if (recorded.length > 0) session.inflightSteers = [...(session.inflightSteers ?? []), ...recorded];
            const attachments = steerAttachments(drained);
            emitSessionEvent({ type: 'steer_applied', payload: { contents: appliedTexts, count: drained.length, ...(attachments.length ? { attachments } : {}) } });
          }
          return drained;
        },
        steerWake: () => this.steerWakeController(sessionKey).signal,
        displayText,
        afterTurn: start => { afterTurn.push(start); },
        journal: this.messageJournal(session.id, session.cwd),
        ...(images.length ? { images } : {}),
        ...(options.goalRound === undefined ? {} : { goalRound: options.goalRound }),
        ...(options.origin === undefined ? {} : { origin: options.origin }),
        ...(options.actor === undefined ? {} : { actor: options.actor }),
      })) {
        emitSessionEvent(event);
        if (!runnerManagesState) updateFallbackSession(session, event, assistantParts, thinkingParts);
      }
    } catch (error) {
      outcomeReason = controller.signal.aborted ? 'aborted' : 'turn_failed';
      emitSessionEvent({ type: 'notification', payload: { level: 'error', message: errorMessage(error) } });
    } finally {
      if (this.inFlightTurnRunners.get(session.id) === turnRunner) this.inFlightTurnRunners.delete(session.id);
      if (!runnerManagesState && assistantParts.length) {
        session.messages.push({ role: 'assistant', content: assistantParts.join(''), ...(thinkingParts.length ? { thinking: thinkingParts.join('') } : {}) });
      }
      outcomeReason ??= controller.signal.aborted ? 'aborted' : undefined;
      let lastMessage = session.messages.findLast(m => readTurnOutcome(m.turn_outcome)?.turn_id === session.activeTurnId) ?? session.messages.at(-1);
      if (runnerManagesState && outcomeReason && session.turnCount === turnCountBefore) {
        lastMessage = { role: 'user', content: providerContent, ...(displayText === providerText ? {} : { text: displayText }),
          ...(options.origin === 'agent' ? { origin: 'agent' } : {}), ...(options.actor ? { xerxes_actor: options.actor } : {}) };
        session.messages.push(lastMessage);
        if (session.turnCount === turnCountBefore) session.turnCount++;
      }
      if (lastMessage && outcomeReason) lastMessage.turn_outcome = { version: 1, reason: outcomeReason, turn_id: session.activeTurnId };
      const outcome = outcomeReason;
      session.status = 'idle'; session.activeTurnId = ''; session.lastActive = Date.now();
      const withRecords = applyInteractionRecords(session.messages, session.metadata);
      if (withRecords !== session.messages) session.messages = [...withRecords];
      const pendingSteers = this.drainSteers(sessionKey);
      for (const steer of pendingSteers) {
        const saved = steerMessage('[steer from user saved for next turn]', steer);
        if (saved) session.messages.push({ ...saved });
      }
      if (pendingSteers.length) {
        emitSessionEvent({ type: 'notification', payload: { level: 'info', message: `Saved ${pendingSteers.length} steer${pendingSteers.length === 1 ? '' : 's'} for the next turn.` } });
      }
      if (outcome === 'aborted') {
        let running = 0;
        try { running = this.options.runningSubagents?.(session.id) ?? 0; }
        catch (error) { console.error(`Counting delegated agents of session '${session.id}' failed: ${errorMessage(error)}`); }
        if (running > 0) {
          emitSessionEvent({ type: 'notification', payload: { level: 'info', message: `Stopped the turn. ${running} agent${running === 1 ? ' is' : 's are'} still running.`, running_agents: running } });
        }
      }
      session.metadata.last_message_at = new Date(session.lastActive).toISOString();
      try { await this.saveSession(session); }
      catch (error) { emitSessionEvent({ type: 'notification', payload: { level: 'error', message: `Could not save session: ${errorMessage(error)}` } }); }
      emitSessionEvent({ type: 'turn_end', payload: { cancelled: outcome ? outcome === 'aborted' : controller.signal.aborted, ...(outcome ? { stop_reason: outcome } : {}) } });
      if (this.pendingDefaultSessions.delete(sessionKey)) this.applyDefaultSettings(session);
      delete session.inflightUser; delete session.inflightSteers; delete session.inflightAssistant;
      delete session.inflightStartedAt; delete session.inflightThinking; delete session.inflightTools; delete session.inflightTodoResult;
      let lateSteers: readonly SteerInput[] = [];
      if (this.abortControllers.get(sessionKey) === controller) {
        this.abortControllers.delete(sessionKey);
        lateSteers = this.drainSteers(sessionKey);
        for (const steer of lateSteers) {
          const saved = steerMessage('[steer from user saved for next turn]', steer);
          if (saved) session.messages.push({ ...saved });
        }
      }
      releaseInteractions?.();
      if (lateSteers.length) {
        emitSessionEvent({ type: 'notification', payload: { level: 'info', message: `Saved ${lateSteers.length} steer${lateSteers.length === 1 ? '' : 's'} for the next turn.` } });
        try { await this.saveSession(session); }
        catch (error) { emitSessionEvent({ type: 'notification', payload: { level: 'error', message: `Could not save session: ${errorMessage(error)}` } }); }
      }
      for (const start of afterTurn) {
        try { start(); } catch (error) { console.error('Post-turn work failed:', errorMessage(error)); }
      }
    }
  }

  hasPendingSteer(sessionKey: string): boolean { return (this.steerQueues.get(sessionKey)?.length ?? 0) > 0; }
  discardPendingSteers(sessionKey: string): number {
    const queued = this.steerQueues.get(sessionKey);
    if (!queued?.length) return 0;
    this.steerQueues.delete(sessionKey);
    if (this.steerWakes.get(sessionKey)?.signal.aborted) this.steerWakes.delete(sessionKey);
    return queued.length;
  }
  private drainSteers(sessionKey: string): readonly SteerInput[] {
    const queued = this.steerQueues.get(sessionKey) ?? [];
    this.steerQueues.delete(sessionKey);
    if (this.steerWakes.get(sessionKey)?.signal.aborted) this.steerWakes.delete(sessionKey);
    return queued;
  }
  private steerWakeController(sessionKey: string): AbortController {
    let wake = this.steerWakes.get(sessionKey);
    if (!wake) { wake = new AbortController(); this.steerWakes.set(sessionKey, wake); }
    return wake;
  }
  private model(): string { return stringValue(this.runtimeSettings.model) || this.options.model || ''; }

  private serializeSessionWrite<T>(session: DaemonSession, operation: () => Promise<T>): Promise<T> {
    const previous = this.sessionWrites.get(session) ?? Promise.resolve();
    const pending = previous.catch(() => {}).then(operation);
    this.sessionWrites.set(session, pending);
    const settled = () => { if (this.sessionWrites.get(session) === pending) this.sessionWrites.delete(session); };
    void pending.then(settled, settled);
    return pending;
  }

  private saveSession(session: DaemonSession, mode: 'append' | 'rewrite' = 'append'): Promise<void> {
    return this.serializeSessionWrite(session, () => this.writeSession(session, mode));
  }

  private async writeSession(session: DaemonSession, mode: 'append' | 'rewrite' = 'append'): Promise<void> {
    if (!session.activeTurnId && !transcriptHasHistory({ messages: session.messages, turnCount: session.turnCount, metadata: session.metadata })) return;
    const metadata = { ...session.metadata };
    const forkedFrom = typeof metadata.forked_from === 'string' ? metadata.forked_from : undefined;
    const rawWake = metadata[GOAL_WAKE_KEY];
    if (forkedFrom && metadata.parent_session_id === forkedFrom && isRecord(rawWake) && rawWake.sessionId === forkedFrom) {
      delete metadata.goal_wake;
      session.metadata = metadata;
    }
    readGoalWake(metadata, session.id);
    const latestTodos = session.inflightTodoResult !== undefined
      ? parseTodoList(session.inflightTodoResult) : latestTodosFromExecutions(session.toolExecutions);
    if (latestTodos !== undefined) {
      if (latestTodos.length > 0) { metadata.xerxes_todos_v1 = latestTodos; session.metadata.xerxes_todos_v1 = latestTodos; }
      else { delete metadata.xerxes_todos_v1; delete session.metadata.xerxes_todos_v1; }
    }
    const persistedMetadata: Record<string, unknown> = {
      ...metadata, model: session.model,
      [FILE_READS_METADATA_KEY]: fileReadsForMetadata(session.id),
      ...(session.reasoningEffort ? { reasoning_effort: session.reasoningEffort } : {}),
      ...(session.permissionMode ? { permission_mode: session.permissionMode } : {}),
    };
    const fingerprint = computeSessionSaveFingerprint(session, persistedMetadata);
    if (mode === 'append' && !session.activeTurnId && (session.transcriptGeneration ?? 0) > 0
      && fingerprintsEqual(this.savedSessionFingerprints.get(session), fingerprint)) return;
    // The save yields while it serializes, so it works on the messages as they are now.
    const messages = session.messages.slice();
    await this.transcriptStore.save({
      agentId: session.agentId,
      ...(session.apiCallsComplete === undefined ? {} : { apiCallsComplete: session.apiCallsComplete }),
      cwd: session.cwd, extra: session.extra, format: 'bun-v2',
      generation: session.transcriptGeneration ?? 0, interactionMode: session.interactionMode,
      key: session.sessionKey, messages, metadata: persistedMetadata,
      pendingResumeReplays: [], planMode: session.planMode, schemaVersion: undefined,
      sessionId: session.id, thinkingContent: session.thinkingContent, toolExecutions: session.toolExecutions,
      ...(session.totalApiCalls === undefined ? {} : { totalApiCalls: session.totalApiCalls }),
      totalInputTokens: session.totalInputTokens, totalOutputTokens: session.totalOutputTokens,
      turnCount: session.turnCount,
      ...(session.usageComplete === undefined ? {} : { usageComplete: session.usageComplete }),
      updatedAt: new Date().toISOString(), workspace: session.workspace,
    }, {
      mode, coversEventLog: !session.activeTurnId,
      expectedGeneration: session.transcriptGeneration ?? 0,
      expectedMessageCount: session.persistedMessageCount ?? 0,
      onSavedGeneration: generation => { session.transcriptGeneration = generation; session.persistedMessageCount = messages.length; },
    });
    if (!session.activeTurnId && (session.transcriptGeneration ?? 0) > 0) {
      this.savedSessionFingerprints.set(session, { ...fingerprint, generation: session.transcriptGeneration ?? 0 });
    } else {
      this.savedSessionFingerprints.delete(session);
    }
  }
}

interface SessionSaveFingerprint {
  readonly generation: number; readonly messagesRef: unknown; readonly messagesLen: number;
  readonly firstMsgRef: unknown; readonly lastMsgRef: unknown; readonly lastMsgJson: string;
  readonly toolExecutionsRef: unknown; readonly toolExecutionsLen: number;
  readonly lastToolExecRef: unknown; readonly lastToolExecJson: string;
  readonly thinkingRef: unknown; readonly thinkingLen: number; readonly lastThinking: unknown;
  readonly metadataJson: string; readonly extraJson: string; readonly scalarsJson: string;
}

function computeSessionSaveFingerprint(session: DaemonSession, persistedMetadata: Record<string, unknown>): SessionSaveFingerprint {
  const mLen = session.messages.length, lastMsg = mLen > 0 ? session.messages[mLen - 1] : undefined;
  const tLen = session.toolExecutions.length, lastToolExec = tLen > 0 ? session.toolExecutions[tLen - 1] : undefined;
  const thLen = session.thinkingContent.length;
  return {
    generation: session.transcriptGeneration ?? 0,
    messagesRef: session.messages, messagesLen: mLen, firstMsgRef: mLen > 0 ? session.messages[0] : undefined,
    lastMsgRef: lastMsg, lastMsgJson: lastMsg === undefined ? '' : JSON.stringify(lastMsg),
    toolExecutionsRef: session.toolExecutions, toolExecutionsLen: tLen,
    lastToolExecRef: lastToolExec, lastToolExecJson: lastToolExec === undefined ? '' : JSON.stringify(lastToolExec),
    thinkingRef: session.thinkingContent, thinkingLen: thLen, lastThinking: thLen > 0 ? session.thinkingContent[thLen - 1] : undefined,
    metadataJson: JSON.stringify(persistedMetadata), extraJson: JSON.stringify(session.extra),
    scalarsJson: JSON.stringify([
      session.id, session.sessionKey, session.agentId, session.cwd, session.workspace,
      session.interactionMode, session.planMode, session.turnCount, session.totalInputTokens,
      session.totalOutputTokens, session.totalApiCalls ?? null, session.apiCallsComplete ?? null, session.usageComplete ?? null,
    ]),
  };
}

function fingerprintsEqual(left: SessionSaveFingerprint | undefined, right: SessionSaveFingerprint): boolean {
  return left !== undefined && left.generation === right.generation
    && left.messagesRef === right.messagesRef && left.messagesLen === right.messagesLen
    && left.firstMsgRef === right.firstMsgRef && left.lastMsgRef === right.lastMsgRef && left.lastMsgJson === right.lastMsgJson
    && left.toolExecutionsRef === right.toolExecutionsRef && left.toolExecutionsLen === right.toolExecutionsLen
    && left.lastToolExecRef === right.lastToolExecRef && left.lastToolExecJson === right.lastToolExecJson
    && left.thinkingRef === right.thinkingRef && left.thinkingLen === right.thinkingLen && left.lastThinking === right.lastThinking
    && left.metadataJson === right.metadataJson && left.extraJson === right.extraJson && left.scalarsJson === right.scalarsJson;
}

class EchoTurnRunner implements TurnRunner {
  async *run(_session: DaemonSession, text: string, _signal: AbortSignal): AsyncGenerator<DaemonEvent> {
    yield { type: 'text_part', payload: { text: `Bun daemon foundation received: ${text}` } };
  }
}

function freshSession(sessionKey: string, agentId: string, cwd: string, model: string, workspaceRoot: string, modelPinned = false): DaemonSession {
  return {
    id: looksLikeSessionId(sessionKey) ? sessionKey : newSessionId(), sessionKey, agentId, apiCallsComplete: true,
    workspace: workspaceFor(workspaceRoot, agentId), cwd, extra: {}, interactionMode: 'code', lastActive: Date.now(),
    messages: [], metadata: {}, transcriptGeneration: 0, persistedMessageCount: 0, model, modelPinned, planMode: false,
    status: 'idle', thinkingContent: [], toolExecutions: [], totalApiCalls: 0, totalInputTokens: 0, totalOutputTokens: 0,
    turnCount: 0, usageComplete: true, activeTurnId: '', cancelRequested: false,
  };
}

function applySystemPromptAddendum(session: DaemonSession, addendum: string | undefined): void {
  if (addendum === undefined) return;
  const text = addendum.trim();
  if (text) session.systemPromptAddendum = text; else delete session.systemPromptAddendum;
}

const permissionStrictness = (mode: string): number => mode === 'accept-all' ? 0 : mode === 'auto' ? 1 : 2;
const resumedPermissionMode = (stored: string, current: string): string | undefined =>
  stored && permissionStrictness(stored) >= permissionStrictness(current) ? stored : undefined;

function sessionFromTranscript(transcript: DaemonTranscript, sessionKey: string, model: string, workspaceRoot: string, currentPermissionMode = ''): DaemonSession {
  const interactionMode = normalizeInteractionMode(transcript.interactionMode, transcript.planMode);
  const resumedPermission = resumedPermissionMode(stringValue(transcript.metadata.permission_mode), currentPermissionMode);
  const reasoning = stringValue(transcript.metadata.reasoning_effort);
  const session: DaemonSession = {
    id: transcript.sessionId, sessionKey, agentId: transcript.agentId,
    ...(transcript.apiCallsComplete === undefined ? {} : { apiCallsComplete: transcript.apiCallsComplete }),
    workspace: workspaceFor(workspaceRoot, transcript.agentId), cwd: transcript.cwd, extra: { ...transcript.extra },
    interactionMode,
    lastActive: timestampMillis(nonemptyMetadataString(transcript.metadata, 'last_message_at') ?? transcript.updatedAt) || Date.now(),
    messages: transcript.messages.map(m => ({ ...m, role: stringValue(m.role) })),
    metadata: { ...transcript.metadata },
    transcriptGeneration: transcript.generation ?? 0, persistedMessageCount: transcript.messages.length,
    model: stringValue(transcript.metadata.model) || model,
    modelPinned: Boolean(stringValue(transcript.metadata.model) || stringValue(transcript.metadata.provider_profile) || transcript.messages.length > 0),
    ...(reasoning ? { reasoningEffort: reasoning, reasoningPinned: true } : {}),
    ...(resumedPermission ? { permissionMode: resumedPermission, permissionPinned: true } : {}),
    planMode: interactionMode === 'plan', status: 'idle',
    thinkingContent: [...transcript.thinkingContent], toolExecutions: [...transcript.toolExecutions],
    ...(transcript.totalApiCalls === undefined ? {} : { totalApiCalls: transcript.totalApiCalls }),
    totalInputTokens: transcript.totalInputTokens, totalOutputTokens: transcript.totalOutputTokens,
    turnCount: transcript.turnCount,
    ...(transcript.usageComplete === undefined ? {} : { usageComplete: transcript.usageComplete }),
    activeTurnId: '', cancelRequested: false,
  };
  hydrateFileReadsFromMetadata(transcript.sessionId, transcript.metadata);
  return session;
}

interface SavedSessionSource {
  readonly agentId: string; readonly cwd: string; readonly key: string; readonly messageCount: number;
  readonly messages?: readonly RawMessage[]; readonly metadata: Readonly<Record<string, unknown>>;
  readonly path: string; readonly sessionId: string; readonly turnCount: number; readonly updatedAt: string;
}

function unreadableSavedSession(entry: DaemonTranscriptEntry): SavedDaemonSession {
  return {
    id: entry.sessionId, key: entry.sessionId, cwd: '', kind: 'main', resumable: false,
    title: `(unreadable transcript ${entry.sessionId})`, agentId: 'default', status: 'unreadable',
    updatedAt: new Date(entry.modifiedAtMillis).toISOString(), turnCount: 0, messageCount: 0, path: entry.path,
  };
}

function displayTitleLocal(raw: string): string {
  const firstLine = raw.split('\n').map(line => line.trim()).find(Boolean) ?? '';
  if (!firstLine) return '';
  return firstLine.length > TITLE_MAX_CHARS ? `${firstLine.slice(0, TITLE_MAX_CHARS - 1)}…` : firstLine;
}

function savedSessionSummary(transcript: SavedSessionSource): SavedDaemonSession {
  const metadata = transcript.metadata;
  const lastMessageAt = nonemptyMetadataString(metadata, 'last_message_at');
  const parentSessionId = nonemptyMetadataString(metadata, 'parent_session_id');
  const subagentId = nonemptyMetadataString(metadata, 'subagent_id');
  const kind = nonemptyMetadataString(metadata, 'session_kind')?.toLowerCase() === 'subagent' || subagentId !== undefined ? 'subagent' : 'main';
  const resolvedRootSessionId = nonemptyMetadataString(metadata, 'root_session_id') ?? parentSessionId;
  const model = nonemptyMetadataString(metadata, 'model');
  const rawAcp = isRecord(metadata.acp_binding) ? metadata.acp_binding : undefined;
  const rawAcpTransport = rawAcp ? stringValue(rawAcp.transport).toLowerCase() : '';
  const rawAcpAgentId = rawAcp ? stringValue(rawAcp.agent_id) : '';
  const rawAcpProvider = rawAcp ? stringValue(rawAcp.provider) : '';
  const isExternalAcp = Boolean(rawAcpAgentId || rawAcpProvider) && rawAcpTransport !== 'native' && rawAcpAgentId.toLowerCase() !== 'xerxes';
  const acpProvider = isExternalAcp ? (rawAcpProvider || rawAcpAgentId) : undefined;
  const acpAgentId = isExternalAcp && rawAcpAgentId ? rawAcpAgentId : undefined;
  const acpExternalSessionId = isExternalAcp && rawAcp ? stringValue(rawAcp.external_session_id) || undefined : undefined;
  const persistedStatus = nonemptyMetadataString(metadata, 'status');
  const activeChild = kind === 'subagent' && isSubagentConversationActive(transcript.sessionId);
  const status = persistedStatus === 'running' && !activeChild ? 'interrupted' : persistedStatus;
  return {
    id: transcript.sessionId, key: transcript.key, cwd: transcriptProjectDirectory(transcript), kind,
    resumable: !activeChild, title: displayTitleLocal(stringValue(metadata.title)), agentId: transcript.agentId,
    ...(model ? { model } : {}), ...(acpProvider ? { acpProvider } : {}), ...(acpAgentId ? { acpAgentId } : {}),
    ...(acpExternalSessionId ? { acpExternalSessionId } : {}), ...(parentSessionId ? { parentSessionId } : {}),
    ...(resolvedRootSessionId ? { rootSessionId: resolvedRootSessionId } : {}),
    ...(status ? { status } : {}), ...(subagentId ? { subagentId } : {}),
    updatedAt: lastMessageAt ?? transcript.updatedAt, turnCount: transcript.turnCount,
    messageCount: transcript.messageCount, path: transcript.path,
  };
}

const transcriptIsSubagent = (t: DaemonTranscript): boolean => metadataIsSubagent(t.metadata);
const sourceProjectDirectory = (metadata: Readonly<Record<string, unknown>>, cwd: string): string => resolve(nonemptyMetadataString(metadata, 'project_root') ?? cwd);
const transcriptProjectDirectory = (t: { readonly metadata: Readonly<Record<string, unknown>>; readonly cwd: string }): string => sourceProjectDirectory(t.metadata, t.cwd);
const sessionProjectDirectory = (s: DaemonSession): string => sourceProjectDirectory(s.metadata, s.cwd);
const timestampMillis = (value: string): number => { const p = Date.parse(value); return Number.isFinite(p) ? p : 0; };
const metadataIsSubagent = (metadata: Readonly<Record<string, unknown>>): boolean =>
  nonemptyMetadataString(metadata, 'session_kind')?.toLowerCase() === 'subagent' || nonemptyMetadataString(metadata, 'subagent_id') !== undefined;
const nonemptyMetadataString = (metadata: Readonly<Record<string, unknown>>, key: string): string | undefined => {
  const v = metadata[key]; return typeof v === 'string' && v.trim() ? v.trim() : undefined;
};
const limitSavedSessions = (sessions: readonly SavedDaemonSession[], limit: number): SavedDaemonSession[] => limit > 0 ? sessions.slice(0, limit) : [...sessions];

function selectSavedSessionSummaries(summaries: readonly SavedDaemonSession[], limit: number, options: SavedSessionListOptions): SavedDaemonSession[] {
  const kind = options.kind ?? (options.includeSubagents === true ? 'all' : 'main');
  if (kind === 'main' || kind === 'subagent') return limitSavedSessions(summaries.filter(s => s.kind === kind), limit);
  if (limit <= 0) return [...summaries];
  const selectedRoots = limitSavedSessions(summaries.filter(s => s.kind === 'main'), limit);
  if (!selectedRoots.length) return limitSavedSessions(summaries.filter(s => s.kind === 'subagent'), limit);
  const selectedRootIds = new Set(selectedRoots.map(s => s.id));
  const selectedIds = new Set(selectedRootIds);
  for (const s of summaries) {
    if (s.kind === 'subagent' && ((s.rootSessionId !== undefined && selectedRootIds.has(s.rootSessionId)) || (s.parentSessionId !== undefined && selectedRootIds.has(s.parentSessionId)))) {
      selectedIds.add(s.id);
    }
  }
  return summaries.filter(s => selectedIds.has(s.id));
}

const INFLIGHT_THINKING_TAIL_CHARS = 8000;
const INFLIGHT_ARGUMENTS_PREVIEW_CHARS = 200;
const INFLIGHT_ERROR_PREVIEW_CHARS = 160;
const INFLIGHT_TOOL_LIMIT = 100;
const INFLIGHT_CONTEXT_KEYS = ['toolSummary', 'file_path', 'path', 'Path', 'task_id', 'TaskId', 'query', 'Query', 'pattern', 'Pattern', 'Action', 'action', 'Prompt', 'prompt'] as const;

function inflightPreviewText(value: unknown, limit: number): string {
  const compact = (typeof value === 'string' ? value : '').replace(/\s+/g, ' ').trim();
  return compact.length > limit ? `${compact.slice(0, limit - 1)}…` : compact;
}

export function inflightToolContext(name: string, value: unknown): string {
  let parsed: unknown;
  if (typeof value === 'string') { try { parsed = JSON.parse(value); } catch { return ''; } }
  else if (isRecord(value)) parsed = value;
  else return '';
  if (!isRecord(parsed)) return '';
  if (name.replace(/[^a-z0-9]+/gi, '').toLowerCase() !== 'spawnagents') {
    const command = parsed.cmd ?? parsed.command ?? parsed.CommandLine;
    if (typeof command === 'string' || Array.isArray(command)) {
      const argv = Array.isArray(command) ? command.filter(i => typeof i === 'string') : [command];
      const args = parsed.args ?? parsed.arguments;
      return inflightPreviewText([...argv, ...(Array.isArray(args) ? args.filter(i => typeof i === 'string') : [])].join(' '), 200);
    }
    const cronExpr = stringValue(parsed.CronExpression) || stringValue(parsed.cron_expression);
    const durSec = optionalFiniteNumber(parsed.DurationSeconds) ?? optionalFiniteNumber(parsed.duration_seconds) ?? null;
    const prompt = stringValue(parsed.Prompt) || stringValue(parsed.prompt);
    if (cronExpr || durSec !== null) {
      const timing = cronExpr || `in ${durSec}s`;
      return inflightPreviewText(prompt ? `${timing} · ${prompt}` : timing, 200);
    }
    const actionVal = stringValue(parsed.Action) || stringValue(parsed.action);
    const taskIdVal = stringValue(parsed.TaskId) || stringValue(parsed.task_id);
    if (actionVal && taskIdVal) return inflightPreviewText(`${actionVal} · ${taskIdVal}`, 200);
    for (const key of INFLIGHT_CONTEXT_KEYS) {
      if (typeof parsed[key] === 'string' && parsed[key].trim()) return inflightPreviewText(parsed[key], 200);
    }
    return '';
  }
  if (!Array.isArray(parsed.agents) || parsed.agents.length === 0) return '';
  const names: string[] = [];
  for (const entry of parsed.agents) {
    if (!isRecord(entry)) continue;
    const preview = inflightPreviewText(stringValue(entry.name) || stringValue(entry.agent_name) || stringValue(entry.title) || stringValue(entry.id), 64);
    if (preview) names.push(preview);
  }
  const count = parsed.agents.length, shown = names.slice(0, 8), extra = Math.max(0, count - shown.length);
  const roster = shown.length ? `: ${shown.join(', ')}${extra ? `, +${extra} more` : ''}` : '';
  return `${count} agent${count === 1 ? '' : 's'}${roster}`;
}

function recordInflightTrail(session: DaemonSession, event: DaemonEvent): void {
  if (event.type === 'text_part') {
    const text = typeof event.payload.text === 'string' ? event.payload.text : '';
    if (text) session.inflightAssistant = (session.inflightAssistant ?? '') + text;
    return;
  }
  if (event.type === 'think_part') {
    const think = typeof event.payload.think === 'string' ? event.payload.think : '';
    if (think) {
      const next = (session.inflightThinking ?? '') + think;
      session.inflightThinking = next.length > INFLIGHT_THINKING_TAIL_CHARS ? next.slice(next.length - INFLIGHT_THINKING_TAIL_CHARS) : next;
    }
    return;
  }
  if (event.type === 'tool_call') {
    const name = stringValue(event.payload.name) || 'tool';
    const args = inflightPreviewText(event.payload.arguments, INFLIGHT_ARGUMENTS_PREVIEW_CHARS);
    const context = inflightToolContext(name, event.payload.arguments);
    const id = stringValue(event.payload.id) || stringValue(event.payload.tool_call_id);
    const tools = [...(session.inflightTools ?? []), { ...(args ? { arguments: args } : {}), ...(context ? { context } : {}), ...(id ? { id } : {}), name }];
    session.inflightTools = tools.length > INFLIGHT_TOOL_LIMIT ? tools.slice(-INFLIGHT_TOOL_LIMIT) : tools;
    return;
  }
  if (event.type === 'tool_result') {
    if (event.payload.name === 'TodoWriteTool' && event.payload.permitted !== false && !event.payload.error && typeof event.payload.return_value === 'string') {
      session.inflightTodoResult = event.payload.return_value;
      const parsedTodos = parseTodoList(event.payload.return_value);
      if (parsedTodos.length > 0) session.metadata.xerxes_todos_v1 = parsedTodos;
      else delete session.metadata.xerxes_todos_v1;
    }
    const tools = session.inflightTools;
    if (!tools?.length) return;
    const callId = stringValue(event.payload.tool_call_id);
    let target = callId ? tools.findIndex(tool => tool.id === callId) : -1;
    if (target < 0) {
      for (let i = tools.length - 1; i >= 0; i--) if (tools[i]!.ok === undefined) { target = i; break; }
    }
    if (target < 0) return;
    const permitted = event.payload.permitted !== false;
    const explicitError = stringValue(event.payload.error);
    const durationMs = optionalFiniteNumber(event.payload.duration_ms);
    const error = permitted ? undefined : explicitError || inflightPreviewText(event.payload.return_value, INFLIGHT_ERROR_PREVIEW_CHARS) || 'Tool execution failed.';
    tools[target] = { ...tools[target]!, ...(error ? { error } : {}), ...(durationMs === undefined ? {} : { duration_ms: durationMs }), ok: permitted && !explicitError };
  }
}

function updateFallbackSession(session: DaemonSession, event: DaemonEvent, assistantParts: string[], thinkingParts: string[]): void {
  if (event.type === 'text_part') {
    if (typeof event.payload.text === 'string' && event.payload.text) assistantParts.push(event.payload.text);
  } else if (event.type === 'think_part') {
    if (typeof event.payload.think === 'string' && event.payload.think) {
      thinkingParts.push(event.payload.think);
      session.thinkingContent.push(event.payload.think);
      if (session.thinkingContent.length > 32) session.thinkingContent.splice(0, session.thinkingContent.length - 32);
    }
  } else if (event.type === 'tool_result') {
    session.toolExecutions.push(compactPersistedToolExecution({ ...event.payload }));
    if (session.toolExecutions.length > 200) session.toolExecutions.splice(0, session.toolExecutions.length - 200);
  } else if (event.type === 'status_update') {
    session.totalInputTokens += numberValue(event.payload.usage, 'inputTokens', 'input_tokens');
    session.totalOutputTokens += numberValue(event.payload.usage, 'outputTokens', 'output_tokens');
    const calls = optionalFiniteNumber(event.payload.calls ?? event.payload.total_api_calls);
    if (calls !== undefined) session.totalApiCalls = Math.max(0, Math.trunc(calls));
    if (typeof event.payload.calls_complete === 'boolean') session.apiCallsComplete = event.payload.calls_complete;
    if (typeof event.payload.usage_complete === 'boolean') session.usageComplete = event.payload.usage_complete;
  }
}

const workspaceFor = (workspaceRoot: string, agentId: string): string => resolve(workspaceRoot, agentId || 'default');
const newSessionId = (): string => crypto.randomUUID().replaceAll('-', '').slice(0, 12);
const errorMessage = (error: unknown): string => error instanceof Error ? error.message : String(error);
const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && !Array.isArray(value);
const stringValue = (value: unknown): string => typeof value === 'string' ? value.trim() : '';
const optionalFiniteNumber = (value: unknown): number | undefined => typeof value === 'number' && Number.isFinite(value) ? value : undefined;
const inventoryCount = (value: unknown): number => typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : 0;
function numberValue(value: unknown, ...keys: readonly string[]): number {
  if (!isRecord(value)) return 0;
  for (const key of keys) { const c = value[key]; if (typeof c === 'number' && Number.isFinite(c)) return c; }
  return 0;
}
