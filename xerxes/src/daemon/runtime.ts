// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { LspSettingsView } from '../lsp/settings.js';
import { readTurnOutcome, turnOutcomeReason, type TurnOutcomeReason } from '../types/turnOutcome.js';
import { readContextControls, type ContextControls } from '../context/controls.js';
import type { LspServerHealth } from '../lsp/manager.js';
import type { LspCompletionItem } from '../lsp/host.js';
import type { PythonCompletionRequest } from '../lsp/pythonCompletion.js';
import type { FormatRequest, FormatResult } from '../lsp/ruffFormat.js';

export type CodeCompletionRequest = PythonCompletionRequest;
export interface CodeCompletionResult { readonly items: readonly LspCompletionItem[]; readonly incomplete: boolean }

import { join, resolve } from "node:path";

import { ValidationError } from "../core/errors.js";
import { optionalCompactionThreshold } from "../context/compactionThreshold.js";
import { XERXES_VERSION } from "../core/version.js";
import type { HookRunner } from "../extensions/hooks.js";
import { inspectWorkspaceHooks, type WorkspaceHookInspection } from "../extensions/workspaceHooks.js";
import { disarmGoal } from "../runtime/goalDomain.js";
import { GOAL_WAKE_KEY, readGoalWake } from "../runtime/goalWake.js";
import { normalizeInteractionMode } from "../runtime/interactionModes.js";
import { triggerSoftGc } from "../runtime/memoryGuard.js";
import { latestTodosFromExecutions, parseTodoList } from "../runtime/todoSnapshot.js";
import {
  appendContextDelta,
  contextDeltaFor,
} from "../runtime/contextDeltas.js";
import {
  compactPersistedToolExecution,
  DaemonTranscriptStore,
  looksLikeSessionId,
  transcriptHasHistory,
  type DaemonTranscript,
  type DaemonTranscriptEntry,
  type RawMessage,
  type TranscriptMessageJournalAppend,
} from "../session/daemonTranscript.js";
import type { JsonRpcPayload } from "../protocol/jsonRpc.js";
import {
  FILE_READS_METADATA_KEY,
  fileReadsForMetadata,
  hydrateFileReadsFromMetadata,
} from "../tools/fileState.js";
import { processAtMentions } from "./atMentions.js";
import { imageUrlContentParts, type TurnImage } from "./images.js";
import { DEFAULT_PERMISSION_MODE } from "../streaming/permissions.js";
import { steerMessage, steerText, type SteerAuthor, type SteerInput } from "../streaming/steer.js";
import type { LlmClient } from "../llms/client.js";
import type { XerxesActor } from "../types/messages.js";
import { applyInteractionRecords, authorSummary } from "./collaboration.js";
import { resolveProjectDirectory, xerxesHome } from "./paths.js";
import { displayTitle } from "./titleGenerator.js";
import type { DaemonInteractionBoard } from "./interactions.js";
import { LOCAL_PROVIDER_BINDING } from './remoteProviderBindings.js';
import {
  claimDirectSubagentConversation,
  isSubagentConversationActive,
} from "./subagentConversations.js";

export const DAEMON_PROTOCOL_VERSION = 35;
export { XERXES_VERSION };
export const BUN_DAEMON_BUILD_ID =
  process.env.XERXES_DAEMON_BUILD_ID?.trim() || `bun-runtime-v${XERXES_VERSION}`;
/** Maximum hints retained between active-turn provider/tool boundaries. */
export const MAX_ACTIVE_TURN_STEERS = 64;
/** Default cap on simultaneously retained idle sessions in daemon RAM. */
export const DEFAULT_MAX_LOADED_SESSIONS = 12;

export interface DaemonEvent {
  readonly payload: JsonRpcPayload;
  readonly type: string;
}

/**
 * A transcript record retained by the daemon. It intentionally accepts
 * provider-specific fields so legacy Python sessions survive a Bun resume.
 */
export type DaemonTranscriptMessage = RawMessage & {
  readonly content?: unknown;
  readonly role: string;
  readonly text?: string;
};

export interface InflightSteerSnapshot {
  readonly text: string;
  readonly images?: readonly TurnImage[];
}

export interface DaemonSession {
  activeTurnId: string;
  agentId: string;
  /** False when imported history predates exact cumulative API-call accounting. */
  apiCallsComplete?: boolean;
  cancelRequested: boolean;
  cwd: string;
  extra: Record<string, unknown>;
  readonly id: string;
  interactionMode: string;
  lastActive: number;
  /** Transient visible turn state used when the TUI switches back mid-turn. */
  inflightUser?: string;
  inflightSteers?: InflightSteerSnapshot[];
  inflightAssistant?: string;
  /** Epoch ms the in-flight turn began; lets a reattach keep elapsed continuity. */
  inflightStartedAt?: number;
  /** Thinking the in-flight turn produced so far (tail-bounded). */
  inflightThinking?: string;
  /**
   * Tool calls the in-flight turn produced so far, in call order. Runner-managed
   * sessions only synchronize session.messages at turn end, so without this a
   * mid-turn reattach would see a bare user line instead of the work so far.
   */
  inflightTools?: InflightToolSnapshot[];
  inflightTodoResult?: string;
  messages: DaemonTranscriptMessage[];
  metadata: Record<string, unknown>;
  /** Persisted revision and message boundary this in-memory copy was based on. */
  transcriptGeneration?: number;
  persistedMessageCount?: number;
  model: string;
  /**
   * True once this session owns its model explicitly — the user picked one
   * here, or it was restored from this session's own history.
   *
   * A global reload must not touch a pinned session: two open sessions are
   * allowed to run different models, and a resumed session must keep the model
   * its transcript was written with rather than adopting whatever the profile
   * last stored.
   */
  modelPinned?: boolean;
  /**
   * Reasoning effort this session runs at, when it owns one.
   *
   * Same reasoning as the model: two open sessions may legitimately want
   * different efforts, and a resumed conversation should continue at the
   * effort it was held at rather than adopting the daemon default.
   */
  reasoningEffort?: string;
  reasoningPinned?: boolean;
  /**
   * Permission mode this session runs under, when it owns one.
   *
   * Pinned like the model and effort so two sessions can run at different
   * trust levels — a throwaway one on accept-all while a session touching
   * something important stays on manual.
   */
  permissionMode?: string;
  permissionPinned?: boolean;
  planMode: boolean;
  /**
   * Provider-request scaffolding the turn runner assembles for this session:
   * the system prompt and tool schemas that ride every request but never
   * appear in the transcript. Cached here — never persisted — because pricing
   * the window from the messages alone under-reports it by the largest fixed
   * cost in the request, which is what drives auto-compaction too late.
   */
  requestScaffold?: {
    readonly capturedAt?: number;
    readonly systemSegments?: readonly { readonly name: string; readonly text: string }[];
    readonly memorySources?: readonly { readonly scope: string; readonly path: string; readonly content: string }[];
    readonly systemPrompt?: string;
    readonly toolSchemas?: readonly Readonly<Record<string, unknown>>[];
  };
  readonly sessionKey: string;
  status: "idle" | "starting" | "waiting" | "working";
  /** Trusted dynamic system context. Never persisted in the transcript. */
  systemPromptAddendum?: string;
  thinkingContent: unknown[];
  toolExecutions: unknown[];
  /** Exact provider attempts, absent only for imported transcripts that predate this field. */
  totalApiCalls?: number;
  totalInputTokens: number;
  totalOutputTokens: number;
  turnCount: number;
  /**
   * Session-scoped ultra mode: pins every turn to the maximum thinking
   * directive. Optional and deliberately NOT persisted: adding it to the
   * durable session record would force a wire-format migration for every
   * stored session, while an in-memory-only flag simply reads as
   * `undefined` (off) for old, resumed, and imported sessions.
   */
  ultraMode?: boolean;
  /** Whether cumulative token totals cover every provider attempt in this session. */
  usageComplete?: boolean;
  workspace: string;
}

/** Bounded snapshot of one in-flight tool call for mid-turn reattach payloads. */
export interface InflightToolSnapshot {
  /** Compact arguments preview, never the full payload. */
  arguments?: string;
  /** Display-safe semantic context retained when raw JSON must be truncated. */
  context?: string;
  duration_ms?: number;
  /** Compact diagnostic when the call failed. */
  error?: string;
  id?: string;
  name: string;
  ok?: boolean;
  /** Bounded preview of tool output for mid-turn reattach. */
  output_preview?: string;
}

export interface OpenSessionOptions {
  /** Bound background work must never create or select a replacement conversation. */
  readonly expectedSessionId?: string;
  readonly cwd?: string;
  /** Background work must not relocate an existing conversation. Checked under the session-open lock. */
  readonly preserveProject?: boolean;
  readonly model?: string;
  /** Only explicit resume requests may rehydrate a persisted transcript. */
  readonly resume?: boolean;
  /**
   * The persisted id to resume under a slot key that is not itself an id
   * (`desktop-…`, `tui:…`). Without it such a key always starts fresh.
   */
  readonly resumeSessionId?: string;
  /** Ephemeral trusted system context supplied by a host boundary. */
  readonly systemPromptAddendum?: string;
}

export interface SavedDaemonSession {
  readonly agentId: string;
  /** Canonical project directory the transcript ran in — the workspace key. */
  readonly cwd: string;
  readonly id: string;
  readonly key: string;
  /** Persisted session role; legacy transcripts default to main. */
  readonly kind: "main" | "subagent";
  readonly messageCount: number;
  readonly model?: string;
  readonly acpProvider?: string;
  readonly acpAgentId?: string;
  readonly acpExternalSessionId?: string;
  readonly parentSessionId?: string;
  readonly path: string;
  /** False while a native child in this daemon still owns the transcript. */
  readonly resumable: boolean;
  readonly rootSessionId?: string;
  readonly status?: string;
  readonly subagentId?: string;
  readonly title: string;
  readonly turnCount: number;
  readonly updatedAt: string;
}

export interface SavedSessionListOptions {
  /** Include child transcripts alongside their selected root sessions. */
  readonly includeSubagents?: boolean;
  /** Select only root, only child, or both kinds of transcript. */
  readonly kind?: "all" | "main" | "subagent";
  /** Restrict history to the canonical project directory stored by each transcript. */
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
  /**
   * The running turn's messages so far, in session form — a superset of
   * `session.messages`, which only catches up when the turn ends. A client
   * that attaches mid-turn (the app was closed and reopened during an
   * hours-long goal round) needs these to show what the turn already did.
   */
  liveMessages?(session: DaemonSession): readonly RawMessage[] | undefined;
  /** True when the runner synchronizes complete agent state onto the session. */
  readonly managesSessionState?: boolean;
  /** Release cached per-session state when the daemon evicts the session. */
  dropSession?(sessionId: string): void;
  /**
   * Drop any runner cached for this workspace root. Called when the daemon
   * releases a workspace's resources (its MCP manager is disconnected), so
   * the next turn rebuilds against fresh resources instead of reusing one
   * that holds the dead manager.
   */
  dropWorkspace?(cwd: string): void;
  run(
    session: DaemonSession,
    text: string,
    signal: AbortSignal,
    controls?: TurnRunControls,
  ): AsyncIterable<DaemonEvent>;
}

/** Controls that the daemon supplies around a single active turn. */
export type TurnOrigin = 'human' | 'schedule' | 'monitor' | 'agent';

export interface TurnRunControls {
  /** Queue non-blocking host work until persistence and the terminal event have finished. */
  readonly afterTurn?: (start: () => void) => void;
  /** Host-provided origin; background turns never inherit human authority. */
  readonly origin?: TurnOrigin;
  /** Verified Hub author of this turn's prompt; recorded provider-omitted on the user message. */
  readonly actor?: XerxesActor;
  /**
   * Drain user steering (text, optionally with images) received since the last provider/tool boundary.
   * `final` is the no-tool-calls boundary at the end of a turn: queued attributed steers are not
   * consumed there (they run in a continuation instead).
   */
  drainSteer?(boundary?: 'start' | 'final'): readonly SteerInput[];
  /**
   * Aborted once the user steers; reset when the steer is drained. Blocking
   * waits return early on it so the steer reaches this turn's next round.
   */
  steerWake?(): AbortSignal;
  /** Text authored by the user before hidden attachment expansion. */
  readonly displayText?: string;
  /** Validated image attachments carried into the user message as content parts. */
  readonly images?: readonly TurnImage[];
  /**
   * Per-message crash journal for state-managing runners. When a runner owns
   * session.messages it must record each appended message so a crash between
   * tool calls does not lose the whole turn.
   */
  readonly journal?: TranscriptMessageJournalAppend;
  /**
   * Positive round number when this turn is an automatic goal continuation.
   *
   * A missing round is human authority only when origin is human (the
   * default). Scheduled and monitor turns remain non-human. Only a human
   * may create, edit, pause or resume a goal, while an
   * automatic round may additionally complete or block the one it belongs to.
   */
  readonly goalRound?: number;
}

export interface SubmitTurnOptions {
  readonly origin?: TurnOrigin;
  /** Verified Hub author (set only by the daemon from a verified context, never from params). */
  readonly actor?: XerxesActor;
  /**
   * Host-owned durable steers (attributed Hub steers). Called at each non-final provider/tool
   * boundary; the host marks what it returns as applied, so a steer is returned at most once.
   */
  readonly pullQueuedSteers?: () => readonly SteerInput[];
  /** Host-owned cancellation; never serialized into the wire protocol. */
  readonly signal?: AbortSignal;
  /** Transcript text retained separately from the provider-facing prompt. */
  readonly displayText?: string;
  /** Validated image attachments for this turn's user message. */
  readonly images?: readonly TurnImage[];
  /**
   * Positive round number when the goal round driver opened this turn rather
   * than a person. Forwarded to {@link TurnRunControls.goalRound}.
   */
  readonly goalRound?: number;
  /**
   * Emit a synthetic `turn_end {cancelled, unstarted}` when the submit is
   * refused because a turn is already active. Only callers whose RPC already
   * answered {ok:true} (turn.submit) should set it: callers that report
   * {ok:true, queued:true} (/skill, /image) or {ok:false} themselves must
   * not, or the frame settles a turn that is genuinely still streaming on
   * that connection.
   */
  readonly announceSuppressedTurn?: boolean;
  /**
   * The provider-facing text is exactly what a person typed, or a verbatim
   * replay of it (/retry). Antigravity turns require this: Xerxes never sends
   * an agy session text it composed itself (goal rounds, restart nudges,
   * board wakes, /init, schedule follow-up instructions, …).
   */
  readonly userAuthored?: boolean;
  /**
   * Internal-only flag set exclusively by in-process Local Superagent
   * delegation (`task_start` with `runtime: 'antigravity'`), never settable
   * over external JSON-RPC or `hub_auth`. Forwards only plain prompt text to
   * unmodified local `agy acp` with zero Xerxes system instructions, skills,
   * goals, or workspace context injection.
   */
  readonly localSuperagentDelegated?: boolean;
}

export interface SubagentRetryRequest {
  /** Optional replacement instruction for the new attempt. */
  readonly message?: string;
  /** Connection session that requested the retry; native hosts enforce its task ownership. */
  readonly sessionKey?: string;
  /** Stable task id or name of the dead subagent to resume. */
  readonly task: string;
}

export interface SubagentRetryResult {
  readonly agent?: Readonly<Record<string, unknown>>;
  readonly error?: string;
  readonly ok: boolean;
  readonly [key: string]: unknown;
}

export interface DaemonRuntime {
  lspSettings?(): LspSettingsView | undefined;
  saveLspSettings?(request: unknown, signal?: AbortSignal): Promise<LspSettingsView | undefined>;
  releaseLsp?(sessionKey: string, name: string): Promise<boolean>;
  lspHealth?(sessionKey: string): Promise<readonly LspServerHealth[] | undefined>;
  /** Editor completion on unsaved text, in the session's workspace; undefined when no host is wired. */
  completeCode?(sessionKey: string, request: CodeCompletionRequest, signal?: AbortSignal): Promise<CodeCompletionResult | undefined>;
  /** Editor formatting (Ruff for Python) in the session's workspace; undefined when no host is wired. */
  formatCode?(sessionKey: string, request: FormatRequest, signal?: AbortSignal): Promise<FormatResult | undefined>;
  cancelAllTurns(): number;
  cancelTurn(sessionKey: string): boolean;
  /** The running turn's messages so far (see TurnRunner.liveMessages); undefined when idle. */
  liveTurnMessages?(session: DaemonSession): readonly DaemonTranscriptMessage[] | undefined;
  /**
   * Optional first-class retry of a terminal subagent task under its stable
   * identity. Kept optional so test fakes and custom hosts stay
   * source-compatible; the server rejects `subagent.retry` when absent.
   */
  retrySubagent?(request: SubagentRetryRequest): Promise<SubagentRetryResult>;
  /**
   * Optional interrupt of the live subagents owned by one session
   * (`subagent.interrupt`). Kept optional so test fakes and custom hosts stay
   * source-compatible; the server rejects `subagent.interrupt` when absent.
   * Like the in-turn interrupt path, interrupted handles stay inspectable and
   * retryable.
   */
  interruptSubagent?(request: {
    sessionKey: string;
    task?: string;
  }): Promise<{ ok: boolean; found?: boolean; interrupted?: number; error?: string }>;
  /**
   * Queue a message for one running child, delivered at its next
   * provider/tool boundary. `delivered:false` means the child was not
   * reachable — finished, unknown, or over its queue cap — and the caller
   * must report that rather than implying the message landed.
   */
  steerSubagent?(request: {
    sessionKey: string;
    task: string;
    message: string;
  }): Promise<{ ok: boolean; delivered?: boolean; error?: string }>;
  /** Drop runner state cached for a workspace whose resources were released. */
  dropWorkspace?(cwd: string): void;
  /** Optional persistent-session removal capability for hosts with native transcript storage. */
  deleteSavedSession?(sessionId: string): Promise<boolean>;
  /**
   * Optional persisted-transcript removal that leaves any live in-memory
   * session untouched. Explicit history-clearing flows (for example undoing
   * the last remaining turn) use it because routine saves never delete.
   */
  removeSavedTranscript?(sessionId: string): Promise<boolean>;
  /** True when the session still owns running or queued native subagents. */
  hasRunningSubagents?(sessionId: string): boolean;
  evictSession(sessionKey: string): void;
  /**
   * Save live sessions (or a single named session when `onlySessionKey` is
   * provided). A `rewrite` applies only to `rewriteSessionKey` when one is
   * named — the session whose history was actually replaced — and every other
   * session is appended. Unchanged idle sessions are skipped without reading
   * or rewriting their transcript files.
   */
  flushSessions(mode?: 'append' | 'rewrite', rewriteSessionKey?: string, onlySessionKey?: string): Promise<void>;
  saveSessionContextControls?(sessionKey: string, controls: ContextControls): Promise<void>;
  /** Reset optimistic persistence baselines after the saved store is wiped. */
  resetSavedTranscriptState?(): void;
  listSavedSessions(
    limit?: number,
    options?: SavedSessionListOptions,
  ): Promise<readonly SavedDaemonSession[]>;
  listSessions(): readonly DaemonSession[];
  /**
   * Optional per-message crash journal for a session. Kept optional so test
   * fakes and custom hosts stay source-compatible; a producer that has it can
   * record each persisted message as it is appended instead of relying on the
   * once-per-turn transcript write.
   */
  messageJournal?(sessionId: string, cwd?: string): TranscriptMessageJournalAppend;
  openSession(
    sessionKey: string,
    agentId?: string,
    options?: OpenSessionOptions,
  ): Promise<DaemonSession>;
  reload(overrides?: JsonRpcPayload): JsonRpcPayload;
  /**
   * The full runtime settings in effect: the config file's `runtime` section
   * plus every reload since. `status()` reports only a fixed subset.
   */
  settings?(): JsonRpcPayload;
  setSessionMode(
    sessionKey: string,
    mode: string,
    planMode?: boolean,
  ): Promise<DaemonSession | undefined>;
  /** Select an agent preset only while the session is still blank. */
  selectSessionAgent?(
    sessionKey: string,
    agentId: string,
  ): Promise<DaemonSession | undefined>;
  /**
   * Pin one session to a model without disturbing any other session.
   *
   * Optional on the interface so existing runtimes stay source-compatible;
   * the server falls back to a global reload when a host does not implement it.
   */
  setSessionModel?(
    sessionKey: string,
    model: string,
    providerProfile?: string,
    localProviderProfile?: string,
  ): Promise<DaemonSession | undefined>;
  /** Pin one session to a reasoning effort without disturbing any other. */
  setSessionReasoning?(
    sessionKey: string,
    effort: string,
  ): Promise<DaemonSession | undefined>;
  /** Pin one session to a permission mode without disturbing any other. */
  setSessionPermissionMode?(
    sessionKey: string,
    mode: string,
  ): Promise<DaemonSession | undefined>;
  /**
   * Optional session-scoped ultra mode toggle. Kept optional on the
   * interface so existing DaemonRuntime implementations (test fakes, custom
   * hosts) stay source-compatible without implementing it; the server checks
   * for its absence and rejects the /ultra command with a typed error
   * instead of crashing.
   */
  setSessionUltra?(
    sessionKey: string,
    enabled: boolean,
  ): Promise<DaemonSession | undefined>;
  sessionStatus(sessionKey: string): DaemonSession | undefined;
  /** O(1) lookup of a currently loaded session by its persisted id. */
  sessionById?(sessionId: string): DaemonSession | undefined;
  /** Persist and dehydrate idle, unpinned loaded sessions past the RAM cap. */
  evictIdleSessions?(options?: {
    readonly maxLoaded?: number;
    readonly isPinned?: (session: DaemonSession) => boolean;
  }): Promise<readonly string[]>;
  toolInventory?(sessionKey: string): readonly RuntimeToolInventoryEntry[] | undefined;
  attachSwarmHooks?(hooks: RuntimeSwarmHooks): void;
  defaultLlmClient?(): LlmClient | undefined;
  inspectHooks?(sessionKey: string): WorkspaceHookInspection | undefined;
  /** Release host-owned resources such as native delegated-agent managers. */
  shutdown?(): Promise<void>;
  /** Images are validated attachments (see `validateTurnImages`); a steer may be images alone. */
  steerTurn(sessionKey: string, content: string, images?: readonly TurnImage[], author?: SteerAuthor): boolean;
  discardPendingSteers?(sessionKey: string): number;
  /**
   * True when steering text is queued and not yet folded into the transcript.
   *
   * Automatic goal rounds yield to it: a person who has already typed should
   * not wait behind a round the machine queued for itself.
   */
  hasPendingSteer?(sessionKey: string): boolean;
  status(): JsonRpcPayload;
  submitTurn(
    sessionKey: string,
    text: string,
    emit: (event: DaemonEvent) => void,
    options?: SubmitTurnOptions,
  ): Promise<void>;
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
  /** Extension hook sink: session start/end and compaction events fire here. */
  readonly hookRunner?: HookRunner;
  readonly hookRunnerForSession?: (session: DaemonSession) => HookRunner;
  readonly model?: string;
  readonly permissionMode?: string;
  /** Coordinates approval and question replies for agent runners that opt in. */
  readonly interactions?: DaemonInteractionBoard;
  /** Live daemon settings used for status, reload, and runner reconstruction. */
  readonly runtimeSettings?: JsonRpcPayload;
  /** Maximum idle loaded sessions retained in RAM before LRU eviction back to disk (0 disables). */
  readonly maxLoadedSessions?: number;
  /** Host predicate returning true when a loaded session must never be LRU-evicted. */
  readonly isSessionPinned?: (session: DaemonSession) => boolean;
  readonly sessionDirectory?: string;
  /** Cancel resources owned exclusively by a session before it is evicted. */
  readonly onSessionEvict?: (sessionId: string) => unknown;
  /** Exact worker IDs currently owned by this daemon, for restored panel state. */
  readonly liveSubagentIds?: () => readonly string[];
  /** Refresh the owning session's manifest when children run outside its turn. */
  readonly refreshSubagents?: (session: DaemonSession) => void;
  /**
   * How many delegated agents of a session are still pending or running.
   * Interrupting a turn stops only the turn: background agents keep working
   * and deliver their results to the next turn, and the interrupt notice says
   * how many are still running. Agents stop through `subagent.interrupt`,
   * TaskStopTool, session eviction, or daemon shutdown.
   */
  readonly runningSubagents?: (sessionId: string) => number;
  /** Host-owned subagent retry port wired to the daemon's subagent host. */
  readonly subagentRetry?: (
    request: SubagentRetryRequest,
  ) => Promise<SubagentRetryResult>;
  /**
   * Host-owned subagent steering port. Separate from `subagentInterrupt`
   * because the host must resolve and ownership-check the task before it can
   * reach a manager, exactly as interrupt does.
   */
  readonly subagentSteer?: (request: {
    sessionKey: string;
    task: string;
    message: string;
  }) => Promise<{ ok: boolean; delivered?: boolean; error?: string }>;
  /** Host-owned subagent interrupt port wired to the daemon's subagent host. */
  readonly subagentInterrupt?: (request: {
    sessionKey: string;
    task?: string;
  }) => Promise<{ ok: boolean; found?: boolean; interrupted?: number; error?: string }>;
  /** Reconcile session-owned resources after an interaction-policy change. */
  readonly onSessionModeChange?: (sessionId: string, mode: string) => void;
  /** Release resources captured by the host that constructed this runtime. */
  readonly shutdown?: () => Promise<void> | void;
  /** Live inventory owned by the embedding daemon host. */
  readonly statusInventory?: () => {
    readonly activeSubagents?: number;
    readonly skills?: number;
    readonly tools?: number;
  };
  readonly transcriptStore?: DaemonTranscriptStore;
  /** Rebuild a native runner after a profile/config mutation. */
  readonly turnRunnerFactory?: (
    settings: Readonly<JsonRpcPayload>,
  ) => TurnRunner | undefined;
  readonly workspaceRoot?: string;
}

/**
 * Stateful Bun daemon runtime with Python-readable transcript persistence.
 * A real turn runner can replace the echo runner without changing the session
 * lifecycle or v35 daemon contract.
 */
export class InMemoryDaemonRuntime implements DaemonRuntime {
  private readonly abortControllers = new Map<string, AbortController>();
  /**
   * The runner each in-flight turn is iterating, by session id. reload()
   * swaps this.turnRunner for a fresh one with empty per-session state, and
   * asking that one for a running turn's messages hid everything the turn
   * had done from any client that reopened the session until it ended.
   */
  private readonly inFlightTurnRunners = new Map<string, TurnRunner>();
  /** Serializes owner cleanup before a reused persisted id can own new commands. */
  private readonly backgroundOwnerCleanups = new Map<string, Promise<void>>();
  /** Per-session wake for blocking waits; aborted by a steer, replaced once drained. */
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
  /** Coalesces async transcript loads so one key cannot initialize twice. */
  private readonly sessionOpenPromises = new Map<string, Promise<DaemonSession>>();
  /**
   * In-progress initializations keyed by resolved persisted id (value is the
   * claiming session key). The duplicate-live-copy check inside
   * initializeSession is check-then-act across several awaits, so two
   * concurrent openers of one persisted id under different keys could both
   * observe "no live copy" and register two live sessions that race on every
   * save. The claim is taken synchronously before those awaits and released
   * when the initialization settles.
   */
  private readonly sessionIdClaims = new Map<string, string>();
  // Sessions that were mid-turn when reload() tried to push new global
  // defaults onto them. Applying mid-turn would make the turn's final save
  // persist a metadata.model that did not write this history (and a resume
  // would then pin the wrong model), so application is deferred to the
  // turn's settle edge, after the final save.
  private readonly pendingDefaultSessions = new Set<string>();
  private readonly savedSessionFingerprints = new WeakMap<DaemonSession, SessionSaveFingerprint>();
  private shutdownPromise: Promise<void> | undefined;
  private readonly steerQueues = new Map<string, SteerInput[]>();
  private readonly transcriptStore: DaemonTranscriptStore;
  private turnRunner: TurnRunner;
  private swarmHooks: RuntimeSwarmHooks | undefined;
  private readonly workspaceRoot: string;

  constructor(
    turnRunner: TurnRunner | undefined = undefined,
    options: InMemoryDaemonRuntimeOptions = {},
  ) {
    const home = xerxesHome();
    this.options = options;
    this.runtimeSettings = {
      ...(options.runtimeSettings ?? {}),
      ...(options.model ? { model: options.model } : {}),
      ...(options.baseUrl ? { base_url: options.baseUrl } : {}),
      ...(options.permissionMode
        ? { permission_mode: options.permissionMode }
        : {}),
    };
    this.currentProjectDirectory = resolve(
      options.currentProjectDirectory ?? process.cwd(),
    );
    this.workspaceRoot = resolve(options.workspaceRoot ?? join(home, "agents"));
    this.transcriptStore =
      options.transcriptStore ??
      new DaemonTranscriptStore({
        directory: options.sessionDirectory ?? join(home, "sessions"),
        currentProjectDirectory: this.currentProjectDirectory,
        workspaceRoot: this.workspaceRoot,
      });
    this.turnRunner =
      turnRunner ??
      options.turnRunnerFactory?.(this.runtimeSettings) ??
      new EchoTurnRunner();
    this.maxLoadedSessions =
      typeof options.maxLoadedSessions === "number" && Number.isSafeInteger(options.maxLoadedSessions) && options.maxLoadedSessions >= 0
        ? options.maxLoadedSessions
        : DEFAULT_MAX_LOADED_SESSIONS;
    this.idleSessionPinCheck = options.isSessionPinned;
  }

  /** Install or replace the host pin predicate used by idle-session LRU eviction. */
  setIdleSessionPinCheck(check: ((session: DaemonSession) => boolean) | undefined): void {
    this.idleSessionPinCheck = check;
  }

  attachSwarmHooks(hooks: RuntimeSwarmHooks): void {
    this.swarmHooks = hooks;
    this.turnRunner.attachSwarmHooks?.(hooks);
  }

  defaultLlmClient(): LlmClient | undefined {
    return this.turnRunner.defaultLlmClient?.();
  }

  cancelAllTurns(): number {
    let cancelled = 0;
    for (const sessionKey of this.sessions.keys()) {
      if (this.cancelTurn(sessionKey)) {
        cancelled += 1;
      }
    }
    return cancelled;
  }

  retrySubagent(request: SubagentRetryRequest): Promise<SubagentRetryResult> {
    const port = this.options.subagentRetry;
    if (!port) {
      return Promise.resolve({
        ok: false,
        error: "This daemon runtime does not expose subagent retry.",
      });
    }
    return port(request);
  }

  interruptSubagent(request: {
    sessionKey: string;
    task?: string;
  }): Promise<{ ok: boolean; found?: boolean; interrupted?: number; error?: string }> {
    const port = this.options.subagentInterrupt;
    if (!port) {
      return Promise.resolve({
        ok: false,
        error: "This daemon runtime does not expose subagent interrupt.",
      });
    }
    return port(request);
  }

  steerSubagent(request: {
    sessionKey: string;
    task: string;
    message: string;
  }): Promise<{ ok: boolean; delivered?: boolean; error?: string }> {
    const port = this.options.subagentSteer;
    if (!port) {
      return Promise.resolve({
        ok: false,
        error: "This daemon runtime does not expose subagent steering.",
      });
    }
    return port(request);
  }

  dropWorkspace(cwd: string): void {
    this.turnRunner.dropWorkspace?.(cwd);
  }

  liveTurnMessages(session: DaemonSession): readonly DaemonTranscriptMessage[] | undefined {
    const runner = this.inFlightTurnRunners.get(session.id) ?? this.turnRunner;
    return runner.liveMessages?.(session) as readonly DaemonTranscriptMessage[] | undefined;
  }

  cancelTurn(sessionKey: string): boolean {
    const controller = this.abortControllers.get(sessionKey);
    if (!controller) {
      return false;
    }
    const session = this.sessions.get(sessionKey);
    if (session) {
      session.cancelRequested = true;
      // An interrupt is the clearest possible statement that unattended work
      // should stop. The goal keeps its phase and history; what it loses is
      // this process's authority to open another round on its own.
      disarmGoal(session.id);
    }
    // An interrupt stops this turn only. Delegated agents run on their own
    // execution boundary and keep working; their results reach the next turn
    // through the session's cohort. They stop through subagent.interrupt,
    // TaskStopTool, session eviction or daemon shutdown.
    controller.abort(new Error("Turn cancelled"));
    return true;
  }

  async deleteSavedSession(sessionId: string): Promise<boolean> {
    if (this.exclusiveSessionWrites.has(sessionId)) throw new Error('A session persistence operation is already in progress');
    const active = [...this.sessions.entries()].find(
      ([, session]) => session.id === sessionId,
    );
    if (active?.[1].activeTurnId) {
      throw new Error("Cannot delete a session with an active turn");
    }
    this.exclusiveSessionWrites.add(sessionId);
    try {
      const deleted = await this.transcriptStore.remove(sessionId);
      if (active) this.evictSession(active[0]);
      return deleted || active !== undefined;
    } finally { this.exclusiveSessionWrites.delete(sessionId); }
  }

  async removeSavedTranscript(sessionId: string): Promise<boolean> {
    return this.transcriptStore.remove(sessionId);
  }

  hasRunningSubagents(sessionId: string): boolean {
    return (this.options.runningSubagents?.(sessionId) ?? 0) > 0;
  }

  evictSession(sessionKey: string): void {
    const session = this.sessions.get(sessionKey);
    const sessionId = session?.id ?? sessionKey;
    // SessionEnd hook: fired synchronously-scheduled before the record is
    // dropped so the payload still has the session's identity and cwd.
    const hooks = session ? this.options.hookRunnerForSession?.(session) ?? this.options.hookRunner : undefined;
    if (session && hooks?.hasHooks("on_session_end")) {
      void hooks.run("on_session_end", {
        cwd: session.cwd,
        session_id: sessionId,
        turns: session.turnCount,
      });
    }
    // Abort any in-flight turn so its orphaned controller cannot block a
    // future submitTurn with "already active" or race the next saveSession.
    this.abortControllers.get(sessionKey)?.abort(new Error("Session evicted"));
    this.abortControllers.delete(sessionKey);
    this.options.interactions?.cancelSession(
      sessionId,
    );
    this.queueBackgroundOwnerCleanup(sessionId);
    this.observeSessionCleanup(
      sessionId,
      () => this.options.onSessionEvict?.(sessionId),
    );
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
    if (session && this.sessionsById.get(session.id) === session) {
      this.sessionsById.delete(session.id);
    }
  }

  /**
   * Persist and release idle, unpinned loaded sessions beyond `maxLoaded` in
   * least-recently-used order so large historical transcripts do not stay
   * pinned in RAM after the user switches away.
   */
  async evictIdleSessions(options?: {
    readonly maxLoaded?: number;
    readonly isPinned?: (session: DaemonSession) => boolean;
  }): Promise<string[]> {
    const limit = options?.maxLoaded ?? this.maxLoadedSessions;
    if (limit <= 0 || this.sessions.size <= limit) {
      return [];
    }
    if (this.idleEvictionInFlight && options === undefined) {
      return this.idleEvictionInFlight;
    }
    const pinCheck = options?.isPinned ?? this.idleSessionPinCheck;
    const isProtected = (key: string, session: DaemonSession): boolean => {
      if (session.activeTurnId || session.status !== "idle") return true;
      if (this.abortControllers.has(key)) return true;
      if (this.sessionOpenPromises.has(key)) return true;
      if (this.exclusiveSessionWrites.has(session.id)) return true;
      if (this.hasPendingSteer(key)) return true;
      if ((this.options.runningSubagents?.(session.id) ?? 0) > 0) return true;
      if (pinCheck?.(session) === true) return true;
      return false;
    };

    const run = (async (): Promise<string[]> => {
      const evictedIds: string[] = [];
      let releasedLargeSession = false;
      const candidates = [...this.sessions.entries()].sort((left, right) => {
        const leftTouch = this.sessionLastTouched.get(left[0]) ?? 0;
        const rightTouch = this.sessionLastTouched.get(right[0]) ?? 0;
        return leftTouch - rightTouch;
      });

      for (const [key, session] of candidates) {
        if (this.sessions.size <= limit) break;
        if (this.sessions.get(key) !== session) continue;
        if (isProtected(key, session)) continue;

        const hasHistory = transcriptHasHistory({
          messages: session.messages,
          turnCount: session.turnCount,
          metadata: session.metadata,
        });
        if (hasHistory) {
          try {
            await this.saveSession(session, "append");
          } catch {
            // Never drop a session whose durable save failed.
            continue;
          }
        }
        // Re-verify after the save await: a turn, steer, or client may have attached.
        if (this.sessions.get(key) !== session || isProtected(key, session)) {
          continue;
        }
        if (session.messages.length >= 20) {
          releasedLargeSession = true;
        }
        this.turnRunner.dropSession?.(session.id);
        const inFlightRunner = this.inFlightTurnRunners.get(session.id);
        if (inFlightRunner && inFlightRunner !== this.turnRunner) {
          inFlightRunner.dropSession?.(session.id);
        }
        this.pendingDefaultSessions.delete(key);
        this.steerQueues.delete(key);
        this.steerWakes.delete(key);
        this.directSubagentClaims.get(key)?.();
        this.directSubagentClaims.delete(key);
        this.sessions.delete(key);
        this.sessionLastTouched.delete(key);
        if (this.sessionsById.get(session.id) === session) {
          this.sessionsById.delete(session.id);
        }
        evictedIds.push(session.id);
      }
      if (releasedLargeSession) {
        triggerSoftGc();
      }
      return evictedIds;
    })();

    if (options === undefined) {
      this.idleEvictionInFlight = run.finally(() => {
        if (this.idleEvictionInFlight === run) {
          this.idleEvictionInFlight = undefined;
        }
      });
      return this.idleEvictionInFlight;
    }
    return run;
  }

  private touchSession(sessionKey: string): void {
    this.touchCounter += 1;
    this.sessionLastTouched.set(sessionKey, this.touchCounter);
  }

  private queueBackgroundOwnerCleanup(sessionId: string): void {
    const disposeOwner = this.options.backgroundCommands?.disposeOwner;
    if (!disposeOwner) return;
    const previous = this.backgroundOwnerCleanups.get(sessionId) ?? Promise.resolve();
    const pending = previous
      .catch(() => {})
      .then(() => disposeOwner.call(this.options.backgroundCommands, sessionId));
    this.backgroundOwnerCleanups.set(sessionId, pending);
    void pending.catch((error) => {
      console.error(
        `Cleaning up resources for evicted session '${sessionId}' failed: ${errorMessage(error)}`,
      );
    }).finally(() => {
      if (this.backgroundOwnerCleanups.get(sessionId) === pending) {
        this.backgroundOwnerCleanups.delete(sessionId);
      }
    });
  }

  private async awaitBackgroundOwnerCleanup(sessionId: string): Promise<void> {
    try {
      await this.backgroundOwnerCleanups.get(sessionId);
    } catch {
      // Eviction cleanup is best-effort and already reported. A failed cleanup
      // must not permanently prevent the owner id from being opened again.
    }
  }

  private observeSessionCleanup(
    sessionId: string,
    cleanup: () => unknown,
  ): void {
    try {
      const pending = cleanup();
      if (pending && typeof (pending as { catch?: unknown }).catch === "function") {
        void (pending as Promise<unknown>).catch((error) => {
          console.error(
            `Cleaning up resources for evicted session '${sessionId}' failed: ${errorMessage(error)}`,
          );
        });
      }
    } catch (error) {
      console.error(
        `Cleaning up resources for evicted session '${sessionId}' failed: ${errorMessage(error)}`,
      );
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

  async flushSessions(
    mode: 'append' | 'rewrite' = 'append',
    rewriteSessionKey?: string,
    onlySessionKey?: string,
  ): Promise<void> {
    const targets = onlySessionKey !== undefined
      ? (() => {
          const match = this.sessions.get(onlySessionKey);
          return match ? [match] : [];
        })()
      : [...this.sessions.values()];
    // Flush sequentially so multi-megabyte sessions never serialize in parallel
    // and multiply peak JSON string memory across every open session at once.
    for (const session of targets) {
      // Rewriting a session claims its whole journal as saved. One session's
      // /compact or /undo used to rewrite every live session, so another
      // session's running turn — present only in its journal — was marked
      // saved and lost if the daemon stopped before that turn's own save.
      const sessionMode = mode === 'rewrite' && rewriteSessionKey !== undefined && session.sessionKey !== rewriteSessionKey
        ? 'append'
        : mode;
      try {
        await this.saveSession(session, sessionMode);
      } catch (error) {
        // A session whose in-memory state diverges from disk (transcripts
        // removed or restored under a live daemon) must never wedge the
        // connection: initialize flushes before every bind, so one stale
        // session would reject every new session the client tries to
        // create. Disk is the source of truth — drop the stale memory and
        // keep the flush moving. Sessions with a live turn are real
        // failures, not staleness; let them propagate.
        const message = error instanceof Error ? error.message : String(error);
        if (session.activeTurnId || !message.includes("conflicts with persisted history")) {
          throw error;
        }
        // Disk is not always the newer side. Keep the live copy before
        // dropping it, so work done since the last good save survives.
        const preserved = await this.transcriptStore.preserveDivergent(session.id, {
          key: session.sessionKey,
          cwd: session.cwd,
          turn_count: session.turnCount,
          transcript_generation: session.transcriptGeneration ?? 0,
          messages: session.messages,
          metadata: session.metadata,
          tool_executions: session.toolExecutions,
          thinking_content: session.thinkingContent,
        }, message);
        this.evictSession(session.sessionKey);
        // Reload the saved copy under the same key. A window still shows this
        // session by that key, and a slot key (`desktop-…`, `tui:…`) is not an
        // id: left evicted, the window's next message opened a brand-new,
        // empty session whose replies were routed away from the window.
        try {
          await this.openSession(session.sessionKey, session.agentId, {
            cwd: sessionProjectDirectory(session),
            resume: true,
            resumeSessionId: session.id,
          });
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

  /**
   * List persisted sessions in three tiers: `stat` to enumerate, a bounded
   * head read to build and filter each row, and a full parse only for the
   * rows that genuinely require their full body. Reading every transcript in
   * full to render twenty rows cost a quarter of a second and half a gigabyte
   * of allocation on a directory this machine already has.
   */
  async listSavedSessions(
    limit = 0,
    options: SavedSessionListOptions = {},
  ): Promise<readonly SavedDaemonSession[]> {
    const projectDirectory = options.projectDirectory
      ? resolve(options.projectDirectory)
      : undefined;
    const summaries: SavedDaemonSession[] = [];
    for (const entry of await this.transcriptStore.listEntries()) {
      const summary = await this.savedSessionRow(entry, projectDirectory);
      if (summary) summaries.push(summary);
    }
    summaries.sort(
      (left, right) =>
        timestampMillis(right.updatedAt) - timestampMillis(left.updatedAt),
    );
    return this.titleSelectedSessions(
      selectSavedSessionSummaries(summaries, limit, options),
    );
  }

  private async savedSessionRow(
    entry: DaemonTranscriptEntry,
    projectDirectory: string | undefined,
  ): Promise<SavedDaemonSession | undefined> {
    const result = await this.transcriptStore.readListingHeader(entry.sessionId, entry);
    const fastHeader =
      result.kind === "header" && result.header.turnCount > 0 ? result.header : undefined;
    if (fastHeader) {
      if (
        projectDirectory !== undefined &&
        sourceProjectDirectory(fastHeader.metadata, fastHeader.cwd) !== projectDirectory
      ) {
        return undefined;
      }
      return savedSessionSummary({ ...fastHeader, path: entry.path });
    }
    if (result.kind === "unreadable") return unreadableSavedSession(entry);
    // Both remaining cases go through the full parse: a truncated header
    // cannot answer at all, and a zero-turn header usually means a dangling
    // prompt (a turn that died before any reply) whose messages-only
    // transcript must not list as a session — transcriptHasHistory below
    // decides on roles, which the header cannot see.
    const transcript = await this.transcriptStore.loadForListing(
      entry.sessionId,
    );
    if (!transcript) return unreadableSavedSession(entry);
    if (!transcriptHasHistory(transcript)) return undefined;
    if (
      projectDirectory !== undefined &&
      transcriptProjectDirectory(transcript) !== projectDirectory
    ) {
      return undefined;
    }
    return savedSessionSummary({
      agentId: transcript.agentId,
      cwd: transcript.cwd,
      key: transcript.key,
      messageCount: transcript.messages.length,
      messages: transcript.messages,
      metadata: transcript.metadata,
      path: entry.path,
      sessionId: transcript.sessionId,
      turnCount: transcript.turnCount,
      updatedAt: transcript.updatedAt,
    });
  }

  /** Keep untitled rows untitled; chat content is never a title fallback. */
  private titleSelectedSessions(
    selected: readonly SavedDaemonSession[],
  ): readonly SavedDaemonSession[] {
    return selected;
  }

  /**
   * Journal callback for a session's message stream, handed to a producer as
   * a plain function so no message-producing code has to know about daemon
   * storage. A per-turn crash otherwise loses the entire turn: the transcript
   * is written once, in the turn's `finally`.
   */
  messageJournal(sessionId: string, cwd?: string): TranscriptMessageJournalAppend {
    return this.transcriptStore.journalAppender(sessionId, cwd);
  }

  listSessions(): readonly DaemonSession[] {
    return [...this.sessions.values()].sort(
      (left, right) => right.lastActive - left.lastActive,
    );
  }

  async openSession(
    sessionKey: string,
    agentId?: string,
    options: OpenSessionOptions = {},
  ): Promise<DaemonSession> {
    const key = sessionKey || "default";
    const previous = this.sessionOpenPromises.get(key);
    const opening = (async () => {
      if (previous) {
        try {
          await previous;
        } catch {
          // A failed opener must not poison the key; this caller still gets
          // its own validation/load attempt.
        }
      }
      return this.initializeSession(key, agentId, options);
    })();
    this.sessionOpenPromises.set(key, opening);
    try {
      return await opening;
    } finally {
      if (this.sessionOpenPromises.get(key) === opening) {
        this.sessionOpenPromises.delete(key);
      }
    }
  }

  private async initializeSession(
    key: string,
    agentId?: string,
    options: OpenSessionOptions = {},
  ): Promise<DaemonSession> {
    const existing = this.sessions.get(key);
    if (existing) {
      if (options.expectedSessionId !== undefined && existing.id !== options.expectedSessionId) throw new Error('Scheduled conversation identity changed');
      const existingIsSubagent = metadataIsSubagent(existing.metadata);
      const requestedCwd = options.cwd ? resolve(options.cwd) : undefined;
      if (options.preserveProject && requestedCwd && resolveProjectDirectory(existing.cwd) !== resolveProjectDirectory(requestedCwd)) {
        throw new ValidationError("session_id", "belongs to another workspace; choose a separate session", key);
      }
      if (
        existingIsSubagent &&
        requestedCwd &&
        sessionProjectDirectory(existing) !== requestedCwd
      ) {
        throw new ValidationError(
          "session_id",
          "belongs to a subagent history from a different project",
          key,
        );
      }
      // Re-opening a loaded chat is not conversation activity. lastActive is
      // the latest-message clock (session.list/active_list report it as
      // such); bumping it here made a merely clicked chat jump to the top
      // of every client's list and claim "now".
      if (agentId && agentId !== existing.agentId) {
        if (existing.activeTurnId || existing.turnCount > 0 || existing.messages.length > 0) {
          throw new ValidationError(
            "agent_preset",
            `session '${existing.id}' has already started; its agent preset is fixed`,
            agentId,
          );
        }
        existing.agentId = agentId;
        existing.workspace = workspaceFor(this.workspaceRoot, agentId);
      }
      if (requestedCwd && !existingIsSubagent) {
        existing.cwd = requestedCwd;
      }
      if (options.model) {
        // An explicit model on reopen is the caller choosing for this session,
        // so it pins: a later global reload must not undo it.
        existing.model = options.model;
        existing.modelPinned = true;
      }
      applySystemPromptAddendum(existing, options.systemPromptAddendum);
      this.touchSession(key);
      return existing;
    }

    const cwd = resolve(options.cwd ?? this.currentProjectDirectory);
    const transcriptId = options.resumeSessionId ?? key;
    const shouldResume = options.resume ?? looksLikeSessionId(transcriptId);
    if (shouldResume && [...this.sessions.values()].some(session => session.id === transcriptId && session.activeTurnId)) {
      throw new ValidationError(
        "session_id",
        "is still running a turn under another connection; wait for it to finish before resuming it here",
        key,
      );
    }
    if (shouldResume && isSubagentConversationActive(transcriptId)) {
      throw new ValidationError(
        "session_id",
        "is still owned by a running subagent; wait for it to finish before resuming its history",
        key,
      );
    }
    const loadResult = shouldResume
      ? await this.transcriptStore.loadResult(transcriptId, {
          currentProjectDirectory: cwd,
          workspaceRoot: this.workspaceRoot,
        })
      : { kind: "missing" } as const;
    if (options.resume === true && loadResult.kind === "missing") {
      throw new ValidationError(
        "session_id",
        "saved conversation is missing; use /resume to choose an existing conversation or /new to start one",
        key,
      );
    }
    if (options.resume === true && loadResult.kind === "corrupt") {
      throw new ValidationError(
        "session_id",
        "persisted transcript is corrupt or unreadable",
        key,
      );
    }
    const transcript = loadResult.kind === "loaded" ? loadResult.transcript : undefined;
    if (
      transcript &&
      resolveProjectDirectory(transcriptProjectDirectory(transcript)) !== resolveProjectDirectory(cwd)
    ) {
      const kind = transcriptIsSubagent(transcript)
        ? "subagent history"
        : "main session";
      throw new ValidationError(
        "session_id",
        `belongs to a ${kind} from a different project`,
        key,
      );
    }
    if (options.expectedSessionId !== undefined && transcript?.sessionId !== options.expectedSessionId) throw new Error('Scheduled conversation is missing or its identity changed');
    let effectiveTranscript = transcript;
    let session = effectiveTranscript
      ? sessionFromTranscript(
          effectiveTranscript,
          key,
          options.model ?? this.model(),
          this.workspaceRoot,
          stringValue(this.runtimeSettings.permission_mode),
        )
      : freshSession(
          key,
          agentId ?? "default",
          cwd,
          options.model ?? this.model(),
          this.workspaceRoot,
          // An explicit model at creation is the caller choosing for this
          // session — a background prompt inheriting its parent's model, for
          // instance — so it pins against later default changes.
          options.model !== undefined,
        );
    // A live copy of the same persisted id may still be registered under a
    // stale key (for example a `tui:` slot that predates a resume). Two
    // in-memory sessions sharing one id race on every save — flushSessions
    // persists both concurrently and the stale copy silently overwrites
    // newer history — so fold the live copy in before registering this one.
    //
    // The scan alone is check-then-act across the awaits below, so a second
    // concurrent opener of the same id would also observe "no duplicate" and
    // register a second live copy. Claim the resolved id synchronously first;
    // a concurrent opener of another key folds into a deterministic typed
    // error instead of racing.
    if (!effectiveTranscript && this.runtimeSettings.provider_profile && session.model === this.model()) {
      session.metadata.provider_profile = this.runtimeSettings.provider_profile;
      session.modelPinned = true;
    }
    const claimant = this.sessionIdClaims.get(session.id);
    if (claimant !== undefined && claimant !== key) {
      throw new ValidationError(
        "session_id",
        "is already being opened for another session key; retry once that open settles",
        key,
      );
    }
    this.sessionIdClaims.set(session.id, key);
    // Held in a const: the duplicate-fold path may rebuild `session` from a
    // reloaded transcript, and the release must always target the claimed id.
    const claimedId = session.id;
    try {
      const duplicate = [...this.sessions.entries()].find(
        ([otherKey, other]) => otherKey !== key && other.id === session.id,
      );
      if (duplicate) {
        const [otherKey, other] = duplicate;
        if (other.activeTurnId) {
          throw new ValidationError(
            "session_id",
            "is still running a turn under another connection; wait for it to finish before resuming it here",
            key,
          );
        }
        // The live copy can hold state newer than the transcript loaded above
        // (idle steers, title or mode edits); persist it before dropping the
        // stale key, then re-read so the adopted session loses nothing.
        await this.saveSession(other);
        // The save awaited above is exactly the window in which a submit on
        // the stale key can be admitted (its admission guard only checks
        // abortControllers, and activeTurnId is set only after submitTurn's
        // own openSession await). Re-check before evicting: evicting now
        // would abort a turn that already emitted turn_begin to its client.
        if (other.activeTurnId) {
          throw new ValidationError(
            "session_id",
            "is still running a turn under another connection; wait for it to finish before resuming it here",
            key,
          );
        }
        // Live subagents belong to `other.id`: calling evictSession(otherKey)
        // would invoke onSessionEvict(other.id) and kill every running child.
        // Re-key the live session object in place instead so subagents and
        // in-memory state stay attached seamlessly.
        if (this.hasRunningSubagents(other.id)) {
          this.options.refreshSubagents?.(other);
          const migrated: DaemonSession = { ...other, sessionKey: key };
          this.sessions.delete(otherKey);
          this.sessions.set(key, migrated);
          return migrated;
        }
        this.evictSession(otherKey);
        const reloaded = await this.transcriptStore.load(transcriptId, {
          currentProjectDirectory: cwd,
          workspaceRoot: this.workspaceRoot,
        });
        if (reloaded) {
          effectiveTranscript = reloaded;
          session = sessionFromTranscript(
            reloaded,
            key,
            options.model ?? this.model(),
            this.workspaceRoot,
          );
        }
      }
      // evictSession must remain synchronous for callers such as channel reset,
      // but its owner disposal is asynchronous. Do not expose a replacement
      // session with the same persisted id until that disposal has settled: a
      // late disposeOwner(id) could otherwise include commands the replacement
      // starts after openSession returns.
      await this.awaitBackgroundOwnerCleanup(session.id);
      const releaseSubagentClaim = effectiveTranscript && transcriptIsSubagent(effectiveTranscript)
        ? claimDirectSubagentConversation(effectiveTranscript.sessionId)
        : undefined;
      applySystemPromptAddendum(session, options.systemPromptAddendum);
      if (effectiveTranscript) {
        const liveIds = this.options.liveSubagentIds?.();
        const saved = session.metadata.xerxes_subagent_snapshots_v1;
        if (liveIds && Array.isArray(saved)) {
          const live = new Set(liveIds);
          session.metadata.xerxes_subagent_snapshots_v1 = saved.map((value: unknown) => {
            if (!value || typeof value !== "object"
              || !("id" in value) || typeof value.id !== "string"
              || !("status" in value) || typeof value.status !== "string"
              || live.has(value.id) || !["running", "pending", "queued"].includes(value.status)) return value;
            return {
              ...value, status: "interrupted", queue_size: 0,
              error: "The previous worker is no longer owned by this daemon. Retry the agent to continue.",
            };
          });
        }
        // A goal reloaded from disk keeps saying what it is, but this process
        // has not been told to keep driving it unattended. Continuation is
        // re-armed by an explicit goal call, never by the act of reopening a
        // session — otherwise merely listing history could restart an
        // objective that a person had walked away from.
        disarmGoal(session.id);
      }
      this.sessions.set(key, session);
      this.sessionsById.set(session.id, session);
      this.touchSession(key);
      if (releaseSubagentClaim) this.directSubagentClaims.set(key, releaseSubagentClaim);
      if (this.maxLoadedSessions > 0 && this.sessions.size > this.maxLoadedSessions) {
        void this.evictIdleSessions().catch(() => undefined);
      }
      // SessionStart hook (Claude Code parity): fired once per process for a
      // newly opened session, with `resumed` distinguishing a fresh session
      // from one reloaded from disk. Observer-only; failures are isolated by
      // the HookRunner.
      const hooks = this.options.hookRunnerForSession?.(session) ?? this.options.hookRunner;
      if (hooks?.hasHooks("on_session_start")) {
        void hooks.run("on_session_start", {
          cwd: session.cwd,
          resumed: effectiveTranscript !== undefined,
          session_id: session.id,
        });
      }
      return session;
    } finally {
      if (this.sessionIdClaims.get(claimedId) === key) {
        this.sessionIdClaims.delete(claimedId);
      }
    }
  }

  settings(): JsonRpcPayload {
    return { ...this.runtimeSettings };
  }

  reload(overrides: JsonRpcPayload = {}): JsonRpcPayload {
    if (overrides.reflection !== undefined && overrides.reflection !== null
      && !['goals', 'all', 'off'].includes(String(overrides.reflection))) {
      throw new ValidationError('reflection', 'must be goals, all or off', overrides.reflection);
    }
    for (const [key, value] of Object.entries(overrides)) {
      if (value === undefined || value === "") {
        continue;
      }
      if (value === null) {
        delete this.runtimeSettings[key];
        continue;
      }
      this.runtimeSettings[key] = value;
    }
    if (this.options.turnRunnerFactory) {
      this.turnRunner =
        this.options.turnRunnerFactory(this.runtimeSettings) ??
        new EchoTurnRunner();
      if (this.swarmHooks) {
        this.turnRunner.attachSwarmHooks?.(this.swarmHooks);
      }
    }
    for (const [key, session] of this.sessions.entries()) {
      // A session with a turn in flight captured its model at turn start; the
      // in-flight turn still runs (and saves) with the old one. Defer the
      // default swap to that turn's settle edge so the save keeps recording
      // the model that actually produced the history.
      if (session.activeTurnId) {
        this.pendingDefaultSessions.add(key);
        continue;
      }
      this.applyDefaultSettings(session);
    }
    return this.status();
  }

  private applyDefaultSettings(session: DaemonSession): void {
    const model = this.model();
    // Only untouched sessions (or sessions with no model configured yet) that
    // are not bound to an external ACP runtime follow the global default.
    const hasPinnedWork =
      Boolean(session.model) && (
        session.messages.length > 0
        || session.turnCount > 0
        || Boolean(stringValue(session.metadata.provider_profile))
      );
    const hasExternalAcp =
      isRecord(session.metadata.acp_binding)
      && stringValue(session.metadata.acp_binding.transport) !== "native"
      && Boolean(stringValue(session.metadata.acp_binding.agent_id))
      && stringValue(session.metadata.acp_binding.agent_id) !== "xerxes";
    if (!session.modelPinned && !hasPinnedWork && !hasExternalAcp) {
      const modelDelta = contextDeltaFor(session.model, model, Date.now(), "model");
      if (modelDelta) appendContextDelta(session.metadata, modelDelta);
      session.model = model;
    }
    if (!session.reasoningPinned && !Object.hasOwn(session.metadata, LOCAL_PROVIDER_BINDING)) {
      const effort = stringValue(this.runtimeSettings.reasoning_effort);
      if (effort) {
        const effortDelta = contextDeltaFor(session.reasoningEffort, effort, Date.now(), "reasoning");
        if (effortDelta) appendContextDelta(session.metadata, effortDelta);
        session.reasoningEffort = effort;
      }
    }
    if (!session.permissionPinned) {
      const permission = stringValue(this.runtimeSettings.permission_mode);
      if (permission) {
        const permissionDelta = contextDeltaFor(session.permissionMode, permission, Date.now(), "permission");
        if (permissionDelta) appendContextDelta(session.metadata, permissionDelta);
        session.permissionMode = permission;
      }
    }
  }

  async selectSessionAgent(
    sessionKey: string,
    agentId: string,
  ): Promise<DaemonSession | undefined> {
    const session = this.sessions.get(sessionKey);
    if (!session) return undefined;
    if (session.activeTurnId || session.turnCount > 0 || session.messages.length > 0) {
      throw new ValidationError(
        "agent_preset",
        `session '${session.id}' has already started; its agent preset is fixed`,
        agentId,
      );
    }
    const chosen = agentId.trim();
    if (!chosen) return session;
    session.agentId = chosen;
    session.workspace = workspaceFor(this.workspaceRoot, chosen);
    session.lastActive = Date.now();
    return session;
  }

  async setSessionMode(
    sessionKey: string,
    mode: string,
    planMode?: boolean,
  ): Promise<DaemonSession | undefined> {
    const session = this.sessions.get(sessionKey);
    if (!session) {
      return undefined;
    }
    const normalized = normalizeInteractionMode(mode, planMode ?? false);
    return this.serializeSessionWrite(session, async () => {
      if (this.sessions.get(sessionKey) !== session) throw new Error('The task changed before mode could be saved. Reopen the task and retry.');
      const changedAt = Date.now();
      const modeDelta = contextDeltaFor(session.interactionMode, normalized, changedAt, "interaction-mode");
      const staged = { ...session, metadata: { ...session.metadata }, interactionMode: normalized,
        planMode: planMode ?? normalized === "plan", lastActive: changedAt };
      if (modeDelta) appendContextDelta(staged.metadata, modeDelta);
      try { await this.writeSession(staged); }
      catch (cause) {
        throw new Error('Could not save mode. The previous mode is unchanged. Check session storage permissions and free space, then retry.', { cause });
      }
      session.interactionMode = staged.interactionMode;
      session.planMode = staged.planMode;
      session.lastActive = Math.max(session.lastActive, changedAt);
      if (staged.transcriptGeneration !== undefined) session.transcriptGeneration = staged.transcriptGeneration;
      if (staged.persistedMessageCount !== undefined) session.persistedMessageCount = staged.persistedMessageCount;
      if (modeDelta) appendContextDelta(session.metadata, modeDelta);
      this.options.onSessionModeChange?.(session.id, normalized);
      return session;
    });
  }

  async setSessionModel(
    sessionKey: string,
    model: string,
    providerProfile?: string,
    localProviderProfile?: string,
  ): Promise<DaemonSession | undefined> {
    const session = this.sessions.get(sessionKey);
    if (!session) {
      return undefined;
    }
    const chosen = model.trim();
    if (!chosen) {
      return session;
    }
    return this.serializeSessionWrite(session, async () => {
      if (this.sessions.get(sessionKey) !== session) throw new Error('The task changed before model could be saved. Reopen the task and retry.');
      const changedAt = Date.now();
      const modelDelta = contextDeltaFor(session.model, chosen, changedAt, "model");
      const staged = { ...session, metadata: { ...session.metadata }, model: chosen, modelPinned: true, lastActive: changedAt };
      if (modelDelta) appendContextDelta(staged.metadata, modelDelta);
      if (providerProfile !== undefined) staged.metadata.provider_profile = providerProfile;
      if (localProviderProfile !== undefined) staged.metadata.local_provider_profile = localProviderProfile;
      try { await this.writeSession(staged); }
      catch (cause) {
        throw new Error('Could not save model. The previous model is unchanged. Check session storage permissions and free space, then retry.', { cause });
      }
      session.model = chosen;
      if (providerProfile !== undefined) session.metadata.provider_profile = providerProfile;
      if (localProviderProfile !== undefined) session.metadata.local_provider_profile = localProviderProfile;
      // Pin only the committed choice; failed storage cannot change routing.
      session.modelPinned = true;
      session.lastActive = Math.max(session.lastActive, changedAt);
      if (staged.transcriptGeneration !== undefined) session.transcriptGeneration = staged.transcriptGeneration;
      if (staged.persistedMessageCount !== undefined) session.persistedMessageCount = staged.persistedMessageCount;
      if (modelDelta) appendContextDelta(session.metadata, modelDelta);
      return session;
    });
  }

  async setSessionReasoning(
    sessionKey: string,
    effort: string,
  ): Promise<DaemonSession | undefined> {
    const session = this.sessions.get(sessionKey);
    if (!session) {
      return undefined;
    }
    const chosen = effort.trim();
    if (!chosen) {
      return session;
    }
    return this.serializeSessionWrite(session, async () => {
      if (this.sessions.get(sessionKey) !== session) throw new Error('The task changed before reasoning could be saved. Reopen the task and retry.');
      // Stage the choice privately. A pending or rejected write must not affect
      // a running turn, status readers, another setting change or a later flush.
      const changedAt = Date.now();
      const effortDelta = contextDeltaFor(session.reasoningEffort, chosen, changedAt, "reasoning");
      const staged = { ...session, metadata: { ...session.metadata }, reasoningEffort: chosen, reasoningPinned: true, lastActive: changedAt };
      if (effortDelta) appendContextDelta(staged.metadata, effortDelta);
      try { await this.writeSession(staged); }
      catch (cause) {
        throw new Error('Could not save reasoning. The previous effort is unchanged. Check session storage permissions and free space, then retry.', { cause });
      }
      session.reasoningEffort = chosen;
      session.reasoningPinned = true;
      session.lastActive = Math.max(session.lastActive, changedAt);
      if (staged.transcriptGeneration !== undefined) session.transcriptGeneration = staged.transcriptGeneration;
      if (staged.persistedMessageCount !== undefined) session.persistedMessageCount = staged.persistedMessageCount;
      // Preserve unrelated metadata changes made while storage was pending.
      if (effortDelta) appendContextDelta(session.metadata, effortDelta);
      return session;
    });
  }

  async setSessionPermissionMode(
    sessionKey: string,
    mode: string,
  ): Promise<DaemonSession | undefined> {
    const session = this.sessions.get(sessionKey);
    if (!session) {
      return undefined;
    }
    const chosen = mode.trim();
    if (!chosen) {
      return session;
    }
    return this.serializeSessionWrite(session, async () => {
      if (this.sessions.get(sessionKey) !== session) throw new Error('The task changed before permissions could be saved. Reopen the task and retry.');
      const changedAt = Date.now();
      const permissionDelta = contextDeltaFor(session.permissionMode, chosen, changedAt, "permission");
      const staged = { ...session, metadata: { ...session.metadata }, permissionMode: chosen, permissionPinned: true, lastActive: changedAt };
      if (permissionDelta) appendContextDelta(staged.metadata, permissionDelta);
      try { await this.writeSession(staged); }
      catch (cause) {
        throw new Error('Could not save permissions. The previous policy is unchanged. Check session storage permissions and free space, then retry.', { cause });
      }
      session.permissionMode = chosen;
      session.permissionPinned = true;
      session.lastActive = Math.max(session.lastActive, changedAt);
      if (staged.transcriptGeneration !== undefined) session.transcriptGeneration = staged.transcriptGeneration;
      if (staged.persistedMessageCount !== undefined) session.persistedMessageCount = staged.persistedMessageCount;
      if (permissionDelta) appendContextDelta(session.metadata, permissionDelta);
      return session;
    });
  }

  async setSessionUltra(
    sessionKey: string,
    enabled: boolean,
  ): Promise<DaemonSession | undefined> {
    const session = this.sessions.get(sessionKey);
    if (!session) {
      return undefined;
    }
    // In-memory flip only: no persistence call, matching the field's
    // wire-format contract (ultraMode never crosses the session store, so
    // a daemon restart always starts sessions with ultra mode off).
    session.ultraMode = enabled;
    session.lastActive = Date.now();
    return session;
  }

  sessionStatus(sessionKey: string): DaemonSession | undefined {
    const session = this.sessions.get(sessionKey);
    if (session) {
      this.touchSession(sessionKey);
      this.options.refreshSubagents?.(session);
    }
    return session;
  }

  sessionById(sessionId: string): DaemonSession | undefined {
    return this.sessionsById.get(sessionId);
  }

  lspSettings(): LspSettingsView | undefined { return this.options.lspSettings?.(); }

  async saveLspSettings(request: unknown, signal?: AbortSignal): Promise<LspSettingsView | undefined> {
    return this.options.saveLspSettings?.(request, signal);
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
    if (!session) return undefined;
    // A running turn keeps the tools of the runner it started on even after
    // a reload swapped this.turnRunner; report what that turn can call.
    const runner = this.inFlightTurnRunners.get(session.id) ?? this.turnRunner;
    return runner.toolInventory?.(session);
  }

  inspectHooks(sessionKey: string): WorkspaceHookInspection | undefined {
    const session = this.sessionStatus(sessionKey);
    if (!session) return undefined;
    const runner = this.options.hookRunnerForSession?.(session) ?? this.options.hookRunner;
    return runner ? inspectWorkspaceHooks(runner) : undefined;
  }

  async shutdown(): Promise<void> {
    this.shutdownPromise ??= Promise.allSettled([
      Promise.resolve().then(() => this.options.shutdown?.()),
      Promise.resolve().then(() => this.options.backgroundCommands?.disposeAll()),
    ]).then((results) => {
      const failures = results
        .filter((result): result is PromiseRejectedResult => result.status === "rejected")
        .map((result) => result.reason);
      if (failures.length === 1) throw failures[0];
      if (failures.length > 1) {
        throw new AggregateError(failures, "Daemon runtime shutdown cleanup failed");
      }
    });
    try {
      await this.shutdownPromise;
    } finally {
      for (const release of this.directSubagentClaims.values()) release();
      this.directSubagentClaims.clear();
    }
  }

  steerTurn(sessionKey: string, content: string, images: readonly TurnImage[] = [], author?: SteerAuthor): boolean {
    const session = this.sessions.get(sessionKey);
    const cleaned = content.trim();
    if (!session || (!cleaned && !images.length)) {
      return false;
    }
    // Text-only steers stay plain strings: the queue, the steer_applied echo
    // and every existing consumer keep their shape.
    const steer: SteerInput = images.length || author
      ? { text: cleaned, images: imageUrlContentParts(images), ...(author ? { author } : {}) }
      : cleaned;
    if (this.abortControllers.has(sessionKey)) {
      const queue = this.steerQueues.get(sessionKey) ?? [];
      if (queue.length >= MAX_ACTIVE_TURN_STEERS) {
        return false;
      }
      queue.push(steer);
      this.steerQueues.set(sessionKey, queue);
      // Wake any blocking wait so the steer reaches this turn's next round.
      this.steerWakeController(sessionKey).abort(new Error("Steer received"));
      return true;
    }
    session.messages.push({ ...steerMessage("[steer from user]", steer)! });
    session.lastActive = Date.now();
    return true;
  }

  status(): JsonRpcPayload {
    const inventory = this.options.statusInventory?.() ?? {};
    const sampling = Object.fromEntries(
      [
        "frequency_penalty",
        "max_tokens",
        "min_p",
        "presence_penalty",
        "repetition_penalty",
        "temperature",
        "thinking_budget",
        "top_k",
        "top_p",
      ].flatMap((key) => {
        const value = optionalFiniteNumber(this.runtimeSettings[key]);
        return value === undefined ? [] : [[key, value]];
      }),
    );
    return {
      ok: Boolean(this.model()),
      model: this.model(),
      base_url: stringValue(this.runtimeSettings.base_url),
      provider: stringValue(this.runtimeSettings.provider),
      permission_mode:
        stringValue(this.runtimeSettings.permission_mode) || DEFAULT_PERMISSION_MODE,
      ...sampling,
      ...(typeof this.runtimeSettings.thinking === "boolean"
        ? { thinking: this.runtimeSettings.thinking }
        : {}),
      ...(typeof this.runtimeSettings.responses_api === "boolean"
        ? { responses_api: this.runtimeSettings.responses_api }
        : {}),
      ...(typeof this.runtimeSettings.auto_title === "boolean"
        ? { auto_title: this.runtimeSettings.auto_title }
        : {}),
      // Parsed, so config.json may say "60%", 0.6, "400k" or "off".
      ...(optionalCompactionThreshold(this.runtimeSettings.auto_compact_threshold) ===
        undefined
        ? {}
        : {
          auto_compact_threshold: optionalCompactionThreshold(
            this.runtimeSettings.auto_compact_threshold,
          ),
        }),
      ...Object.fromEntries(
        ["debug", "fast_mode", "nudge", "verbose"].flatMap((key) =>
          typeof this.runtimeSettings[key] === "boolean"
            ? [[key, this.runtimeSettings[key]]]
            : [],
        ),
      ),
      reflection: this.runtimeSettings.reflection === 'goals' || this.runtimeSettings.reflection === 'off' ? this.runtimeSettings.reflection : 'all',
      tools: inventoryCount(inventory.tools),
      skills: inventoryCount(inventory.skills),
      ...(inventory.activeSubagents === undefined
        ? {}
        : { active_subagents: inventoryCount(inventory.activeSubagents) }),
      // Unset means no effort is sent and the provider's default applies —
      // not "off", which most models do not even offer.
      reasoning_effort:
        stringValue(this.runtimeSettings.reasoning_effort),
      pid: process.pid,
      daemon_protocol: DAEMON_PROTOCOL_VERSION,
      daemon_build_id: this.options.buildId ?? BUN_DAEMON_BUILD_ID,
      channels: [],
      runtime: "bun-typescript",
      session_count: this.sessions.size,
    };
  }

  async submitTurn(
    sessionKey: string,
    text: string,
    emit: (event: DaemonEvent) => void,
    options: SubmitTurnOptions = {},
  ): Promise<void> {
    options.signal?.throwIfAborted();
    if (options.origin !== undefined && !['human', 'schedule', 'monitor', 'agent'].includes(options.origin)) throw new Error('Invalid turn origin');
    if (options.origin && options.origin !== 'human' && options.goalRound !== undefined) throw new Error('Background turn cannot claim goal-round authority');
    if (this.abortControllers.has(sessionKey)) {
      throw new Error("A turn is already active for this session");
    }
    // Admission in submitTurnOwned is synchronous up to registering ownership.
    const pending = this.submitTurnOwned(sessionKey, text, emit, options);
    const controller = this.abortControllers.get(sessionKey);
    const cancel = (): void => {
      // Use the complete cancellation path (children and goal authority too),
      // but never cancel a replacement turn that now owns this session key.
      if (controller && this.abortControllers.get(sessionKey) === controller) {
        this.cancelTurn(sessionKey);
      }
    };
    options.signal?.addEventListener("abort", cancel, { once: true });
    if (options.signal?.aborted) cancel();
    try {
      await pending;
    } finally {
      options.signal?.removeEventListener("abort", cancel);
    }
  }

  private async submitTurnOwned(
    sessionKey: string,
    text: string,
    emit: (event: DaemonEvent) => void,
    options: SubmitTurnOptions,
  ): Promise<void> {
    // Admission begins before session loading and other asynchronous setup.
    // Otherwise cancelTurn observes no controller in that window and the
    // supposedly stopped request proceeds to launch once setup resolves.
    if (this.abortControllers.has(sessionKey)) {
      throw new Error("A turn is already active for this session");
    }
    const controller = new AbortController();
    this.abortControllers.set(sessionKey, controller);
    let session: DaemonSession;
    try {
      session = await this.openSession(sessionKey);
    } catch (error) {
      if (this.abortControllers.get(sessionKey) === controller) {
        this.abortControllers.delete(sessionKey);
      }
      throw error;
    }
    if (controller.signal.aborted) {
      session.status = "idle";
      session.cancelRequested = true;
      session.lastActive = Date.now();
      if (this.abortControllers.get(sessionKey) === controller) {
        this.abortControllers.delete(sessionKey);
      }
      // A cancel landing during setup still owes the client a terminal event.
      // The initialize-eviction and disconnect races admit a turn and then
      // abort it before turn_begin; returning silently left the submitter
      // waiting for a turn_end that never came, so the TUI showed an
      // eternally in-flight prompt. Match the cancelled-turn vocabulary the
      // post-setup abort path below uses. `unstarted` is additive wire
      // vocabulary marking that no assistant content (indeed, no turn_begin)
      // ever existed for this submission, so clients must not synthesize an
      // empty assistant row from it.
      emit({
        type: "turn_end",
        payload: { cancelled: true, unstarted: true, session_id: session.id },
      });
      return;
    }

    session.status = "working";
    session.cancelRequested = false;
    session.activeTurnId = newSessionId();
    session.lastActive = Date.now();
    // Once a task starts working with a model, pin it (and its resolved
    // provider profile) to the session so global default changes or restarts
    // can never silently switch models or providers mid-conversation.
    if (session.model) {
      session.modelPinned = true;
    }
    if (
      !session.metadata.provider_profile
      && typeof this.runtimeSettings.provider_profile === "string"
      && this.runtimeSettings.provider_profile.trim()
      && session.model === this.model()
    ) {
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
    delete session.inflightSteers;
    session.inflightAssistant = "";
    session.inflightStartedAt = Date.now();
    delete session.inflightThinking;
    delete session.inflightTools;
    delete session.inflightTodoResult;
    // Every event produced by this turn must retain its owning session. One
    // TUI connection can keep multiple native sessions alive and switch the
    // foreground tab while an earlier turn is still streaming; unscoped text,
    // tool, approval, or usage events would otherwise be applied to whichever
    // session happens to be visible when they arrive.
    const emitSessionEvent = (event: DaemonEvent): void => {
      if (event.type === 'status_update') outcomeReason = turnOutcomeReason(event.payload.stop_reason) ?? outcomeReason;
      // Recorded for BOTH state-management modes: a runner-managed session
      // only synchronizes session.messages at turn end, and this trail is
      // what a mid-turn session.open replays as the turn's work so far.
      recordInflightTrail(session, event);
      emit({
        ...event,
        payload: { ...event.payload, session_id: session.id },
      });
    };
    const processed = await processAtMentions(text, session.cwd);
    if (controller.signal.aborted) {
      session.status = "idle";
      session.activeTurnId = "";
      session.lastActive = Date.now();
      emitSessionEvent({
        type: "turn_end",
        payload: { cancelled: true },
      });
      if (this.abortControllers.get(sessionKey) === controller) {
        this.abortControllers.delete(sessionKey);
      }
      return;
    }
    const providerText = processed.enhancedMessage;
    const images = options.images ?? [];
    // Attachments ride the same ContentPart channel the provider mappings
    // already understand; plain-text turns keep their string content so
    // legacy transcripts and downstream string consumers are untouched.
    const providerContent =
      images.length > 0
        ? [{ type: "text" as const, text: providerText }, ...imageUrlContentParts(images)]
        : providerText;
    if (!runnerManagesState) {
      session.messages.push({
        role: "user",
        content: providerContent,
        ...(displayText === providerText && !images.length ? {} : { text: displayText }),
        ...(options.origin === "agent" ? { origin: "agent" } : {}),
        ...(options.actor ? { xerxes_actor: options.actor } : {}),
      });
      session.turnCount += 1;
      // The transcript is rewritten once, in this turn's `finally`. A crash
      // before that boundary would otherwise lose the prompt outright, so the
      // journal carries it until the next full save subsumes it.
      const index = session.messages.length - 1;
      const message = session.messages[index];
      if (message) this.messageJournal(session.id, session.cwd)(message, index);
    }
    const eventImages = options.images?.length ? imageUrlContentParts(options.images).map((part) => part.image_url.url) : undefined;
    const inlineEventImages = eventImages && eventImages.reduce((sum, url) => sum + Buffer.byteLength(url, "utf8"), 0) <= 180 * 1024
      ? eventImages
      : undefined;
    emitSessionEvent({
      type: "turn_begin",
      payload: {
        turn_id: session.activeTurnId,
        text: displayText,
        ...(options.images?.length ? { image_count: options.images.length } : {}),
        ...(inlineEventImages ? { images: inlineEventImages } : {}),
        // A harness-written prompt (goal round, monitor, schedule) is shown
        // as a marker, not as something the user said.
        ...(options.goalRound !== undefined ? { origin: "goal", goal_round: options.goalRound }
          : options.origin && options.origin !== "human" ? { origin: options.origin } : {}),
        ...(options.actor ? { author: authorSummary(options.actor) } : {}),
        ...(processed.mentionedFiles.length
          ? { mentioned_files: processed.mentionedFiles }
          : {}),
      },
    });

    const releaseInteractions = this.options.interactions?.bind(
      session.id,
      emitSessionEvent,
    );
    const afterTurn: Array<() => void> = [];
    this.inFlightTurnRunners.set(session.id, turnRunner);
    try {
      for await (const event of turnRunner.run(
        session,
        providerText,
        controller.signal,
        {
          // Clients show a steer as queued until it is applied; this is the
          // moment it is (a goal round can run for hours before turn_end).
          drainSteer: (boundary) => {
            const live = this.drainSteers(sessionKey);
            // The final boundary ends the turn: durable attributed steers wait for the continuation.
            const queued = boundary === "final" ? [] : options.pullQueuedSteers?.() ?? [];
            const drained = queued.length ? [...live, ...queued] : live;
            if (drained.length) {
              const appliedTexts = drained.map(steerText);
              const recorded = appliedTexts
                .map(entry => entry.trim())
                .filter(Boolean)
                .map(entry => ({ text: entry }));
              if (recorded.length > 0) {
                session.inflightSteers = [...(session.inflightSteers ?? []), ...recorded];
              }
              emitSessionEvent({ type: "steer_applied", payload: { contents: appliedTexts, count: drained.length } });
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
        },
      )) {
        emitSessionEvent(event);
        if (!runnerManagesState) {
          updateFallbackSession(session, event, assistantParts, thinkingParts);
        }
      }
    } catch (error) {
      outcomeReason = controller.signal.aborted ? 'aborted' : 'turn_failed';
      emitSessionEvent({
        type: "notification",
        payload: { level: "error", message: errorMessage(error) },
      });
    } finally {
      // Released first: the runner has synchronized session.messages by now,
      // and a throw from the awaited settle work below must not pin a
      // superseded runner (and its per-session state) until the next turn.
      // Only this turn's own entry; a replacement turn may own the slot.
      if (this.inFlightTurnRunners.get(session.id) === turnRunner) this.inFlightTurnRunners.delete(session.id);
      if (!runnerManagesState && assistantParts.length) {
        session.messages.push({
          role: "assistant",
          content: assistantParts.join(""),
          ...(thinkingParts.length ? { thinking: thinkingParts.join("") } : {}),
        });
      }
      // A late cancel may stop children, but cannot rewrite a terminal native
      // result already emitted before teardown/persistence.
      outcomeReason ??= controller.signal.aborted ? 'aborted' : undefined;
      let lastMessage = session.messages.findLast(message => readTurnOutcome(message.turn_outcome)?.turn_id === session.activeTurnId) ?? session.messages.at(-1);
      if (runnerManagesState && outcomeReason && session.turnCount === turnCountBefore) {
        // Setup can fail before a native runner enters its stream loop. Keep
        // the submitted prompt and its outcome, never relabel the prior turn.
        lastMessage = { role: 'user', content: providerContent, ...(displayText === providerText ? {} : { text: displayText }),
          ...(options.origin === 'agent' ? { origin: 'agent' } : {}), ...(options.actor ? { xerxes_actor: options.actor } : {}) };
        session.messages.push(lastMessage);
        if (session.turnCount === turnCountBefore) session.turnCount++;
      }
      if (lastMessage && outcomeReason) lastMessage.turn_outcome = { version: 1, reason: outcomeReason, turn_id: session.activeTurnId };
      // Runners without an explicit terminal reason remain unknown. Never
      // infer successful completion just because the transport became idle.
      const outcome = outcomeReason;
      session.status = "idle";
      session.activeTurnId = "";
      session.lastActive = Date.now();
      // Decisions people made on this turn's permission/question cards ride on the tool
      // messages they unblocked (provider-omitted, see collaboration.ts).
      const withRecords = applyInteractionRecords(session.messages, session.metadata);
      if (withRecords !== session.messages) session.messages = [...withRecords];
      const pendingSteers = this.drainSteers(sessionKey);
      for (const steer of pendingSteers) {
        const saved = steerMessage("[steer from user saved for next turn]", steer);
        if (saved) session.messages.push({ ...saved });
      }
      if (pendingSteers.length) {
        emitSessionEvent({
          type: "notification",
          payload: {
            level: "info",
            message: `Saved ${pendingSteers.length} steer${pendingSteers.length === 1 ? "" : "s"} for the next turn.`,
          },
        });
      }
      // Say out loud what the interrupt reached. It stops the turn only:
      // delegated agents keep running and report to the next turn, so the
      // user is told how many are still at work rather than guessing.
      if (outcome === 'aborted') {
        let running = 0;
        try {
          running = this.options.runningSubagents?.(session.id) ?? 0;
        } catch (error) {
          console.error(`Counting delegated agents of session '${session.id}' failed: ${errorMessage(error)}`);
        }
        if (running > 0) {
          emitSessionEvent({
            type: "notification",
            payload: {
              level: "info",
              message: `Stopped the turn. ${running} agent${running === 1 ? " is" : "s are"} still running.`,
              running_agents: running,
            },
          });
        }
      }
      // Conversation recency is distinct from file-save recency. Compaction,
      // title changes, and shutdown flushes rewrite the transcript without a
      // new message and must not make it look like a new chat in /resume.
      session.metadata.last_message_at = new Date(session.lastActive).toISOString();
      try {
        await this.saveSession(session);
      } catch (error) {
        emitSessionEvent({
          type: "notification",
          payload: {
            level: "error",
            message: `Could not save session: ${errorMessage(error)}`,
          },
        });
      }
      emitSessionEvent({
        type: "turn_end",
        payload: {
          cancelled: outcome ? outcome === 'aborted' : controller.signal.aborted,
          ...(outcome ? { stop_reason: outcome } : {}),
        },
      });
      // A reload() that landed mid-turn deferred the global default swap to
      // this settle edge: the save above already recorded the model that
      // wrote this history, so applying the new defaults here is safe.
      if (this.pendingDefaultSessions.delete(sessionKey)) {
        this.applyDefaultSettings(session);
      }
      delete session.inflightUser;
      delete session.inflightSteers;
      delete session.inflightAssistant;
      delete session.inflightStartedAt;
      delete session.inflightThinking;
      delete session.inflightTools;
      delete session.inflightTodoResult;
      // An evicted session may already have a replacement turn registered;
      // only release the controller this turn actually owns.
      let lateSteers: readonly SteerInput[] = [];
      if (this.abortControllers.get(sessionKey) === controller) {
        this.abortControllers.delete(sessionKey);
        // steerTurn queues while the controller exists, and the drain above
        // ran before the awaited save and turn_end. A steer sent in that
        // window was acknowledged but never applied or saved, and its queued
        // entry made every later goal round refuse to start. Drained in the
        // same tick the controller is released, so any later steer takes the
        // idle path instead.
        lateSteers = this.drainSteers(sessionKey);
        for (const steer of lateSteers) {
          const saved = steerMessage("[steer from user saved for next turn]", steer);
          if (saved) session.messages.push({ ...saved });
        }
      }
      releaseInteractions?.();
      if (lateSteers.length) {
        emitSessionEvent({
          type: "notification",
          payload: {
            level: "info",
            message: `Saved ${lateSteers.length} steer${lateSteers.length === 1 ? "" : "s"} for the next turn.`,
          },
        });
        try {
          await this.saveSession(session);
        } catch (error) {
          emitSessionEvent({
            type: "notification",
            payload: { level: "error", message: `Could not save session: ${errorMessage(error)}` },
          });
        }
      }
      // No await: auxiliary reviews must never delay the terminal event or turn settlement.
      for (const start of afterTurn) {
        try { start(); } catch (error) { console.error('Post-turn work failed:', errorMessage(error)); }
      }
    }
  }

  hasPendingSteer(sessionKey: string): boolean {
    return (this.steerQueues.get(sessionKey)?.length ?? 0) > 0;
  }

  discardPendingSteers(sessionKey: string): number {
    const queued = this.steerQueues.get(sessionKey);
    if (!queued?.length) return 0;
    const count = queued.length;
    this.steerQueues.delete(sessionKey);
    if (this.steerWakes.get(sessionKey)?.signal.aborted) this.steerWakes.delete(sessionKey);
    return count;
  }

  private drainSteers(sessionKey: string): readonly SteerInput[] {
    const queued = this.steerQueues.get(sessionKey) ?? [];
    this.steerQueues.delete(sessionKey);
    // Everything queued is now handed over: later waits block normally again.
    if (this.steerWakes.get(sessionKey)?.signal.aborted) this.steerWakes.delete(sessionKey);
    return queued;
  }

  /** The current wake for one session, created on demand; aborted by a steer. */
  private steerWakeController(sessionKey: string): AbortController {
    let wake = this.steerWakes.get(sessionKey);
    if (!wake) {
      wake = new AbortController();
      this.steerWakes.set(sessionKey, wake);
    }
    return wake;
  }

  private model(): string {
    return stringValue(this.runtimeSettings.model) || this.options.model || "";
  }

  private serializeSessionWrite<T>(session: DaemonSession, operation: () => Promise<T>): Promise<T> {
    const previous = this.sessionWrites.get(session) ?? Promise.resolve();
    // Failure belongs to its caller; it must not poison later retries.
    const pending = previous.catch(() => {}).then(operation);
    this.sessionWrites.set(session, pending);
    const settled = () => { if (this.sessionWrites.get(session) === pending) this.sessionWrites.delete(session); };
    void pending.then(settled, settled);
    return pending;
  }

  private saveSession(session: DaemonSession, mode: 'append' | 'rewrite' = 'append'): Promise<void> {
    // Build the snapshot only when this write starts. Otherwise a flush queued
    // behind a committed setting could overwrite it with an older snapshot.
    return this.serializeSessionWrite(session, () => this.writeSession(session, mode));
  }

  private async writeSession(session: DaemonSession, mode: 'append' | 'rewrite' = 'append'): Promise<void> {
    // A session with no completed exchange must not be persisted: a fresh
    // GUI or daemon session that never sent a message — or a dangling prompt
    // whose turn died before any reply — would otherwise live forever in
    // every listing as a phantom session. In-flight turns still save: this
    // write plus the crash journal are what make a mid-turn crash recoverable.
    if (
      !session.activeTurnId &&
      !transcriptHasHistory({ messages: session.messages, turnCount: session.turnCount, metadata: session.metadata })
    ) {
      return;
    }
    const metadata = { ...session.metadata }
    const forkedFrom = typeof metadata.forked_from === 'string' ? metadata.forked_from : undefined
    const rawWake = metadata[GOAL_WAKE_KEY]
    const rawWakeSessionId = rawWake !== null && typeof rawWake === 'object'
      ? (rawWake as Record<string, unknown>).sessionId
      : undefined
    if (forkedFrom && metadata.parent_session_id === forkedFrom && rawWakeSessionId === forkedFrom) {
      delete metadata.goal_wake
      session.metadata = metadata
    }
    readGoalWake(metadata, session.id)
    const latestTodos = session.inflightTodoResult !== undefined
      ? parseTodoList(session.inflightTodoResult)
      : latestTodosFromExecutions(session.toolExecutions)
    if (latestTodos !== undefined) {
      if (latestTodos.length > 0) {
        metadata.xerxes_todos_v1 = latestTodos
        session.metadata.xerxes_todos_v1 = latestTodos
      } else {
        delete metadata.xerxes_todos_v1
        delete session.metadata.xerxes_todos_v1
      }
    }
    const persistedMetadata: Record<string, unknown> = {
      ...metadata,
      model: session.model,
      // The read-before-edit guard's per-session state rides with the
      // transcript so a resumed session still knows which files the model
      // has current knowledge of. Refreshed on every save, so a daemon
      // restart loses at most the reads of the turn that was in flight.
      [FILE_READS_METADATA_KEY]: fileReadsForMetadata(session.id),
      ...(session.reasoningEffort ? { reasoning_effort: session.reasoningEffort } : {}),
      ...(session.permissionMode ? { permission_mode: session.permissionMode } : {}),
    };
    const fingerprint = computeSessionSaveFingerprint(session, persistedMetadata);
    if (
      mode === "append" &&
      !session.activeTurnId &&
      (session.transcriptGeneration ?? 0) > 0 &&
      fingerprintsEqual(this.savedSessionFingerprints.get(session), fingerprint)
    ) {
      return;
    }
    await this.transcriptStore.save({
      agentId: session.agentId,
      ...(session.apiCallsComplete === undefined
        ? {}
        : { apiCallsComplete: session.apiCallsComplete }),
      cwd: session.cwd,
      extra: session.extra,
      format: "bun-v2",
      generation: session.transcriptGeneration ?? 0,
      interactionMode: session.interactionMode,
      key: session.sessionKey,
      messages: session.messages,
      // Stamped so a later resume can restore the model this history was
      // written with instead of silently adopting whatever the profile last
      // stored, which could be a different provider entirely.
      metadata: persistedMetadata,
      pendingResumeReplays: [],
      planMode: session.planMode,
      schemaVersion: undefined,
      sessionId: session.id,
      thinkingContent: session.thinkingContent,
      toolExecutions: session.toolExecutions,
      ...(session.totalApiCalls === undefined ? {} : { totalApiCalls: session.totalApiCalls }),
      totalInputTokens: session.totalInputTokens,
      totalOutputTokens: session.totalOutputTokens,
      turnCount: session.turnCount,
      ...(session.usageComplete === undefined ? {} : { usageComplete: session.usageComplete }),
      updatedAt: new Date().toISOString(),
      workspace: session.workspace,
    }, {
      mode,
      // A running turn's messages exist only in the journal until its own
      // turn-end save; an idle session's messages include all of them.
      coversEventLog: !session.activeTurnId,
      expectedGeneration: session.transcriptGeneration ?? 0,
      expectedMessageCount: session.persistedMessageCount ?? 0,
      onSavedGeneration: generation => {
        session.transcriptGeneration = generation;
        session.persistedMessageCount = session.messages.length;
      },
    });
    if (!session.activeTurnId && (session.transcriptGeneration ?? 0) > 0) {
      this.savedSessionFingerprints.set(session, {
        ...fingerprint,
        generation: session.transcriptGeneration ?? 0,
      });
    } else {
      this.savedSessionFingerprints.delete(session);
    }
  }
}

interface SessionSaveFingerprint {
  readonly generation: number;
  readonly messagesRef: unknown;
  readonly messagesLen: number;
  readonly firstMsgRef: unknown;
  readonly lastMsgRef: unknown;
  readonly lastMsgJson: string;
  readonly toolExecutionsRef: unknown;
  readonly toolExecutionsLen: number;
  readonly lastToolExecRef: unknown;
  readonly lastToolExecJson: string;
  readonly thinkingRef: unknown;
  readonly thinkingLen: number;
  readonly lastThinking: unknown;
  readonly metadataJson: string;
  readonly extraJson: string;
  readonly scalarsJson: string;
}

function computeSessionSaveFingerprint(
  session: DaemonSession,
  persistedMetadata: Record<string, unknown>,
): SessionSaveFingerprint {
  const mLen = session.messages.length;
  const lastMsg = mLen > 0 ? session.messages[mLen - 1] : undefined;
  const tLen = session.toolExecutions.length;
  const lastToolExec = tLen > 0 ? session.toolExecutions[tLen - 1] : undefined;
  const thLen = session.thinkingContent.length;
  return {
    generation: session.transcriptGeneration ?? 0,
    messagesRef: session.messages,
    messagesLen: mLen,
    firstMsgRef: mLen > 0 ? session.messages[0] : undefined,
    lastMsgRef: lastMsg,
    lastMsgJson: lastMsg === undefined ? "" : JSON.stringify(lastMsg),
    toolExecutionsRef: session.toolExecutions,
    toolExecutionsLen: tLen,
    lastToolExecRef: lastToolExec,
    lastToolExecJson: lastToolExec === undefined ? "" : JSON.stringify(lastToolExec),
    thinkingRef: session.thinkingContent,
    thinkingLen: thLen,
    lastThinking: thLen > 0 ? session.thinkingContent[thLen - 1] : undefined,
    metadataJson: JSON.stringify(persistedMetadata),
    extraJson: JSON.stringify(session.extra),
    scalarsJson: JSON.stringify([
      session.id,
      session.sessionKey,
      session.agentId,
      session.cwd,
      session.workspace,
      session.interactionMode,
      session.planMode,
      session.turnCount,
      session.totalInputTokens,
      session.totalOutputTokens,
      session.totalApiCalls ?? null,
      session.apiCallsComplete ?? null,
      session.usageComplete ?? null,
    ]),
  };
}

function fingerprintsEqual(
  left: SessionSaveFingerprint | undefined,
  right: SessionSaveFingerprint,
): boolean {
  return left !== undefined
    && left.generation === right.generation
    && left.messagesRef === right.messagesRef
    && left.messagesLen === right.messagesLen
    && left.firstMsgRef === right.firstMsgRef
    && left.lastMsgRef === right.lastMsgRef
    && left.lastMsgJson === right.lastMsgJson
    && left.toolExecutionsRef === right.toolExecutionsRef
    && left.toolExecutionsLen === right.toolExecutionsLen
    && left.lastToolExecRef === right.lastToolExecRef
    && left.lastToolExecJson === right.lastToolExecJson
    && left.thinkingRef === right.thinkingRef
    && left.thinkingLen === right.thinkingLen
    && left.lastThinking === right.lastThinking
    && left.metadataJson === right.metadataJson
    && left.extraJson === right.extraJson
    && left.scalarsJson === right.scalarsJson;
}

class EchoTurnRunner implements TurnRunner {
  async *run(
    _session: DaemonSession,
    text: string,
    _signal: AbortSignal,
  ): AsyncGenerator<DaemonEvent> {
    yield {
      type: "text_part",
      payload: { text: `Bun daemon foundation received: ${text}` },
    };
  }
}

function freshSession(
  sessionKey: string,
  agentId: string,
  cwd: string,
  model: string,
  workspaceRoot: string,
  modelPinned = false,
): DaemonSession {
  return {
    id: looksLikeSessionId(sessionKey) ? sessionKey : newSessionId(),
    sessionKey,
    agentId,
    apiCallsComplete: true,
    workspace: workspaceFor(workspaceRoot, agentId),
    cwd,
    extra: {},
    interactionMode: "code",
    lastActive: Date.now(),
    messages: [],
    metadata: {},
    transcriptGeneration: 0,
    persistedMessageCount: 0,
    model,
    modelPinned,
    planMode: false,
    status: "idle",
    thinkingContent: [],
    toolExecutions: [],
    totalApiCalls: 0,
    totalInputTokens: 0,
    totalOutputTokens: 0,
    turnCount: 0,
    usageComplete: true,
    activeTurnId: "",
    cancelRequested: false,
  };
}

function applySystemPromptAddendum(
  session: DaemonSession,
  addendum: string | undefined,
): void {
  if (addendum === undefined) return;
  const text = addendum.trim();
  if (text) {
    session.systemPromptAddendum = text;
    return;
  }
  delete session.systemPromptAddendum;
}

/**
 * Relative strictness of a permission mode, for the resume rule below.
 * Anything unrecognized ranks strictest so an unknown value never loosens.
 */
function permissionStrictness(mode: string): number {
  if (mode === "accept-all") return 0;
  if (mode === "auto") return 1;
  return 2;
}

/**
 * Permission mode to resume a transcript under.
 *
 * Unlike the model and the reasoning effort, a stored permission mode is only
 * honored when it is at least as strict as the current default. Continuity is
 * the goal for the other two, but silently re-granting a looser trust level
 * from a file on disk is not something a resume should be able to do.
 */
function resumedPermissionMode(
  stored: string,
  current: string,
): string | undefined {
  if (!stored) return undefined;
  return permissionStrictness(stored) >= permissionStrictness(current)
    ? stored
    : undefined;
}

function sessionFromTranscript(
  transcript: DaemonTranscript,
  sessionKey: string,
  model: string,
  workspaceRoot: string,
  currentPermissionMode = "",
): DaemonSession {
  const interactionMode = normalizeInteractionMode(
    transcript.interactionMode,
    transcript.planMode,
  );
  const resumedPermission = resumedPermissionMode(
    stringValue(transcript.metadata.permission_mode),
    currentPermissionMode,
  );
  const session: DaemonSession = {
    id: transcript.sessionId,
    sessionKey,
    agentId: transcript.agentId,
    ...(transcript.apiCallsComplete === undefined
      ? {}
      : { apiCallsComplete: transcript.apiCallsComplete }),
    workspace: workspaceFor(workspaceRoot, transcript.agentId),
    cwd: transcript.cwd,
    extra: { ...transcript.extra },
    interactionMode,
    // Resuming/activating a chat does not create a message. Preserve the
    // conversation clock so /resume age remains tied to its latest content.
    lastActive: timestampMillis(
      nonemptyMetadataString(transcript.metadata, "last_message_at") ?? transcript.updatedAt,
    ) || Date.now(),
    messages: transcript.messages.map((message) => ({
      ...message,
      role: stringValue(message.role),
    })),
    metadata: { ...transcript.metadata },
    transcriptGeneration: transcript.generation ?? 0,
    persistedMessageCount: transcript.messages.length,
    // The model this history was written with wins over the current global
    // default: resuming a transcript should continue the conversation on the
    // model that produced it, not silently move it to another provider.
    model: stringValue(transcript.metadata.model) || model,
    modelPinned: Boolean(
      stringValue(transcript.metadata.model)
      || stringValue(transcript.metadata.provider_profile)
      || transcript.messages.length > 0,
    ),
    ...(stringValue(transcript.metadata.reasoning_effort)
      ? {
          reasoningEffort: stringValue(transcript.metadata.reasoning_effort),
          reasoningPinned: true,
        }
      : {}),
    ...(resumedPermission ? { permissionMode: resumedPermission, permissionPinned: true } : {}),
    planMode: interactionMode === "plan",
    status: "idle",
    thinkingContent: [...transcript.thinkingContent],
    toolExecutions: [...transcript.toolExecutions],
    ...(transcript.totalApiCalls === undefined ? {} : { totalApiCalls: transcript.totalApiCalls }),
    totalInputTokens: transcript.totalInputTokens,
    totalOutputTokens: transcript.totalOutputTokens,
    turnCount: transcript.turnCount,
    ...(transcript.usageComplete === undefined ? {} : { usageComplete: transcript.usageComplete }),
    activeTurnId: "",
    cancelRequested: false,
  };
  // Restore the read-before-edit guard's saved state. This belongs to the
  // resume path — a session loaded from disk must know which files the model
  // already read in this conversation, or a restart would force needless
  // re-reads of files the model still holds current knowledge of. Mutates
  // the shared tracker deliberately; every transcript load funnels through
  // here, so both resume sites are covered by construction.
  hydrateFileReadsFromMetadata(transcript.sessionId, transcript.metadata);
  return session;
}

/** Everything a listing row needs, from either a header or a full transcript. */
interface SavedSessionSource {
  readonly agentId: string;
  /** Project directory the transcript ran in — surfaced on every row. */
  readonly cwd: string;
  readonly key: string;
  readonly messageCount: number;
  /** Present only when the row came from a full parse; titles can fall back to it. */
  readonly messages?: readonly RawMessage[];
  readonly metadata: Readonly<Record<string, unknown>>;
  readonly path: string;
  readonly sessionId: string;
  readonly turnCount: number;
  readonly updatedAt: string;
}

/**
 * A transcript whose bytes are not a transcript at all.
 *
 * It is reported rather than dropped, and deliberately survives the project
 * filter: a corrupt file we cannot attribute to any project is one the user
 * should be able to see and delete, and an invisible one only accumulates.
 */
function unreadableSavedSession(entry: DaemonTranscriptEntry): SavedDaemonSession {
  return {
    id: entry.sessionId,
    key: entry.sessionId,
    // A corrupt file cannot be attributed to a project; it groups under the
    // fallback workspace bucket.
    cwd: "",
    kind: "main",
    resumable: false,
    title: `(unreadable transcript ${entry.sessionId})`,
    agentId: "default",
    status: "unreadable",
    updatedAt: new Date(entry.modifiedAtMillis).toISOString(),
    turnCount: 0,
    messageCount: 0,
    path: entry.path,
  };
}

function savedSessionSummary(
  transcript: SavedSessionSource,
): SavedDaemonSession {
  const metadata = transcript.metadata;
  const lastMessageAt = nonemptyMetadataString(metadata, "last_message_at");
  const parentSessionId = nonemptyMetadataString(
    metadata,
    "parent_session_id",
  );
  const subagentId = nonemptyMetadataString(metadata, "subagent_id");
  const declaredKind = nonemptyMetadataString(metadata, "session_kind");
  const kind =
    declaredKind?.toLowerCase() === "subagent" || subagentId !== undefined
      ? "subagent"
      : "main";
  const rootSessionId = nonemptyMetadataString(metadata, "root_session_id");
  const resolvedRootSessionId = rootSessionId ?? parentSessionId;
  const model = nonemptyMetadataString(metadata, "model");
  const rawAcp = metadata.acp_binding && typeof metadata.acp_binding === "object" && !Array.isArray(metadata.acp_binding)
    ? (metadata.acp_binding as Record<string, unknown>)
    : undefined;
  const rawAcpTransport = rawAcp && typeof rawAcp.transport === "string" ? rawAcp.transport.trim().toLowerCase() : "";
  const rawAcpAgentId = rawAcp && typeof rawAcp.agent_id === "string" ? rawAcp.agent_id.trim() : "";
  const rawAcpProvider = rawAcp && typeof rawAcp.provider === "string" ? rawAcp.provider.trim() : "";
  const isExternalAcp =
    Boolean(rawAcpAgentId || rawAcpProvider)
    && rawAcpTransport !== "native"
    && rawAcpAgentId.toLowerCase() !== "xerxes";
  const acpProvider = isExternalAcp ? (rawAcpProvider || rawAcpAgentId) : undefined;
  const acpAgentId = isExternalAcp && rawAcpAgentId ? rawAcpAgentId : undefined;
  const acpExternalSessionId =
    isExternalAcp && rawAcp && typeof rawAcp.external_session_id === "string" && rawAcp.external_session_id.trim()
      ? rawAcp.external_session_id.trim()
      : undefined;
  const persistedStatus = nonemptyMetadataString(metadata, "status");
  const activeChild = kind === "subagent" && isSubagentConversationActive(transcript.sessionId);
  const status = persistedStatus === "running" && !activeChild ? "interrupted" : persistedStatus;
  return {
    id: transcript.sessionId,
    key: transcript.key,
    cwd: transcriptProjectDirectory(transcript),
    kind,
    resumable: !activeChild,
    // A provisional title derived from the opening prompt counts: saved chats
    // whose title call never landed used to list as blank forever.
    title: displayTitle(stringValue(metadata.title)),
    agentId: transcript.agentId,
    ...(model ? { model } : {}),
    ...(acpProvider ? { acpProvider } : {}),
    ...(acpAgentId ? { acpAgentId } : {}),
    ...(acpExternalSessionId ? { acpExternalSessionId } : {}),
    ...(parentSessionId ? { parentSessionId } : {}),
    ...(resolvedRootSessionId
      ? { rootSessionId: resolvedRootSessionId }
      : {}),
    ...(status ? { status } : {}),
    ...(subagentId ? { subagentId } : {}),
    updatedAt: lastMessageAt ?? transcript.updatedAt,
    turnCount: transcript.turnCount,
    messageCount: transcript.messageCount,
    path: transcript.path,
  };
}

function transcriptIsSubagent(transcript: DaemonTranscript): boolean {
  return metadataIsSubagent(transcript.metadata);
}

function transcriptProjectDirectory(transcript: {
  readonly metadata: Readonly<Record<string, unknown>>;
  readonly cwd: string;
}): string {
  return sourceProjectDirectory(transcript.metadata, transcript.cwd);
}

function sourceProjectDirectory(
  metadata: Readonly<Record<string, unknown>>,
  cwd: string,
): string {
  const persisted = nonemptyMetadataString(metadata, "project_root");
  return resolve(persisted ?? cwd);
}

/** Malformed timestamps sort as the epoch instead of producing NaN orderings. */
function timestampMillis(value: string): number {
  const parsed = Date.parse(value);
  return Number.isFinite(parsed) ? parsed : 0;
}

function metadataIsSubagent(metadata: Readonly<Record<string, unknown>>): boolean {
  const declaredKind = nonemptyMetadataString(metadata, "session_kind");
  return declaredKind?.toLowerCase() === "subagent" ||
    nonemptyMetadataString(metadata, "subagent_id") !== undefined;
}

function sessionProjectDirectory(session: DaemonSession): string {
  const persisted = nonemptyMetadataString(session.metadata, "project_root");
  return resolve(persisted ?? session.cwd);
}

function nonemptyMetadataString(
  metadata: Readonly<Record<string, unknown>>,
  key: string,
): string | undefined {
  const value = metadata[key];
  return typeof value === "string" && value.trim() ? value.trim() : undefined;
}

/**
 * Apply hierarchy policy before the root limit. When child rows are requested,
 * `limit` selects root histories and then expands their descendants so a busy
 * swarm can never push every resumable parent out of the picker.
 */
function selectSavedSessionSummaries(
  summaries: readonly SavedDaemonSession[],
  limit: number,
  options: SavedSessionListOptions,
): SavedDaemonSession[] {
  const kind =
    options.kind ?? (options.includeSubagents === true ? "all" : "main");
  if (kind === "main") {
    return limitSavedSessions(
      summaries.filter((session) => session.kind === "main"),
      limit,
    );
  }
  if (kind === "subagent") {
    return limitSavedSessions(
      summaries.filter((session) => session.kind === "subagent"),
      limit,
    );
  }

  if (limit <= 0) return [...summaries];

  const roots = summaries.filter((session) => session.kind === "main");
  const selectedRoots = limitSavedSessions(roots, limit);
  if (!selectedRoots.length) {
    return limitSavedSessions(
      summaries.filter((session) => session.kind === "subagent"),
      limit,
    );
  }
  const selectedRootIds = new Set(selectedRoots.map((session) => session.id));
  const children = summaries.filter(
    (session) =>
      session.kind === "subagent" &&
      ((session.rootSessionId !== undefined &&
        selectedRootIds.has(session.rootSessionId)) ||
        (session.parentSessionId !== undefined &&
          selectedRootIds.has(session.parentSessionId))),
  );
  const selectedIds = new Set([
    ...selectedRootIds,
    ...children.map((session) => session.id),
  ]);
  return summaries.filter((session) => selectedIds.has(session.id));
}

function limitSavedSessions(
  sessions: readonly SavedDaemonSession[],
  limit: number,
): SavedDaemonSession[] {
  return limit > 0 ? sessions.slice(0, limit) : [...sessions];
}

/** Bounds for the mid-turn reattach trail: recognizable context, never raw dumps. */
const INFLIGHT_THINKING_TAIL_CHARS = 8000;
const INFLIGHT_ARGUMENTS_PREVIEW_CHARS = 200;
const INFLIGHT_ERROR_PREVIEW_CHARS = 160;
const INFLIGHT_TOOL_LIMIT = 100;

function inflightPreviewText(value: unknown, limit: number): string {
  const raw = typeof value === "string" ? value : "";
  const compact = raw.replace(/\s+/g, " ").trim();
  return compact.length > limit ? `${compact.slice(0, limit - 1)}…` : compact;
}

/**
 * Preserve the Spawn Agents roster before its prompt-heavy JSON is truncated.
 * The raw preview remains bounded at 200 characters, but a nine-agent call can
 * exceed that in its first prompt and become invalid JSON; the reattached TUI
 * then has neither readable tool context nor names for its status cubes.
 */
export function inflightToolContext(name: string, value: unknown): string {
  let parsed: unknown;
  if (typeof value === "string") {
    try {
      parsed = JSON.parse(value);
    } catch {
      return "";
    }
  } else if (isRecord(value)) {
    parsed = value;
  } else {
    return "";
  }
  if (isRecord(parsed) && name.replace(/[^a-z0-9]+/gi, "").toLowerCase() !== "spawnagents") {
    const command = parsed.cmd ?? parsed.command ?? parsed.CommandLine;
    if (typeof command === 'string' || Array.isArray(command)) {
      const argv = Array.isArray(command) ? command.filter(item => typeof item === 'string') : [command];
      const args = parsed.args ?? parsed.arguments;
      return inflightPreviewText([...argv, ...(Array.isArray(args) ? args.filter(item => typeof item === 'string') : [])].join(' '), 200);
    }
    const cronExpr = typeof parsed.CronExpression === 'string'
      ? parsed.CronExpression.trim()
      : typeof parsed.cron_expression === 'string'
        ? parsed.cron_expression.trim()
        : '';
    const durSec = typeof parsed.DurationSeconds === 'number' && Number.isFinite(parsed.DurationSeconds)
      ? parsed.DurationSeconds
      : typeof parsed.duration_seconds === 'number' && Number.isFinite(parsed.duration_seconds)
        ? parsed.duration_seconds
        : null;
    const prompt = typeof parsed.Prompt === 'string'
      ? parsed.Prompt.trim()
      : typeof parsed.prompt === 'string'
        ? parsed.prompt.trim()
        : '';
    if (cronExpr || durSec !== null) {
      const timing = cronExpr || `in ${durSec}s`;
      return inflightPreviewText(prompt ? `${timing} · ${prompt}` : timing, 200);
    }
    const actionVal = typeof parsed.Action === 'string'
      ? parsed.Action.trim()
      : typeof parsed.action === 'string'
        ? parsed.action.trim()
        : '';
    const taskIdVal = typeof parsed.TaskId === 'string'
      ? parsed.TaskId.trim()
      : typeof parsed.task_id === 'string'
        ? parsed.task_id.trim()
        : '';
    if (actionVal && taskIdVal) {
      return inflightPreviewText(`${actionVal} · ${taskIdVal}`, 200);
    }
    for (const key of ['toolSummary', 'file_path', 'path', 'Path', 'task_id', 'TaskId', 'query', 'Query', 'pattern', 'Pattern', 'Action', 'action', 'Prompt', 'prompt']) {
      if (typeof parsed[key] === 'string' && parsed[key].trim()) return inflightPreviewText(parsed[key], 200);
    }
    return '';
  }
  if (!isRecord(parsed) || !Array.isArray(parsed.agents)) {
    return "";
  }
  const names = parsed.agents.flatMap((entry): string[] => {
    if (!isRecord(entry)) return [];
    const label = stringValue(entry.name)
      || stringValue(entry.agent_name)
      || stringValue(entry.title)
      || stringValue(entry.id);
    const preview = inflightPreviewText(label, 64);
    return preview ? [preview] : [];
  });
  const count = parsed.agents.length;
  if (count === 0) return "";
  const shown = names.slice(0, 8);
  const extra = Math.max(0, count - shown.length);
  const roster = shown.length
    ? `: ${shown.join(", ")}${extra ? `, +${extra} more` : ""}`
    : "";
  return `${count} agent${count === 1 ? "" : "s"}${roster}`;
}

/**
 * Accumulate the in-flight turn's thinking and tool rows onto the session so
 * sessionPayload can show a mid-turn reattach the work so far. Reads the same
 * frozen wire vocabulary the TUI adapter consumes.
 */
function recordInflightTrail(session: DaemonSession, event: DaemonEvent): void {
  if (event.type === "text_part") {
    const text = typeof event.payload.text === "string" ? event.payload.text : "";
    if (text) {
      session.inflightAssistant = (session.inflightAssistant ?? "") + text;
    }
    return;
  }
  if (event.type === "think_part") {
    const think = typeof event.payload.think === "string" ? event.payload.think : "";
    if (think) {
      const next = (session.inflightThinking ?? "") + think;
      session.inflightThinking =
        next.length > INFLIGHT_THINKING_TAIL_CHARS
          ? next.slice(next.length - INFLIGHT_THINKING_TAIL_CHARS)
          : next;
    }
    return;
  }
  if (event.type === "tool_call") {
    const name = stringValue(event.payload.name) || "tool";
    const args = inflightPreviewText(
      event.payload.arguments,
      INFLIGHT_ARGUMENTS_PREVIEW_CHARS,
    );
    const context = inflightToolContext(name, event.payload.arguments);
    const id = stringValue(event.payload.id) || stringValue(event.payload.tool_call_id);
    const tools = [...(session.inflightTools ?? [])];
    tools.push({
      ...(args ? { arguments: args } : {}),
      ...(context ? { context } : {}),
      ...(id ? { id } : {}),
      name,
    });
    session.inflightTools = tools.slice(-INFLIGHT_TOOL_LIMIT);
    return;
  }
  if (event.type === "tool_result") {
    if (event.payload.name === "TodoWriteTool" && event.payload.permitted !== false && !event.payload.error && typeof event.payload.return_value === "string") {
      session.inflightTodoResult = event.payload.return_value;
      const parsedTodos = parseTodoList(event.payload.return_value);
      if (parsedTodos.length > 0) {
        session.metadata.xerxes_todos_v1 = parsedTodos;
      } else {
        delete session.metadata.xerxes_todos_v1;
      }
    }
    const tools = session.inflightTools;
    if (!tools?.length) {
      return;
    }
    const callId = stringValue(event.payload.tool_call_id);
    const index = callId
      ? tools.findIndex((tool) => tool.id === callId)
      : -1;
    // Without a matching id, settle the most recent unsettled call: the row
    // belongs to the turn either way, and leaving it running forever would
    // misreport it on every later reattach.
    const fallbackIndex = tools.reduce(
      (found, tool, i) => (tool.ok === undefined ? i : found),
      -1,
    );
    const target = index >= 0 ? index : fallbackIndex;
    if (target < 0) {
      return;
    }
    const permitted = event.payload.permitted !== false;
    const explicitError = stringValue(event.payload.error);
    const durationMs = optionalFiniteNumber(event.payload.duration_ms);
    const error = permitted
      ? undefined
      : explicitError ||
        inflightPreviewText(
          event.payload.return_value,
          INFLIGHT_ERROR_PREVIEW_CHARS,
        ) ||
        "Tool execution failed.";
    tools[target] = {
      ...tools[target]!,
      ...(error ? { error } : {}),
      ...(durationMs === undefined ? {} : { duration_ms: durationMs }),
      ok: permitted && !explicitError,
    };
  }
}

function updateFallbackSession(
  session: DaemonSession,
  event: DaemonEvent,
  assistantParts: string[],
  thinkingParts: string[],
): void {
  if (event.type === "text_part") {
    const text = typeof event.payload.text === "string" ? event.payload.text : "";
    if (text) {
      assistantParts.push(text);
    }
    return;
  }
  if (event.type === "think_part") {
    const thinking = typeof event.payload.think === "string" ? event.payload.think : "";
    if (thinking) {
      thinkingParts.push(thinking);
      session.thinkingContent.push(thinking);
      if (session.thinkingContent.length > 32) {
        session.thinkingContent.splice(0, session.thinkingContent.length - 32);
      }
    }
    return;
  }
  if (event.type === "tool_result") {
    session.toolExecutions.push(compactPersistedToolExecution({ ...event.payload }));
    if (session.toolExecutions.length > 200) {
      session.toolExecutions.splice(0, session.toolExecutions.length - 200);
    }
    return;
  }
  if (event.type === "status_update") {
    session.totalInputTokens += numberValue(
      event.payload.usage,
      "inputTokens",
      "input_tokens",
    );
    session.totalOutputTokens += numberValue(
      event.payload.usage,
      "outputTokens",
      "output_tokens",
    );
    const calls = optionalFiniteNumber(
      event.payload.calls ?? event.payload.total_api_calls,
    );
    if (calls !== undefined) {
      session.totalApiCalls = Math.max(0, Math.trunc(calls));
    }
    if (typeof event.payload.calls_complete === "boolean") {
      session.apiCallsComplete = event.payload.calls_complete;
    }
    if (typeof event.payload.usage_complete === "boolean") {
      session.usageComplete = event.payload.usage_complete;
    }
  }
}

function messageText(message: RawMessage): string {
  if (typeof message.text === "string") {
    return message.text;
  }
  return contentText(message.content);
}

function contentText(content: unknown): string {
  if (typeof content === "string") {
    return content;
  }
  if (Array.isArray(content)) {
    return content
      .map((part) => {
        if (typeof part === "string") {
          return part;
        }
        return isRecord(part)
          ? stringValue(part.text) || stringValue(part.content)
          : "";
      })
      .filter(Boolean)
      .join("\n");
  }
  return isRecord(content)
    ? stringValue(content.text) || stringValue(content.content)
    : "";
}

function workspaceFor(workspaceRoot: string, agentId: string): string {
  return resolve(workspaceRoot, agentId || "default");
}

function newSessionId(): string {
  return crypto.randomUUID().replaceAll("-", "").slice(0, 12);
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function numberValue(value: unknown, ...keys: readonly string[]): number {
  if (!isRecord(value)) {
    return 0;
  }
  for (const key of keys) {
    const candidate = value[key];
    if (typeof candidate === "number" && Number.isFinite(candidate)) {
      return candidate;
    }
  }
  return 0;
}

function stringValue(value: unknown): string {
  return typeof value === "string" ? value.trim() : "";
}

function optionalFiniteNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value)
    ? value
    : undefined;
}

function inventoryCount(value: unknown): number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0
    ? value
    : 0;
}
