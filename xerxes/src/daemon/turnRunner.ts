// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { parseTodoList } from "../runtime/todoSnapshot.js";
import { getTurnOutcome, restoreTurnOutcome } from '../types/turnOutcome.js'
import { LOCAL_PROVIDER_BINDING, type RemoteProviderBindings } from './remoteProviderBindings.js'
import { LocalProviderRelayError } from '../security/localProviderRelay.js'
import { readContextControls, type ContextControls } from '../context/controls.js'
import type { AgentDefinition } from '../agents/definitions.js'
import type { AuditEmitter } from '../audit/emitter.js'
import { compressToolResult } from '../context/headroom.js'
import { COMPACTION_SUMMARY_MARKER } from '../context/compressor.js'
import {
  assembleContextLayers,
  assembleTurnContext,
  layerDigests,
  recordAssemblyProvenance,
  renderTurnContext,
} from '../context/assembly.js'
import { evaluateBudget, measureLayers } from '../context/promptBudget.js'
import { buildLeanSystemPrompt, localDay, readLeanProjectInstructions, selectLeanTools } from '../runtime/leanPrompt.js'
import { renderFindings, type CheckFinding } from '../runtime/resultChecks.js'
import { cascadeCheck, cascadeNext, latestAssistantContent, MAX_CASCADE_ROUNDS, MUTATING_TOOL_NAMES, type CascadeHooks } from '../runtime/cascade.js'
import type { RunSafety } from '../runtime/runSafety.js'
import { createLlmAutoReviewer, type AutoReviewConfig } from '../security/autoReview.js'
import { TASK_OUTPUTS_KEY, taskOutputsOf, withTurnOutputs } from './taskOutputs.js'
import type { RecoverEngine } from '../local/engineRecovery.js'
import type { ReplyBudget } from '../runtime/replyBudget.js'
import { localOnlyActive } from '../runtime/localOnly.js'
import { gateLlmClient, type OutboundGateContext } from './outboundGate.js'
import type { TurnRoute } from './turnRouting.js'
import type { EscalationNotice } from './turnEscalation.js'
import { DataBoundaryError } from '../security/boundaryTypes.js'
import { ToolResultStorage } from '../context/toolResultStorage.js'
import { isScreenshotToolResult } from '../context/screenshotSuperseder.js'
import { DELEGATION_MODE_METADATA_KEY, delegationModeOf, delegationModePrompt } from '../agents/delegationMode.js'
import { CONTEXT_CALIBRATION_METADATA_KEY, contextCalibrationRatio, estimateContextTokens, promptCalibration } from '../context/windowUsage.js'
import { ValidationError } from '../core/errors.js'
import { compactionThresholdTokens, DEFAULT_AUTO_COMPACT_THRESHOLD } from '../context/compactionThreshold.js'
import { classify, ErrorKind } from '../runtime/errorClassifier.js'
import { instructionFileUpdateLayer } from '../runtime/instructionFreshness.js'
import { appendSkillSuggestion } from '../extensions/skillSuggestions.js'
import { detectRepeatedCommand, pluginSuggestionMessage } from '../extensions/pluginSuggestions.js'
import { reflectionTrigger, type ReflectionTrigger } from '../runtime/reflection.js'
import type { TrajectoryMessage } from '../context/trajectory.js'
import type { HookRunner } from '../extensions/hooks.js'
import {
  renderToolGuidance,
  type ToolExecutor,
  type ToolRegistry,
} from '../executors/toolRegistry.js'
import { renderMemoryChanges, type AgentMemory, type MemorySourceText } from '../memory/agentMemory.js'
import {
  mergePersistedSubagentSnapshots,
  persistedSubagentDeliveryValues,
  persistedSubagentSnapshotValues,
  replacePersistedSubagentDeliveries,
  SUBAGENT_DELIVERY_METADATA_KEY,
  SUBAGENT_SNAPSHOT_METADATA_KEY,
} from '../agents/subagentPersistence.js'
import { SUBAGENT_BLOCKED_TOOLS } from '../agents/subagentManager.js'
import { isPluginToolName, toolListAdmits, withPluginTools } from '../agents/toolPatterns.js'
import type { AgentSelfMemory } from '../memory/agentSelfMemory.js'
import { makeTurnIndexerHook } from '../memory/turnIndexer.js'
import type { Memory } from '../memory/base.js'
import type { SpawnedAgentSnapshot } from '../operators/subagents.js'
import type { LlmClient } from '../llms/client.js'
import { resolveMaxOutputTokens } from '../llms/outputTokens.js'
import { openAiOutputTokens } from './runtimeConnection.js'
import { DEFAULT_RETRY_POLICY, type ProviderOverrides, retryPolicyForModel } from '../llms/providerRegistry.js'
import { agentNameForMode, modeSwitchHint, normalizeInteractionMode } from '../runtime/interactionModes.js'
import { DEFAULT_MAX_GOAL_ROUNDS, GOAL_CHANGES_KEY, getGoal, type GoalView } from '../runtime/goalDomain.js'
import { GOAL_REARM_AFTER_RESTART_KEY } from '../runtime/goalWake.js'
import { DEFAULT_BLOCKED_AFTER_CONSECUTIVE_ROUNDS, goalPolicyPrompt } from '../runtime/goalTools.js'
import { learningPolicyPrompt } from '../runtime/learningPolicy.js'
import {
  mergeContextDeltas,
  renderContextDeltas,
  takeContextDeltas,
} from '../runtime/contextDeltas.js'
import { EditFeedback } from '../runtime/editFeedback.js'
import { withActiveSession } from '../runtime/sessionContext.js'
import { resolveTurnThinking } from '../runtime/thinkingLevels.js'
import { captureUserWorkflowMemory } from '../runtime/workflowMemory.js'
import { createAgentState, type AgentState, type StreamEvent, type ToolResult } from '../streaming/events.js'
import { runTurn, type ContextReducer } from '../streaming/loop.js'
import type { SystemPromptSegment } from '../streaming/promptCaching.js'
import { buildSwarmCoordinatorActivationNotice } from '../swarm/prompts.js'
import { fileStateTracker } from '../tools/fileState.js'
import {
  DEFAULT_PERMISSION_MODE,
  type PermissionBroker,
  type PermissionMode,
  type ToolPolicy,
} from '../streaming/permissions.js'
import type { BoundaryPermissionPort } from '../security/dataBoundary.js'
import type { ChatMessage, MessageContent } from '../types/messages.js'
import { COLLAB_KEY } from './collaboration.js'
import { isHarnessOrigin, isXerxesActor, messageText, type HarnessOrigin, type XerxesInteractionRecord } from '../types/messages.js'
import { imageUrlContentParts } from './images.js'
import type { RawMessage, TranscriptMessageJournalAppend } from '../session/daemonTranscript.js'
import type { ToolCall, ToolDefinition } from '../types/toolCalls.js'
import type { DaemonInteractionBoard, DaemonQuestion } from './interactions.js'
import type { DaemonEvent, DaemonSession, RuntimeSwarmHooks, RuntimeToolInventoryEntry, TurnRunControls, TurnRunner } from './runtime.js'
import {
  recoverSubagentSnapshots,
  type SubagentTurnCoordinator,
} from './subagentCoordinator.js'
import type { DaemonSubagentEventSource } from './subagentEvents.js'
import { recordModelUsage } from '../runtime/modelUsageLedger.js'

export interface TurnReflectionInput {
  readonly session: DaemonSession
  readonly trigger: ReflectionTrigger
  readonly messages: readonly TrajectoryMessage[]
  readonly signal: AbortSignal
}

/** What a turn's route says to the prompt-profile hook. */
export interface PromptProfileTurn {
  /** The routed provider's window, else the runner's. */
  readonly contextLimit?: number
  /** The model this turn runs on (the route's, when policy routing chose one). */
  readonly model: string
  /** The routed profile, when policy routing chose a route. */
  readonly profile?: string
}

export interface SessionSwarmTurnAdapter {
  readonly tools: readonly ToolDefinition[]
  /** Re-evaluates visible coordinator swarm tools between loop steps (e.g. unlocking board tools mid-turn after `swarm{action:"add"}`). */
  readonly refreshTools?: () => readonly ToolDefinition[]
  readonly executor: ToolExecutor
  readonly capabilities?: (
    toolName: string,
    agentId?: string,
    args?: Readonly<Record<string, unknown>>,
  ) => {
    readonly concurrencySafe: boolean
    readonly interruptBehavior: 'block' | 'cancel'
  }
  readonly promptOverlay?: string
  readonly contextNotice?: string
  readonly onTurnStart?: () => void
  readonly onTurnEnd?: () => void
}

export interface AgentTurnRunnerOptions {
  /**
   * How long a model question (AskUserQuestionTool, ask_user) waits for a person before it
   * continues with the recommended option, or the first option when none is marked.
   * 0 waits forever. Defaults to 60 s. Open questions without options still wait.
   */
  readonly questionAutoAnswerMs?: number
  /** Reviewed workspace guidance for this user message; injected into turn context only. */
  readonly lessonsForTurn?: (session: DaemonSession, userText: string, signal: AbortSignal) => Promise<string>
  /** Host owns provider authority, lifetime tracking, storage and session notification. */
  readonly reflection?: (input: TurnReflectionInput) => Promise<{ id: string; summary: string } | undefined>
  /** Per session: a host may narrow the mode for a session's provider. */
  readonly reflectionMode?: (session?: DaemonSession) => 'goals' | 'all' | 'off'
  readonly remoteProviderBindings?: RemoteProviderBindings
  /** Retries for a turn served by the desktop's provider; its lapses wait for the desktop to bind again. Tests shorten it. */
  readonly localProviderRetryPolicy?: typeof DEFAULT_RETRY_POLICY
  /** Definitions loaded from built-in, user, and project agent specs. */
  readonly agentDefinitions?: ReadonlyMap<string, AgentDefinition>
  /** Optional project-aware persistent memory injected into session startup context. */
  readonly agentMemory?: (session: DaemonSession) => AgentMemory | undefined | Promise<AgentMemory | undefined>
  /** Optional per-agent self-knowledge injected into session startup context. */
  readonly agentSelfMemory?: (
    session: DaemonSession,
  ) => AgentSelfMemory | undefined | Promise<AgentSelfMemory | undefined>
  /** Native bootstrap prompt provider, cached per workspace/model/agent/tool surface. */
  readonly bootstrapSystemPrompt?: BootstrapSystemPromptProvider
  /** Optional structured audit sink fed from the canonical streaming events. */
  readonly auditEmitter?: AuditEmitter
  /**
   * Extension hook sink (plugins, user shell hooks). Without it the loop's
   * hook points never fire — the daemon used to run with this unset, which
   * made the entire hooks subsystem inert outside tests.
   */
  readonly hookRunner?: HookRunner
  readonly hookRunnerForSession?: (session: DaemonSession) => HookRunner
  /**
   * Fallback model chain (Claude Code parity): when a terminal overload-class
   * provider failure arrives before any content streams, the turn restarts
   * once on this model. Requires `createLlmForModel` to build its client.
   */
  readonly fallbackModel?: string
  /** Builds an LlmClient for a fallback model using the same credentials. */
  readonly createLlmForModel?: (model: string) => LlmClient
  /** Native daemon reply board for approvals and ask-user tool calls. */
  readonly interactions?: DaemonInteractionBoard
  /** Optional tier receiving completed assistant turns for recall on later work. */
  readonly memory?: Memory
  readonly memoryMinChars?: number
  readonly resolveSessionProvider?: (session: DaemonSession, model: string) => { llm: LlmClient; createLlmForModel?: (model: string) => LlmClient; providerOverrides?: ProviderOverrides; contextLimit?: number | undefined; maxOutputTokens?: (model: string) => number | undefined }
  /** Same-family account failover (Codex↔Codex, Claude↔Claude): before a turn near the limit, and after a quota error. */
  readonly accountFailover?: (session: DaemonSession, model: string, reason: 'preflight' | 'quota') => Promise<{ readonly from: string; readonly to: string; readonly reason: string } | undefined>
  readonly llm: LlmClient
  /** Provider-reported context capacity for this profile/model; absent means unknown. */
  readonly contextLimit?: number
  /** Explicit runtime/profile request cap; wins over model metadata. */
  readonly maxTokens?: number
  /** Live OpenAI output-cap resolver, sampled at each provider request boundary. */
  readonly maxTokensProvider?: (model: string, session: DaemonSession) => number | undefined
  /** Per-turn model fallback used when maxTokens is not explicitly configured. */
  readonly maxOutputTokens?: (model: string) => number | undefined
  readonly model: string
  readonly permissionBroker?: PermissionBroker
  /**
   * The connection's provider identity, threaded from the active profile.
   *
   * `retryPolicyForModel` resolves a provider from the model id when given
   * nothing else, and an OpenRouter id like
   * `stealth/ox-alpha` carries a VENDOR before the slash, not a routing
   * prefix — so resolution threw `unknown provider prefix 'stealth'` on every
   * turn that used one. The active profile already knows the answer; this
   * carries it to the two helpers that would otherwise have to guess.
   */
  readonly providerOverrides?: ProviderOverrides
  readonly permissionMode?: PermissionMode
  readonly policy?: ToolPolicy
  /**
   * The session's local/cloud data boundary port (`security/dataBoundary.ts`).
   * Returning undefined, or a boundary in mode `off`, keeps today's behavior.
   */
  readonly dataBoundaryForSession?: (session: DaemonSession) => BoundaryPermissionPort | undefined
  /**
   * The session's safety floor (`runtime/runSafety.ts`): its output folder, locked
   * inputs and command sandbox. The loop uses it in `auto` mode only.
   */
  readonly runSafetyForSession?: (session: DaemonSession, outputFolder: string) => Promise<RunSafety | undefined>
  /**
   * The crash-recovery hook for a route (`local/engineRecovery.ts`): reloads a
   * local engine Xerxes started when it loses the model mid-turn. Undefined
   * for a route that is not a loopback endpoint.
   */
  readonly recoverEngineFor?: (route: { readonly baseUrl: string | undefined; readonly model: string }) => RecoverEngine | undefined
  /**
   * The per-reply budget for a model (`runtime/replyBudget.ts`), read per
   * turn so a config change applies to the next one; null turns it off.
   * Absent: the model card's budget.
   */
  readonly replyBudgetFor?: (model: string) => ReplyBudget | null
  /**
   * Automatic approval review (`security/autoReview.ts`, `runtime.auto_review`),
   * read per turn. Applies only in `auto` mode; undefined keeps every prompt with the user.
   */
  readonly autoReviewFor?: (session: DaemonSession) => AutoReviewConfig | undefined
  /**
   * Network retries before a turn gives up on an unreachable provider. Absent:
   * the loop's default for a remote route.
   */
  readonly maxNetworkRetries?: number
  /**
   * The session's prompt profile. `lean` (a small local model) sends a terse
   * system prompt and only the core tools; absent or `full` keeps today's
   * prompt exactly. `turn` is this turn's route: its window, and the routed
   * profile when policy routing chose one. Throwing fails the turn
   * with the validation error.
   */
  readonly promptProfileForSession?: (session: DaemonSession, turn: PromptProfileTurn) => 'lean' | 'full'
  /**
   * Result checks after a finished turn (xlsx/csv validity, a claimed check
   * that never ran). Absent or `off`: none run. `warn` only notifies the user.
   */
  readonly resultChecksForSession?: (session: DaemonSession) => 'off' | 'warn' | 'enforce'
  /**
   * The data boundary's outbound gate for this session and model. Absent, or
   * returning undefined (boundary off), leaves every model call unchanged.
   */
  readonly outboundGateForSession?: (session: DaemonSession, model: string) => OutboundGateContext | undefined
  /**
   * Per-turn policy routing. Absent, or returning undefined (routing off),
   * keeps the configured model. `ok: false` refuses the turn with its reason.
   */
  readonly routeForSession?: (session: DaemonSession, model: string, text: string) => TurnRoute | undefined
  /**
   * Feedback-driven escalation after result checks. Absent, or returning
   * undefined (escalation off or nothing failed), keeps today's behavior.
   */
  readonly escalationForSession?: (session: DaemonSession, findings: readonly CheckFinding[]) => EscalationNotice | undefined
  /**
   * Consult the cloud advisor from code when escalation reaches `ask_advisor`,
   * under the advisor's own budget and outbound gate. Returns its answer, or
   * the reason it was not consulted. Absent: the model is told to call
   * AskAdvisor itself.
   */
  readonly consultAdvisor?: (
    session: DaemonSession,
    request: { readonly question: string; readonly context: string },
    signal: AbortSignal,
  ) => Promise<string>
  /**
   * Relieve a mid-turn context overflow. The loop detects the overflow and can
   * retry the round, but owns no compaction policy — without this the turn can
   * only report the failure and stop. It is handed the turn's own session:
   * resolving it implicitly found none on this path, and compaction fell back
   * to the default connection, which read an OpenRouter vendor
   * (`mistralai/…`) as a provider prefix and failed.
   */
  readonly reduceContext?: (messages: Parameters<ContextReducer>[0], signal: Parameters<ContextReducer>[1], session: DaemonSession) => ReturnType<ContextReducer>
  readonly autoCompactThreshold?: () => number
  /** Per-session prompt state shared across runner rebuilds; see SessionPromptSnapshots. */
  readonly promptSnapshots?: SessionPromptSnapshots
  /**
   * The live tool registry, when the host owns one. Used only to resolve the
   * per-tool usage-policy sections that ride with the request's visible tool
   * surface; the runner never executes through it.
   */
  readonly toolRegistry?: ToolRegistry
  /**
   * Awaited once at the start of each turn, before its tools are read. The
   * host uses it to let a workspace's trusted project plugins finish loading
   * so the very first turn can call them. Must be bounded; failures are ignored.
   */
  readonly beforeTurn?: (session: DaemonSession) => Promise<void>
  /**
   * Session default effort hint for reasoning APIs. This is only the base
   * layer of per-turn resolution: ultra mode and escalation keywords in the
   * prompt override it for that turn, so a value here never forces a
   * thinking directive on its own.
   */
  readonly reasoningEffort?: string
  /**
   * Session default for extended thinking. `false` keeps thinking off for
   * ordinary turns but does not block escalation: an ultra-mode session or
   * a keyword in the prompt still wins per turn.
   */
  readonly thinking?: boolean
  /**
   * Session default thinking token budget, consulted only when neither ultra
   * mode nor a prompt keyword supplies a per-turn directive.
   */
  readonly thinkingBudget?: number
  /** Session-scoped delegated-turn events rendered alongside the parent turn. */
  readonly subagentEvents?: DaemonSubagentEventSource
  /** Joins explicitly detached child work back into the creating parent turn. */
  readonly subagentCoordinator?: SubagentTurnCoordinator
  /**
   * The models delegated agents can run on, rendered from the configured
   * providers. Shown once per session when the agent can delegate.
   */
  readonly delegationModels?: (session: DaemonSession) => string
  readonly toolExecutor?: ToolExecutor
  /** Per-tool execution axes, normally `registry.capabilities` bound to the tool registry. */
  readonly toolCapabilities?: (
    toolName: string,
    agentId?: string,
    args?: Readonly<Record<string, unknown>>,
  ) => {
    readonly concurrencySafe: boolean
    readonly interruptBehavior: 'block' | 'cancel'
  }
  /** Per-session Native Swarm coordinator tools, executor, and prompt/board notices. */
  readonly swarmSessionAdapter?: (session: DaemonSession) => SessionSwarmTurnAdapter | undefined
  /**
   * Run the workspace type-checker at turn end and report only the diagnostics
   * this turn introduced. Off by default because it spawns a real subprocess:
   * a host that has not opted in must never pay a typecheck per turn.
   */
  readonly editDiagnostics?: boolean
  readonly createEditFeedback?: (cwd: string) => EditFeedback
  /**
   * Root for off-transcript tool-result spill. Absent it, oversized results
   * stay inline — the previous behavior — so a host that has nowhere to write
   * is not silently degraded into losing output.
   */
  readonly toolResultDirectory?: string
  readonly temperature?: number
  /**
   * Requested OpenAI service tier (`auto`/`default`/`flex`/`priority`).
   * Responses-family transports send it as `service_tier`; the priced tier
   * comes back from the provider in usage, never assumed from the request.
   */
  readonly serviceTier?: string
  readonly tools?: readonly ToolDefinition[]
  readonly topK?: number
  readonly topP?: number
}

export interface BootstrapSystemPromptInput {
  /** Effective profile supplying mode-specific prompt and child catalog. */
  readonly agentId: string
  readonly model: string
  readonly session: DaemonSession
  readonly tools: readonly ToolDefinition[] | undefined
}

export type BootstrapSystemPromptProvider = (
  input: BootstrapSystemPromptInput,
) => Promise<string> | string

/** Adapts the portable agent loop to the frozen daemon wire-event vocabulary. */
/**
 * What keeps each session's system prompt byte-identical from turn to turn:
 * the rendered bootstrap, the memory snapshot and what has been delivered
 * since, the goal status last sent, the day the prompt was dated, and
 * whether it carries the compaction notice.
 *
 * It outlives any one runner. Settings changes (/fast, /permissions, a
 * profile switch, an MCP reconnect, an agent-preset edit) rebuild the runner;
 * when these lived on the runner, every rebuild re-rendered every open
 * session's prompt and each one re-wrote its whole conversation to the
 * provider cache on its next message. The host creates one and passes it to
 * every runner it builds.
 */
const DELEGATING_TOOLS = new Set(['AgentTool', 'SpawnAgents', 'TaskCreateTool', 'Workflow'])

export class SessionPromptSnapshots {
  readonly bootstrapPrompts = new Map<string, Promise<string>>()
  /** Per session: memory as first rendered, and what has been delivered since. */
  readonly memorySnapshots = new Map<string, SessionMemorySnapshot>()
  /** Per session: the goal status the model was last given. */
  readonly deliveredGoalStatus = new Map<string, string>()
  /** Per session: the local day its prompt was dated, and whether it compacts. */
  readonly promptDay = new Map<string, string>()
  readonly compaction = new Map<string, boolean>()
  /** Per session: the delegated-agent model list as first rendered (kept stable for the prompt cache). */
  readonly delegationModels = new Map<string, string>()
  /** Per session: the learning policy as first rendered (a live reflection change must not rewrite the prompt). */
  readonly learningPolicy = new Map<string, string>()

  drop(sessionId: string): void {
    this.memorySnapshots.delete(sessionId)
    this.deliveredGoalStatus.delete(sessionId)
    this.promptDay.delete(sessionId)
    this.compaction.delete(sessionId)
    this.delegationModels.delete(sessionId)
    this.learningPolicy.delete(sessionId)
    for (const key of this.bootstrapPrompts.keys()) {
      if (key.startsWith(sessionId + '\u0000')) this.bootstrapPrompts.delete(key)
    }
  }
}

export class AgentTurnRunner implements TurnRunner {
  readonly managesSessionState = true

  private readonly snapshots: SessionPromptSnapshots
  private get bootstrapPrompts() { return this.snapshots.bootstrapPrompts }
  private get memorySnapshots() { return this.snapshots.memorySnapshots }
  private get deliveredGoalStatus() { return this.snapshots.deliveredGoalStatus }
  private readonly states = new Map<string, AgentState>()

  /**
   * The state of the turn running now, apart from `states`, which also keeps
   * the previous turn's state. Length is no evidence of which is newer: a
   * mid-turn compaction makes the live window shorter than the session's
   * pre-turn messages, and a length test hid the whole running turn.
   */
  private readonly liveStates = new Map<string, AgentState>()

  liveMessages(session: DaemonSession): DaemonSession['messages'] | undefined {
    if (!session.activeTurnId) return undefined
    const state = this.liveStates.get(session.id)
    return state ? sessionMessagesOf(state) : undefined
  }
  private readonly toolResultStores = new Map<string, ToolResultStorage>()
  private attachedSwarmHooks: RuntimeSwarmHooks | undefined

  constructor(private readonly options: AgentTurnRunnerOptions) {
    this.snapshots = options.promptSnapshots ?? new SessionPromptSnapshots()
  }

  attachSwarmHooks(hooks: RuntimeSwarmHooks): void {
    this.attachedSwarmHooks = hooks
  }

  defaultLlmClient(): LlmClient | undefined {
    return this.options.llm
  }

  private resolveSwarmSessionAdapter(session: DaemonSession): SessionSwarmTurnAdapter | undefined {
    if (this.options.swarmSessionAdapter) {
      return this.options.swarmSessionAdapter(session)
    }
    return this.attachedSwarmHooks?.sessionAdapter(session) as SessionSwarmTurnAdapter | undefined
  }

  private resolveSwarmAdapterForTurn(
    session: DaemonSession,
    resumedSubagent: boolean,
  ): SessionSwarmTurnAdapter | undefined {
    if (resumedSubagent) return undefined
    const adapter = this.resolveSwarmSessionAdapter(session)
    if (!adapter) return undefined
    const mode = normalizeInteractionMode(session.interactionMode)
    // Expose Immortals in both code and objective (Goal Mode) sessions, and in
    // any mode where the user explicitly activated Immortals (`promptOverlay`).
    if (mode === 'code' || mode === 'objective' || Boolean(adapter.promptOverlay?.trim())) {
      return adapter
    }
    return undefined
  }

  toolInventory(session: DaemonSession): RuntimeToolInventoryEntry[] {
    const agent = this.options.agentDefinitions?.get(session.agentId)
    if (this.options.agentDefinitions && !agent) throw new ValidationError('agent_id', 'is not a registered agent profile', session.agentId)
    const mode = interactionModeAgent(this.options.agentDefinitions, session.interactionMode)
    if (mode === null) throw new ValidationError('interaction_mode', 'does not have a registered enforcement profile', session.interactionMode)
    const swarmAdapter = this.resolveSwarmAdapterForTurn(session, session.metadata.session_kind === 'subagent')
    const swarmTools = swarmAdapter?.tools ?? []
    const baseAll = this.options.toolRegistry?.definitions() ?? this.options.tools ?? []
    const all = mergeToolDefinitions(baseAll, swarmTools)
    const permitted = toolsForAgent(toolsForAgent(baseAll, agent), mode) ?? []
    const effectiveBase = session.metadata.session_kind === 'subagent' ? toolsForResumedSubagent(permitted, session.metadata) : permitted
    const effective = mergeToolDefinitions(effectiveBase ?? [], swarmTools)
    const allowed = new Set(effective.map(tool => tool.function.name))
    const loaded = new Set([
      ...(this.options.toolRegistry?.deferredToolLoading
        ? deferredSurfaceForAgent(this.options.toolRegistry, session.messages.flatMap(messageToChatMessage), agent, mode)
        : this.options.tools ?? []).map(tool => tool.function.name),
      ...swarmTools.map(tool => tool.function.name),
    ])
    return all.map(tool => {
      const name = tool.function.name
      const exposure = !allowed.has(name) ? 'filtered' as const : loaded.has(name) ? 'loaded' as const : this.options.toolRegistry?.deferredToolLoading ? 'deferred' as const : 'unexposed' as const
      return { name, ...(tool.function.description ? { description: tool.function.description } : {}), exposure,
        reason: exposure === 'filtered' ? 'Excluded by the current agent or interaction mode' : exposure === 'deferred' ? 'Registered; load through tool search' : exposure === 'unexposed' ? 'Registered but absent from runner schemas' : 'Schema exposed to the current session' }
    })
  }

  async *run(
    session: DaemonSession,
    text: string,
    signal: AbortSignal,
    controls: TurnRunControls = {},
  ): AsyncGenerator<DaemonEvent> {
    const turnStartedAt = Date.now()
    const goalBefore = getGoal(session.metadata, session.id)
    // A turn that failed before its finally must not leak into this one.
    this.liveStates.delete(session.id)
    if (this.options.beforeTurn) {
      try { await this.options.beforeTurn(session) } catch { /* bounded host preparation; never fails the turn */ }
      signal.throwIfAborted()
    }
    if (this.attachedSwarmHooks?.ensureSession && session.metadata.session_kind !== 'subagent') {
      try { await this.attachedSwarmHooks.ensureSession(session) } catch { /* bounded swarm state hydration */ }
      signal.throwIfAborted()
    }
    // An account near its limit hands the turn to a sibling sign-in with room, and says so.
    if (this.options.accountFailover && !Object.hasOwn(session.metadata, LOCAL_PROVIDER_BINDING)) {
      const preflightModel = this.options.agentDefinitions?.get(session.agentId)?.model || session.model || this.options.model
      try {
        const switched = await this.options.accountFailover(session, preflightModel, 'preflight')
        if (switched) yield { type: 'notification', payload: { level: 'info', message: `Switched to ${switched.to}: ${switched.reason}.` } }
      } catch { /* best effort: the turn runs on the current account */ }
      signal.throwIfAborted()
    }
    const configuredModel = this.options.agentDefinitions?.get(session.agentId)?.model || session.model || this.options.model
    const requiresLocal = Object.hasOwn(session.metadata, LOCAL_PROVIDER_BINDING)
    // Policy routing (off by default). A local provider binding is never
    // rerouted. No allowed route refuses the turn instead of falling back.
    const route = requiresLocal ? undefined : this.options.routeForSession?.(session, configuredModel, text)
    if (route && !route.ok) throw new DataBoundaryError('DATA_BOUNDARY_NO_LOCAL_ROUTE', `Routing refused this turn: ${route.reason}`)
    const selectedModel = route?.ok ? route.model : configuredModel
    const localClient = this.options.remoteProviderBindings?.client(session, selectedModel)
    if (requiresLocal && !localClient) throw new LocalProviderRelayError('grant_unavailable')
    const routedProvider = route?.ok ? route.provider : localClient ? { llm: localClient } : this.options.resolveSessionProvider?.(session, selectedModel)
    // A local binding owns its provider settings on the local machine. This
    // host still owns tool/permission policy, but its provider defaults must
    // not enter local requests or pretend to describe the local context window.
    const providerDefaults = requiresLocal ? undefined : this.options
    const contextLimit = requiresLocal ? undefined : routedProvider?.contextLimit ?? this.options.contextLimit
    const sessionEffort = requiresLocal && !session.reasoningPinned ? undefined : session.reasoningEffort
    const defaultEffort = sessionEffort ?? providerDefaults?.reasoningEffort
    const displayText = controls.displayText?.trim() || text
    // The session is the source of truth between turns: undo, retry, compact,
    // and idle steers mutate session.messages directly, so cached state must
    // re-adopt them instead of clobbering them at the next synchronization.
    const previous = this.states.get(session.id)
    const state = stateFromSession(session)
    // Snapshot and consume notices at the same synchronous boundary as the
    // effective mode/model/tool policy above. Later RPC changes belong to the
    // next request and remain queued on the live session; draining only the
    // live copy after async setup would either misreport them on this request
    // or let the state snapshot resurrect already-consumed notices at sync.
    const contextDeltas = takeContextDeltas(session.metadata)
    takeContextDeltas(state.metadata)
    // Instruction-file freshness (DSH reconciliation parity, delivered as a
    // volatile layer): files edited mid-session announce themselves with
    // fresh content on this turn instead of silently going stale until a
    // reload. Runs against the live session metadata so the recorded digest
    // baseline persists with the transcript.
    const instructionUpdates = await instructionFileUpdateLayer(
      sessionProjectRoot(session),
      session.metadata as Record<string, unknown>,
    )
    if (session.metadata.instruction_file_digests !== undefined) {
      state.metadata.instruction_file_digests = session.metadata.instruction_file_digests
    }
    if (previous) {
      state.totalCacheReadTokens = previous.totalCacheReadTokens
      state.totalCacheCreationTokens = previous.totalCacheCreationTokens
    }
    this.states.set(session.id, state)
    this.liveStates.set(session.id, state)
    installMessageJournal(state, controls.journal)
    // Result checks look only at what this turn ran, not the whole history.
    const executionsBefore = state.toolExecutions.length
    const projectRoot = sessionProjectRoot(session)
    // Anchor the pre-mutation baseline before any tool runs. Non-blocking:
    // a whole-project typecheck costs seconds and read-only turns must not pay it.
    const editFeedback = this.options.editDiagnostics
      ? this.options.createEditFeedback?.(projectRoot) ?? new EditFeedback(projectRoot)
      : undefined
    state.metadata.project_root = projectRoot
    state.metadata.interaction_mode = session.interactionMode
    state.metadata.plan_mode = session.planMode
    // Facts the goal tools authorise against. Written per turn because
    // authority is a property of THIS turn, not of the session: a human turn
    // may open or redefine a goal, while an automatic round may only conclude
    // one. Evidence starts false so a completion claim cannot inherit proof
    // from a previous turn.
    state.metadata.goal_turn_round = controls.goalRound ?? undefined
    state.metadata.goal_turn_human = controls.goalRound === undefined && (controls.origin ?? 'human') === 'human'
    state.metadata.turn_origin = controls.origin ?? (controls.goalRound === undefined ? 'human' : 'goal')
    delete state.metadata.pending_interaction_mode
    const agent = this.options.agentDefinitions?.get(session.agentId)
    if (this.options.agentDefinitions && !agent) {
      throw new ValidationError('agent_id', 'is not a registered agent profile', session.agentId)
    }
    const model = route?.ok ? route.model : agent?.model || session.model || this.options.model
    const modeAgent = interactionModeAgent(this.options.agentDefinitions, session.interactionMode)
    if (modeAgent === null) {
      throw new ValidationError(
        'interaction_mode',
        'does not have a registered enforcement profile',
        session.interactionMode,
      )
    }
    // Deferred loading is resolved per turn, against this session's transcript.
    // `options.tools` is a snapshot taken once at construction, so it can only
    // ever be the full surface; the registry is the only thing that knows which
    // deferred schemas the transcript has already revealed. Falls back to the
    // snapshot whenever deferral is off, which keeps every embedding that
    // passes no registry on exactly its old behaviour.
    // Lean prompt profile (off by default): core tools only, short descriptions.
    const lean = this.options.promptProfileForSession?.(session, {
      model,
      ...(contextLimit === undefined ? {} : { contextLimit }),
      ...(route?.ok ? { profile: route.profile } : {}),
    }) === 'lean'
    // The lean set never includes ToolSearchTool, so under deferred loading its
    // deferrable members (check_command, the CSV/Xlsx tools, AskUserQuestionTool)
    // could never be loaded. Lean selects from the full registered surface; the
    // set is already small, which is what deferral exists to achieve.
    const availableTools = this.options.toolRegistry?.deferredToolLoading
      ? lean
        ? this.options.toolRegistry.definitions()
        : deferredSurfaceForAgent(this.options.toolRegistry, state.messages, agent, modeAgent)
      : this.options.tools
    const selectedTools = toolsForAgent(availableTools, agent)
    const modeTools = toolsForAgent(selectedTools, modeAgent)
    const resumedSubagent = session.metadata.session_kind === 'subagent'
    if (resumedSubagent) state.metadata.status = 'running'
    const swarmAdapter = this.resolveSwarmAdapterForTurn(session, resumedSubagent)
    const isSwarmTool = (toolName: string): boolean => {
      if (!swarmAdapter) return false
      const liveTools = swarmAdapter.refreshTools ? swarmAdapter.refreshTools() : swarmAdapter.tools
      return liveTools.some(tool => tool.function.name === toolName)
    }
    const surfaceTools = resumedSubagent ? toolsForResumedSubagent(modeTools, session.metadata) : modeTools
    const baseTools = lean && surfaceTools ? selectLeanTools(surfaceTools) : surfaceTools
    const tools = swarmAdapter?.tools.length
      ? mergeToolDefinitions(baseTools ?? [], swarmAdapter.tools)
      : baseTools
    // The session's own mode wins over the runner default, so the pin reaches
    // the permission broker rather than only the status line. Ignore a stale
    // `'plan'` value left by older transcripts: plan enforcement comes from
    // `interactionMode`, while the underlying permission policy defaults to auto/accept-all.
    const underlyingSessionPermission = (raw: unknown): PermissionMode | undefined => {
      const parsed = permissionModeValue(raw)
      return parsed && parsed !== 'plan' ? parsed : undefined
    }
    const sessionPermissionMode = underlyingSessionPermission(session.permissionMode) ?? this.options.permissionMode
    const configuredPermissionMode = permissionModeForInteraction(session.interactionMode, sessionPermissionMode)
    const permissionMode = resumedSubagent
      ? permissionModeForResumedSubagent(configuredPermissionMode, session.metadata)
      : configuredPermissionMode
    const permissionModeProvider = (): PermissionMode => {
      const liveConfigured = permissionModeForInteraction(
        session.interactionMode,
        underlyingSessionPermission(session.permissionMode) ?? sessionPermissionMode,
      )
      const live = resumedSubagent
        ? permissionModeForResumedSubagent(liveConfigured, session.metadata)
        : liveConfigured
      // New sub-agents inherit this metadata, so they must see the live main
      // runtime policy rather than the mode frozen when this turn began.
      state.metadata.permission_mode = live
      return live
    }
    state.metadata.permission_mode = permissionMode
    let runSafety: RunSafety | undefined
    try {
      runSafety = await this.options.runSafetyForSession?.(session, projectRoot)
    } catch (error) {
      // Without the floor every write and command asks, as before; say why.
      yield {
        type: 'notification',
        payload: { level: 'warning', message: `The safety floor did not start, so writes and commands ask: ${error instanceof Error ? error.message : String(error)}` },
      }
    }
    const promptAgent = modeAgent ?? agent
    // The prompt describes the always-loaded core; loaded deferred tools carry
    // their own schemas. Loading one must not re-render the system prompt.
    const deferrable = this.options.toolRegistry?.deferredToolLoading
      ? new Set(this.options.toolRegistry.deferredCatalog(session.agentId).map(entry => entry.name))
      : new Set<string>()
    const coreTools = tools?.filter(tool => !deferrable.has(tool.function.name))
    const bootstrapPrompt = lean
      ? buildLeanSystemPrompt({
        cwd: session.cwd,
        model,
        date: localDay(new Date()),
        toolNames: (tools ?? []).map(tool => tool.function.name),
        commandSandbox: (permissionMode === 'auto' || localOnlyActive()) && runSafety?.commandSandbox() !== undefined,
        localOnly: localOnlyActive(),
        projectInstructions: await readLeanProjectInstructions(session.cwd),
      })
      : await this.bootstrapSystemPrompt(
        session,
        model,
        coreTools,
        promptAgent?.name ?? session.agentId,
      )
    const memory = this.options.agentMemory ? await this.options.agentMemory(session) : undefined
    await captureUserWorkflowMemory(displayText, memory, { projectRoot })
    const contextControls = readContextControls(session.metadata)
    if (!memory && (contextControls.pins.length || contextControls.excluded.length)) throw new Error('Session context controls require an available memory host')
    const selfMemory = this.options.agentSelfMemory ? await this.options.agentSelfMemory(session) : undefined
    // Memory enters the system prompt once per session, as a snapshot; what
    // is written later travels with the next message instead. Re-rendering
    // it each turn — the agent is told to record what it learns, and other
    // sessions write the shared global files — changed the system prompt
    // between almost every pair of turns, and each change re-billed the
    // whole conversation at the provider's cache-write price.
    const memoryState = await this.memoryForTurn(session, memory, selfMemory, contextControls)
    const memorySources = memoryState.sources
    const recoveredSubagents = this.options.subagentCoordinator
      ? recoverSubagentSnapshots(
        session.messages,
        session.id,
        persistedSubagentSnapshotValues(session.metadata),
      )
      : []
    this.options.subagentCoordinator?.hydrateDelivered?.(
      persistedSubagentDeliveryValues(session.metadata),
    )
    const restoredSubagentCount = this.options.subagentCoordinator
      ?.restore?.(session.id, recoveredSubagents) ?? 0
    // Assembled through the layered pipeline: every system layer is fixed for
    // the session, so identical turns send a byte-identical prefix; what
    // changed rides with the message (turnSegments). Every layer keeps a name
    // for provenance digests.
    // The goal's rules are fixed; its status (round, phase, criteria evidence)
    // moves every goal round, so it travels with the message, and only when
    // it differs from what the model was last told.
    const goalTools = tools?.some(tool => tool.function.name === 'update_goal') ?? false
    const lastGoalStatus = this.deliveredGoalStatus.get(session.id) ?? ''
    const currentGoal = goalTools ? renderGoalStatus(getGoal(session.metadata, session.id)) : ''
    // No goal is the default and needs no announcement; a cleared one does.
    const goalStatus = currentGoal || (lastGoalStatus ? 'The goal was cleared; no goal is set for this session.' : '')
    const goalChanged = currentGoal !== lastGoalStatus
    if (goalTools) this.deliveredGoalStatus.set(session.id, currentGoal)
    // The prompt keeps the date it was built with; a new day is news for the turn.
    const today = localDay(new Date())
    const promptDay = this.snapshots.promptDay.get(session.id)
    this.snapshots.promptDay.set(session.id, today)
    let approvedLessons = ''
    if (this.options.lessonsForTurn) {
      try { approvedLessons = await this.options.lessonsForTurn(session, displayText, signal) }
      catch (error) { if (!signal.aborted) console.error('Approved lesson recall failed:', error) }
      signal.throwIfAborted()
    }
    const explicitImmortalsPrompt = /^\/(?:immortals|swarm)\s+\S/i.test(displayText.trim())
      || /^\/(?:immortals|swarm)\s+\S/i.test(text.trim())
    const explicitImmortalsDirective = explicitImmortalsPrompt
      && swarmAdapter
      && !(swarmAdapter.contextNotice?.includes('[Immortals Coordinator'))
      ? buildSwarmCoordinatorActivationNotice({ active: true, head: 0, explicitInvocation: true })
      : ''
    const activeChecklistNotice = (() => {
      const saved = session.metadata.xerxes_todos_v1
      if (!Array.isArray(saved) || saved.length === 0) return ''
      const items = saved.filter(
        (item): item is { content: string; status: string } =>
          Boolean(item && typeof item === 'object'
            && typeof (item as Record<string, unknown>).content === 'string'
            && typeof (item as Record<string, unknown>).status === 'string'),
      )
      if (!items.some(item => item.status === 'in_progress' || item.status === 'pending')) return ''
      const hasTodoInTranscript = state.messages.some(msg => msg.role === 'tool' && msg.name === 'TodoWriteTool')
      if (hasTodoInTranscript) return ''
      const lines = items.slice(0, 12).map((item, idx) => {
        const mark = item.status === 'completed' ? '[x]' : item.status === 'in_progress' ? '[~]' : '[ ]'
        return `${idx + 1}. ${mark} ${item.content}`
      })
      return `Active checklist preserved across compaction (call TodoWriteTool to update or complete steps):\n${lines.join('\n')}`
    })()
    const renderedContextDeltas = [
      renderContextDeltas(contextDeltas),
      swarmAdapter?.contextNotice?.trim() ?? '',
      explicitImmortalsDirective,
      activeChecklistNotice,
    ].filter(Boolean).join('\n\n')
    const turnSegments = assembleTurnContext({
      approvedLessons,
      ...(promptDay && promptDay !== today ? { dateChange: `Today's date is now ${today}.` } : {}),
      ...(goalChanged ? { goalStatus } : {}),
      contextDeltas: renderedContextDeltas,
      // The lean prompt re-reads the instruction files every turn, within its
      // budget; the update layer would resend whole files.
      ...(instructionUpdates && !lean ? { instructionUpdates } : {}),
      memoryChanges: memoryState.changes,
      selfMemoryChanges: memoryState.selfChanges,
      recoveredSubagents: restoredSubagentCount
        ? `${restoredSubagentCount} delegated task handle(s) were recovered from this resumed transcript after their daemon process ended. TaskListTool, TaskGetTool, PeekAgent, and AwaitAgents expose honest terminal snapshots: completed output is preserved, while work last seen active is marked interrupted and must be explicitly restarted with ResetAgent or respawned. Do not retry stale ids as if they were still running.`
        : '',
    })
    // Only where the loop really compacts: with no context limit or a zero
    // threshold nothing is summarized, and the promise would be false.
    // Frozen per session: the context limit can arrive late (models.dev loads
    // in the background), and the prompt must not gain this line mid-session.
    const compacts = this.snapshots.compaction.get(session.id)
      ?? (Boolean(contextLimit && contextLimit > 0) && (this.options.autoCompactThreshold?.() ?? DEFAULT_AUTO_COMPACT_THRESHOLD) > 0)
    this.snapshots.compaction.set(session.id, compacts)
    // When to recall, record and search. Goals are used because their policy says
    // when; the learning tools had only per-tool notes and were never called.
    const learningPolicy = this.snapshots.learningPolicy.get(session.id) ?? learningPolicyPrompt({
      tools: new Set((tools ?? []).map(tool => tool.function.name)),
      reflection: this.options.reflectionMode?.(session) ?? 'all',
    })
    this.snapshots.learningPolicy.set(session.id, learningPolicy)
    const combinedAddendum = [
      systemPromptAddendum(session),
      swarmAdapter?.promptOverlay?.trim() ?? '',
    ].filter(Boolean).join('\n\n')
    // Lean: the terse prompt is the whole system prompt (about 3K tokens with
    // the core tool schemas). Turn context, goals and lessons still ride with
    // the user message.
    const systemSegments = lean
      ? [
          { name: 'bootstrap', text: bootstrapPrompt },
          ...(swarmAdapter?.promptOverlay?.trim() ? [{ name: 'swarm', text: swarmAdapter.promptOverlay.trim() }] : []),
        ]
      : assembleContextLayers({
      learningPolicy,
      addendum: combinedAddendum,
      ...(compacts ? { compaction: 'Long conversations are summarized automatically when context fills, and work continues. Do not cut work short, skip verification, or hand off because the conversation is long.' } : {}),
      agentPrompt: promptAgent?.systemPrompt ?? '',
      bootstrap: bootstrapPrompt,
      memory: memoryState.section,
      modeHint: modeSwitchHint(
        session.interactionMode,
        tools?.some(tool => tool.function.name === 'SetInteractionModeTool') ?? false,
      ),
      selfMemory: memoryState.selfSection,
      subagentJoin: this.options.subagentCoordinator
        ? 'Background subagents are joined before the parent turn ends. Integrate their delivered results in this turn; do not promise synthesis in a later turn.'
        : '',
      delegationModels: this.delegationModelsFor(session, tools),
      // Read every turn, not cached: the chip can change it mid-conversation.
      // With a data boundary, a cloud model that may not open private files
      // is told to lead: local agents do the file work and report results.
      delegationMode: tools?.some(tool => DELEGATING_TOOLS.has(tool.function.name))
        ? [delegationModePrompt(delegationModeOf(session.metadata)), this.options.dataBoundaryForSession?.(session)?.instruction?.() ?? ''].filter(Boolean).join('\n\n')
        : '',
      // Deferred loading hides most of the surface from the request. Without
      // this the model is simply told it has sixteen tools and concludes the
      // rest do not exist — it answered "I can't use AgentTool, it's not in my
      // available tool list" rather than searching for it. The hiding half and
      // the discovery half only work as a pair.
      goalPolicy: goalTools ? goalPolicyPrompt(DEFAULT_BLOCKED_AFTER_CONSECUTIVE_ROUNDS) : '',
      deferredCatalog: renderDeferredCatalog(
        this.options.toolRegistry?.deferredToolLoading
          ? this.options.toolRegistry.deferredCatalog(session.agentId)
          : [],
        // Only the core is subtracted, never what was loaded since: the list
        // is fixed for the session, so loading a tool leaves the prompt alone.
        new Set((coreTools ?? []).map(tool => tool.function.name)),
      ),
      toolGuidance: this.options.toolRegistry && coreTools?.length
        ? renderToolGuidance(
          this.options.toolRegistry.guidanceForTools(
            coreTools.map(tool => tool.function.name),
            session.agentId,
          ),
        )
        : '',
    })
    // Measure only the always-on system layers: turn context and conversation
    // have their own window accounting. This report never rewrites prompt text.
    const promptBudget = evaluateBudget(measureLayers(systemSegments))
    // Fingerprint the assembled layers before the request fires: any later
    // "why did this turn behave differently?" is a metadata diff, not a guess.
    const provenance = {
      ...(session.activeTurnId ? { turnId: session.activeTurnId } : {}),
      layers: [...layerDigests(systemSegments), ...layerDigests(turnSegments).map(digest => ({ ...digest, name: 'turn:' + digest.name }))],
      budget: promptBudget,
      recordedAt: Date.now(),
    }
    recordAssemblyProvenance(session.metadata, provenance)
    // The loop snapshots metadata before assembly and replaces the session's
    // copy on synchronization; keep the new record in both, including errors.
    recordAssemblyProvenance(state.metadata, provenance)
    const systemPrompt = systemSegments.map(segment => segment.text).join('\n\n')
    const permissionBroker = this.options.interactions?.permissionBroker(session.id) ?? this.options.permissionBroker
    // Publish the request scaffolding the daemon's context meter cannot see.
    // Pricing the window from `session.messages` alone omits the system prompt
    // and every tool schema — the largest fixed cost in the request — which is
    // why auto-compaction fired late on tool-heavy sessions.
    session.requestScaffold = {
      capturedAt: Date.now(),
      memorySources,
      systemSegments: systemSegments.map(({ name, text }) => ({ name, text })),
      ...(systemPrompt ? { systemPrompt } : {}),
      ...(tools ? { toolSchemas: tools.map(tool => tool as unknown as Readonly<Record<string, unknown>>) } : {}),
    }
    const unattendedTurn = getGoal(session.metadata, session.id)?.phase === 'active'
      || state.metadata.goal_turn_human !== true
    const effectiveAutoAnswerMs = this.options.questionAutoAnswerMs
      ?? (unattendedTurn ? DEFAULT_QUESTION_AUTO_ANSWER_MS : 0)
    const baseToolExecutor = interactiveToolExecutor(this.options.toolExecutor, this.options.interactions, session.id, effectiveAutoAnswerMs)
    const editedToolExecutor = baseToolExecutor && editFeedback ? editFeedback.wrap(baseToolExecutor) : baseToolExecutor
    const toolExecutor: ToolExecutor | undefined = swarmAdapter
      ? {
          execute: (call, context, execSignal) => {
            if (isSwarmTool(call.function.name)) {
              return swarmAdapter.executor.execute(call, context, execSignal)
            }
            if (!editedToolExecutor) {
              throw new Error(`No tool executor registered for "${call.function.name}"`)
            }
            return editedToolExecutor.execute(call, context, execSignal)
          },
        }
      : editedToolExecutor
    const auditContext = {
      sessionId: session.id,
      agentId: session.agentId,
      ...(session.activeTurnId ? { turnId: session.activeTurnId } : {}),
    }
    this.options.auditEmitter?.emitTurnStart({ ...auditContext, prompt: displayText })
    let auditTurnEnded = false
    let resumedSubagentOutcome: 'cancelled' | 'completed' | 'error' = 'completed'
    const subagentCohort = this.options.subagentCoordinator?.begin(session.id)
    // Resolve thinking per turn rather than once per session, because the
    // strongest signal can change on every prompt: ultra mode wins first,
    // then an escalation keyword in this turn's text, then the session
    // defaults above. `session.ultraMode === true` narrows the optional
    // in-memory flag so both absent and false mean "no ultra override".
    const thinking = resolveTurnThinking({
      defaults: {
        ...(providerDefaults?.thinking !== undefined ? { enabled: providerDefaults.thinking } : {}),
        ...(providerDefaults?.thinkingBudget !== undefined ? { budgetTokens: providerDefaults.thinkingBudget } : {}),
        // The session's own effort wins over the runner default, so two open
        // sessions can run at different efforts and a resumed one continues at
        // the effort it was held at.
        ...(defaultEffort !== undefined)
          ? { effort: defaultEffort }
          : {},
      },
      prompt: text,
      ultraMode: session.ultraMode === true,
    })
    // Validated attachments become image_url data-URL parts on the user
    // message so every existing provider mapping (OpenAI parts, Anthropic
    // image blocks) works unchanged. Text-only turns keep string content.
    const images = controls.images ?? []
    // The turn context goes in front of the user's words and is persisted
    // with them, so later requests replay it unchanged; the transcript keeps
    // showing only what the user typed (displayText).
    const turnContext = renderTurnContext(turnSegments)
    const providerText = turnContext ? `${turnContext}\n\n${text}` : text
    const userMessage: MessageContent = images.length
      ? [{ type: 'text', text: providerText }, ...imageUrlContentParts(images)]
      : providerText
    let pendingAgentEventSnapshots: readonly SpawnedAgentSnapshot[] = []
    // This turn's tool calls, for the repeated-command plugin suggestion.
    const turnToolCalls: ToolCall[] = []
    let turnErrored = false
    let turnFinished = false
    try {
      swarmAdapter?.onTurnStart?.()
      if (!promptBudget.ok) {
        // Identity is the set of exceeded caps, not their changing sizes or
        // order. Session metadata survives runner rebuilds and transcript resume.
        const warningKey = 'context_prompt_budget_warnings'
        const rawWarnings = session.metadata[warningKey]
        const warnedSets = Array.isArray(rawWarnings)
          ? rawWarnings.filter((value): value is string => typeof value === 'string')
          : []
        const overageSet = JSON.stringify(promptBudget.overages.map(overage => overage.layer).sort())
        if (!warnedSets.includes(overageSet)) {
          const nextWarnings = [...warnedSets, overageSet]
          session.metadata[warningKey] = nextWarnings
          state.metadata[warningKey] = nextWarnings
          const details = promptBudget.overages.map(overage =>
            `${overage.layer}: ${overage.chars} chars / ~${overage.estimatedTokens} tokens (budget ${overage.budget} tokens). ${overage.reason}`,
          ).join(' ')
          yield {
            type: 'notification',
            payload: {
              level: 'warning',
              message: `Always-on prompt budget exceeded. ${details} Prompt content is unchanged; nothing was truncated.`,
              prompt_budget: promptBudget,
            },
          }
        }
      }
      // Fallback model chain (Claude Code fallback-model parity): when the
      // primary provider fails terminally with an overload-class error before
      // any content streamed, the turn restarts once on the configured
      // fallback model. Restarting after content would duplicate streamed
      // text, so the fallback is strictly pre-content and exactly once.
      const fallbackModel = requiresLocal ? undefined : this.options.fallbackModel
      const fallbackFactory = routedProvider?.providerOverrides ? routedProvider.createLlmForModel : this.options.createLlmForModel
      let attemptModel = model
      // Data boundary outbound gate (off by default): every model call of this
      // turn is checked, approved when asked, and logged before it leaves.
      const gateFor = (candidate: string): OutboundGateContext | undefined => {
        const context = this.options.outboundGateForSession?.(session, candidate)
        return context && route?.ok ? { ...context, trust: route.trust, provider: route.profile } : context
      }
      let attemptLlm = gateLlmClient(routedProvider?.llm ?? this.options.llm, gateFor(model))
      let fallbackAttempted = false
      // The cascade: when escalation decides a failed check gets another
      // attempt, the loop runs again inside this turn with the feedback as
      // the next (harness) message, then checks again. The escalation ladder
      // bounds it; MAX_CASCADE_ROUNDS is only a backstop.
      let attemptMessage: MessageContent = userMessage
      let cascadeRound = 0
      for (;;) {
        const openAi = openAiOutputTokens(attemptModel, routedProvider?.providerOverrides ?? this.options.providerOverrides ?? {})
        const configuredMaxTokens = this.options.maxTokens === -1 && !openAi ? undefined : this.options.maxTokens
        const maxTokens = requiresLocal ? undefined : configuredMaxTokens ?? (routedProvider?.maxOutputTokens ?? this.options.maxOutputTokens)?.(attemptModel)
        const liveMaxTokens = openAi ? this.options.maxTokensProvider : undefined
        const maxTokensProvider = !requiresLocal && liveMaxTokens ? () => resolveMaxOutputTokens(
          liveMaxTokens(attemptModel, session),
          (routedProvider?.maxOutputTokens ?? this.options.maxOutputTokens)?.(attemptModel),
        ) : undefined
        const retryPolicy = requiresLocal ? this.options.localProviderRetryPolicy ?? DEFAULT_RETRY_POLICY : retryPolicyForModel(attemptModel, routedProvider?.providerOverrides ?? this.options.providerOverrides)
        const routeBaseUrl = (routedProvider?.providerOverrides ?? this.options.providerOverrides)?.base_url
        const recoverEngine: RecoverEngine | undefined = requiresLocal ? undefined : this.options.recoverEngineFor?.({
          baseUrl: typeof routeBaseUrl === 'string' ? routeBaseUrl : undefined,
          model: attemptModel,
        })
        // Forward explicit off/none efforts to every provider so server-default
        // thinking (Gemini, Vertex, OpenAI Responses/Codex, Bonsai, Claude Code,
        // and SSH relays) is actually disabled rather than silently ignored.
        const explicitOffEffort = sessionEffort !== undefined
          && ['off', 'none', 'disabled'].includes(sessionEffort.trim().toLowerCase())
        const thinkingRequest = thinking
          ? {
              ...(thinking.budgetTokens === undefined ? {} : { budgetTokens: thinking.budgetTokens }),
              effort: thinking.effort,
            }
          : explicitOffEffort
            ? { effort: 'none' }
            : undefined
        let calibration = promptCalibration(contextCalibrationRatio(session.metadata, attemptModel))
        let projectedPrompt: number | undefined
        // Set when a quota error moved the session to a sibling account; announced with the retry.
        let failoverNotice: string | undefined
        const turnEvents = withActiveSession(session, runTurn({
        turnId: session.activeTurnId,
        agentId: promptAgent?.name ?? session.agentId,
        interactionMode: session.interactionMode,
        model: attemptModel,
        sessionId: session.id,
        state,
        userMessage: attemptMessage,
        ...(cascadeRound > 0 ? { userOrigin: 'harness' as const } : {
          ...(providerText === displayText ? {} : { userDisplayText: displayText }),
          ...(harnessOrigin(controls) ? { userOrigin: harnessOrigin(controls)! } : {}),
          ...(controls.actor ? { userActor: controls.actor } : {}),
        }),
        querySource: 'main',
        ...(maxTokens === undefined ? {} : { maxTokens }),
        ...(maxTokensProvider ? { maxTokensProvider } : {}),
        ...(this.options.replyBudgetFor ? { replyBudget: this.options.replyBudgetFor(attemptModel) } : {}),
        permissionMode,
        permissionModeProvider,
        // Accept all does not override Plan first's restrictions. Refuse managed
        // delegation in this combination instead of asking for an exception.
        blockPlanDelegation: name => DELEGATING_TOOLS.has(name)
          && normalizeInteractionMode(session.interactionMode) === 'plan'
          && (underlyingSessionPermission(session.permissionMode) ?? sessionPermissionMode ?? DEFAULT_PERMISSION_MODE) === 'accept-all',
        // Accept all means "don't ask": Plan first then refuses changes instead of prompting.
        planAcceptAll: () => ['plan', 'researcher'].includes(normalizeInteractionMode(session.interactionMode))
          && (underlyingSessionPermission(session.permissionMode) ?? sessionPermissionMode ?? DEFAULT_PERMISSION_MODE) === 'accept-all',
        ...(providerDefaults?.temperature !== undefined ? { temperature: providerDefaults.temperature } : {}),
        ...(providerDefaults?.serviceTier !== undefined ? { serviceTier: providerDefaults.serviceTier } : {}),
        ...(thinkingRequest === undefined ? {} : { thinking: thinkingRequest }),
        ...(providerDefaults?.topK !== undefined ? { topK: providerDefaults.topK } : {}),
        ...(tools ? { tools } : {}),
        ...(systemPrompt ? { systemPrompt, systemPromptRequestOnly: true } : {}),
        ...(systemSegments.length ? { systemSegments } : {}),
        ...(providerDefaults?.topP !== undefined ? { topP: providerDefaults.topP } : {}),
      }, {
        ...(subagentCohort ? {
          awaitAgentEvents: async signal => {
            pendingAgentEventSnapshots = await subagentCohort.waitForResults(signal)
            mergePersistedSubagentSnapshots(state.metadata, pendingAgentEventSnapshots)
            return formatSubagentResults(pendingAgentEventSnapshots)
          },
          acknowledgeAgentEvents: () => {
            if (!pendingAgentEventSnapshots.length) return
            this.options.subagentCoordinator?.consume(pendingAgentEventSnapshots)
            pendingAgentEventSnapshots = []
            const delivered = this.options.subagentCoordinator?.deliveredState?.()
            if (delivered !== undefined) {
              replacePersistedSubagentDeliveries(state.metadata, delivered)
            }
          },
        } : {}),
        ...(controls.drainSteer ? { drainSteer: controls.drainSteer } : {}),
        ...(controls.steerWake ? { steerWake: () => controls.steerWake!() } : {}),
        // Retry patience is owned by the routed provider, not a global default.
        retryDelays: retryPolicy.delaysMs,
        maxSuggestedRetryDelayMs: retryPolicy.maxSuggestedDelayMs,
        llm: attemptLlm,
        // A used-up plan can be healed mid-turn by whatever the user just
        // changed (switched account, new login, edited key): rebuild from the
        // live profile so the loop can compare and retry as the new identity.
        ...(!requiresLocal && !route?.ok && this.options.resolveSessionProvider ? {
          // After a quota error the loop polls this for a new credential; the first poll starts a
          // same-family failover, and once it re-pins the session the next poll returns the new account.
          refreshLlm: (() => {
            let failoverStarted = false
            return () => {
              if (!failoverStarted && this.options.accountFailover) {
                failoverStarted = true
                void this.options.accountFailover(session, attemptModel, 'quota')
                  .then(switched => { if (switched) failoverNotice = `Switched to ${switched.to}: ${switched.reason}.` })
                  .catch(() => undefined)
              }
              const refreshed = this.options.resolveSessionProvider?.(session, attemptModel)?.llm
              return refreshed ? gateLlmClient(refreshed, this.options.outboundGateForSession?.(session, attemptModel)) : undefined
            }
          })(),
        } : {}),
        // A local engine Xerxes started is reloaded once if it loses the model.
        ...(recoverEngine ? { recoverEngine } : {}),
        // Refresh tools between rounds for: (1) mid-turn ToolSearchTool deferred
        // reveals, (2) mid-turn interaction mode transitions (e.g. ExitPlanModeTool
        // approved -> code mode), (3) plugin installs/removals, and (4) swarm tools.
        ...((this.options.toolRegistry || swarmAdapter?.refreshTools) ? {
          refreshTools: (current: readonly ToolDefinition[] | undefined) => {
            let next = current
            if (this.options.toolRegistry) {
              const registry = this.options.toolRegistry
              const liveModeAgent = interactionModeAgent(this.options.agentDefinitions, session.interactionMode) ?? modeAgent
              const modeChanged = liveModeAgent !== modeAgent
              const registered = registry.deferredToolLoading
                ? lean
                  ? registry.definitions()
                  : deferredSurfaceForAgent(registry, state.messages, agent, liveModeAgent)
                : registry.definitions()
              if (modeChanged || (registry.deferredToolLoading && !lean)) {
                const modePermitted = toolsForAgent(toolsForAgent(registered, agent), liveModeAgent)
                const scoped = resumedSubagent ? toolsForResumedSubagent(modePermitted, session.metadata) : modePermitted
                const rebuilt = lean && scoped ? selectLeanTools(scoped) : scoped
                next = rebuilt
              } else {
                const plugins = registered.filter(tool => isPluginToolName(tool.function.name))
                const permitted = toolsForAgent(toolsForAgent(plugins, agent), liveModeAgent) ?? []
                next = withPluginTools(next, resumedSubagent ? toolsForResumedSubagent(permitted, session.metadata) ?? [] : permitted)
              }
            }
            if (swarmAdapter?.refreshTools) {
              const liveSwarmTools = swarmAdapter.refreshTools()
              if (liveSwarmTools.length > 0) {
                next = mergeToolDefinitions(next ?? [], liveSwarmTools)
              }
            }
            return next
          },
        } : {}),
        ...((this.options.hookRunnerForSession || this.options.hookRunner) ? { hookRunner: this.options.hookRunnerForSession?.(session) ?? this.options.hookRunner } : {}),
        ...(permissionBroker ? { permissionBroker } : {}),
        ...(this.options.policy ? { policy: this.options.policy } : {}),
        ...dataBoundaryDependency(this.options.dataBoundaryForSession?.(session)),
        ...(runSafety ? { runSafety } : {}),
        ...(() => {
          const review = this.options.autoReviewFor?.(session)
          return review === undefined ? {} : {
            autoReviewer: createLlmAutoReviewer({ llm: attemptLlm, model: review.model ?? attemptModel, timeoutMs: review.timeoutMs }),
          }
        })(),
        ...(this.options.maxNetworkRetries === undefined ? {} : { maxNetworkRetries: this.options.maxNetworkRetries }),
        ...(toolExecutor ? { toolExecutor } : {}),
        ...(this.options.reduceContext ? { reduceContext: async (messages, signal) => {
          try {
            return await this.options.reduceContext!(messages, signal, session)
          } finally {
            // The host records archive/failure metadata and clears file_reads on the
            // session. Keep them in the turn state too, which replaces session metadata on save.
            for (const key of ['compaction_history', 'last_compaction', 'last_compaction_failure', 'file_reads']) {
              if (session.metadata[key] !== undefined) state.metadata[key] = session.metadata[key]
            }
            if (!Object.hasOwn(session.metadata, CONTEXT_CALIBRATION_METADATA_KEY)) {
              delete state.metadata[CONTEXT_CALIBRATION_METADATA_KEY]
              calibration = promptCalibration(1)
            }
          }
        } } : {}),
        contextCompactionDue: (messages, observedPromptTokens) => {
          const limit = contextLimit
          if (!limit || limit <= 0) return false
          // A share of the window (0.6) or a token count (400000); 0 is off.
          const due = compactionThresholdTokens(limit, this.options.autoCompactThreshold?.() ?? DEFAULT_AUTO_COMPACT_THRESHOLD)
          if (due <= 0) return false
          const projected = calibration.project(estimateContextTokens(messages as unknown as Record<string, unknown>[], {
            model: attemptModel,
            ...(systemPrompt ? { systemPrompt } : {}),
            ...(session.requestScaffold?.toolSchemas ? { toolSchemas: session.requestScaffold.toolSchemas } : {}),
          }), observedPromptTokens)
          // Kept on the session so the pre-turn check and the context meter
          // start from the measured ratio instead of the raw heuristic.
          if (observedPromptTokens !== undefined) {
            state.metadata[CONTEXT_CALIBRATION_METADATA_KEY] = { model: attemptModel, ratio: Math.round(calibration.ratio * 1000) / 1000 }
          }
          projectedPrompt = projected
          // Same scale as the context meter: a share of the window. The model's
          // output ceiling is not subtracted here — it can be half the window
          // (Mistral Large 4: 262K of 524K), which compacted at 40% full. The
          // reply's room is reserved per round by `roundOutputRoom` instead.
          return projected >= due
        },
        roundOutputRoom: () => contextLimit && contextLimit > 0 && projectedPrompt !== undefined
          ? contextLimit - projectedPrompt
          : undefined,
        persistToolResult: this.toolResultPersister(session),
        // Declared per tool at registration. Absent, the loop stays strictly
        // sequential, so an undeclared tool can never be run concurrently by
        // accident.
        ...((this.options.toolCapabilities || swarmAdapter?.capabilities) ? {
          capabilities: (toolName: string, agentId?: string, args?: Readonly<Record<string, unknown>>) => {
            if (isSwarmTool(toolName) && swarmAdapter?.capabilities) {
              return swarmAdapter.capabilities(toolName, agentId, args)
            }
            return this.options.toolCapabilities
              ? this.options.toolCapabilities(toolName, agentId, args)
              : { concurrencySafe: false, interruptBehavior: 'cancel' as const }
          },
        } : {}),
        // Without this the denial guard still stops a refusal loop, but the
        // audit event that records why stays at zero production callers.
        ...(this.options.auditEmitter
          ? { auditToolLoopBlock: (input) => this.options.auditEmitter?.emitToolLoopBlock(input) }
          : {}),
        }, signal))
        const decorate = (item: MultiplexedTurnEvent): DaemonEvent => {
          // Agent tools persist their live manifest into the turn-local state.
          // Mirror only those bounded manifest fields at every event boundary so
          // session.status can report running children before the parent turn
          // completes; the complete state still synchronizes in finally below.
          synchronizeLiveSubagentMetadata(session, state)
          if (item.kind === 'subagent') {
            return {
              type: item.event.type,
              payload: {
                ...item.event.payload,
                session_id: session.id,
                ...(session.activeTurnId ? { turn_id: session.activeTurnId } : {}),
              },
            }
          }
          const event = item.event
          // Evidence references must resolve before the next provider round,
          // while the runner still owns the transcript's final synchronization.
          if (event.type === 'tool_end') session.toolExecutions = [...state.toolExecutions]
          if (event.type === 'tool_start') turnToolCalls.push(event.call)
          accumulateSessionTelemetry(session, event)
          auditStreamEvent(this.options.auditEmitter, event, auditContext, state)
          auditTurnEnded ||= event.type === 'turn_done'
          turnErrored ||= (event.type === 'provider_retry' && event.final)
            || (event.type === 'turn_done' && (event.reason === 'provider_failed' || event.reason === 'turn_failed'))
          turnFinished ||= event.type === 'turn_done'
          return daemonEventFromStream(
            event,
            state,
            session,
            contextLimit,
          )
        }
        // Pre-content buffering: hold status/retry events until the attempt
        // proves it can stream. A terminal overload before any content swaps
        // the whole attempt for the fallback model instead of surfacing.
        const preContent: MultiplexedTurnEvent[] = []
        let sawContent = false
        let restartWithFallback = false
        for await (const item of multiplexTurnEvents(turnEvents, this.options.subagentEvents, session.id)) {
          // The retry after a quota failover names the account it moved to.
          if (failoverNotice && item.kind === 'turn' && item.event.type === 'provider_retry' && !item.event.final) {
            yield { type: 'notification', payload: { level: 'info', message: failoverNotice } }
            failoverNotice = undefined
          }
          if (!sawContent && item.kind === 'turn') {
            const event = item.event
            // Waiting and compaction must be visible before model output exists.
            // permission_request must too: the loop emits it in the permission
            // phase BEFORE any tool_start and then parks on the broker, so a
            // tool-only first round would otherwise never flush the buffer and
            // the client would wait on an approval it was never shown.
            // Keep only terminal failure events buffered for fallback selection.
            if (event.type === 'provider_wait' || event.type === 'compaction'
              || event.type === 'permission_request'
              || (event.type === 'provider_retry' && !event.final)) {
              yield decorate(item)
              continue
            }
            if (
              event.type === 'provider_retry'
              && event.final
              && !fallbackAttempted
              && fallbackModel !== undefined
              && fallbackFactory !== undefined
              && !signal.aborted
            ) {
              const classified = classify(event.error)
              if (classified.kind === ErrorKind.RATE_LIMIT || classified.kind === ErrorKind.PROVIDER_DOWN) {
                restartWithFallback = true
                break
              }
            }
            if (event.type !== 'text' && event.type !== 'thinking' && event.type !== 'tool_start') {
              preContent.push(item)
              continue
            }
            sawContent = true
            for (const buffered of preContent) yield decorate(buffered)
            preContent.length = 0
          }
          yield decorate(item)
        }
        if (!restartWithFallback) {
          for (const buffered of preContent) yield decorate(buffered)
          // Non-blocking hint only: it never creates or installs anything.
          const repeated = signal.aborted ? undefined : detectRepeatedCommand(turnToolCalls)
          if (repeated) {
            yield {
              type: 'notification',
              payload: { level: 'info', message: pluginSuggestionMessage(repeated), plugin_suggestion: { ...repeated } },
            }
          }
          // Result checks: `warn` tells the user only; `enforce` also hands
          // error findings to the model (as edit diagnostics are). A check
          // that cannot run never fails a finished turn.
          if (!signal.aborted && this.options.resultChecksForSession) {
            // The shared cascade (runtime/cascade.ts): the same checks and
            // ladder one-shot runs and the SDK use. A clean check resets the
            // session's ladder.
            const hooks: CascadeHooks = {
              checks: () => this.options.resultChecksForSession!(session),
              ...(this.options.escalationForSession ? { escalate: findings => this.options.escalationForSession!(session, findings) } : {}),
              ...(this.options.consultAdvisor ? { consultAdvisor: (request, consultSignal) => this.options.consultAdvisor!(session, request, consultSignal) } : {}),
              // Under accept-all the user chose to let the run change anything.
              ...(runSafety && permissionMode !== 'accept-all' ? { inputFindings: () => runSafety.inputFindings() } : {}),
            }
            const check = await cascadeCheck(state, executionsBefore, projectRoot, hooks)
            if (check.checkError !== undefined) {
              yield { type: 'notification', payload: { level: 'warning', message: `Result checks did not run: ${check.checkError}` } }
            }
            if (check.escalationError !== undefined) {
              yield { type: 'notification', payload: { level: 'warning', message: `Escalation did not run: ${check.escalationError}` } }
            }
            if (check.findings.length) {
              yield {
                type: 'notification',
                payload: { level: 'warning', message: renderFindings(check.findings), result_checks: check.findings.map(finding => ({ ...finding })) },
              }
            }
            const escalation = check.escalation
            if (escalation) {
              yield { type: 'notification', payload: { level: escalation.level, message: escalation.message, escalation: { action: escalation.action } } }
            }
            const next = await cascadeNext(check, hooks, signal)
            if (next.advisor?.answered === true) {
              yield { type: 'notification', payload: { level: 'info', message: 'Escalation: the advisor answered; the model retries with its advice.' } }
            } else if (next.advisor?.answered === false) {
              yield { type: 'notification', payload: { level: 'warning', message: `Advisor consult failed: ${next.advisor.error}` } }
            }
            if (next.feedback !== undefined) {
              if (!signal.aborted && !turnErrored && cascadeRound < MAX_CASCADE_ROUNDS - 1) {
                cascadeRound += 1
                attemptMessage = next.feedback
                continue
              }
              // Cancelled, failed or past the backstop: the model reads it next turn.
              state.messages.push({ role: 'user', content: next.feedback, origin: 'harness' })
            } else if (next.enforceMessage !== undefined) {
              state.messages.push({ role: 'user', content: next.enforceMessage, origin: 'harness' })
            }
          }
          // What the task wrote this turn, by any tool or script, kept with the
          // task for its Outputs list. A scan that fails never fails the turn.
          if (runSafety && !signal.aborted) {
            try {
              const written = await runSafety.outputs()
              // On the turn's state: it is what the runtime writes back to the task.
              if (written) state.metadata[TASK_OUTPUTS_KEY] = withTurnOutputs(taskOutputsOf(state.metadata), written, state.turnCount)
            } catch (error) {
              yield { type: 'notification', payload: { level: 'warning', message: `The task's outputs could not be listed: ${error instanceof Error ? error.message : String(error)}` } }
            }
          }
          break
        }
        fallbackAttempted = true
        // The failed attempt already pushed the user message and bumped
        // turnCount — runTurn does both unconditionally on every invocation.
        // It produced no assistant content (the restart is strictly
        // pre-content), so roll both back or the fallback attempt appends the
        // prompt a second time and the transcript keeps a duplicate user turn.
        // Search backwards rather than assuming the message is last: a steer
        // drained at the round boundary may have been appended after it.
        const pushedIndex = state.messages.findLastIndex(
          message => message.role === 'user' && message.content === attemptMessage,
        )
        if (pushedIndex >= 0) {
          state.messages.splice(pushedIndex, 1)
          if (state.turnCount > 0) state.turnCount -= 1
        }
        // Narrowed by the restart condition above: both are defined here.
        const nextModel = fallbackModel as string
        const nextFactory = fallbackFactory as (model: string) => LlmClient
        attemptModel = nextModel
        attemptLlm = gateLlmClient(nextFactory(nextModel), gateFor(nextModel))
        yield {
          type: 'notification',
          payload: {
            level: 'warning',
            message: `Provider overloaded before the reply started; retrying the turn on fallback model '${nextModel}'`,
          },
        }
      }
    } catch (error) {
      turnErrored = true
      if (resumedSubagent) resumedSubagentOutcome = signal.aborted ? 'cancelled' : 'error'
      this.options.auditEmitter?.emitError({
        ...auditContext,
        errorType: error instanceof Error ? error.name : 'Error',
        errorMessage: error instanceof Error ? error.message : String(error),
        context: 'agent_turn_runner',
      })
      throw error
    } finally {
      swarmAdapter?.onTurnEnd?.()
      if (resumedSubagent) {
        state.metadata.status = signal.aborted ? 'cancelled' : resumedSubagentOutcome
      }
      subagentCohort?.close()
      if (!auditTurnEnded) {
        this.options.auditEmitter?.emitTurnEnd({ ...auditContext, content: latestAssistantContent(state) })
      }
      if (this.options.memory) {
        makeTurnIndexerHook(this.options.memory, {
          ...(this.options.memoryMinChars === undefined ? {} : { minChars: this.options.memoryMinChars }),
        })(
          { agentId: session.agentId, response: latestAssistantContent(state) },
        )
      }
      // Deliver the checker's verdict as a fact rather than leaving the model
      // to claim the edit compiled. Only paths this turn actually mutated are
      // reported, so a repo with pre-existing errors stays quiet.
      if (this.options.editDiagnostics && turnMutatedFiles(state, executionsBefore)) {
        const diagnostics = await editFeedback?.report(signal).catch(() => '')
        if (diagnostics) {
          state.messages.push({ role: 'user', content: diagnostics, origin: 'harness' })
        }
      }
      recordLatestUserDisplayText(state, providerText, displayText, harnessOrigin(controls))
      synchronizeSessionState(session, state)
      if (this.liveStates.get(session.id) === state) this.liveStates.delete(session.id)
      // Like the repeated-command suggestion, this is only a proposal, never an edit.
      // The runtime starts it AFTER its terminal event, and the host tracks its lifetime.
      if (this.options.reflection && controls.afterTurn && turnFinished
        && !turnErrored && !signal.aborted && !resumedSubagent) {
        const completedSession = { ...session, metadata: { ...session.metadata } }
        const durationMs = Date.now() - turnStartedAt
        controls.afterTurn(() => {
          // Preparation, too, is outside terminal-producing work: a bad host
          // setting or snapshot must never turn a successful task into a failure.
          void Promise.resolve().then(() => {
            if (signal.aborted) return
            const mode = this.options.reflectionMode?.(completedSession) ?? 'all'
            if (mode === 'off') return
            const goalAfter = getGoal(completedSession.metadata, completedSession.id)
            const transitioned = goalAfter && (goalAfter.id !== goalBefore?.id || goalAfter.phase !== goalBefore?.phase)
            const trigger = reflectionTrigger({
              ...(transitioned ? { goalPhase: goalAfter.phase } : {}),
              toolCallCount: turnToolCalls.length, turnDurationMs: durationMs,
            })
            if (!trigger || (trigger === 'long_turn' && mode !== 'all')) return
            return this.options.reflection!({ session: completedSession, trigger,
              messages: state.messages.map(message => ({ ...message })), signal })
          }).catch(error => { if (!signal.aborted) console.error('Reflection failed:', error instanceof Error ? error.message : String(error)) })
        })
      }
    }
  }

  stateFor(sessionId: string): AgentState | undefined {
    return this.states.get(sessionId)
  }

  dropSession(sessionId: string): void {
    this.snapshots.drop(sessionId)
    this.states.delete(sessionId)
    this.liveStates.delete(sessionId)
    this.toolResultStores.delete(sessionId)
    // Otherwise only the tracker's LRU bounds a long-lived daemon, and a file
    // read in an evicted session keeps pinning a freshness entry forever.
    fileStateTracker.clearSession(sessionId)
  }

  /**
   * Bounded provider view of an oversized tool result.
   *
   * The bootstrap prompt has always told every agent that large results are
   * stored outside model context and replaced with a preview. Nothing built
   * the store, so that was a promise the runtime did not keep: a single
   * `exec_command` with a raised output cap, or any MCP result (which is
   * truncated nowhere), could put a megabyte into the window. Both halves —
   * the previewer and the off-transcript store — were written and tested
   * already; this is the call site they were missing.
   */
  /** The session's delegated-agent model list, only where the agent can delegate. */
  private delegationModelsFor(session: DaemonSession, tools: readonly ToolDefinition[] | undefined): string {
    if (!this.options.delegationModels) return ''
    if (!tools?.some(tool => DELEGATING_TOOLS.has(tool.function.name))) return ''
    const cached = this.snapshots.delegationModels.get(session.id)
    if (cached !== undefined) return cached
    let rendered = ''
    try { rendered = this.options.delegationModels(session) }
    catch (error) { console.error(`Could not list models for delegated agents: ${error instanceof Error ? error.message : String(error)}`) }
    this.snapshots.delegationModels.set(session.id, rendered)
    return rendered
  }

  private toolResultPersister(session: DaemonSession): (toolName: string, content: string) => string {
    const directory = this.options.toolResultDirectory
    if (!directory) return (_toolName, content) => content
    return (toolName, content) => {
      if (keepsToolResultInline(content)) return content
      let store = this.toolResultStores.get(session.id)
      if (!store) {
        try {
          store = new ToolResultStorage(directory, { inlineLimit: TOOL_RESULT_INLINE_LIMIT_CHARS, sessionId: session.id })
        } catch {
          // An unwritable spill directory must never fail a tool call; the
          // preview below is still worth applying on its own.
          return boundedToolResultPreview(toolName, content, undefined)
        }
        this.toolResultStores.set(session.id, store)
      }
      try {
        const stored = store.maybeStore(toolName, content)
        const reference = typeof stored === 'string' ? ToolResultStorage.parseRef(stored) : undefined
        return boundedToolResultPreview(toolName, content, reference ? store.pathFor(reference) : undefined)
      } catch {
        // The store may become unwritable after construction. Never send the
        // oversized result back into model context; retain the same bounded
        // preview while making the loss of the spill file explicit.
        return boundedToolResultPreview(toolName, content, undefined)
      }
    }
  }


  /**
   * The session's memory for this turn. The first turn (or a change of
   * workspace or context controls) renders the section and snapshots the
   * files behind it; later turns reuse that exact text and report only what
   * changed since the last delivery, for the turn context.
   */
  private async memoryForTurn(
    session: DaemonSession,
    memory: AgentMemory | undefined,
    selfMemory: AgentSelfMemory | undefined,
    controls: ContextControls,
  ): Promise<MemoryForTurn> {
    const self = selfMemory ? await selfMemory.systemPromptAddendum() : ''
    if (!memory && !self) return { section: '', selfSection: '', changes: '', selfChanges: '', sources: [] }
    const key = JSON.stringify([session.cwd, controls.revision, controls.pins, controls.excluded])
    const sourceOptions = { excludedSources: controls.excluded, pinnedMemories: controls.pins }
    const current = memory ? await memory.promptSources(sourceOptions) : new Map<string, MemorySourceText>()
    const known = this.memorySnapshots.get(session.id)
    if (!known || known.key !== key) {
      const sources: MemorySourceText[] = []
      const section = memory ? await memory.toPromptSection({ ...sourceOptions, onSource: source => sources.push(source) }) : ''
      this.memorySnapshots.set(session.id, { key, section, selfSection: self, delivered: current, deliveredSelf: self, sources })
      return { section, selfSection: self, changes: '', selfChanges: '', sources }
    }
    const changes = renderMemoryChanges(known.delivered, current)
    const selfChanges = self === known.deliveredSelf
      ? ''
      : self
        ? '## Self-memory changed since this conversation began; it now reads\n\n' + self
        : '## Self-memory was cleared since this conversation began'
    known.delivered = current
    known.deliveredSelf = self
    return { section: known.section, selfSection: known.selfSection, changes, selfChanges, sources: known.sources }
  }

  private async bootstrapSystemPrompt(
    session: DaemonSession,
    model: string,
    tools: readonly ToolDefinition[] | undefined,
    agentId: string,
  ): Promise<string> {
    const provider = this.options.bootstrapSystemPrompt
    if (!provider) return ''
    const toolSignature = (tools ?? [])
      .map(tool => tool.function.name)
      .sort()
      .join('\u0001')
    // The provider receives the whole session, so every session-scoped input
    // the prompt can reflect — plan mode and the trusted addendum, alongside
    // workspace, model, agent, and tool surface — must stay in the cache key.
    // Per session: the prompt states a git snapshot "from session start",
    // which must not be another session's. Not per day — a new day is told
    // in the turn context instead of re-rendering the prompt. Session first,
    // so drop() can evict its entries.
    const key = [
      session.id,
      session.cwd,
      model,
      session.agentId,
      agentId,
      toolSignature,
      session.planMode === true ? 'plan' : '',
      systemPromptAddendum(session),
    ].join('\u0000')
    const existing = this.bootstrapPrompts.get(key)
    if (existing) return existing
    const prompt = Promise.resolve(provider({ agentId, session, model, tools })).catch(error => {
      this.bootstrapPrompts.delete(key)
      throw error
    })
    this.bootstrapPrompts.set(key, prompt)
    return prompt
  }
}

/**
 * Inline ceiling for a single tool result. Above this the provider sees a
 * preview and a path instead of the bytes. Chosen to sit well under the
 * smallest provider window while still passing ordinary file reads and test
 * output through untouched.
 */
const TOOL_RESULT_INLINE_LIMIT_CHARS = 16_000
const TOOL_RESULT_PREVIEW_CHARS = 4_000

/**
 * Results that reach the model whole. A screenshot is bounded where it is
 * taken (downscaled JPEG) and only the latest stays inline
 * (screenshotSuperseder); spilling it to disk left the model a text preview
 * of base64 and no image, so computer use was blind.
 */
export function keepsToolResultInline(content: string): boolean {
  return content.length <= TOOL_RESULT_INLINE_LIMIT_CHARS || isScreenshotToolResult(content)
}

/**
 * Render the stand-in the provider sees. The envelope is a tag rather than the
 * historical `[tool-result-ref:…]` handle because that handle was resolvable
 * only by the host: the model was handed an opaque id and no way to act on it.
 */
function boundedToolResultPreview(toolName: string, content: string, path: string | undefined): string {
  const compressed = compressToolResult(toolName, content, { maxChars: TOOL_RESULT_PREVIEW_CHARS })
  const attributes = [
    `tool=${JSON.stringify(toolName)}`,
    `chars=${content.length}`,
    `shown=${compressed.compressed.length}`,
    ...(path ? [`path=${JSON.stringify(path)}`] : []),
  ].join(' ')
  const recovery = path
    ? 'The full output is on disk at the path above; read it only if the preview is insufficient.'
    : 'The full output was not retained.'
  return `<persisted-output ${attributes}>\n${compressed.compressed}\n${recovery}\n</persisted-output>`
}

/** True when this turn wrote to the workspace, so a diagnostics pass can earn its latency. */
function turnMutatedFiles(state: AgentState, executionsBefore = 0): boolean {
  return state.toolExecutions.slice(executionsBefore).some(execution => {
    if (typeof execution !== 'object' || execution === null) return false
    const record = execution as { name?: unknown; permitted?: unknown }
    return record.permitted === true && typeof record.name === 'string' && MUTATING_TOOL_NAMES.has(record.name)
  })
}

// Must match the shared agent-event injection block cap. Formatting a larger
// batch here would let the injection layer truncate it after every snapshot was
// acknowledged as delivered.
const MAX_SUBAGENT_RESULT_CHARS = 16_000
const MAX_SINGLE_SUBAGENT_RESULT_CHARS = 16_000
const MAX_INLINE_SUBAGENT_RESULTS = 64

export function formatSubagentResults(
  snapshots: readonly SpawnedAgentSnapshot[],
): readonly string[] {
  if (!snapshots.length) return []
  const visible = snapshots.slice(0, MAX_INLINE_SUBAGENT_RESULTS)
  const omitted = snapshots.length - visible.length
  const descriptors = visible.map(snapshot => {
    const raw = snapshot.lastOutput?.trim() || snapshot.error?.trim() || '(no final output)'
    const tokens = [snapshot.inputTokens, snapshot.outputTokens, snapshot.reasoningTokens]
      .filter((value): value is number => value !== undefined)
      .reduce((total, value) => total + value, 0)
    const metrics = [
      snapshot.toolCalls === undefined ? '' : `tools=${snapshot.toolCalls}`,
      tokens ? `tokens=${tokens}` : '',
    ].filter(Boolean).join(' ')
    return {
      footer: '[/agent result]',
      header: `[agent result id=${JSON.stringify(boundedLabel(snapshot.id))} title=${JSON.stringify(boundedLabel(snapshot.title))} status=${snapshot.status}${metrics ? ` ${metrics}` : ''}]`,
      raw,
    }
  })
  const omission = omitted > 0
    ? `[agent results omitted count=${omitted} total=${snapshots.length}] The full cohort remains available through paged TaskListTool plus TaskGetTool or TaskOutputTool.`
    : ''
  const eventCount = descriptors.length + (omission ? 1 : 0)
  const fixedChars = descriptors.reduce(
    (total, descriptor) => total + descriptor.header.length + descriptor.footer.length + 2,
    0,
  ) + omission.length + Math.max(0, eventCount - 1)
  let outputBudget = Math.max(0, MAX_SUBAGENT_RESULT_CHARS - fixedChars)
  const results: string[] = []
  for (const [index, descriptor] of descriptors.entries()) {
    const remainingAgents = descriptors.length - index
    const fairShare = Math.floor(outputBudget / remainingAgents)
    const output = boundedSubagentOutput(
      descriptor.raw,
      Math.min(MAX_SINGLE_SUBAGENT_RESULT_CHARS, fairShare),
    )
    outputBudget -= output.length
    results.push([descriptor.header, output, descriptor.footer].join('\n'))
  }
  if (omission) results.push(omission)
  return Object.freeze(results)
}

function boundedSubagentOutput(output: string, limit: number): string {
  if (limit <= 0) return ''
  if (output.length <= limit) return output
  const marker = `\n… [subagent output truncated by ${output.length - limit} characters] …\n`
  if (marker.length >= limit) return marker.slice(0, limit)
  const available = Math.max(0, limit - marker.length)
  const head = Math.ceil(available * 0.7)
  return output.slice(0, head) + marker + output.slice(-(available - head))
}

function boundedLabel(value: string, limit = 128): string {
  return value.length <= limit ? value : `${value.slice(0, limit - 1)}…`
}

type MultiplexedTurnEvent =
  | { readonly event: StreamEvent; readonly kind: 'turn' }
  | { readonly event: DaemonEvent; readonly kind: 'subagent' }

/** Yield child lifecycle events while the parent iterator is awaiting a tool. */
async function* multiplexTurnEvents(
  turnEvents: AsyncIterable<StreamEvent>,
  subagentEvents: DaemonSubagentEventSource | undefined,
  sessionId: string,
): AsyncGenerator<MultiplexedTurnEvent> {
  if (!subagentEvents) {
    for await (const event of turnEvents) yield { event, kind: 'turn' }
    return
  }

  const queued: DaemonEvent[] = []
  let wake: (() => void) | undefined
  const unsubscribe = subagentEvents.subscribe(sessionId, event => {
    queued.push(event)
    wake?.()
  })
  const iterator = turnEvents[Symbol.asyncIterator]()
  let nextTurn = iterator.next()

  try {
    while (true) {
      while (queued.length) {
        const event = queued.shift()
        if (event) yield { event, kind: 'subagent' }
      }

      const eventArrived = new Promise<'subagent'>(resolve => {
        wake = () => resolve('subagent')
      })
      const result = await Promise.race([
        nextTurn.then(value => ({ kind: 'turn' as const, value })),
        eventArrived.then(kind => ({ kind })),
      ])
      wake = undefined

      if (result.kind === 'subagent') continue
      if (result.value.done) {
        while (queued.length) {
          const event = queued.shift()
          if (event) yield { event, kind: 'subagent' }
        }
        return
      }
      yield { event: result.value.value, kind: 'turn' }
      nextTurn = iterator.next()
    }
  } finally {
    wake = undefined
    // Close the turn iterator while still subscribed so events published
    // during its cleanup land in the queue, then stop listening and drain
    // the remainder; nothing a child emitted may be silently dropped.
    await iterator.return?.()
    unsubscribe()
    while (queued.length) {
      const event = queued.shift()
      if (event) yield { event, kind: 'subagent' }
    }
  }
}

/** A model question with choices continues with the recommended one after this long unanswered. */
export const DEFAULT_QUESTION_AUTO_ANSWER_MS = 60_000

/** The option marked "(Recommended)", else the first; undefined for an open question. */
export function recommendedOption(options: readonly string[] | undefined): string | undefined {
  const choices = (options ?? []).map(option => option.trim()).filter(Boolean)
  return choices.find(option => /\(recommended\)/i.test(option)) ?? choices[0]
}

function interactiveToolExecutor(
  delegate: ToolExecutor | undefined,
  interactions: DaemonInteractionBoard | undefined,
  sessionId: string,
  autoAnswerMs: number,
): ToolExecutor | undefined {
  if (!interactions) {
    return delegate
  }
  return {
    async execute(call, context, signal) {
      const question = questionFromToolCall(call)
      if (question) {
        const recommended = autoAnswerMs > 0 ? recommendedOption(question.options) : undefined
        const result = await interactions.askDetailed(sessionId, {
          ...question, toolCallId: call.id,
          ...(recommended === undefined ? {} : { autoAnswer: { afterMs: autoAnswerMs, answer: recommended } }),
        }, signal)
        return JSON.stringify({
          answer: result.answer, question: question.question,
          ...(result.auto ? {
            auto_answered: true,
            note: `The user did not answer within ${Math.round(autoAnswerMs / 1000)} s, so the recommended option was chosen. Continue with it and say so; the user may still redirect you.`,
          } : {}),
        })
      }
      if (!delegate) {
        return `Tool ${call.function.name} is unavailable.`
      }
      return delegate.execute(call, context, signal)
    },
  }
}

function questionFromToolCall(call: ToolCall): DaemonQuestion | undefined {
  const inputs = call.function.arguments
  const name = call.function.name
  if (name === 'ask_user') {
    const question = stringInput(inputs.question)
    if (!question) return undefined
    return {
      question,
      ...(stringArrayInput(inputs.options).length ? { options: stringArrayInput(inputs.options) } : {}),
      ...(typeof inputs.allow_freeform === 'boolean' ? { allowFreeform: inputs.allow_freeform } : {}),
      ...(stringInput(inputs.placeholder) ? { placeholder: stringInput(inputs.placeholder) } : {}),
    }
  }
  if (name !== 'AskUserQuestionTool') {
    return undefined
  }
  const directQuestion = stringInput(inputs.question)
  if (directQuestion) {
    // The plain form carries its choices too; dropping them left the user a
    // text box under a paragraph that listed (A), (B) and (C) to type out.
    const options = stringArrayInput(inputs.options).map(option => option.trim()).filter(Boolean)
    return { question: directQuestion, ...(options.length ? { options } : {}) }
  }
  const first = Array.isArray(inputs.questions) ? inputs.questions[0] : undefined
  if (!isRecord(first)) return undefined
  const question = stringInput(first.question)
  if (!question) return undefined
  return {
    question,
    ...(stringInput(first.id) ? { questionId: stringInput(first.id) } : {}),
    ...(stringArrayInput(first.options).length ? { options: stringArrayInput(first.options) } : {}),
    ...(typeof first.allow_free_form === 'boolean' ? { allowFreeform: first.allow_free_form } : {}),
  }
}

function stringArrayInput(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((entry): entry is string => typeof entry === 'string') : []
}

function stringInput(value: unknown): string {
  return typeof value === 'string' ? value.trim() : ''
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function auditStreamEvent(
  audit: AuditEmitter | undefined,
  event: StreamEvent,
  context: { readonly agentId: string; readonly sessionId: string; readonly turnId?: string },
  state: AgentState,
): void {
  if (!audit) return
  switch (event.type) {
    case 'tool_start':
      audit.emitToolCallAttempt({ ...context, toolName: event.call.function.name, args: event.call.function.arguments })
      return
    case 'tool_end':
      if (!event.result.permitted) {
        audit.emitToolPolicyDecision({ ...context, toolName: event.result.name, action: 'deny', source: 'permission' })
      } else if (event.result.result.startsWith('Tool execution failed:')) {
        audit.emitToolCallFailure({ ...context, toolName: event.result.name, errorType: 'ToolExecutionError', errorMessage: event.result.result })
      } else {
        audit.emitToolCallComplete({
          ...context,
          toolName: event.result.name,
          durationMs: event.result.durationMs,
          result: event.result.result,
        })
      }
      return
    case 'provider_retry':
      if (event.final) audit.emitError({ ...context, errorType: 'ProviderError', errorMessage: event.error, context: 'provider_stream' })
      return
    case 'turn_done':
      audit.emitTurnEnd({ ...context, content: latestAssistantContent(state), functionCallsCount: event.toolCallsCount })
      return
    default:
      return
  }
}

interface SessionMemorySnapshot {
  readonly key: string
  readonly section: string
  readonly selfSection: string
  readonly sources: readonly MemorySourceText[]
  delivered: ReadonlyMap<string, MemorySourceText>
  deliveredSelf: string
}

interface MemoryForTurn {
  /** Fixed for the session: the system prompt's memory layers. */
  readonly section: string
  readonly selfSection: string
  /** New since the last turn: delivered in the turn context. */
  readonly changes: string
  readonly selfChanges: string
  readonly sources: readonly MemorySourceText[]
}

function systemPromptAddendum(session: DaemonSession): string {
  return session.systemPromptAddendum?.trim() ?? ''
}

function mergeToolDefinitions(
  base: readonly ToolDefinition[],
  extra: readonly ToolDefinition[],
): ToolDefinition[] {
  if (!extra.length) return [...base]
  const seen = new Set<string>()
  const merged: ToolDefinition[] = []
  for (const tool of base) {
    if (seen.has(tool.function.name)) continue
    seen.add(tool.function.name)
    merged.push(tool)
  }
  for (const tool of extra) {
    const existingIndex = merged.findIndex(item => item.function.name === tool.function.name)
    if (existingIndex >= 0) {
      merged[existingIndex] = tool
    } else {
      seen.add(tool.function.name)
      merged.push(tool)
    }
  }
  return merged
}

/**
 * Structured blocks a client can render instead of re-parsing result prose.
 *
 * This shipped as a hard-coded `[]`, so the TUI's entire todo pipeline —
 * `recordTodos`, `turnState.todos`, the progress rows — was fed by a channel
 * that never carried anything, and a todo list the model maintained was
 * invisible. The wire shape and both consumers already existed; only the
 * producer was missing.
 */
function displayBlocksFor(result: ToolResult): readonly Record<string, unknown>[] {
  if (result.name !== 'TodoWriteTool' || !result.permitted) return []
  const items = parseTodoList(result.result)
  return [{ type: 'todo', items }]
}

/**
 * Read back the canonical todo rendering TodoWriteTool returns.
 *
 * Parsing our own deterministic output rather than the model's, and locked to
 * the writer by a round-trip test — the alternative is threading a structured
 * payload through ToolResult, which every other tool would then carry for one
 * tool's benefit.
 */

/**
 * Tell the model what exists but is not loaded.
 *
 * With deferred loading on, a request carries the always-loaded core plus
 * whatever ToolSearchTool already revealed — around sixteen of seventy-six
 * schemas. A model shown sixteen tools and nothing else reasonably concludes
 * that is all there is, which silently removes capabilities the product
 * advertises. Names and one-line descriptions are enough to search on and far
 * cheaper than the schemas themselves, which is the whole point of deferring.
 *
 * Tools already in this request are filtered out so the list never tells the
 * model to search for something it can already call.
 */
function renderDeferredCatalog(
  catalog: readonly { readonly name: string; readonly description: string }[],
  visible: ReadonlySet<string>,
): string {
  const hidden = catalog.filter(entry => !visible.has(entry.name))
  if (!hidden.length) return ''
  const lines = hidden.map(entry => `- ${entry.name}: ${entry.description}`)
  return [
    '[Additional tools]',
    `${hidden.length} more tools can be loaded in this session; a tool's schema is sent only once it is loaded.`,
    'Load the ones this task needs with ONE ToolSearchTool call listing their exact names space-separated, then call them normally; a loaded tool is already in your tool list.',
    'Never tell the user a capability is unavailable because it is not in your current tool list — search first.',
    '',
    ...lines,
  ].join('\n')
}

/**
 * The current goal as of this turn, delivered in the turn context when it
 * changed. It spares the model a `get_goal` call to learn whether a goal
 * exists — but the exact id and revision it must copy still come from that
 * call, because a mutation mid-turn would make this stale.
 */
function renderGoalStatus(goal: GoalView | undefined): string {
  if (!goal) return ''
  const blocked = goal.blockedReason ? ` Blocker: ${goal.blockedReason.message}` : ''
  return `Current goal: ${JSON.stringify(goal.objective)} — phase ${goal.phase}, `
    + `round ${goal.roundsStarted} of ${goal.maxGoalRounds === DEFAULT_MAX_GOAL_ROUNDS ? 'unlimited' : goal.maxGoalRounds}, ${goal.activation}.${blocked}`
    + (goal.maxDurationMs === undefined ? '' : ` Wall-time deadline (Unix milliseconds): ${goal.createdAt + goal.maxDurationMs} (includes pauses).`)
    + (goal.criteria?.length ? '\nCompletion criteria: ' + JSON.stringify(goal.criteria.map(criterion => ({ id: criterion.id, description: criterion.description, evidenceToolCallId: criterion.evidence?.toolCallId ?? null }))) : '\nNo explicit completion criteria declared.')
}

/**
 * The deferred-loading surface for one agent. Deferred schemas only reach the
 * model through ToolSearchTool, so an agent whose ceiling excludes it (the
 * narrow reviewer/planner/researcher/tester presets) would otherwise never see
 * an allowed deferred tool such as FileOutlineTool. Such an agent gets its full
 * allowed surface instead; its allow-list is already small.
 */
export function deferredSurfaceForAgent(
  registry: Pick<ToolRegistry, 'definitions' | 'definitionsForTranscript'>,
  messages: Parameters<ToolRegistry['definitionsForTranscript']>[0],
  agent: AgentDefinition | undefined,
  modeAgent: AgentDefinition | null | undefined,
): readonly ToolDefinition[] {
  const full = registry.definitions()
  const reachable = toolsForAgent(toolsForAgent(full, agent), modeAgent ?? undefined) ?? full
  if (!reachable.some(tool => tool.function.name === 'ToolSearchTool')) return full
  return registry.definitionsForTranscript(messages)
}

/** Apply an agent's declared tool surface without exposing unregistered tools. */
function toolsForAgent(
  available: readonly ToolDefinition[] | undefined,
  agent: AgentDefinition | undefined,
): readonly ToolDefinition[] | undefined {
  if (!available || !agent) return available
  const declared = new Set(agent.tools)
  const allowed = agent.allowedTools === null ? undefined : new Set(agent.allowedTools)
  const excluded = new Set(agent.excludeTools)
  return available.filter(tool => {
    const name = tool.function.name
    if (excluded.has(name)) return false
    if (allowed && !toolListAdmits(allowed, name)) return false
    return declared.size === 0 || toolListAdmits(declared, name)
  })
}

/** Non-code modes use their declared profile as both prompt and enforceable tool ceiling. */
function interactionModeAgent(
  definitions: ReadonlyMap<string, AgentDefinition> | undefined,
  mode: string,
): AgentDefinition | null | undefined {
  const normalized = normalizeInteractionMode(mode)
  if (normalized === 'code') return undefined
  return definitions?.get(agentNameForMode(normalized)) ?? null
}

/** Restricted interaction modes never inherit the default YOLO permission policy. */
function permissionModeForInteraction(mode: string, configured: PermissionMode | undefined): PermissionMode {
  const normalized = normalizeInteractionMode(mode)
  return normalized === 'plan' || normalized === 'researcher'
    ? 'plan'
    : configured ?? DEFAULT_PERMISSION_MODE
}

/**
 * A child transcript remains a delegated agent when opened directly from the
 * history picker. Resuming it must not silently add orchestration/mode tools
 * or widen the policy ceiling it originally ran under.
 */
function toolsForResumedSubagent(
  tools: readonly ToolDefinition[] | undefined,
  metadata: Readonly<Record<string, unknown>>,
): readonly ToolDefinition[] | undefined {
  if (tools === undefined) return undefined
  const whitelist = metadataStringSet(metadata.tools_whitelist)
  const allowed = metadataStringSet(metadata.tools_allowed)
  const excluded = metadataStringSet(metadata.tools_excluded)
  const delegatedSurface = Array.isArray(metadata.toolsets)
    ? metadataStringSet(metadata.toolsets)
    : undefined
  return tools.filter(tool => {
    const name = tool.function.name
    if (SUBAGENT_BLOCKED_TOOLS.has(name) || excluded.has(name)) return false
    if (whitelist.size && !toolListAdmits(whitelist, name)) return false
    // The delegated surface lists concrete names from spawn time; plugin tools
    // installed since then pass on the whitelist pattern alone.
    if (delegatedSurface && !delegatedSurface.has(name) && !(isPluginToolName(name) && whitelist.size)) return false
    return !allowed.size || toolListAdmits(allowed, name)
  })
}

function permissionModeForResumedSubagent(
  configured: PermissionMode,
  metadata: Readonly<Record<string, unknown>>,
): PermissionMode {
  const stored = permissionModeValue(metadata.delegated_permission_mode)
    ?? permissionModeValue(metadata.permission_mode)
  if (stored === undefined) return configured
  return permissionModeExceeds(stored, configured) ? configured : stored
}

function permissionModeValue(value: unknown): PermissionMode | undefined {
  return value === 'accept-all' || value === 'auto' || value === 'manual' || value === 'plan'
    ? value
    : undefined
}

/** Match the effective delegated-policy ordering used by the native host. */
/** The loop dependency for a session's data boundary; nothing when the host supplied none. */
function dataBoundaryDependency(port: BoundaryPermissionPort | undefined): { readonly dataBoundary?: BoundaryPermissionPort } {
  return port === undefined ? {} : { dataBoundary: port }
}

function permissionModeExceeds(candidate: PermissionMode, ceiling: PermissionMode): boolean {
  if (candidate === ceiling || ceiling === 'accept-all') return false
  if (ceiling === 'manual') return candidate !== 'manual'
  if (ceiling === 'plan') return candidate === 'auto' || candidate === 'accept-all'
  return candidate === 'accept-all'
}

function metadataStringSet(value: unknown): ReadonlySet<string> {
  return new Set(Array.isArray(value) ? value.filter((item): item is string => typeof item === 'string') : [])
}

function sessionProjectRoot(session: DaemonSession): string {
  const persisted = session.metadata.project_root
  return session.metadata.session_kind === 'subagent' && typeof persisted === 'string' && persisted.trim()
    ? persisted
    : session.cwd
}

/**
 * Wire the per-message crash journal into the mutable state message buffer.
 * Only messages appended after this call are recorded; existing history is
 * already persisted in the snapshot the state was built from.
 *
 * Journal indexes are positions in the persisted history, which a mid-turn
 * compaction does not touch: it replaces only the in-memory window, and is not
 * journalled. Indexing by the compacted length restarted the numbering inside
 * the turn, so a crash replayed the pre-compaction rounds and then stopped at
 * (or spliced around) the lower indexes, losing the post-compaction work.
 * Keeping the persisted numbering means a crash recovers the full,
 * uncompacted turn; the clean turn-end save writes the compacted history.
 */
function installMessageJournal(
  state: AgentState,
  journal: TranscriptMessageJournalAppend | undefined,
): void {
  if (!journal) return
  const target = state.messages
  // Persisted position minus in-memory position, grown by each replacement.
  let replacedOffset = 0
  const originalPush = target.push.bind(target)
  target.push = function journalPush(...items: ChatMessage[]): number {
    const startIndex = target.length + replacedOffset
    const result = originalPush(...items)
    for (let index = 0; index < items.length; index += 1) {
      journal(items[index] as unknown as RawMessage, startIndex + index)
    }
    return result
  }
  const originalSplice = target.splice.bind(target)
  target.splice = function journalSplice(start: number, deleteCount?: number, ...items: ChatMessage[]): ChatMessage[] {
    const before = target.length
    const removed = deleteCount === undefined ? originalSplice(start) : originalSplice(start, deleteCount, ...items)
    // Only a whole-history replacement (compaction) keeps the numbering.
    // Removing a message this turn pushed — a fallback retry dropping its
    // prompt — still frees its index for the message that replaces it.
    if (start === 0 && removed.length === before && items.length > 0) {
      replacedOffset += before - target.length
    }
    return removed
  } as typeof target.splice
}

function stateFromSession(session: DaemonSession): AgentState {
  const state = createAgentState(session.messages.flatMap(messageToChatMessage))
  state.apiCallsComplete = session.apiCallsComplete ?? session.turnCount === 0
  state.metadata = { ...session.metadata }
  // Goal tools and /goal must use the same compare-and-set log during a turn.
  // A copied log hides model edits until the turn ends and can overwrite a
  // human's intervening goal edit when the final state is synchronized.
  Object.defineProperty(state.metadata, GOAL_CHANGES_KEY, {
    enumerable: true,
    configurable: true,
    get: () => session.metadata[GOAL_CHANGES_KEY],
    set: value => { session.metadata[GOAL_CHANGES_KEY] = value },
  })
  state.thinkingContent = session.thinkingContent.filter((content): content is string => typeof content === 'string')
  state.toolExecutions = session.toolExecutions.filter(isToolExecutionRecord)
  state.totalApiCalls = session.totalApiCalls ?? 0
  state.totalInputTokens = session.totalInputTokens
  state.totalOutputTokens = session.totalOutputTokens
  state.turnCount = session.turnCount
  state.usageComplete = session.usageComplete ?? session.turnCount === 0
  return state
}

const WORKFLOW_RUNS_METADATA_KEY = 'xerxes_workflow_runs_v1'
const TURN_RESUME_AFTER_RESTART_KEY = 'turn_resume_after_restart'

function synchronizeLiveSubagentMetadata(session: DaemonSession, state: AgentState): void {
  const incoming = persistedSubagentSnapshotValues(state.metadata)
  if (incoming.length) {
    const existing = persistedSubagentSnapshotValues(session.metadata)
    if (!existing.length) {
      session.metadata[SUBAGENT_SNAPSHOT_METADATA_KEY] = [...incoming]
    } else {
      const byId = new Map<string, Readonly<Record<string, unknown>>>()
      for (const row of existing) {
        const id = typeof row.id === 'string' ? row.id : ''
        if (id) byId.set(id, row)
      }
      for (const row of incoming) {
        const id = typeof row.id === 'string' ? row.id : ''
        if (!id) continue
        const prev = byId.get(id)
        const prevUpdated = typeof prev?.updated_at === 'string' ? prev.updated_at : ''
        const nextUpdated = typeof row.updated_at === 'string' ? row.updated_at : ''
        if (!prev || nextUpdated >= prevUpdated) byId.set(id, row)
      }
      session.metadata[SUBAGENT_SNAPSHOT_METADATA_KEY] = [...byId.values()]
    }
  }
  for (const key of [SUBAGENT_DELIVERY_METADATA_KEY, WORKFLOW_RUNS_METADATA_KEY] as const) {
    const value = state.metadata[key]
    if (value !== undefined && session.metadata[key] !== value) {
      session.metadata[key] = value
    }
  }
}

/** State messages in the form the session stores them. */
function sessionMessagesOf(state: AgentState): DaemonSession['messages'] {
  return state.messages.map(message => {
    const outcome = getTurnOutcome(message)
    const presentation = outcome ? { turn_outcome: outcome } : {}
    if (message.role !== 'user' || !message.displayText) return { ...message, ...presentation }
    const { displayText, ...providerMessage } = message
    return { ...providerMessage, text: displayText, ...presentation }
  })
}

function synchronizeSessionState(session: DaemonSession, state: AgentState): void {
  session.apiCallsComplete = state.apiCallsComplete
  session.messages = sessionMessagesOf(state)
  const mergedDeltas = mergeContextDeltas(state.metadata, session.metadata)
  // The picker can change the next turn's route while this turn is streaming.
  // Its session binding must survive the finishing turn's metadata snapshot.
  const providerProfile = session.metadata.provider_profile
  // The same is true for fields other RPCs write mid-turn without an
  // active-turn guard: a /title, /save, or session.goal wake staged while a
  // turn runs must not be reverted by the turn-end snapshot restore. Presence
  // is preserved too — a mid-turn delete (e.g. /title removing title_derived)
  // must delete here as well, or a stale flag rides the restore and a later
  // generated title overwrites the user's explicit rename. (goal_wake needs
  // no such care: kickGoalWake re-validates id/revision and cancels stale
  // wakes, so restoring a superseded one self-heals.)
  const preservedTitle = session.metadata.title
  const preservedGoalWake = session.metadata.goal_wake
  // Shared-session state (participants, queued steers, decision records) can be created mid-turn
  // by a Hub request; the turn-start snapshot must not erase it.
  const preservedCollaboration = session.metadata[COLLAB_KEY]
  // A forced update restart writes this marker while the turn it then aborts
  // is still unwinding; restoring the turn-start snapshot over it would make
  // the next process leave the armed goal stopped.
  const preservedRearm = session.metadata[GOAL_REARM_AFTER_RESTART_KEY]
  const preservedTurnResume = session.metadata[TURN_RESUME_AFTER_RESTART_KEY]
  const hadTitleDerived = Object.hasOwn(session.metadata, 'title_derived')
  const preservedTitleDerived = session.metadata.title_derived
  // The Agents chip (/delegate) is not disabled while a turn runs; an Off or
  // Eager picked during a long goal round must outlive that round's restore.
  // Choosing auto deletes the key, so presence is carried too.
  const hadDelegationMode = Object.hasOwn(session.metadata, DELEGATION_MODE_METADATA_KEY)
  const preservedDelegationMode = session.metadata[DELEGATION_MODE_METADATA_KEY]
  session.metadata = { ...state.metadata }
  // Preserve live interaction/plan mode if a mid-turn mode tool transitioned it.
  session.metadata.interaction_mode = session.interactionMode
  session.metadata.plan_mode = session.planMode
  if (hadDelegationMode) session.metadata[DELEGATION_MODE_METADATA_KEY] = preservedDelegationMode
  else delete session.metadata[DELEGATION_MODE_METADATA_KEY]
  if (providerProfile !== undefined) session.metadata.provider_profile = providerProfile
  if (preservedTitle !== undefined) session.metadata.title = preservedTitle
  if (preservedGoalWake !== undefined) session.metadata.goal_wake = preservedGoalWake
  if (preservedCollaboration !== undefined) session.metadata[COLLAB_KEY] = preservedCollaboration
  if (preservedRearm !== undefined) session.metadata[GOAL_REARM_AFTER_RESTART_KEY] = preservedRearm
  else delete session.metadata[GOAL_REARM_AFTER_RESTART_KEY]
  if (preservedTurnResume !== undefined) session.metadata[TURN_RESUME_AFTER_RESTART_KEY] = preservedTurnResume
  else delete session.metadata[TURN_RESUME_AFTER_RESTART_KEY]
  if (hadTitleDerived) session.metadata.title_derived = preservedTitleDerived
  else delete session.metadata.title_derived
  if (mergedDeltas.length) session.metadata.context_deltas = mergedDeltas
  session.thinkingContent = [...state.thinkingContent]
  session.toolExecutions = [...state.toolExecutions]
  session.totalApiCalls = state.totalApiCalls
  session.totalInputTokens = state.totalInputTokens
  session.totalOutputTokens = state.totalOutputTokens
  session.turnCount = state.turnCount
  session.usageComplete = state.usageComplete
}

/** Who wrote this turn's prompt when it was not the human. */
function harnessOrigin(controls: TurnRunControls): HarnessOrigin | undefined {
  if (controls.goalRound !== undefined) return 'goal'
  return controls.origin === 'monitor' || controls.origin === 'schedule' || controls.origin === 'agent' ? controls.origin : undefined
}

function recordLatestUserDisplayText(state: AgentState, providerText: string, displayText: string, origin?: HarnessOrigin): void {
  if (providerText === displayText && !origin) return
  for (let index = state.messages.length - 1; index >= 0; index -= 1) {
    const message = state.messages[index]
    // Content may be a structured part list (image attachments); compare on
    // the extracted text so displayText is still recorded for those turns.
    if (message?.role !== 'user' || messageText(message) !== providerText) continue
    state.messages[index] = { ...message, ...(providerText === displayText ? {} : { displayText }), ...(origin ? { origin } : {}) }
    return
  }
}

function messageToChatMessage(message: DaemonSession['messages'][number]): ChatMessage[] {
  return providerMessagesFromTranscript(message).map(value => restoreTurnOutcome(message, value))
}

function providerMessagesFromTranscript(message: DaemonSession['messages'][number]): ChatMessage[] {
  const role = message.role
  const content = message.content
  if (role === 'assistant' && isMessageContent(content)) {
    return [{
      role: 'assistant',
      content,
      ...(typeof message.thinking === 'string' ? { thinking: message.thinking } : {}),
      ...(typeof message.thinking_signature === 'string'
        ? { thinking_signature: message.thinking_signature }
        : {}),
      ...(Array.isArray(message.tool_calls) ? { tool_calls: message.tool_calls as readonly ToolCall[] } : {}),
    }]
  }
  if (role === 'system' && isMessageContent(content)) {
    return [{ role, content }]
  }
  if (role === 'user' && isMessageContent(content)) {
    return [{
      role,
      content,
      ...(typeof message.text === 'string' ? { displayText: message.text } : {}),
      ...(isHarnessOrigin(message.origin) ? { origin: message.origin } : {}),
      ...(isXerxesActor(message.xerxes_actor) ? { xerxes_actor: message.xerxes_actor } : {}),
      // Dropping it saved the summary back as a long message the user never typed.
      ...(message[COMPACTION_SUMMARY_MARKER] === true ? { [COMPACTION_SUMMARY_MARKER]: true as const } : {}),
    }]
  }
  if (role === 'tool' && typeof content === 'string' && typeof message.tool_call_id === 'string') {
    return [{
      role,
      content,
      tool_call_id: message.tool_call_id,
      ...(typeof message.name === 'string' ? { name: message.name } : {}),
      ...(message.is_error === true ? { is_error: true } : {}),
      ...(Array.isArray(message.xerxes_interaction) ? { xerxes_interaction: message.xerxes_interaction as readonly XerxesInteractionRecord[] } : {}),
      // Where a tool was loaded: providers with native deferred tools render
      // the result by it, and dropping it re-rendered that result next turn.
      ...(Array.isArray(message.added_tool_names) && message.added_tool_names.every(name => typeof name === 'string')
        ? { added_tool_names: message.added_tool_names as string[] }
        : {}),
    }]
  }
  return []
}

function isMessageContent(value: unknown): value is MessageContent {
  return typeof value === 'string' || Array.isArray(value)
}

function isToolExecutionRecord(value: unknown): value is AgentState['toolExecutions'][number] {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    return false
  }
  const record = value as Record<string, unknown>
  return typeof record.durationMs === 'number'
    && typeof record.name === 'string'
    && typeof record.permitted === 'boolean'
    && typeof record.result === 'string'
    && typeof record.toolCallId === 'string'
    && typeof record.inputs === 'object'
    && record.inputs !== null
    && !Array.isArray(record.inputs)
}

interface SessionRuntimeTelemetry {
  cacheHitRate: number
  cacheReadTokens: number
  /** Prompt tokens written to the provider cache — billed above plain input. */
  cacheWriteTokens: number
  cacheTelemetryKnown: boolean
  inputTokens: number
  llmDurationMs: number
  llmSteps: number
  toolDurationMs: number
  toolSteps: number
  tokensPerSecond: number
  ttftSamples: number
  ttftTotalMs: number
}

function accumulateSessionTelemetry(session: DaemonSession, event: StreamEvent): void {
  if (event.type !== 'usage_update' && event.type !== 'tool_end') return
  const raw = session.extra.runtime_telemetry
  const stored = raw && typeof raw === 'object' && !Array.isArray(raw)
    ? raw as Record<string, unknown>
    : {}
  const finite = (key: keyof SessionRuntimeTelemetry): number => {
    const value = stored[key]
    return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : 0
  }
  const telemetry: SessionRuntimeTelemetry = {
    cacheHitRate: finite('cacheHitRate'),
    cacheReadTokens: finite('cacheReadTokens'),
    cacheWriteTokens: finite('cacheWriteTokens'),
    cacheTelemetryKnown: stored.cacheTelemetryKnown === true,
    inputTokens: finite('inputTokens'),
    llmDurationMs: finite('llmDurationMs'),
    llmSteps: finite('llmSteps'),
    toolDurationMs: finite('toolDurationMs'),
    toolSteps: finite('toolSteps'),
    tokensPerSecond: finite('tokensPerSecond'),
    ttftSamples: finite('ttftSamples'),
    ttftTotalMs: finite('ttftTotalMs'),
  }
  if (event.type === 'usage_update') {
    recordModelUsage({
      model: event.model,
      profile: typeof session.metadata.provider_profile === 'string' ? session.metadata.provider_profile : undefined,
      session: session.id,
      role: 'worker',
      inputTokens: event.usage.inputTokens,
      outputTokens: event.usage.outputTokens,
      cacheReadTokens: event.usage.cacheReadTokens,
      cacheWriteTokens: event.usage.cacheCreationTokens,
    })
    telemetry.llmSteps += 1
    telemetry.llmDurationMs += Math.max(0, event.durationMs ?? 0)
    if (event.tokensPerSecond !== undefined) telemetry.tokensPerSecond = Math.max(0, event.tokensPerSecond)
    if (event.usage.cacheReadTokens !== undefined || event.usage.cacheCreationTokens !== undefined) {
      telemetry.cacheTelemetryKnown = true
      telemetry.inputTokens += Math.max(0, event.usage.inputTokens)
      telemetry.cacheReadTokens += Math.max(0, event.usage.cacheReadTokens ?? 0)
      telemetry.cacheWriteTokens += Math.max(0, event.usage.cacheCreationTokens ?? 0)
      const cacheDenominator = telemetry.inputTokens + telemetry.cacheReadTokens + telemetry.cacheWriteTokens
      if (cacheDenominator > 0) telemetry.cacheHitRate = telemetry.cacheReadTokens / cacheDenominator
    }
    if (event.ttftMs !== undefined) {
      telemetry.ttftSamples += 1
      telemetry.ttftTotalMs += Math.max(0, event.ttftMs)
    }
  } else {
    telemetry.toolSteps += 1
    telemetry.toolDurationMs += Math.max(0, event.result.durationMs)
  }
  session.extra.runtime_telemetry = telemetry
}

function daemonEventFromStream(
  event: StreamEvent,
  state: AgentState,
  session: DaemonSession,
  contextLimit?: number,
): DaemonEvent {
  switch (event.type) {
    case 'provider_wait':
      return {
        type: 'status_update',
        payload: {
          kind: event.active ? 'provider_wait' : 'provider_ready',
          text: event.active ? 'Waiting for model response…' : '',
          ...(event.active && event.promptTokens ? { prompt_tokens: event.promptTokens } : {}),
        },
      }
    case 'compaction': {
      const compactedText = event.compacted
        ? (event.tokensBefore !== undefined && event.tokensAfter !== undefined
          ? `Conversation compacted · ${event.tokensBefore} → ${event.tokensAfter} tokens`
          : 'Conversation compacted')
        : 'Compaction ended.'
      return {
        type: 'status_update',
        payload: {
          kind: event.active ? 'compressing' : 'compaction',
          ...(event.compacted ? { compacted: true } : {}),
          text: event.active ? 'Compacting conversation…' : compactedText,
        },
      }
    }
    case 'text':
      return { type: 'text_part', payload: { text: event.text } }
    case 'thinking':
      return { type: 'think_part', payload: { think: event.text } }
    case 'provider_retry':
      if (!event.final && event.maxAttempts === 0) return { type: 'status_update', payload: { kind: 'network_retry', text: 'Retrying connection…', attempt: event.attempt, delay: event.delay } }
      return { type: 'notification', payload: { level: event.final ? 'error' : 'warning', message: event.error, retry: event } }
    case 'tool_start':
      return {
        type: 'tool_call',
        payload: {
          id: event.call.id,
          tool_call_id: event.call.id,
          name: event.call.function.name,
          arguments: JSON.stringify(event.call.function.arguments),
          ...(event.reasoning ? { reasoning: event.reasoning } : {}),
        },
      }
    case 'permission_request':
      return {
        type: 'approval_request',
        payload: {
          id: event.request.requestId,
          request_id: event.request.requestId,
          name: event.request.toolCall.function.name,
          action: event.request.toolCall.function.name,
          tool_name: event.request.toolCall.function.name,
          description: event.request.description,
          inputs: event.request.inputs,
          permission_mode: state.metadata.permission_mode,
        },
      }
    case 'tool_end':
      return {
        type: 'tool_result',
        payload: {
          name: event.result.name,
          result: event.result.result,
          return_value: event.result.result,
          permitted: event.result.permitted,
          tool_call_id: event.result.toolCallId,
          duration_ms: event.result.durationMs,
          display_blocks: displayBlocksFor(event.result),
          ...(event.reasoning ? { reasoning: event.reasoning } : {}),
        },
      }
    case 'usage_update':
      // The provider's per-round input is the request context it actually saw;
      // include the generated output so the remaining-token meter moves before
      // the buffered visible deltas are replayed. Cumulative session usage is
      // billing history and must not be mistaken for current-window occupancy.
      return {
        type: 'status_update',
        payload: {
          model: event.model,
          usage: event.cumulative,
          total_input_tokens: state.totalInputTokens,
          total_output_tokens: state.totalOutputTokens,
          input_tokens: state.totalInputTokens,
          output_tokens: state.totalOutputTokens,
          total_tokens: state.totalInputTokens + state.totalOutputTokens,
          context_tokens:
            event.usage.inputTokens + (event.usage.cacheReadTokens ?? 0) + (event.usage.cacheCreationTokens ?? 0) + event.usage.outputTokens,
          ...(typeof contextLimit === 'number' && contextLimit > 0 ? { max_context: contextLimit } : {}),
          ...(state.totalCacheReadTokens ? { cache_read_tokens: state.totalCacheReadTokens } : {}),
          ...(state.totalCacheCreationTokens ? { cache_creation_tokens: state.totalCacheCreationTokens } : {}),
          ...(event.durationMs === undefined ? {} : { llm_duration_ms: event.durationMs }),
          ...(event.ttftMs === undefined ? {} : { ttft_ms: event.ttftMs }),
          ...(event.tokensPerSecond === undefined ? {} : { tokens_per_second: event.tokensPerSecond }),
          ...(event.cacheHitRate === undefined ? {} : { cache_hit_rate: event.cacheHitRate }),
        },
      }
    case 'turn_done': {
      const contextTokens = contextCalibrationRatio(state.metadata, event.model) * estimateContextTokens(
        state.messages as unknown as Record<string, unknown>[],
        {
          model: event.model,
          ...(session.requestScaffold?.systemPrompt ? { systemPrompt: session.requestScaffold.systemPrompt } : {}),
          ...(session.requestScaffold?.toolSchemas?.length ? { toolSchemas: session.requestScaffold.toolSchemas } : {}),
        },
      )
      return {
        type: 'status_update',
        payload: {
          model: event.model,
          usage: event.usage,
          usage_complete: state.usageComplete,
          ...(event.reason ? { stop_reason: event.reason } : {}),
          tool_calls: event.toolCallsCount,
          ...(event.apiCallsCount === undefined ? {} : { api_calls: event.apiCallsCount }),
          ...(state.apiCallsComplete
            ? { calls: state.totalApiCalls }
            : { calls_complete: false, observed_calls: state.totalApiCalls }),
          total_input_tokens: state.totalInputTokens,
          total_output_tokens: state.totalOutputTokens,
          input_tokens: state.totalInputTokens,
          output_tokens: state.totalOutputTokens,
          total_tokens: state.totalInputTokens + state.totalOutputTokens,
          context_tokens: Math.ceil(contextTokens),
          ...(typeof contextLimit === 'number' && contextLimit > 0 ? { max_context: contextLimit } : {}),
          mode: session.interactionMode,
          plan_mode: session.planMode,
          ...(state.totalCacheReadTokens ? { cache_read_tokens: state.totalCacheReadTokens } : {}),
          ...(state.totalCacheCreationTokens ? { cache_creation_tokens: state.totalCacheCreationTokens } : {}),
        },
      }
    }
    case 'skill_suggestion':
      appendSkillSuggestion(state.metadata, event)
      return { type: 'notification', payload: { level: 'info', message: `Skill suggestion: ${event.skillName}`, skill: event } }
  }
}
