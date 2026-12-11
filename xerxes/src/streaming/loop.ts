// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { chargeModelCall, ModelCallBudgetError, ModelTokenBudgetError, ModelUsageCheckpointError } from '../llms/callBudget.js'
import {
  isScreenshotToolResult,
  screenshotParts,
  supersedeScreenshotToolResults,
} from '../context/screenshotSuperseder.js'
import {
  errorMessage,
  toolSearchLoadedNames,
  type ToolExecutor,
  type ToolExecutionContext,
} from '../executors/toolRegistry.js'
import { providerErrorText } from './providerErrorText.js'
import type { ToolLoopBlockAuditInput } from '../audit/emitter.js'
import { resolveToolPermission, type HookPoint, type HookRunner } from '../extensions/hooks.js'
import type { LlmClient, LlmDelta, QuerySource, ThinkingRequest, TokenUsage } from '../llms/client.js'
import { modelCard, type ReplyBudget } from '../llms/modelCards.js'
import {
  DENIAL_LOOP_PATTERN,
  DenialBudget,
  denialBudgetStopText,
} from '../runtime/denialBudget.js'
import {
  renderContextOverflowStopGuard,
  renderIntervention,
  renderOutputLimitResumeDirective,
} from '../runtime/interventions.js'
import { classifyError, ErrorKind, isRecoverableNetworkError } from '../runtime/errorClassifier.js'
import { defaultMaxNetworkRetries } from '../llms/providerRegistry.js'
import { isEngineFailure, type RecoverEngine } from '../local/engineRecovery.js'
import { localOnlyActive } from '../runtime/localOnly.js'
import {
  inspectObjectiveResponse,
  objectiveGuardRetryLimit,
  type ObjectiveToolExecutionEvidence,
} from '../runtime/objectiveGuard.js'
import { getGoal } from '../runtime/goalDomain.js'
import { parseTodoList } from '../runtime/todoSnapshot.js'
import type { RunSafetyPort } from '../runtime/runSafety.js'
import type { AutoReviewer } from '../security/autoReview.js'
import { withoutXerxesAnnotations, type ChatMessage, type MessageContent, type HarnessOrigin, type XerxesActor } from '../types/messages.js'
import { setTurnOutcome } from '../types/turnOutcome.js'
import { isJsonObject, type ToolCall, type ToolDefinition } from '../types/toolCalls.js'
import { appendInjection } from './attachments.js'
import { steerMessage, steerText, type SteerInput } from './steer.js'
import { repairToolCall } from './toolCallRepair.js'
export type { SteerInput } from './steer.js'
import type {
  AgentState,
  PermissionRequest,
  StreamEvent,
  ToolResult,
  TurnStopReason,
} from './events.js'
import {
  DEFAULT_PERMISSION_MODE,
  deniedResult,
  type DenialSource,
  permissionDisposition,
  permissionDescription,
  type PermissionBroker,
  type PermissionDisposition,
  type PermissionGateOptions,
  type PermissionMode,
  type ToolPolicy,
} from './permissions.js'
import type { SystemPromptSegment } from './promptCaching.js'
import { ThinkingParser, type ThinkingStreamParser } from './thinkingParser.js'
import { canonicalizeToolCallArguments } from './toolCallIds.js'
import { neutralizeSystemReminders } from './toolMarkers.js'

/** Distinct productive tool rounds are unbounded unless the caller opts into a budget. */
export const DEFAULT_MAX_TOOL_TURNS = Number.POSITIVE_INFINITY
/** Connection-drop recovery: five attempts at a fixed ten-second cadence, then the turn fails. */
export const DEFAULT_RETRY_DELAYS = [10_000, 10_000, 10_000, 10_000] as const
/** Generous default chunk-arrival budget before a provider stream is treated as stalled. */
export const DEFAULT_STREAM_INACTIVITY_TIMEOUT_MS = 120_000
/**
 * Before the first chunk the model may still be reading the prompt, and a
 * local server sends nothing while it does. Allow this much per estimated
 * prompt token (20 tokens a second, slower than a laptop reads an uncached prompt).
 */
export const FIRST_CHUNK_MS_PER_PROMPT_TOKEN = 50
/** However long the prompt, a stream silent for this long before its first chunk is stalled. */
export const MAX_FIRST_CHUNK_TIMEOUT_MS = 30 * 60_000

/**
 * The wait allowed for a provider stream's first chunk: the inactivity budget,
 * or longer for a prompt big enough to take longer than that to read. A
 * disabled watchdog stays disabled.
 */
export function firstChunkTimeoutMs(inactivityTimeoutMs: number, promptTokens: number): number {
  if (!Number.isFinite(inactivityTimeoutMs) || inactivityTimeoutMs <= 0) return inactivityTimeoutMs
  const forPrompt = Number.isFinite(promptTokens) && promptTokens > 0 ? promptTokens * FIRST_CHUNK_MS_PER_PROMPT_TOKEN : 0
  return Math.max(inactivityTimeoutMs, Math.min(MAX_FIRST_CHUNK_TIMEOUT_MS, forPrompt))
}
/** Cap provider-suggested Retry-After waits so a bad hint cannot park a turn for hours. */
export const MAX_SUGGESTED_RETRY_DELAY_MS = 60_000
/** Shorter event bursts measure transport batching rather than model decode. */
const MIN_THROUGHPUT_SAMPLE_MS = 100
/** Defensive ceiling for corrupted or batch-derived throughput samples. */
const MAX_THROUGHPUT_TOKENS_PER_SECOND = 100_000
// A decoded token is at least about two bytes of UTF-8 (CJK runs near three,
// English near four). Output tokens well past what streamed inside the
// measured interval were produced outside it — thinking a provider counts
// but never sends (Claude Code) — so a rate over the interval would be made up.
const MIN_STREAMED_BYTES_PER_TOKEN = 2
const THROUGHPUT_TOKEN_SLACK = 16
const utf8 = new TextEncoder()
/**
 * Consecutive rounds in which the model requests only unconfigured tools
 * before the turn stops with an explicit error. Without a cap that pattern
 * loops one provider call per round forever (maxToolTurns is unbounded).
 */
export const MAX_UNCONFIGURED_ONLY_ROUNDS = 3
/**
 * Consecutive rounds in which the model repeats the exact same configured tool
 * call(s) and every execution fails before a harness nudge or stop intervenes.
 */
export const IDENTICAL_FAILED_TOOL_NUDGE_THRESHOLD = 2
export const DEFAULT_MAX_IDENTICAL_FAILED_TOOL_ROUNDS = 4
export const IDENTICAL_FAILED_TOOL_LOOP_PATTERN = 'identical_failed_tool_loop'

export function identicalFailedToolNudge(toolName: string, streak: number): string {
  return `[harness] You repeated the exact same failing call to ${toolName} ${streak} times in a row with identical `
    + 'arguments and received an execution failure each time. Do not issue those exact arguments again: inspect the '
    + 'current state with another tool, adjust the parameters, or report the concrete blocker.'
}

export function identicalFailedToolStopText(toolName: string, streak: number): string {
  return `\n[Stopped: the model repeated the identical failing ${toolName} call ${streak} consecutive rounds without `
    + 'changing arguments or recovering; ending the turn instead of looping on the same error.]'
}
/** Times one turn re-asks after a reply with no text and no readable call. */
export const MAX_EMPTY_REPLY_NUDGES = 2
/** What the model is told after such a reply; it names both ways to continue. */
export const EMPTY_REPLY_NUDGE = '[harness] Your last reply had no visible text and no tool call the harness could '
  + 'read, so nothing was run and nothing was answered. Continue the task: call the next tool in the exact tool-call '
  + 'form your instructions give, or, if the work is done, write your final answer as plain text.'
/** Times one turn nudges the model to close out a still-in_progress TodoWriteTool item. */
export const MAX_TODO_COMPLETION_NUDGES = 1

function initialInProgressTodos(raw: unknown): string[] {
  if (!Array.isArray(raw)) return []
  const out: string[] = []
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue
    const rec = item as Record<string, unknown>
    if (rec.status === 'in_progress' && typeof rec.content === 'string' && rec.content.trim()) {
      out.push(rec.content.trim())
    }
  }
  return out
}

export function todoCompletionNudge(inProgress: readonly string[]): string {
  const list = inProgress.slice(0, 3).map(step => `"${step}"`).join(', ')
  return `[harness] Your TodoWriteTool checklist still has an in_progress step (${list}). `
    + 'If that work is finished, call TodoWriteTool now to mark every finished step as completed before writing a brief final confirmation; '
    + 'if you are blocked or waiting on the user, explain the blocker briefly without repeating completed work.'
}

const STRUCTURED_COMMAND_TOOLS = new Set(['exec_command', 'check_command'])

function isStructuredToolFailure(name: string, output: string): boolean {
  if (!STRUCTURED_COMMAND_TOOLS.has(name)) return false
  const trimmed = output.trim()
  if (!trimmed.startsWith('{') || (!trimmed.includes('"exitCode"') && !trimmed.includes('"timedOut"'))) return false
  try {
    const parsed = JSON.parse(trimmed) as Record<string, unknown>
    if (parsed.timedOut === true) return true
    if (typeof parsed.exitCode === 'number' && parsed.exitCode !== 0) return true
  } catch {
    return false
  }
  return false
}
/**
 * Replies per turn the reply budget may stop and re-ask; the next one that runs
 * past it ends the turn. Each stop already cost a full budget of waiting.
 */
export const MAX_REPLY_BUDGET_STOPS = 2
/** The reply budget's token estimate: characters of reasoning per token, as for prompts. */
export const REPLY_BUDGET_CHARS_PER_TOKEN = 4

/**
 * A reply that reasoned past its budget (`runtime/replyBudget.ts`) without a
 * tool call or answer text. The loop stops the attempt with it and asks again.
 */
export class ReplyBudgetError extends Error {
  readonly limit: 'tokens' | 'time'
  readonly reasoningTokens: number
  readonly seconds: number

  constructor(limit: 'tokens' | 'time', reasoningTokens: number, seconds: number, budget: ReplyBudget) {
    const spent = `about ${reasoningTokens.toLocaleString('en-US')} tokens over ${formatDuration(seconds)}`
    const cap = limit === 'tokens'
      ? `${budget.maxReasoningTokens.toLocaleString('en-US')} tokens`
      : formatDuration(budget.maxSeconds)
    super(`Reply stopped: it reasoned for ${spent} without a tool call or an answer (reply budget ${cap}).`)
    this.name = 'ReplyBudgetError'
    this.limit = limit
    this.reasoningTokens = reasoningTokens
    this.seconds = seconds
  }
}

function formatDuration(seconds: number): string {
  if (seconds < 90) return `${Math.round(seconds)} s`
  const minutes = seconds / 60
  return `${Number.isInteger(minutes) ? minutes : minutes.toFixed(1)} min`
}

/** What the model reads after a stopped reply; its reasoning is not kept. */
export function replyBudgetNudge(stopped: ReplyBudgetError): string {
  return `[harness] Your last reply was stopped after about ${stopped.reasoningTokens.toLocaleString('en-US')} tokens `
    + `(${formatDuration(stopped.seconds)}) of reasoning without a tool call or any answer text, and that reasoning was `
    + 'not kept. Continue the task in short steps: make the next tool call now, or write your answer. Work that needs '
    + 'long calculation or checking belongs in a tool call, not in your reasoning.'
}

/** The turn's last words when one more reply ran past the budget after the allowed stops. */
export function replyBudgetStopText(stopped: ReplyBudgetError): string {
  return `[Stopped: ${stopped.message} ${MAX_REPLY_BUDGET_STOPS} earlier replies this turn were stopped for the same `
    + 'reason. Send a follow-up to continue, or change runtime.reply_budget.]'
}

/** The stop for a reply that is still reasoning, or undefined while it is within budget. */
function replyBudgetExceeded(budget: ReplyBudget, reasoningChars: number, elapsedMs: number): ReplyBudgetError | undefined {
  const tokens = Math.round(reasoningChars / REPLY_BUDGET_CHARS_PER_TOKEN)
  const seconds = elapsedMs / 1_000
  if (tokens > budget.maxReasoningTokens) return new ReplyBudgetError('tokens', tokens, seconds, budget)
  if (seconds > budget.maxSeconds) return new ReplyBudgetError('time', tokens, seconds, budget)
  return undefined
}

/**
 * Output ceiling used after a first `finish_reason: length`, when the caller
 * pinned no maxTokens of its own. A truncation means the model wanted more
 * room than the provider default, so the retry gives it a window large enough
 * that a second truncation is a genuinely long answer rather than a bad
 * default.
 */
export const OUTPUT_LIMIT_RETRY_MAX_TOKENS = 64_000
/**
 * Consecutive output-token truncations tolerated before the turn stops. Without
 * a cap a model that keeps filling the window resumes forever, one full
 * generation per round.
 */
export const MAX_OUTPUT_LIMIT_ESCALATIONS = 3
/**
 * Resume directive pushed after a truncation that a larger window did not fix.
 * The model has already spent a whole window, so an apology or a recap spends
 * the next one restating text the user has already read.
 */
export const OUTPUT_LIMIT_RESUME_REMINDER = renderOutputLimitResumeDirective()
/**
 * Terminal wording for a context overflow no reducer could relieve. The
 * provider's own string names a token count the user cannot act on, so echoing
 * it leaves the session repeating an identical failure; these three commands
 * are the actual remedies.
 */
export const CONTEXT_OVERFLOW_STOP_TEXT = renderContextOverflowStopGuard()

/** Upper bound on tools executed at once, so a wide round cannot exhaust file handles or sockets. */
export const MAX_CONCURRENT_TOOL_CALLS = 8

function roundSignatureOf(calls: readonly ToolCall[]): string {
  return calls
    .map(call => `${call.function.name}:${canonicalizeToolCallArguments(call.function.arguments)}`)
    .join('\u0000')
}

/** A per-call verdict from the sequential permission phase, executed later in order. */
type ToolDecision =
  | { readonly call: ToolCall; readonly effectiveCall: ToolCall; readonly kind: 'allowed' }
  | { readonly call: ToolCall; readonly kind: 'cancelled' }
  /** The call the output limit cut off mid-arguments: answered with an error, never run. */
  | { readonly call: ToolCall; readonly kind: 'truncated' }
  | {
    readonly call: ToolCall
    readonly detail?: string
    readonly kind: 'denied'
    readonly reason: 'permission_rejected' | 'policy_denied'
    /** A configured hook refused it (a policy denial for budgeting purposes). */
    readonly hook?: boolean
    /** The automatic approval reviewer refused it (a rejected prompt for budgeting purposes). */
    readonly reviewer?: boolean
  }

/**
 * Partition decisions into maximal runs of consecutive concurrency-safe calls.
 *
 * Consecutive is the load-bearing word: the model emits tool calls in an order
 * it may have reasoned about, so reordering across an unsafe call could run a
 * read before the write it was meant to observe. A run therefore never spans an
 * unsafe call, a denial, or a cancellation — each of those is its own group of
 * one, and the model's sequence is preserved exactly.
 */
export function groupToolDecisions<T extends { readonly call: ToolCall; readonly kind: string }>(
  decisions: readonly T[],
  capabilitiesOf: (call: ToolCall) => { readonly concurrencySafe: boolean },
  maxConcurrent: number = MAX_CONCURRENT_TOOL_CALLS,
): T[][] {
  const groups: T[][] = []
  let run: T[] = []
  const flush = (): void => {
    if (run.length) groups.push(run)
    run = []
  }
  for (const decision of decisions) {
    const parallelizable = decision.kind === 'allowed'
      && capabilitiesOf(decision.call).concurrencySafe
    if (!parallelizable) {
      flush()
      groups.push([decision])
      continue
    }
    run.push(decision)
    if (run.length >= maxConcurrent) flush()
  }
  flush()
  return groups
}

/** Outcome of one context-reduction pass over the live turn history. */
export interface ContextReduction {
  readonly messages: readonly ChatMessage[]
  readonly tokensFreed: number
  /** True when history is already minimal (`unchanged` / `below-threshold`); proactive compaction skips instead of aborting. */
  readonly nothingToCompact?: boolean
  readonly tokensBefore?: number
  readonly tokensAfter?: number
}

/**
 * Compact the turn history in place of a failed oversized request. The loop
 * never constructs one: the daemon owns compaction policy and injects it.
 */
export type ContextReducer = (
  messages: readonly ChatMessage[],
  signal?: AbortSignal,
) => Promise<ContextReduction>

const ROUGH_CHARS_PER_IMAGE = 6_400

/**
 * Rough size of a request in tokens (characters ÷ 4), for telling the user how
 * much the model must read before its first token. Not for budgeting.
 */
export function roughPromptTokens(
  messages: readonly ChatMessage[],
  tools: readonly unknown[] | undefined,
  requestOnlySystemPrompt?: string,
): number {
  let chars = requestOnlySystemPrompt ? requestOnlySystemPrompt.length : 0
  for (const message of messages) chars += roughMessageChars(message)
  if (tools?.length) chars += JSON.stringify(tools).length
  return Math.ceil(chars / 4)
}

function roughMessageChars(message: ChatMessage): number {
  if (message.role === 'tool' && isScreenshotToolResult(message.content)) {
    const shot = screenshotParts(message.content)
    if (shot) return shot.text.length + shot.images.length * ROUGH_CHARS_PER_IMAGE
  }
  if (Array.isArray(message.content)) {
    let partChars = 32
    for (const part of message.content) {
      partChars += part.type === 'text' ? part.text.length : ROUGH_CHARS_PER_IMAGE
    }
    return partChars
  }
  return JSON.stringify(message).length
}

/**
 * True when a tool result carries nothing a provider will accept as content.
 *
 * `[]` and `{}` are deliberately not empty: several tools return a truthful
 * empty collection, and the model must be able to tell that apart from silence.
 */
export function isEffectivelyEmpty(content: string): boolean {
  return content.trim().length === 0
}

/** Stand-in body for a tool that succeeded without producing any output. */
export function emptyToolResult(name: string): string {
  return `[${name} produced no output.]`
}

/**
 * Make one tool's output safe to place in the transcript.
 *
 * Two failure modes are prevented here. A blank body reaches the Anthropic
 * adapter as an empty content block and the API rejects the whole request, so
 * reading a zero-byte file or calling a silent MCP tool would end the turn with
 * a 400. And `<system-reminder>` is the tag our own system prompt declares
 * authoritative, so any file, page, or command output containing it would
 * otherwise be an instruction-injection channel.
 */
export function normalizeToolOutput(name: string, output: string): string {
  const neutralized = neutralizeSystemReminders(output)
  return isEffectivelyEmpty(neutralized) ? emptyToolResult(name) : neutralized
}

export interface TurnRequest {
  readonly turnId?: string
  readonly agentId?: string
  /** Session interaction mode; objective mode rejects unsupported narrative stops. */
  readonly interactionMode?: string
  /**
   * Consecutive refused tool calls tolerated before the turn stops. Omitted
   * takes the DenialBudget default; a non-positive value opts out entirely.
   */
  readonly maxConsecutiveDenials?: number
  /**
   * Consecutive identical failing tool rounds tolerated before the turn stops.
   * Omitted uses {@link DEFAULT_MAX_IDENTICAL_FAILED_TOOL_ROUNDS}; null or <= 0 opts out.
   */
  readonly maxIdenticalFailedToolRounds?: number | null
  readonly maxToolTurns?: number
  /** Hard cap on model rounds, including continuations after truncated output. */
  readonly maxModelTurns?: number
  readonly maxTokens?: number
  /** Read immediately before each model request; changes do not cancel an in-flight response. */
  readonly maxTokensProvider?: () => number | undefined
  readonly model: string
  /** Optional maximum retries for objective-mode text-only stopping attempts. */
  readonly objectiveGuardMaxRetries?: number
  readonly permissionMode?: PermissionMode
  /**
   * Live session permission resolver, checked before every tool call. The
   * daemon uses this so switching an in-flight turn to accept-all takes effect
   * immediately instead of leaving the turn on the mode captured at its start.
   */
  readonly permissionModeProvider?: () => PermissionMode
  /** Live host decision to refuse a delegation under Plan instead of prompting. */
  readonly blockPlanDelegation?: (toolName: string) => boolean
  /** Live: Plan first with Accept all decides every call without a card. */
  readonly planAcceptAll?: () => boolean
  /** Why this completion is being made; drives cost attribution and retry policy. */
  readonly querySource?: QuerySource
  readonly sessionId?: string
  /** OpenAI processing tier request (`auto`/`default`/`flex`/`priority`); Responses-family only. */
  readonly serviceTier?: string
  readonly state: AgentState
  readonly systemPrompt?: string
  /** Send the system prompt in a request copy without mutating durable AgentState messages. */
  readonly systemPromptRequestOnly?: boolean
  /** Same prompt as `systemPrompt`, kept as named sources for prefix caching. */
  readonly systemSegments?: readonly SystemPromptSegment[]
  readonly temperature?: number
  /**
   * How long one reply may reason before it acts (`runtime/replyBudget.ts`);
   * null turns it off. Absent, the model card's budget applies.
   */
  readonly replyBudget?: ReplyBudget | null
  /**
   * Per-turn extended-thinking directive; adapters map it to provider wire
   * fields. WHY a neutral ThinkingRequest type instead of extraBody: thinking
   * is expressed per provider dialect (reasoning_effort / thinking_budget on
   * OpenAI-compatible transports, thinking.budget_tokens on Anthropic), and
   * extraBody only merges into OpenAI-style payloads. A single typed,
   * provider-neutral shape keeps the resolution in runtime/thinkingLevels.ts
   * decoupled from wire formats, stays type-checked, and lets every adapter
   * translate the same directive into its own dialect.
   */
  readonly thinking?: ThinkingRequest
  readonly topK?: number
  readonly topP?: number
  readonly tools?: readonly ToolDefinition[]
  /** Plain text, or a structured part list when the turn carries image attachments. */
  readonly userMessage: MessageContent
  /**
   * What the transcript shows for this prompt when it differs from the
   * provider text (the turn context rides in front of it). Recorded as the
   * message is appended, so a client that loads history mid-turn never sees
   * the provider form.
   */
  readonly userDisplayText?: string
  /** Author of a prompt the human did not type; clients hide these. */
  readonly userOrigin?: HarnessOrigin
  /** Verified Hub author of this prompt (provider-omitted). Only the daemon sets it, from a verified context. */
  readonly userActor?: XerxesActor
}

export interface TurnDependencies {
  /**
   * Record that the turn stopped a runaway refusal loop.
   *
   * A function rather than an AuditEmitter so the loop keeps no dependency on
   * audit construction, sinks, or redaction; hosts pass
   * `input => emitter.emitToolLoopBlock(input)`. Absent it the guard still
   * stops the turn — the audit trail is the only thing lost.
   */
  readonly auditToolLoopBlock?: (input: ToolLoopBlockAuditInput) => void
  /** Waits for explicitly backgrounded subagents before a text-only stop. */
  readonly awaitAgentEvents?: (signal?: AbortSignal) => Promise<readonly string[]>
  /** Marks the last returned subagent event batch delivered after transcript injection succeeds. */
  readonly acknowledgeAgentEvents?: () => void
  readonly delay?: (milliseconds: number, signal?: AbortSignal) => Promise<void>
  /** Supplies passive sub-agent status lines at safe provider/tool boundaries. */
  readonly drainAgentEvents?: () => readonly string[]
  /** Supplies steering (text, optionally with images) at safe provider/tool boundaries for daemon turns. */
  readonly drainSteer?: (boundary?: 'start' | 'final') => readonly SteerInput[]
  /**
   * A signal that is aborted once the user steers and stays aborted until the
   * next non-final `drainSteer`. Blocking waits (tools that only wait, and the
   * end-of-turn wait for background agents) return early on it so the steer
   * reaches the model in this turn. Never a cancellation of work in flight.
   */
  readonly steerWake?: () => AbortSignal
  /** Optional plugin hook dispatch surface; when absent the turn dispatches no hooks. */
  readonly hookRunner?: HookRunner
  readonly llm: LlmClient
  /**
   * Build a client from the latest provider settings and login (the active
   * profile, re-read). When a request fails because the plan or balance is
   * used up, the loop compares this client's credential with the one that
   * failed and retries once as the new account or key — for any provider,
   * whether the change came from an account switcher, a fresh login or an
   * edited API key.
   */
  readonly refreshLlm?: () => LlmClient | undefined
  /**
   * Reload a local engine Xerxes started when it lost the model mid-turn (see
   * `local/engineRecovery.ts`). Asked at most once per turn, when a model
   * request fails with a dropped or refused connection or the engine says the
   * model is gone; a reload means the step is retried once, and the retry
   * event says what was reloaded.
   */
  readonly recoverEngine?: RecoverEngine
  /**
   * Re-read the tool list before each model step, given the one in use.
   * Return the same array when nothing changed (keeps the request byte-stable
   * for prompt caching). Lets a plugin installed mid-turn be called at once.
   */
  readonly refreshTools?: (current: readonly ToolDefinition[] | undefined) => readonly ToolDefinition[] | undefined
  /** How long a used-up plan waits for such a credential change (default 8s). */
  readonly credentialSwitchWaitMs?: number
  /** Monotonic millisecond clock for provider telemetry; Date.now by default. */
  readonly now?: () => number
  /**
   * Observes provider-requested tools that were not included in the model-visible
   * surface. Returning `stop` ends the current turn without executing or retrying
   * those calls.
   */
  readonly onUnconfiguredToolCalls?: (calls: readonly ToolCall[]) => 'continue' | 'stop'
  /**
   * Per-tool execution axes. Absent it every tool is treated as unsafe to run
   * concurrently, so the loop stays strictly sequential — the previous behavior.
   */
  readonly capabilities?: (
    toolName: string,
    agentId?: string,
    /**
     * The call's arguments, so a tool whose safety depends on them can answer
     * per invocation. `exec_command` is the case that matters: deciding by name
     * alone makes every shell call a concurrency barrier, which splits a round
     * of five reads plus one `git status` into three serial groups.
     */
    args?: Readonly<Record<string, unknown>>,
  ) => {
    readonly concurrencySafe: boolean
    readonly interruptBehavior: 'block' | 'cancel'
  }
  readonly permissionBroker?: PermissionBroker
  /**
   * Replace an oversized tool result with a bounded, provider-facing stand-in.
   *
   * The loop owns no storage policy, so this is injected: the host decides
   * where the full bytes go and what the model is told about recovering them.
   * Returning the input unchanged is always valid. The raw text is still
   * recorded in `state.toolExecutions` before this runs, so the objective
   * guard's evidence and the audit trail stay lossless — only what the
   * provider sees is reduced.
   */
  readonly persistToolResult?: (toolName: string, content: string) => string
  readonly policy?: ToolPolicy
  /**
   * The local/cloud data boundary (`security/dataBoundary.ts`). Absent, or a
   * boundary whose mode is `off`, leaves every permission decision as it is
   * today. `reason` explains a boundary denial to the model.
   */
  readonly dataBoundary?: {
    toolDisposition(call: Pick<ToolCall, 'function'>, agentId?: string): PermissionDisposition | undefined
    reason?(call: Pick<ToolCall, 'function'>, agentId?: string): string | undefined
  }
  /**
   * The run's safety floor (`runtime/runSafety.ts`). Used only in `auto` mode:
   * it allows writes of new files in the output folder and sandboxed commands
   * without asking, gives exec_command its sandbox, and is told when the user
   * approves a write to an input file.
   */
  readonly runSafety?: RunSafetyPort
  /**
   * Automatic approval review (`security/autoReview.ts`). Used only in `auto`
   * mode, for calls that would otherwise ask the user and that do not ask even
   * under accept-all. Undefined from the reviewer means: ask the user as before.
   */
  readonly autoReviewer?: AutoReviewer
  /**
   * Relieve a context overflow once per overflowing round. Absent it the loop can only
   * report the overflow, because it has no compaction policy of its own.
   */
  readonly reduceContext?: ContextReducer
  /**
   * Host-owned threshold checked before every model round, including tool
   * continuations. `observedPromptTokens` is the provider's own count of the
   * previous round's request, when it reported one and the history it counted
   * is still the one being sent; hosts calibrate their estimate against it.
   */
  readonly contextCompactionDue?: (messages: readonly ChatMessage[], observedPromptTokens?: number) => boolean
  /**
   * Tokens the context window still has free for this round's reply, as the
   * host measured it in `contextCompactionDue`. A model's advertised output
   * ceiling can be half its window; sent as-is, it makes a request whose prompt
   * plus `max_tokens` exceeds the window, which strict providers reject.
   */
  readonly roundOutputRoom?: () => number | undefined
  readonly retryDelays?: readonly number[]
  /**
   * How many times a refused, reset or unreachable connection is retried
   * before the turn fails with an actionable error. Hosts pass
   * `defaultMaxNetworkRetries(baseUrl)` (3 for a loopback endpoint, 6
   * otherwise); absent, the remote default (6) applies.
   */
  readonly maxNetworkRetries?: number
  /**
   * Ceiling for provider-suggested Retry-After waits (ms). Route-owned via the
   * provider registry; defaults to {@link MAX_SUGGESTED_RETRY_DELAY_MS}.
   */
  readonly maxSuggestedRetryDelayMs?: number
  /**
   * Abort a provider attempt that yields no chunk within this budget (ms), so a
   * socket held open without data stalls one attempt instead of the whole turn.
   * Defaults to {@link DEFAULT_STREAM_INACTIVITY_TIMEOUT_MS}; non-positive or
   * non-finite values disable the watchdog. The first chunk of each attempt
   * may take longer, scaled to the prompt size ({@link firstChunkTimeoutMs}).
   */
  readonly streamInactivityTimeoutMs?: number
  /** Override parser behavior for an isolated diagnostic streaming surface. */
  readonly thinkingParserFactory?: () => ThinkingStreamParser
  readonly toolExecutor?: ToolExecutor
}

/**
 * Drive a complete agent turn. Events are fully serializable so daemon, HTTP,
 * MCP, channels, and the OpenTUI client share one internal vocabulary.
 */
export async function* runTurn(
  request: TurnRequest,
  dependencies: TurnDependencies,
  signal?: AbortSignal,
): AsyncGenerator<StreamEvent> {
  const state = request.state
  const permissionMode = request.permissionMode ?? DEFAULT_PERMISSION_MODE
  const maxToolTurns = request.maxToolTurns ?? DEFAULT_MAX_TOOL_TURNS
  const maxModelTurns = request.maxModelTurns ?? Number.POSITIVE_INFINITY
  if (maxModelTurns !== Number.POSITIVE_INFINITY && (!Number.isInteger(maxModelTurns) || maxModelTurns < 1)) {
    throw new TypeError('maxModelTurns must be a positive integer or Infinity')
  }
  if (maxToolTurns !== Number.POSITIVE_INFINITY && (!Number.isInteger(maxToolTurns) || maxToolTurns < 1)) {
    throw new TypeError('maxToolTurns must be a positive integer or Infinity')
  }
  const retryDelays = dependencies.retryDelays ?? DEFAULT_RETRY_DELAYS
  const maxSuggestedRetryDelayMs =
    dependencies.maxSuggestedRetryDelayMs ?? MAX_SUGGESTED_RETRY_DELAY_MS
  const streamInactivityTimeoutMs =
    dependencies.streamInactivityTimeoutMs ?? DEFAULT_STREAM_INACTIVITY_TIMEOUT_MS
  const now = dependencies.now ?? (() => performance.now())
  const hookRunner = dependencies.hookRunner
  // One instance per turn, so a subagent running under a stricter policy burns
  // its own budget instead of the parent's.
  const denialBudget = new DenialBudget(request.maxConsecutiveDenials)
  const maxIdenticalFailedToolRounds = normalizeIdenticalFailedToolCeiling(request.maxIdenticalFailedToolRounds)
  const toolContext: ToolExecutionContext = {
    ...(request.agentId ? { agentId: request.agentId } : {}),
    ...(request.sessionId ? { sessionId: request.sessionId } : {}),
    metadata: state.metadata,
  }
  if (!request.systemPromptRequestOnly) ensureSystemPrompt(state.messages, request.systemPrompt)
  state.messages.push({
    role: 'user',
    content: request.userMessage,
    ...(request.userDisplayText === undefined ? {} : { displayText: request.userDisplayText }),
    ...(request.userOrigin === undefined ? {} : { origin: request.userOrigin }),
    ...(request.userActor === undefined ? {} : { xerxes_actor: request.userActor }),
  })
  state.metadata.model = request.model
  state.turnCount += 1
  await dispatchHook(hookRunner, 'on_turn_start', {
    ...(request.agentId ? { agentId: request.agentId } : {}),
    model: request.model,
    ...(request.sessionId ? { sessionId: request.sessionId } : {}),
    turnCount: state.turnCount,
    userMessage: request.userMessage,
  })

  let inputTokens = 0
  let outputTokens = 0
  let cacheReadTokens = 0
  let cacheCreationTokens = 0
  let reasoningTokens = 0
  let reasoningUsageComplete = true
  let usageComplete = true
  let turnServiceTier: string | undefined
  let apiCallsCount = 0
  let objectiveGuardRetries = 0
  /** Empty replies answered with a nudge this turn; see EMPTY_REPLY_NUDGE. */
  let emptyReplyNudges = 0
  /** Unfinished in_progress todo nudges issued this turn (at most once). */
  let todoCompletionNudges = 0
  let latestInProgressTodos: string[] = initialInProgressTodos(state.metadata.xerxes_todos_v1)
  let todoUpdatedThisTurn = false
  const objectiveToolExecutions: ObjectiveToolExecutionEvidence[] = []
  let toolCallsCount = 0
  let forceToolFreeSummary = false
  let latestToolRoundText: string | undefined
  let turnLimit = maxToolTurns
  const objectiveGuardLimit = objectiveGuardRetryLimit(
    request.objectiveGuardMaxRetries === undefined
      ? {}
      : { objective_guard_max_retries: request.objectiveGuardMaxRetries },
  )
  let pendingRoundToolCalls: readonly ToolCall[] = []
  const answeredRoundToolCallIds = new Set<string>()
  /** Record one tool result, letting tool_result_persist hooks rewrite it first. */
  const recordToolResult = async (result: ToolResult, call: ToolCall): Promise<ToolResult> => {
    const mutated = hookRunner === undefined
      ? undefined
      : hookMutation(await dispatchHook(hookRunner, 'tool_result_persist', {
        name: result.name,
        permitted: result.permitted,
        result: result.result,
        toolCallId: result.toolCallId,
      }), result.result)
    const hooked = typeof mutated === 'string' && mutated !== result.result
      ? { ...result, result: mutated }
      : result
    // Single normalization point for everything the provider will see, placed
    // after the hooks so a hook that blanks or injects into a result is
    // covered too. Persisting the same string the tool_end event carries keeps
    // the transcript and the rendered result byte-identical.
    const normalized = normalizeToolOutput(hooked.name, hooked.result)
    const recorded = normalized === hooked.result ? hooked : { ...hooked, result: normalized }
    // The provider's copy may be reduced while the human's is not. The TUI
    // renders `tool_end`, and a user watching a build scroll past is not helped
    // by a preview of it, so the returned result stays whole and only the
    // transcript message carries the stand-in.
    let providerContent: string | undefined
    try {
      providerContent = dependencies.persistToolResult?.(recorded.name, recorded.result)
    } catch {
      // Spill storage is an optimization, never part of tool correctness. If
      // persistence fails, keep the complete matched result inline rather than
      // letting the exception strand the assistant tool call without a reply.
      providerContent = undefined
    }
    appendToolResult(
      state,
      recorded,
      call,
      objectiveToolExecutions,
      providerContent === recorded.result ? undefined : providerContent,
    )
    answeredRoundToolCallIds.add(call.id)
    return recorded
  }

  let consecutiveUnconfiguredOnlyRounds = 0
  let lastFailedRoundSignature: string | undefined
  let consecutiveIdenticalFailedRounds = 0
  /** Set when a round ends without post-processing: a terminal provider failure or a caller abort. */
  let terminalProviderFailure = false
  let stopReason: TurnStopReason = signal?.aborted ? 'aborted' : 'tool_budget_exhausted'
  /**
   * One reduction per overflowing request: a reducer that already ran cannot
   * free the same tokens twice. Re-armed by every round that completes, since
   * a goal round can run for hours and outgrow the window more than once.
   */
  let contextReductionAttempted = false
  /** Why this round's automatic compaction made no room; named in the stop text. */
  let contextReductionFailure: string | undefined
  /** The provider's count of the last completed round's prompt; see `contextCompactionDue`. */
  let observedPromptTokens: number | undefined
  /**
   * Hysteresis after a proactive compaction that freed real tokens (`tokensFreed > 0`)
   * while the retained recent tool tail still sits above the soft trigger threshold
   * (e.g. 71% ctx vs a 60% threshold): allow the turn to keep running instead of
   * aborting it when plenty of context window remains; reactive overflow recovery
   * still protects the hard provider limit.
   */
  let proactiveCompactCooldownUntil = 0
  // The client in use; swapped when a used-up account is replaced mid-turn.
  let llm = dependencies.llm
  let credentialSwitchAttempted = false
  let engineRecoveryAttempted = false
  const replyBudget = request.replyBudget === undefined ? modelCard(request.model).replyBudget : request.replyBudget ?? undefined
  /** Replies the reply budget stopped this turn; see MAX_REPLY_BUDGET_STOPS. */
  let replyBudgetStops = 0
  // The tools offered this step; refreshed between steps (see refreshTools).
  let turnTools = request.tools
  let outputLimitEscalations = 0
  let consecutiveTruncatedCallRounds = 0
  let outputTokenOverride: number | undefined
  // A terminally interrupted attempt still owns the output already shown to
  // the user. Keep only emitted text/reasoning, never incomplete tool calls or
  // synthetic diagnostics. A new retry replaces this capture; a successful
  // round commits its normal, complete message and clears it.
  let persistUnfinishedRound: (() => void) | undefined
  let loopSettled = false
  try {
    for (let toolTurn = 0; !signal?.aborted && toolTurn < turnLimit && toolTurn < maxModelTurns; toolTurn += 1) {
      const injectedAgentEvents = appendAgentEventMessage(state, dependencies.drainAgentEvents?.())
      if (dependencies.refreshTools) {
        try { turnTools = dependencies.refreshTools(turnTools) } catch { /* keep the previous list */ }
      }
      // Use the same offer for the request and its reply, even if the user
      // changes modes in flight. Execution still checks the live policy.
      const visibleTools = forceToolFreeSummary ? [] : request.blockPlanDelegation
        ? turnTools?.filter(tool => !request.blockPlanDelegation?.(tool.function.name))
        : turnTools
      let steeredThisRound = false
      for (const steer of dependencies.drainSteer?.() ?? []) {
        const message = steerMessage('[steer from user]', steer)
        if (message) {
          state.messages.push(message)
          steeredThisRound = true
        }
      }
      if (injectedAgentEvents || steeredThisRound) {
        lastFailedRoundSignature = undefined
        consecutiveIdenticalFailedRounds = 0
      }
      const observedForRound = observedPromptTokens
      observedPromptTokens = undefined
      if (
        dependencies.reduceContext
        && state.messages.length >= proactiveCompactCooldownUntil
        && dependencies.contextCompactionDue?.(state.messages, observedForRound)
      ) {
        yield { type: 'compaction', active: true }
        let reduced: Awaited<ReturnType<ContextReducer>> | undefined
        try { reduced = await dependencies.reduceContext(state.messages, signal) }
        finally {
          const didCompact = Boolean(reduced && reduced.tokensFreed > 0)
          yield {
            type: 'compaction',
            active: false,
            ...(didCompact ? { compacted: true } : {}),
            ...(didCompact && reduced?.tokensBefore !== undefined ? { tokensBefore: reduced.tokensBefore } : {}),
            ...(didCompact && reduced?.tokensAfter !== undefined ? { tokensAfter: reduced.tokensAfter } : {}),
          }
        }
        signal?.throwIfAborted()
        if (reduced.nothingToCompact) {
          // History is already minimal (e.g. 2 messages right after /compact);
          // proceed with the model round instead of bricking the conversation.
          proactiveCompactCooldownUntil = state.messages.length + 6
        } else if (reduced.tokensFreed <= 0 && dependencies.contextCompactionDue(reduced.messages)) {
          throw new Error('Automatic compaction could not make room for the next model round; history retained. Run /compact to retry.')
        } else if (reduced.tokensFreed > 0) {
          state.messages.splice(0, state.messages.length, ...reduced.messages)
          proactiveCompactCooldownUntil = dependencies.contextCompactionDue(reduced.messages)
            ? state.messages.length + 6
            : 0
        }
      }
      // Per-attempt accumulators sit at round scope so the surviving attempt is
      // readable after the retry loop, but every attempt starts from a clean
      // slate: partial text, thinking, usage, and tool calls from a retried
      // attempt must never leak into the replacement assistant message.
      let parser = dependencies.thinkingParserFactory?.() ?? new ThinkingParser()
      let textParts: string[] = []
      let thinkingParts: string[] = []
      let thinkingSignature: string | undefined
      let roundToolCalls: readonly ToolCall[] = []
      let roundCallReasoning = new Map<string, string>()
      let lastUsage: TokenUsage | undefined
      /** A mid-round reduction: this round's usage no longer measures what the host estimated. */
      let roundHistoryReplaced = false
      let finishReason: string | undefined
      let streamCompleted = false
      let roundStartedAt = 0
      let roundFirstOutputAt: number | undefined
      let roundFirstStreamTokenAt: number | undefined
      let roundFirstContentAt: number | undefined
      let roundCompletedAt = 0
      let textDeduper = new ToolRoundTextDeduper(latestToolRoundText)

      for (let attempt = 0; ; attempt += 1) {
        const visibleText: string[] = []
        const visibleThinking: string[] = []
        const rememberVisible = (event: StreamEvent): StreamEvent => {
          if (event.type === 'text') visibleText.push(event.text)
          else if (event.type === 'thinking') visibleThinking.push(event.text)
          return event
        }
        persistUnfinishedRound = () => {
          persistUnfinishedRound = undefined
          const content = visibleText.join(''), thinking = visibleThinking.join('')
          if (!content && !thinking) return
          state.messages.push({ role: 'assistant', content, ...(thinking ? { thinking } : {}) })
          state.thinkingContent.push(thinking)
        }
        parser = dependencies.thinkingParserFactory?.() ?? new ThinkingParser()
        textParts = []
        thinkingParts = []
        thinkingSignature = undefined
        roundToolCalls = []
        roundCallReasoning = new Map()
        const unclaimedThinking: string[] = []
        lastUsage = undefined
        finishReason = undefined
        textDeduper = new ToolRoundTextDeduper(latestToolRoundText)
        const attemptSignal = linkAttemptSignal(signal)
        let attemptCredential: string | undefined
        let recordUsage: ReturnType<typeof chargeModelCall>
        let attemptCompleted = false
        let attemptStreamed = false
        let attemptRejected = false
        // The reply budget counts reasoning until the reply acts: its first
        // tool call or answer text. After that it is doing work, not stuck.
        let replyActing = false
        let replyReasoningChars = 0
        try {
          attemptSignal.controller.signal.throwIfAborted()
          if (dependencies.refreshLlm && !credentialSwitchAttempted) {
            attemptCredential = await llm.authFingerprint?.(attemptSignal.controller.signal).catch(() => undefined)
          }
          recordUsage = chargeModelCall()
          apiCallsCount += 1
          roundStartedAt = now()
          roundFirstOutputAt = undefined
          roundFirstStreamTokenAt = undefined
          roundFirstContentAt = undefined
          roundCompletedAt = 0
          const promptTokens = roughPromptTokens(
            state.messages,
            visibleTools,
            request.systemPromptRequestOnly ? request.systemPrompt : undefined,
          )
          yield { type: 'provider_wait', active: true, promptTokens }
          let awaitingOutput = true
          try {
            for await (const delta of watchProviderStream(
              llm.stream(
                completionRequest(
                  request,
                  state.messages,
                  visibleTools,
                  outputTokenOverride,
                  dependencies.roundOutputRoom?.(),
                ),
                attemptSignal.controller.signal,
              ),
              streamInactivityTimeoutMs,
              attemptSignal,
              firstChunkTimeoutMs(streamInactivityTimeoutMs, promptTokens),
            )) {
              attemptStreamed = true
              const hasStreamToken = Boolean(delta.content || delta.thinking)
              const hasContentToken = Boolean(delta.content)
              if (awaitingOutput && hasModelOutput(delta)) {
                awaitingOutput = false
                yield { type: 'provider_wait', active: false }
              }
              if ((roundFirstOutputAt === undefined && hasModelOutput(delta))
                || (roundFirstStreamTokenAt === undefined && hasStreamToken)
                || (roundFirstContentAt === undefined && hasContentToken)) {
                const observedAt = now()
                if (roundFirstOutputAt === undefined && hasModelOutput(delta)) roundFirstOutputAt = observedAt
                if (roundFirstStreamTokenAt === undefined && hasStreamToken) roundFirstStreamTokenAt = observedAt
                if (roundFirstContentAt === undefined && hasContentToken) roundFirstContentAt = observedAt
              }
              const parts = processDelta(delta, parser, textParts, thinkingParts)
              for (const part of parts) {
                if (part.type === 'thinking') unclaimedThinking.push(part.text)
                // Live incremental emission: each deduped part is yielded the
                // moment it arrives, so consumers render text while the provider
                // is still streaming. 95c53d6 buffered whole rounds here, which
                // silenced live output end to end; this restores the inline
                // yield. The deduper still withholds exactly one thing — the
                // not-yet-diverged replay prefix it must hold back — so retry
                // replay suppression is unchanged.
                for (const visible of textDeduper.push(part)) yield rememberVisible(visible)
              }
              if (replyBudget !== undefined && !replyActing) {
                for (const part of parts) {
                  if (part.type === 'thinking') replyReasoningChars += part.text.length
                  else if (part.text.trim()) replyActing = true
                }
                if (delta.toolCalls?.length) replyActing = true
                const stopped = replyActing || roundFirstStreamTokenAt === undefined
                  ? undefined
                  : replyBudgetExceeded(replyBudget, replyReasoningChars, now() - roundFirstStreamTokenAt)
                if (stopped) {
                  attemptSignal.controller.abort(stopped)
                  throw stopped
                }
              }
              if (delta.toolCalls) {
                const merged = [...roundToolCalls]
                for (const toolCall of delta.toolCalls) {
                  const existing = merged.findIndex(candidate => candidate.id === toolCall.id)
                  if (existing === -1) {
                    if (unclaimedThinking.length > 0) {
                      roundCallReasoning.set(toolCall.id, unclaimedThinking.splice(0).join(''))
                    }
                    merged.push(toolCall)
                  } else {
                    merged[existing] = toolCall
                  }
                }
                roundToolCalls = merged
              }
              if (delta.thinkingSignature) {
                thinkingSignature = delta.thinkingSignature
              }
              if (delta.usage) {
                lastUsage = mergeUsage(lastUsage, delta.usage)
              }
              // Every adapter normalizes its own truncation token onto 'length',
              // so one assignment beside the usage merge is the whole detection.
              if (delta.finishReason) {
                finishReason = delta.finishReason
              }
            }
          } finally {
            if (awaitingOutput) yield { type: 'provider_wait', active: false }
          }
          for (const flushed of parser.process('')) {
            if (flushed.type === 'text') {
              textParts.push(flushed.text)
              for (const visible of textDeduper.push({ type: 'text', text: flushed.text })) yield rememberVisible(visible)
            } else {
              thinkingParts.push(flushed.text)
              unclaimedThinking.push(flushed.text)
              for (const visible of textDeduper.push({ type: 'thinking', text: flushed.text })) yield rememberVisible(visible)
            }
          }
          if (unclaimedThinking.length > 0 && roundToolCalls.length > 0) {
            const targetCall = roundToolCalls.find(call => !roundCallReasoning.has(call.id)) ?? roundToolCalls.at(-1)
            if (targetCall) {
              const previous = roundCallReasoning.get(targetCall.id) ?? ''
              roundCallReasoning.set(targetCall.id, previous + unclaimedThinking.splice(0).join(''))
            }
          }
          roundCompletedAt = now()
          streamCompleted = true
          attemptCompleted = true
          break
        } catch (error) {
          // A failed provider attempt may have consumed tokens without returning
          // usage. Keep the exact API-call count, but do not present later
          // successful-round usage as a complete total for the turn.
          usageComplete = false
          reasoningUsageComplete = false
          // The reply budget stopped this reply. It did not fail, so it spends
          // no retry: its reasoning is dropped (kept, it would make the next
          // prompt as long as the runaway reply), the model is told why, and
          // the step is asked again. Past MAX_REPLY_BUDGET_STOPS the turn ends.
          if (error instanceof ReplyBudgetError && !signal?.aborted) {
            persistUnfinishedRound = undefined
            replyBudgetStops += 1
            if (replyBudgetStops > MAX_REPLY_BUDGET_STOPS) {
              yield { type: 'text', text: replyBudgetStopText(error) }
              terminalProviderFailure = true
              stopReason = 'output_limit'
              break
            }
            yield {
              type: 'provider_retry',
              cause: 'reply_budget',
              error: `${error.message} Asking again with a note (${replyBudgetStops} of ${MAX_REPLY_BUDGET_STOPS}).`,
              attempt: replyBudgetStops,
              maxAttempts: MAX_REPLY_BUDGET_STOPS + 1,
              delay: 0,
              final: false,
            }
            state.messages.push({ role: 'user', content: replyBudgetNudge(error), origin: 'harness' })
            attempt -= 1
            continue
          }
          attemptRejected = !attemptStreamed && providerRejectedRequest(error)
          const classified = classifyError(error)
          await dispatchHook(hookRunner, 'on_error', {
            ...(request.agentId ? { agentId: request.agentId } : {}),
            attempt: attempt + 1,
            error: errorMessage(error),
            kind: classified.kind,
            ...(request.sessionId ? { sessionId: request.sessionId } : {}),
          })
          // A context overflow is not a failed try at the same request, it is a
          // request that will never fit. Reducing the history and reissuing the
          // round is a different request, so it must not spend a retry slot —
          // otherwise a single overflow burns the budget the next genuinely
          // transient failure needs.
          if (
            classified.kind === ErrorKind.CONTEXT_OVERFLOW
            && !contextReductionAttempted
            && dependencies.reduceContext !== undefined
            && signal?.aborted !== true
          ) {
            contextReductionAttempted = true
            yield { type: 'compaction', active: true }
            let reduction: Awaited<ReturnType<typeof reduceContextSafely>>
            try { reduction = await reduceContextSafely(dependencies.reduceContext, state.messages, signal) }
            finally { yield { type: 'compaction', active: false } }
            contextReductionFailure = reduction.failure
            if (reduction.failure === undefined) {
              state.messages.splice(0, state.messages.length, ...reduction.messages)
              roundHistoryReplaced = true
              yield {
                type: 'provider_retry',
                error: errorMessage(error),
                attempt: attempt + 1,
                maxAttempts: retryDelays.length + 1,
                delay: 0,
                final: false,
              }
              attempt -= 1
              continue
            }
          }
          // A used-up plan is not fixed by waiting seconds — but it may already
          // have been fixed elsewhere: an account switcher moved to another
          // account, the user signed in again, or edited the key. Give that a
          // brief window, then retry exactly once as the new credential.
          if (
            classified.kind === ErrorKind.QUOTA_EXCEEDED
            && !credentialSwitchAttempted
            && dependencies.refreshLlm !== undefined
            && attemptCredential !== undefined
            && signal?.aborted !== true
          ) {
            credentialSwitchAttempted = true
            const replacement = await awaitCredentialSwitch(
              attemptCredential,
              dependencies.refreshLlm,
              dependencies.credentialSwitchWaitMs ?? 8_000,
              dependencies.delay ?? defaultDelay,
              signal,
            )
            if (replacement) {
              llm = replacement
              yield {
                type: 'provider_retry',
                error: `${errorMessage(error)} — retrying with the newly selected account or key`,
                attempt: attempt + 1,
                maxAttempts: retryDelays.length + 1,
                delay: 0,
                final: false,
              }
              attempt -= 1
              continue
            }
          }
          // A local engine that lost its model fails every request until it
          // is reloaded, so waiting out the network backoff does not help.
          // Reload it once per turn and retry the step; a reload that fails
          // is named in the retry event and the usual handling follows.
          let engineRecoveryFailure: string | undefined
          if (
            !engineRecoveryAttempted
            && dependencies.recoverEngine !== undefined
            && signal?.aborted !== true
            && isEngineFailure(error)
          ) {
            engineRecoveryAttempted = true
            let reloaded: string | undefined
            try {
              reloaded = await dependencies.recoverEngine()
            } catch (recoveryError) {
              engineRecoveryFailure = `the engine could not be reloaded: ${errorMessage(recoveryError)}`
            }
            if (reloaded !== undefined && !signal?.aborted) {
              yield {
                type: 'provider_retry',
                error: `${providerErrorText(error)}. ${reloaded}`,
                attempt: attempt + 1,
                maxAttempts: retryDelays.length + 1,
                delay: 0,
                final: false,
              }
              attempt -= 1
              continue
            }
          }
          // Only transient failures earn another attempt. Auth, validation,
          // configuration, and other terminal errors fail the round at once.
          // A refused or unreachable endpoint waits on its own backoff, but only
          // `maxNetworkRetries` times: a dead local server used to retry until
          // the user aborted the turn.
          const networkRetry = isRecoverableNetworkError(error)
          const maxNetworkRetries = dependencies.maxNetworkRetries ?? defaultMaxNetworkRetries()
          const networkRetriesExhausted = networkRetry && attempt >= maxNetworkRetries
          const final = (!networkRetry && attempt >= retryDelays.length)
            || networkRetriesExhausted
            || error instanceof ModelCallBudgetError
            || error instanceof ModelTokenBudgetError
            || error instanceof ModelUsageCheckpointError
            || !classified.retryable
            || signal?.aborted === true
          const suggestedDelay = classified.suggestedBackoffSeconds === undefined
            ? 0
            : Math.min(maxSuggestedRetryDelayMs, classified.suggestedBackoffSeconds * 1_000)
          const delay = final ? 0 : Math.max(networkRetry ? Math.min(30_000, 1_000 * 2 ** Math.min(attempt, 5)) : (retryDelays[attempt] ?? 0), suggestedDelay)
          yield {
            type: 'provider_retry',
            error: engineRecoveryFailure === undefined ? errorMessage(error) : `${errorMessage(error)} — ${engineRecoveryFailure}`,
            attempt: attempt + 1,
            maxAttempts: networkRetry ? 0 : retryDelays.length + 1,
            delay,
            final,
          }
          if (final) {
            // Terminal provider failure: surface the error as an explicit event
            // and stop the turn. Persisting it as ordinary assistant text
            // polluted durable history with `[Error: ...]` messages, and the
            // objective guard could then re-call a terminally failed provider
            // (auth/config) until its retry limit.
            //
            // Cancellation is not a provider failure (bugfix): when the caller's
            // signal aborted mid-stream the attempt error is just the abort
            // surfacing, so emitting a synthetic `[Error: ...]` text event would
            // fabricate model output and reporting `provider_failed` would map
            // a user escape to a hard subagent failure downstream. The abort
            // wins even if the raced error classified as a context overflow —
            // that classification is preserved for genuine overflows below.
            if (signal?.aborted) {
              terminalProviderFailure = true
              stopReason = 'aborted'
              break
            }
            const overflow = classified.kind === ErrorKind.CONTEXT_OVERFLOW
            yield {
              type: 'text',
              text: overflow
                ? renderContextOverflowStopGuard(contextReductionFailure ?? (contextReductionAttempted ? 'the compacted conversation still did not fit' : undefined))
                : networkRetriesExhausted
                  ? `[Error: ${providerErrorText(error)} — gave up after ${maxNetworkRetries} network ${maxNetworkRetries === 1 ? 'retry' : 'retries'}. `
                    + 'Check that the provider endpoint is running and reachable, then retry the prompt.]'
                  : `[Error: ${providerErrorText(error)}]`,
            }
            terminalProviderFailure = true
            stopReason = overflow ? 'context_overflow' : 'provider_failed'
            break
          }
          await (dependencies.delay ?? defaultDelay)(delay, signal)
        } finally {
          // A request the provider refused outright billed nothing. Settling it
          // as unknown spend blocked a token-capped goal for good on its first
          // 429, since unmeasured receipts fail every later admission closed.
          try { recordUsage?.(attemptRejected ? REJECTED_REQUEST_USAGE : lastUsage, attemptCompleted || attemptRejected) }
          finally { attemptSignal.release() }
        }
      }

      if (terminalProviderFailure) {
        break
      }
      if (!streamCompleted) {
        throw new Error('LLM stream exited without completion or error')
      }
      contextReductionAttempted = false
      contextReductionFailure = undefined
      if (lastUsage && !roundHistoryReplaced) {
        const measured = lastUsage.inputTokens + (lastUsage.cacheReadTokens ?? 0) + (lastUsage.cacheCreationTokens ?? 0)
        if (measured > 0) observedPromptTokens = measured
      }

      if (lastUsage === undefined) {
        usageComplete = false
        reasoningUsageComplete = false
      } else if (lastUsage.reasoningTokens === undefined) {
        reasoningUsageComplete = false
      }
      accumulateUsage(lastUsage, state, (usage) => {
        inputTokens += usage.inputTokens
        outputTokens += usage.outputTokens
        cacheReadTokens += usage.cacheReadTokens ?? 0
        cacheCreationTokens += usage.cacheCreationTokens ?? 0
        reasoningTokens += usage.reasoningTokens ?? 0
      })
      if (lastUsage?.serviceTier) {
        turnServiceTier = lastUsage.serviceTier
      }
      if (lastUsage) {
        // Emitted per provider round rather than only at turn_done: a turn that
        // runs for minutes across many rounds would otherwise report nothing
        // until it ended.
        // Tool calls from the Responses API become visible only on the terminal
        // event. Treating that event as both the first and last decode token
        // produced multi-million tok/s readings for Codex tool rounds. Throughput
        // needs an actual streamed text/reasoning interval, and sub-100ms bursts
        // are too coarse to be a meaningful sample.
        const streamedThinkingBytes = utf8.encode(thinkingParts.join('')).byteLength
        const streamedContentBytes = utf8.encode(textParts.join('')).byteLength
        const streamedToolBytes = toolCallsUtf8Bytes(roundToolCalls)
        const totalStreamedBytes = streamedContentBytes + streamedThinkingBytes + streamedToolBytes
        const reportedReasoning = lastUsage.reasoningTokens ?? 0
        const reasoningWasStreamed = reportedReasoning > 0
          && streamedThinkingBytes > 0
          && reportedReasoning <= streamedThinkingBytes / MIN_STREAMED_BYTES_PER_TOKEN + THROUGHPUT_TOKEN_SLACK
        const decodeStartAt = reasoningWasStreamed || reportedReasoning === 0
          ? roundFirstStreamTokenAt
          : roundFirstContentAt
        const decodeMilliseconds = decodeStartAt === undefined
          ? 0
          : Math.max(0, roundCompletedAt - decodeStartAt)
        const decodedTokens = reasoningWasStreamed
          ? Math.max(0, lastUsage.outputTokens)
          : Math.max(0, lastUsage.outputTokens - reportedReasoning)
        const relevantStreamedBytes = reasoningWasStreamed || reportedReasoning === 0
          ? totalStreamedBytes
          : streamedContentBytes + streamedToolBytes
        const measuredTokensPerSecond = decodeMilliseconds >= MIN_THROUGHPUT_SAMPLE_MS && decodedTokens > 0
          && decodedTokens <= relevantStreamedBytes / MIN_STREAMED_BYTES_PER_TOKEN + THROUGHPUT_TOKEN_SLACK
          ? decodedTokens * 1_000 / decodeMilliseconds
          : undefined
        const tokensPerSecond = measuredTokensPerSecond !== undefined
          && measuredTokensPerSecond <= MAX_THROUGHPUT_TOKENS_PER_SECOND
          ? measuredTokensPerSecond
          : undefined
        // Every prompt token is fresh, read from cache, or written to it; a
        // rate over the first two alone reads 100% on a step that rewrote the
        // whole prefix (Anthropic reports writes apart from input_tokens).
        const cacheInput = lastUsage.inputTokens + (lastUsage.cacheReadTokens ?? 0) + (lastUsage.cacheCreationTokens ?? 0)
        yield {
          type: 'usage_update',
          model: request.model,
          usage: lastUsage,
          cumulative: {
            inputTokens,
            outputTokens,
            ...(cacheReadTokens ? { cacheReadTokens } : {}),
            ...(cacheCreationTokens ? { cacheCreationTokens } : {}),
            ...(reasoningTokens ? { reasoningTokens } : {}),
          },
          durationMs: Math.max(0, roundCompletedAt - roundStartedAt),
          ...(roundFirstOutputAt === undefined
            ? {}
            : { ttftMs: Math.max(0, roundFirstOutputAt - roundStartedAt) }),
          ...(tokensPerSecond === undefined ? {} : { tokensPerSecond }),
          ...(lastUsage.cacheReadTokens !== undefined && cacheInput > 0
            ? { cacheHitRate: lastUsage.cacheReadTokens / cacheInput }
            : {}),
        }
      }

      const rawAssistantText = textParts.join('')
      // Flush whatever the deduper was still holding at round end: a replay
      // prefix that never diverged is emitted here, stripped of the overlap it
      // suppressed. Everything else already went out inline in the delta loop.
      const deduplication = textDeduper.finish()
      for (const visible of deduplication.events) yield visible
      const assistantText = rawAssistantText.slice(deduplication.suppressedPrefix)
      const providerToolCalls = roundToolCalls
      const { exposed, unconfigured } = partitionToolCalls(providerToolCalls, visibleTools)
      roundToolCalls = exposed
      const assistant: ChatMessage = {
        role: 'assistant',
        content: assistantText,
        ...(thinkingParts.length ? { thinking: thinkingParts.join('') } : {}),
        ...(thinkingSignature ? { thinking_signature: thinkingSignature } : {}),
        ...(providerToolCalls.length ? { tool_calls: providerToolCalls } : {}),
      }
      // Several providers reject an assistant message with no content at all.
      // A round that produced no text, no thinking, and no tool calls leaves
      // nothing worth persisting, so skip the empty assistant message and its
      // placeholder thinking entry.
      const hasAssistantContent =
        assistantText !== '' || thinkingParts.length > 0 || providerToolCalls.length > 0
      if (hasAssistantContent) {
        state.messages.push(assistant)
        if (thinkingParts.length) {
          state.thinkingContent.push(thinkingParts.join(''))
        } else {
          state.thinkingContent.push('')
        }
        if (providerToolCalls.length) {
          pendingRoundToolCalls = providerToolCalls
          answeredRoundToolCallIds.clear()
        }
      }
      persistUnfinishedRound = undefined
      if (providerToolCalls.length && assistantText) {
        latestToolRoundText = assistantText
      }

      // A truncated round is a half-finished thought. Persisted unexamined it
      // reads to the objective guard, and to the next turn, as a completed
      // answer, so the loop resumes it before anything downstream sees it.
      //
      // A truncated round that still asked for tools keeps its ordinary path:
      // the model continues on the next round regardless, and diverting here
      // would leave the persisted tool_use blocks without the tool_result
      // blocks Anthropic requires them to be paired with. Its last call is the
      // one being written when the limit hit, and every adapter repairs the
      // partial arguments into a well-formed object (half a file's content),
      // so that call is answered with an error instead of run.
      const truncatedCall = finishReason === 'length' ? providerToolCalls.at(-1) : undefined
      if (finishReason !== 'length') {
        outputLimitEscalations = 0
        consecutiveTruncatedCallRounds = 0
      } else if (truncatedCall) {
        consecutiveTruncatedCallRounds += 1
      }
      if (truncatedCall && configuredMaxTokens(request) === undefined) outputTokenOverride = OUTPUT_LIMIT_RETRY_MAX_TOKENS
      if (finishReason === 'length' && providerToolCalls.length === 0) {
        if (toolTurn + 1 >= maxModelTurns) {
          stopReason = 'tool_budget_exhausted'
          break
        }
        if (outputLimitEscalations >= MAX_OUTPUT_LIMIT_ESCALATIONS) {
          yield {
            type: 'text',
            text: renderIntervention({
              kind: 'stop-guard',
              attempts: MAX_OUTPUT_LIMIT_ESCALATIONS,
              variant: 'output-limit-escalated',
            }),
          }
          stopReason = 'output_limit'
          break
        }
        outputLimitEscalations += 1
        // A truncation still consumed a provider call, but it produced no tool
        // work, so charging it to the tool budget would shorten the turn the
        // model is trying to finish. Same bookkeeping as an appended agent event.
        if (toolTurn + 1 >= turnLimit) turnLimit += 1
        if (outputLimitEscalations === 1 && configuredMaxTokens(request) === undefined) {
          // First truncation with no caller-pinned ceiling: the provider default
          // was simply too small. Regenerate the round with a real window rather
          // than asking the model to continue from a sentence it cut in half.
          if (hasAssistantContent) {
            state.messages.pop()
            state.thinkingContent.pop()
          }
          // Deliberately not fed to the cross-round text deduper: the popped
          // text is gone from history, so suppressing the regenerated prefix
          // would drop it from the transcript as well as from the stream.
          //
          // Live-emission note (bugfix reverting the 95c53d6 round buffering):
          // because deduped parts now stream inline, this discarded round's
          // truncated text was already yielded while the provider was still
          // streaming, before `finishReason: 'length'` revealed it as
          // regenerable. Text events have no supersession mechanism — unlike
          // screenshot tool results, which supersedeScreenshotToolResults
          // collapses in history — so an emitted prefix cannot be retracted,
          // and buffering every round until its finish reason arrives (the
          // 95c53d6 approach) would silence all live streaming to keep only
          // this rare window clean. The accepted tradeoff: consumers briefly
          // see the severed prefix before the wider-window regeneration below;
          // the transcript of record stays correct because the assistant
          // message was popped here.
          outputTokenOverride = OUTPUT_LIMIT_RETRY_MAX_TOKENS
          continue
        }
        state.messages.push({ role: 'user', content: OUTPUT_LIMIT_RESUME_REMINDER, origin: 'harness' })
        yield { type: 'text', text: '\n[Output limit reached. Resuming.]' }
        continue
      }

      if (unconfigured.length) {
        toolCallsCount += unconfigured.length
        for (const call of unconfigured) {
          const result = await recordToolResult(unconfiguredToolResult(call), call)
          yield { type: 'tool_end', result }
        }
        if (dependencies.onUnconfiguredToolCalls?.(unconfigured) === 'stop' || forceToolFreeSummary) {
          for (const call of pendingRoundToolCalls) {
            if (answeredRoundToolCallIds.has(call.id)) continue
            const result = await recordToolResult(cancelledToolResult(call), call)
            yield { type: 'tool_end', result }
          }
          pendingRoundToolCalls = []
          stopReason = 'unconfigured_tools'
          break
        }
        if (!roundToolCalls.length) {
          pendingRoundToolCalls = []
          consecutiveUnconfiguredOnlyRounds += 1
          if (consecutiveUnconfiguredOnlyRounds >= MAX_UNCONFIGURED_ONLY_ROUNDS) {
            // The model keeps requesting tools outside the configured surface
            // and no stop hook intervened. Without a cap this loops one
            // provider call per round forever (maxToolTurns is unbounded).
            yield {
              type: 'text',
              text: renderIntervention({
                kind: 'stop-guard',
                attempts: consecutiveUnconfiguredOnlyRounds,
                variant: 'unconfigured-tools-loop',
              }),
            }
            stopReason = 'unconfigured_tools'
            break
          }
          continue
        }
      }
      if (roundToolCalls.length > 0 || unconfigured.length === 0) {
        consecutiveUnconfiguredOnlyRounds = 0
      }

      if (!roundToolCalls.length) {
        // A steer wakes the wait for background agents: the turn is still
        // running, so the steer belongs to this turn, not the next one.
        const steerWakeSignal = dependencies.steerWake?.()
        const agentWaitSignal = steerWakeSignal && signal
          ? AbortSignal.any([signal, steerWakeSignal])
          : steerWakeSignal ?? signal
        const agentEvents = await dependencies.awaitAgentEvents?.(agentWaitSignal) ?? []
        const appendedAgentEvents = appendAgentEventMessage(state, agentEvents)
        // A coordinator can acknowledge returned snapshots before cancellation
        // becomes observable here. Persist the delivered results first so an
        // interrupted parent either synthesizes them now or receives them from
        // its durable history on the next turn.
        if (signal?.aborted) {
          stopReason = 'aborted'
          break
        }
        if (appendedAgentEvents) {
          dependencies.acknowledgeAgentEvents?.()
          if (toolTurn + 1 >= turnLimit) turnLimit += 1
          continue
        }
        // The user steered while the model wrote its answer or while the turn
        // waited on agents: run one more round so the model reads it now.
        // The next round's drain resets the wake, so this cannot repeat
        // without a new steer.
        if (steerWakeSignal?.aborted) {
          if (toolTurn + 1 >= turnLimit) turnLimit += 1
          continue
        }
        // A reply with no visible text and no call we could read, after the turn
        // has already worked, is not an answer (raw text: a reply that only
        // repeats the last round is deduplicated to nothing, but it did answer): ending there reported workflow
        // agents as "completed without a final response" (Claude Code writing a
        // call in a form the harness could not parse). Ask again, twice at most.
        if (!rawAssistantText.trim() && (toolTurn > 0 || thinkingParts.some(part => part.trim().length > 0)) && emptyReplyNudges < MAX_EMPTY_REPLY_NUDGES) {
          emptyReplyNudges += 1
          state.messages.push({ role: 'user', content: EMPTY_REPLY_NUDGE, origin: 'harness' })
          if (toolTurn + 1 >= turnLimit) turnLimit += 1
          continue
        }
        // If the model tracked steps with TodoWriteTool and is finishing a turn
        // with a step still marked `in_progress`, nudge it once so the final
        // step does not stay stuck spinning in the UI.
        if (
          latestInProgressTodos.length > 0
          && (todoUpdatedThisTurn || toolTurn > 0)
          && todoCompletionNudges < MAX_TODO_COMPLETION_NUDGES
          && !forceToolFreeSummary
          && Boolean(visibleTools?.some(tool => tool.function.name === 'TodoWriteTool'))
        ) {
          todoCompletionNudges += 1
          state.messages.push({
            role: 'user',
            content: todoCompletionNudge(latestInProgressTodos),
            origin: 'harness',
          })
          if (toolTurn + 1 >= turnLimit) turnLimit += 1
          continue
        }
        // A session holding a live goal is driven by that goal, not by reading
        // its own prose: the turn ends here and the round driver decides at
        // idle whether the durable goal wants another round. Phrase matching
        // remains only for objective mode without a goal, where there is no
        // typed state to consult.
        const liveGoal = request.sessionId
          ? getGoal(state.metadata, request.sessionId)
          : undefined
        const objectiveDecision = liveGoal
          ? { shouldContinue: false, reason: '', reminder: '' }
          : inspectObjectiveResponse(assistantText, {
              evidence: { toolExecutions: objectiveToolExecutions },
              mode: currentInteractionMode(state, request.interactionMode),
            })
        if (!objectiveDecision.shouldContinue) {
          for (const steer of dependencies.drainSteer?.('final') ?? []) {
            const message = steerMessage('[steer from user saved for next turn]', steer)
            if (!message) continue
            state.messages.push(message)
            yield {
              type: 'text',
              text: renderIntervention({ kind: 'steer-note', content: steerText(steer).trim() || 'image' }),
            }
          }
          // The guard states its own grounds when it has any; today an accepted
          // answer carries an empty reason, so plain completion is the fallback.
          stopReason = objectiveDecision.reason.trim() ? 'objective_verified' : 'completed'
          break
        }
        objectiveGuardRetries += 1
        if (objectiveGuardRetries > objectiveGuardLimit) {
          for (const steer of dependencies.drainSteer?.('final') ?? []) {
            const message = steerMessage('[steer from user saved for next turn]', steer)
            if (!message) continue
            state.messages.push(message)
            yield {
              type: 'text',
              text: renderIntervention({ kind: 'steer-note', content: steerText(steer).trim() || 'image' }),
            }
          }
          yield {
            type: 'text',
            text: renderIntervention({
              kind: 'stop-guard',
              attempts: objectiveGuardLimit,
              reason: objectiveDecision.reason,
              variant: 'objective-guard-exhausted',
            }),
          }
          stopReason = 'objective_guard_exhausted'
          break
        }
        state.messages.push({ role: 'user', content: objectiveDecision.reminder, origin: 'harness' })
        yield {
          type: 'text',
          text:
            '\n[Objective gate: ' + objectiveDecision.reason + '. Continuing.]',
        }
        continue
      }

      toolCallsCount += roundToolCalls.length

      // PHASE A — decide, sequentially, inside the generator.
      //
      // Permission has to stay here: it yields a `permission_request` and awaits
      // the broker's answer, and a generator cannot yield from inside a
      // Promise.all callback. Keeping the whole interactive half single-threaded
      // also preserves the abort races handled below, which are the subtle part.
      // Nothing is recorded yet — the transcript is written in phase B, in
      // model-emitted order, so a parallel round replays byte-identically.
      const decisions: ToolDecision[] = []
      for (const call of roundToolCalls) {
        if (!call) continue
        if (signal?.aborted) {
          decisions.push({ call, kind: 'cancelled' })
          continue
        }
        if (call === truncatedCall) {
          decisions.push({ call, kind: 'truncated' })
          continue
        }
        // Repaired before hooks and checks see it, so every gate judges the
        // command that will run; a hook's own mutation is repaired the same way.
        const toolSchema = visibleTools?.find(tool => tool.function.name === call.function.name)?.function.parameters
        const repairedCall = repairToolCall(call, toolSchema)
        const beforeResult = await dispatchHook(hookRunner, 'before_tool_call', {
          ...(request.agentId ? { agentId: request.agentId } : {}),
          arguments: repairedCall.function.arguments,
          name: repairedCall.function.name,
          ...(request.sessionId ? { sessionId: request.sessionId } : {}),
          toolCallId: repairedCall.id,
        })
        const effectiveCall = repairToolCall(
          applyToolArgumentsMutation(
            repairedCall,
            hookMutation(beforeResult, repairedCall.function.arguments),
          ),
          toolSchema,
        )
        const liveMode = request.permissionModeProvider?.() ?? permissionMode
        const blockPlanDelegation = liveMode === 'plan' && request.blockPlanDelegation?.(effectiveCall.function.name) === true
        const planAcceptAll = liveMode === 'plan' && request.planAcceptAll?.() === true
        const gate = permissionGateOptions(dependencies, liveMode)
        const permission = permissionDisposition(
          effectiveCall,
          liveMode,
          dependencies.policy,
          request.agentId,
          blockPlanDelegation || planAcceptAll
            ? { ...gate, ...(blockPlanDelegation ? { blockPlanDelegation } : {}), ...(planAcceptAll ? { planAcceptAll } : {}) }
            : gate,
        )
        if (permission === 'deny') {
          const boundaryReason = dependencies.dataBoundary?.reason?.(effectiveCall, request.agentId)
          // Name Plan first only when it, not a policy or boundary, refused the call.
          const refusedByPlan = planAcceptAll && !blockPlanDelegation
            && permissionDisposition(effectiveCall, liveMode, dependencies.policy, request.agentId, gate) !== 'deny'
          const activeMode = currentInteractionMode(state, request.interactionMode)
          const readOnlyModeLabel = activeMode === 'researcher' ? 'Researcher mode' : 'Plan first'
          const detail = boundaryReason ?? (blockPlanDelegation
            ? `${readOnlyModeLabel} with Accept all does not start agents. Continue using the available read-only tools.`
            : refusedByPlan
              ? effectiveCall.function.name === 'TaskUpdateTool'
                ? `${readOnlyModeLabel} is read-only: TaskUpdateTool messages a running subagent and is not permitted here. Use TodoWriteTool to update your session checklist or ArtifactTool to write your plan.`
                : activeMode === 'researcher'
                  ? 'Researcher mode is read-only: this call could change files or state, so it was refused without asking. Continue with read-only tools, or switch to code mode to make changes.'
                  : 'Plan first is read-only: this call could change files or state, so it was refused without asking. Continue with read-only tools, or leave plan mode to make changes.'
              : undefined)
          decisions.push({
            call,
            kind: 'denied',
            reason: 'policy_denied',
            ...(detail === undefined ? {} : { detail }),
          })
          continue
        }
        if (permission === 'prompt') {
          // Automatic review (Codex's Guardian): in auto mode, a call that only asks
          // because of the mode (accept-all would run it) goes to the reviewer first.
          // Undefined from the reviewer falls through to the user, never to an allow.
          if (
            liveMode === 'auto'
            && dependencies.autoReviewer !== undefined
            && permissionDisposition(effectiveCall, 'accept-all', dependencies.policy, request.agentId, gate) === 'allow'
          ) {
            const verdict = await dependencies.autoReviewer.review(effectiveCall, state.messages, signal)
            if (signal?.aborted) {
              decisions.push({ call, kind: 'cancelled' })
              continue
            }
            if (verdict?.outcome === 'deny') {
              decisions.push({ call, kind: 'denied', reason: 'permission_rejected', reviewer: true, detail: verdict.rationale })
              continue
            }
            if (verdict?.outcome === 'allow') {
              dependencies.runSafety?.approved(effectiveCall)
              decisions.push({ call, effectiveCall, kind: 'allowed' })
              continue
            }
          }
          const permissionRequest = createPermissionRequest(effectiveCall)
          yield { type: 'permission_request', request: permissionRequest }
          const decision = (await dependencies.permissionBroker?.request(permissionRequest, signal)) ?? 'reject'
          // Injected brokers are allowed to resolve asynchronously. Cancellation
          // may land while a prompt is open, so an approval that races the abort
          // must not start a privileged tool with an already-aborted signal.
          if (signal?.aborted) {
            decisions.push({ call, kind: 'cancelled' })
            continue
          }
          if (decision === 'reject') {
            decisions.push({ call, kind: 'denied', reason: 'permission_rejected' })
            continue
          }
          dependencies.runSafety?.approved(effectiveCall)
        }
        if (hookRunner !== undefined) {
          const extensionPermission = await resolveToolPermission(hookRunner, {
            arguments: effectiveCall.function.arguments,
            toolName: effectiveCall.function.name,
          })
          if (!extensionPermission.allowed) {
            decisions.push({
              call,
              detail: extensionPermission.reason,
              hook: true,
              kind: 'denied',
              reason: 'policy_denied',
            })
            continue
          }
        }
        decisions.push({ call, effectiveCall, kind: 'allowed' })
      }

      // PHASE B — execute in maximal runs of consecutive concurrency-safe calls,
      // then emit strictly in model-emitted order regardless of completion order.
      const executedEffectiveCalls: ToolCall[] = []
      let roundAllowedCalls = 0
      let roundExecutionFailures = 0
      for (const group of groupToolDecisions(
        decisions.map(decision => decision.kind === 'allowed'
          ? { ...decision, call: decision.effectiveCall }
          : decision),
        call => capabilitiesFor(dependencies, request, call),
      )) {
        if (signal?.aborted && group.some(decision => decision.kind === 'allowed')) {
          for (const decision of group) {
            denialBudget.record('cancelled', decision.call.function.name)
            const result = await recordToolResult(cancelledToolResult(decision.call), decision.call)
            yield { type: 'tool_end', result }
          }
          continue
        }
        // Starts are announced before any work begins, in model-emitted order.
        // Consumers rely on this window: the daemon interleaves a subagent's
        // live events between a tool's start and its result, and the child
        // checkpointer commits a tool call while the tool is still running.
        // Emitting starts after Promise.all would collapse that window to zero.
        for (const decision of group) {
          if (decision.kind === 'allowed') {
            // The reasoning that preceded THIS call, not the whole round's.
            // A round with multiple tool calls splits its thinking at each
            // call boundary so each row shows the model's actual intent.
            const reasoning = roundCallReasoning.get(decision.effectiveCall.id)
            yield { type: 'tool_start', call: decision.effectiveCall, ...(reasoning ? { reasoning } : {}) }
          }
        }
        // Blocking waits return early once the user steers (see `steerWake`).
        // The metadata object stays the same reference, so a lone call still
        // writes straight into the turn's shared record.
        const steerWakeSignal = dependencies.steerWake?.()
        // Fully local mode sandboxes commands whatever the permission mode;
        // consult the live session mode so leaving plan mode or switching modes
        // mid-turn updates sandbox routing immediately.
        const liveGroupMode = request.permissionModeProvider?.() ?? permissionMode
        const commandSandbox = liveGroupMode === 'auto' || localOnlyActive() ? dependencies.runSafety?.commandSandbox() : undefined
        const roundContext: ToolExecutionContext = steerWakeSignal || commandSandbox
          ? {
              ...toolContext,
              ...(steerWakeSignal ? { wakeSignal: steerWakeSignal } : {}),
              ...(commandSandbox ? { commandSandbox } : {}),
            }
          : toolContext
        const outcomes = await Promise.all(group.map(async (decision, member) => {
          if (decision.kind !== 'allowed') return undefined
          const effectiveCall = decision.effectiveCall
          // A parallel member gets its own metadata object and its writes are
          // replayed in block order afterwards. `metadata` is one shared mutable
          // record handed to every handler, safe until now only because
          // execution was serial. A lone call keeps the shared object so a
          // single-tool round behaves exactly as it always has.
          let memberContext = group.length === 1
            ? roundContext
            : { ...roundContext, metadata: { ...toolContext.metadata } }
          const metadataWrites = new Set<PropertyKey>()
          if (group.length > 1) {
            memberContext = { ...memberContext, metadata: new Proxy(memberContext.metadata, {
              set(target, key, value) {
                metadataWrites.add(key)
                return Reflect.set(target, key, value)
              },
              deleteProperty(target, key) {
                metadataWrites.add(key)
                return Reflect.deleteProperty(target, key)
              },
              defineProperty(target, key, descriptor) {
                metadataWrites.add(key)
                return Reflect.defineProperty(target, key, descriptor)
              },
            }) }
          }
          const memberSignal = capabilitiesFor(dependencies, request, effectiveCall)
            .interruptBehavior === 'block'
            ? undefined
            : signal
          const startedAt = performance.now()
          try {
            const output = dependencies.toolExecutor
              ? await untilAborted(dependencies.toolExecutor.execute(effectiveCall, memberContext, memberSignal), memberSignal)
              : `Tool ${effectiveCall.function.name} is unavailable.`
            return { kind: 'success' as const, context: memberContext, metadataWrites, member, output, startedAt }
          } catch (error) {
            return { kind: 'failure' as const, context: memberContext, metadataWrites, error, member, startedAt }
          }
        }))
        if (group.length > 1) {
          // Replay actual top-level mutations, including deletion and writing
          // the original value. Copying the whole snapshot would undo earlier
          // siblings' writes to keys a later member never touched.
          for (const outcome of outcomes) {
            if (!outcome) continue
            for (const key of outcome.metadataWrites) {
              if (Object.hasOwn(outcome.context.metadata, key)) {
                Reflect.set(toolContext.metadata, key, Reflect.get(outcome.context.metadata, key))
              } else {
                Reflect.deleteProperty(toolContext.metadata, key)
              }
            }
          }
        }
        for (const [member, decision] of group.entries()) {
          if (decision.kind === 'cancelled') {
            denialBudget.record('cancelled', decision.call.function.name)
            const result = await recordToolResult(cancelledToolResult(decision.call), decision.call)
            yield { type: 'tool_end', result }
            continue
          }
          if (decision.kind === 'truncated') {
            const result = await recordToolResult(truncatedToolResult(decision.call), decision.call)
            yield { type: 'tool_end', result }
            continue
          }
          if (decision.kind === 'denied') {
            denialBudget.record(decision.reason, decision.call.function.name)
            const source = decision.hook ? 'hook' : decision.reviewer ? 'reviewer' : decision.reason === 'permission_rejected' ? 'user' : 'policy'
            const result = await recordToolResult(deniedToolResult(decision.call, source, decision.detail), decision.call)
            yield { type: 'tool_end', result }
            continue
          }
          const effectiveCall = decision.effectiveCall
          executedEffectiveCalls.push(effectiveCall)
          roundAllowedCalls += 1
          const outcome = outcomes[member]
          if (!outcome || outcome.kind === 'failure') {
            roundExecutionFailures += 1
            const result = await recordToolResult(
              failedToolResult(effectiveCall, outcome?.error, performance.now() - (outcome?.startedAt ?? 0)),
              effectiveCall,
            )
            const reasoning = roundCallReasoning.get(effectiveCall.id)
            yield { type: 'tool_end', result, ...(reasoning ? { reasoning } : {}) }
            continue
          }
          // A tool that actually ran means the model found a permitted route,
          // so any refusals before it were search rather than a denial loop.
          if (dependencies.toolExecutor) denialBudget.reset()
          let result: ToolResult = {
            name: effectiveCall.function.name,
            // Guarded here as well as on persist so after_tool_call hooks and the
            // tool_end event never see the bare '' that serializeToolResult
            // returns for a tool with nothing to report.
            result: isEffectivelyEmpty(outcome.output ?? '')
              ? emptyToolResult(effectiveCall.function.name)
              : outcome.output ?? '',
            permitted: true,
            toolCallId: effectiveCall.id,
            durationMs: performance.now() - outcome.startedAt,
          }
          const afterResult = await dispatchHook(hookRunner, 'after_tool_call', {
            ...(request.agentId ? { agentId: request.agentId } : {}),
            arguments: effectiveCall.function.arguments,
            name: effectiveCall.function.name,
            result: result.result,
            ...(request.sessionId ? { sessionId: request.sessionId } : {}),
            toolCallId: effectiveCall.id,
          })
          const mutatedOutput = hookMutation(afterResult, result.result)
          if (typeof mutatedOutput === 'string' && mutatedOutput !== result.result) {
            result = { ...result, result: mutatedOutput }
          }
          const recorded = await recordToolResult(result, effectiveCall)
          if (recorded.name === 'TodoWriteTool' && recorded.permitted) {
            todoUpdatedThisTurn = true
            latestInProgressTodos = initialInProgressTodos(parseTodoList(recorded.result))
          }
          if (isStructuredToolFailure(recorded.name, recorded.result)) {
            roundExecutionFailures += 1
          }
          const reasoning = roundCallReasoning.get(effectiveCall.id)
          yield { type: 'tool_end', result: recorded, ...(reasoning ? { reasoning } : {}) }
        }
      }
      pendingRoundToolCalls = []
      if (signal?.aborted) {
        stopReason = 'aborted'
        break
      }
      if (consecutiveTruncatedCallRounds >= MAX_OUTPUT_LIMIT_ESCALATIONS) {
        yield {
          type: 'text',
          text: renderIntervention({
            kind: 'stop-guard',
            attempts: MAX_OUTPUT_LIMIT_ESCALATIONS,
            variant: 'output-limit-escalated',
          }),
        }
        stopReason = 'output_limit'
        break
      }
      // Checked after the whole round rather than at the refusal site: every
      // tool_use block the assistant message carries must still get its
      // tool_result, or the next turn replays a history Anthropic rejects.
      // Waiting also lets a later permitted call in the same round clear the
      // streak, which is the correct reading of "consecutive".
      if (denialBudget.exhausted) {
        yield { type: 'text', text: denialBudgetStopText(denialBudget) }
        reportDenialLoop(dependencies, request, denialBudget)
        stopReason = 'tool_budget_exhausted'
        break
      }
      if (
        roundAllowedCalls > 0
        && roundExecutionFailures === roundAllowedCalls
        && unconfigured.length === 0
        && decisions.length === roundAllowedCalls
      ) {
        const signature = roundSignatureOf(executedEffectiveCalls)
        if (signature === lastFailedRoundSignature) {
          consecutiveIdenticalFailedRounds += 1
        } else {
          lastFailedRoundSignature = signature
          consecutiveIdenticalFailedRounds = 1
        }
        const repeatedToolName = executedEffectiveCalls[0]?.function.name ?? 'tool'
        if (
          maxIdenticalFailedToolRounds !== undefined
          && consecutiveIdenticalFailedRounds >= maxIdenticalFailedToolRounds
        ) {
          yield {
            type: 'text',
            text: identicalFailedToolStopText(repeatedToolName, consecutiveIdenticalFailedRounds),
          }
          reportIdenticalFailedToolLoop(
            dependencies,
            request,
            repeatedToolName,
            consecutiveIdenticalFailedRounds,
          )
          stopReason = 'tool_budget_exhausted'
          break
        }
        if (
          maxIdenticalFailedToolRounds !== undefined
          && consecutiveIdenticalFailedRounds === IDENTICAL_FAILED_TOOL_NUDGE_THRESHOLD
        ) {
          state.messages.push({
            role: 'user',
            content: identicalFailedToolNudge(repeatedToolName, consecutiveIdenticalFailedRounds),
            origin: 'harness',
          })
        }
      } else {
        lastFailedRoundSignature = undefined
        consecutiveIdenticalFailedRounds = 0
      }
      let needsFinalization = false
      if (toolTurn + 1 >= turnLimit) {
        const agentEvents = await dependencies.awaitAgentEvents?.(signal) ?? []
        const appendedAgentEvents = appendAgentEventMessage(state, agentEvents)
        if (signal?.aborted) {
          stopReason = 'aborted'
          break
        }
        if (appendedAgentEvents) {
          dependencies.acknowledgeAgentEvents?.()
          forceToolFreeSummary = true
          needsFinalization = true
        }
        if (needsFinalization) turnLimit += 1
      }
    }
    loopSettled = true
  } catch (error) {
    // Pair any assistant tool_calls committed earlier in this round before
    // surfacing the error so the durable transcript remains replay-valid.
    for (const call of pendingRoundToolCalls) {
      if (answeredRoundToolCallIds.has(call.id)) continue
      const result = await recordToolResult(cancelledToolResult(call), call)
      yield { type: 'tool_end', result }
    }
    pendingRoundToolCalls = []
    // Rejections outside the provider-attempt handler — an abort during
    // retry backoff, a permission broker failure, a subagent join failure —
    // must not skip the turn epilogue. Surface the failure as an explicit
    // final error event so the turn still ends with exactly one turn_done.
    const classified = classifyError(error)
    await dispatchHook(hookRunner, 'on_error', {
      ...(request.agentId ? { agentId: request.agentId } : {}),
      attempt: retryDelays.length + 1,
      error: errorMessage(error),
      kind: classified.kind,
      ...(request.sessionId ? { sessionId: request.sessionId } : {}),
    })
    // An abort that lands here — typically the injected delay rejecting with
    // the signal's reason during retry backoff — is a user cancellation, not a
    // turn failure (bugfix): report `aborted` and skip the synthetic
    // `[Error: ...]` text event, mirroring the in-stream abort branch. The
    // final provider_retry event still carries the abort reason for
    // observability.
    const cancelled = signal?.aborted === true || isAbortLikeError(error)
    yield {
      type: 'provider_retry',
      error: errorMessage(error),
      attempt: retryDelays.length + 1,
      maxAttempts: retryDelays.length + 1,
      delay: 0,
      final: true,
    }
    if (cancelled) {
      stopReason = 'aborted'
    } else {
      yield { type: 'text', text: `[Error: ${errorMessage(error)}]` }
      stopReason = 'turn_failed'
    }
    loopSettled = true
  } finally {
    persistUnfinishedRound?.()
    for (const call of pendingRoundToolCalls) {
      if (answeredRoundToolCallIds.has(call.id)) continue
      answeredRoundToolCallIds.add(call.id)
      appendToolResult(state, cancelledToolResult(call), call, objectiveToolExecutions)
    }
    pendingRoundToolCalls = []
    if (!loopSettled || signal?.aborted) stopReason = 'aborted'
    const lastMessage = state.messages.at(-1)
    if (lastMessage) setTurnOutcome(lastMessage, stopReason, request.turnId)
    state.totalApiCalls += apiCallsCount
    state.usageComplete &&= usageComplete
  }
  await dispatchHook(hookRunner, 'on_turn_end', {
    ...(request.agentId ? { agentId: request.agentId } : {}),
    apiCallsCount,
    model: request.model,
    ...(request.sessionId ? { sessionId: request.sessionId } : {}),
    toolCallsCount,
    turnCount: state.turnCount,
    usageComplete,
  })
  // Codex's proxy echoes `default` even when it served the requested flex or
  // priority tier, so the requested tier wins for pricing whenever the served
  // report is absent or the meaningless default (pi-ai's reconciliation).
  const pricedServiceTier = (turnServiceTier === undefined || turnServiceTier === 'default')
    && (request.serviceTier === 'flex' || request.serviceTier === 'priority')
    ? request.serviceTier
    : turnServiceTier
  yield {
    type: 'turn_done',
    apiCallsCount,
    model: request.model,
    reason: stopReason,
    toolCallsCount,
    usageComplete,
    usage: {
      inputTokens,
      outputTokens,
      ...(cacheReadTokens ? { cacheReadTokens } : {}),
      ...(cacheCreationTokens ? { cacheCreationTokens } : {}),
      ...(usageComplete && reasoningUsageComplete ? { reasoningTokens } : {}),
      ...(pricedServiceTier === undefined ? {} : { serviceTier: pricedServiceTier }),
    },
  }
}

function currentInteractionMode(state: AgentState, initialMode: string | undefined): string {
  const liveMode = state.metadata.interaction_mode
  return typeof liveMode === 'string' && liveMode.trim() ? liveMode : initialMode ?? 'code'
}

type IncrementalTextEvent = Extract<StreamEvent, { readonly type: 'text' | 'thinking' }>

/**
 * Hold only the prefix that could be an exact replay of the latest assistant
 * text attached to a tool round. As soon as it differs, normal streaming
 * resumes. Exact repeats stay suppressed so live output and saved history show
 * the same assistant text once.
 */
class ToolRoundTextDeduper {
  private candidate = ''
  private diverged = false
  private readonly pending: IncrementalTextEvent[] = []
  private suppressedPrefix = 0
  /** Tail of the previous tool-round text, capped to the overlap window. */
  private readonly tail: string
  /** True when the previous text is shorter than the partial-overlap floor. */
  private readonly shortPrevious: boolean

  constructor(private readonly previous: string | undefined) {
    this.tail = previous === undefined ? '' : previous.slice(-MAX_TEXT_OVERLAP_WINDOW)
    this.shortPrevious = previous !== undefined && previous.length < MIN_PARTIAL_TEXT_OVERLAP
  }

  push(event: IncrementalTextEvent): readonly IncrementalTextEvent[] {
    if (this.previous === undefined || this.diverged) {
      return [event]
    }
    // Thinking shares the pending buffer with text so thinking that arrives
    // after held-back text is never emitted before it.
    this.pending.push(event)
    if (event.type === 'text') {
      this.candidate += event.text
    }
    if (this.isPossibleReplay()) {
      return []
    }
    this.diverged = true
    this.suppressedPrefix = this.computeOverlap()
    return stripTextEventPrefix(this.pending.splice(0), this.suppressedPrefix)
  }

  finish(): { readonly events: readonly IncrementalTextEvent[]; readonly suppressedPrefix: number } {
    if (!this.diverged && this.previous !== undefined) {
      this.suppressedPrefix = this.computeOverlap()
    }
    return {
      events: stripTextEventPrefix(this.pending.splice(0), this.suppressedPrefix),
      suppressedPrefix: this.suppressedPrefix,
    }
  }

  /** True while the streamed text can still be an exact replay of an eligible previous-text suffix. */
  private isPossibleReplay(): boolean {
    if (this.candidate.length === 0) {
      return true
    }
    if (this.shortPrevious) {
      // Only the full previous text is eligible below the partial-overlap floor.
      return this.candidate.length <= this.tail.length && this.tail.startsWith(this.candidate)
    }
    // The candidate must be a prefix of some previous-text suffix whose length
    // is at least max(MIN_PARTIAL_TEXT_OVERLAP, candidate.length). In tail
    // coordinates that is an occurrence starting at or before
    // tail.length - max(MIN_PARTIAL_TEXT_OVERLAP, candidate.length).
    const start = this.tail.indexOf(this.candidate)
    return start !== -1
      && start + Math.max(MIN_PARTIAL_TEXT_OVERLAP, this.candidate.length) <= this.tail.length
  }

  /** Longest eligible previous-text suffix that prefixes the streamed candidate. */
  private computeOverlap(): number {
    if (this.candidate.length === 0) {
      return 0
    }
    if (this.shortPrevious) {
      return this.candidate.startsWith(this.tail) ? this.tail.length : 0
    }
    const match = longestPrefixSuffixMatch(this.candidate, this.tail)
    return match >= MIN_PARTIAL_TEXT_OVERLAP ? match : 0
  }
}

const MIN_PARTIAL_TEXT_OVERLAP = 12
/**
 * Upper bound on the cross-round overlap window. The deduper inspects only
 * the tail of the previous tool-round text, so a push is a bounded suffix
 * check and the final longest-suffix-prefix scan is a single KMP failure
 * computation over this window — never per-character overlap entries or
 * variadic Math.max over huge arrays.
 */
const MAX_TEXT_OVERLAP_WINDOW = 16_384

/**
 * Longest prefix of `prefix` that is also a suffix of `text`, computed with a
 * KMP failure function in O(prefix.length + text.length) without per-length
 * slicing.
 */
function longestPrefixSuffixMatch(prefix: string, text: string): number {
  if (prefix.length === 0 || text.length === 0) {
    return 0
  }
  // Only the last prefix.length characters of text can participate in a
  // suffix match, so the scan window stays bounded by the candidate length.
  const window = text.length > prefix.length ? text.slice(-prefix.length) : text
  const combined = `${prefix}\u0000${window}`
  const failure = new Int32Array(combined.length)
  for (let index = 1; index < combined.length; index += 1) {
    let length = failure[index - 1] ?? 0
    while (length > 0 && combined[index] !== combined[length]) {
      length = failure[length - 1] ?? 0
    }
    if (combined[index] === combined[length]) {
      length += 1
    }
    failure[index] = length
  }
  return Math.min(failure[combined.length - 1] ?? 0, prefix.length, window.length)
}

function stripTextEventPrefix(
  events: readonly IncrementalTextEvent[],
  count: number,
): IncrementalTextEvent[] {
  let remaining = count
  const visible: IncrementalTextEvent[] = []
  for (const event of events) {
    if (event.type === 'thinking' || remaining === 0) {
      visible.push(event)
      continue
    }
    if (event.text.length <= remaining) {
      remaining -= event.text.length
      continue
    }
    visible.push({ type: 'text', text: event.text.slice(remaining) })
    remaining = 0
  }
  return visible
}

/**
 * Push drained sub-agent status through the shared injection seam.
 *
 * First consumer of {@link appendInjection}: the visible text is unchanged, but
 * the block is now counted, character-capped and deduplicated against the rest
 * of the turn. A skipped injection reports false, which is the same answer the
 * loop already handles for "nothing to say" — the round finalizes instead of
 * spending another provider call on a reminder the model has already seen.
 */
function appendAgentEventMessage(
  state: AgentState,
  events: readonly string[] | undefined,
): boolean {
  if (!events?.length) return false
  return appendInjection(state.messages, { events, kind: 'agent_events' }).status === 'ready'
}

/** Audit an exhausted denial budget without letting a failing sink break the turn. */
function reportDenialLoop(
  dependencies: TurnDependencies,
  request: TurnRequest,
  budget: DenialBudget,
): void {
  if (dependencies.auditToolLoopBlock === undefined) return
  try {
    dependencies.auditToolLoopBlock({
      ...(request.agentId ? { agentId: request.agentId } : {}),
      count: budget.used,
      pattern: DENIAL_LOOP_PATTERN,
      ...(request.sessionId ? { sessionId: request.sessionId } : {}),
      toolName: budget.lastDenial?.toolName ?? '',
    })
  } catch {
    // An audit sink is observability, never a turn-ending dependency.
  }
}

function reportIdenticalFailedToolLoop(
  dependencies: TurnDependencies,
  request: TurnRequest,
  toolName: string,
  count: number,
): void {
  if (dependencies.auditToolLoopBlock === undefined) return
  try {
    dependencies.auditToolLoopBlock({
      ...(request.agentId ? { agentId: request.agentId } : {}),
      count,
      pattern: IDENTICAL_FAILED_TOOL_LOOP_PATTERN,
      ...(request.sessionId ? { sessionId: request.sessionId } : {}),
      toolName,
    })
  } catch {
    // An audit sink is observability, never a turn-ending dependency.
  }
}

function normalizeIdenticalFailedToolCeiling(value: number | null | undefined): number | undefined {
  if (value === undefined) return DEFAULT_MAX_IDENTICAL_FAILED_TOOL_ROUNDS
  if (value === null || value <= 0) return undefined
  if (!Number.isSafeInteger(value)) {
    throw new RangeError('maxIdenticalFailedToolRounds must be a safe integer')
  }
  return value
}

function configuredMaxTokens(request: TurnRequest): number | undefined {
  return request.maxTokensProvider ? request.maxTokensProvider() : request.maxTokens
}

function completionRequest(
  request: TurnRequest,
  messages: readonly ChatMessage[],
  tools: readonly ToolDefinition[] | undefined,
  maxTokensOverride?: number,
  outputRoom?: number,
) {
  // The override only exists when the caller pinned nothing, so a user-chosen
  // ceiling is never silently widened by truncation recovery.
  const ceiling = configuredMaxTokens(request) ?? maxTokensOverride
  // -1 is an explicit no-user-cap sentinel, not a negative allowance. A known
  // context remainder still bounds the request; otherwise the adapter omits it.
  const maxTokens = ceiling !== undefined && outputRoom !== undefined && outputRoom > 0
    ? ceiling === -1 ? Math.floor(outputRoom) : Math.min(ceiling, Math.floor(outputRoom))
    : ceiling
  return {
    model: request.model,
    // Transcript annotations (xerxes_actor / xerxes_interaction) never reach a provider.
    messages: request.systemPromptRequestOnly && request.systemPrompt
      ? [{ role: 'system' as const, content: request.systemPrompt }, ...withoutXerxesAnnotations(messages)]
      : [...withoutXerxesAnnotations(messages)],
    ...(tools?.length ? { tools } : {}),
    ...(maxTokens !== undefined
      ? { maxTokens }
      : {}),
    ...(request.temperature !== undefined
      ? { temperature: request.temperature }
      : {}),
    ...(request.topK !== undefined ? { topK: request.topK } : {}),
    ...(request.systemSegments?.length ? { systemSegments: request.systemSegments } : {}),
    ...(request.sessionId ? { sessionId: request.sessionId } : {}),
    ...(request.serviceTier !== undefined ? { serviceTier: request.serviceTier } : {}),
    ...(request.querySource ? { querySource: request.querySource } : {}),
    ...(request.topP !== undefined ? { topP: request.topP } : {}),
    // Passthrough, not translation: the resolved per-turn directive travels
    // untouched from the TurnRequest to the CompletionRequest so the owning
    // provider adapter (client.ts addSampling, anthropic.ts) is the single
    // place that maps it onto wire-specific fields.
    ...(request.thinking !== undefined ? { thinking: request.thinking } : {}),
  }
}

/** How long a stopped tool may take to settle on its own before the turn stops waiting. */
const TOOL_ABORT_GRACE_MS = 2_000

/**
 * Stop waiting on an interruptible tool shortly after the turn is aborted. A
 * handler that ignores its signal (a 60s `check_command` wait did) otherwise
 * holds the stop for as long as it takes to return on its own. The grace lets
 * a tool that honours the signal report what it has — a killed command's
 * partial output, or a result that was landing as the stop arrived. Tools
 * declared `interruptBehavior: "block"` receive no signal and are awaited in full.
 */
function untilAborted<Value>(work: Promise<Value>, signal: AbortSignal | undefined): Promise<Value> {
  if (!signal) return work
  return new Promise<Value>((resolve, reject) => {
    let timer: ReturnType<typeof setTimeout> | undefined
    const stop = () => {
      timer = setTimeout(() => {
        work.catch(() => undefined)
        reject(new DOMException('Tool interrupted: the turn was cancelled.', 'AbortError'))
      }, TOOL_ABORT_GRACE_MS)
    }
    const settle = () => {
      signal.removeEventListener('abort', stop)
      if (timer !== undefined) clearTimeout(timer)
    }
    if (signal.aborted) stop()
    else signal.addEventListener('abort', stop, { once: true })
    work.then(
      value => { settle(); resolve(value) },
      error => { settle(); reject(error) },
    )
  })
}

/**
 * Run an injected reducer without letting it replace the failure it was called
 * about: a reducer that throws must still leave the turn reporting the overflow
 * and its remedy, not the reducer's own internal error.
 */
/**
 * Overflow recovery's compaction. A failure does not end the round here — the
 * overflow stop does — but its reason is kept for that stop's text instead of
 * being dropped, so "it stopped" always comes with why compaction did not help.
 */
async function reduceContextSafely(
  reduce: ContextReducer,
  messages: readonly ChatMessage[],
  signal: AbortSignal | undefined,
): Promise<{ readonly messages: ChatMessage[]; readonly failure?: undefined } | { readonly failure: string }> {
  let reduction: ContextReduction
  try {
    reduction = await reduce(messages, signal)
  } catch (error) {
    return { failure: errorMessage(error) }
  }
  if (reduction.tokensFreed <= 0) return { failure: 'it freed no space' }
  return { messages: [...reduction.messages] }
}

function ensureSystemPrompt(
  messages: ChatMessage[],
  systemPrompt: string | undefined,
): void {
  if (!systemPrompt) return
  const index = messages.findIndex((message) => message.role === 'system')
  if (index < 0) {
    messages.unshift({ role: 'system', content: systemPrompt })
    return
  }
  messages[index] = { role: 'system', content: systemPrompt }
}

/** Separate model-visible calls from provider calls outside the configured surface. */
function partitionToolCalls(
  calls: readonly ToolCall[],
  tools: readonly ToolDefinition[] | undefined,
): { readonly exposed: readonly ToolCall[]; readonly unconfigured: readonly ToolCall[] } {
  if (!calls.length) return { exposed: calls, unconfigured: calls }
  const exposedNames = new Set((tools ?? []).map((tool) => tool.function.name))
  const exposed: ToolCall[] = []
  const unconfigured: ToolCall[] = []
  for (const call of calls) {
    if (exposedNames.has(call.function.name)) {
      exposed.push(call)
    } else {
      unconfigured.push(call)
    }
  }
  return { exposed, unconfigured }
}

function hasModelOutput(delta: LlmDelta): boolean {
  return Boolean(delta.content || delta.thinking || delta.toolCalls?.length)
}

/** UTF-8 bytes of deduplicated tool-call payloads in one provider round. */
function toolCallsUtf8Bytes(calls: readonly ToolCall[]): number {
  let bytes = 0
  for (const call of calls) bytes += utf8.encode(call.function.name + JSON.stringify(call.function.arguments)).byteLength
  return bytes
}

function processDelta(
  delta: LlmDelta,
  parser: ThinkingStreamParser,
  textParts: string[],
  thinkingParts: string[],
): IncrementalTextEvent[] {
  const events: IncrementalTextEvent[] = []
  if (delta.thinking) {
    thinkingParts.push(delta.thinking)
    events.push({ type: 'thinking', text: delta.thinking })
  }
  if (delta.content) {
    for (const part of parser.process(delta.content)) {
      if (part.type === 'text') {
        textParts.push(part.text)
        events.push({ type: 'text', text: part.text })
      } else {
        thinkingParts.push(part.text)
        events.push({ type: 'thinking', text: part.text })
      }
    }
  }
  return events
}

function accumulateUsage(
  usage: TokenUsage | undefined,
  state: AgentState,
  receive: (usage: TokenUsage) => void,
): void {
  if (!usage) {
    return
  }
  state.totalInputTokens += usage.inputTokens
  state.totalOutputTokens += usage.outputTokens
  state.totalCacheReadTokens += usage.cacheReadTokens ?? 0
  state.totalCacheCreationTokens += usage.cacheCreationTokens ?? 0
  receive(usage)
}

function mergeUsage(
  existing: TokenUsage | undefined,
  incoming: TokenUsage,
): TokenUsage {
  if (!existing) {
    return incoming
  }
  // Nullish coalescing, not `||`: a legitimate 0 reading (for example a fully
  // cached round) must not be masked by the earlier reading.
  const cacheReadTokens = incoming.cacheReadTokens ?? existing.cacheReadTokens
  const cacheCreationTokens = incoming.cacheCreationTokens ?? existing.cacheCreationTokens
  const reasoningTokens = incoming.reasoningTokens ?? existing.reasoningTokens
  const serviceTier = incoming.serviceTier ?? existing.serviceTier
  return {
    inputTokens: incoming.inputTokens ?? existing.inputTokens,
    outputTokens: incoming.outputTokens ?? existing.outputTokens,
    ...(cacheReadTokens !== undefined ? { cacheReadTokens } : {}),
    ...(cacheCreationTokens !== undefined ? { cacheCreationTokens } : {}),
    ...(reasoningTokens !== undefined ? { reasoningTokens } : {}),
    ...(serviceTier !== undefined ? { serviceTier } : {}),
  }
}

function createPermissionRequest(call: ToolCall): PermissionRequest {
  return {
    requestId: `${call.id}:${crypto.randomUUID()}`,
    toolCall: call,
    inputs: call.function.arguments,
    description: permissionDescription(call),
  }
}

function appendToolResult(
  state: AgentState,
  result: ToolResult,
  call: ToolCall,
  objectiveToolExecutions: ObjectiveToolExecutionEvidence[],
  /**
   * Bounded stand-in for the transcript when the full result is too large to
   * carry in context. The execution records below deliberately keep the whole
   * text: the objective guard reasons over that evidence, and reducing it there
   * would let a verified claim look unverified purely because its output was big.
   */
  providerContent?: string,
): void {
  state.messages.push({
    role: 'tool',
    content: providerContent ?? result.result,
    name: result.name,
    tool_call_id: result.toolCallId,
    // Structured load point for provider-native deferred tool protocols
    // (pi-ai addedToolNames); derived from the same marker the regex scan in
    // revealedToolNames recovers, so compaction stays consistent. Errored
    // searches never serialize `loaded_tool` keys, so no error guard is needed.
    ...(toolSearchLoadedNames(result.result).length
      ? { added_tool_names: toolSearchLoadedNames(result.result) }
      : {}),
  })
  // A fresh screenshot supersedes every earlier one: screenshots are the
  // largest payloads that ever enter the transcript, so only the latest
  // capture stays inline and the rest collapse to compact markers.
  if (isScreenshotToolResult(result.result)) {
    supersedeScreenshotToolResults(state.messages)
  }
  const execution = {
    name: result.name,
    inputs: call.function.arguments,
    result: result.result,
    permitted: result.permitted,
    toolCallId: result.toolCallId,
    durationMs: result.durationMs,
  }
  state.toolExecutions.push(execution)
  objectiveToolExecutions.push(execution)
  // Recomputed per result rather than stored as a list: the goal tools need to
  // know whether this turn has proved anything, and putting the executions
  // themselves on metadata would write every tool result into the session file.
}

function deniedToolResult(call: ToolCall, source: DenialSource, detail?: string): ToolResult {
  return {
    name: call.function.name,
    result: deniedResult(call, source, detail),
    permitted: false,
    toolCallId: call.id,
    durationMs: 0,
  }
}

function cancelledToolResult(call: ToolCall): ToolResult {
  return {
    name: call.function.name,
    result: 'Cancelled before execution.',
    permitted: false,
    toolCallId: call.id,
    durationMs: 0,
  }
}

// Permitted, with the failure prefix every consumer reads: nothing refused the call,
// and a `permitted: false` result is counted as a permission denial (cortex
// agents, the audit log), which an output-limit cut is not.
function truncatedToolResult(call: ToolCall): ToolResult {
  return {
    name: call.function.name,
    result: `Tool execution failed: not run. The output limit cut this ${call.function.name} call off while its arguments were still being written, so they are incomplete. Issue it again; split large content across several smaller calls.`,
    permitted: true,
    toolCallId: call.id,
    durationMs: 0,
  }
}

function failedToolResult(
  call: ToolCall,
  error: unknown,
  durationMs = 0,
): ToolResult {
  return {
    name: call.function.name,
    result: `Tool execution failed: ${errorMessage(error)}`,
    permitted: true,
    toolCallId: call.id,
    durationMs,
  }
}

function unconfiguredToolResult(call: ToolCall): ToolResult {
  return {
    name: call.function.name,
    result: `Tool execution failed: ${call.function.name} was not configured for this turn.`,
    permitted: true,
    toolCallId: call.id,
    durationMs: 0,
  }
}

/**
 * Recognize cancellation-shaped rejections by name: a DOMException AbortError
 * from an aborted fetch/stream, and InterruptToken's InterruptRequestedError.
 * Used only where the caller's signal may not have flipped yet (or IS the
 * rejection reason), so genuine provider failures never match.
 */
function isAbortLikeError(error: unknown): boolean {
  if (!(error instanceof Error)) return false
  return error.name === 'AbortError'
    || error.name === 'InterruptedError'
    || error.name === 'InterruptRequestedError'
}

/**
 * Poll the latest provider settings for a credential other than the one that
 * just ran out, for up to `waitMs`. Returns a client that would send the new
 * credential, or undefined when nothing changed (or the turn was cancelled).
 */
async function awaitCredentialSwitch(
  failed: string,
  refreshLlm: () => LlmClient | undefined,
  waitMs: number,
  delay: (milliseconds: number, signal?: AbortSignal) => Promise<void>,
  signal?: AbortSignal,
): Promise<LlmClient | undefined> {
  const deadline = Date.now() + waitMs
  for (;;) {
    if (signal?.aborted) return undefined
    let candidate: LlmClient | undefined
    try { candidate = refreshLlm() } catch { candidate = undefined }
    const identity = await candidate?.authFingerprint?.(signal).catch(() => undefined)
    if (candidate && identity && identity !== failed) return candidate
    await candidate?.close?.()
    if (Date.now() >= deadline) return undefined
    try { await delay(Math.min(500, Math.max(0, deadline - Date.now())), signal) } catch { return undefined }
  }
}

function defaultDelay(
  milliseconds: number,
  signal?: AbortSignal,
): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason)
      return
    }
    const onAbort = () => {
      clearTimeout(timer)
      reject(signal?.reason)
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort)
      resolve()
    }, milliseconds)
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

const REJECTED_REQUEST_USAGE = { inputTokens: 0, outputTokens: 0 } as const

/**
 * An HTTP error response received before any stream output: the provider
 * refused the request (rate limit, overload, 5xx, auth) and generated nothing.
 * A dropped stream, a timeout or an abort may still have been billed, so those
 * stay unknown spend.
 */
function providerRejectedRequest(error: unknown): boolean {
  if (!(error instanceof Error)) return false
  const record = error as unknown as Record<string, unknown>
  const details = record.details && typeof record.details === 'object' ? record.details as Record<string, unknown> : undefined
  const status = details?.status ?? record.status ?? record.statusCode
  return typeof status === 'number' && Number.isInteger(status) && status >= 400 && status <= 599
}

/** Raised when a provider stream yields no chunk inside the inactivity budget. */
export class StreamInactivityError extends Error {
  readonly timeoutMs: number

  constructor(timeoutMs: number) {
    super(`Provider stream stalled: no chunk received within ${timeoutMs}ms (stream inactivity timeout)`)
    this.name = 'StreamInactivityError'
    this.timeoutMs = timeoutMs
  }
}

interface AttemptSignal {
  readonly controller: AbortController
  readonly release: () => void
}

/** Chain a per-attempt controller to the caller's signal so the watchdog can cancel one attempt only. */
function linkAttemptSignal(signal: AbortSignal | undefined): AttemptSignal {
  const controller = new AbortController()
  if (signal === undefined) {
    return { controller, release: () => undefined }
  }
  if (signal.aborted) {
    controller.abort(signal.reason)
    return { controller, release: () => undefined }
  }
  const forward = () => controller.abort(signal.reason)
  signal.addEventListener('abort', forward, { once: true })
  return { controller, release: () => signal.removeEventListener('abort', forward) }
}

/**
 * Wrap provider iteration with an inactivity watchdog. The timer only exists
 * while waiting for the next chunk, so it cannot fire during tool execution,
 * and it is cleared on completion, error, and consumer-close paths.
 * Disabling the timer does not disable cancellation of an unresponsive stream.
 * The first chunk gets `firstTimeoutMs`, which covers reading a long prompt.
 */
async function* watchProviderStream(
  stream: AsyncIterable<LlmDelta>,
  timeoutMs: number,
  attempt: AttemptSignal,
  firstTimeoutMs: number = timeoutMs,
): AsyncGenerator<LlmDelta> {
  const iterator = stream[Symbol.asyncIterator]()
  const startedAt = performance.now()
  let firstChunk = true
  let awaitingFirstOutput = true
  try {
    while (true) {
      const budgetMs = firstChunk
        ? firstTimeoutMs
        : awaitingFirstOutput && Number.isFinite(firstTimeoutMs) && firstTimeoutMs > 0
          ? Math.max(timeoutMs, Math.ceil(firstTimeoutMs - Math.max(0, performance.now() - startedAt)))
          : awaitingFirstOutput
            ? firstTimeoutMs
            : timeoutMs
      const result = await nextDeltaWithTimeout(iterator, budgetMs, attempt)
      firstChunk = false
      if (result.done) {
        return
      }
      if (awaitingFirstOutput && (hasModelOutput(result.value) || Boolean(result.value.finishReason))) {
        awaitingFirstOutput = false
      }
      yield result.value
    }
  } finally {
    // Best-effort release of the abandoned provider stream. A stalled provider
    // may never settle its pending read, so cleanup must not block retry.
    void iterator.return?.()?.catch(() => undefined)
  }
}

async function nextDeltaWithTimeout(
  iterator: AsyncIterator<LlmDelta>,
  timeoutMs: number,
  attempt: AttemptSignal,
): Promise<IteratorResult<LlmDelta>> {
  const signal = attempt.controller.signal
  let timer: ReturnType<typeof setTimeout> | undefined
  let onAbort: (() => void) | undefined
  const pending = iterator.next()
  try {
    return await Promise.race([
      pending,
      new Promise<never>((_, reject) => {
        if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) return
        timer = setTimeout(() => {
          const error = new StreamInactivityError(timeoutMs)
          attempt.controller.abort(error)
          reject(error)
        }, timeoutMs)
      }),
      new Promise<never>((_, reject) => {
        if (signal.aborted) {
          reject(signal.reason)
          return
        }
        onAbort = () => reject(signal.reason)
        signal.addEventListener('abort', onAbort, { once: true })
      }),
    ])
  } finally {
    if (timer !== undefined) {
      clearTimeout(timer)
    }
    if (onAbort !== undefined) {
      signal.removeEventListener('abort', onAbort)
    }
    // A timed-out or aborted attempt abandons the pending provider read; keep
    // its late rejection from surfacing as an unhandled rejection.
    void pending.catch(() => undefined)
  }
}

/**
 * Dispatch one plugin hook point without letting plugin code break the turn.
 * HookRunner.run resolves with every hook result (sync and async); a
 * runner-level rejection is tolerated the way per-callback failures are
 * isolated inside the runner.
 */
async function dispatchHook(
  hookRunner: HookRunner | undefined,
  point: HookPoint,
  payload: Record<string, unknown>,
): Promise<unknown> {
  if (hookRunner === undefined) {
    return undefined
  }
  try {
    return await hookRunner.run(point, payload)
  } catch {
    return undefined
  }
}

/** Latest non-empty hook return wins, matching sequential mutation application. */
function hookMutation(result: unknown, current: unknown): unknown {
  if (Array.isArray(result)) {
    for (let index = result.length - 1; index >= 0; index -= 1) {
      if (result[index] !== undefined && result[index] !== null) {
        return result[index]
      }
    }
    return current
  }
  return result ?? current
}

/** Apply a before_tool_call argument mutation only when it is a real JSON object. */
function applyToolArgumentsMutation(call: ToolCall, mutated: unknown): ToolCall {
  if (!isJsonObject(mutated) || mutated === call.function.arguments) {
    return call
  }
  return { ...call, function: { ...call.function, arguments: mutated } }
}

/** Fail-closed capability lookup: no accessor means sequential, interruptible execution. */
function capabilitiesFor(
  dependencies: TurnDependencies,
  request: TurnRequest,
  call: ToolCall,
): { readonly concurrencySafe: boolean; readonly interruptBehavior: 'block' | 'cancel' } {
  return dependencies.capabilities?.(call.function.name, request.agentId, call.function.arguments)
    ?? { concurrencySafe: false, interruptBehavior: 'cancel' }
}

/**
 * The permission gate's ports for one call: the data boundary whenever the host
 * supplied one, and the run's safety floor in `auto` mode only.
 */
function permissionGateOptions(dependencies: TurnDependencies, mode: PermissionMode): PermissionGateOptions | undefined {
  const runSafety = mode === 'auto' ? dependencies.runSafety : undefined
  if (dependencies.dataBoundary === undefined && runSafety === undefined) return undefined
  return {
    ...(dependencies.dataBoundary === undefined ? {} : { boundary: dependencies.dataBoundary }),
    ...(runSafety === undefined ? {} : { runSafety }),
  }
}
