// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isUserQuestionTool } from '../tools/askUserPolicy.js'
import { retryReason, type RetryCause } from '../client/retryProgress.js'
import { StreamTruncatedError } from '../core/errors.js'
import { chargeModelCall, ModelCallBudgetError, ModelTokenBudgetError, ModelUsageCheckpointError } from '../llms/callBudget.js'
import { imageBudget, isScreenshotToolResult, screenshotParts, supersedeScreenshotToolResults } from '../context/screenshotSuperseder.js'
import { errorMessage, revealedToolNames, toolSearchLoadedNames, type ToolExecutor, type ToolExecutionContext } from '../executors/toolRegistry.js'
import { providerErrorText } from './providerErrorText.js'
import type { ToolLoopBlockAuditInput } from '../audit/emitter.js'
import { createHookEffects, resolveToolPermission, type HookPoint, type HookRunner } from '../extensions/hooks.js'
import type { LlmClient, LlmDelta, QuerySource, ThinkingRequest, TokenUsage } from '../llms/client.js'
import { modelCard, type ReplyBudget } from '../llms/modelCards.js'
import { DENIAL_LOOP_PATTERN, DenialBudget, denialBudgetStopText } from '../runtime/denialBudget.js'
import { renderContextOverflowStopGuard, renderIntervention, renderOutputLimitResumeDirective } from '../runtime/interventions.js'
import { classifyError, ErrorKind, isRecoverableNetworkError, isSilentContextOverflow } from '../runtime/errorClassifier.js'
import { defaultMaxNetworkRetries } from '../llms/providerRegistry.js'
import { isEngineFailure, type RecoverEngine } from '../local/engineRecovery.js'
import { localOnlyActive } from '../runtime/localOnly.js'
import { existsSync } from 'node:fs'
import { inspectObjectiveResponse, isShellExecutorTool, normalizeInteractionMode, objectiveGuardRetryLimit, toolExecutionOutcome, unverifiedCodeEdits, type UnverifiedEditOptions, type ObjectiveToolExecutionEvidence } from '../runtime/objectiveGuard.js'
import { inspectStop } from '../runtime/stopRecovery.js'
import { getGoal } from '../runtime/goalDomain.js'
import { parseTodoList } from '../runtime/todoSnapshot.js'
import type { RunSafetyPort } from '../runtime/runSafety.js'
import type { WorkflowEvidence } from '../runtime/workflowLearning.js'
import type { AutoReviewer } from '../security/autoReview.js'
import { withoutXerxesAnnotations, type ThinkingBlock, type ChatMessage, type MessageContent, type HarnessOrigin, type UserMessage, type XerxesActor } from '../types/messages.js'
import { setTurnOutcome } from '../types/turnOutcome.js'
import { isJsonObject, type ToolCall, type ToolDefinition } from '../types/toolCalls.js'
import { appendInjection } from './attachments.js'
import { steerMessage, steerText, type SteerInput } from './steer.js'
import { repairToolCall } from './toolCallRepair.js'
import { NO_PROGRESS_LOOP_PATTERN, NoProgressGuard, noProgressNudge, noProgressStopText } from './noProgress.js'
import { projectToolSearchHistory } from './toolSearchHistory.js'
import { settleToolSearch, type ToolSearchScope } from './toolSearchResult.js'
export type { SteerInput } from './steer.js'
import type { AgentState, PermissionRequest, StreamEvent, ToolResult, TurnStopReason } from './events.js'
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

export const DEFAULT_MAX_TOOL_TURNS = Number.POSITIVE_INFINITY
export const DEFAULT_RETRY_DELAYS = [10_000, 10_000, 10_000, 10_000] as const
export const DEFAULT_STREAM_INACTIVITY_TIMEOUT_MS = 120_000
export const FIRST_CHUNK_MS_PER_PROMPT_TOKEN = 50
export const MAX_FIRST_CHUNK_TIMEOUT_MS = 30 * 60_000
export const MAX_SUGGESTED_RETRY_DELAY_MS = 60_000
export const MAX_UNCONFIGURED_ONLY_ROUNDS = 3
export const IDENTICAL_FAILED_TOOL_NUDGE_THRESHOLD = 2
export const DEFAULT_MAX_IDENTICAL_FAILED_TOOL_ROUNDS = 4
export const IDENTICAL_FAILED_TOOL_LOOP_PATTERN = 'identical_failed_tool_loop'
export const MAX_EMPTY_REPLY_NUDGES = 2
export const EMPTY_REPLY_NUDGE =
  '[harness] Your last reply had no visible text and no tool call the harness could '
  + 'read, so nothing was run and nothing was answered. Continue the task: call the next tool in the exact tool-call '
  + 'form your instructions give, or, if the work is done, write your final answer as plain text.'
export const MAX_TODO_COMPLETION_NUDGES = 1
export const MAX_REPLY_BUDGET_STOPS = 2
export const REPLY_BUDGET_CHARS_PER_TOKEN = 4
export const OUTPUT_LIMIT_RETRY_MAX_TOKENS = 64_000
export const MAX_OUTPUT_LIMIT_ESCALATIONS = 3
export const OUTPUT_LIMIT_RESUME_REMINDER = renderOutputLimitResumeDirective()
export const CONTEXT_OVERFLOW_STOP_TEXT = renderContextOverflowStopGuard()
export const MAX_CONCURRENT_TOOL_CALLS = 8
/** With `toolBudgetWrapUp`, warn once this share of a finite tool-round budget is used. */
export const TOOL_BUDGET_WARNING_FRACTION = 0.8
/** Budgets smaller than this get no early warning, only the final tool-free summary round. */
export const MIN_TOOL_BUDGET_FOR_WARNING = 5
const MAX_TOOL_NAME_SUGGESTIONS = 3
export const SILENT_OVERFLOW_DISCARD_NOTICE =
  '\n[harness] The previous partial reply was discarded: the prompt exceeded the context window, so the conversation was compacted and the reply is being regenerated.\n'

const MIN_THROUGHPUT_SAMPLE_MS = 100
const MAX_THROUGHPUT_TOKENS_PER_SECOND = 100_000
const MIN_STREAMED_BYTES_PER_TOKEN = 2
const THROUGHPUT_TOKEN_SLACK = 16
const ROUGH_CHARS_PER_IMAGE = 6_400
const TOOL_ABORT_GRACE_MS = 2_000
const MIN_PARTIAL_TEXT_OVERLAP = 12
const MAX_TEXT_OVERLAP_WINDOW = 16_384
const STRUCTURED_COMMAND_TOOLS = new Set(['exec_command', 'check_command'])
const REJECTED_REQUEST_USAGE = { inputTokens: 0, outputTokens: 0 } as const

const roughMessageCache = new WeakMap<ChatMessage, { content: MessageContent; chars: number }>()
const roughToolsCache = new WeakMap<readonly unknown[], { len: number; chars: number }>()

/** Wait allowed for a provider stream's first chunk, scaled by estimated prompt size. */
export function firstChunkTimeoutMs(inactivityTimeoutMs: number, promptTokens: number): number {
  if (!Number.isFinite(inactivityTimeoutMs) || inactivityTimeoutMs <= 0) return inactivityTimeoutMs
  const forPrompt = Number.isFinite(promptTokens) && promptTokens > 0 ? promptTokens * FIRST_CHUNK_MS_PER_PROMPT_TOKEN : 0
  return Math.max(inactivityTimeoutMs, Math.min(MAX_FIRST_CHUNK_TIMEOUT_MS, forPrompt))
}

export function identicalFailedToolNudge(toolName: string, streak: number): string {
  return `[harness] You repeated the exact same failing call to ${toolName} ${streak} times in a row with identical `
    + 'arguments and received an execution failure each time. Do not issue those exact arguments again: inspect the '
    + 'current state with another tool, adjust the parameters, or report the concrete blocker.'
}

export function identicalFailedToolStopText(toolName: string, streak: number): string {
  return `\n[Stopped: the model repeated the identical failing ${toolName} call ${streak} consecutive rounds without `
    + 'changing arguments or recovering; ending the turn instead of looping on the same error.]'
}

export function todoCompletionNudge(inProgress: readonly string[]): string {
  const list = inProgress.slice(0, 3).map(step => `"${step}"`).join(', ')
  return `[harness] Your TodoWriteTool checklist still has an in_progress step (${list}). `
    + 'If that work is finished, call TodoWriteTool now to mark every finished step as completed before writing a brief final confirmation; '
    + 'if you are blocked or waiting on the user, explain the blocker briefly without repeating completed work.'
}

export function toolBudgetWarning(remaining: number, total: number): string {
  return `[harness] Tool-round budget: ${remaining} of ${total} tool rounds left in this turn. Prioritize finishing and verifying `
    + 'the most important remaining change. When the budget runs out, tools are disabled and you get one final reply to summarize.'
}

const MAX_VERIFY_NUDGE_PATHS = 8

export function verifyOnStopNudge(paths: readonly string[]): string {
  const shown = paths.slice(0, MAX_VERIFY_NUDGE_PATHS).join(', ')
  const more = paths.length > MAX_VERIFY_NUDGE_PATHS ? ` and ${paths.length - MAX_VERIFY_NUDGE_PATHS} more` : ''
  return `[harness] You changed code this turn (${shown}${more}) but no test, build, typecheck or lint command ran after the last edit. `
    + 'Before finishing, run the narrowest relevant check for those files and report its result, or say plainly why it cannot be run.'
}

export function toolBudgetExhaustedReminder(total: number): string {
  return `[harness] The tool-round budget for this turn (${total} rounds) is used up and tools are now disabled. Write your final reply: `
    + 'what is done and verified, what is unfinished, and the exact next steps to complete it. Do not call tools.'
}

export function truncatedToolCallResult(name: string): string {
  return `Tool execution failed: not run. The ${name} call's arguments were cut off by the output limit while still being written, `
    + 'so they are incomplete; re-issue the call (split large writes across several smaller calls).'
}

/** Result for a call naming a tool this round does not expose, with nearby names and a ToolSearchTool hint. */
export function unconfiguredToolResult(name: string, visible: readonly string[]): string {
  const base = `Tool execution failed: ${name} was not configured for this turn.`
  const suggestions = closestToolNames(name, visible.filter(n => n !== name))
  const hints: string[] = []
  if (suggestions.length) hints.push(`Did you mean ${suggestions.map(s => `"${s}"`).join(' or ')}?`)
  if (visible.includes('ToolSearchTool')) hints.push('If the tool you need is not in your tool list, call ToolSearchTool to find and load it.')
  return hints.length ? `${base} ${hints.join(' ')}` : base
}

/** Providers normalize to 'length'; accept the raw Anthropic spelling too so a cut-off call is never run. */
function isOutputLimitFinish(reason: string | undefined): boolean {
  return reason === 'length' || reason === 'max_tokens'
}

function retryBackoff(attempt: number): number {
  return Math.min(30_000, 1_000 * 2 ** Math.min(attempt, 5))
}

function retryCause(kind: ErrorKind, network: boolean): RetryCause {
  if (kind === ErrorKind.TIMEOUT) return 'timeout'
  if (kind === ErrorKind.RATE_LIMIT) return 'rate_limit'
  if (network) return 'connection'
  return kind === ErrorKind.PROVIDER_DOWN ? 'unavailable' : 'interrupted'
}

const NORMAL_FINISH = new Set(['stop', 'end', 'end_turn', 'tool_calls', 'function_call', 'tool_use'])
const FILTERED_FINISH = new Set(['content_filter', 'content_filtered', 'refusal', 'sensitive', 'safety', 'guardrail_intervened'])

function closestToolNames(requested: string, candidates: readonly string[]): string[] {
  const norm = (s: string): string => s.replace(/[_\-\s]+/g, '').toLowerCase().replace(/tool$/, '')
  const key = norm(requested)
  if (!key) return []
  const scored: { readonly name: string; readonly score: number }[] = []
  for (const name of candidates) {
    const ck = norm(name)
    if (!ck) continue
    let score: number
    if (ck === key) score = 0
    else if (key.length >= 4 && ck.length >= 4 && (ck.includes(key) || key.includes(ck))) score = 1
    else {
      const limit = Math.max(2, Math.floor(Math.min(key.length, ck.length) / 3))
      if (Math.abs(ck.length - key.length) > limit) continue
      const distance = editDistance(key, ck)
      if (distance > limit) continue
      score = 1 + distance
    }
    scored.push({ name, score })
  }
  return scored.sort((a, b) => a.score - b.score || a.name.localeCompare(b.name)).slice(0, MAX_TOOL_NAME_SUGGESTIONS).map(s => s.name)
}

function editDistance(left: string, right: string): number {
  let prev = Array.from({ length: right.length + 1 }, (_, i) => i)
  for (let i = 1; i <= left.length; i += 1) {
    const cur = [i]
    for (let j = 1; j <= right.length; j += 1) {
      cur.push(Math.min(prev[j]! + 1, cur[j - 1]! + 1, prev[j - 1]! + (left[i - 1] === right[j - 1] ? 0 : 1)))
    }
    prev = cur
  }
  return prev[right.length]!
}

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

function isStructuredToolFailure(name: string, output: string): boolean {
  if (!STRUCTURED_COMMAND_TOOLS.has(name)) return false
  const trimmed = output.trim()
  if (!trimmed.startsWith('{') || (!trimmed.includes('"exitCode"') && !trimmed.includes('"timedOut"'))) return false
  try {
    const parsed = JSON.parse(trimmed) as Record<string, unknown>
    return parsed.timedOut === true || (typeof parsed.exitCode === 'number' && parsed.exitCode !== 0)
  } catch {
    return false
  }
}

function formatDuration(seconds: number): string {
  if (seconds < 90) return `${Math.round(seconds)} s`
  const minutes = seconds / 60
  return `${Number.isInteger(minutes) ? minutes : minutes.toFixed(1)} min`
}

/** Raised when a reply reasons past its budget without a tool call or answer text. */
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

export function replyBudgetNudge(stopped: ReplyBudgetError): string {
  return `[harness] Your last reply was stopped after about ${stopped.reasoningTokens.toLocaleString('en-US')} tokens `
    + `(${formatDuration(stopped.seconds)}) of reasoning without a tool call or any answer text, and that reasoning was `
    + 'not kept. Continue the task in short steps: make the next tool call now, or write your answer. Work that needs '
    + 'long calculation or checking belongs in a tool call, not in your reasoning.'
}

export function replyBudgetStopText(stopped: ReplyBudgetError): string {
  return `[Stopped: ${stopped.message} ${MAX_REPLY_BUDGET_STOPS} earlier replies this turn were stopped for the same `
    + 'reason. Send a follow-up to continue, or change runtime.reply_budget.]'
}

function replyBudgetExceeded(budget: ReplyBudget, reasoningChars: number, elapsedMs: number): ReplyBudgetError | undefined {
  const tokens = Math.round(reasoningChars / REPLY_BUDGET_CHARS_PER_TOKEN)
  const seconds = elapsedMs / 1_000
  if (tokens > budget.maxReasoningTokens) return new ReplyBudgetError('tokens', tokens, seconds, budget)
  if (seconds > budget.maxSeconds) return new ReplyBudgetError('time', tokens, seconds, budget)
  return undefined
}

function roundSignatureOf(calls: readonly ToolCall[]): string {
  return calls.map(c => `${c.function.name}:${canonicalizeToolCallArguments(c.function.arguments)}`).join('\u0000')
}

type ToolDecision =
  | { readonly call: ToolCall; readonly kind: 'deferred' }
  | { readonly call: ToolCall; readonly effectiveCall: ToolCall; readonly kind: 'allowed' }
  | { readonly call: ToolCall; readonly kind: 'cancelled' }
  | { readonly call: ToolCall; readonly kind: 'truncated' }
  | { readonly call: ToolCall; readonly kind: 'bad_arguments'; readonly error: string }
  | {
      readonly call: ToolCall
      readonly detail?: string
      readonly kind: 'denied'
      readonly reason: 'permission_rejected' | 'policy_denied'
      readonly hook?: boolean
      readonly reviewer?: boolean
    }

/** Partition decisions into maximal runs of consecutive concurrency-safe calls (capped at maxConcurrent). */
export function groupToolDecisions<T extends { readonly call: ToolCall; readonly kind: string }>(
  decisions: readonly T[],
  capabilitiesOf: (call: ToolCall) => { readonly concurrencySafe: boolean },
  maxConcurrent: number = MAX_CONCURRENT_TOOL_CALLS,
): T[][] {
  const groups: T[][] = []
  let run: T[] = []
  const flush = (): void => { if (run.length) { groups.push(run); run = [] } }
  for (const decision of decisions) {
    if (decision.kind !== 'allowed' || !capabilitiesOf(decision.call).concurrencySafe) {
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

export interface ContextReduction {
  readonly messages: readonly ChatMessage[]
  readonly tokensFreed: number
  readonly nothingToCompact?: boolean
  readonly tokensBefore?: number
  readonly tokensAfter?: number
}

export type ContextReducer = (
  messages: readonly ChatMessage[],
  signal: AbortSignal | undefined,
  // Use the actual client, including any accepted credential switch, not a new session lookup.
  llm: LlmClient,
) => Promise<ContextReduction>

/** Rough size of a request in tokens (chars / 4) with WeakMap caching over messages and tools. */
export function roughPromptTokens(
  messages: readonly ChatMessage[],
  tools: readonly unknown[] | undefined,
  requestOnlySystemPrompt?: string,
): number {
  let chars = requestOnlySystemPrompt ? requestOnlySystemPrompt.length : 0
  for (const message of messages) chars += roughMessageChars(message)
  if (tools?.length) {
    const cached = roughToolsCache.get(tools)
    if (cached && cached.len === tools.length) {
      chars += cached.chars
    } else {
      const toolChars = JSON.stringify(tools).length
      roughToolsCache.set(tools, { len: tools.length, chars: toolChars })
      chars += toolChars
    }
  }
  return Math.ceil(chars / 4)
}

function roughMessageChars(message: ChatMessage): number {
  const cached = roughMessageCache.get(message)
  if (cached && cached.content === message.content) return cached.chars
  let chars: number
  if (message.role === 'tool' && isScreenshotToolResult(message.content)) {
    const shot = screenshotParts(message.content)
    chars = shot ? shot.text.length + shot.images.length * ROUGH_CHARS_PER_IMAGE : JSON.stringify(message).length
  } else if (Array.isArray(message.content)) {
    chars = 32
    for (const part of message.content) chars += part.type === 'text' ? part.text.length : ROUGH_CHARS_PER_IMAGE
  } else {
    chars = JSON.stringify(message).length
  }
  roughMessageCache.set(message, { content: message.content, chars })
  return chars
}

export function isEffectivelyEmpty(content: string): boolean {
  return content.trim().length === 0
}

export function emptyToolResult(name: string): string {
  return `[${name} produced no output.]`
}

/** Neutralize system reminders and substitute non-empty placeholder for blank tool outputs. */
export function normalizeToolOutput(name: string, output: string): string {
  const neutralized = neutralizeSystemReminders(output)
  return isEffectivelyEmpty(neutralized) ? emptyToolResult(name) : neutralized
}

/** A hook that never lets the turn end is ignored after this many rounds. */
const MAX_STOP_HOOK_ROUNDS = 8

function hookFeedbackMessage(source: string, feedback: readonly string[]): UserMessage {
  return { role: 'user', content: `<hook-feedback source="${source}">\nFrom hooks the user has set up. Treat it like feedback from the user.\n\n${feedback.join('\n\n')}\n</hook-feedback>`, origin: 'harness' }
}

export interface TurnRequest {
  /** The turn belongs to an agent that another agent started. Hooks are told. */
  readonly subagent?: boolean
  readonly turnId?: string
  readonly agentId?: string
  readonly interactionMode?: string
  readonly maxConsecutiveDenials?: number
  readonly maxIdenticalFailedToolRounds?: number | null
  readonly maxToolTurns?: number
  /**
   * Opt-in for a finite `maxToolTurns`: warn the model in-band near the end of the budget, then grant
   * one tool-free round for a summary. The turn still ends with reason `tool_budget_exhausted`.
   */
  readonly toolBudgetWrapUp?: boolean
  /**
   * Opt-in verify-on-stop: when the model tries to end the turn after a successful code edit with no
   * test/build/typecheck/lint command run since, inject one in-band nudge asking it to verify.
   * In code mode the same opportunity can recover a premature stop or unsupported success claim.
   */
  readonly verifyOnStop?: boolean
  readonly maxModelTurns?: number
  readonly maxTokens?: number
  readonly maxTokensProvider?: () => number | undefined
  readonly model: string
  readonly objectiveGuardMaxRetries?: number
  readonly permissionMode?: PermissionMode
  readonly permissionModeProvider?: () => PermissionMode
  readonly blockPlanDelegation?: (toolName: string) => boolean
  readonly planAcceptAll?: () => boolean
  readonly querySource?: QuerySource
  readonly sessionId?: string
  readonly serviceTier?: string
  readonly state: AgentState
  readonly systemPrompt?: string
  readonly systemPromptRequestOnly?: boolean
  readonly systemSegments?: readonly SystemPromptSegment[]
  readonly temperature?: number
  readonly replyBudget?: ReplyBudget | null
  readonly thinking?: ThinkingRequest
  readonly topK?: number
  readonly topP?: number
  readonly minP?: number
  readonly tools?: readonly ToolDefinition[]
  readonly userMessage: MessageContent
  readonly userDisplayText?: string
  readonly userOrigin?: HarnessOrigin
  readonly userActor?: XerxesActor
}

/** Host-only, revocable data. Never copy into TurnRequest, state or hook payloads. */
export interface PrivateTurnContext {
  /** Placed on the conversation's first human message, so it stays in the provider's cached prefix between turns. */
  readonly standing: string
  /** Placed on this turn's message. May differ every turn. */
  readonly related?: string
  readonly valid: () => Promise<boolean>
  readonly onResponse: () => void
}

export interface TurnDependencies {
  readonly workflowEvidence?: WorkflowEvidence
  readonly privateContext?: PrivateTurnContext
  readonly auditToolLoopBlock?: (input: ToolLoopBlockAuditInput) => void
  readonly awaitAgentEvents?: (signal?: AbortSignal) => Promise<readonly string[]>
  readonly acknowledgeAgentEvents?: () => void
  readonly delay?: (milliseconds: number, signal?: AbortSignal) => Promise<void>
  readonly drainAgentEvents?: () => readonly string[]
  readonly drainSteer?: (boundary?: 'start' | 'final') => readonly SteerInput[]
  readonly steerWake?: () => AbortSignal
  readonly hookRunner?: HookRunner
  readonly llm: LlmClient
  readonly refreshLlm?: () => LlmClient | undefined
  readonly recoverEngine?: RecoverEngine
  readonly refreshTools?: (current: readonly ToolDefinition[] | undefined) => readonly ToolDefinition[] | undefined
  readonly onRoundTools?: (visible: readonly ToolDefinition[] | undefined) => void
  readonly toolSearchScope?: () => ToolSearchScope
  readonly credentialSwitchWaitMs?: number
  readonly now?: () => number
  readonly onUnconfiguredToolCalls?: (calls: readonly ToolCall[]) => 'continue' | 'stop'
  readonly capabilities?: (
    toolName: string,
    agentId?: string,
    args?: Readonly<Record<string, unknown>>,
  ) => { readonly concurrencySafe: boolean; readonly interruptBehavior: 'block' | 'cancel' }
  readonly permissionBroker?: PermissionBroker
  readonly persistToolResult?: (toolName: string, content: string) => string
  readonly policy?: ToolPolicy
  readonly dataBoundary?: {
    toolDisposition(call: Pick<ToolCall, 'function'>, agentId?: string): PermissionDisposition | undefined
    reason?(call: Pick<ToolCall, 'function'>, agentId?: string): string | undefined
  }
  readonly runSafety?: RunSafetyPort
  readonly autoReviewer?: AutoReviewer
  readonly reduceContext?: ContextReducer
  /** Model context window in tokens. Enables silent-overflow detection (measured input above the window) when set. */
  readonly contextWindow?: number
  /** Projects the next prompt for roundOutputRoom even when proactive reduction is suppressed. */
  readonly contextCompactionDue?: (messages: readonly ChatMessage[], observedPromptTokens?: number) => boolean
  readonly roundOutputRoom?: () => number | undefined
  readonly retryDelays?: readonly number[]
  /** Opt in only for attended native chat. Retrying never re-enters tool execution. */
  readonly persistentRetries?: boolean
  readonly maxNetworkRetries?: number
  readonly maxSuggestedRetryDelayMs?: number
  readonly streamInactivityTimeoutMs?: number
  readonly thinkingParserFactory?: () => ThinkingStreamParser
  readonly toolExecutor?: ToolExecutor
}

/** Drive a complete agent turn yielding serializable StreamEvents. */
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
  const persistent = dependencies.persistentRetries === true
  const wait = dependencies.delay ?? defaultDelay
  // Steering wakes the current request, not the turn. Only Stop aborts the turn.
  const waitForRetry = async (ms: number): Promise<boolean> => {
    const wake = persistent ? dependencies.steerWake?.() : undefined
    try { await wait(ms, wake && signal ? AbortSignal.any([signal, wake]) : wake ?? signal) }
    catch (error) { if (!wake?.aborted || signal?.aborted) throw error }
    return wake?.aborted === true
  }
  const maxNetworkRetries = dependencies.maxNetworkRetries ?? (persistent ? Infinity : defaultMaxNetworkRetries())
  const maxSuggestedRetryDelayMs = dependencies.maxSuggestedRetryDelayMs ?? MAX_SUGGESTED_RETRY_DELAY_MS
  const streamInactivityTimeoutMs = dependencies.streamInactivityTimeoutMs ?? DEFAULT_STREAM_INACTIVITY_TIMEOUT_MS
  const now = dependencies.now ?? (() => performance.now())
  const hookRunner = dependencies.hookRunner
  const denialBudget = new DenialBudget(request.maxConsecutiveDenials)
  const maxIdenticalFailedToolRounds = normalizeIdenticalFailedToolCeiling(request.maxIdenticalFailedToolRounds)
  const scopeIds = {
    ...(request.agentId ? { agentId: request.agentId } : {}),
    ...(request.sessionId ? { sessionId: request.sessionId } : {}),
  }
  const toolContext: ToolExecutionContext = { ...scopeIds, metadata: state.metadata }
  if (!request.systemPromptRequestOnly) ensureSystemPrompt(state.messages, request.systemPrompt)
  const turnUser: UserMessage = {
    role: 'user',
    content: request.userMessage,
    ...(request.userDisplayText === undefined ? {} : { displayText: request.userDisplayText }),
    ...(request.userOrigin === undefined ? {} : { origin: request.userOrigin }),
    ...(request.userActor === undefined ? {} : { xerxes_actor: request.userActor }),
  }
  state.messages.push(turnUser)
  state.metadata.model = request.model
  state.turnCount += 1
  const hookScope = () => ({ ...scopeIds, permissionMode: request.permissionModeProvider?.() ?? permissionMode, ...(request.subagent ? { subagent: true } : {}) })
  const promptEffects = createHookEffects()
  if (hookRunner && request.sessionId && !request.subagent) promptEffects.context.push(...(await hookRunner.takeSessionStart(request.sessionId))?.context ?? [])
  await dispatchHook(hookRunner, 'on_turn_start', {
    ...hookScope(),
    model: request.model,
    turnCount: state.turnCount,
    userMessage: request.userMessage,
    promptText: typeof request.userMessage === 'string' ? request.userDisplayText ?? request.userMessage : request.userMessage.map(p => p.type === 'text' ? p.text : '').join('\n'),
    userAuthored: request.userOrigin === undefined && request.userActor?.principal_kind !== 'agent',
    effects: promptEffects,
  })
  const promptRefusal = promptEffects.denial ?? promptEffects.stop
  if (promptRefusal !== undefined) {
    // Keep it out of every later request too. The user still sees what they wrote.
    state.messages[state.messages.indexOf(turnUser)] = {
      ...turnUser, content: '[A hook blocked this message. Its text was not sent.]',
      displayText: request.userDisplayText ?? (typeof request.userMessage === 'string' ? request.userMessage : request.userMessage.map(p => p.type === 'text' ? p.text : '').join('\n')),
    }
  } else if (promptEffects.context.length) state.messages.push(hookFeedbackMessage('turn-start', promptEffects.context))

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
  let emptyReplyNudges = 0
  let todoCompletionNudges = 0
  let verifyOnStopNudged = false
  let stopHookRounds = 0
  // A round that answered without a tool call and was sent on. Its text would otherwise run into the next reply.
  let separateReply = false
  let task = request.userOrigin === 'harness' || request.userActor?.principal_kind === 'agent' ? '' : request.userDisplayText
    ?? (typeof request.userMessage === 'string' ? request.userMessage : request.userMessage.map(p => p.type === 'text' ? p.text : '').join('\n'))
  let latestInProgressTodos = initialInProgressTodos(state.metadata.xerxes_todos_v1)
  let todoUpdatedThisTurn = false
  const objectiveToolExecutions: ObjectiveToolExecutionEvidence[] = []
  let toolCallsCount = 0
  let forceToolFreeSummary = false
  let latestToolRoundText: string | undefined
  let turnLimit = maxToolTurns
  const toolBudgetWrapUp = request.toolBudgetWrapUp === true && maxToolTurns !== Number.POSITIVE_INFINITY
  const toolBudgetWarnRemaining = maxToolTurns - Math.floor(maxToolTurns * TOOL_BUDGET_WARNING_FRACTION)
  let toolBudgetWarned = false
  let toolBudgetGrace = false
  /** After a round that spent tool budget: warn near the end, or switch to one tool-free summary round. */
  const beginToolBudgetWrapUp = (toolTurn: number): void => {
    if (!toolBudgetWrapUp || toolBudgetGrace || signal?.aborted) return
    const remaining = turnLimit - (toolTurn + 1)
    if (remaining <= 0) {
      toolBudgetGrace = true
      forceToolFreeSummary = true
      turnLimit = toolTurn + 2
      state.messages.push({ role: 'user', content: toolBudgetExhaustedReminder(maxToolTurns), origin: 'harness' })
      return
    }
    if (!toolBudgetWarned && maxToolTurns >= MIN_TOOL_BUDGET_FOR_WARNING && remaining <= toolBudgetWarnRemaining) {
      toolBudgetWarned = true
      state.messages.push({ role: 'user', content: toolBudgetWarning(remaining, maxToolTurns), origin: 'harness' })
    }
  }
  const objectiveGuardLimit = objectiveGuardRetryLimit(
    request.objectiveGuardMaxRetries === undefined ? {} : { objective_guard_max_retries: request.objectiveGuardMaxRetries },
  )
  let pendingRoundToolCalls: readonly ToolCall[] = []
  const answeredRoundToolCallIds = new Set<string>()

  const recordToolResult = async (result: ToolResult, call: ToolCall): Promise<ToolResult> => {
    const mutated = hookRunner === undefined
      ? undefined
      : hookMutation(await dispatchHook(hookRunner, 'tool_result_persist', {
          name: result.name,
          permitted: result.permitted,
          result: result.result,
          toolCallId: result.toolCallId,
        }), result.result)
    const hooked = typeof mutated === 'string' && mutated !== result.result ? { ...result, result: mutated } : result
    if (hooked !== result) dependencies.workflowEvidence?.invalidate()
    // Single normalization point AFTER tool_result_persist hooks.
    const normalized = normalizeToolOutput(hooked.name, hooked.result)
    const recorded = normalized === hooked.result ? hooked : { ...hooked, result: normalized }
    let providerContent: string | undefined
    try { providerContent = dependencies.persistToolResult?.(recorded.name, recorded.result) } catch { providerContent = undefined }
    appendToolResult(state, recorded, call, objectiveToolExecutions, providerContent === recorded.result ? undefined : providerContent, dependencies.contextWindow)
    answeredRoundToolCallIds.add(call.id)
    return recorded
  }

  let consecutiveUnconfiguredOnlyRounds = 0
  let lastFailedRoundSignature: string | undefined
  let consecutiveIdenticalFailedRounds = 0
  const noProgress = new NoProgressGuard()
  let terminalProviderFailure = false
  let stopReason: TurnStopReason = signal?.aborted ? 'aborted' : 'tool_budget_exhausted'
  let contextReductionAttempted = false
  let silentOverflowCompacted = false
  let contextReductionFailure: string | undefined
  let observedPromptTokens: number | undefined
  let proactiveCompactCooldownUntil = 0
  let llm = dependencies.llm
  let credentialSwitchAttempted = false
  let engineRecoveryAttempted = false
  const replyBudget = request.replyBudget === undefined ? modelCard(request.model).replyBudget : request.replyBudget ?? undefined
  let replyBudgetStops = 0
  let turnTools = request.tools
  let previousVisible: readonly ToolDefinition[] | undefined
  let outputLimitEscalations = 0
  let consecutiveTruncatedCallRounds = 0
  let outputTokenOverride: number | undefined
  let persistUnfinishedRound: (() => void) | undefined
  let loopSettled = false

  const emitFinalSteers = function* (): Generator<StreamEvent> {
    for (const steer of dependencies.drainSteer?.('final') ?? []) {
      const message = steerMessage('[steer from user saved for next turn]', steer)
      if (!message) continue
      state.messages.push(message)
      yield { type: 'text', text: renderIntervention({ kind: 'steer-note', content: steerText(steer).trim() || 'image' }) }
    }
  }

  try {
    if (promptRefusal !== undefined) {
      const text = `Your message was blocked by a hook: ${promptRefusal}`
      state.messages.push({ role: 'assistant', content: text })
      state.thinkingContent.push('')
      yield { type: 'text', text }
      stopReason = 'completed'
      turnLimit = 0
    }
    rounds: for (let toolTurn = 0; !signal?.aborted && toolTurn < turnLimit && toolTurn < maxModelTurns; toolTurn += 1) {
      if (separateReply) { separateReply = false; yield { type: 'text', text: '\n\n' } }
      // Subagent events are harness-injected: they never reset the loop guards below.
      appendAgentEventMessage(state, dependencies.drainAgentEvents?.())
      if (dependencies.refreshTools) {
        try { turnTools = dependencies.refreshTools(turnTools) } catch { /* keep previous list */ }
      }
      const candidates = forceToolFreeSummary
        ? []
        : request.blockPlanDelegation
          ? turnTools?.filter(tool => !request.blockPlanDelegation?.(tool.function.name))
          : turnTools
      // Refresh/filter allocate new arrays. Keep both schema caches warm only for
      // the same ordered definitions; a replacement under the same name counts.
      const visibleTools: readonly ToolDefinition[] | undefined = candidates && previousVisible
        && candidates.length === previousVisible.length && candidates.every((t, i) => t === previousVisible![i])
        ? previousVisible : candidates?.slice()
      previousVisible = visibleTools
      dependencies.onRoundTools?.(visibleTools)
      let humanSteeredThisRound = false
      for (const steer of dependencies.drainSteer?.() ?? []) {
        const message = steerMessage('[steer from user]', steer)
        if (!message) continue
        state.messages.push(message)
        // Only a person's steer is new direction. Agent-authored steers, like subagent events and
        // harness nudges, must not reset the loop guards, or a stuck model is never stopped.
        if (message.xerxes_actor?.principal_kind !== 'agent') {
          humanSteeredThisRound = true
          task = steerText(steer)
        }
      }
      if (humanSteeredThisRound) {
        lastFailedRoundSignature = undefined
        consecutiveIdenticalFailedRounds = 0
        noProgress.reset()
      }
      const observedForRound = observedPromptTokens
      observedPromptTokens = undefined
      // Estimate and send the same view. Reducers and the session journal need raw evidence.
      let privateContext = dependencies.privateContext
      if (privateContext && !await privateContext.valid()) privateContext = undefined
      const requestMessages = (): readonly ChatMessage[] => {
        const messages = projectToolSearchHistory(state.messages, visibleTools)
        if (!privateContext) return messages
        const index = messages.lastIndexOf(turnUser)
        if (index >= 0) return withPrivateContext(messages, index, privateContext)
        // The reducer replaced the turn boundary. Never guess which other
        // user message to annotate or send private data as a standalone prompt.
        privateContext = undefined
        return messages
      }
      let providerMessages = requestMessages()
      const reduce = state.messages.length >= proactiveCompactCooldownUntil ? dependencies.reduceContext : undefined
      const project = dependencies.contextCompactionDue
      let due = (reduce || dependencies.roundOutputRoom) && project?.(providerMessages, observedForRound)
      if (due && reduce && project && privateContext) {
        // Optional data alone must never force compaction. Only the first
        // projection observes prior usage; leave calibration on the sent view.
        const clean = projectToolSearchHistory(state.messages, visibleTools)
        if (project(clean)) project(providerMessages)
        else {
          privateContext = undefined
          providerMessages = clean
          due = false
        }
      }
      if (reduce && project && due) {
        yield { type: 'compaction', active: true }
        let reduced: Awaited<ReturnType<ContextReducer>> | undefined
        try { reduced = await reduce(state.messages, signal, llm) }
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
          proactiveCompactCooldownUntil = state.messages.length + 6
          // Even a no-op reducer can reset the host's calibration.
          if (dependencies.roundOutputRoom) project(providerMessages)
        } else if (reduced.tokensFreed <= 0 && project(providerMessages)) {
          throw new Error('Automatic compaction could not make room for the next model round; history retained. Run /compact to retry.')
        } else if (reduced.tokensFreed > 0) {
          state.messages.splice(0, state.messages.length, ...reduced.messages)
          providerMessages = requestMessages()
          proactiveCompactCooldownUntil = project(providerMessages) ? state.messages.length + 6 : 0
        }
      }

      let parser = dependencies.thinkingParserFactory?.() ?? new ThinkingParser()
      let textParts: string[] = []
      let thinkingParts: string[] = []
      let thinkingSignature: string | undefined
      let thinkingBlocks: ThinkingBlock[] = []
      let openThinkingBlock = ''
      let roundToolCallMap = new Map<string, ToolCall>()
      let roundCallReasoning = new Map<string, string>()
      let lastUsage: TokenUsage | undefined
      let unestimatedRetry = false
      let nudgeEmptyReply = false
      const refreshRetryPrompt = (): void => {
        providerMessages = requestMessages()
        // Request-only: a long outage must not grow the journal or the next prompt.
        if (nudgeEmptyReply) providerMessages = [...providerMessages, { role: 'user', content: EMPTY_REPLY_NUDGE, origin: 'harness' }]
        // No new compaction or observation: reprice only the changed request.
        if (dependencies.roundOutputRoom && project) project(providerMessages)
        else unestimatedRetry = true
      }
      let finishReason: string | undefined
      let roundStartedAt = 0
      let roundFirstOutputAt: number | undefined
      let roundFirstStreamTokenAt: number | undefined
      let roundFirstContentAt: number | undefined
      let roundCompletedAt = 0
      let textDeduper = new ToolRoundTextDeduper(latestToolRoundText)
      let interruptedText: string | undefined
      let declineReason: string | undefined
      let networkFailures = 0

      for (let attempt = 0; ; attempt += 1) {
        const visibleText: string[] = []
        const visibleThinking: string[] = []
        persistUnfinishedRound = () => {
          persistUnfinishedRound = undefined
          const content = visibleText.join('')
          const thinking = visibleThinking.join('')
          if (!content && !thinking) return
          state.messages.push({ role: 'assistant', content, ...(thinking ? { thinking } : {}) })
          state.thinkingContent.push(thinking)
        }
        parser = dependencies.thinkingParserFactory?.() ?? new ThinkingParser()
        textParts = []
        thinkingParts = []
        thinkingSignature = undefined
        thinkingBlocks = []
        openThinkingBlock = ''
        roundToolCallMap = new Map()
        roundCallReasoning = new Map()
        const unclaimedThinking: string[] = []
        lastUsage = undefined
        finishReason = undefined
        textDeduper = new ToolRoundTextDeduper(interruptedText ?? latestToolRoundText)
        const attemptSignal = linkAttemptSignal(signal)
        let attemptCredential: string | undefined
        let recordUsage: ReturnType<typeof chargeModelCall>
        let attemptCompleted = false
        let attemptStreamed = false
        let attemptRejected = false
        let replyActing = false
        let replyReasoningChars = 0
        let declineNotice = false
        let answeredBy: string | undefined
        declineReason = undefined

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
            providerMessages,
            visibleTools,
            request.systemPromptRequestOnly ? request.systemPrompt : undefined,
          )
          yield { type: 'provider_wait', active: true, promptTokens }
          // A compaction, tool call, credential refresh or retry delay can outlive
          // consent. Drop the whole optional block and reprice the clean view.
          if (privateContext) {
            if ((dependencies.roundOutputRoom?.() ?? Infinity) < 1 || !await privateContext.valid()) {
              privateContext = undefined
              refreshRetryPrompt()
            }
            // Only private requests wait on consent here. Other streams must
            // enter their generator once with the already-aborted signal.
            attemptSignal.controller.signal.throwIfAborted()
          }
          let awaitingOutput = true
          try {
            for await (const delta of watchProviderStream(
              llm.stream(
                completionRequest(request, providerMessages, visibleTools, outputTokenOverride, dependencies.roundOutputRoom?.()),
                attemptSignal.controller.signal,
              ),
              streamInactivityTimeoutMs,
              attemptSignal,
              firstChunkTimeoutMs(streamInactivityTimeoutMs, promptTokens),
            )) {
              if (!attemptStreamed) privateContext?.onResponse()
              attemptStreamed = true
              if (delta.declined) {
                // Nothing a declined attempt wrote is part of the answer, even if it was already shown.
                parser = dependencies.thinkingParserFactory?.() ?? new ThinkingParser()
                textDeduper = new ToolRoundTextDeduper(interruptedText ?? latestToolRoundText)
                textParts = []
                thinkingParts = []
                thinkingSignature = undefined
                thinkingBlocks = []
                openThinkingBlock = ''
                roundToolCallMap = new Map()
                roundCallReasoning = new Map()
                unclaimedThinking.length = 0
                visibleText.length = 0
                visibleThinking.length = 0
                replyActing = false
                replyReasoningChars = 0
                roundFirstOutputAt = undefined
                roundFirstStreamTokenAt = undefined
                roundFirstContentAt = undefined
                // Provider text can echo the request, so a private request keeps it out of the notice.
                declineReason = privateContext ? undefined : delta.declined.explanation
                declineNotice = delta.finishReason === undefined
                answeredBy = undefined
              }
              if (delta.answeredBy) answeredBy = delta.answeredBy
              if (declineNotice && hasModelOutput(delta)) {
                declineNotice = false
                yield {
                  type: 'provider_retry', attempt: attempt + 1, maxAttempts: attempt + 2, delay: 0, final: false,
                  error: `The model declined this request${answeredBy ? `, so ${answeredBy} is answering instead` : ' and was asked again'}. Anything it wrote before this notice is not part of the answer.`,
                }
              }
              const hasContent = Boolean(delta.content)
              const hasStreamToken = hasContent || Boolean(delta.thinking)
              const hasOutput = hasStreamToken || Boolean(delta.toolCalls?.length)
              if (awaitingOutput && hasOutput) {
                awaitingOutput = false
                yield { type: 'provider_wait', active: false }
              }
              if (
                (roundFirstOutputAt === undefined && hasOutput)
                || (roundFirstStreamTokenAt === undefined && hasStreamToken)
                || (roundFirstContentAt === undefined && hasContent)
              ) {
                const observedAt = now()
                if (roundFirstOutputAt === undefined && hasOutput) roundFirstOutputAt = observedAt
                if (roundFirstStreamTokenAt === undefined && hasStreamToken) roundFirstStreamTokenAt = observedAt
                if (roundFirstContentAt === undefined && hasContent) roundFirstContentAt = observedAt
              }
              if (delta.thinking) {
                thinkingParts.push(delta.thinking)
                openThinkingBlock += delta.thinking
                unclaimedThinking.push(delta.thinking)
                if (replyBudget !== undefined && !replyActing) replyReasoningChars += delta.thinking.length
                if (textDeduper.passThrough) {
                  visibleThinking.push(delta.thinking)
                  yield { type: 'thinking', text: delta.thinking }
                } else {
                  for (const visible of textDeduper.push({ type: 'thinking', text: delta.thinking })) {
                    if (visible.type === 'text') visibleText.push(visible.text)
                    else visibleThinking.push(visible.text)
                    yield visible
                  }
                }
              }
              if (delta.content) {
                const parsed = parser.process(delta.content)
                for (let i = 0; i < parsed.length; i += 1) {
                  const part = parsed[i]!
                  if (part.type === 'text') {
                    textParts.push(part.text)
                    if (replyBudget !== undefined && !replyActing && part.text.trim()) replyActing = true
                  } else {
                    thinkingParts.push(part.text)
                    unclaimedThinking.push(part.text)
                    if (replyBudget !== undefined && !replyActing) replyReasoningChars += part.text.length
                  }
                  if (textDeduper.passThrough) {
                    if (part.type === 'text') visibleText.push(part.text)
                    else visibleThinking.push(part.text)
                    yield part
                  } else {
                    for (const visible of textDeduper.push(part)) {
                      if (visible.type === 'text') visibleText.push(visible.text)
                      else visibleThinking.push(visible.text)
                      yield visible
                    }
                  }
                }
              }
              if (replyBudget !== undefined && !replyActing) {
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
                for (const toolCall of delta.toolCalls) {
                  if (!roundToolCallMap.has(toolCall.id) && unclaimedThinking.length > 0) {
                    roundCallReasoning.set(toolCall.id, unclaimedThinking.splice(0).join(''))
                  }
                  roundToolCallMap.set(toolCall.id, toolCall)
                }
              }
              if (delta.thinkingSignature) {
                thinkingSignature = delta.thinkingSignature
                // A signature closes the current provider block; keep each block with its own signature.
                const redacted = redactedThinkingData(delta.thinkingSignature)
                if (redacted !== undefined) {
                  if (openThinkingBlock) thinkingBlocks.push({ thinking: openThinkingBlock })
                  thinkingBlocks.push({ redacted })
                } else {
                  thinkingBlocks.push({ thinking: openThinkingBlock, signature: delta.thinkingSignature })
                }
                openThinkingBlock = ''
              }
              if (delta.usage) lastUsage = mergeUsage(lastUsage, delta.usage)
              if (delta.finishReason) finishReason = delta.finishReason
            }
          } catch (error) {
            // A transport can abort its own stream without a Stop. Only recover
            // this inside provider iteration, never around a tool or a retry wait.
            if (persistent && !attemptSignal.controller.signal.aborted && error instanceof Error && error.name === 'AbortError') {
              throw new StreamTruncatedError('provider', 'stream ended before completion', error)
            }
            throw error
          } finally {
            if (awaitingOutput) yield { type: 'provider_wait', active: false }
          }
          for (const flushed of parser.process('')) {
            if (flushed.type === 'text') textParts.push(flushed.text)
            else { thinkingParts.push(flushed.text); unclaimedThinking.push(flushed.text) }
            if (textDeduper.passThrough) {
              if (flushed.type === 'text') visibleText.push(flushed.text)
              else visibleThinking.push(flushed.text)
              yield flushed
            } else {
              for (const visible of textDeduper.push(flushed)) {
                if (visible.type === 'text') visibleText.push(visible.text)
                else visibleThinking.push(visible.text)
                yield visible
              }
            }
          }
          if (unclaimedThinking.length > 0 && roundToolCallMap.size > 0) {
            let targetCall: ToolCall | undefined
            for (const call of roundToolCallMap.values()) {
              if (!roundCallReasoning.has(call.id)) { targetCall = call; break }
              targetCall = call
            }
            if (targetCall) {
              roundCallReasoning.set(targetCall.id, (roundCallReasoning.get(targetCall.id) ?? '') + unclaimedThinking.splice(0).join(''))
            }
          }
          roundCompletedAt = now()
          attemptCompleted = true
        } catch (error) {
          usageComplete = false
          reasoningUsageComplete = false
          if (persistent && (signal?.aborted || isAbortLikeError(error))) {
            terminalProviderFailure = true
            stopReason = 'aborted'
            break
          }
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
            refreshRetryPrompt()
            attempt -= 1
            continue
          }
          attemptRejected = !attemptStreamed && providerRejectedRequest(error)
          const classified = classifyError(error)
          // Provider diagnostics can echo arbitrary request substrings. Preserve
          // the retry/fallback category, not the body, even for extension hooks.
          const safeError = privateContext
            ? `Provider request failed (${classified.kind === ErrorKind.PROVIDER_DOWN ? 'service unavailable' : classified.kind}); details withheld for privacy.`
            : undefined
          await dispatchHook(hookRunner, 'on_error', {
            ...scopeIds,
            attempt: attempt + 1,
            error: safeError ?? errorMessage(error),
            kind: classified.kind,
          })
          if (
            classified.kind === ErrorKind.CONTEXT_OVERFLOW
            && !contextReductionAttempted
            && dependencies.reduceContext !== undefined
            && signal?.aborted !== true
          ) {
            contextReductionAttempted = true
            yield { type: 'compaction', active: true }
            let reduction: Awaited<ReturnType<typeof reduceContextSafely>>
            try { reduction = await reduceContextSafely(dependencies.reduceContext, state.messages, signal, llm) }
            finally { yield { type: 'compaction', active: false } }
            contextReductionFailure = reduction.failure
            if (reduction.failure === undefined) {
              state.messages.splice(0, state.messages.length, ...reduction.messages)
              refreshRetryPrompt()
              yield { type: 'provider_retry', error: safeError ?? errorMessage(error), attempt: attempt + 1, maxAttempts: retryDelays.length + 1, delay: 0, final: false }
              attempt -= 1
              continue
            }
          }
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
                error: `${safeError ?? errorMessage(error)} — retrying with the newly selected account or key`,
                attempt: attempt + 1,
                maxAttempts: retryDelays.length + 1,
                delay: 0,
                final: false,
              }
              attempt -= 1
              continue
            }
          }
          let engineRecoveryFailure: string | undefined
          if (!engineRecoveryAttempted && dependencies.recoverEngine !== undefined && signal?.aborted !== true && isEngineFailure(error)) {
            engineRecoveryAttempted = true
            let reloaded: string | undefined
            try { reloaded = await dependencies.recoverEngine() }
            catch (recoveryError) { engineRecoveryFailure = `the engine could not be reloaded: ${errorMessage(recoveryError)}` }
            if (reloaded !== undefined && !signal?.aborted) {
              yield {
                type: 'provider_retry',
                error: `${safeError ?? providerErrorText(error)}. ${reloaded}`,
                attempt: attempt + 1,
                maxAttempts: retryDelays.length + 1,
                delay: 0,
                final: false,
              }
              attempt -= 1
              continue
            }
          }
          const networkRetry = isRecoverableNetworkError(error)
          const networkRetriesExhausted = networkRetry && (persistent ? networkFailures++ : attempt) >= maxNetworkRetries
          const final = (!persistent && !networkRetry && attempt >= retryDelays.length)
            || networkRetriesExhausted
            || error instanceof ModelCallBudgetError
            || error instanceof ModelTokenBudgetError
            || error instanceof ModelUsageCheckpointError
            || !classified.retryable
            || signal?.aborted === true
          const suggestedDelay = classified.suggestedBackoffSeconds === undefined
            ? 0
            : Math.min(maxSuggestedRetryDelayMs, classified.suggestedBackoffSeconds * 1_000)
          const delay = final ? 0 : Math.max(persistent || networkRetry ? retryBackoff(attempt) : (retryDelays[attempt] ?? 0), suggestedDelay)
          const cause = persistent && !final ? retryCause(classified.kind, networkRetry) : undefined
          yield {
            type: 'provider_retry',
            ...(cause ? { cause } : {}),
            error: cause ? retryReason(cause) : safeError ?? (engineRecoveryFailure === undefined ? errorMessage(error) : `${errorMessage(error)} — ${engineRecoveryFailure}`),
            attempt: attempt + 1,
            maxAttempts: cause || networkRetry ? 0 : retryDelays.length + 1,
            delay,
            final,
          }
          if (final) {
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
                  ? `[Error: ${safeError ?? providerErrorText(error)} — gave up after ${maxNetworkRetries} network ${maxNetworkRetries === 1 ? 'retry' : 'retries'}. Check that the provider endpoint is running and reachable, then retry the prompt.]`
                  : `[Error: ${safeError ?? providerErrorText(error)}]`,
            }
            terminalProviderFailure = true
            stopReason = overflow ? 'context_overflow' : 'provider_failed'
            break
          }
          if (persistent && visibleText.length) interruptedText = textParts.join('').slice(-MAX_TEXT_OVERLAP_WINDOW)
          if (await waitForRetry(delay)) { toolTurn -= 1; continue rounds }
          continue
        } finally {
          try { recordUsage?.(attemptRejected ? REJECTED_REQUEST_USAGE : lastUsage, attemptCompleted || attemptRejected) }
          finally { attemptSignal.release() }
        }
        // A provider can bill for a completion with no answer. Settle and report
        // it before waiting, even if Stop arrives during the countdown.
        if (lastUsage === undefined) usageComplete = false
        if (lastUsage?.reasoningTokens === undefined) reasoningUsageComplete = false
        if (lastUsage) {
          state.totalInputTokens += lastUsage.inputTokens
          state.totalOutputTokens += lastUsage.outputTokens
          state.totalCacheReadTokens += lastUsage.cacheReadTokens ?? 0
          state.totalCacheCreationTokens += lastUsage.cacheCreationTokens ?? 0
          inputTokens += lastUsage.inputTokens
          outputTokens += lastUsage.outputTokens
          cacheReadTokens += lastUsage.cacheReadTokens ?? 0
          cacheCreationTokens += lastUsage.cacheCreationTokens ?? 0
          reasoningTokens += lastUsage.reasoningTokens ?? 0
          if (lastUsage.serviceTier) turnServiceTier = lastUsage.serviceTier
          yield buildUsageUpdateEvent({
            model: request.model, lastUsage,
            cumulative: { inputTokens, outputTokens, cacheReadTokens, cacheCreationTokens, reasoningTokens },
            rawAssistantText: textParts.join(''), thinkingText: thinkingParts.join(''), providerToolCalls: [...roundToolCallMap.values()],
            roundStartedAt, roundFirstOutputAt, roundFirstStreamTokenAt, roundFirstContentAt, roundCompletedAt,
          })
        }
        const empty = !roundToolCallMap.size && !textParts.some(part => part.trim())
        const filtered = finishReason && FILTERED_FINISH.has(finishReason.toLowerCase())
        if (filtered || (empty && finishReason && !isOutputLimitFinish(finishReason) && !NORMAL_FINISH.has(finishReason))) {
          persistUnfinishedRound = undefined
          yield { type: 'provider_retry', attempt: attempt + 1, maxAttempts: attempt + 1, delay: 0, final: true,
            error: filtered ? `The provider filtered or declined the reply.${declineReason ? ` It said: “${declineReason.replace(/\s+/g, ' ').trim().slice(0, 400)}”` : ''}` : 'The provider stopped without an answer or a recognized finish reason.' }
          stopReason = 'turn_failed'
          terminalProviderFailure = true
          break
        }
        if (!persistent || !empty || isOutputLimitFinish(finishReason) || forceToolFreeSummary || signal?.aborted
          || isSilentContextOverflow(lastUsage, dependencies.contextWindow, finishReason)) break
        persistUnfinishedRound = undefined
        // Completed children and a user's steer take priority over a retry of the old request.
        const wake = dependencies.steerWake?.()
        const waitSignal = wake && signal ? AbortSignal.any([signal, wake]) : wake ?? signal
        const appended = appendAgentEventMessage(state, await dependencies.awaitAgentEvents?.(waitSignal) ?? [])
        if (appended) dependencies.acknowledgeAgentEvents?.()
        if (appended || wake?.aborted) { toolTurn -= 1; continue rounds }
        signal?.throwIfAborted()
        const delay = retryBackoff(attempt)
        yield { type: 'provider_retry', cause: 'empty_reply', error: retryReason('empty_reply'), attempt: attempt + 1, maxAttempts: 0, delay, final: false }
        if (await waitForRetry(delay)) { toolTurn -= 1; continue rounds }
        nudgeEmptyReply = true
        refreshRetryPrompt()
      }

      if (terminalProviderFailure) break
      contextReductionAttempted = false
      contextReductionFailure = undefined
      if (lastUsage && !unestimatedRetry) {
        const measured = lastUsage.inputTokens + (lastUsage.cacheReadTokens ?? 0) + (lastUsage.cacheCreationTokens ?? 0)
        if (measured > 0) observedPromptTokens = measured
      }
      const rawAssistantText = textParts.join('')
      const thinkingText = thinkingParts.join('')
      const providerToolCalls: readonly ToolCall[] = [...roundToolCallMap.values()]

      // Some providers accept an oversized prompt (or truncate it and stop with no output) without
      // raising an error. Treat that like a reported overflow: compact once and redo the round.
      if (
        dependencies.reduceContext !== undefined
        && !silentOverflowCompacted
        && !signal?.aborted
        && isSilentContextOverflow(lastUsage, dependencies.contextWindow, finishReason)
      ) {
        silentOverflowCompacted = true
        persistUnfinishedRound = undefined
        yield { type: 'compaction', active: true }
        let reduction: Awaited<ReturnType<typeof reduceContextSafely>>
        try { reduction = await reduceContextSafely(dependencies.reduceContext, state.messages, signal, llm) }
        finally { yield { type: 'compaction', active: false } }
        signal?.throwIfAborted()
        if (reduction.failure === undefined) {
          // The reply was produced from a truncated or oversized prompt; drop it (nothing was pushed or run yet).
          state.messages.splice(0, state.messages.length, ...reduction.messages)
          observedPromptTokens = undefined
          if (toolTurn + 1 >= turnLimit) turnLimit += 1
          // Text from the dropped round may already be on screen; say it was discarded.
          if (textParts.some(part => part.trim()) || thinkingParts.some(part => part.trim())) {
            yield { type: 'text', text: SILENT_OVERFLOW_DISCARD_NOTICE }
          }
          continue
        }
      }

      const deduplication = textDeduper.finish()
      for (const visible of deduplication.events) yield visible
      // Interrupted attempts are live-only. The journal needs the *whole* successful
      // answer, stripping only overlap with a previously committed tool round.
      const suppressed = interruptedText === undefined ? deduplication.suppressedPrefix : textOverlap(latestToolRoundText, rawAssistantText)
      const assistantText = rawAssistantText.slice(suppressed)
      const { exposed: roundToolCalls, unconfigured } = partitionToolCalls(providerToolCalls, visibleTools)
      const assistant: ChatMessage = {
        role: 'assistant',
        content: assistantText,
        ...(thinkingText ? { thinking: thinkingText } : {}),
        ...(thinkingSignature ? { thinking_signature: thinkingSignature } : {}),
        ...roundThinkingBlocksField(thinkingBlocks, openThinkingBlock),
        ...(providerToolCalls.length ? { tool_calls: providerToolCalls } : {}),
      }
      const hasAssistantContent = assistantText !== '' || thinkingParts.length > 0 || providerToolCalls.length > 0
      if (hasAssistantContent) {
        state.messages.push(assistant)
        state.thinkingContent.push(thinkingText)
        if (providerToolCalls.length) {
          pendingRoundToolCalls = providerToolCalls
          answeredRoundToolCallIds.clear()
        }
      }
      persistUnfinishedRound = undefined
      if (providerToolCalls.length && assistantText) latestToolRoundText = assistantText

      const outputCut = isOutputLimitFinish(finishReason)
      const truncatedCall = outputCut ? providerToolCalls.at(-1) : undefined
      if (!outputCut) {
        outputLimitEscalations = 0
        consecutiveTruncatedCallRounds = 0
        // A round finished within the window: drop the one-off 64k raise so later rounds use the normal limit.
        outputTokenOverride = undefined
      } else if (truncatedCall) {
        consecutiveTruncatedCallRounds += 1
      }
      if (truncatedCall && configuredMaxTokens(request) === undefined) outputTokenOverride = OUTPUT_LIMIT_RETRY_MAX_TOKENS
      if (outputCut && providerToolCalls.length === 0) {
        if (toolTurn + 1 >= maxModelTurns) { stopReason = 'tool_budget_exhausted'; break }
        if (outputLimitEscalations >= MAX_OUTPUT_LIMIT_ESCALATIONS) {
          yield { type: 'text', text: renderIntervention({ kind: 'stop-guard', attempts: MAX_OUTPUT_LIMIT_ESCALATIONS, variant: 'output-limit-escalated' }) }
          stopReason = 'output_limit'
          break
        }
        outputLimitEscalations += 1
        if (toolTurn + 1 >= turnLimit) turnLimit += 1
        if (outputLimitEscalations === 1 && configuredMaxTokens(request) === undefined) {
          if (hasAssistantContent) { state.messages.pop(); state.thinkingContent.pop() }
          outputTokenOverride = OUTPUT_LIMIT_RETRY_MAX_TOKENS
          continue
        }
        state.messages.push({ role: 'user', content: OUTPUT_LIMIT_RESUME_REMINDER, origin: 'harness' })
        yield { type: 'text', text: '\n[Output limit reached. Resuming.]' }
        continue
      }

      if (unconfigured.length) {
        toolCallsCount += unconfigured.length
        const visibleNames = (visibleTools ?? []).map(t => t.function.name)
        for (const call of unconfigured) {
          const text = toolBudgetGrace
            ? `Tool execution failed: not run. Tools are disabled because this turn's tool-round budget is used up; write your final summary instead.`
            : unconfiguredToolResult(call.function.name, visibleNames)
          yield { type: 'tool_end', result: await recordToolResult(makeToolResult(call, text, true), call) }
        }
        if (dependencies.onUnconfiguredToolCalls?.(unconfigured) === 'stop' || forceToolFreeSummary) {
          for (const call of pendingRoundToolCalls) {
            if (answeredRoundToolCallIds.has(call.id)) continue
            yield { type: 'tool_end', result: await recordToolResult(cancelledToolResult(call), call) }
          }
          pendingRoundToolCalls = []
          stopReason = toolBudgetGrace ? 'tool_budget_exhausted' : 'unconfigured_tools'
          break
        }
        if (!roundToolCalls.length) {
          pendingRoundToolCalls = []
          consecutiveUnconfiguredOnlyRounds += 1
          if (consecutiveUnconfiguredOnlyRounds >= MAX_UNCONFIGURED_ONLY_ROUNDS) {
            yield { type: 'text', text: renderIntervention({ kind: 'stop-guard', attempts: consecutiveUnconfiguredOnlyRounds, variant: 'unconfigured-tools-loop' }) }
            stopReason = 'unconfigured_tools'
            break
          }
          beginToolBudgetWrapUp(toolTurn)
          continue
        }
      }
      if (roundToolCalls.length > 0 || unconfigured.length === 0) consecutiveUnconfiguredOnlyRounds = 0

      separateReply = !roundToolCalls.length && Boolean(rawAssistantText.trim())
      if (!roundToolCalls.length) {
        const recover = () => {
          if (!request.verifyOnStop || !rawAssistantText.trim() || signal?.aborted) return
          if (normalizeInteractionMode(currentInteractionMode(state, request.interactionMode)) !== 'code'
            || (request.permissionModeProvider?.() ?? permissionMode) === 'plan' || (request.sessionId && getGoal(state.metadata, request.sessionId))) return
          return inspectStop(task, rawAssistantText, objectiveToolExecutions, (turnTools ?? []).map(t => t.function.name))
        }
        const correct = function* (text: string): Generator<StreamEvent> {
          // Earlier deltas are already visible. Append, never retract; replay must show the same correction.
          if (state.messages.at(-1) === assistant) state.messages[state.messages.length - 1] = { ...assistant, content: assistantText + text }
          else { state.messages.push({ role: 'assistant', content: text }); state.thinkingContent.push('') }
          yield { type: 'text', text }
        }
        if (toolBudgetGrace) {
          // The tool-free summary round after a finite budget ran out: end as partial.
          const stop = recover()
          if (stop?.issue) yield* correct(stop.correction)
          yield* emitFinalSteers()
          stopReason = 'tool_budget_exhausted'
          break
        }
        const steerWakeSignal = dependencies.steerWake?.()
        const agentWaitSignal = steerWakeSignal && signal ? AbortSignal.any([signal, steerWakeSignal]) : steerWakeSignal ?? signal
        const appendedAgentEvents = appendAgentEventMessage(state, await dependencies.awaitAgentEvents?.(agentWaitSignal) ?? [])
        if (signal?.aborted) { stopReason = 'aborted'; break }
        if (appendedAgentEvents) {
          dependencies.acknowledgeAgentEvents?.()
          if (toolTurn + 1 >= turnLimit) turnLimit += 1
          continue
        }
        if (steerWakeSignal?.aborted) { if (toolTurn + 1 >= turnLimit) turnLimit += 1; continue }
        if (!persistent && !rawAssistantText.trim() && (toolTurn > 0 || thinkingText.trim().length > 0) && emptyReplyNudges < MAX_EMPTY_REPLY_NUDGES) {
          emptyReplyNudges += 1
          state.messages.push({ role: 'user', content: EMPTY_REPLY_NUDGE, origin: 'harness' })
          if (toolTurn + 1 >= turnLimit) turnLimit += 1
          continue
        }
        if (
          latestInProgressTodos.length > 0
          && (todoUpdatedThisTurn || toolTurn > 0)
          && todoCompletionNudges < MAX_TODO_COMPLETION_NUDGES
          && !forceToolFreeSummary
          && Boolean(visibleTools?.some(tool => tool.function.name === 'TodoWriteTool'))
        ) {
          todoCompletionNudges += 1
          state.messages.push({ role: 'user', content: todoCompletionNudge(latestInProgressTodos), origin: 'harness' })
          if (toolTurn + 1 >= turnLimit) turnLimit += 1
          continue
        }
        const stop = recover()
        if (stop?.issue) {
          if (!verifyOnStopNudged && !stop.blocked && !forceToolFreeSummary && toolTurn + 1 < maxModelTurns) {
            verifyOnStopNudged = true
            state.messages.push({ role: 'user', content: stop.reminder, origin: 'harness' })
            if (toolTurn + 1 >= turnLimit) turnLimit += 1
            continue
          }
          yield* correct(stop.correction)
          yield* emitFinalSteers()
          stopReason = toolTurn + 1 >= maxModelTurns ? 'tool_budget_exhausted' : 'objective_guard_exhausted'
          break
        }
        if (request.verifyOnStop === true && !verifyOnStopNudged && !forceToolFreeSummary && !stop?.blocked && !stop?.pending) {
          const liveMode = request.permissionModeProvider?.() ?? permissionMode
          const execVisible = Boolean(visibleTools?.some(tool => isShellExecutorTool(tool.function.name)))
          const unverified = liveMode === 'plan' || normalizeInteractionMode(currentInteractionMode(state, request.interactionMode)) === 'plan' || !execVisible
            ? []
            : unverifiedCodeEdits(objectiveToolExecutions, verifyEditOptions(state))
          if (unverified.length) {
            verifyOnStopNudged = true
            state.messages.push({ role: 'user', content: verifyOnStopNudge(unverified), origin: 'harness' })
            if (toolTurn + 1 >= turnLimit) turnLimit += 1
            continue
          }
        }
        const liveGoal = request.sessionId ? getGoal(state.metadata, request.sessionId) : undefined
        const objectiveDecision = liveGoal
          ? { shouldContinue: false, reason: '', reminder: '' }
          : inspectObjectiveResponse(assistantText, {
              evidence: { toolExecutions: objectiveToolExecutions },
              mode: currentInteractionMode(state, request.interactionMode),
            })
        if (!objectiveDecision.shouldContinue) {
          if (hookRunner?.hasHooks('on_stop') && rawAssistantText.trim() && !forceToolFreeSummary && stopHookRounds < MAX_STOP_HOOK_ROUNDS && toolTurn + 1 < maxModelTurns) {
            const stopEffects = createHookEffects()
            await dispatchHook(hookRunner, 'on_stop', { ...hookScope(), model: request.model, lastAssistantMessage: assistantText, stopHookActive: stopHookRounds > 0, effects: stopEffects })
            if (signal?.aborted) { stopReason = 'aborted'; break }
            if (stopEffects.continueWith.length && stopEffects.stop === undefined) {
              stopHookRounds += 1
              state.messages.push(hookFeedbackMessage('stop', stopEffects.continueWith))
              if (toolTurn + 1 >= turnLimit) turnLimit += 1
              continue
            }
          }
          yield* emitFinalSteers()
          // A replay of already visible text counts; a truly empty reply must explain the failure.
          if (!rawAssistantText.trim()) {
            yield { type: 'provider_retry', cause: 'empty_reply', error: 'The model returned no visible answer or tool call.',
              attempt: emptyReplyNudges + 1, maxAttempts: emptyReplyNudges + 1, delay: 0, final: true }
          }
          stopReason = !rawAssistantText.trim() ? 'turn_failed'
            : objectiveDecision.reason.trim() ? 'objective_verified' : 'completed'
          break
        }
        objectiveGuardRetries += 1
        if (objectiveGuardRetries > objectiveGuardLimit) {
          yield* emitFinalSteers()
          yield {
            type: 'text',
            text: renderIntervention({ kind: 'stop-guard', attempts: objectiveGuardLimit, reason: objectiveDecision.reason, variant: 'objective-guard-exhausted' }),
          }
          stopReason = 'objective_guard_exhausted'
          break
        }
        state.messages.push({ role: 'user', content: objectiveDecision.reminder, origin: 'harness' })
        yield { type: 'text', text: `\n[Objective gate: ${objectiveDecision.reason}. Continuing.]` }
        // This retry spends a round without extending the budget; never let it hard-stop past the summary.
        beginToolBudgetWrapUp(toolTurn)
        continue
      }

      toolCallsCount += roundToolCalls.length

      // PHASE A — decide sequentially inside generator (supports permission yields).
      // Sibling calls were planned before the model could know the answer. Never
      // request permission for them or run them speculatively, even in Full Access.
      const asking = roundToolCalls.some(c => isUserQuestionTool(c.function.name))
      const reviewing = roundToolCalls.some(c => c.function.name === 'ExitPlanModeTool')
      const decisions: ToolDecision[] = []
      const roundEffects = createHookEffects()
      const schemaByName = visibleTools?.length ? new Map(visibleTools.map(t => [t.function.name, t.function.parameters])) : undefined
      for (const call of roundToolCalls) {
        if (!call) continue
        if (signal?.aborted) { decisions.push({ call, kind: 'cancelled' }); continue }
        if (call === truncatedCall) { decisions.push({ call, kind: 'truncated' }); continue }
        // The adapter could not parse these arguments; never repair, gate or run the salvaged object.
        if (call.argumentsError !== undefined) { decisions.push({ call, kind: 'bad_arguments', error: call.argumentsError }); continue }
        if (asking ? !isUserQuestionTool(call.function.name) : reviewing && call.function.name !== 'ExitPlanModeTool') {
          decisions.push({ call, kind: 'deferred' })
          continue
        }
        const toolSchema = schemaByName?.get(call.function.name)
        const repairedCall = repairToolCall(call, toolSchema)
        const beforeEffects = createHookEffects()
        const beforeResult = await dispatchHook(hookRunner, 'before_tool_call', {
          ...hookScope(),
          effects: beforeEffects,
          arguments: repairedCall.function.arguments,
          name: repairedCall.function.name,
          toolCallId: repairedCall.id,
        })
        const effectiveCall = repairToolCall(
          applyToolArgumentsMutation(repairedCall, hookMutation(beforeResult, repairedCall.function.arguments)),
          toolSchema,
        )
        roundEffects.context.push(...beforeEffects.context)
        if (beforeEffects.stop !== undefined) roundEffects.stop ??= beforeEffects.stop
        if (beforeEffects.denial !== undefined) {
          decisions.push({ call, detail: beforeEffects.denial, hook: true, kind: 'denied', reason: 'policy_denied' })
          continue
        }
        const liveMode = request.permissionModeProvider?.() ?? permissionMode
        const blockPlanDelegation = liveMode === 'plan' && request.blockPlanDelegation?.(effectiveCall.function.name) === true
        const planAcceptAll = liveMode === 'plan' && request.planAcceptAll?.() === true
        const gate = permissionGateOptions(dependencies, liveMode)
        const disposition = permissionDisposition(
          effectiveCall,
          liveMode,
          dependencies.policy,
          request.agentId,
          blockPlanDelegation || planAcceptAll
            ? { ...gate, ...(blockPlanDelegation ? { blockPlanDelegation } : {}), ...(planAcceptAll ? { planAcceptAll } : {}) }
            : gate,
        )
        const permission = disposition === 'allow' && beforeEffects.ask !== undefined ? 'prompt' : disposition
        if (permission === 'deny') {
          const detail = buildDenyDetail(dependencies, request, state, effectiveCall, liveMode, gate, blockPlanDelegation, planAcceptAll)
          decisions.push({ call, kind: 'denied', reason: 'policy_denied', ...(detail === undefined ? {} : { detail }) })
          continue
        }
        if (permission === 'prompt') {
          if (
            liveMode === 'auto'
            && beforeEffects.ask === undefined
            && dependencies.autoReviewer !== undefined
            && permissionDisposition(effectiveCall, 'accept-all', dependencies.policy, request.agentId, gate) === 'allow'
          ) {
            const verdict = await dependencies.autoReviewer.review(effectiveCall, state.messages, signal)
            if (signal?.aborted) { decisions.push({ call, kind: 'cancelled' }); continue }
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
          const baseRequest = createPermissionRequest(effectiveCall)
          const permissionRequest = beforeEffects.ask === undefined ? baseRequest : { ...baseRequest, description: `${beforeEffects.ask}\n${baseRequest.description}` }
          const broker = dependencies.permissionBroker
          let revision: string | undefined
          const registered = broker?.isPending ? broker.request(permissionRequest, signal, feedback => { revision = feedback }) : undefined
          if (!registered || broker?.isPending?.(permissionRequest.requestId)) yield { type: 'permission_request', request: permissionRequest }
          const decision = (await (registered ?? broker?.request(permissionRequest, signal))) ?? 'reject'
          if (signal?.aborted) { decisions.push({ call, kind: 'cancelled' }); continue }
          if (decision === 'reject') {
            decisions.push({ call, kind: 'denied', reason: 'permission_rejected', ...(revision ? { detail: `Xerxes sent the plan back: ${revision}` } : {}) })
            continue
          }
          dependencies.runSafety?.approved(effectiveCall)
        }
        if (hookRunner !== undefined) {
          const ext = await resolveToolPermission(hookRunner, { arguments: effectiveCall.function.arguments, toolName: effectiveCall.function.name })
          if (!ext.allowed) {
            decisions.push({ call, detail: ext.reason, hook: true, kind: 'denied', reason: 'policy_denied' })
            continue
          }
        }
        decisions.push({ call, effectiveCall, kind: 'allowed' })
      }

      // PHASE B — execute maximal runs of consecutive concurrency-safe calls, emit in model order.
      const executedEffectiveCalls: ToolCall[] = []
      let roundAllowedCalls = 0
      let roundExecutionFailures = 0
      for (const group of groupToolDecisions(
        decisions.map(d => d.kind === 'allowed' ? { ...d, call: d.effectiveCall } : d),
        call => capabilitiesFor(dependencies, request, call),
      )) {
        if (signal?.aborted && group.some(d => d.kind === 'allowed')) {
          for (const decision of group) {
            denialBudget.record('cancelled', decision.call.function.name)
            yield { type: 'tool_end', result: await recordToolResult(cancelledToolResult(decision.call), decision.call) }
          }
          continue
        }
        for (const decision of group) {
          if (decision.kind === 'allowed') {
            const reasoning = roundCallReasoning.get(decision.effectiveCall.id)
            yield { type: 'tool_start', call: decision.effectiveCall, ...(reasoning ? { reasoning } : {}) }
          }
        }
        const steerWakeSignal = dependencies.steerWake?.()
        const liveGroupMode = request.permissionModeProvider?.() ?? permissionMode
        const commandSandbox = liveGroupMode === 'auto' || localOnlyActive() ? dependencies.runSafety?.commandSandbox() : undefined
        const roundContext: ToolExecutionContext = steerWakeSignal || commandSandbox
          ? { ...toolContext, ...(steerWakeSignal ? { wakeSignal: steerWakeSignal } : {}), ...(commandSandbox ? { commandSandbox } : {}) }
          : toolContext
        const outcomes = await executeToolGroup(group, roundContext, toolContext, dependencies, request, signal)
        for (let member = 0; member < group.length; member += 1) {
          const decision = group[member]!
          if (decision.kind === 'cancelled') {
            denialBudget.record('cancelled', decision.call.function.name)
            yield { type: 'tool_end', result: await recordToolResult(cancelledToolResult(decision.call), decision.call) }
            continue
          }
          if (decision.kind === 'deferred') {
            const result = makeToolResult(decision.call, 'Not run. This action was proposed before the user decision. Read the reply and only request the action again if it is still appropriate.', true)
            yield { type: 'tool_end', result: await recordToolResult(result, decision.call) }
            continue
          }
          if (decision.kind === 'truncated') {
            yield {
              type: 'tool_end',
              result: await recordToolResult(
                makeToolResult(
                  decision.call,
                  truncatedToolCallResult(decision.call.function.name),
                  true,
                ),
                decision.call,
              ),
            }
            continue
          }
          if (decision.kind === 'bad_arguments') {
            const text = `Tool execution failed: not run. Arguments for ${decision.call.function.name} could not be parsed (${decision.error}). Re-issue the call with a valid JSON object.`
            yield { type: 'tool_end', result: await recordToolResult(makeToolResult(decision.call, text, true), decision.call) }
            continue
          }
          if (decision.kind === 'denied') {
            denialBudget.record(decision.reason, decision.call.function.name)
            const source: DenialSource = decision.hook ? 'hook' : decision.reviewer ? 'reviewer' : decision.reason === 'permission_rejected' ? 'user' : 'policy'
            yield { type: 'tool_end', result: await recordToolResult(makeToolResult(decision.call, deniedResult(decision.call, source, decision.detail), false), decision.call) }
            continue
          }
          const effectiveCall = decision.effectiveCall
          executedEffectiveCalls.push(effectiveCall)
          roundAllowedCalls += 1
          const outcome = outcomes[member]
          const reasoning = roundCallReasoning.get(effectiveCall.id)
          if (!outcome || outcome.kind === 'failure') {
            roundExecutionFailures += 1
            const failure = `Tool execution failed: ${errorMessage(outcome?.error)}`
            noProgress.ran(effectiveCall, failure, { failed: true, readOnly: false })
            await dispatchHook(hookRunner, 'after_tool_failure', {
              ...hookScope(), arguments: effectiveCall.function.arguments, name: effectiveCall.function.name,
              result: errorMessage(outcome?.error), toolCallId: effectiveCall.id, effects: roundEffects,
            })
            const result = await recordToolResult(makeToolResult(effectiveCall, failure, true, performance.now() - (outcome?.startedAt ?? 0)), effectiveCall)
            yield { type: 'tool_end', result, ...(reasoning ? { reasoning } : {}) }
            continue
          }
          if (dependencies.toolExecutor) denialBudget.reset()
          // A permitted tool_end can also describe a failed or synthetic call.
          // Only actual successful executor returns can provide host evidence.
          if (dependencies.workflowEvidence && dependencies.toolExecutor && typeof outcome.output === 'string' && !signal?.aborted) {
            const { name, arguments: inputs } = effectiveCall.function
            if (toolExecutionOutcome({ name, inputs, result: outcome.output, permitted: true }) === 'success') {
              dependencies.workflowEvidence.executed(effectiveCall.id, name, outcome.output)
            } else dependencies.workflowEvidence.invalidate()
          }
          let result: ToolResult = {
            name: effectiveCall.function.name,
            result: isEffectivelyEmpty(outcome.output ?? '') ? emptyToolResult(effectiveCall.function.name) : outcome.output ?? '',
            permitted: true,
            toolCallId: effectiveCall.id,
            durationMs: performance.now() - outcome.startedAt,
          }
          if (hookRunner !== undefined) {
            const failed = isStructuredToolFailure(effectiveCall.function.name, result.result)
            if (failed) {
              await dispatchHook(hookRunner, 'after_tool_failure', {
                ...hookScope(), arguments: effectiveCall.function.arguments, name: effectiveCall.function.name,
                result: result.result, toolCallId: effectiveCall.id, effects: roundEffects,
              })
            }
            const afterResult = await dispatchHook(hookRunner, 'after_tool_call', {
              ...hookScope(),
              ...(failed ? { failed } : {}),
              effects: roundEffects,
              arguments: effectiveCall.function.arguments,
              name: effectiveCall.function.name,
              result: result.result,
              toolCallId: effectiveCall.id,
            })
            const mutatedOutput = hookMutation(afterResult, result.result)
            if (typeof mutatedOutput === 'string' && mutatedOutput !== result.result) {
              dependencies.workflowEvidence?.invalidate()
              result = { ...result, result: mutatedOutput }
            }
          }
          if (effectiveCall.function.name === 'ToolSearchTool') {
            const settled = settleToolSearch(result.result, {
              visible: (visibleTools ?? []).map(t => t.function.name),
              loadedEarlier: revealedToolNames(state.messages),
              scope: dependencies.toolSearchScope?.(),
            })
            result = { ...result, result: settled.content }
            noProgress.searched(settled.loadedNew)
          } else {
            noProgress.ran(effectiveCall, result.result, { failed: false, readOnly: capabilitiesFor(dependencies, request, effectiveCall).readOnly === true })
          }
          const recorded = await recordToolResult(result, effectiveCall)
          if (recorded.name === 'TodoWriteTool' && recorded.permitted) {
            todoUpdatedThisTurn = true
            latestInProgressTodos = initialInProgressTodos(parseTodoList(recorded.result))
          }
          if (isStructuredToolFailure(recorded.name, recorded.result)) roundExecutionFailures += 1
          yield { type: 'tool_end', result: recorded, ...(reasoning ? { reasoning } : {}) }
        }
      }
      pendingRoundToolCalls = []
      if (signal?.aborted) { stopReason = 'aborted'; break }
      if (roundEffects.context.length) state.messages.push(hookFeedbackMessage('tools', roundEffects.context))
      if (roundEffects.stop !== undefined) {
        yield { type: 'text', text: `\n[A hook ended this turn: ${roundEffects.stop}]` }
        stopReason = 'completed'
        break
      }
      if (consecutiveTruncatedCallRounds >= MAX_OUTPUT_LIMIT_ESCALATIONS) {
        yield { type: 'text', text: renderIntervention({ kind: 'stop-guard', attempts: MAX_OUTPUT_LIMIT_ESCALATIONS, variant: 'output-limit-escalated' }) }
        stopReason = 'output_limit'
        break
      }
      if (denialBudget.exhausted) {
        yield { type: 'text', text: denialBudgetStopText(denialBudget) }
        reportToolLoopBlock(dependencies, scopeIds, DENIAL_LOOP_PATTERN, denialBudget.lastDenial?.toolName ?? '', denialBudget.used)
        stopReason = 'tool_budget_exhausted'
        break
      }
      if (roundAllowedCalls > 0 && roundExecutionFailures === roundAllowedCalls && unconfigured.length === 0 && decisions.length === roundAllowedCalls) {
        const signature = roundSignatureOf(executedEffectiveCalls)
        if (signature === lastFailedRoundSignature) consecutiveIdenticalFailedRounds += 1
        else { lastFailedRoundSignature = signature; consecutiveIdenticalFailedRounds = 1 }
        const repeatedToolName = executedEffectiveCalls[0]?.function.name ?? 'tool'
        if (maxIdenticalFailedToolRounds !== undefined && consecutiveIdenticalFailedRounds >= maxIdenticalFailedToolRounds) {
          yield { type: 'text', text: identicalFailedToolStopText(repeatedToolName, consecutiveIdenticalFailedRounds) }
          reportToolLoopBlock(dependencies, scopeIds, IDENTICAL_FAILED_TOOL_LOOP_PATTERN, repeatedToolName, consecutiveIdenticalFailedRounds)
          stopReason = 'tool_budget_exhausted'
          break
        }
        if (maxIdenticalFailedToolRounds !== undefined && consecutiveIdenticalFailedRounds === IDENTICAL_FAILED_TOOL_NUDGE_THRESHOLD) {
          state.messages.push({ role: 'user', content: identicalFailedToolNudge(repeatedToolName, consecutiveIdenticalFailedRounds), origin: 'harness' })
        }
      } else {
        lastFailedRoundSignature = undefined
        consecutiveIdenticalFailedRounds = 0
      }
      const stuck = noProgress.endRound()
      if (stuck && maxIdenticalFailedToolRounds !== undefined) {
        if (stuck.action === 'stop') {
          yield { type: 'text', text: noProgressStopText(stuck) }
          reportToolLoopBlock(dependencies, scopeIds, NO_PROGRESS_LOOP_PATTERN, executedEffectiveCalls[0]?.function.name ?? 'tool', stuck.rounds)
          stopReason = 'tool_budget_exhausted'
          break
        }
        state.messages.push({ role: 'user', content: noProgressNudge(stuck, (visibleTools ?? []).map(t => t.function.name), stuck.kind === 'search' ? dependencies.toolSearchScope?.()?.loadable : undefined), origin: 'harness' })
      }
      if (toolTurn + 1 >= turnLimit) {
        const appendedAgentEvents = appendAgentEventMessage(state, await dependencies.awaitAgentEvents?.(signal) ?? [])
        if (signal?.aborted) { stopReason = 'aborted'; break }
        if (appendedAgentEvents) {
          dependencies.acknowledgeAgentEvents?.()
          forceToolFreeSummary = true
          turnLimit += 1
        }
      }
      beginToolBudgetWrapUp(toolTurn)
    }
    loopSettled = true
  } catch (error) {
    for (const call of pendingRoundToolCalls) {
      if (answeredRoundToolCallIds.has(call.id)) continue
      yield { type: 'tool_end', result: await recordToolResult(cancelledToolResult(call), call) }
    }
    pendingRoundToolCalls = []
    const classified = classifyError(error)
    await dispatchHook(hookRunner, 'on_error', { ...scopeIds, attempt: retryDelays.length + 1, error: errorMessage(error), kind: classified.kind })
    const cancelled = signal?.aborted === true || isAbortLikeError(error)
    if (!cancelled || !persistent) yield { type: 'provider_retry', error: errorMessage(error), attempt: retryDelays.length + 1, maxAttempts: retryDelays.length + 1, delay: 0, final: true }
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
    ...scopeIds,
    apiCallsCount,
    model: request.model,
    toolCallsCount,
    turnCount: state.turnCount,
    usageComplete,
  })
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

function buildUsageUpdateEvent(input: {
  model: string
  lastUsage: TokenUsage
  cumulative: { inputTokens: number; outputTokens: number; cacheReadTokens: number; cacheCreationTokens: number; reasoningTokens: number }
  rawAssistantText: string
  thinkingText: string
  providerToolCalls: readonly ToolCall[]
  roundStartedAt: number
  roundFirstOutputAt: number | undefined
  roundFirstStreamTokenAt: number | undefined
  roundFirstContentAt: number | undefined
  roundCompletedAt: number
}): StreamEvent {
  const { lastUsage, cumulative } = input
  const streamedThinkingBytes = input.thinkingText ? Buffer.byteLength(input.thinkingText, 'utf8') : 0
  const streamedContentBytes = input.rawAssistantText ? Buffer.byteLength(input.rawAssistantText, 'utf8') : 0
  let streamedToolBytes = 0
  for (const call of input.providerToolCalls) {
    streamedToolBytes += Buffer.byteLength(call.function.name, 'utf8') + Buffer.byteLength(JSON.stringify(call.function.arguments), 'utf8')
  }
  const reportedReasoning = lastUsage.reasoningTokens ?? 0
  const reasoningWasStreamed = reportedReasoning > 0
    && streamedThinkingBytes > 0
    && reportedReasoning <= streamedThinkingBytes / MIN_STREAMED_BYTES_PER_TOKEN + THROUGHPUT_TOKEN_SLACK
  const decodeStartAt = reasoningWasStreamed || reportedReasoning === 0 ? input.roundFirstStreamTokenAt : input.roundFirstContentAt
  const decodeMilliseconds = decodeStartAt === undefined ? 0 : Math.max(0, input.roundCompletedAt - decodeStartAt)
  const decodedTokens = reasoningWasStreamed ? Math.max(0, lastUsage.outputTokens) : Math.max(0, lastUsage.outputTokens - reportedReasoning)
  const relevantBytes = reasoningWasStreamed || reportedReasoning === 0
    ? streamedContentBytes + streamedThinkingBytes + streamedToolBytes
    : streamedContentBytes + streamedToolBytes
  const measured = decodeMilliseconds >= MIN_THROUGHPUT_SAMPLE_MS && decodedTokens > 0
    && decodedTokens <= relevantBytes / MIN_STREAMED_BYTES_PER_TOKEN + THROUGHPUT_TOKEN_SLACK
    ? (decodedTokens * 1_000) / decodeMilliseconds
    : undefined
  const tokensPerSecond = measured !== undefined && measured <= MAX_THROUGHPUT_TOKENS_PER_SECOND ? measured : undefined
  const cacheInput = lastUsage.inputTokens + (lastUsage.cacheReadTokens ?? 0) + (lastUsage.cacheCreationTokens ?? 0)
  return {
    type: 'usage_update',
    model: input.model,
    usage: lastUsage,
    cumulative: {
      inputTokens: cumulative.inputTokens,
      outputTokens: cumulative.outputTokens,
      ...(cumulative.cacheReadTokens ? { cacheReadTokens: cumulative.cacheReadTokens } : {}),
      ...(cumulative.cacheCreationTokens ? { cacheCreationTokens: cumulative.cacheCreationTokens } : {}),
      ...(cumulative.reasoningTokens ? { reasoningTokens: cumulative.reasoningTokens } : {}),
    },
    durationMs: Math.max(0, input.roundCompletedAt - input.roundStartedAt),
    ...(input.roundFirstOutputAt === undefined ? {} : { ttftMs: Math.max(0, input.roundFirstOutputAt - input.roundStartedAt) }),
    ...(tokensPerSecond === undefined ? {} : { tokensPerSecond }),
    ...(lastUsage.cacheReadTokens !== undefined && cacheInput > 0 ? { cacheHitRate: lastUsage.cacheReadTokens / cacheInput } : {}),
  }
}

function buildDenyDetail(
  dependencies: TurnDependencies,
  request: TurnRequest,
  state: AgentState,
  effectiveCall: ToolCall,
  liveMode: PermissionMode,
  gate: PermissionGateOptions | undefined,
  blockPlanDelegation: boolean,
  planAcceptAll: boolean,
): string | undefined {
  const boundaryReason = dependencies.dataBoundary?.reason?.(effectiveCall, request.agentId)
  if (boundaryReason !== undefined) return boundaryReason
  const activeMode = currentInteractionMode(state, request.interactionMode)
  const readOnlyModeLabel = activeMode === 'researcher' ? 'Researcher mode' : 'Plan first'
  if (blockPlanDelegation) {
    return `${readOnlyModeLabel} with Accept all does not start agents. Continue using the available read-only tools.`
  }
  const refusedByPlan = planAcceptAll && permissionDisposition(effectiveCall, liveMode, dependencies.policy, request.agentId, gate) !== 'deny'
  if (!refusedByPlan) return undefined
  if (effectiveCall.function.name === 'TaskUpdateTool') {
    return `${readOnlyModeLabel} is read-only: TaskUpdateTool messages a running subagent and is not permitted here. Use TodoWriteTool to update your session checklist or ArtifactTool to write your plan.`
  }
  return activeMode === 'researcher'
    ? 'Researcher mode is read-only: this call could change files or state, so it was refused without asking. Continue with read-only tools, or switch to code mode to make changes.'
    : 'Plan first is read-only: this call could change files or state, so it was refused without asking. Continue with read-only tools, or leave plan mode to make changes.'
}

type ToolOutcome =
  | { readonly kind: 'success'; readonly context: ToolExecutionContext; readonly metadataWrites: Set<PropertyKey>; readonly output: string | undefined; readonly startedAt: number }
  | { readonly kind: 'failure'; readonly context: ToolExecutionContext; readonly metadataWrites: Set<PropertyKey>; readonly error: unknown; readonly startedAt: number }

async function executeToolGroup(
  group: readonly ToolDecision[],
  roundContext: ToolExecutionContext,
  toolContext: ToolExecutionContext,
  dependencies: TurnDependencies,
  request: TurnRequest,
  signal: AbortSignal | undefined,
): Promise<Array<ToolOutcome | undefined>> {
  const outcomes = await Promise.all(group.map(async (decision): Promise<ToolOutcome | undefined> => {
    if (decision.kind !== 'allowed') return undefined
    const effectiveCall = decision.effectiveCall
    const metadataWrites = new Set<PropertyKey>()
    const memberContext = group.length === 1
      ? roundContext
      : {
          ...roundContext,
          metadata: new Proxy({ ...toolContext.metadata }, {
            set(target, key, value) { metadataWrites.add(key); return Reflect.set(target, key, value) },
            deleteProperty(target, key) { metadataWrites.add(key); return Reflect.deleteProperty(target, key) },
            defineProperty(target, key, descriptor) { metadataWrites.add(key); return Reflect.defineProperty(target, key, descriptor) },
          }),
        }
    const memberSignal = capabilitiesFor(dependencies, request, effectiveCall).interruptBehavior === 'block' ? undefined : signal
    const startedAt = performance.now()
    try {
      const output = dependencies.toolExecutor
        ? await untilAborted(dependencies.toolExecutor.execute(effectiveCall, memberContext, memberSignal), memberSignal)
        : `Tool ${effectiveCall.function.name} is unavailable.`
      return { kind: 'success', context: memberContext, metadataWrites, output, startedAt }
    } catch (error) {
      return { kind: 'failure', context: memberContext, metadataWrites, error, startedAt }
    }
  }))
  if (group.length > 1) {
    for (const outcome of outcomes) {
      if (!outcome) continue
      for (const key of outcome.metadataWrites) {
        if (Object.hasOwn(outcome.context.metadata, key)) Reflect.set(toolContext.metadata, key, Reflect.get(outcome.context.metadata, key))
        else Reflect.deleteProperty(toolContext.metadata, key)
      }
    }
  }
  return outcomes
}

function currentInteractionMode(state: AgentState, initialMode: string | undefined): string {
  const liveMode = state.metadata.interaction_mode
  return typeof liveMode === 'string' && liveMode.trim() ? liveMode : initialMode ?? 'code'
}

type IncrementalTextEvent = Extract<StreamEvent, { readonly type: 'text' | 'thinking' }>

class ToolRoundTextDeduper {
  private candidate = ''
  private diverged = false
  private readonly pending: IncrementalTextEvent[] = []
  private suppressedPrefix = 0
  private readonly tail: string
  private readonly shortPrevious: boolean

  constructor(private readonly previous: string | undefined) {
    this.tail = previous === undefined ? '' : previous.slice(-MAX_TEXT_OVERLAP_WINDOW)
    this.shortPrevious = previous !== undefined && previous.length < MIN_PARTIAL_TEXT_OVERLAP
  }

  get passThrough(): boolean {
    return this.previous === undefined || this.diverged
  }

  push(event: IncrementalTextEvent): readonly IncrementalTextEvent[] {
    if (this.passThrough) return [event]
    this.pending.push(event)
    if (event.type === 'text') this.candidate += event.text
    if (this.isPossibleReplay()) return []
    this.diverged = true
    this.suppressedPrefix = this.computeOverlap()
    return stripTextEventPrefix(this.pending.splice(0), this.suppressedPrefix)
  }

  finish(): { readonly events: readonly IncrementalTextEvent[]; readonly suppressedPrefix: number } {
    if (!this.diverged && this.previous !== undefined) this.suppressedPrefix = this.computeOverlap()
    return { events: stripTextEventPrefix(this.pending.splice(0), this.suppressedPrefix), suppressedPrefix: this.suppressedPrefix }
  }

  private isPossibleReplay(): boolean {
    if (!this.candidate.length) return true
    if (this.shortPrevious) return this.candidate.length <= this.tail.length && this.tail.startsWith(this.candidate)
    const start = this.tail.indexOf(this.candidate)
    return start !== -1 && start + Math.max(MIN_PARTIAL_TEXT_OVERLAP, this.candidate.length) <= this.tail.length
  }

  private computeOverlap(): number {
    return textOverlap(this.tail, this.candidate)
  }
}

function textOverlap(previous: string | undefined, candidate: string): number {
  if (!previous || !candidate) return 0
  if (previous.length < MIN_PARTIAL_TEXT_OVERLAP) return candidate.startsWith(previous) ? previous.length : 0
  const match = longestPrefixSuffixMatch(candidate, previous.slice(-MAX_TEXT_OVERLAP_WINDOW))
  return match >= MIN_PARTIAL_TEXT_OVERLAP ? match : 0
}

function longestPrefixSuffixMatch(prefix: string, text: string): number {
  if (!prefix.length || !text.length) return 0
  const window = text.length > prefix.length ? text.slice(-prefix.length) : text
  const combined = `${prefix}\u0000${window}`
  const failure = new Int32Array(combined.length)
  for (let i = 1; i < combined.length; i += 1) {
    let len = failure[i - 1] ?? 0
    while (len > 0 && combined[i] !== combined[len]) len = failure[len - 1] ?? 0
    if (combined[i] === combined[len]) len += 1
    failure[i] = len
  }
  return Math.min(failure[combined.length - 1] ?? 0, prefix.length, window.length)
}

function stripTextEventPrefix(events: readonly IncrementalTextEvent[], count: number): IncrementalTextEvent[] {
  if (count === 0) return [...events]
  let remaining = count
  const visible: IncrementalTextEvent[] = []
  for (const event of events) {
    if (event.type === 'thinking' || remaining === 0) { visible.push(event); continue }
    if (event.text.length <= remaining) { remaining -= event.text.length; continue }
    visible.push({ type: 'text', text: event.text.slice(remaining) })
    remaining = 0
  }
  return visible
}

function appendAgentEventMessage(state: AgentState, events: readonly string[] | undefined): boolean {
  if (!events?.length) return false
  return appendInjection(state.messages, { events, kind: 'agent_events' }).status === 'ready'
}

function reportToolLoopBlock(
  dependencies: TurnDependencies,
  scopeIds: { readonly agentId?: string; readonly sessionId?: string },
  pattern: string,
  toolName: string,
  count: number,
): void {
  if (dependencies.auditToolLoopBlock === undefined) return
  try { dependencies.auditToolLoopBlock({ ...scopeIds, count, pattern, toolName }) } catch { /* observability only */ }
}

function normalizeIdenticalFailedToolCeiling(value: number | null | undefined): number | undefined {
  if (value === undefined) return DEFAULT_MAX_IDENTICAL_FAILED_TOOL_ROUNDS
  if (value === null || value <= 0) return undefined
  if (!Number.isSafeInteger(value)) throw new RangeError('maxIdenticalFailedToolRounds must be a safe integer')
  return value
}

function withPrivateContext(messages: readonly ChatMessage[], turnIndex: number, context: PrivateTurnContext): readonly ChatMessage[] {
  const projected = messages.slice()
  const prepend = (index: number, prefix: string | undefined): void => {
    const message = projected[index]
    if (!prefix || message?.role !== 'user') return
    const content: MessageContent = typeof message.content === 'string'
      ? `${prefix}\n\n${message.content}`
      : [{ type: 'text', text: `${prefix}\n\n` }, ...message.content]
    projected[index] = { ...message, content }
  }
  // Harness text, agent messages and compaction summaries are not the person's own words.
  const first = messages.findIndex(m => m.role === 'user' && m.origin === undefined && !m.xerxes_compaction_summary
    && m.xerxes_actor?.principal_kind !== 'agent')
  prepend(turnIndex, context.related)
  prepend(first >= 0 && first < turnIndex ? first : turnIndex, context.standing)
  return projected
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
  const ceiling = configuredMaxTokens(request) ?? maxTokensOverride
  const maxTokens = ceiling !== undefined && outputRoom !== undefined && outputRoom > 0
    ? ceiling === -1 ? Math.floor(outputRoom) : Math.min(ceiling, Math.floor(outputRoom))
    : ceiling
  return {
    model: request.model,
    messages: request.systemPromptRequestOnly && request.systemPrompt
      ? [{ role: 'system' as const, content: request.systemPrompt }, ...withoutXerxesAnnotations(messages)]
      : [...withoutXerxesAnnotations(messages)],
    ...(tools?.length ? { tools } : {}),
    ...(maxTokens !== undefined ? { maxTokens } : {}),
    ...(request.temperature !== undefined ? { temperature: request.temperature } : {}),
    ...(request.topK !== undefined ? { topK: request.topK } : {}),
    ...(request.systemSegments?.length ? { systemSegments: request.systemSegments } : {}),
    ...(request.sessionId ? { sessionId: request.sessionId } : {}),
    ...(request.serviceTier !== undefined ? { serviceTier: request.serviceTier } : {}),
    ...(request.querySource ? { querySource: request.querySource } : {}),
    ...(request.topP !== undefined ? { topP: request.topP } : {}),
    ...(request.minP !== undefined ? { minP: request.minP } : {}),
    ...(request.thinking !== undefined ? { thinking: request.thinking } : {}),
  }
}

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
    work.then(value => { settle(); resolve(value) }, error => { settle(); reject(error) })
  })
}

async function reduceContextSafely(
  reduce: ContextReducer,
  messages: readonly ChatMessage[],
  signal: AbortSignal | undefined,
  llm: LlmClient,
): Promise<{ readonly messages: ChatMessage[]; readonly failure?: undefined } | { readonly failure: string }> {
  let reduction: ContextReduction
  try { reduction = await reduce(messages, signal, llm) } catch (error) { return { failure: errorMessage(error) } }
  if (reduction.tokensFreed <= 0) return { failure: 'it freed no space' }
  return { messages: [...reduction.messages] }
}

function ensureSystemPrompt(messages: ChatMessage[], systemPrompt: string | undefined): void {
  if (!systemPrompt) return
  const index = messages.findIndex(m => m.role === 'system')
  if (index < 0) messages.unshift({ role: 'system', content: systemPrompt })
  else messages[index] = { role: 'system', content: systemPrompt }
}

function partitionToolCalls(
  calls: readonly ToolCall[],
  tools: readonly ToolDefinition[] | undefined,
): { readonly exposed: readonly ToolCall[]; readonly unconfigured: readonly ToolCall[] } {
  if (!calls.length) return { exposed: calls, unconfigured: calls }
  const exposedNames = new Set((tools ?? []).map(t => t.function.name))
  const exposed: ToolCall[] = []
  const unconfigured: ToolCall[] = []
  for (const call of calls) (exposedNames.has(call.function.name) ? exposed : unconfigured).push(call)
  return { exposed, unconfigured }
}

function hasModelOutput(delta: LlmDelta): boolean {
  return Boolean(delta.content || delta.thinking || delta.toolCalls?.length)
}

function mergeUsage(existing: TokenUsage | undefined, incoming: TokenUsage): TokenUsage {
  if (!existing) return incoming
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
  providerContent?: string,
  contextWindow?: number,
): void {
  const loadedNames = toolSearchLoadedNames(result.result)
  state.messages.push({
    role: 'tool',
    content: providerContent ?? result.result,
    name: result.name,
    tool_call_id: result.toolCallId,
    ...(loadedNames.length ? { added_tool_names: loadedNames } : {}),
  })
  if (isScreenshotToolResult(result.result)) supersedeScreenshotToolResults(state.messages, imageBudget(contextWindow))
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
}

/** On-disk check for verify-on-stop: absolute paths always, relative ones against the session's project root when known. */
function verifyEditOptions(state: AgentState): UnverifiedEditOptions {
  const root = [state.metadata.project_root, state.metadata.workspaceDir].find((v): v is string => typeof v === 'string' && v.trim() !== '')
  return { exists: existsSync, ...(root ? { root } : {}) }
}

/** Anthropic-style redacted reasoning arrives as a JSON signature `{type:'redacted_thinking',data}`. */
function redactedThinkingData(signature: string): string | undefined {
  if (!signature.startsWith('{')) return undefined
  try {
    const parsed: unknown = JSON.parse(signature)
    return isJsonObject(parsed) && parsed.type === 'redacted_thinking' && typeof parsed.data === 'string' ? parsed.data : undefined
  } catch { return undefined }
}

/**
 * Keep the ordered per-block reasoning only when a round produced more than one provider block; a single
 * block is fully described by `thinking`/`thinking_signature`, so legacy messages stay byte-identical.
 */
function roundThinkingBlocksField(closed: readonly ThinkingBlock[], open: string): { readonly thinking_blocks?: readonly ThinkingBlock[] } {
  const blocks = open ? [...closed, { thinking: open }] : closed
  return blocks.length > 1 ? { thinking_blocks: blocks } : {}
}

function makeToolResult(call: ToolCall, result: string, permitted: boolean, durationMs = 0): ToolResult {
  return { name: call.function.name, result, permitted, toolCallId: call.id, durationMs }
}

function cancelledToolResult(call: ToolCall): ToolResult {
  return makeToolResult(call, 'Cancelled before execution.', false)
}

function isAbortLikeError(error: unknown): boolean {
  return error instanceof Error && (error.name === 'AbortError' || error.name === 'InterruptedError' || error.name === 'InterruptRequestedError')
}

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

function defaultDelay(milliseconds: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) { reject(signal.reason); return }
    const onAbort = () => { clearTimeout(timer); reject(signal?.reason) }
    const timer = setTimeout(() => { signal?.removeEventListener('abort', onAbort); resolve() }, milliseconds)
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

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
  readonly hasExternalSignal: boolean
  readonly release: () => void
}

function linkAttemptSignal(signal: AbortSignal | undefined): AttemptSignal {
  const controller = new AbortController()
  if (signal === undefined) return { controller, hasExternalSignal: false, release: () => undefined }
  if (signal.aborted) {
    controller.abort(signal.reason)
    return { controller, hasExternalSignal: true, release: () => undefined }
  }
  const forward = () => controller.abort(signal.reason)
  signal.addEventListener('abort', forward, { once: true })
  return { controller, hasExternalSignal: true, release: () => signal.removeEventListener('abort', forward) }
}

/**
 * Wrap provider iteration with a single coarse inactivity watchdog and a single abort listener
 * per stream (zero per-delta timers, listeners, or Promise.race allocations).
 */
function watchProviderStream(
  stream: AsyncIterable<LlmDelta>,
  timeoutMs: number,
  attempt: AttemptSignal,
  firstTimeoutMs: number = timeoutMs,
): AsyncIterable<LlmDelta> {
  const finiteTimeout = Number.isFinite(timeoutMs) && timeoutMs > 0
  const finiteFirst = Number.isFinite(firstTimeoutMs) && firstTimeoutMs > 0
  if (!finiteTimeout && !finiteFirst && !attempt.hasExternalSignal) return stream
  return watchProviderStreamGuarded(stream, timeoutMs, attempt, firstTimeoutMs, finiteFirst)
}

async function* watchProviderStreamGuarded(
  stream: AsyncIterable<LlmDelta>,
  timeoutMs: number,
  attempt: AttemptSignal,
  firstTimeoutMs: number,
  finiteFirst: boolean,
): AsyncGenerator<LlmDelta> {
  const iterator = stream[Symbol.asyncIterator]()
  const signal = attempt.controller.signal
  const startedAt = performance.now()
  let firstChunk = true
  let awaitingFirstOutput = true
  let waiting = false
  let deadline = 0
  let currentBudgetMs = firstTimeoutMs
  let timer: ReturnType<typeof setTimeout> | undefined
  let timerTargetAt = 0
  let tripped = signal.aborted
  let tripError: unknown = signal.reason
  let activeReject: ((error: unknown) => void) | undefined

  const trip = (error: unknown): void => {
    if (tripped) return
    tripped = true
    tripError = error
    const reject = activeReject
    activeReject = undefined
    reject?.(error)
  }
  const onAbort = (): void => trip(signal.reason)
  if (!tripped) signal.addEventListener('abort', onAbort, { once: true })

  const onWatchdog = (): void => {
    timer = undefined
    timerTargetAt = 0
    if (!waiting || tripped) return
    const remaining = deadline - performance.now()
    if (remaining > 1) {
      timerTargetAt = deadline
      timer = setTimeout(onWatchdog, Math.ceil(remaining))
      return
    }
    const error = new StreamInactivityError(currentBudgetMs)
    attempt.controller.abort(error)
    trip(error)
  }

  const armWatchdog = (budgetMs: number): void => {
    if (!Number.isFinite(budgetMs) || budgetMs <= 0) {
      if (timer !== undefined) { clearTimeout(timer); timer = undefined; timerTargetAt = 0 }
      return
    }
    currentBudgetMs = budgetMs
    const target = performance.now() + budgetMs
    deadline = target
    if (timer === undefined || target < timerTargetAt) {
      if (timer !== undefined) clearTimeout(timer)
      timerTargetAt = target
      timer = setTimeout(onWatchdog, Math.ceil(budgetMs))
    }
  }

  try {
    while (true) {
      const budgetMs = firstChunk
        ? firstTimeoutMs
        : awaitingFirstOutput && finiteFirst
          ? Math.max(timeoutMs, Math.ceil(firstTimeoutMs - Math.max(0, performance.now() - startedAt)))
          : awaitingFirstOutput
            ? firstTimeoutMs
            : timeoutMs
      const pending = iterator.next()
      if (tripped) {
        void pending.catch(() => undefined)
        throw tripError
      }
      waiting = true
      armWatchdog(budgetMs)
      const result = await new Promise<IteratorResult<LlmDelta>>((resolve, reject) => {
        if (tripped) { void pending.catch(() => undefined); reject(tripError); return }
        activeReject = reject
        pending.then(
          value => { if (activeReject === reject) activeReject = undefined; resolve(value) },
          error => { if (activeReject === reject) activeReject = undefined; reject(error) },
        )
      })
      waiting = false
      firstChunk = false
      if (result.done) return
      if (awaitingFirstOutput && (hasModelOutput(result.value) || Boolean(result.value.finishReason))) {
        awaitingFirstOutput = false
      }
      yield result.value
    }
  } finally {
    waiting = false
    activeReject = undefined
    if (timer !== undefined) clearTimeout(timer)
    signal.removeEventListener('abort', onAbort)
    void iterator.return?.()?.catch(() => undefined)
  }
}

async function dispatchHook(hookRunner: HookRunner | undefined, point: HookPoint, payload: Record<string, unknown>): Promise<unknown> {
  if (hookRunner === undefined) return undefined
  try { return await hookRunner.run(point, payload) } catch { return undefined }
}

function hookMutation(result: unknown, current: unknown): unknown {
  if (Array.isArray(result)) {
    for (let i = result.length - 1; i >= 0; i -= 1) {
      if (result[i] !== undefined && result[i] !== null) return result[i]
    }
    return current
  }
  return result ?? current
}

function applyToolArgumentsMutation(call: ToolCall, mutated: unknown): ToolCall {
  if (!isJsonObject(mutated) || mutated === call.function.arguments) return call
  return { ...call, function: { ...call.function, arguments: mutated } }
}

function capabilitiesFor(
  dependencies: TurnDependencies,
  request: TurnRequest,
  call: ToolCall,
): { readonly concurrencySafe: boolean; readonly interruptBehavior: 'block' | 'cancel'; readonly readOnly?: boolean } {
  return dependencies.capabilities?.(call.function.name, request.agentId, call.function.arguments)
    ?? { concurrencySafe: false, interruptBehavior: 'cancel' }
}

function permissionGateOptions(dependencies: TurnDependencies, mode: PermissionMode): PermissionGateOptions | undefined {
  const runSafety = mode === 'auto' ? dependencies.runSafety : undefined
  if (dependencies.dataBoundary === undefined && runSafety === undefined) return undefined
  return {
    ...(dependencies.dataBoundary === undefined ? {} : { boundary: dependencies.dataBoundary }),
    ...(runSafety === undefined ? {} : { runSafety }),
  }
}
