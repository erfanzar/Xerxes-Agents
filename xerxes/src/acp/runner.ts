// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mergePersistedSubagentSnapshots } from '../agents/subagentPersistence.js'
import { hasSessionStart, withSessionStart } from '../context/sessionStart.js'
import { errorMessage } from '../core/parse.js'
import type { SubagentTurnCoordinator } from '../daemon/subagentCoordinator.js'
import { formatSubagentResults } from '../daemon/turnRunner.js'
import type { ToolExecutor } from '../executors/toolRegistry.js'
import type { HookRunner } from '../extensions/hooks.js'
import type { LlmClient } from '../llms/client.js'
import type { RecoverEngine } from '../local/engineRecovery.js'
import type { SpawnedAgentSnapshot } from '../operators/subagents.js'
import { runCascadingTurn, type CascadeStep, type CascadingTurnOptions } from '../runtime/cascade.js'
import { EditFeedback } from '../runtime/editFeedback.js'
import type { ReplyBudget } from '../runtime/replyBudget.js'
import { localDay } from '../runtime/leanPrompt.js'
import { renderFindings } from '../runtime/resultChecks.js'
import type { RunSafety } from '../runtime/runSafety.js'
import { withActiveSession } from '../runtime/sessionContext.js'
import { withSavedImages } from '../runtime/sessionScratch.js'
import { createAgentState, type AgentState, type PermissionRequest } from '../streaming/events.js'
import { runTurn } from '../streaming/loop.js'
import { DEFAULT_PERMISSION_MODE, type PermissionBroker, type PermissionDecision, type PermissionMode, type ToolPolicy } from '../streaming/permissions.js'
import type { ToolDefinition } from '../types/toolCalls.js'
import { toAcpEvent } from './events.js'
import { routePermission, type AcpPermissionBoard } from './permissions.js'
import type { AcpSession } from './session.js'
import { shortId } from './shared.js'
import type { AcpEventEmitter, AcpModelInfo, AcpPromptRequest } from './types.js'

export interface AcpAgentRunnerOptions {
  readonly agentId?: string; readonly cascadeFor?: (sessionId: string, cwd: string) => Pick<CascadingTurnOptions, 'hooks'> | undefined
  readonly createEditFeedback?: (cwd: string) => EditFeedback; readonly defaultPermissionMode?: PermissionMode
  /** Git state for a session's start snapshot; without it the runner adds no snapshot. */
  readonly gitInfoForCwd?: (cwd: string) => Promise<string>
  readonly hookRunnerForCwd?: (cwd: string) => HookRunner | undefined; readonly llm: LlmClient
  readonly maxNetworkRetries?: number; readonly maxTokens?: number; readonly model: string
  readonly modelListProvider?: () => readonly AcpModelInfo[]; readonly policy?: ToolPolicy
  readonly recoverEngineFor?: (model: string) => RecoverEngine | undefined; readonly replyBudgetFor?: (model: string) => ReplyBudget | null
  readonly runSafetyFor?: (sessionId: string, cwd: string) => Promise<RunSafety | undefined>
  /** The session's private folder for temporary files and saved images. */
  readonly scratchFor?: (sessionId: string) => string | undefined
  readonly subagentCoordinator?: SubagentTurnCoordinator; readonly systemPrompt?: string; readonly temperature?: number
  readonly toolExecutor?: ToolExecutor; readonly tools?: readonly ToolDefinition[]; readonly topK?: number; readonly topP?: number; readonly minP?: number
}

interface ActivePrompt { readonly controller: AbortController; readonly emit: AcpEventEmitter; readonly session: AcpSession }
interface PendingQuestion { readonly abortHandler: () => void; readonly question: string; readonly resolve: (answer: string) => void; readonly sessionId: string; readonly signal: AbortSignal }

/** Drive the portable TypeScript agent loop for ACP sessions. */
export class AcpAgentRunner {
  private readonly activePrompts = new Map<string, ActivePrompt>()
  private permissionBoard: AcpPermissionBoard | undefined
  private readonly questions = new Map<string, PendingQuestion>()
  private readonly states = new Map<string, AgentState>()

  constructor(private readonly options: AcpAgentRunnerOptions) {}

  cancel(sessionId: string): boolean {
    const active = this.activePrompts.get(sessionId)
    if (!active) return false
    active.session.cancelled = true
    active.controller.abort(new Error('ACP prompt cancelled'))
    this.permissionBoard?.dropSession(sessionId)
    this.resolveQuestionsForSession(sessionId, '')
    return true
  }

  listModels(): readonly AcpModelInfo[] { return [...(this.options.modelListProvider?.() ?? [{ id: this.options.model, name: this.options.model }])] }
  listTools(): readonly ToolDefinition[] { return [...(this.options.tools ?? [])] }
  pendingQuestions(): readonly Record<string, unknown>[] {
    return [...this.questions.entries()].map(([input_id, q]) => ({ input_id, session_id: q.sessionId, question: q.question }))
  }
  resetSession(sessionId: string): void {
    this.states.delete(sessionId); this.permissionBoard?.dropSession(sessionId); this.resolveQuestionsForSession(sessionId, '')
  }
  respondQuestion(inputId: string, answer: string): Record<string, boolean> {
    const q = this.questions.get(inputId)
    if (!q) return { ok: false }
    this.questions.delete(inputId); q.signal.removeEventListener('abort', q.abortHandler); q.resolve(answer)
    return { ok: true }
  }
  setPermissionBoard(board: AcpPermissionBoard): void { this.permissionBoard = board }
  stateFor(sessionId: string): AgentState | undefined { return this.states.get(sessionId) }

  /** Run one streamed ACP prompt and return the final token/model summary. */
  async runPrompt(request: AcpPromptRequest): Promise<Record<string, unknown>> {
    const { session } = request
    if (this.activePrompts.has(session.sessionId)) return { ok: false, error: `prompt already active for session: ${session.sessionId}` }
    if (session.cancelled) {
      session.cancelled = false
      return { ok: false, cancelled: true, error: `prompt cancelled before it started for session: ${session.sessionId}` }
    }
    const controller = new AbortController(), emit = request.emit ?? (() => undefined)
    this.activePrompts.set(session.sessionId, { session, controller, emit })
    const known = this.states.get(session.sessionId), state = known ?? createAgentState()
    this.states.set(session.sessionId, state)
    const opts = this.options, model = session.modelOverride ?? opts.model
    const rawMode = session.metadata.permission_mode ?? session.metadata.permissionMode
    const permissionMode: PermissionMode = rawMode === 'accept-all' || rawMode === 'auto' || rawMode === 'manual' || rawMode === 'plan'
      ? rawMode : (opts.defaultPermissionMode ?? DEFAULT_PERMISSION_MODE)
    state.metadata.permission_mode = permissionMode
    const recoverEngine = opts.recoverEngineFor?.(model), summary: Record<string, unknown> = { ok: true, cancelled: false }
    const subagentCohort = opts.subagentCoordinator?.begin(session.sessionId)
    let pendingAgentEventSnapshots: readonly SpawnedAgentSnapshot[] = []
    const feedback = opts.createEditFeedback?.(session.cwd)
    const executor = opts.toolExecutor && feedback ? feedback.wrap(opts.toolExecutor) : opts.toolExecutor
    const hookRunner = opts.hookRunnerForCwd?.(session.cwd)
    if (!known) hookRunner?.startSession(session.sessionId, { cwd: session.cwd, resumed: false })

    try {
      const permissionBroker: PermissionBroker = {
        request: (perm, sig) => this.resolvePermission(session, perm, emit, sig ? AbortSignal.any([controller.signal, sig]) : controller.signal),
      }
      let runSafety: RunSafety | undefined
      const cascadeReports: string[] = []
      try { runSafety = await opts.runSafetyFor?.(session.sessionId, session.cwd) }
      catch (err) { cascadeReports.push(`The safety floor did not start, so writes and commands ask: ${errorMessage(err)}\n\n`) }
      if (controller.signal.aborted || session.cancelled) return { ok: true, cancelled: true }

      const configured = opts.cascadeFor?.(session.sessionId, session.cwd)
      const cascade = configured && runSafety && permissionMode !== 'accept-all'
        ? { hooks: { ...configured.hooks, inputFindings: () => runSafety.inputFindings() } } : configured
      const reportStep = (step: CascadeStep): void => {
        const lines = [
          ...(step.findings.length ? [renderFindings(step.findings)] : []),
          ...(step.escalation ? [step.escalation.message] : []),
          ...(step.advisor?.answered === true ? ['Escalation: the advisor answered; the model retries with its advice.'] : []),
          ...(step.advisor?.answered === false ? [`Advisor consult failed: ${step.advisor.error}`] : []),
        ]
        if (lines.length) cascadeReports.push(`\n\n${lines.join('\n')}\n\n`)
      }
      const git = opts.gitInfoForCwd && !hasSessionStart(state.messages) ? await opts.gitInfoForCwd(session.cwd).catch(() => '') : ''
      const scratch = opts.scratchFor?.(session.sessionId)
      const userMessage = opts.gitInfoForCwd ? withSessionStart(request.text, state.messages, localDay(new Date()), git, scratch) : request.text
      const turnReq: Parameters<typeof runTurn>[0] = {
        model, state, userMessage, ...(userMessage === request.text ? {} : { userDisplayText: request.text }), sessionId: session.sessionId, permissionMode,
        ...(opts.agentId ? { agentId: opts.agentId } : {}), ...(opts.maxTokens !== undefined ? { maxTokens: opts.maxTokens } : {}),
        ...(opts.systemPrompt ? { systemPrompt: opts.systemPrompt } : {}), ...(opts.temperature !== undefined ? { temperature: opts.temperature } : {}),
        ...(opts.tools ? { tools: opts.tools } : {}), ...(opts.topK !== undefined ? { topK: opts.topK } : {}),
        ...(opts.topP !== undefined ? { topP: opts.topP } : {}), ...(opts.minP !== undefined ? { minP: opts.minP } : {}), ...(opts.replyBudgetFor ? { replyBudget: opts.replyBudgetFor(model) } : {}),
      }
      const turnDeps: Parameters<typeof runTurn>[1] = {
        llm: opts.llm, permissionBroker,
        ...(scratch ? { persistToolResult: (_name: string, content: string) => withSavedImages(content, scratch) } : {}),
        ...(subagentCohort ? {
          awaitAgentEvents: async sig => {
            pendingAgentEventSnapshots = await subagentCohort.waitForResults(sig)
            mergePersistedSubagentSnapshots(state.metadata, pendingAgentEventSnapshots)
            return formatSubagentResults(pendingAgentEventSnapshots)
          },
          acknowledgeAgentEvents: () => {
            if (!pendingAgentEventSnapshots.length) return
            opts.subagentCoordinator?.consume(pendingAgentEventSnapshots); pendingAgentEventSnapshots = []
          },
        } : {}),
        ...(hookRunner ? { hookRunner } : {}), ...(opts.maxNetworkRetries === undefined ? {} : { maxNetworkRetries: opts.maxNetworkRetries }),
        ...(runSafety ? { runSafety } : {}), ...(recoverEngine ? { recoverEngine } : {}),
        ...(opts.policy ? { policy: opts.policy } : {}), ...(executor ? { toolExecutor: executor } : {}),
      }
      const stream = cascade
        ? runCascadingTurn(turnReq, turnDeps, { hooks: cascade.hooks, projectRoot: session.cwd, onStep: reportStep }, controller.signal)
        : runTurn(turnReq, turnDeps, controller.signal)
      for await (const event of withActiveSession(session, stream)) {
        for (const text of cascadeReports.splice(0)) await emit(toAcpEvent({ type: 'text', text }).toWire())
        if (event.type === 'permission_request' || event.type === 'provider_wait') continue
        if (event.type === 'turn_done' && feedback && !controller.signal.aborted) {
          const report = await feedback.report(controller.signal)
          if (report) { state.messages.push({ role: 'user', content: report }); await emit(toAcpEvent({ type: 'text', text: `\n\n${report}` }).toWire()) }
        }
        await emit(toAcpEvent(event).toWire())
        if (event.type === 'turn_done') {
          summary.input_tokens = event.usage.inputTokens; summary.output_tokens = event.usage.outputTokens
          summary.tool_calls_count = event.toolCallsCount; summary.model = event.model
        }
      }
      for (const text of cascadeReports.splice(0)) await emit(toAcpEvent({ type: 'text', text }).toWire())
    } catch (error) {
      return { ok: false, error: errorMessage(error), cancelled: session.cancelled || controller.signal.aborted }
    } finally {
      session.cancelled = false; subagentCohort?.close()
      this.activePrompts.delete(session.sessionId); this.resolveQuestionsForSession(session.sessionId, '')
    }
    summary.cancelled = controller.signal.aborted
    return summary
  }

  /** Surface a tool's question to the ACP client and await its answer. */
  async askUserQuestion(sessionId: string, question: string): Promise<string> {
    const active = this.activePrompts.get(sessionId)
    if (!active) throw new Error('AskUserQuestion called outside an active ACP turn')
    if (active.controller.signal.aborted || active.session.cancelled) return ''
    const inputId = shortId()
    return new Promise<string>((resolve, reject) => {
      const abortHandler = () => { this.questions.delete(inputId); resolve('') }
      this.questions.set(inputId, { sessionId, question, resolve, abortHandler, signal: active.controller.signal })
      active.controller.signal.addEventListener('abort', abortHandler, { once: true })
      if (active.controller.signal.aborted) { abortHandler(); return }
      void Promise.resolve(active.emit({ kind: 'input_request', input_id: inputId, session_id: sessionId, question })).catch(err => {
        this.questions.delete(inputId); active.controller.signal.removeEventListener('abort', abortHandler); reject(err)
      })
    })
  }

  private async resolvePermission(session: AcpSession, permission: PermissionRequest, emit: AcpEventEmitter, signal?: AbortSignal): Promise<PermissionDecision> {
    const req = routePermission({ sessionId: session.sessionId, toolName: permission.toolCall.function.name, description: permission.description, inputs: permission.inputs })
    const wire = { kind: 'permission_request', permission_id: req.id, session_id: session.sessionId, tool_name: req.toolName, description: req.description, inputs: req.inputs }
    const board = this.permissionBoard
    if (!board) { await emit(wire); return 'reject' }
    board.submit(req)
    try {
      await emit(wire)
      return (await board.awaitDecision(req, signal)) && !session.cancelled && !signal?.aborted ? 'approve' : 'reject'
    } finally { board.drop(req.id) }
  }

  private resolveQuestionsForSession(sessionId: string, answer: string): void {
    for (const [id, q] of this.questions) {
      if (q.sessionId !== sessionId) continue
      this.questions.delete(id); q.signal.removeEventListener('abort', q.abortHandler); q.resolve(answer)
    }
  }
}
