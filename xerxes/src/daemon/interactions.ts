// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { PermissionRequest } from '../streaming/events.js'
import type { ComputerUseGate, PermissionBroker, PermissionDecision } from '../streaming/permissions.js'
import { PER_INVOCATION_APPROVAL_TOOLS, screenDeliveryNotice } from '../streaming/permissions.js'
import { ApprovalRecord, ApprovalScope, ApprovalStore, approvalArgumentsHash } from '../security/approvals.js'
import type { DaemonEvent } from './runtime.js'

export interface DaemonQuestion {
  readonly allowFreeform?: boolean; readonly options?: readonly string[]; readonly placeholder?: string
  readonly question: string; readonly questionId?: string; readonly toolCallId?: string
  /** Only model questions can be delegated. Sign-ins and outbound consent use this board too. */
  readonly delegable?: boolean
  readonly autoAnswer?: { readonly afterMs: number; readonly answer: string }
  /** It stands beside work that goes on: once `signal` aborts there is nothing left to ask, and every client takes the card away. */
  readonly withdrawable?: boolean
}
export interface DaemonAnswer { readonly answer: string; readonly auto: boolean; readonly answeredBy?: 'superagent' }
export interface DaemonInteractionBoardOptions { readonly approvalStore?: ApprovalStore; readonly onApprovalStoreError?: (error: unknown) => void }

interface PendingPermission {
  readonly onPlanRevision?: (feedback: string) => void
  readonly description: string; readonly abort: () => void; readonly argsHash: string
  readonly resolve: (decision: PermissionDecision) => void; readonly sessionId: string
  readonly signal: AbortSignal | undefined; readonly toolCallId: string; readonly toolName: string
  /** Asks whether a cloud model may read a file. The answer is kept by the data boundary and says nothing about the tool. */
  readonly sensitive?: true
}
interface PendingQuestion {
  readonly delegable: boolean
  readonly question: string; readonly allowFreeform: boolean; readonly abort: () => void
  readonly options: readonly string[]; readonly questionId: string; readonly resolve: (answer: DaemonAnswer) => void
  readonly sessionId: string; readonly signal: AbortSignal | undefined; readonly timer: ReturnType<typeof setTimeout> | undefined; readonly toolCallId: string
}

export class DaemonInteractionBoard {
  private readonly approvalStore: ApprovalStore | undefined
  private readonly approvedTools = new Map<string, Set<string>>()
  private readonly bindings = new Map<string, { readonly emit: (event: DaemonEvent) => void; readonly localOwner: boolean }>()
  private readonly onApprovalStoreError: (error: unknown) => void
  private readonly permissions = new Map<string, PendingPermission>()
  private readonly questions = new Map<string, PendingQuestion>()
  private sharedProbe: ((sessionId: string) => boolean) | undefined

  constructor(options: DaemonInteractionBoardOptions = {}) {
    this.approvalStore = options.approvalStore
    this.onApprovalStoreError = options.onApprovalStoreError ?? (() => undefined)
  }

  setSharedSessionProbe(probe: ((sessionId: string) => boolean) | undefined): void { this.sharedProbe = probe }
  private isShared(sessionId: string): boolean { return this.sharedProbe?.(sessionId) === true }
  pendingPermissionInfo(id: string): { readonly sessionId: string; readonly toolName: string; readonly toolCallId: string } | undefined { const p = this.permissions.get(id); return p ? { sessionId: p.sessionId, toolName: p.toolName, toolCallId: p.toolCallId } : undefined }
  pendingQuestionInfo(id: string): { readonly sessionId: string; readonly toolCallId: string } | undefined { const p = this.questions.get(id); return p ? { sessionId: p.sessionId, toolCallId: p.toolCallId } : undefined }
  pendingPermissionIds(): readonly string[] { return [...this.permissions.keys()] }
  pendingQuestionIds(): readonly string[] { return [...this.questions.keys()] }
  permissionBroker(sessionId: string): PermissionBroker { return { request: (req, signal, onRevision) => this.requestPermission(sessionId, req, signal, onRevision), isPending: id => this.permissions.get(id)?.sessionId === sessionId } }
  async ask(sessionId: string, request: DaemonQuestion, signal?: AbortSignal): Promise<string> { return (await this.askDetailed(sessionId, request, signal)).answer }

  /** A child cannot approve itself or inherit unattended access. The parent
   * displays the exact call; the one-shot grant belongs to the child only. */
  childComputerBroker(parent: string, child: string, gate: ComputerUseGate): PermissionBroker {
    const binding = this.bindings.get(parent)
    const board = this.permissionBroker(parent)
    return gate.broker({ request: (request, signal) => {
      if (!binding || request.toolCall.function.name !== 'computer_use') return Promise.resolve('reject')
      const answer = board.request(request, signal)
      const id = request.requestId, reason = screenDeliveryNotice(request.toolCall)
      if (board.isPending?.(id)) binding.emit({ type: 'approval_request', payload: {
        id, request_id: id, name: 'computer_use', action: 'computer_use', tool_name: 'computer_use', allow_permanent: false,
        ...(reason ? { reason: `Subagent ${child}: ${reason}` } : {}),
        description: `Subagent ${child}: ${request.description}`, inputs: request.inputs,
      } })
      return answer
    } }, child, () => binding?.localOwner && this.bindings.get(parent) === binding && !this.isShared(parent) ? 'prompt' : 'deny')
  }

  bind(sessionId: string, emit: (event: DaemonEvent) => void, localOwner = false): () => void {
    const binding = { emit, localOwner }
    this.bindings.set(sessionId, binding)
    return () => { if (this.bindings.get(sessionId) === binding) { this.bindings.delete(sessionId); this.endTurn(sessionId) } }
  }

  async askDetailed(sessionId: string, request: DaemonQuestion, signal?: AbortSignal): Promise<DaemonAnswer> {
    const binding = this.bindings.get(sessionId)
    if (!binding) throw new Error('User question requested outside an active daemon turn')
    const question = request.question.trim()
    if (!question) throw new TypeError('Question must not be empty')
    if (signal?.aborted) return { answer: '', auto: false }

    const requestId = crypto.randomUUID().replaceAll('-', ''), questionId = request.questionId?.trim() || 'answer'
    const options = [...(request.options ?? [])], allowFreeform = request.allowFreeform ?? true
    const needsConsent = isConsentQuestion(question, options)
    const delegable = request.delegable === true && !needsConsent
    const auto = needsConsent ? undefined : request.autoAnswer
    return new Promise(resolve => {
      const abort = () => {
        const open = this.questions.has(requestId)
        this.finishQuestion(requestId, '')
        if (open && request.withdrawable) (this.bindings.get(sessionId) ?? binding).emit({ type: 'question_response', payload: { id: requestId, answers: {}, withdrawn: true } })
      }
      const timer = auto && auto.afterMs > 0
        ? setTimeout(() => {
          if (!this.questions.has(requestId)) return
          this.finishQuestion(requestId, auto.answer, true)
          ;(this.bindings.get(sessionId) ?? binding).emit({ type: 'question_response', payload: { id: requestId, answers: { [questionId]: auto.answer }, auto: true } })
        }, auto.afterMs)
        : undefined
      this.questions.set(requestId, { question, delegable, abort, allowFreeform, options, questionId, resolve, sessionId, signal, timer, toolCallId: request.toolCallId ?? '' })
      signal?.addEventListener('abort', abort, { once: true })
      if (signal?.aborted) { abort(); return }
      binding.emit({
        type: 'question_request',
        payload: { id: requestId, tool_call_id: request.toolCallId ?? '', ...(delegable ? { can_delegate: true } : needsConsent && request.delegable ? { requires_consent: true } : {}), questions: [{ id: questionId, question, options: [...options], allow_free_form: allowFreeform, ...(request.placeholder?.trim() ? { placeholder: request.placeholder.trim() } : {}) }] },
      })
    })
  }

  delegatedQuestions(sessionId: string) {
    return [...this.questions].flatMap(([request_id, p]) =>
      p.sessionId === sessionId && p.delegable ? [{
        request_id, questions: [{ id: p.questionId, question: p.question, options: [...p.options], allow_free_form: p.allowFreeform }],
      }] : [])
  }

  pendingAttention(sessionId: string): { id: string; kind: 'approval' | 'question'; title: string }[] {
    return [
      ...[...this.permissions].filter(([, p]) => p.sessionId === sessionId).map(([id, p]) => ({ id, kind: 'approval' as const, title: (p.description || p.toolName).slice(0, 240) })),
      ...[...this.questions].filter(([, p]) => p.sessionId === sessionId).map(([id, p]) => ({ id, kind: 'question' as const, title: p.question.slice(0, 240) })),
    ]
  }

  respondPlan(sessionId: string, requestId: string, decision: 'continue' | 'revise', feedback?: string): boolean {
    const pending = this.permissions.get(requestId)
    if (!pending || pending.sessionId !== sessionId || pending.toolName !== 'ExitPlanModeTool' || this.isShared(sessionId)) return false
    if (decision === 'revise') {
      if (!feedback?.trim() || [...feedback].length > 2000 || !pending.onPlanRevision) return false
      pending.onPlanRevision(feedback)
    } else if (decision !== 'continue') return false
    this.finishPermission(requestId, decision === 'continue' ? 'approve' : 'reject')
    return true
  }

  respondPermission(requestId: string, response: string): boolean {
    const pending = this.permissions.get(requestId)
    if (!pending) return false
    const raw = pending.sensitive ? { decision: permissionResolution(response).decision } : permissionResolution(response)
    // Older clients may still offer session/always. Honor only this exact pending call.
    const parsed: { readonly decision: PermissionDecision; readonly scope?: ApprovalScope } = PER_INVOCATION_APPROVAL_TOOLS.has(pending.toolName) || /^(ExitPlanMode(Tool)?|SetInteractionModeTool)$/.test(pending.toolName)
      ? { decision: raw.decision === 'reject' ? 'reject' : 'approve' }
      : raw
    // Shared sessions cannot mint durable machine-wide ALWAYS grants.
    const resolution = this.isShared(pending.sessionId) && parsed.scope === ApprovalScope.ALWAYS ? { ...parsed, scope: ApprovalScope.SESSION } : parsed
    this.permissions.delete(requestId); pending.signal?.removeEventListener('abort', pending.abort)
    if (resolution.decision === 'approve_for_session' && !pending.sensitive) {
      const tools = this.approvedTools.get(pending.sessionId) ?? new Set<string>()
      tools.add(sessionGrantKey(resolution.scope ?? ApprovalScope.SESSION, pending.toolName, pending.argsHash))
      this.approvedTools.set(pending.sessionId, tools)
    }
    pending.resolve(resolution.decision)
    if (resolution.scope !== undefined && this.approvalStore !== undefined) {
      try { this.approvalStore.add(new ApprovalRecord({ toolName: pending.toolName, scope: resolution.scope, granted: resolution.decision !== 'reject', sessionId: pending.sessionId, argsHash: pending.argsHash })) }
      catch (error) { this.onApprovalStoreError(error) }
    }
    return true
  }

  respondQuestion(requestId: string, answers: Readonly<Record<string, string>>, delegatedSessionId?: string): boolean {
    const pending = this.questions.get(requestId)
    if (!pending || (delegatedSessionId !== undefined && (!pending.delegable || pending.sessionId !== delegatedSessionId))) return false
    if (!Object.hasOwn(answers, pending.questionId) || Object.keys(answers).length !== 1) return false
    const answer = answers[pending.questionId]
    if (typeof answer !== 'string' || !answer.trim() || (!pending.allowFreeform && !pending.options.includes(answer))) return false
    this.finishQuestion(requestId, answer, false, delegatedSessionId !== undefined)
    return true
  }

  cancelSession(sessionId: string): void { this.approvedTools.delete(sessionId); this.approvalStore?.clearSession(sessionId); this.endTurn(sessionId) }
  private endTurn(sessionId: string): void {
    for (const [id, p] of this.permissions) if (p.sessionId === sessionId) this.finishPermission(id, 'reject')
    for (const [id, p] of this.questions) if (p.sessionId === sessionId) this.finishQuestion(id, '')
  }

  private requestPermission(sessionId: string, request: PermissionRequest, signal?: AbortSignal, onPlanRevision?: (feedback: string) => void): Promise<PermissionDecision> {
    const toolName = request.toolCall.function.name, argsHash = approvalArgumentsHash(request.toolCall.function.arguments), shared = this.isShared(sessionId)
    const perInvocation = PER_INVOCATION_APPROVAL_TOOLS.has(toolName)
    if (perInvocation && !this.bindings.has(sessionId)) return Promise.resolve('reject')
    const freshDecision = request.sensitive !== undefined || perInvocation || /^(ExitPlanMode(Tool)?|SetInteractionModeTool)$/.test(toolName)
    let remembered: boolean | undefined, storeFailed = false
    try { if (!freshDecision) remembered = this.approvalStore?.check(toolName, sessionId, argsHash, shared ? { skipAlways: true } : {}) }
    catch (error) { this.onApprovalStoreError(error); storeFailed = true }
    if (remembered !== undefined) return Promise.resolve(remembered ? 'approve' : 'reject')
    if (!freshDecision && !storeFailed && this.hasSessionGrant(sessionId, toolName, argsHash, shared)) return Promise.resolve('approve')
    if (signal?.aborted) return Promise.resolve('reject')
    return new Promise(resolve => {
      const abort = () => this.finishPermission(request.requestId, 'reject')
      this.permissions.set(request.requestId, { description: request.description.slice(0, 240), abort, argsHash, resolve, sessionId, signal, toolCallId: request.toolCall.id, toolName, ...(request.sensitive ? { sensitive: true as const } : {}), ...(onPlanRevision ? { onPlanRevision } : {}) })
      signal?.addEventListener('abort', abort, { once: true })
      if (signal?.aborted) abort()
    })
  }

  private hasSessionGrant(sessionId: string, toolName: string, argsHash: string, shared = false): boolean {
    const granted = this.approvedTools.get(sessionId)
    return Boolean(granted && (granted.has(sessionGrantKey(ApprovalScope.SESSION, toolName, argsHash)) || (!shared && granted.has(sessionGrantKey(ApprovalScope.ALWAYS, toolName, argsHash)))))
  }
  private finishPermission(requestId: string, decision: PermissionDecision): void {
    const p = this.permissions.get(requestId)
    if (!p) return
    this.permissions.delete(requestId); p.signal?.removeEventListener('abort', p.abort); p.resolve(decision)
  }
  private finishQuestion(requestId: string, answer: string, auto = false, delegated = false): void {
    const p = this.questions.get(requestId)
    if (!p) return
    this.questions.delete(requestId); if (p.timer !== undefined) clearTimeout(p.timer); p.signal?.removeEventListener('abort', p.abort); p.resolve({ answer, auto, ...(delegated ? { answeredBy: 'superagent' as const } : {}) })
  }
}

/**
 * A native model can phrase a screen takeover as a normal choice. A recommendation, a timeout
 * or an earlier answer cannot grant access to the owner's device.
 */
export const isConsentQuestion = (question: string, options: readonly string[] = []): boolean => [question, ...options].some(text =>
  /\b(?:take (?:over|control of)|control|record|share|capture|access) (?:your |my |the |this |a )?(?:screen|desktop|computer|mac)\b|\bscreen (?:recording|sharing|access|control)\b/i.test(text))

const sessionGrantKey = (scope: ApprovalScope, toolName: string, argsHash: string): string => `${scope}\0${toolName}\0${argsHash}`
function permissionResolution(response: string): { readonly decision: PermissionDecision; readonly scope?: ApprovalScope } {
  const v = response.trim().toLowerCase()
  if (v === 'approve_for_session' || v === 'always') return { decision: 'approve_for_session', scope: v === 'always' ? ApprovalScope.ALWAYS : ApprovalScope.SESSION }
  return { decision: v === 'approve' || v === 'allow' ? 'approve' : 'reject' }
}
