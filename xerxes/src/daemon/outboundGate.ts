// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { CompletionRequest, LlmClient, LlmCompletion } from '../llms/client.js'
import { DataBoundaryError, type DataTrust, type OutboundGate, type OutboundPurpose, type OutboundRequestSummary } from '../security/boundaryTypes.js'

export interface OutboundGateContext {
  readonly gate: OutboundGate; readonly trust: DataTrust; readonly provider: string
  readonly purpose?: OutboundPurpose; readonly sessionId?: string; readonly agentId?: string
}

export const OUTBOUND_SEND = 'Send'
export const OUTBOUND_DENY = 'Deny'

export type AskPort = (
  sessionId: string,
  question: { readonly question: string; readonly options: readonly string[]; readonly allowFreeform: boolean },
  signal?: AbortSignal,
) => Promise<string>

export const outboundText = (request: CompletionRequest): string =>
  JSON.stringify({ messages: request.messages, tools: request.tools ?? [] })

export function outboundSummary(request: CompletionRequest, context: OutboundGateContext): OutboundRequestSummary {
  const text = outboundText(request)
  return {
    provider: context.provider, model: request.model, trust: context.trust,
    purpose: request.querySource === 'compaction' ? 'compaction' : context.purpose ?? 'turn',
    ...(context.sessionId === undefined ? {} : { sessionId: context.sessionId }),
    ...(context.agentId === undefined ? {} : { agentId: context.agentId }),
    text, bytes: Buffer.byteLength(text, 'utf8'),
  }
}

async function admit(request: CompletionRequest, context: OutboundGateContext, signal?: AbortSignal): Promise<void> {
  const verdict = await context.gate.check(outboundSummary(request, context), signal)
  if (!verdict.allow) throw new DataBoundaryError('DATA_BOUNDARY_DENIED', `Data boundary: ${verdict.reason}`)
}

export function gateLlmClient(llm: LlmClient, context: OutboundGateContext | undefined): LlmClient {
  if (context === undefined) return llm
  return {
    async *stream(request, signal) { await admit(request, context, signal); yield* llm.stream(request, signal) },
    ...(llm.complete ? { complete: async (request: CompletionRequest, signal?: AbortSignal): Promise<LlmCompletion> => { await admit(request, context, signal); return llm.complete!(request, signal) } } : {}),
    ...(llm.close ? { close: () => llm.close!() } : {}),
    ...(llm.authFingerprint ? { authFingerprint: (signal?: AbortSignal) => llm.authFingerprint!(signal) } : {}),
  }
}

export function outboundApprovalPort(ask: AskPort): (summary: OutboundRequestSummary, signal?: AbortSignal) => Promise<boolean> {
  return async (summary, signal) => {
    if (!summary.sessionId) return false
    const answer = await ask(summary.sessionId, {
      question: `Send ${(summary.bytes / 1024).toFixed(1)} KiB of this conversation (${summary.purpose}) to ${summary.provider}/${summary.model}? It is a cloud provider; the data boundary asks before anything leaves this machine.`,
      options: [OUTBOUND_SEND, OUTBOUND_DENY], allowFreeform: false,
    }, signal)
    return answer.trim() === OUTBOUND_SEND
  }
}

export const ESCALATION_SEND = 'Send to cloud'
export const ESCALATION_ALLOW_TASK = 'Allow for this task'
export const ESCALATION_KEEP_LOCAL = 'Keep it local'

/** The person's answer to an escalation card. */
export type EscalationAnswer = 'send' | 'allow_task' | 'keep_local'

/** Asks before work moves from the local model to a cloud model. */
export type EscalationApprover = (summary: OutboundRequestSummary, signal?: AbortSignal) => Promise<EscalationAnswer>

/**
 * Card for escalating to the cloud: send this once, allow it for the rest of
 * the task, or keep the task local. Anything but an explicit send or allow (a
 * dismissed card, an aborted turn, no turn to ask in) keeps it local.
 */
export function escalationApprovalPort(ask: AskPort): EscalationApprover {
  return async (summary, signal) => {
    if (!summary.sessionId) return 'keep_local'
    const kib = (summary.bytes / 1024).toFixed(1)
    let answer: string
    try {
      answer = await ask(summary.sessionId, {
        question: `Escalate to the cloud? The local model wants help from ${summary.provider}/${summary.model}, a cloud model: ${kib} KiB of this task would leave this machine. Nothing is sent unless you allow it.`,
        options: [ESCALATION_SEND, ESCALATION_ALLOW_TASK, ESCALATION_KEEP_LOCAL],
        allowFreeform: false,
      }, signal)
    } catch {
      // No active turn to show the card in: nobody said yes.
      return 'keep_local'
    }
    switch (answer.trim()) {
      case ESCALATION_SEND: return 'send'
      case ESCALATION_ALLOW_TASK: return 'allow_task'
      default: return 'keep_local'
    }
  }
}
