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

/** A revocable surface may only shrink. Check it again after asynchronous
 * approval and admit the exact reduced payload, never the stale original. */
export function gateLlmClient(llm: LlmClient, context: OutboundGateContext | undefined, narrow?: (request: CompletionRequest) => CompletionRequest): LlmClient {
  if (!context && !narrow) return llm
  const approved = async (input: CompletionRequest, signal?: AbortSignal): Promise<CompletionRequest> => {
    const request = narrow?.(input) ?? input
    if (!context) return request
    await admit(request, context, signal)
    const current = narrow?.(request) ?? request
    if (current !== request) await admit(current, context, signal)
    return current
  }
  return {
    async *stream(request, signal) { yield* llm.stream(await approved(request, signal), signal) },
    ...(llm.complete ? { complete: async (request: CompletionRequest, signal?: AbortSignal): Promise<LlmCompletion> => llm.complete!(await approved(request, signal), signal) } : {}),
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
