// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { DaemonEvent, DaemonRuntime } from '../src/daemon/runtime.js'
import { errorMessage, positiveInteger, requiredText } from './cliCommon.js'
import type {
  EvaluationEvent,
  EvaluationSessionPort,
  EvaluationStartRequest,
  EvaluationStartResult,
  EvaluationSubmitRequest,
} from './types.js'

export interface DaemonEvaluationSessionPortOptions {
  readonly approve?: (requestId: string) => Promise<void>
  readonly sessionKeyPrefix?: string
}

/** Bridges the native daemon event stream into the playground's provider-neutral transport. */
export class DaemonEvaluationSessionPort implements EvaluationSessionPort {
  private readonly approveHandler: ((requestId: string) => Promise<void>) | undefined
  private readonly sessionKeyPrefix: string
  private activeSessionKey = ''
  private closed = false
  private readonly sessionKeys = new Set<string>()
  private startRequest: EvaluationStartRequest | undefined

  constructor(private readonly runtime: DaemonRuntime, options: DaemonEvaluationSessionPortOptions = {}) {
    this.approveHandler = options.approve
    this.sessionKeyPrefix = requiredText(options.sessionKeyPrefix ?? 'evaluation', 'sessionKeyPrefix')
  }

  async approve(requestId: string): Promise<void> {
    if (!this.approveHandler) throw new Error('The evaluation runtime requested approval; configure DaemonEvaluationSessionPortOptions.approve.')
    await this.approveHandler(requiredText(requestId, 'requestId'))
  }

  async close(): Promise<void> {
    if (this.closed) return
    this.closed = true
    for (const key of this.sessionKeys) { this.runtime.cancelTurn(key); this.runtime.evictSession(key) }
    this.sessionKeys.clear()
  }

  async reset(): Promise<void> {
    this.assertStarted()
    if (this.activeSessionKey) this.runtime.cancelTurn(this.activeSessionKey)
    await this.openFreshSession()
  }

  async start(request: EvaluationStartRequest): Promise<EvaluationStartResult> {
    if (this.closed) throw new Error('The evaluation session port is closed')
    if (this.startRequest !== undefined) throw new Error('The evaluation session port has already started')
    this.startRequest = request
    this.runtime.reload({ permission_mode: 'accept-all' })
    const session = await this.openFreshSession()
    return session.model ? { model: session.model } : {}
  }

  submit(request: EvaluationSubmitRequest): AsyncIterable<EvaluationEvent> {
    this.assertStarted()
    requiredText(request.prompt, 'prompt')
    positiveInteger(request.timeoutMs, 'timeoutMs')
    return this.events(request)
  }

  private async *events(request: EvaluationSubmitRequest): AsyncGenerator<EvaluationEvent> {
    const sessionKey = this.activeSessionKey
    const pending: EvaluationEvent[] = []
    let completed = false, ended = false
    let wake: (() => void) | undefined
    const notify = (): void => { const cur = wake; wake = undefined; cur?.() }
    const enqueue = (event: EvaluationEvent): void => { if (event.type === 'turn_end') ended = true; pending.push(event); notify() }
    const cancel = (): void => { if (!ended) this.runtime.cancelTurn(sessionKey) }
    request.signal.addEventListener('abort', cancel, { once: true })
    if (request.signal.aborted) cancel()

    void this.runtime.submitTurn(sessionKey, request.prompt, e => {
      const mapped = evaluationEventFromDaemon(e)
      if (mapped !== undefined) enqueue(mapped)
    }).then(
      () => { completed = true; if (!ended) enqueue({ type: 'turn_end' }); notify() },
      error => {
        completed = true
        enqueue({ type: 'notification', severity: 'error', title: undefined, body: `Native daemon evaluation failed: ${errorMessage(error)}` })
        if (!ended) enqueue({ type: 'turn_end' })
        notify()
      },
    )

    try {
      while (!completed || pending.length) {
        const event = pending.shift()
        if (event !== undefined) { yield event; continue }
        await new Promise<void>(r => { wake = r })
      }
    } finally {
      request.signal.removeEventListener('abort', cancel)
      if (!ended) cancel()
    }
  }

  private async openFreshSession(): Promise<Awaited<ReturnType<DaemonRuntime['openSession']>>> {
    const request = this.startRequest
    if (request === undefined) throw new Error('The evaluation session port has not started')
    const sessionKey = `${this.sessionKeyPrefix}:${process.pid}:${crypto.randomUUID()}`
    const session = await this.runtime.openSession(sessionKey, undefined, { cwd: request.workspaceDirectory })
    this.activeSessionKey = sessionKey
    this.sessionKeys.add(sessionKey)
    return session
  }

  private assertStarted(): void {
    if (this.closed) throw new Error('The evaluation session port is closed')
    if (this.startRequest === undefined) throw new Error('The evaluation session port has not started')
  }
}

const str = (v: unknown): string => (typeof v === 'string' ? v.trim() : '')
const optStr = (v: unknown): string | undefined => str(v) || undefined
const severity = (v: unknown): 'debug' | 'error' | 'info' | 'warning' | undefined =>
  v === 'debug' || v === 'error' || v === 'info' || v === 'warning' ? v : undefined

function evaluationEventFromDaemon(event: DaemonEvent): EvaluationEvent | undefined {
  switch (event.type) {
    case 'text_part': {
      const text = typeof event.payload.text === 'string' ? event.payload.text : ''
      return text.length > 0 ? { type: 'text', text } : undefined
    }
    case 'tool_call': { const name = str(event.payload.name); return name ? { type: 'tool_call', name } : undefined }
    case 'approval_request': { const id = str(event.payload.request_id) || str(event.payload.id); return id ? { type: 'approval_request', id } : undefined }
    case 'status_update': {
      const n = event.payload.context_tokens
      return { type: 'status', contextTokens: typeof n === 'number' && Number.isFinite(n) && n >= 0 ? n : undefined }
    }
    case 'notification':
      return {
        type: 'notification',
        severity: severity(event.payload.severity) ?? severity(event.payload.level) ?? 'info',
        title: optStr(event.payload.title),
        body: optStr(event.payload.body) ?? optStr(event.payload.message),
      }
    case 'turn_end': return { type: 'turn_end' }
    default: return undefined
  }
}
