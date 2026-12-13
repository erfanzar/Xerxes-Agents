// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { asRecord, errorMessage, stringValue } from '../core/parse.js'
import { AcpServer } from './server.js'
import { readStreamLines } from './shared.js'
import { ACP_JSON_RPC_ERRORS, acpJsonRpcFailure, acpJsonRpcSuccess, isAcpJsonRpcId, isAcpRecord, type AcpJsonRpcId } from './types.js'

export type AcpStdioWriter = (line: string) => void | Promise<void>

/** Matches the daemon socket frame cap: one NDJSON frame may not exceed 16 MiB. */
export const MAX_ACP_FRAME_BYTES = 16 * 1024 * 1024

/** Incrementally accounts for bytes in the current NDJSON frame. */
export class AcpFrameByteCounter {
  private currentBytes = 0
  private stickyExceeded = false
  private scannedBytes = 0

  constructor(private readonly maxBytes = MAX_ACP_FRAME_BYTES) {}

  append(chunk: Uint8Array): void {
    for (const byte of chunk) {
      this.scannedBytes += 1
      if (byte === 0x0a) this.currentBytes = 0
      else if ((this.currentBytes += 1) > this.maxBytes) this.stickyExceeded = true
    }
  }

  get exceedsLimit(): boolean { return this.stickyExceeded || this.currentBytes > this.maxBytes }
  get bytesScanned(): number { return this.scannedBytes }
}

interface ParsedRequest { readonly canReply: boolean; readonly id: AcpJsonRpcId; readonly method: string; readonly params: Record<string, unknown> }
type Sender = (frame: unknown) => Promise<void>

const OVERSIZE_MSG = `frame exceeds maximum size of ${MAX_ACP_FRAME_BYTES} bytes`

/** Newline-delimited JSON-RPC 2.0 transport for an ACP server. */
export class StdioJsonRpcServer {
  private readonly promptShutdown = new AbortController()
  private readonly workers = new Set<Promise<void>>()
  private running = true
  private writeQueue: Promise<void> = Promise.resolve()

  constructor(private readonly server: AcpServer) {}

  async serve(input: ReadableStream<Uint8Array>, write: AcpStdioWriter): Promise<void> {
    const send: Sender = frame => {
      const sent = this.writeQueue.then(() => write(`${JSON.stringify(frame)}\n`)).then(() => undefined)
      this.writeQueue = sent.catch(() => undefined)
      return sent
    }
    const frameBytes = new AcpFrameByteCounter()
    const failOversize = async (): Promise<boolean> => {
      await send(acpJsonRpcFailure(null, ACP_JSON_RPC_ERRORS.invalidRequest, OVERSIZE_MSG))
      this.running = false
      return true
    }
    try {
      await readStreamLines(input, line => this.handleLine(line, send), {
        maxLineBytes: MAX_ACP_FRAME_BYTES,
        onChunk: chunk => frameBytes.append(chunk),
        onOversize: failOversize,
        onAfterChunk: () => (frameBytes.exceedsLimit ? failOversize() : false),
        shouldStop: () => !this.running,
      })
    } finally {
      this.stopPrompts()
      await Promise.allSettled([...this.workers])
      await this.writeQueue
    }
  }

  private async handleLine(line: string, send: Sender): Promise<void> {
    let value: unknown
    try { value = JSON.parse(line) as unknown }
    catch (err) { await send(acpJsonRpcFailure(null, ACP_JSON_RPC_ERRORS.parseError, `parse error: ${errorMessage(err)}`)); return }
    if (!isAcpRecord(value) || value.jsonrpc !== '2.0' || typeof value.method !== 'string') {
      await send(acpJsonRpcFailure(isAcpRecord(value) && isAcpJsonRpcId(value.id) ? value.id : null, ACP_JSON_RPC_ERRORS.invalidRequest, 'invalid request'))
      return
    }
    const hasId = Object.hasOwn(value, 'id')
    if (hasId && !isAcpJsonRpcId(value.id)) {
      await send(acpJsonRpcFailure(null, ACP_JSON_RPC_ERRORS.invalidRequest, 'JSON-RPC request id must be a string, number, or null'))
      return
    }
    const id = hasId ? value.id as AcpJsonRpcId : null
    if (value.params !== undefined && !isAcpRecord(value.params)) {
      if (hasId) await send(acpJsonRpcFailure(id, ACP_JSON_RPC_ERRORS.invalidParams, 'params must be an object'))
      return
    }
    const req: ParsedRequest = { id, canReply: hasId, method: value.method, params: value.params ?? {} }
    try { await this.dispatch(req, send) }
    catch (err) { if (req.canReply) await send(acpJsonRpcFailure(req.id, ACP_JSON_RPC_ERRORS.internalError, errorMessage(err))) }
  }

  private async dispatch(req: ParsedRequest, send: Sender): Promise<void> {
    const p = req.params
    const reply = (res: unknown) => (req.canReply ? send(acpJsonRpcSuccess(req.id, res)) : Promise.resolve())
    const fail = (code: number, msg: string) => (req.canReply ? send(acpJsonRpcFailure(req.id, code, msg)) : Promise.resolve())
    const sid = () => stringValue(p.sessionId) || stringValue(p.session_id)
    const modelParam = (v: unknown): string | null | undefined => (v === null || typeof v === 'string' ? v : undefined)

    switch (req.method.replaceAll('/', '_').toLowerCase()) {
      case 'initialize': return reply(this.server.initialize(asRecord(p.client_info)))
      case 'list_tools': case 'tools_list': return reply(this.server.listTools())
      case 'list_models': case 'models_list': return reply(this.server.listModels())
      case 'open_session': case 'session_new': case 'session_open': {
        const model = modelParam(p.model)
        return reply(this.server.openSession(stringValue(p.cwd), {
          ...(model !== undefined ? { model } : {}),
          ...(typeof p.title === 'string' ? { title: p.title } : {}),
        }))
      }
      case 'list_sessions': case 'session_list': return reply(this.server.listSessions())
      case 'set_model': case 'session_set_model': return reply(this.server.setModel(sid(), modelParam(p.modelId ?? p.model) ?? null))
      case 'cancel': case 'session_cancel': return reply(this.server.cancel(sid()))
      case 'close_session': case 'session_close': return reply(this.server.closeSession(sid()))
      case 'respond_permission': case 'permission_respond':
        if (typeof p.allow !== 'boolean') return fail(ACP_JSON_RPC_ERRORS.invalidParams, 'respond_permission requires a boolean allow parameter')
        return reply(this.server.respondPermission(stringValue(p.permission_id), p.allow))
      case 'pending_permissions': case 'permission_pending': return reply(this.server.pendingPermissions())
      case 'respond_question': case 'question_respond': case 'respond_input': case 'input_respond':
        return reply(this.server.respondQuestion(stringValue(p.input_id), stringValue(p.answer)))
      case 'pending_questions': case 'question_pending': case 'pending_inputs': return reply(this.server.pendingQuestions())
      case 'prompt': case 'session_prompt': {
        const sessionId = sid()
        if (!this.server.sessions.get(sessionId)) return fail(ACP_JSON_RPC_ERRORS.invalidRequest, `unknown session: ${sessionId}`)
        const worker = this.runPromptWorker(req, sessionId, extractPromptText(p), send)
        this.workers.add(worker)
        void worker.then(() => this.workers.delete(worker), () => this.workers.delete(worker))
        return
      }
      case 'shutdown': case 'exit':
        this.running = false
        await reply({ ok: true })
        this.stopPrompts()
        return
      default: return fail(ACP_JSON_RPC_ERRORS.methodNotFound, `unknown method: ${req.method}`)
    }
  }

  private async runPromptWorker(req: ParsedRequest, sessionId: string, text: string, send: Sender): Promise<void> {
    let acceptsUpdates = true
    const prompt = this.server.prompt(sessionId, text, async event => {
      if (!acceptsUpdates) return
      await send({ jsonrpc: '2.0', method: 'session/update', params: { session_id: sessionId, request_id: req.canReply ? req.id : null, event } })
    })
    const outcome = await Promise.race([
      prompt.then(result => ({ kind: 'result' as const, result }), error => ({ kind: 'error' as const, error })),
      aborted(this.promptShutdown.signal).then(async () => {
        await new Promise<void>(resolve => { const t = setTimeout(resolve, 0); t.unref?.() })
        return { kind: 'shutdown' as const }
      }),
    ])
    acceptsUpdates = false
    if (outcome.kind === 'shutdown' || !req.canReply) return
    await send(outcome.kind === 'result'
      ? acpJsonRpcSuccess(req.id, outcome.result)
      : acpJsonRpcFailure(req.id, ACP_JSON_RPC_ERRORS.internalError, errorMessage(outcome.error)))
  }

  private stopPrompts(): void {
    this.server.shutdown()
    if (!this.promptShutdown.signal.aborted) this.promptShutdown.abort()
  }
}

/** Serve an ACP JSON-RPC endpoint from injected Bun/WHATWG stdio streams. */
export const serveACPStdio = (server: AcpServer, input: ReadableStream<Uint8Array>, write: AcpStdioWriter): Promise<void> =>
  new StdioJsonRpcServer(server).serve(input, write)

const aborted = (signal: AbortSignal): Promise<void> =>
  signal.aborted ? Promise.resolve() : new Promise(resolve => signal.addEventListener('abort', () => resolve(), { once: true }))

function extractPromptText(params: Readonly<Record<string, unknown>>): string {
  if (Array.isArray(params.prompt)) {
    const parts: string[] = []
    for (const block of params.prompt) {
      if (typeof block === 'string') parts.push(block)
      else if (isAcpRecord(block)) {
        if (typeof block.text === 'string') parts.push(block.text)
        else if (block.type === 'resource' && isAcpRecord(block.resource) && typeof block.resource.text === 'string') parts.push(block.resource.text)
      }
    }
    return parts.join('\n')
  }
  return typeof params.text === 'string' ? params.text : stringValue(params.prompt)
}
