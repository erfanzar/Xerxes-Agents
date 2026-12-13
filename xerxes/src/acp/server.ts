// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { StreamEvent } from '../streaming/events.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { toAcpEvent } from './events.js'
import { AcpPermissionBoard, routePermission } from './permissions.js'
import { AcpSessionStore } from './session.js'
import type { AcpModelInfo, AcpPromptHandler, AcpPromptRunner, AcpWireEvent } from './types.js'

export interface ServerCapabilitiesOptions {
  readonly fork: boolean; readonly permissions: boolean; readonly protocolVersion: string; readonly streaming: boolean; readonly tools: boolean
}

/** Capability advertisement returned by ACP's `initialize` method. */
export class ServerCapabilities {
  readonly fork: boolean; readonly permissions: boolean; readonly protocolVersion: string; readonly streaming: boolean; readonly tools: boolean

  constructor(options: Partial<ServerCapabilitiesOptions> = {}) {
    this.protocolVersion = options.protocolVersion ?? '0.9'
    this.streaming = options.streaming ?? true; this.tools = options.tools ?? true
    this.permissions = options.permissions ?? true; this.fork = options.fork ?? true
  }

  toWire(): Record<string, boolean | string> {
    return { protocol_version: this.protocolVersion, streaming: this.streaming, tools: this.tools, permissions: this.permissions, fork: this.fork }
  }
}

export interface AcpServerOptions {
  readonly capabilities?: ServerCapabilities; readonly modelListProvider?: () => readonly AcpModelInfo[]
  readonly onSessionClose?: (sessionId: string) => void; readonly promptHandler?: AcpPromptHandler
  readonly runner?: AcpPromptRunner; readonly toolListProvider?: () => readonly ToolDefinition[]
}

/** Transport-independent ACP session and prompt facade. */
export class AcpServer {
  readonly capabilities: ServerCapabilities
  readonly permissions = new AcpPermissionBoard()
  readonly sessions = new AcpSessionStore()

  private readonly modelListProvider: () => readonly AcpModelInfo[]
  private readonly onSessionClose: ((sessionId: string) => void) | undefined
  private readonly promptChains = new Map<string, Promise<unknown>>()
  private readonly releasedSessions = new Set<string>()
  private readonly promptHandler: AcpPromptHandler
  private readonly runner: AcpPromptRunner | undefined
  private readonly toolListProvider: () => readonly ToolDefinition[]

  constructor(options: AcpServerOptions) {
    if (!options.promptHandler && !options.runner) throw new Error('AcpServer requires either promptHandler or runner')
    this.capabilities = options.capabilities ?? new ServerCapabilities()
    this.runner = options.runner
    this.promptHandler = options.promptHandler ?? (req => options.runner!.runPrompt(req))
    this.toolListProvider = options.toolListProvider ?? (() => options.runner?.listTools?.() ?? [])
    this.modelListProvider = options.modelListProvider ?? (() => options.runner?.listModels?.() ?? [])
    this.onSessionClose = options.onSessionClose
    options.runner?.setPermissionBoard?.(this.permissions)
  }

  initialize(_clientInfo?: Record<string, unknown>): Record<string, unknown> { return { server_name: 'xerxes', capabilities: this.capabilities.toWire() } }
  listTools(): readonly ToolDefinition[] { return [...this.toolListProvider()] }
  listModels(): readonly AcpModelInfo[] { return [...this.modelListProvider()] }

  openSession(cwd: string, options: { readonly model?: string | null; readonly title?: string } = {}): Record<string, unknown> {
    const s = this.sessions.create(cwd, options)
    return { session_id: s.sessionId, cwd: s.cwd, model: s.modelOverride }
  }

  listSessions(): readonly Record<string, unknown>[] {
    return this.sessions.list().map(s => ({ session_id: s.sessionId, cwd: s.cwd, model: s.modelOverride, title: s.title, cancelled: s.cancelled }))
  }

  setModel(sessionId: string, model: string | null): Record<string, boolean> { return { ok: this.sessions.setModel(sessionId, model) } }

  cancel(sessionId: string): Record<string, boolean> {
    const cancelled = this.sessions.cancel(sessionId)
    if (cancelled) { this.permissions.dropSession(sessionId); this.runner?.cancel(sessionId) }
    return { ok: cancelled }
  }

  closeSession(sessionId: string): Record<string, boolean> {
    const closed = this.sessions.drop(sessionId)
    if (closed) {
      this.promptChains.delete(sessionId); this.permissions.dropSession(sessionId)
      this.runner?.cancel(sessionId); this.runner?.resetSession?.(sessionId); this.releaseSession(sessionId)
    }
    return { ok: closed }
  }

  private releaseSession(sessionId: string): void {
    if (this.releasedSessions.has(sessionId)) return
    this.onSessionClose?.(sessionId); this.releasedSessions.add(sessionId)
  }

  async prompt(sessionId: string, text: string, emit?: (event: AcpWireEvent) => void | Promise<void>): Promise<unknown> {
    const session = this.sessions.get(sessionId)
    if (!session) return { error: `unknown session: ${sessionId}` }
    const previous = this.promptChains.get(sessionId) ?? Promise.resolve()
    const run = previous.catch(() => undefined).then(() => {
      if (this.sessions.get(sessionId) !== session) return { error: `unknown session: ${sessionId}` }
      return this.promptHandler(emit === undefined ? { session, text } : { session, text, emit })
    })
    this.promptChains.set(sessionId, run)
    try { return await run } finally { if (this.promptChains.get(sessionId) === run) this.promptChains.delete(sessionId) }
  }

  streamEvent(event: StreamEvent | unknown): AcpWireEvent { return toAcpEvent(event).toWire() }

  requestPermission(options: { readonly description: string; readonly inputs: JsonObject; readonly sessionId: string; readonly toolName: string }): Record<string, string> {
    const req = routePermission(options)
    this.permissions.submit(req)
    return { permission_id: req.id }
  }

  respondPermission(permissionId: string, allow: boolean): Record<string, boolean> { return { ok: this.permissions.resolve(permissionId, allow) } }
  pendingPermissions(): readonly Record<string, unknown>[] {
    return this.permissions.snapshotPending().map(r => ({ id: r.id, session_id: r.sessionId, tool_name: r.toolName, description: r.description, inputs: r.inputs }))
  }
  respondQuestion(inputId: string, answer: string): Record<string, unknown> { return this.runner?.respondQuestion?.(inputId, answer) ?? { ok: false } }
  pendingQuestions(): readonly Record<string, unknown>[] { return this.runner?.pendingQuestions?.() ?? [] }

  shutdown(): number {
    let cancelled = 0
    this.permissions.clear()
    for (const s of this.sessions.list()) {
      this.sessions.cancel(s.sessionId)
      if (this.runner?.cancel(s.sessionId)) cancelled += 1
      this.releaseSession(s.sessionId)
    }
    this.promptChains.clear()
    return cancelled
  }
}
