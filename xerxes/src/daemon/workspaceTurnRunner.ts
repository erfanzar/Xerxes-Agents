// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { LlmClient } from '../llms/client.js'
import { resolveProjectDirectory as resolve } from './paths.js'
import type { DaemonSession, RuntimeSwarmHooks, TurnRunControls, TurnRunner } from './runtime.js'
import type { DaemonWorkspaces, WorkspaceResources } from './workspaceResources.js'

export class WorkspaceTurnRunner implements TurnRunner {
  readonly managesSessionState = true
  private readonly runners = new Map<string, TurnRunner>()
  private swarmHooks: RuntimeSwarmHooks | undefined

  constructor(
    private readonly workspaces: Pick<DaemonWorkspaces, 'get' | 'peek'>,
    private readonly create: (cwd: string, resources: WorkspaceResources) => TurnRunner | undefined,
  ) {}

  attachSwarmHooks(hooks: RuntimeSwarmHooks): void {
    this.swarmHooks = hooks
    for (const runner of this.runners.values()) runner.attachSwarmHooks?.(hooks)
  }

  defaultLlmClient(): LlmClient | undefined {
    for (const r of this.runners.values()) { const c = r.defaultLlmClient?.(); if (c) return c }
    return undefined
  }

  private runner(cwd: string, resources: WorkspaceResources): TurnRunner {
    const root = resolve(cwd), cached = this.runners.get(root)
    if (cached) return cached
    const runner = this.create(root, resources)
    if (!runner) throw new Error('Configure a supported provider before starting a turn')
    if (this.swarmHooks) runner.attachSwarmHooks?.(this.swarmHooks)
    this.runners.set(root, runner)
    return runner
  }

  toolInventory(session: DaemonSession) {
    const resources = this.workspaces.peek(session.cwd)
    if (!resources) return []
    const root = resolve(session.cwd)
    return (this.runners.get(root) ?? this.create(root, resources))?.toolInventory?.(session) ?? []
  }

  /** The first message of a chat may come before its folder is set up, so that is done here: the answer must never be a guess. */
  async mayAttachFile(session: DaemonSession, path: string): Promise<boolean | 'ask'> {
    return await this.runner(session.cwd, await this.workspaces.get(session.cwd)).mayAttachFile?.(session, path) ?? true
  }

  liveMessages(session: DaemonSession) { return this.runners.get(resolve(session.cwd))?.liveMessages?.(session) }
  dropSession(sessionId: string): void { for (const r of this.runners.values()) r.dropSession?.(sessionId) }
  dropWorkspace(cwd: string): void { this.runners.delete(resolve(cwd)) }

  async *run(session: DaemonSession, text: string, signal: AbortSignal, controls?: TurnRunControls) {
    const resources = await this.workspaces.get(session.cwd)
    signal.throwIfAborted()
    yield* this.runner(session.cwd, resources).run(session, text, signal, controls)
  }
}
