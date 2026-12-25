// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect } from 'bun:test'
import { join } from 'node:path'

import type { AgentDefinition } from '../../src/agents/definitions.js'
import { XERXES_VERSION } from '../../src/core/version.js'
import type { DaemonSession } from '../../src/daemon/runtime.js'
import { Store, type XerxesLike } from '../../src/desktop/renderer/store.js'
import type { DaemonEvent, SessionRow } from '../../src/desktop/renderer/types.js'
import type { SpawnedAgentSnapshot } from '../../src/operators/subagents.js'

export type DesktopBridgeResponder = (
  method: string,
  params: Record<string, unknown>,
) => Record<string, unknown> | Promise<Record<string, unknown>>

export const DEFAULT_DESKTOP_INIT_RESULT = {
  session_id: 'aa19f402',
  session: { id: 'aa19f402', title: '', cwd: '/repo', plan_mode: false },
  model: 'kimi-for-coding',
  agent_name: 'default',
  cwd: '/repo',
  branch: 'main',
  context_limit: 262_000,
  daemon_protocol: 35,
  daemon_version: XERXES_VERSION,
  daemon_build_id: 'current-build',
} as const

/** Scripted fake preload bridge for zero-socket Desktop `Store` tests. */
export class FakeDesktopBridge implements XerxesLike {
  readonly calls: Array<{ readonly method: string; readonly params: Record<string, unknown> }> = []
  private readonly handlers = new Set<(event: DaemonEvent) => void>()
  private respond: DesktopBridgeResponder

  constructor(respond: DesktopBridgeResponder = defaultDesktopResponder) {
    this.respond = respond
  }

  respondWith(respond: DesktopBridgeResponder): void {
    this.respond = respond
  }

  resetCalls(): void {
    this.calls.length = 0
  }

  call(method: string, params: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
    this.calls.push({ method, params })
    return Promise.resolve(this.respond(method, params))
  }

  push(type: string, payload: Record<string, unknown> = {}): void {
    for (const handler of this.handlers) handler({ type, payload })
  }

  subscribe(handler: (event: DaemonEvent) => void): () => void {
    this.handlers.add(handler)
    return () => this.handlers.delete(handler)
  }
}

export function defaultDesktopResponder(method: string): Record<string, unknown> {
  if (method === 'initialize') return { ...DEFAULT_DESKTOP_INIT_RESULT }
  if (method === 'runtime.status') return { ok: true, permission_mode: 'auto' }
  if (method === 'session.goal') return { ok: true, text: 'No goal is currently set.' }
  if (method === 'session.list' || method === 'session.active_list') return { ok: true, sessions: [] }
  return { ok: true }
}

/** Install a minimal `globalThis.window.xerxes.onEvent` shim bound to `bridge`; returns restore callback. */
export function withDesktopWindow(bridge: FakeDesktopBridge): () => void {
  const target = globalThis as { window?: unknown }
  const prior = target.window
  target.window = {
    xerxes: { onEvent: (handler: (event: DaemonEvent) => void) => bridge.subscribe(handler) },
  }
  return () => {
    if (prior === undefined) delete target.window
    else target.window = prior
  }
}

/** Start a fresh `Store` + `FakeDesktopBridge` with deterministic microtask flush and cleanup. */
export async function startDesktopStore(
  responder: DesktopBridgeResponder = defaultDesktopResponder,
): Promise<{
  readonly bridge: FakeDesktopBridge
  readonly store: Store
  readonly flush: () => Promise<void>
  readonly dispose: () => void
}> {
  const bridge = new FakeDesktopBridge(responder)
  const restoreWindow = withDesktopWindow(bridge)
  const store = new Store()
  store.start(bridge)
  const flush = async (): Promise<void> => {
    await Promise.resolve()
    await Bun.sleep(0)
  }
  await flush()
  return {
    bridge,
    store,
    flush,
    dispose: () => {
      restoreWindow()
    },
  }
}

/** Typed partial-override factory for `SessionRow`. */
export function makeSessionRow(overrides: Partial<SessionRow> = {}): SessionRow {
  const id = overrides.id ?? 'sess-1'
  return {
    id,
    key: id,
    title: 'Test Session',
    status: 'idle',
    age: '1m',
    current: false,
    kind: 'main',
    turns: 1,
    messages: 2,
    cwd: '/repo',
    untitled: false,
    ...overrides,
  }
}

/** Typed partial-override factory for `SpawnedAgentSnapshot`. */
export function makeSubagentSnapshot(overrides: Partial<SpawnedAgentSnapshot> = {}): SpawnedAgentSnapshot {
  const id = overrides.id ?? 'child-1'
  return {
    agentId: 'coder',
    closed: false,
    createdAt: '2026-07-16T00:00:00.000Z',
    id,
    lastInput: `task:${id}`,
    name: id,
    promptProfile: 'coder',
    queueSize: 0,
    sourceAgentId: 'parent-session',
    status: 'completed',
    title: `Task ${id}`,
    updatedAt: '2026-07-16T00:00:00.000Z',
    ...overrides,
  }
}

/** Typed partial-override factory for `DaemonSession`. */
export function makeDaemonSession(overrides: Partial<DaemonSession> = {}): DaemonSession {
  const id = overrides.id ?? 'test-session'
  return {
    activeTurnId: 'turn-1',
    agentId: 'default',
    cancelRequested: false,
    cwd: process.cwd(),
    extra: {},
    id,
    interactionMode: 'code',
    lastActive: 0,
    messages: [],
    metadata: {},
    model: 'test-model',
    planMode: false,
    sessionKey: id,
    status: 'idle',
    thinkingContent: [],
    toolExecutions: [],
    totalInputTokens: 0,
    totalOutputTokens: 0,
    turnCount: 0,
    workspace: `/tmp/agents/${id}`,
    ...overrides,
  }
}

/** Typed partial-override factory for `AgentDefinition`. */
export function makeAgentDefinition(name = 'worker', overrides: Partial<AgentDefinition> = {}): AgentDefinition {
  return {
    allowedTools: null,
    description: `${name} test agent`,
    excludeTools: [],
    isolation: '',
    maxDepth: 3,
    model: '',
    name,
    source: 'test',
    systemPrompt: `You are the ${name} test agent.`,
    tools: [],
    ...overrides,
  }
}

export interface SpawnCliResult {
  readonly code: number
  readonly stdout: string
  readonly stderr: string
}

const CLI_ENTRY = join(import.meta.dir, '..', '..', 'src', 'cli.ts')

/** Spawn `xerxes/src/cli.ts` with isolated env and captured stdout/stderr. */
export async function spawnCli(
  args: readonly string[],
  options: { readonly cwd?: string; readonly env?: Readonly<Record<string, string | undefined>> } = {},
): Promise<SpawnCliResult> {
  const env: Record<string, string> = {}
  for (const [k, v] of Object.entries(process.env)) {
    if (v !== undefined) env[k] = v
  }
  if (options.env) {
    for (const [k, v] of Object.entries(options.env)) {
      if (v === undefined) delete env[k]
      else env[k] = v
    }
  }
  const proc = Bun.spawn([process.execPath, CLI_ENTRY, ...args], {
    ...(options.cwd === undefined ? {} : { cwd: options.cwd }),
    env,
    stdout: 'pipe',
    stderr: 'pipe',
  })
  const [code, stdout, stderr] = await Promise.all([
    proc.exited,
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
  ])
  return { code, stdout, stderr }
}

/** Assert that rendered HTML contains every expected substring. */
export function expectMarkupContainsAll(html: string, fragments: readonly string[]): void {
  for (const fragment of fragments) {
    expect(html).toContain(fragment)
  }
}

/** Run with the agent controls turned on, as Settings › Models › Advanced does. */
export function withAgentControls<T>(run: () => T): T {
  const original = Object.getOwnPropertyDescriptor(globalThis, 'window')
  Object.defineProperty(globalThis, 'window', { configurable: true, value: { localStorage: { getItem: (key: string) => key === 'xerxes.desktop.showAgents.v1' ? 'on' : null } } })
  try { return run() } finally {
    if (original) Object.defineProperty(globalThis, 'window', original)
    else Reflect.deleteProperty(globalThis, 'window')
  }
}
