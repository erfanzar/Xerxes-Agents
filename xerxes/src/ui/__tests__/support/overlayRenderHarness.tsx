// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { testRender } from '@opentui/react/test-utils'
import { act, type ReactNode } from 'react'
import { expect, vi } from 'vitest'

import { initialHubState } from '../../../client/hubStore.js'
import { createGatewayEventHandler } from '../../app/createGatewayEventHandler.js'
import { GatewayProvider } from '../../app/gatewayContext.js'
import type { AppLayoutProps, GatewayEventHandlerContext, GatewayServices } from '../../app/interfaces.js'
import type { SpawnSnapshot } from '../../app/spawnHistoryStore.js'
import type { GatewayClient } from '../../gatewayClient.js'
import type { AcpSessionBinding, ModelOptionsResponse } from '../../gatewayTypes.js'
import type { GitDiffResult } from '../../lib/gitDiff.js'
import { buildToolTrailLine } from '../../lib/text.js'
import type { SuperagentView } from '../../superagent/superagentSession.js'
import { DARK_THEME, DEFAULT_THEME, type Theme } from '../../theme.js'
import type { Msg, SubagentProgress } from '../../types.js'

export {
  makeDeferred,
  makeGatewayStub,
  makeSessionActiveList,
  makeSessionPeek,
  makeSessionSavedList,
  type GatewayStub,
  type UiDeferred,
} from './opentuiHarness.js'

export type RenderScreen = Awaited<ReturnType<typeof testRender>>
export type RpcFn = (method: string, params?: Record<string, unknown>, opts?: unknown) => unknown | Promise<unknown>
export interface KeyMods { ctrl?: boolean; meta?: boolean; shift?: boolean; super?: boolean }
export type KeyStep =
  | string
  | { key: string; mods?: KeyMods; repeat?: number; raw?: boolean }
  | { type: string }
  | { arrow: 'up' | 'down' | 'left' | 'right'; repeat?: number; mods?: KeyMods }

export interface RenderOptions {
  width?: number
  height?: number
  kittyKeyboard?: boolean
  otherModifiersMode?: boolean
  rpc?: RpcFn
  request?: RpcFn
  services?: Partial<GatewayServices>
  settle?: boolean
}

const noop = () => undefined

/** Flush queued React state updates and microtasks inside act(), then paint one frame synchronously. */
export async function settle(screen: RenderScreen, turns = 3): Promise<void> {
  await act(async () => {
    for (let i = 0; i < turns; i++) await Promise.resolve()
  })
  await screen.renderOnce()
}

export function frameText(screen: RenderScreen): string {
  return screen.captureCharFrame()
}

export function expectFrame(
  screenOrFrame: RenderScreen | string,
  has: readonly (string | RegExp)[] = [],
  not: readonly (string | RegExp)[] = [],
): string {
  const frame = typeof screenOrFrame === 'string' ? screenOrFrame : screenOrFrame.captureCharFrame()
  for (const item of has) {
    if (typeof item === 'string') expect(frame).toContain(item)
    else expect(frame).toMatch(item)
  }
  for (const item of not) {
    if (typeof item === 'string') expect(frame).not.toContain(item)
    else expect(frame).not.toMatch(item)
  }
  return frame
}

/** Dispatch a parsed Escape key directly to keyInput (0ms vs 50ms raw stdin disambiguation). */
export function sendParsedKey(screen: RenderScreen, name: string, raw = '\u001b', mods: KeyMods = {}): void {
  act(() => {
    screen.renderer.keyInput.processParsedKey({
      name,
      raw,
      sequence: raw,
      ctrl: Boolean(mods.ctrl),
      shift: Boolean(mods.shift),
      meta: Boolean(mods.meta),
      option: false,
      eventType: 'press',
      source: 'raw',
    })
  })
}

export async function pressEscape(screen: RenderScreen, raw = false): Promise<void> {
  if (raw) {
    await act(async () => {
      screen.mockInput.pressEscape()
      await Bun.sleep(55)
    })
  } else {
    sendParsedKey(screen, 'escape', '\u001b')
  }
  await settle(screen)
}

export async function pressKey(screen: RenderScreen, key: string, mods?: KeyMods, raw = false): Promise<void> {
  if (key === 'ESCAPE' && !mods && !raw) {
    await pressEscape(screen)
    return
  }
  if (key === 'SPACE' && !mods && !raw) {
    sendParsedKey(screen, 'space', ' ')
    await settle(screen)
    return
  }
  act(() => screen.mockInput.pressKey(key, mods))
  await settle(screen)
}

export async function typeText(screen: RenderScreen, text: string): Promise<void> {
  await act(async () => screen.mockInput.typeText(text))
  await settle(screen)
}

/**
 * Replay a compact sequence of keystrokes / typed strings, settling after each step.
 * String shorthands: 'TAB:4', 'SHIFT+TAB:3', 'CTRL+s', 'ARROW_RIGHT:2', 'BACKSPACE:5', 'ESCAPE'.
 */
export async function pressKeys(screen: RenderScreen, steps: readonly KeyStep[]): Promise<void> {
  for (const step of steps) {
    if (typeof step === 'string') {
      const [spec, countStr] = step.split(':')
      const count = countStr ? Number(countStr) : 1
      let keySpec = spec!
      const mods: KeyMods = {}
      let hasMods = false
      if (keySpec.startsWith('SHIFT+')) { mods.shift = true; hasMods = true; keySpec = keySpec.slice(6) }
      if (keySpec.startsWith('CTRL+')) { mods.ctrl = true; hasMods = true; keySpec = keySpec.slice(5) }
      if (keySpec.startsWith('META+')) { mods.meta = true; hasMods = true; keySpec = keySpec.slice(5) }
      for (let i = 0; i < count; i++) {
        await pressKey(screen, keySpec, hasMods ? mods : undefined)
      }
    } else if ('type' in step) {
      await typeText(screen, step.type)
    } else if ('arrow' in step) {
      for (let i = 0; i < (step.repeat ?? 1); i++) {
        act(() => screen.mockInput.pressArrow(step.arrow, step.mods))
        await settle(screen)
      }
    } else {
      for (let i = 0; i < (step.repeat ?? 1); i++) {
        await pressKey(screen, step.key, step.mods, step.raw)
      }
    }
  }
}

export async function clickText(screen: RenderScreen, text: string): Promise<void> {
  const lines = screen.captureCharFrame().split('\n')
  const y = lines.findIndex(line => line.includes(text))
  expect(y).toBeGreaterThanOrEqual(0)
  await act(async () => screen.mockMouse.click(lines[y]!.indexOf(text) + 1, y))
  await settle(screen)
}

export async function waitForCond(fn: () => unknown | Promise<unknown>, timeout = 2500): Promise<void> {
  await vi.waitFor(fn, { interval: 2, timeout })
}

export async function waitForFrame(
  screen: RenderScreen,
  expected: string | RegExp | ((frame: string) => boolean),
  timeout = 2500,
): Promise<string> {
  const match = typeof expected === 'string'
    ? (f: string) => f.includes(expected)
    : expected instanceof RegExp
      ? (f: string) => expected.test(f)
      : expected
  let frame = screen.captureCharFrame()
  if (match(frame)) return frame
  await vi.waitFor(async () => {
    await settle(screen, 2)
    frame = screen.captureCharFrame()
    expect(match(frame)).toBe(true)
  }, { interval: 2, timeout })
  return frame
}

export async function renderWithGateway(element: ReactNode, opts: RenderOptions = {}) {
  const rpcSpy = opts.rpc ? (vi.isMockFunction(opts.rpc) ? opts.rpc : vi.fn(opts.rpc)) : vi.fn(async () => ({ ok: true }))
  const reqSpy = opts.request ? (vi.isMockFunction(opts.request) ? opts.request : vi.fn(opts.request)) : vi.fn(async () => ({ ok: true }))
  const services = {
    gw: { request: reqSpy } as unknown as GatewayClient,
    rpc: rpcSpy,
    ...opts.services,
  } as unknown as GatewayServices
  const wrapped = opts.rpc || opts.request || opts.services
    ? <GatewayProvider value={services}>{element}</GatewayProvider>
    : element
  const screen = await testRender(wrapped, {
    width: opts.width ?? 110,
    height: opts.height ?? 35,
    ...(opts.kittyKeyboard === undefined ? {} : { kittyKeyboard: opts.kittyKeyboard }),
    ...(opts.otherModifiersMode === undefined ? {} : { otherModifiersMode: opts.otherModifiersMode }),
  })
  if (opts.settle !== false) await settle(screen)
  return {
    screen,
    rpc: rpcSpy,
    request: reqSpy,
    services,
    destroy: () => act(() => screen.renderer.destroy()),
  }
}

export async function withGateway<T>(
  element: ReactNode,
  fn: (ctx: Awaited<ReturnType<typeof renderWithGateway>>) => Promise<T>,
  opts: RenderOptions = {},
): Promise<T> {
  const ctx = await renderWithGateway(element, opts)
  try {
    return await fn(ctx)
  } finally {
    ctx.destroy()
  }
}

export const withScreen = withGateway

export async function withFakeTimers<T>(fn: () => Promise<T>): Promise<T> {
  vi.useFakeTimers()
  try { return await fn() } finally { vi.useRealTimers() }
}

export async function advanceTimers(screen: RenderScreen, ms: number): Promise<void> {
  await act(async () => { await vi.advanceTimersByTimeAsync(ms) })
  await settle(screen)
}

export function makeOverlayProps<T extends Record<string, unknown>>(overrides?: T): { t: Theme; onClose: ReturnType<typeof vi.fn>; onCancel: ReturnType<typeof vi.fn> } & T {
  return { t: DARK_THEME, onClose: vi.fn(), onCancel: vi.fn(), ...(overrides as T) }
}

export function makeLayoutFixtures(cols = 120, overrides: Record<string, unknown> = {}) {
  const baseProps = ({
    actions: new Proxy({}, { get: () => noop }),
    composer: {
      cols, compIdx: 0, compReplace: 0, completions: [], empty: true,
      handleTextPaste: async () => null, input: '', inputBuf: [], pagerPageSize: 20,
      queueEditIdx: null, queuedDisplay: [], submit: noop, updateInput: noop,
      voiceRecordKey: { ctrl: true, name: 'r' },
    },
    mouseTracking: 'off',
    progress: { showProgressArea: false },
    status: {
      cwdLabel: '~/src/xerxes', goodVibesTick: 0, lastTurnDurationMs: null, lastTurnEndedAt: null,
      sessionStartedAt: null, showStickyPrompt: false, statusColor: DEFAULT_THEME.color.muted,
      stickyPrompt: '', turnStartedAt: null, voiceLabel: '',
    },
    transcript: {
      historyItems: [], scrollRef: { current: null },
      virtualHistory: { start: 0, end: 0, topSpacer: 0, bottomSpacer: 0, totalHeight: 0, measureRef: () => noop, setScrollHandle: noop },
      virtualRows: [],
    },
    ...overrides,
  }) as unknown as AppLayoutProps
  const row = (msg: Record<string, unknown>, over: Record<string, unknown> = {}) =>
    ({ index: 0, key: String(Math.random()), leadGap: false, msg, rail: 'none', turnSeconds: 0, turnTools: 0, ...over }) as never
  const sessionRows = () => [
    row({ role: 'user', text: 'the scheduler drops tasks when a worker dies mid-flight. find out why.' }),
    row({ role: 'assistant', text: 'Three suspects: the requeue path, the heartbeat timeout, and the in-flight lease.' }, { rail: 'mid' }),
    row({ kind: 'trail', role: 'system', text: '', tools: [
      buildToolTrailLine('read_file', 'packages/runtime/scheduler.ts', false, '', 0.2),
      buildToolTrailLine('edit', 'packages/runtime/scheduler.ts', false, '+21 −6', 0.4),
    ] }, { rail: 'end', turnSeconds: 11.4, turnTools: 6 }),
  ]
  return { props: baseProps, row, sessionRows }
}

export function makeModelPickerFixtures(overrides: Partial<ModelOptionsResponse> = {}) {
  const options: ModelOptionsResponse = {
    model: 'k3',
    provider: 'kimi-local',
    providers: [
      { configured_model: 'gpt-4.1', is_current: false, name: 'OpenAI work', provider_type: 'openai', slug: 'openai-work' },
      { configured_model: 'kimi-for-coding', is_current: true, name: 'Kimi work', provider_type: 'kimi-code', slug: 'kimi-local' },
    ],
    ...overrides,
  }
  return { options }
}

export function makeSuperagentOverlayFixtures() {
  const liveView = (): SuperagentView => {
    const base = initialHubState()
    return {
      phase: 'open',
      hub: {
        ...base,
        connection: { state: 'live' },
        supervisor: {
          ...base.supervisor,
          phase: 'ready',
          messages: [
            { id: 'm1', role: 'user', text: 'How are my tasks?', at: '2026-12-07T10:00:00.000Z', source: 'text' },
            { id: 'm2', role: 'xerxes', text: 'Two tasks are running and one waits on you.', at: '2026-12-07T10:00:05.000Z', source: 'text' },
          ],
          confirmations: [{ id: 'c1', tool: 'task.stop', summary: 'Stop the build task', targets: ['ws-a'], state: 'pending' }],
        },
      },
    }
  }
  const jobsReply = {
    jobs: [
      { id: 'job-1', workspace_id: 'w1', objective: 'Fix the flaky login test', criteria: ['login.test.ts passes 5 runs'], status: 'running',
        attempt: 2, max_attempts: 3, strategy: 'stronger_model', task_id: 'task-9', verifier_task_id: null,
        evidence: [{ attempt: 1, verdict: 'retry', summary: 'still red on run 3', at: '2026-12-07T10:00:00.000Z' }], updated_at: '2026-12-07T10:01:00.000Z' },
      { id: 'job-2', workspace_id: 'w1', objective: 'Bump the docs', criteria: ['docs build'], status: 'escalated',
        attempt: 3, max_attempts: 3, strategy: 'ask_owner', task_id: null, verifier_task_id: null, evidence: [], updated_at: '2026-12-07T09:00:00.000Z' },
      { id: 'bad', status: 'running' },
    ],
  }
  return { liveView, jobsReply }
}

export function makeAgentPanelFixtures() {
  const agent = (overrides: Partial<SubagentProgress> = {}): SubagentProgress => ({
    agentType: 'researcher', depth: 0, goal: 'Audit authentication policy boundaries', id: 'agent-1', index: 0,
    notes: [], parentId: null, status: 'completed', taskCount: 1, thinking: [], toolCount: 3,
    tools: ['ReadFile', 'Grep', 'ReadFile'], ...overrides,
  })
  const auditAgent = (overrides: Partial<SubagentProgress> = {}): SubagentProgress => agent({
    apiCalls: 2, durationSeconds: 12, filesRead: ['src/auth/session.ts'], filesWritten: ['src/auth/policy.ts'],
    inputTokens: 1200, model: 'grok-code-fast', outputTokens: 340, reasoningTokens: 90,
    rules: ['read-only audit', 'no network'], summary: 'Found and documented the missing policy guard.',
    title: 'Policy audit', toolsets: ['ReadFile', 'Grep'], ...overrides,
  })
  const snapshot = (subagents: SubagentProgress[]): SpawnSnapshot => ({
    finishedAt: 20, id: 'snapshot-1', label: 'authentication audit', sessionId: 'session-1', startedAt: 10, subagents,
  })
  return { agent, auditAgent, snapshot }
}

export function makeAcpFixtures() {
  const binding = (overrides: Partial<AcpSessionBinding> = {}): AcpSessionBinding => ({
    session_id: 'session-a', agent_id: 'antigravity', name: 'Antigravity', provider: 'antigravity',
    transport: 'acp', cwd: '/repo', connected: true, current_model: 'gemini-3-pro', current_model_name: 'Gemini 3 Pro',
    models: [
      { id: 'gemini-3-pro', name: 'Gemini 3 Pro', description: 'Reasoning model' },
      { id: 'gemini-3-flash', name: 'Gemini 3 Flash', description: 'Fast model' },
    ],
    current_mode: 'auto', current_mode_name: 'Auto',
    modes: [{ id: 'auto', name: 'Auto' }, { id: 'plan', name: 'Plan' }],
    config_options: [
      { id: 'auto_save', name: 'Auto Save', type: 'boolean', current_value: true, options: [] },
      { id: 'model', name: 'Model', category: 'model', type: 'select', current_value: 'gemini-3-pro',
        options: [{ value: 'gemini-3-pro', name: 'Gemini 3 Pro', group: 'Google' }, { value: 'gemini-3-flash', name: 'Gemini 3 Flash', group: 'Google' }] },
    ],
    capabilities: {
      prompt: { image: true, audio: false, embedded_context: true },
      session: { load: true, resume: true, list: true, fork: true, close: true, additional_directories: true },
      mcp: { http: true, sse: false },
      auth_methods: [{ id: 'oauth-personal', name: 'Google OAuth', description: 'Interactive login', type: 'terminal', args: ['acp', '--login'], env: { AGY_AUTH: '1' }, meta: { interactive: true } }],
    },
    ...overrides,
  })
  const eventHandler = () => {
    const appended: Msg[] = []
    const sys = vi.fn()
    const ctx: GatewayEventHandlerContext = {
      composer: { setInput: vi.fn() },
      gateway: { gw: {} as GatewayClient, rpc: vi.fn(async () => null) },
      session: { STARTUP_RESUME_ID: '', colsRef: { current: 80 }, newSession: vi.fn(), recoverSidRef: { current: null }, resetSession: vi.fn(), resumeById: vi.fn(), setCatalog: vi.fn() },
      submission: { submitRef: { current: vi.fn() } },
      system: { bellOnComplete: false, stdout: { isTTY: false } as NodeJS.WriteStream, sys },
      transcript: { appendMessage: message => appended.push(message), panel: vi.fn(), setHistoryItems: vi.fn() },
      voice: { setProcessing: vi.fn(), setRecording: vi.fn(), setVoiceEnabled: vi.fn(), setVoiceTts: vi.fn() },
    }
    return { appended, handler: createGatewayEventHandler(ctx), sys }
  }
  return { binding, eventHandler }
}

export function makeDiffFixtures() {
  const contextRows = (startLine: number, count: number) =>
    Array.from({ length: count }, (_, offset) => ({ kind: 'context' as const, newLine: startLine + offset, oldLine: startLine + offset, text: ` padding row ${offset}` }))
  const simple: GitDiffResult = {
    kind: 'ok',
    diff: {
      deletions: 1, files: 1, insertions: 1, truncated: false, untracked: ['draft.ts'], untrackedTruncated: false,
      lines: [
        { kind: 'file', text: 'src/a.ts' }, { kind: 'hunk', text: '@@ -1,1 +1,1 @@' },
        { kind: 'del', oldLine: 1, text: '-old' }, { kind: 'add', newLine: 1, text: '+new' },
      ],
    },
  }
  const multiFile: GitDiffResult = {
    kind: 'ok',
    diff: {
      deletions: 2, files: 3, insertions: 3, truncated: false, untracked: [], untrackedTruncated: false,
      lines: [
        { kind: 'file', text: 'src/auth/middleware.ts' }, { kind: 'hunk', text: '@@ -1,2 +1,2 @@' },
        { kind: 'del', oldLine: 1, text: '-const token = raw.split(" ")[1]' }, { kind: 'add', newLine: 1, text: '+const token = parseTokenHeader(raw)' },
        { kind: 'context', newLine: 2, oldLine: 2, text: ' return verify(token)' },
        { kind: 'file', text: 'test/auth.test.ts' }, { kind: 'hunk', text: '@@ -9,0 +10,1 @@' },
        { kind: 'add', newLine: 10, text: '+it("expires the token")' }, ...contextRows(11, 14),
        { kind: 'file', text: 'docs/guide.md' }, { kind: 'hunk', text: '@@ -2,1 +2,1 @@' },
        { kind: 'del', oldLine: 2, text: '-old docs line' }, { kind: 'add', newLine: 2, text: '+new docs line' }, ...contextRows(3, 26),
      ],
    },
  }
  return { contextRows, simple, multiFile }
}
