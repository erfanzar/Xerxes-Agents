// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { EventEmitter } from 'node:events'
import type { Socket } from 'node:net'
import { vi } from 'vitest'

import type { GatewayEventHandlerContext, GatewayServices, SlashHandlerContext } from '../../app/interfaces.js'
import { createGatewayEventHandler } from '../../app/createGatewayEventHandler.js'
import { GatewayClient } from '../../gatewayClient.js'
import type {
  SessionActiveListResponse,
  SessionListResponse,
  SessionPeekResponse,
} from '../../gatewayTypes.js'
import type { Msg, SlashCatalog } from '../../types.js'

export interface UiDeferred<T> {
  readonly promise: Promise<T>
  readonly resolve: (value: T) => void
  readonly reject: (reason?: unknown) => void
}

/** Externally resolvable promise helper for OpenTUI async overlay tests. */
export function makeDeferred<T = void>(): UiDeferred<T> {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

const whichCache = new Map<string, string>()

/**
 * Resolve an executable on PATH once per process and cache the result.
 * Eliminates repeated `sh -c 'command -v ...'` spawns inside `beforeEach` hooks.
 */
export function cachedWhich(tool: string): string {
  const cached = whichCache.get(tool)
  if (cached !== undefined) return cached
  const resolved = Bun.which(tool) ?? ''
  whichCache.set(tool, resolved)
  return resolved
}

export interface GatewayStubCall {
  readonly method: string
  readonly params: Record<string, unknown> | undefined
}

export interface GatewayStub {
  readonly calls: GatewayStubCall[]
  readonly gw: GatewayClient
  readonly request: (method: string, params?: Record<string, unknown>) => Promise<unknown>
  readonly services: GatewayServices
}

/** Lightweight typed GatewayServices stub for OpenTUI component/overlay tests. */
export function makeGatewayStub(
  responder: (method: string, params?: Record<string, unknown>) => unknown | Promise<unknown> = () => ({ ok: true }),
  overrides: Partial<GatewayServices> = {},
): GatewayStub {
  const calls: GatewayStubCall[] = []
  const request = async (method: string, params?: Record<string, unknown>): Promise<unknown> => {
    calls.push({ method, params })
    return responder(method, params)
  }
  const gw = { request } as unknown as GatewayClient
  const services = {
    gw,
    ...overrides,
  } as unknown as GatewayServices
  return { calls, gw, request, services }
}

/** Default active-session fixture for SessionPicker / sidebar tests. */
export function makeSessionActiveList(
  overrides?: SessionActiveListResponse['sessions'],
): SessionActiveListResponse {
  return {
    sessions: overrides ?? [
      {
        current: true,
        id: 'live-main',
        message_count: 4,
        model: 'provider/main-model',
        status: 'working',
        title: 'Current implementation',
      },
      {
        activity: 'waiting for your answer',
        id: 'needs-input',
        message_count: 2,
        model: 'provider/main-model',
        status: 'waiting',
        title: 'Choose release target',
      },
    ],
  }
}

/** Default saved-session fixture for SessionPicker / resume tests. */
export function makeSessionSavedList(
  overrides?: SessionListResponse['sessions'],
): SessionListResponse {
  const nowSec = Math.floor(Date.now() / 1000)
  return {
    sessions: overrides ?? [
      {
        id: 'saved-main',
        kind: 'main',
        last_message_at: nowSec - 120,
        message_count: 12,
        preview: 'first authored prompt',
        started_at: nowSec - 86_400,
        title: 'Authentication audit',
      },
    ],
  }
}

/** Default session peek fixture. */
export function makeSessionPeek(
  overrides: Partial<SessionPeekResponse> = {},
): SessionPeekResponse {
  return {
    inflight: { assistant: 'Still checking the final file', streaming: true, user: 'Review the patch' },
    messages: [
      { role: 'user', text: 'Review the patch' },
      { role: 'assistant', text: 'I found one issue.' },
    ],
    session_id: 'live-main',
    status: 'working',
    ...overrides,
  }
}

/** Flush N microtask turns cleanly without wall-clock sleeps. */
export async function flushMicrotasks(turns = 5): Promise<void> {
  for (let i = 0; i < turns; i += 1) await Promise.resolve()
}

/** Minimal Socket stand-in backed by an EventEmitter for GatewayClient framing/lifecycle tests. */
export function makeFakeSocket(): Socket & EventEmitter {
  return Object.assign(new EventEmitter(), {
    destroy: vi.fn(),
    end: vi.fn(),
    setEncoding: vi.fn(),
    write: vi.fn((_frame: string, cb?: (error?: Error | null) => void) => {
      cb?.(null)
      return true
    }),
  }) as unknown as Socket & EventEmitter
}

export function attachFakeSocket(client: GatewayClient, socket: Socket): void {
  ;(client as unknown as { attachSocket: (sock: Socket) => void }).attachSocket(socket)
}

export interface RawClientHandle {
  readonly client: GatewayClient
  readonly calls: Array<{ method: string; params: Record<string, unknown> }>
  readonly priv: {
    approvalRespond: (params: Record<string, unknown>) => Promise<unknown>
    attachSocket: (sock: Socket) => void
    configSet: (params: Record<string, unknown>) => Promise<Record<string, unknown>>
    onLine: (line: string) => void
    rawRequest: (method: string, params?: Record<string, unknown>, timeoutMs?: number) => Promise<Record<string, unknown>>
    rememberSessionKey: (id: string, key: string) => void
  }
}

/** Create a GatewayClient with an instrumented rawRequest hook and typed private-method handle. */
export function makeRawClient(
  sessionKey: string,
  responder?: (method: string, params: Record<string, unknown>, timeoutMs?: number) => unknown | Promise<unknown>,
  projectDir = process.cwd(),
): RawClientHandle {
  const client = new GatewayClient({ projectDir, sessionKey })
  const calls: Array<{ method: string; params: Record<string, unknown> }> = []
  const priv = client as unknown as RawClientHandle['priv']
  if (responder) {
    priv.rawRequest = async (method, params = {}, timeoutMs?: number) => {
      calls.push({ method, params })
      return (await responder(method, params, timeoutMs)) as Record<string, unknown>
    }
  }
  return { client, calls, priv }
}

/** Build a reusable SlashContext + captured outputs for createSlashHandler tests. */
export function makeSlashFixture(
  request: ReturnType<typeof vi.fn>,
  catalog: null | SlashCatalog = null,
  initialHistory: Msg[] = [],
) {
  const dieWithCode = vi.fn()
  const sys: string[] = []
  const page: string[] = []
  const pages: Array<{ text: string; title?: string }> = []
  const send: string[] = []
  const dispatch: string[] = []
  const resetVisibleHistory = vi.fn()
  let historyItems: Msg[] = [...initialHistory]
  const setHistoryItems = vi.fn((update: Msg[] | ((items: Msg[]) => Msg[])) => {
    historyItems = typeof update === 'function' ? update(historyItems) : update
  })
  const context = {
    composer: {
      enqueue: vi.fn(), hasSelection: false, paste: vi.fn(), queueRef: { current: [] }, setInput: vi.fn(),
      selection: {
        captureScrolledRows: vi.fn(), clearSelection: vi.fn(), copySelection: vi.fn(),
        copySelectionNoClear: vi.fn(), getState: vi.fn(), shiftAnchor: vi.fn(), shiftSelection: vi.fn(), version: vi.fn(),
      },
    },
    gateway: { gw: { request }, rpc: request },
    local: { catalog, getHistoryItems: vi.fn(() => historyItems), getLastUserMsg: vi.fn(() => ''), maybeWarn: vi.fn(), setCatalog: vi.fn() },
    session: {
      closeSession: vi.fn(), die: vi.fn(), dieWithCode, guardBusySessionSwitch: vi.fn(),
      newLiveSession: vi.fn(), newSession: vi.fn(), resetVisibleHistory, resumeById: vi.fn(), setSessionStartedAt: vi.fn(),
    },
    slashFlightRef: { current: 0 },
    transcript: {
      dispatch: (text: string) => dispatch.push(text),
      page: (text: string, title?: string) => { page.push(text); pages.push({ text, ...(title ? { title } : {}) }) },
      panel: vi.fn(),
      send: (text: string) => send.push(text),
      setHistoryItems,
      sys: (text: string) => sys.push(text),
      trimLastExchange: vi.fn((items: Msg[]) => items),
    },
    voice: { setVoiceEnabled: vi.fn(), setVoiceRecordKey: vi.fn(), setVoiceTts: vi.fn() },
  } as unknown as SlashHandlerContext
  return { context, dieWithCode, dispatch, getHistoryItems: () => historyItems, page, pages, resetVisibleHistory, send, setHistoryItems, sys }
}

/** Build a GatewayEventHandlerContext + handler + captured transcript/sys calls. */
export function makeGatewayEventHarness(
  overrides: { bellOnComplete?: boolean; gw?: GatewayClient; isTTY?: boolean; setHistoryItems?: ReturnType<typeof vi.fn> } = {},
) {
  const appended: Msg[] = []
  const sys = vi.fn()
  const setHistoryItems = overrides.setHistoryItems ?? vi.fn()
  const ctx: GatewayEventHandlerContext = {
    composer: { setInput: vi.fn() },
    gateway: { gw: overrides.gw ?? ({} as GatewayClient), rpc: vi.fn(async () => null) },
    session: {
      STARTUP_RESUME_ID: '', colsRef: { current: 80 }, newSession: vi.fn(),
      recoverSidRef: { current: null }, resetSession: vi.fn(), resumeById: vi.fn(), setCatalog: vi.fn(),
    },
    submission: { submitRef: { current: vi.fn() } },
    system: {
      bellOnComplete: overrides.bellOnComplete ?? false,
      stdout: { isTTY: overrides.isTTY ?? false } as NodeJS.WriteStream,
      sys,
    },
    transcript: { appendMessage: message => appended.push(message), panel: vi.fn(), setHistoryItems: setHistoryItems as unknown as GatewayEventHandlerContext['transcript']['setHistoryItems'] },
    voice: { setProcessing: vi.fn(), setRecording: vi.fn(), setVoiceEnabled: vi.fn(), setVoiceTts: vi.fn() },
  }
  return { appended, ctx, handler: createGatewayEventHandler(ctx), setHistoryItems, sys }
}
