// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { vi } from 'vitest'

import type { HubConnection } from '../../../client/hubConnection.js'
import { createHubController, type HubController } from '../../../client/hubController.js'
import { createHubStore, type HubState, type HubStore } from '../../../client/hubStore.js'
import type { VoiceModelTier } from '../../../client/voiceModelManifest.js'
import { browserCallModels } from '../../voice/call/browser.js'
import { CallEngine, type CallOutput } from '../../voice/call/engine.js'
import type { CallReply } from '../../voice/call/logic.js'
import type { CallModels, CallWorkerRequest, CallWorkerResponse } from '../../voice/call/protocol.js'
import type { CaptureInterruption, LiveCapture } from '../../voice/liveCapture.js'
import { goLive, harness, settle, type FakeHub, type FakeSocket, type Harness, type Reply } from '../fakes.js'

export interface MobileDeferred<T> { readonly promise: Promise<T>; readonly resolve: (v: T) => void; readonly reject: (r?: unknown) => void }
export function makeDeferred<T = void>(): MobileDeferred<T> {
  let resolve!: (v: T) => void, reject!: (r?: unknown) => void
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej })
  return { promise, resolve, reject }
}

export const drainMicrotasks = async (steps = 16): Promise<void> => { for (let i = 0; i < steps; i += 1) await Promise.resolve() }
export const plainHtml = (html: string): string => html.replaceAll('<!-- -->', '').replaceAll('&#x27;', "'").replaceAll('&quot;', '"')

export interface LiveMobileHarness extends Harness { readonly controller: HubController; readonly socket: FakeSocket; readonly store: HubStore; readonly settle: () => Promise<void> }
export interface LiveHarnessOpts {
  readonly start?: boolean; readonly initialState?: HubState; readonly clock?: boolean; readonly selfUserId?: string
  readonly handlers?: Readonly<Record<string, (params: Record<string, unknown>, socket: FakeSocket) => Reply>>
}

export async function createLiveMobileHarness(setup?: (hub: FakeHub) => void, opts: LiveHarnessOpts = {}): Promise<LiveMobileHarness> {
  const h = harness()
  h.hub.handlers.set('hub.workspaces.list', () => ({ workspaces: [] }))
  h.hub.handlers.set('hub.machines.list', () => ({ machines: [] }))
  if (opts.handlers) for (const [m, fn] of Object.entries(opts.handlers)) h.hub.handlers.set(m, fn)
  setup?.(h.hub)
  const store = createHubStore(opts.initialState)
  const controller = createHubController({ connection: h.conn, store, ...(opts.clock ? { timers: h.timers, now: () => h.timers.now } : {}) })
  const socket = await goLive(h)
  if (opts.start) controller.start()
  if (opts.selfUserId !== undefined) store.dispatch({ type: 'self', userId: opts.selfUserId })
  return { ...h, controller, socket, store, settle }
}

export async function reconnectHarness(h: Harness, socket: FakeSocket, advanceMs = 10_000): Promise<FakeSocket> {
  socket.drop(1006); await settle(); h.timers.advance(advanceMs); await settle()
  const next = h.hub.sockets.at(-1)!; next.open(); await settle(); return next
}

export function makeFakeConnection(): { connection: HubConnection; notice: (t: string, p: Record<string, unknown>) => void; requests: string[] } {
  const listeners = new Set<(t: string, p: Readonly<Record<string, unknown>>) => void>(), requests: string[] = []
  const connection = {
    status: () => ({ state: 'closed' as const }), helloInfo: () => ({}), onStatus: () => () => undefined,
    onNotice: (l: (t: string, p: Readonly<Record<string, unknown>>) => void) => { listeners.add(l); return () => { listeners.delete(l) } },
    connect: () => undefined, close: () => undefined, request: async (m: string) => { requests.push(m); return {} },
  } as unknown as HubConnection
  return { connection, notice: (t, p) => { for (const l of listeners) l(t, p) }, requests }
}

export const makeAutopilotRowWire = (overrides: Readonly<Record<string, unknown>> = {}): Record<string, unknown> => ({
  workspace_id: 'w1', label: 'Mac · app', enabled: true, instruction: 'Keep going',
  expires_at: '2026-10-25T00:00:00.000Z', enabled_by: { id: 'u1', name: 'Ann' }, updated_at: '2026-10-24T10:00:00.000Z', active: true, ...overrides,
})

export const callFrame = (value = 0): Float32Array => new Float32Array(512).fill(value)

export function makeCallRig(opts: { readonly sequencedIds?: boolean; readonly settleSteps?: number } = {}) {
  let latest = { frame: (_s: Float32Array) => {}, interrupt: (_e: CaptureInterruption) => {} }, resumeResult = true, playbackSignal: AbortSignal | undefined
  const closes: ReturnType<typeof vi.fn>[] = []
  const open = vi.fn(async (): Promise<LiveCapture> => {
    const entry = { frame: (_s: Float32Array) => {}, interrupt: (_e: CaptureInterruption) => {} }; latest = entry
    const close = vi.fn(); closes.push(close)
    return { sampleRate: 16_000, onFrame: n => { entry.frame = n }, onInterruption: n => { entry.interrupt = n }, resume: async () => resumeResult, close }
  })
  const model: CallModels = {
    load: vi.fn(async (tier: VoiceModelTier) => ({ tier })), vad: vi.fn(async s => Number(s[0])), resetVad: vi.fn(),
    transcribe: vi.fn(async () => 'What needs me?'), synthesize: vi.fn(async () => ({ samples: callFrame(), sampleRate: 24_000 })), dispose: vi.fn(),
  }
  const output: CallOutput = {
    unlock: vi.fn(async () => undefined), speak: vi.fn(async () => undefined), flush: vi.fn(), close: vi.fn(),
    play: vi.fn(async (_a, sig) => { playbackSignal = sig; await new Promise<void>(r => { sig.addEventListener('abort', () => r(), { once: true }) }) }),
  }
  const reply = vi.fn(async (_t: string, _s: AbortSignal, _o: () => void, _id: string): Promise<CallReply> => ({ id: 'reply', role: 'xerxes', text: 'First sentence. Second sentence.' }))
  let ids = 0
  const engine = new CallEngine({ capture: { open }, models: () => model, output: () => output, reply, ...(opts.sequencedIds ? { messageId: () => `m${++ids}` } : {}) })
  const steps = opts.settleSteps ?? 12
  const feed = async (n: number, prob: number) => { for (let i = 0; i < n; i += 1) { latest.frame(callFrame(prob)); await drainMicrotasks(steps) } }
  const utterance = async () => { await feed(10, 0.8); await feed(22, 0); await drainMicrotasks(steps) }
  return { engine, model, output, reply, open, closes, feed, utterance, get close() { return closes[0]! }, playbackSignal: () => playbackSignal, interrupt: (e: CaptureInterruption) => latest.interrupt(e), setResume: (v: boolean) => { resumeResult = v } }
}

export class FakeCallWorker {
  static current: FakeCallWorker; static instances: FakeCallWorker[] = []
  readonly messages: CallWorkerRequest[] = []; readonly transfers: Transferable[][] = []
  onmessage: ((e: MessageEvent<CallWorkerResponse>) => void) | undefined; onerror: ((e: ErrorEvent) => void) | undefined; terminate = vi.fn()
  constructor(readonly url: string, readonly options?: WorkerOptions) { FakeCallWorker.current = this; FakeCallWorker.instances.push(this) }
  postMessage(req: CallWorkerRequest, transfers: Transferable[] = []): void { this.messages.push(req); this.transfers.push(transfers) }
  reply(msg: CallWorkerResponse): void { this.onmessage?.(new MessageEvent('message', { data: msg })) }
  lastId(): number { return this.messages.at(-1)!.id }
}

export const fakeRecognizer = () => ({ transcribe: vi.fn(async (_samples: Float32Array, _signal: AbortSignal) => 'Hello Xerxes.') })

/** Standard tier, loaded: the pause detector first, then the voice worker that speaks replies. */
export async function loadFakeCallModels() {
  FakeCallWorker.instances = []; vi.stubGlobal('Worker', FakeCallWorker)
  const recognizer = fakeRecognizer(), model = browserCallModels(recognizer), vad = FakeCallWorker.current
  const loading = model.load('standard', () => undefined, new AbortController().signal)
  await drainMicrotasks(8); vad.reply({ id: vad.lastId(), type: 'loaded', tier: 'standard' }); await drainMicrotasks(8)
  const voice = FakeCallWorker.current
  voice.reply({ id: voice.lastId(), type: 'loaded', tier: 'standard' }); await loading
  return { model, vad, voice, recognizer }
}

export function makeMemoryStorage() {
  const data = new Map<string, string>()
  const s = { data, full: false, getItem: (k: string) => data.get(k) ?? null, setItem: (k: string, v: string) => { if (s.full) throw new Error('QuotaExceededError'); data.set(k, v) }, removeItem: (k: string) => { data.delete(k) } }
  return s
}
