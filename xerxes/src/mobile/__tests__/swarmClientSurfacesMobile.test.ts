// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, it, vi } from 'vitest'

import { VoiceLink } from '../../client/voiceLink.js'
import { createVoiceStateStore } from '../../client/voiceState.js'
import { createHubHttp } from '../api.js'
import { pairingAwait, startPairingSession, type PairAction } from '../pairing.js'
import { CALL_WAITING_FOR_HUB } from '../voice/call/engine.js'
import { VoiceClientCore } from '../voice/core.js'
import { drainMicrotasks, makeCallRig, makeMemoryStorage } from './support/mobileHarness.js'
import { FakeVoiceHub, flush } from './voiceFakes.js'

describe('Mobile PWA client/gateway surface fixes', () => {
  afterEach(() => vi.useRealTimers())

  it('CallEngine flushes deferred offline pendingSend after transient noise settles on a reconnected link', async () => {
    const f = makeCallRig({ settleSteps: 12 }), transcripts: (string | null)[] = ['Deploy staging', null], sent: { text: string; messageId: string }[] = []
    vi.mocked(f.model.transcribe).mockImplementation(async () => transcripts.shift() ?? null)
    vi.mocked(f.output.play).mockResolvedValue(undefined)
    f.reply.mockImplementation(async (text, _s, _t, messageId) => { sent.push({ text, messageId }); return { id: 'reply-1', text: 'Deploying now.', role: 'assistant' } })
    await f.engine.start('standard'); f.engine.setConnected(false)
    await f.feed(6, 0.9); await f.feed(23, 0)
    expect(sent).toEqual([]); expect(f.engine.getSnapshot().notice).toBe(CALL_WAITING_FOR_HUB)
    await f.feed(6, 0.9); expect(f.engine.getSnapshot().phase).toBe('hearing')
    f.engine.setConnected(true); expect(sent).toEqual([])
    await f.feed(23, 0); await drainMicrotasks()
    expect(sent).toHaveLength(1); expect(sent[0]!.text).toBe('Deploy staging'); expect(sent[0]!.messageId).toBeTruthy(); f.engine.hangup()
  })

  it('VoiceClientCore deduplicates concurrent ensureLink() calls and rejects pending waiters on dropLink()', async () => {
    const hub = new FakeVoiceHub(); let created = 0
    const core = new VoiceClientCore({ createLink: () => (++created, new VoiceLink({ url: 'wss://hub.test/api/hub/v1/voice', socketFactory: hub.factory })), output: undefined, state: createVoiceStateStore() })
    const first = core.ensureLink(), second = core.ensureLink()
    expect([created, hub.sockets.length, hub.sockets[0]!.closedWith]).toEqual([1, 1, undefined])
    await flush(); const [link1, link2] = await Promise.all([first, second])
    expect(link1).toBe(link2); expect(hub.sockets[0]!.closedWith).toBeUndefined()
    const readyWaiter = core.waitReady('utt-1', 10_000); core.dropLink()
    await expect(readyWaiter).rejects.toThrow('voice connection closed'); expect(hub.sockets[0]!.closedWith).toBe(1000)
  })

  it('startPairingSession consumes a one-time pairing code only once across remounts and clears poll timers on cancel', async () => {
    vi.useFakeTimers()
    const storage = makeMemoryStorage(), consumed = { current: false }, actions: PairAction[] = []
    let pairedCount = 0, consumeCalls = 0, refreshCalls = 0, confirmed = false
    const http = {
      consumePairing: async () => (++consumeCalls > 1 ? { status: 'rejected' as const, message: 'Token already spent' } : { status: 'accepted' as const, active: false, comparisonCode: '4829' }),
      refresh: async () => (++refreshCalls, confirmed ? { status: 'ok' as const, csrfToken: 'csrf-1' } : { status: 'pending' as const }),
    }
    const base = { read: { kind: 'found' as const, fragment: { pairingId: 'pair_1', code: 'one-time-secret' } }, consumed, http, deviceLabel: 'iPhone', storage, dispatch: (a: PairAction) => actions.push(a), onPaired: () => { pairedCount += 1 }, pollMs: 500, maxWaitMs: 30_000 }
    const stopFirst = startPairingSession({ ...base, now: () => 1_000 }); await drainMicrotasks()
    expect([consumeCalls, consumed.current, refreshCalls]).toEqual([1, true, 1])
    stopFirst(); expect(vi.getTimerCount()).toBe(0)
    const stopSecond = startPairingSession({ ...base, now: () => 1_500 }); await drainMicrotasks(); expect(consumeCalls).toBe(1)
    confirmed = true; await vi.advanceTimersByTimeAsync(500); await drainMicrotasks()
    expect(pairedCount).toBe(1); expect(actions).toContainEqual({ type: 'confirmed' }); stopSecond()
  })

  it('pairingAwait rejects non-finite expiry values and HubHttp keepAlive re-arms on 202 pending responses', async () => {
    const storage = makeMemoryStorage(); storage.setItem('xerxes.pair.awaiting', '{"until":1e400,"comparison":"1234"}')
    expect([pairingAwait(storage, 1_000), storage.getItem('xerxes.pair.awaiting')]).toEqual([undefined, null])
    const nowMs = 10_000, scheduled: { cb: () => void; ms: number; cleared: boolean }[] = [], seq = [200, 202, 200]
    const timers = {
      setTimeout(cb: () => void, ms: number) { const e = { cb, ms, cleared: false }; scheduled.push(e); return e },
      clearTimeout(h: unknown) { if (h && typeof h === 'object') (h as { cleared: boolean }).cleared = true },
    }
    const http = createHubHttp(async () => { const s = seq.shift() ?? 200; return new Response(JSON.stringify(s === 200 ? { csrf_token: 'tok', session_expires_at: new Date(nowMs + 100_000).toISOString() } : {}), { status: s }) }, { now: () => nowMs, timers })
    const stop = http.keepAlive(() => true); await http.refresh()
    const first = scheduled.findLast(i => !i.cleared); expect(first).toBeDefined()
    first!.cb(); await drainMicrotasks()
    expect(scheduled.findLast(i => !i.cleared && i !== first)?.ms).toBe(30_000); stop()
  })
})
