// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { HubRequestError, backoffDelay } from '../../client/hubConnection.js'
import { batch, ev, goLive, harness, settle } from './fakes.js'
import { reconnectHarness } from './support/mobileHarness.js'

const live = async (opts?: Parameters<typeof harness>[0]) => { const h = harness(opts); return { h, s: await goLive(h) } }

describe('HubConnection lifecycle', () => {
  it('does the hello exchange, goes live and keeps tokens out of the URL', async () => {
    const { h } = await live(); expect([h.conn.status().state, h.conn.helloInfo().userId, h.hub.all('hub.hello').length]).toEqual(['live', 'u1', 1])
  })
  it('treats an unauthorized hello as revoked and does not reconnect', async () => {
    const h = harness(); h.hub.handlers.set('hub.hello', () => ({ __error: { code: 'unauthorized', message: 'no' } }))
    await goLive(h); expect(h.conn.status().state).toBe('revoked'); h.timers.advance(120_000); await settle(); expect(h.hub.sockets).toHaveLength(1)
  })
  it('refreshes once and reconnects after an unauthorized hello instead of signing out', async () => {
    let checks = 0, hellos = 0
    const h = harness({ ensureSession: async () => { checks += 1; return 'ok' } })
    h.hub.handlers.set('hub.hello', () => (++hellos === 1 ? { __error: { code: 'unauthorized', message: 'session lapsed' } } : { principal: { id: 'u1', display_name: 'Ann' } }))
    await goLive(h); expect(h.conn.status().state).toBe('reconnecting')
    h.timers.advance(60_000); await settle(); h.hub.socket(h.hub.sockets.length - 1).open(); await settle()
    expect(h.conn.status().state).toBe('live'); expect(checks).toBeGreaterThanOrEqual(2)
  })
  it('signs out after an unauthorized hello only when the refresh is also denied', async () => {
    let checks = 0; const h = harness({ ensureSession: async () => (++checks === 1 ? 'ok' : 'denied') })
    h.hub.handlers.set('hub.hello', () => ({ __error: { code: 'unauthorized', message: 'no' } })); await goLive(h); expect(h.conn.status().state).toBe('revoked')
  })
  it('stops reconnecting after hub.revoked', async () => {
    const { h, s } = await live(); s.event('hub.revoked', { reason: 'revoked' }); expect(h.conn.status().state).toBe('revoked')
    s.drop(1008); h.timers.advance(120_000); await settle(); expect(h.hub.sockets).toHaveLength(1)
    expect([(await h.conn.command({ workspaceId: 'w1', sessionId: 's1', action: 'turn.cancel', args: {} })).state, h.hub.all('hub.command').length]).toEqual(['rejected', 0])
  })
  it('ends as revoked when the session refresh is denied on reconnect', async () => {
    let calls = 0; const { h, s } = await live({ ensureSession: async () => (++calls === 1 ? 'ok' : 'denied') })
    s.drop(); h.timers.advance(60_000); await settle(); expect([h.conn.status().state, h.hub.sockets.length]).toEqual(['revoked', 1])
  })
  it('reconnects with capped, jittered backoff', () => {
    const o = { baseMs: 500, maxMs: 30_000 }
    expect([backoffDelay(1, o, () => 0), backoffDelay(1, o, () => 1), backoffDelay(3, o, () => 1), backoffDelay(50, o, () => 0)]).toEqual([250, 500, 2000, 15_000])
    for (const a of [10, 20, 100]) expect(backoffDelay(a, o, () => 1)).toBe(30_000)
  })
  it('fails requests fast while offline', async () => { await expect(harness().conn.request('hub.usage')).rejects.toMatchObject({ code: 'offline' }) })
})

describe('HubConnection liveness and resume', () => {
  it('a foreground probe that is answered keeps the link and notifies verified listeners', async () => {
    const { h, s } = await live(); let verified = 0; h.conn.onLinkVerified(() => { verified += 1 })
    expect([await h.conn.verifyLink(), verified]).toEqual(['live', 0])
    expect([await h.conn.verifyLink(undefined, { notify: true }), verified, h.conn.status().state, s.framesFor('hub.hello').length, h.hub.sockets.length]).toEqual(['live', 1, 'live', 3, 1])
  })
  it('heartbeat probes never notify verified listeners; resume does (P2-1)', async () => {
    const { h, s } = await live({ heartbeatMs: 25_000 }); let verified = 0; h.conn.onLinkVerified(() => { verified += 1 })
    for (let i = 0; i < 3; i += 1) { h.timers.advance(25_000); await settle() }
    expect(s.framesFor('hub.hello').length).toBeGreaterThanOrEqual(4); expect(verified).toBe(0); h.conn.resume(); await settle(); expect(verified).toBe(1)
  })
  it('a silent probe on a socket that reads live drops it and reconnects within the probe timeout', async () => {
    const { h, s: first } = await live(); h.hub.handlers.set('hub.hello', () => undefined)
    const p = h.conn.verifyLink(); await settle(); h.timers.advance(4_000)
    expect([await p, first.closedWith, h.conn.status().state]).toEqual(['reconnecting', 1000, 'connecting'])
    await settle(); expect(h.hub.sockets).toHaveLength(2); h.hub.handlers.set('hub.hello', () => ({ principal: { id: 'u1', display_name: 'Ann' } }))
    h.hub.socket(1).open(); await settle(); expect(h.conn.status().state).toBe('live')
  })
  it('a refusal still proves the socket carries frames', async () => {
    const { h } = await live(); h.hub.handlers.set('hub.hello', () => ({ __error: { code: 'rate_limited', message: 'slow down' } }))
    expect([await h.conn.verifyLink(), h.hub.sockets.length]).toEqual(['live', 1])
  })
  it('two consecutive request timeouts on a live link restart it', async () => {
    const { h } = await live(); h.hub.handlers.set('hub.usage', () => undefined)
    const a = h.conn.request('hub.usage').catch((e: unknown) => e), b = h.conn.request('hub.usage').catch((e: unknown) => e)
    h.timers.advance(16_000); expect(await a).toMatchObject({ code: 'timeout' }); expect(await b).toMatchObject({ code: 'timeout' })
    expect(h.conn.status().state).toBe('connecting'); await settle(); expect(h.hub.sockets).toHaveLength(2)
  })
  it('a single timeout followed by any frame does not restart the link', async () => {
    const { h, s } = await live(); h.hub.handlers.set('hub.usage', () => undefined)
    const a = h.conn.request('hub.usage').catch((e: unknown) => e); h.timers.advance(16_000); await a
    s.event('hub.presence', { workspace_id: 'w1', entries: [] })
    const b = h.conn.request('hub.usage').catch((e: unknown) => e); h.timers.advance(16_000); await b
    expect([h.conn.status().state, h.hub.sockets.length]).toEqual(['live', 1])
  })
  it('resume on a reconnecting link reconnects at once with the backoff reset', async () => {
    const { h, s } = await live(); s.drop(1006); expect(h.conn.status()).toMatchObject({ state: 'reconnecting', attempt: 1 })
    h.conn.resume(); expect(h.conn.status().state).toBe('connecting'); await settle(); expect(h.hub.sockets).toHaveLength(2)
    h.hub.socket(1).open(); await settle(); expect(h.conn.status().state).toBe('live')
  })
  it('keeps no reconnect timer while hidden and reconnects on resume', async () => {
    const { h, s } = await live(); h.conn.setVisible(false); s.drop(1006); expect(h.conn.status().state).toBe('reconnecting')
    h.timers.advance(10 * 60_000); await settle(); expect(h.hub.sockets).toHaveLength(1); h.conn.resume(); await settle(); expect(h.hub.sockets).toHaveLength(2)
  })
  it('parks a reconnect that was already scheduled when the page hides', async () => {
    const { h, s } = await live(); s.drop(1006); h.conn.setVisible(false); h.timers.advance(60_000); await settle()
    expect(h.hub.sockets).toHaveLength(1); h.conn.resume(); await settle(); expect(h.hub.sockets).toHaveLength(2)
  })
  it('resume on a live link probes it rather than reconnecting', async () => {
    const { h, s } = await live(); h.conn.resume(); await settle(); expect([s.framesFor('hub.hello').length, h.hub.sockets.length]).toEqual([2, 1])
  })
  it('an attempt that never opens is dropped after the connect deadline and retried', async () => {
    const h = harness({ connectTimeoutMs: 5_000 }); h.conn.connect(); await settle(); expect(h.hub.sockets).toHaveLength(1)
    h.timers.advance(5_000); expect(h.conn.status()).toMatchObject({ state: 'reconnecting', lastError: 'The Hub did not answer' }); expect(h.hub.socket(0).closedWith).toBe(1000)
    h.timers.advance(1_000); await settle(); expect(h.hub.sockets).toHaveLength(2); h.hub.socket(1).open(); await settle(); expect(h.conn.status().state).toBe('live')
    h.timers.advance(10_000); await settle(); expect([h.conn.status().state, h.hub.sockets.length]).toEqual(['live', 2])
  })
  it('a quiet live link is probed on the heartbeat; a busy one is not', async () => {
    const { h, s } = await live({ heartbeatMs: 25_000 }); h.timers.advance(25_000); await settle(); expect(s.framesFor('hub.hello')).toHaveLength(2)
    h.timers.advance(10_000); s.event('hub.presence', { workspace_id: 'w1', entries: [] }); h.timers.advance(15_000); await settle(); expect(s.framesFor('hub.hello')).toHaveLength(2)
  })
  it('caps the default backoff at 8 seconds', () => { expect(backoffDelay(30, undefined, () => 1)).toBe(8_000) })
  it('does nothing on resume after revocation', async () => {
    const { h, s } = await live(); s.event('hub.revoked', { reason: 'revoked' }); h.conn.resume()
    expect(await h.conn.verifyLink()).toBe('skipped'); await settle(); expect(h.hub.sockets).toHaveLength(1)
  })
})

describe('HubConnection frames', () => {
  it('refuses inbound frames over the limit', async () => {
    const { h, s } = await live(); s.handlers.message('x'.repeat(1024 * 1024 + 10)); expect(h.errors.at(-1)).toMatchObject({ code: 'frame_too_large' })
  })
  it('refuses to send a frame over the limit', async () => {
    const { h } = await live(); await expect(h.conn.request('hub.usage', { blob: 'x'.repeat(1_100_000) })).rejects.toMatchObject({ code: 'frame_too_large' })
  })
  it('reports malformed frames without crashing', async () => {
    const { h, s } = await live(); s.handlers.message('not json'); s.handlers.binary(); expect([h.errors.length, h.conn.status().state]).toEqual([2, 'live'])
  })
  it('times a request out as uncertain', async () => {
    const { h } = await live(); h.hub.handlers.set('hub.usage', () => undefined)
    const caught = h.conn.request('hub.usage').catch((e: unknown) => e); h.timers.advance(16_000); const err = await caught
    expect(err).toBeInstanceOf(HubRequestError); expect(err).toMatchObject({ code: 'timeout', uncertain: true })
  })
})

describe('HubConnection subscriptions', () => {
  it('applies events once, in order, and acks only after applying', async () => {
    const { h, s } = await live(), order: string[] = [], applied: string[] = []
    h.hub.handlers.set('hub.events.ack', p => { order.push(`ack:${String(p.cursor)}`); return {} })
    h.conn.subscribe({ workspaceIds: ['w1'] }, { apply: e => { applied.push(e.event_id); order.push(`apply:${e.sequence}`) }, reset: () => undefined }, { cursor: 'base' })
    await settle(); expect(s.framesFor('hub.events.subscribe')[0]?.params.after_cursor).toBe('base')
    const e1 = ev(1); batch(s, 'sub1', [e1, ev(2)], 'T2'); batch(s, 'sub1', [e1, ev(3)], 'T3'); await settle()
    expect([applied.length, order]).toEqual([3, ['apply:1', 'apply:2', 'ack:T2', 'apply:3', 'ack:T3']])
  })
  it('resumes after a reconnect from the last applied cursor', async () => {
    const { h, s } = await live(), handle = h.conn.subscribe({ workspaceIds: ['w1'], sessionIds: ['s1'] }, { apply: () => undefined, reset: () => undefined }, { cursor: 'base' })
    await settle(); batch(s, 'sub1', [ev(1), ev(2)], 'T2'); await settle(); expect(handle.cursor()).toBe('T2')
    const second = await reconnectHarness(h, s, 1000)
    expect(h.conn.status().state).toBe('live'); expect(second.framesFor('hub.events.subscribe')[0]?.params).toMatchObject({ workspace_ids: ['w1'], session_ids: ['s1'], after_cursor: 'T2' })
  })
  it('resets from a snapshot on a stream gap and can replay from the start', async () => {
    const { h, s } = await live(), reasons: string[] = []
    h.conn.subscribe({ workspaceIds: ['w1'] }, { apply: () => undefined, reset: ({ reason }) => { reasons.push(reason); return { fromStart: true } } })
    await settle(); s.event('hub.stream_gap', { subscription_id: 'sub1', reason: 'stream_replaced', watermark: 'W9' }); await settle()
    const subs = s.framesFor('hub.events.subscribe')
    expect([reasons, subs.length, subs[1]?.params.after_cursor, s.framesFor('hub.events.unsubscribe')[0]?.params.subscription_id]).toEqual([['stream_replaced'], 2, undefined, 'sub1'])
  })
  it('treats an expired cursor on subscribe as a reset', async () => {
    const { h, s } = await live(), reasons: string[] = []
    h.hub.handlers.set('hub.events.subscribe', () => ({ subscription_id: 'subX', watermark: 'W5', oldest_cursor: 'O', reset_required: true }))
    h.conn.subscribe({ workspaceIds: ['w1'] }, { apply: () => undefined, reset: ({ reason }) => { reasons.push(reason); return { cursor: 'S1' } } }, { cursor: 'old' })
    await settle(); expect([reasons, s.framesFor('hub.events.subscribe').at(-1)?.params.after_cursor]).toEqual([['retention'], 'S1'])
  })
  it('resets when applying an event throws, without acking that batch', async () => {
    const { h, s } = await live(), reasons: string[] = []
    h.conn.subscribe({ workspaceIds: ['w1'] }, { apply: e => { if (e.sequence === 2) throw new Error('boom') }, reset: ({ reason }) => { reasons.push(reason); return { cursor: 'S' } } }, { cursor: 'base' })
    await settle(); batch(s, 'sub1', [ev(1), ev(2)], 'T2'); await settle()
    expect([reasons, s.framesFor('hub.events.ack').length, s.framesFor('hub.events.subscribe').at(-1)?.params.after_cursor]).toEqual([['apply_failed'], 0, 'S'])
  })
  it('tolerates holes in scoped sequences but flags them when contiguity is required', async () => {
    for (const contiguous of [false, true]) {
      const { h, s } = await live({ contiguousSequences: contiguous }), applied: number[] = [], reasons: string[] = []
      h.conn.subscribe({ workspaceIds: ['w1'] }, { apply: e => { applied.push(e.sequence) }, reset: ({ reason }) => { reasons.push(reason); return { cursor: 'S' } } }, { cursor: 'base' })
      await settle(); batch(s, 'sub1', [ev(1), ev(5)], 'T5'); await settle()
      expect([applied, reasons]).toEqual(contiguous ? [[1], ['sequence_gap']] : [[1, 5], []])
    }
  })
  it('ignores events for an unknown subscription', async () => {
    const { h, s } = await live(), applied: number[] = []
    h.conn.subscribe({ workspaceIds: ['w1'] }, { apply: e => { applied.push(e.sequence) }, reset: () => undefined }, { cursor: 'base' })
    await settle(); batch(s, 'someone-else', [ev(1)], 'T1'); await settle(); expect(applied).toEqual([])
  })
})

describe('HubConnection commands', () => {
  const command = { workspaceId: 'w1', sessionId: 's1', action: 'permission.respond', args: { request_id: 'r1', response: 'approve' } } as const
  it('sends once and asks for the outcome when the acknowledgement is lost', async () => {
    const { h, s } = await live()
    h.hub.handlers.set('hub.command', () => undefined); h.hub.handlers.set('hub.command.status', p => ({ ok: true, command_id: p.command_id, state: 'accepted', result: {} }))
    const pending = h.conn.command({ ...command, commandId: 'cmd-1' }); await settle(); expect(s.framesFor('hub.command')).toHaveLength(1)
    await reconnectHarness(h, s, 1000); expect([(await pending).state, h.hub.all('hub.command').length]).toEqual(['accepted', 1])
    const status = h.hub.all('hub.command.status'); expect(status).toHaveLength(1); expect(status[0]?.params).toEqual({ workspace_id: 'w1', session_id: 's1', command_id: 'cmd-1' })
  })
  it('reports unknown, never replays, when the link does not come back', async () => {
    const { h, s } = await live(); h.hub.handlers.set('hub.command', () => undefined)
    const pending = h.conn.command({ ...command, commandId: 'cmd-2' }); await settle(); s.drop(1006); await settle(); h.timers.advance(21_000); await settle()
    expect(await pending).toMatchObject({ state: 'unknown', ok: false }); expect([h.hub.all('hub.command').length, h.hub.all('hub.command.status').length]).toEqual([1, 0])
  })
  it('does not send anything while offline', async () => {
    const h = harness(); expect([(await h.conn.command({ ...command })).state, h.hub.sockets.length]).toEqual(['rejected', 0])
  })
  it('maps a server rejection to a rejected result, not a retry', async () => {
    const { h } = await live(); h.hub.handlers.set('hub.command', () => ({ __error: { code: 'forbidden', message: 'not permitted' } }))
    expect(await h.conn.command({ ...command })).toMatchObject({ ok: false, state: 'rejected', error: { code: 'forbidden' } }); expect(h.hub.all('hub.command')).toHaveLength(1)
  })
  it('keeps the interaction-already-resolved answer from the Hub', async () => {
    const { h } = await live(); h.hub.handlers.set('hub.command', p => ({ ok: false, command_id: p.command_id, state: 'rejected', error: { code: 'interaction_already_resolved', message: 'Resolved by Bob' } }))
    expect((await h.conn.command({ ...command })).error).toEqual({ code: 'interaction_already_resolved', message: 'Resolved by Bob' })
  })
})

describe('scoped bridges', () => {
  it('routes events only to the view whose scope matches and adds scope to scoped methods', async () => {
    const { h, s } = await live(), seen: string[] = []
    h.conn.subscribe({ workspaceIds: ['w1', 'w2'] }, { apply: () => undefined, reset: () => undefined }, { cursor: 'base' }); await settle()
    h.hub.handlers.set('hub.history', p => ({ history: p }))
    const session = h.conn.bridge({ workspaceId: 'w1', sessionId: 's1' }), other = h.conn.bridge({ workspaceId: 'w2' })
    session.onEvent(e => seen.push(`session:${e.event_id}`)); other.onEvent(e => seen.push(`other:${e.event_id}`))
    batch(s, 'sub1', [ev(1, { event_id: 'a' }), ev(2, { event_id: 'b', session_id: 's2' }), ev(3, { event_id: 'c', workspace_id: 'w2', session_id: 's9' })], 'T3'); await settle()
    expect(seen).toEqual(['session:a', 'other:c']); expect((await session.call('hub.history', { limit: 5 })).history).toMatchObject({ workspace_id: 'w1', session_id: 's1', limit: 5 })
    await expect(session.call('session.history')).rejects.toMatchObject({ code: 'invalid_request' }); session.dispose()
  })
})
