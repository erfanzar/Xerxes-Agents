// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, beforeEach, describe, expect, jest, spyOn, test } from 'bun:test'
import { BlockBuilder } from '../src/desktop/renderer/blocks.js'
import { daemonCompatibilityWarning } from '../src/desktop/renderer/buildInfo.js'
import { STOP_CONFIRM_MS, Store, applyInflightTurn, type XerxesLike } from '../src/desktop/renderer/store.js'
import type { DaemonEvent, SessionRow } from '../src/desktop/renderer/types.js'
import { DEFAULT_DESKTOP_INIT_RESULT as INIT, FakeDesktopBridge, defaultDesktopResponder, withDesktopWindow, type DesktopBridgeResponder } from './support/desktopHarness.js'

const tick = async (n = 24): Promise<void> => { for (let i = 0; i < n; i++) await Promise.resolve() }
const editCall = (path: string, oldString: string, newString: string, id = 't1'): DaemonEvent => ({ type: 'tool_call', payload: { id, name: 'FileEditTool', arguments: JSON.stringify({ file_path: path, old_string: oldString, new_string: newString }) } })
const acpBinding = (session_id: string) => ({ session_id, agent_id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp', cwd: '/repo', connected: true })
const RUNNING_ELSEWHERE = "Error invoking remote method 'daemon:call': Error: rpc -32000: Validation error for session_id: is still running a turn under another connection; wait for it to finish before resuming it here"
const defaultResp: DesktopBridgeResponder = m => (m === 'turn.steer' ? { ok: true } : defaultDesktopResponder(m))
const okInit = (m: string) => (m === 'initialize' ? INIT : { ok: true, sessions: [] })
const callsOf = (b: FakeDesktopBridge, m: string) => b.calls.filter(c => c.method === m)
const hasCall = (b: FakeDesktopBridge, m: string) => b.calls.some(c => c.method === m)

type BootRespond = (m: string, p: Record<string, unknown>, b: FakeDesktopBridge) => Record<string, unknown> | Promise<Record<string, unknown>>
async function boot(respond: BootRespond = defaultResp, extra?: Record<string, unknown>) {
  const bridge: FakeDesktopBridge = new FakeDesktopBridge((m, p) => respond(m, p, bridge))
  if (extra) Object.assign(bridge, extra)
  const restore = withDesktopWindow(bridge), store = new Store()
  store.start(bridge); await tick()
  return { bridge, store, restore }
}
async function withBoot(fn: (ctx: { bridge: FakeDesktopBridge; store: Store }) => Promise<void> | void, respond: BootRespond = okInit, extra?: Record<string, unknown>) {
  const { bridge, store, restore } = await boot(respond, extra)
  try { await fn({ bridge, store }) } finally { restore() }
}

describe('Store workspace folds', () => {
  let bridge: FakeDesktopBridge, store: Store, restore: () => void
  const snap = () => store.getSnapshot()
  beforeEach(() => { bridge = new FakeDesktopBridge(defaultResp); restore = withDesktopWindow(bridge); store = new Store(); store.start(bridge) })
  afterEach(() => restore())

  test('compaction shows its progress until the task is free, and the composer says why it waits', async () => {
    await tick(); expect(snap().compacting).toBeUndefined()
    bridge.push('status_update', { turn_count: 4, llm_steps: 9 })
    bridge.push('status_update', { kind: 'compressing', text: 'Compacting 796 message(s) with claude-code/opus…' })
    expect(snap().compacting).toBe('Compacting 796 message(s) with claude-code/opus…')
    bridge.push('status_update', { kind: 'compressing', text: 'Compacting: summary request 2…' })
    expect(snap().compacting).toBe('Compacting: summary request 2…')
    bridge.push('status_update', { context_tokens: 500_000 })
    expect(snap().compacting).toBe('Compacting: summary request 2…')
    bridge.push('status_update', { turn_count: 4, llm_steps: 9 })
    expect(snap().compacting).toBeUndefined()
  })

  test('an edit the tool rejected is not counted as a changed file', async () => {
    const failure = 'Tool execution failed: Function WriteFile: Validation error for file_path: already exists'
    await tick(); bridge.push('turn_begin', { user_input: 'edit it' })
    bridge.push(editCall('src/kept.ts', 'one', 'two', 'ok').type, editCall('src/kept.ts', 'one', 'two', 'ok').payload)
    bridge.push('tool_result', { tool_call_id: 'ok', name: 'FileEditTool', return_value: 'done', permitted: true })
    bridge.push(editCall('src/refused.ts', 'one', 'two', 'bad').type, editCall('src/refused.ts', 'one', 'two', 'bad').payload)
    bridge.push('tool_result', { tool_call_id: 'bad', name: 'FileEditTool', return_value: failure, permitted: true })
    bridge.push('turn_end', { stop_reason: 'completed' })
    expect(snap().changes.map(c => c.path)).toEqual(['src/kept.ts'])
  })

  test('a classified retry keeps the visible prefix and appends the recovered suffix exactly once', async () => {
    await tick(); bridge.push('turn_begin', { user_input: 'review this' })
    bridge.push('text_part', { text: 'Here is the result' })
    bridge.push('status_update', { kind: 'network_retry', cause: 'interrupted', attempt: 1, delay: 1000 })
    bridge.push('status_update', { kind: 'provider_wait' }); bridge.push('status_update', { kind: 'provider_ready' })
    bridge.push('text_part', { text: ': done.' }); bridge.push('turn_end', { stop_reason: 'completed' })
    expect(snap().blocks.filter(b => b.kind === 'agent').map(b => b.text)).toEqual(['Here is the result: done.'])
  })

  test('keeps only the current provider retry in active-turn state and clears it at turn boundaries', async () => {
    await tick(); bridge.push('turn_begin', { text: 'review this' })
    const blocks = snap().blocks
    const retry = (attempt: number) => bridge.push('status_update', { kind: 'network_retry', cause: 'empty_reply', attempt, delay: 4_000, text: 'private upstream error' })
    for (let attempt = 1; attempt <= 4; attempt++) retry(attempt)
    bridge.push('status_update', { kind: 'provider_wait' })
    expect(snap().retryProgress).toMatchObject({ reason: 'Empty reply', attempt: 4, delayMs: 4_000 })
    expect(snap().blocks).toEqual(blocks)
    expect(snap().log.some(row => row.summary === 'Empty reply · retry 4')).toBe(true)
    expect(JSON.stringify(snap().log)).not.toContain('private upstream error')
    bridge.push('status_update', { kind: 'provider_ready' })
    expect(snap()).toMatchObject({ networkRetrying: false, retryProgress: null })
    retry(5); bridge.push('turn_end', { stop_reason: 'cancelled', cancelled: true })
    expect(snap()).toMatchObject({ networkRetrying: false, retryProgress: null })
    retry(6) // An idle frame must not resurrect the retry that was just cancelled.
    expect(snap()).toMatchObject({ networkRetrying: false, retryProgress: null })
    bridge.push('turn_begin', {}); retry(1); bridge.push('turn_end', { stop_reason: 'completed' })
    expect(snap()).toMatchObject({ networkRetrying: false, retryProgress: null })
    bridge.push('turn_begin', {}); retry(1); bridge.push('turn_begin', {})
    expect(snap()).toMatchObject({ networkRetrying: false, retryProgress: null })
    bridge.push('status_update', { kind: 'network_retry', text: 'Retrying connection…', attempt: 1, delay: 500 })
    expect(snap()).toMatchObject({ networkRetrying: true, retryProgress: null })
    bridge.push('status_update', { kind: 'network_retry', cause: 'constructor', attempt: 0, delay: Number.NaN })
    expect(snap().retryProgress).toMatchObject({ reason: 'Provider issue', attempt: null, delayMs: 0 })
  })

  test('a pasted image travels with the message on turn.submit, and a steer never drops it', async () => {
    await tick()
    const image = { id: 'i1', mediaType: 'image/png', data: 'iVBORw0KGgo=', name: 'Pasted image' }
    expect(await store.submit('what is wrong here?', undefined, [image])).toBe(true)
    expect(callsOf(bridge, 'turn.submit')[0]?.params).toMatchObject({ text: 'what is wrong here?', images: [{ media_type: 'image/png', data: 'iVBORw0KGgo=' }] })
    expect(snap().blocks.find(b => b.kind === 'user' && b.text === 'what is wrong here?')).toMatchObject({ images: ['data:image/png;base64,iVBORw0KGgo='] })
    bridge.push('turn_begin', { text: 'what is wrong here?' })
    const before = bridge.calls.length
    expect(await store.submit('and this one', undefined, [image])).toBe(true)
    expect(bridge.calls.slice(before).find(c => c.method === 'turn.steer')?.params).toMatchObject({ content: 'and this one', images: [{ media_type: 'image/png', data: 'iVBORw0KGgo=' }] })
    expect(bridge.calls.slice(before).some(c => c.method === 'turn.submit')).toBe(false)
    expect(snap().blocks.find(b => b.kind === 'user' && b.text === 'and this one')).toMatchObject({ images: ['data:image/png;base64,iVBORw0KGgo='] })
  })

  test('slow submission remains visible and a preparation warning does not duplicate its echo', async () => {
    await tick()
    const reply = Promise.withResolvers<Record<string, unknown>>()
    bridge.respondWith(m => m === 'turn.submit' ? reply.promise : { ok: true })
    const sending = store.submit('review this'); expect(snap().submissionPending).toBe(true)
    await store.submit('second request'); expect(callsOf(bridge, 'turn.submit')).toHaveLength(1)
    bridge.push('notification', { severity: 'warning', message: 'Could not snapshot before this work' })
    bridge.push('turn_begin', { text: 'review this' })
    expect(snap().submissionPending).toBe(false)
    expect(snap().blocks.filter(b => b.kind === 'user' && b.text === 'review this')).toHaveLength(1)
    expect(snap().blocks.some(b => b.kind === 'notice' && b.text.includes('Could not snapshot'))).toBe(true)
    reply.resolve({ ok: true }); await sending
    bridge.push('turn_end', {}); bridge.push('turn_begin', { text: 'review this' })
    expect(snap().blocks.filter(b => b.kind === 'user' && b.text === 'review this')).toHaveLength(2)
  })

  test("a new task never shows the session it left: a late goal reply and that session's totals stay out", async () => {
    await tick()
    const oldGoal = Promise.withResolvers<Record<string, unknown>>()
    let freshKey = ''
    bridge.respondWith((m, p) => m === 'session.goal' ? (p.session_key === freshKey ? { ok: true, text: 'No goal is currently set.' } : oldGoal.promise)
      : m === 'initialize' ? (freshKey = String(p.session_key), { ...INIT, session_id: 'fresh01', session: { id: 'fresh01', key: freshKey, title: '', cwd: '/repo', plan_mode: false } }) : { ok: true, sessions: [] })
    bridge.push('turn_end', {}); store.newChat(); await tick()
    expect(snap().currentId).toBe('fresh01')
    oldGoal.resolve({ ok: true, text: 'Goal\nObjective: keep improving\nStatus: paused' }); await tick()
    expect(snap().goal).not.toContain('keep improving')
    bridge.push('status_update', { session_id: 'aa19f402', llm_steps: 2645, llm_duration_ms: 44_147_912, turn_count: 36, model: 'claude-code/opus', permission_mode: 'accept-all' })
    expect(snap().llmSteps).toBe(0); expect(snap().llmDurationMs).toBe(0); expect(snap().model).toBe('kimi-for-coding')
  })

  test('a live preview restores the missing attachment in order and refuses stale or external image replies', async () => {
    await tick()
    const first = 'data:image/png;base64,AAAA', second = 'data:image/png;base64,BBBB', ref = `706690-${'c'.repeat(64)}`
    const msg = { role: 'user', content: [
      { type: 'text', text: 'compare' }, { type: 'image_url', image_url: { url: first } },
      { type: 'text', text: '[image omitted: 690 KB]', xerxes_image_ref: ref },
    ] }
    let response: { ok: boolean; session_id: string; url: string } = { ok: true, session_id: INIT.session_id, url: second }
    bridge.respondWith(m => m === 'session.history' ? { ok: true, session_id: INIT.session_id, history: { actions: [{ messages: [msg] }] } }
      : m === 'session.image' ? response : defaultResp(m, {}))
    bridge.push('turn_begin', { user_input: 'compare', image_count: 2, images: [first] })
    await tick()
    expect(snap().blocks.find(b => b.kind === 'user')).toMatchObject({ text: 'compare', images: [first, { ref }] })
    expect(await store.loadTranscriptImage(ref)).toBe(second)
    expect(callsOf(bridge, 'session.image')[0]?.params).toEqual({ session_id: INIT.session_id, session_key: snap().sessionKey, ref })
    response = { ...response, session_id: 'changed' }
    await expect(store.loadTranscriptImage(ref)).rejects.toThrow('Image unavailable')
    response = { ...response, session_id: INIT.session_id, url: 'https://example.com/image.png' }
    await expect(store.loadTranscriptImage(ref)).rejects.toThrow('Image unavailable')
  })

  test('the session key is the one the daemon bound, even when a plain initialize is answered with another', async () => {
    await tick()
    bridge.respondWith(m => m === 'initialize' ? { ...INIT, session_id: 'rebound1', session: { id: 'rebound1', key: 'desktop-bound', title: '', cwd: '/repo', plan_mode: false } } : { ok: true, sessions: [] })
    await (store as unknown as { initialize(extra: Record<string, unknown>): Promise<unknown> }).initialize({})
    expect(snap().currentId).toBe('rebound1'); expect(snap().sessionKey).toBe('desktop-bound')
    bridge.resetCalls(); bridge.push('turn_end', {}); await tick()
    expect(callsOf(bridge, 'session.goal')[0]?.params.session_key).toBe('desktop-bound')
  })

  test('streaming text re-renders at most about 20 times a second, not once per display frame', async () => {
    const raf = (globalThis as { requestAnimationFrame?: unknown }).requestAnimationFrame
    await tick(); jest.useFakeTimers()
    ;(globalThis as { requestAnimationFrame?: unknown }).requestAnimationFrame = (cb: (t: number) => void) => setTimeout(() => cb(Date.now()), 8)
    try {
      bridge.push('turn_begin', { text: 'go' }); jest.advanceTimersByTime(80)
      let renders = 0; const unsub = store.subscribe(() => renders++), deltas = 50, started = Date.now()
      for (let i = 0; i < deltas; i++) { bridge.push('text_part', { text: 'x' }); jest.advanceTimersByTime(4) }
      jest.advanceTimersByTime(60); const elapsed = Date.now() - started; unsub()
      expect(renders).toBeGreaterThan(0); expect(renders).toBeLessThanOrEqual(Math.floor(elapsed / 50) + 2); expect(renders).toBeLessThan(deltas)
      expect(snap().blocks.some(b => b.kind === 'agent' && b.text.length >= deltas)).toBe(true)
    } finally { jest.useRealTimers(); (globalThis as { requestAnimationFrame?: unknown }).requestAnimationFrame = raf }
  })

  test('deleting a chat removes it through the runtime; a refusal stays visible in the menu', async () => {
    await tick()
    bridge.respondWith((m, p) => m === 'session.delete' && p.session_id === 'busy1' ? { ok: false, error: 'cannot delete a session with an active turn' } : { ok: true })
    store.openSessionMenu({ id: 'old123', key: 'old123', title: 'Old chat' }, 10, 10); await store.deleteSession('old123')
    expect(bridge.calls.some(c => c.method === 'session.delete' && c.params.session_id === 'old123')).toBe(true); expect(snap().sessionMenu).toBeNull()
    store.openSessionMenu({ id: 'busy1', key: 'busy1', title: 'Running chat' }, 10, 10); await store.deleteSession('busy1')
    expect(snap().sessionMenu?.error).toContain('active turn')
  })

  test('missing session previews have bounded concurrency and retries without empty redraws', async () => {
    await tick()
    const rows: SessionRow[] = Array.from({ length: 60 }, (_, i) => ({ id: `preview-${i}`, key: `preview-${i}`, title: '', status: '', age: '', current: false, kind: 'main', turns: 1, messages: 2, cwd: '/repo', untitled: true }))
    const pending: Array<ReturnType<typeof Promise.withResolvers<Record<string, unknown>>>> = []
    bridge.respondWith(m => { if (m !== 'session.status') return { ok: true }; const r = Promise.withResolvers<Record<string, unknown>>(); pending.push(r); return r.promise })
    const loader = store as unknown as { enrichUntitled(r: readonly SessionRow[]): void }
    let redraws = 0; const unsub = store.subscribe(() => redraws++)
    loader.enrichUntitled(rows); loader.enrichUntitled(rows); expect(pending).toHaveLength(4)
    pending[0]!.reject(new Error('Unavailable')); for (const r of pending.slice(1)) r.resolve({ ok: false })
    await tick(); expect(redraws).toBe(0)
    loader.enrichUntitled(rows.slice(0, 4)); expect(pending).toHaveLength(4)
    const clock = spyOn(Date, 'now').mockReturnValue(Date.now() + 60_001)
    try {
      loader.enrichUntitled(rows.slice(0, 4)); expect(pending).toHaveLength(8)
      for (const r of pending.slice(4)) r.resolve({ session: { preview: 'Useful task preview' } })
      await tick(); expect(snap().snippets['preview-0']).toBe('Useful task preview'); expect(redraws).toBe(4)
      loader.enrichUntitled(rows.slice(0, 4)); expect(pending).toHaveLength(8)
    } finally { clock.mockRestore(); unsub() }
  })

  test('rejected preparation clears sending and rolls back only its optimistic message', async () => {
    await tick(); const reply = Promise.withResolvers<Record<string, unknown>>()
    bridge.respondWith(m => m === 'turn.submit' ? reply.promise : { ok: true })
    const sending = store.submit('not admitted')
    bridge.push('notification', { severity: 'warning', message: 'Preparation warning' })
    reply.reject(new Error('Provider configuration missing')); await sending
    expect(snap().submissionPending).toBe(false); expect(snap().blocks.some(b => b.kind === 'user' && b.text === 'not admitted')).toBe(false); expect(snap().error).toContain('Provider configuration missing')
  })

  test('RPC acceptance keeps sending visible until the daemon begins or ends preparation', async () => {
    await tick(); await store.submit('accepted before preparation'); expect(snap().submissionPending).toBe(true)
    bridge.push('notification', { severity: 'warning', message: 'Snapshot unavailable' }); expect(snap().submissionPending).toBe(true)
    bridge.push('turn_end', {}); expect(snap().submissionPending).toBe(false)
  })

  test.each(['turn.submit', 'slash', 'set_plan_mode', 'turn.steer'])('composer admission reports a refused %s instead of clearing its draft', async method => {
    await tick(); bridge.respondWith(n => n === method ? { ok: false, error: 'Audit refusal' } : { ok: true })
    const input = method === 'slash' ? '/missing argument' : method === 'set_plan_mode' ? '/plan' : 'Keep this\n  draft'
    if (method === 'turn.steer') bridge.push('turn_begin', { text: 'existing task' })
    expect(await store.submit(input)).toBe(false)
    expect(snap().error || snap().blocks.map(b => b.kind === 'notice' ? b.text : '').join(' ')).toContain('Audit refusal')
  })

  test('a steer answered after the turn ended is not left queued for a reply that never comes', async () => {
    await tick(); const reply = Promise.withResolvers<Record<string, unknown>>()
    bridge.respondWith(m => m === 'turn.steer' ? reply.promise : { ok: true })
    bridge.push('turn_begin', { text: 'existing task' })
    const steering = store.submit('also update the docs')
    bridge.push('turn_end', {}); reply.resolve({ ok: true })
    expect(await steering).toBe(true); expect(snap().queue).toEqual([])
    expect(snap().blocks.some(b => b.kind === 'notice' && b.text.includes('goes with your next message'))).toBe(true)
  })

  test('a message sent while a goal round prepares its turn is refused, not shown as sent and dropped', async () => {
    await tick()
    bridge.respondWith((m, p) => m !== 'turn.submit' ? { ok: true }
      : typeof p.submission_id === 'string' ? { ok: false, code: 'turn-active', error: 'a turn is already active for this session' }
      : (queueMicrotask(() => { bridge.push('turn_end', { cancelled: true, unstarted: true }); bridge.push('notification', { level: 'error', message: 'a turn is already active for this session' }) }), { ok: true }))
    bridge.push('turn_end', {}); expect(snap().turnActive).toBe(false)
    expect(await store.submit('actually, use the other API')).toBe(false); await tick()
    expect(snap().blocks.some(b => b.kind === 'user' && b.text === 'actually, use the other API')).toBe(false)
  })

  test.each([false, true])('slash rejection renders one notice when the event accompanies the RPC result (throws=%s)', async throws => {
    await tick()
    bridge.respondWith(m => {
      if (m !== 'slash') return { ok: true }
      bridge.push('notification', { category: 'slash', type: 'result', severity: 'warning', body: 'Unknown command: /absent (type /help).' })
      if (throws) throw new Error('Unknown slash command: /absent')
      return { ok: false, error: 'Unknown slash command: /absent' }
    })
    expect(await store.submit('/absent argument')).toBe(false); expect(snap().blocks.filter(b => b.kind === 'notice')).toHaveLength(1)
  })

  test('slash success omits redundant ok but preserves a distinct rejection', async () => {
    await tick()
    bridge.respondWith(m => (m === 'slash' && bridge.push('notification', { category: 'slash', type: 'result', severity: 'info', body: 'Configuration loaded' }), { ok: true }))
    expect(await store.submit('/settings inspect')).toBe(true); expect(snap().blocks.filter(b => b.kind === 'notice')).toHaveLength(1)
    bridge.respondWith(m => m !== 'slash' ? { ok: true } : (bridge.push('notification', { category: 'slash', type: 'result', severity: 'warning', body: 'Configuration loaded with warnings' }), { ok: false, error: 'Authentication required' }))
    expect(await store.submit('/settings inspect')).toBe(false); expect(snap().blocks.some(b => b.kind === 'notice' && b.text === 'Authentication required')).toBe(true)
  })

  test("/new and /resume use the window's own navigation instead of re-keying the connection through the slash table", async () => {
    await tick()
    const row = (id: string, title: string) => ({ id, key: id, title, status: 'idle', age: '', current: false, kind: 'main', turns: 2, messages: 4, cwd: '/repo' })
    bridge.respondWith((m, p) => m === 'initialize'
      ? { ...INIT, session_id: String(p.resume_session_id ?? 'fresh01'), session: { id: String(p.resume_session_id ?? 'fresh01'), key: String(p.session_key ?? p.resume_session_id ?? 'fresh01'), title: '', cwd: '/repo', plan_mode: false } }
      : m === 'session.list' ? { ok: true, sessions: [row('bead0001', 'Port kernels'), row('cafe0002', 'Tune scheduler')] } : { ok: true, sessions: [] })
    await (store as unknown as { refreshSessions(): Promise<void> }).refreshSessions(); bridge.resetCalls()
    expect(await store.submit('/new')).toBe(true); await tick()
    expect(hasCall(bridge, 'slash')).toBe(false)
    const fresh = callsOf(bridge, 'initialize')[0]
    expect(String(fresh?.params.session_key)).toMatch(/^desktop-/); expect(fresh?.params.resume_session_id).toBeUndefined()
    bridge.resetCalls(); expect(await store.submit('/resume cafe')).toBe(true); expect(hasCall(bridge, 'slash')).toBe(false)
    expect(callsOf(bridge, 'initialize')[0]?.params.resume_session_id).toBe('cafe0002'); expect(snap().currentId).toBe('cafe0002')
    expect(await store.submit('/resume nothing-like-this')).toBe(false); expect(hasCall(bridge, 'slash')).toBe(false)
  })

  test('/resume <id|name> reaches chats past the sidebar page, no-ops on the current chat, and a miss never reads as offline', async () => {
    await tick()
    const row = (id: string, title: string) => ({ id, key: id, title, status: 'idle', kind: 'main', turn_count: 2, messages: 4, cwd: '/repo' })
    const page = [row('bead0001', 'Port kernels')], everything = [...page, row('aa19f402', 'This chat'), row('dead0099', 'My old task')]
    bridge.respondWith((m, p) => m === 'initialize'
      ? { ...INIT, session_id: String(p.resume_session_id ?? 'fresh01'), session: { id: String(p.resume_session_id ?? 'fresh01'), key: String(p.session_key ?? p.resume_session_id ?? 'fresh01'), title: '', cwd: '/repo', plan_mode: false } }
      : m === 'session.list' ? { ok: true, sessions: typeof p.query === 'string' && p.query ? everything.filter(c => c.id.startsWith(p.query as string) || c.title.toLowerCase() === p.query) : page } : { ok: true, sessions: [] })
    await (store as unknown as { refreshSessions(): Promise<void> }).refreshSessions(); await tick()
    expect(snap().currentId).toBe('aa19f402'); bridge.resetCalls()
    expect(await store.submit('/resume aa19')).toBe(true); expect(hasCall(bridge, 'initialize')).toBe(false); expect(snap().currentId).toBe('aa19f402')
    expect(await store.submit('/resume reconnect fix')).toBe(false); expect(snap().connection).toBe('online'); expect(snap().error).toBe('No saved session matches `reconnect fix`.')
    expect(await store.submit('/resume My old task')).toBe(true); expect(callsOf(bridge, 'initialize')[0]?.params.resume_session_id).toBe('dead0099')
    expect(snap().currentId).toBe('dead0099'); expect(hasCall(bridge, 'slash')).toBe(false)
  })

  test('late command rejection cannot add an error to another session', async () => {
    await tick(); const reply = Promise.withResolvers<Record<string, unknown>>()
    bridge.respondWith(m => m === 'slash' ? reply.promise : m === 'initialize' ? { ...INIT, session_id: 'command-other', session: { id: 'command-other', key: 'command-other', cwd: '/repo' }, messages: [] } : { ok: true, sessions: [] })
    const command = store.submit('/settings inspect'); await store.openSession('command-other')
    const before = snap(); reply.reject(new Error('Old command failed'))
    expect(await command).toBe(false); expect(snap().blocks).toEqual(before.blocks); expect(snap().error).toBe(before.error)
  })

  test('a rejected submission from another session cannot alter the current draft transcript or connection', async () => {
    await tick(); const reply = Promise.withResolvers<Record<string, unknown>>()
    bridge.respondWith(m => m === 'turn.submit' ? reply.promise : m === 'initialize' ? { ...INIT, session_id: 'other-session', session: { id: 'other-session', key: 'other-session', cwd: '/repo' }, messages: [] } : { ok: true, sessions: [] })
    const sending = store.submit('old session request'); await store.openSession('other-session')
    expect(snap().submissionPending).toBe(false); const before = snap()
    reply.reject(new Error('Old connection closed')); await sending
    expect(snap().currentId).toBe('other-session'); expect(snap().blocks).toEqual(before.blocks); expect(snap().connection).toBe(before.connection); expect(snap().error).toBe(before.error)
  })

  test('workspace errors stay separate from the task and overlapping host requests are suppressed', async () => {
    await tick(); const before = snap(); let reject!: (e: Error) => void, calls = 0
    Object.assign(bridge, { useWorkspace: async () => { calls++; return new Promise((_r, f) => { reject = f }) } })
    const pending = store.enterWorkspace('/inaccessible'); expect(snap().workspaceBusy).toBe(true)
    await store.enterWorkspace('/another'); expect(calls).toBe(1)
    reject(new Error('Folder access denied')); await pending
    expect(snap().workspaceError).toBe('Folder access denied'); expect(snap().workspaceBusy).toBe(false)
    expect(snap().failed).toBe(before.failed); expect(snap().sessionKey).toBe(before.sessionKey); expect(snap().cwd).toBe(before.cwd)
    Object.assign(bridge, { chooseWorkspace: async () => null }); await store.chooseWorkspace()
    expect(snap().workspaceError).toBeNull(); expect(snap().cwd).toBe(before.cwd)
    Object.assign(bridge, { useWorkspace: async () => true }); await store.enterWorkspace('/available'); expect(snap().workspaceError).toBeNull()
  })

  test('workspace host capability failures are visible and dismissible', async () => {
    await store.chooseWorkspace(); expect(snap().workspaceError).toContain('cannot open')
    store.clearWorkspaceError(); expect(snap().workspaceError).toBeNull()
    await store.enterWorkspace('/available'); expect(snap().workspaceError).toContain('cannot switch')
  })

  test('terminal control awaits acceptance, preserves line input and propagates rejection', async () => {
    let answer!: (r: Record<string, unknown>) => void, settled = false
    bridge.respondWith(() => new Promise(r => { answer = r }))
    const pending = store.controlTerminal('shell-1', 'write', '  bun test\n').finally(() => { settled = true })
    await Promise.resolve(); expect(settled).toBe(false); expect(bridge.calls.at(-1)?.params.chars).toBe('  bun test\n')
    answer({ ok: false, error: 'Terminal input denied' })
    await expect(pending).rejects.toThrow('Terminal input denied'); expect(snap().failed).toBeNull()
  })

  test('terminal list failure retains known rows and reports an inline error', async () => {
    bridge.respondWith(() => ({ ok: true, terminals: [{ id: 'shell-1', running: true }] }))
    store.loadTerminals(); await tick(); expect(snap().terminals).toHaveLength(1)
    bridge.respondWith(() => ({ ok: false, error: 'Terminal registry unavailable' }))
    store.loadTerminals(); await tick()
    expect(snap().terminals).toHaveLength(1); expect(snap().terminalsError).toBe('Terminal registry unavailable'); expect(snap().terminalsLoading).toBe(false); expect(snap().failed).toBeNull()
  })

  test('late terminal refresh cannot replace a newer exited state', async () => {
    const answers: Array<(r: Record<string, unknown>) => void> = []
    bridge.respondWith(() => new Promise(r => { answers.push(r) }))
    store.loadTerminals(); store.loadTerminals()
    answers[1]!({ ok: true, terminals: [{ id: 'shell-1', running: false, exitCode: 130 }] }); await tick()
    answers[0]!({ ok: true, terminals: [{ id: 'shell-1', running: true }] }); await tick()
    expect(snap().terminals[0]).toMatchObject({ running: false, exitCode: 130 }); expect(snap().terminalsLoading).toBe(false)
  })

  test('channel mutation stays pending until the daemon answers and reports rejection', async () => {
    let answer!: (r: Record<string, unknown>) => void, finished = false
    bridge.respondWith(m => m === 'channel.enable' ? new Promise(r => { answer = r }) : { ok: true })
    const pending = store.setChannelEnabled('test-gateway', true).finally(() => { finished = true })
    await Promise.resolve(); expect(finished).toBe(false); expect(bridge.calls.at(-1)).toEqual({ method: 'channel.enable', params: { name: 'test-gateway' } })
    answer({ ok: false, error: 'Gateway credentials unavailable' })
    await expect(pending).rejects.toThrow('Gateway credentials unavailable'); expect(finished).toBe(true); expect(snap().channels).toEqual([])
  })

  test('MCP refresh reads saved disk changes without launching servers or replacing them with session status', async () => {
    await tick(); bridge.resetCalls()
    const row = { configured: true, connected: false, enabled: true, live: false, pending: true }
    let rows: Record<string, unknown> = {}, warnings: string[] = []
    bridge.respondWith(m => m === 'mcp.status' ? { ok: true, configured: true, config_path: '~/.xerxes/mcp.json', reload_blocked: false, warnings, servers: rows } : { session: { mcp_status: {} } })
    await store.refreshMcpStatus(); expect(snap().mcpConfig?.rows).toEqual([])
    rows = { HNG: { ...row, lastError: 'secret-runtime-stderr', env: { KEY: 'secret-value' } }, 'hinge-mcp': { ...row, enabled: false } }
    warnings = ['Fix invalid entries in mcp.json.']
    await store.refreshMcpStatus()
    bridge.push('status_update', { session_id: snap().currentId, mcp_status: {} })
    expect(snap().mcpConfig).toMatchObject({ path: '~/.xerxes/mcp.json', warnings, rows: [
      { name: 'HNG', enabled: true, saved: true, live: false, pending: true },
      { name: 'hinge-mcp', enabled: false, saved: true, live: false },
    ] })
    expect(JSON.stringify(snap().mcpConfig)).not.toContain('secret-')
    expect(bridge.calls).toEqual([1, 2].map(() => ({ method: 'mcp.status', params: { session_key: snap().sessionKey } })))
  })

  test('older MCP daemons fall back to session runtime status but cannot reconnect', async () => {
    await tick(); bridge.resetCalls()
    bridge.respondWith(m => m === 'mcp.status' ? { ok: true, configured: true, servers: {} } : { session: { mcp_status: { local: { connected: true, tools: 3 } } } })
    await store.refreshMcpStatus(); expect(snap().mcpStatus.local?.tools).toBe(3); expect(snap().mcpConfig).toBeNull()
    expect(bridge.calls.map(c => c.method)).toEqual(['mcp.status', 'session.status'])
    await expect(store.reloadMcp()).rejects.toThrow('Reconnect is unavailable')
    expect(hasCall(bridge, 'slash')).toBe(false)
    bridge.respondWith(() => ({ ok: false, error: 'secret-runtime-stderr' }))
    await expect(store.refreshMcpStatus()).rejects.toThrow(/^Could not refresh MCP server status\./)
    expect(snap().mcpStatus.local?.connected).toBe(true)
  })

  test('an older daemon refreshes the local user file read-only for a matched native session, never its default manager status', async () => {
    await tick(); bridge.resetCalls()
    const { currentId: id, sessionKey: key, cwd } = snap()
    let rows: Record<string, unknown>[] = [], invalid = false, acp = false
    bridge.respondWith(m => m === 'mcp.status' ? { ok: true, configured: true, servers: {} }
      : m === 'session.status' ? { ok: true, session: { id, key, cwd, mcp_status: {}, ...(acp ? { acp_binding: { agent_id: 'external' } } : {}) } }
      : invalid ? { ok: false, error: 'secret-parse-error' } : { ok: true, source: '/Users/fixture/.xerxes/mcp.json', servers: rows })
    await store.refreshMcpStatus(); expect(snap().mcpConfig?.rows).toEqual([])
    rows = ['HNG', 'hinge-mcp'].map(name => ({ name, enabled: true, state: { connected: true, lastError: 'secret-state' } }))
    await store.refreshMcpStatus()
    expect(snap().mcpConfig).toMatchObject({ legacy: true, path: '~/.xerxes/mcp.json', reloadBlocked: true, rows: [
      { name: 'HNG', saved: true, live: false, connected: false }, { name: 'hinge-mcp', saved: true, live: false, connected: false },
    ] })
    expect(JSON.stringify(snap().mcpConfig)).not.toContain('secret-state')
    invalid = true; await store.refreshMcpStatus()
    expect(snap().mcpConfig?.warnings[0]).toContain('Check the daemon host’s mcp.json')
    expect(JSON.stringify(snap().mcpConfig)).not.toContain('secret-parse-error')
    acp = true; await store.refreshMcpStatus(); expect(snap().mcpConfig).toBeNull()
    expect(callsOf(bridge, 'mcp.settings.get')).toEqual(Array.from({ length: 3 }, () => ({ method: 'mcp.settings.get', params: { session_key: key } })))
    expect(hasCall(bridge, 'slash')).toBe(false)
  })

  test('failed MCP reload refreshes disconnected status while preserving the failure', async () => {
    await tick(); bridge.resetCalls()
    const config = { ok: true, configured: true, reload_blocked: false, warnings: [] }
    const row = { configured: true, enabled: true, live: true, pending: false }
    bridge.respondWith(() => ({ ...config, servers: { local: { ...row, connected: true, tools: 1 } } })); await store.refreshMcpStatus()
    bridge.respondWith(m => m === 'slash' ? { ok: false, error: 'secret-runtime-stderr' } : { ...config, servers: { local: { ...row, connected: false, tools: 0 } } })
    await expect(store.reloadMcp()).rejects.toThrow(/^Some MCP servers could not reconnect\./)
    expect(snap().mcpConfig?.rows[0]).toMatchObject({ connected: false, tools: 0 })
    const session_key = snap().sessionKey
    expect(bridge.calls.slice(-2)).toEqual([{ method: 'slash', params: { command: '/reload-mcp', session_key } }, { method: 'mcp.status', params: { session_key } }])
  })

  test('MCP refresh ignores older requests and replies from a session left during reconnect', async () => {
    await tick(); bridge.resetCalls()
    const old = Promise.withResolvers<Record<string, unknown>>(), reload = Promise.withResolvers<Record<string, unknown>>()
    const config = { ok: true, configured: true, reload_blocked: false, warnings: [] }
    const row = { configured: true, enabled: true, live: true, pending: false, connected: true }
    bridge.respondWith(() => old.promise)
    const reading = store.refreshMcpStatus()
    bridge.respondWith(() => ({ ...config, servers: { 'hinge-mcp': row } })); await store.refreshMcpStatus()
    old.resolve({ ...config, servers: { HNG: row } }); await reading
    expect(snap().mcpConfig?.rows.map(r => r.name)).toEqual(['hinge-mcp'])

    bridge.respondWith((m, p) => m === 'slash' ? reload.promise : m === 'initialize'
      ? { ...INIT, session_id: 'fresh01', session: { id: 'fresh01', key: p.session_key, title: '', cwd: '/other-repo' } }
      : { ok: true, sessions: [] })
    const reconnecting = store.reloadMcp()
    store.newChat(); await tick()
    expect(snap().currentId).toBe('fresh01')
    reload.resolve({ ok: true, configured: true, servers: [] }); await reconnecting
    expect(callsOf(bridge, 'mcp.status')).toHaveLength(2)
    expect(snap().mcpConfig).toBeUndefined()
  })

  test('message search clears old choices before debounce and ignores late replies after editing or closing', async () => {
    const pending = Promise.withResolvers<Record<string, unknown>>(), hit = { results: [{ session_id: 'previous', excerpt: 'old message' }] }
    bridge.respondWith((m, p) => m !== 'session.search' ? {} : p.query === 'first' ? hit : pending.promise)
    store.openSessionSearch('first'); expect(snap().searchQuery).toBe('first')
    store.runSessionSearch('first'); await Promise.resolve(); expect(snap().searchResults[0]?.sessionId).toBe('previous')
    store.setSessionSearchQuery('second'); expect(snap().searchResults).toEqual([]); expect(snap().searchSearching).toBe(true)
    store.runSessionSearch('second'); store.setSessionSearchQuery('s'); pending.resolve(hit); await pending.promise
    expect(snap().searchResults).toEqual([]); expect(snap().searchSearching).toBe(false)
    store.runSessionSearch('first'); store.closeSessionSearch(); await Promise.resolve()
    expect(snap().searchQuery).toBe(''); expect(snap().searchResults).toEqual([])
  })

  test('slash search combines command and skill results', async () => {
    bridge.respondWith((m, p) => m === 'complete' ? { completions: p.text === '/deep' ? [{ value: '/deep-command', category: 'session' }] : [{ value: '/skill deep-research', label: 'deep-research' }] } : { ok: true })
    const items = await store.completeText('/deep')
    expect(items.map(i => i.value)).toEqual(['/deep-command', '/skill deep-research'])
    expect(items.map(i => i.kind)).toEqual(['command', 'skill'])
    expect(callsOf(bridge, 'complete').map(c => c.params.text)).toEqual(['/deep', '/skill deep'])
  })

  test('provider loading exposes errors and a successful retry clears them', async () => {
    bridge.respondWith(m => m === 'provider_list' ? { ok: false, error: 'Profile file is unreadable' } : { ok: true })
    await store.loadProviders(); expect(snap().providerError).toBe('Profile file is unreadable')
    bridge.respondWith(m => m === 'provider_list' ? { ok: true, profiles: [{ name: 'local', provider: 'openai', model: 'configured-model', active: true }] } : { ok: true })
    await store.loadProviders(); expect(snap().providerError).toBe(''); expect(snap().providers[0]?.name).toBe('local')
  })

  test('manual reconnect resumes the current session and keeps the failure actionable', async () => {
    await tick(); const id = snap().currentId
    bridge.respondWith(async m => { if (m === 'initialize') throw new Error('Authentication failed: configure provider credentials'); return { ok: true } })
    store.retryConnection(); await tick()
    expect(callsOf(bridge, 'initialize').at(-1)?.params.resume_session_id).toBe(id)
    expect(snap().connection).toBe('offline'); expect(snap().error).toContain('Authentication failed'); expect(snap().currentId).toBe(id)
  })

  test('heartbeat preserves initialization errors until the session reconnects', async () => {
    await tick(); const id = snap().currentId, hb = store as unknown as { beat(): Promise<void>; wentOffline(e: unknown): void }
    hb.wentOffline(new Error('Socket closed'))
    bridge.respondWith(async m => { if (m === 'initialize') throw new Error('Authentication failed: configure provider credentials'); return { ok: true } })
    await hb.beat()
    expect(snap().connection).toBe('offline'); expect(snap().error).toContain('Authentication failed'); expect(snap().currentId).toBe(id)
    expect(callsOf(bridge, 'initialize').at(-1)?.params.resume_session_id).toBe(id)
  })

  test('opening global history switches project and carries the resume id without calling the old daemon', async () => {
    const switches: unknown[][] = []; (bridge as XerxesLike).useWorkspace = async (...a) => { switches.push(a) }
    bridge.respondWith(m => m === 'initialize' ? INIT : m === 'session.list' ? { ok: true, sessions: [{ id: 'other-session', title: 'Other project', cwd: '/other-project', message_count: 4 }] } : m === 'session.active_list' ? { ok: true, sessions: [] } : { ok: true })
    await tick(); await store.renameSession('aa19f402', 'Current project'); await tick()
    expect(snap().sessions.some(r => r.id === 'other-session')).toBe(true)
    const callsBefore = callsOf(bridge, 'initialize').length
    await store.openSession('other-session')
    expect(switches).toEqual([['/other-project', 'other-session']]); expect(callsOf(bridge, 'initialize')).toHaveLength(callsBefore); expect(snap().currentId).toBe('aa19f402')
    ;(bridge as XerxesLike).useWorkspace = async () => { throw new Error('Folder is unavailable') }
    await store.openSession('other-session'); expect(snap().error).toBe('Folder is unavailable'); expect(snap().currentId).toBe('aa19f402')
  })

  test('explicit resume signals a fresh tail position even for the same session, but failed resume does not', async () => {
    const rev = snap().sessionOpenRevision
    await store.openSession('aa19f402'); expect(snap().sessionOpenRevision).toBe(rev + 1)
    await store.openSession('aa19f402'); expect(snap().sessionOpenRevision).toBe(rev + 2)
    bridge.respondWith(m => { if (m === 'initialize') throw new Error('Resume unavailable'); return { ok: true } })
    await store.openSession('aa19f402'); expect(snap().sessionOpenRevision).toBe(rev + 2)
  })

  test('clicking the task that is mid-turn still counts as an open, so the view returns to its chat', async () => {
    await tick(); bridge.push('turn_begin', { text: 'go' }); expect(snap().turnActive).toBe(true)
    const rev = snap().sessionOpenRevision, inits = callsOf(bridge, 'initialize').length
    await store.openSession(snap().currentId); expect(snap().sessionOpenRevision).toBe(rev + 1); expect(callsOf(bridge, 'initialize')).toHaveLength(inits)
  })

  test('runtime update reports waiting and errors and resumes the original session', async () => {
    await tick(); let outcome: Record<string, unknown> = { ok: false, busy: true }
    bridge.respondWith(m => m === 'initialize' ? INIT : m === 'desktop.restartRuntime' ? outcome : { ok: true })
    await store.restartDaemon(); expect(snap().runtimeUpdate).toBe('waiting'); expect(snap().currentId).toBe('aa19f402')
    outcome = { ok: false, error: 'Update unavailable' }; await store.restartDaemon()
    expect(snap().runtimeUpdate).toBe('failed'); expect(snap().runtimeUpdateMessage).toBe('Update unavailable')
    outcome = { ok: true }; await store.restartDaemon(); expect(snap().runtimeUpdate).toBeUndefined()
    expect(callsOf(bridge, 'initialize').at(-1)?.params.resume_session_id).toBe('aa19f402')
    expect(bridge.calls.some(c => c.method === 'slash' && c.params.command === '/restart')).toBe(false)
  })

  test('a build mismatch never restarts the shared runtime by itself, only on request', async () => {
    await tick(); let attempts = 0
    bridge.respondWith(m => m === 'initialize' ? { ...INIT, daemon_protocol: 34 } : m === 'desktop.restartRuntime' ? (attempts += 1, { ok: false, error: 'Older runtime' }) : { ok: true })
    await store.openSession('aa19f402')
    const beat = () => (store as unknown as { beat(): Promise<void> }).beat()
    await beat(); await beat(); expect(attempts).toBe(0); expect(snap().daemonWarning).toBeTruthy()
    await store.restartDaemon(false); expect(attempts).toBe(1); expect(snap().runtimeUpdate).toBe('failed')
    await beat(); expect(attempts).toBe(1)
  })

  test('a requested update waits for busy work, retries, then resumes the same session after idle', async () => {
    await tick(); let updated = false, busy = true
    bridge.respondWith(m => m === 'initialize' ? { ...INIT, daemon_protocol: updated ? 35 : 34 } : m === 'desktop.restartRuntime' ? (busy ? { ok: false, busy: true } : (updated = true, { ok: true })) : { ok: true })
    await store.openSession('aa19f402'); const beat = () => (store as unknown as { beat(): Promise<void> }).beat()
    await beat(); expect(hasCall(bridge, 'desktop.restartRuntime')).toBe(false)
    await store.restartDaemon(false); expect(snap().runtimeUpdate).toBe('waiting'); expect(updated).toBe(false)
    busy = false; await beat()
    expect(snap().runtimeUpdate).toBeUndefined(); expect(snap().daemonWarning).toBeNull(); expect(snap().currentId).toBe('aa19f402')
    expect(callsOf(bridge, 'desktop.restartRuntime').every(c => c.params.allow_legacy === false)).toBe(true)
  })

  test('starts online after initialize and sends the desktop handshake', async () => {
    await tick()
    expect(snap().connection).toBe('online'); expect(snap().model).toBe('kimi-for-coding')
    expect(callsOf(bridge, 'initialize')[0]?.params).toMatchObject({ client_protocol: 35, client_version: '1.1.0' })
    expect(snap().daemonWarning).toBeNull()
  })

  test('the handshake catches an older or same-version stale daemon build', () => {
    const desktop = { version: '0.3.0', protocol: 35, expectedDaemonBuildId: 'new-build' }
    expect(daemonCompatibilityWarning({ daemon_protocol: 34, daemon_version: '0.3.0' }, desktop)).toBe('Daemon is older than the app — restart it.')
    expect(daemonCompatibilityWarning({ daemon_protocol: 35, daemon_version: '0.3.0', daemon_build_id: 'old-build' }, desktop)).toBe('App and daemon builds differ — restart the daemon, and quit and relaunch the app.')
    expect(daemonCompatibilityWarning({ daemon_protocol: 35, daemon_version: '0.3.0', daemon_build_id: 'new-build' }, desktop)).toBeNull()
    expect(daemonCompatibilityWarning({ daemon_protocol: 35, daemon_version: '0.3.0', daemon_build_id: 'remote-release', desktop_expected_daemon_build_id: 'remote-release' }, desktop)).toBeNull()
    expect(daemonCompatibilityWarning({ daemon_protocol: 36, daemon_version: '0.3.0', daemon_build_id: 'remote-release', desktop_expected_daemon_build_id: 'remote-release' }, desktop)).toContain('app is older')
  })

  test('steering while acting queues visibly and clears on turn end', async () => {
    bridge.push('turn_begin', { user_input: 'map the repo' }); await store.submit('also cover the replay path')
    expect(snap().queue).toHaveLength(1); expect(snap().queue[0]!.text).toBe('also cover the replay path')
    expect(callsOf(bridge, 'turn.steer')[0]?.params.content).toBe('also cover the replay path')
    bridge.push('steer_input', { content: 'also cover the replay path' }); expect(snap().queue).toHaveLength(1)
    bridge.push('turn_end', {}); expect(snap().queue).toHaveLength(0)
    expect(snap().blocks.filter(b => b.kind === 'user' && b.text === 'also cover the replay path')).toHaveLength(1)
  })

  test('a steer leaves the queue the moment the model receives it, not at turn end', async () => {
    bridge.push('turn_begin', { user_input: 'keep improving overnight' })
    await store.submit('the runtime has workflow now, use it'); await store.submit('also rerun the sort suite')
    bridge.push('steer_input', { content: 'the runtime has workflow now, use it' }); expect(snap().queue).toHaveLength(2)
    bridge.push('steer_applied', { contents: ['the runtime has workflow now, use it'], count: 1 }); expect(snap().queue.map(i => i.text)).toEqual(['also rerun the sort suite'])
    bridge.push('steer_applied', { contents: ['also rerun the sort suite'], count: 1 }); expect(snap().queue).toHaveLength(0); expect(snap().turnActive).toBe(true)
  })

  test('each queued message has its own transcript receipt even with identical text and an attachment', async () => {
    bridge.push('turn_begin', { user_input: 'Review the screen' })
    const text = 'Check narrow windows too.\n'.repeat(80).trim()
    const image = { id: 'a', mediaType: 'image/png', data: 'YWJj', name: 'screen.png' }
    for (let i = 0; i < 2; i++) {
      await store.steer(text, [image])
      bridge.push('steer_input', { content: text, client_steer_id: callsOf(bridge, 'turn.steer')[i]!.params.client_steer_id })
    }
    const bubbles = () => snap().blocks.filter(b => b.kind === 'user' && b.text === text)
    expect(bubbles()).toHaveLength(2)
    expect(snap().queue.map(item => item.blockId)).toEqual(bubbles().map(b => b.id))
    expect(bubbles()[0]).toMatchObject({ followUp: true, images: ['data:image/png;base64,YWJj'] })
    const [first, second] = snap().queue
    bridge.push('steer_applied', { contents: [text], count: 1 })
    expect(snap().queue).toEqual([second!])
    expect(await store.promoteQueued(first!.id)).toBe(false)
    bridge.push('steer_applied', { contents: [text], count: 1 })
    expect(snap().queue).toHaveLength(0)
    expect(bubbles()).toHaveLength(2)
    expect(callsOf(bridge, 'turn.steer')).toHaveLength(2)
    expect(callsOf(bridge, 'turn.cancel')).toHaveLength(0)
  })

  test('a steer sent from the phone appears in the desktop chat when the model receives it', async () => {
    bridge.push('turn_begin', { user_input: 'keep improving overnight' }); await store.submit('my own steer')
    bridge.push('steer_input', { content: 'my own steer' })
    const users = () => snap().blocks.filter(b => b.kind === 'user').map(b => b.text)
    expect(users().filter(t => t === 'my own steer')).toHaveLength(1)
    bridge.push('steer_applied', { contents: ['Can we make it streaming TTS?', 'my own steer'], count: 2 })
    expect(users()).toContain('Can we make it streaming TTS?'); expect(users().filter(t => t === 'my own steer')).toHaveLength(1); expect(snap().queue).toHaveLength(0)
  })

  test('a screenshot sent from the phone mid-task appears with its own message, even without text', async () => {
    const shot = 'data:image/png;base64,AAAA', other = 'data:image/png;base64,BBBB'
    bridge.push('turn_begin', { user_input: 'keep improving overnight' })
    bridge.push('steer_applied', { contents: ['no picture', 'what is this space', ''], count: 3, attachments: [{ index: 1, image_count: 1, images: [shot] }, { index: 2, image_count: 1, images: [other] }] })
    const users = snap().blocks.filter(b => b.kind === 'user').slice(1)
    expect(users.map(b => [b.text, b.images])).toEqual([['no picture', undefined], ['what is this space', [shot]], ['', [other]]])
  })

  test('the Agents chip sets the conversation mode through /delegate and follows the runtime echo', async () => {
    expect(snap().delegationMode).toBe('auto'); store.toggleDelegationMenu(); expect(snap().delegationMenuOpen).toBe(true)
    await store.setDelegationMode('eager')
    expect(bridge.calls.some(c => c.method === 'slash' && c.params.command === '/delegate eager')).toBe(true)
    expect(snap()).toMatchObject({ delegationMode: 'eager', delegationMenuOpen: false })
    bridge.push('status_update', { delegation_mode: 'off' }); expect(snap().delegationMode).toBe('off')
  })

  test('restart now forces the runtime and resumes the goal an older runtime could not carry over', async () => {
    let restartParams: Record<string, unknown> | undefined
    const calls: Array<[string, Record<string, unknown>]> = [], original = bridge.call.bind(bridge)
    bridge.call = async (m, p = {}) => { calls.push([m, p]); if (m === 'desktop.restartRuntime') { restartParams = p; return p.force === true ? { ok: true, legacy_forced: true } : { ok: false, busy: true, blockers: ['Goal round in “jax-metallib”'] } } return original(m, p) }
    ;(store as unknown as { patch(v: Record<string, unknown>): void }).patch({ daemonWarning: 'Daemon is older than the app — restart it.', goal: 'Goal\nObjective: keep improving\nStatus: active' })
    await store.restartDaemon(false); expect(snap()).toMatchObject({ runtimeUpdate: 'waiting', runtimeBlockers: ['Goal round in “jax-metallib”'] })
    await store.restartRuntimeNow(); expect(restartParams).toMatchObject({ force: true })
    expect(calls.some(([m, p]) => (m === 'turn.submit' || m === 'slash' || m === 'session.goal') && JSON.stringify(p).includes('resume'))).toBe(true)
  })

  test('identical steers remain separate messages and rejected steers never appear', async () => {
    bridge.push('turn_begin', { user_input: 'start' })
    bridge.respondWith((m, p) => { if (m === 'turn.steer') { if (p.content === 'refused') return { ok: false, error: 'No active session' }; bridge.push('steer_input', { content: p.content, client_steer_id: p.client_steer_id }) } return { ok: true } })
    await store.steer('continue'); bridge.push('text_part', { text: 'First response' })
    await store.steer('continue'); bridge.push('text_part', { text: 'Second response' })
    expect(await store.steer('refused')).toBe(false); bridge.push('turn_end', {})
    expect(snap().blocks.filter(b => b.kind === 'user').map(b => b.text)).toEqual(['start', 'continue', 'continue'])
  })

  test('a steer whose echo arrives before its reply still shows the attached screenshot', async () => {
    bridge.push('turn_begin', { user_input: 'start' })
    bridge.respondWith((m, p) => { if (m === 'turn.steer') bridge.push('steer_input', { content: p.content, client_steer_id: p.client_steer_id, image_count: 1 }); return { ok: true } })
    await store.steer('look at this', [{ id: 'shot', mediaType: 'image/png', data: 'AAAA', name: 'shot.png' }])
    const users = snap().blocks.filter(b => b.kind === 'user')
    expect(users.filter(b => b.text === 'look at this')).toHaveLength(1)
    expect(users.at(-1)).toMatchObject({ text: 'look at this', images: ['data:image/png;base64,AAAA'] })
  })

  test('the session menu renames through session.title with the row key', async () => {
    store.openSessionMenu({ id: 'aa19f402', key: 'aa19f402', title: 'Old title' }, 40, 60)
    expect(snap().sessionMenu).toMatchObject({ id: 'aa19f402', title: 'Old title' })
    await store.renameSession('aa19f402', '  Ship cancel-safe loop  ')
    expect(callsOf(bridge, 'session.title')[0]).toMatchObject({ params: { session_key: 'aa19f402', title: 'Ship cancel-safe loop' } })
    expect(snap().sessionMenu).toBeNull()
  })

  test('an empty rename clears the menu without touching the wire', async () => {
    store.openSessionMenu({ id: 'aa19f402', key: 'aa19f402', title: 'Old title' }, 40, 60)
    await store.renameSession('aa19f402', '   '); expect(hasCall(bridge, 'session.title')).toBe(false); expect(snap().sessionMenu).toBeNull()
  })

  test('rename rejection retains the attempted title and a retry clears the error', async () => {
    bridge.respondWith(m => m === 'session.title' ? { ok: false, error: 'Session is read-only' } : { ok: true, sessions: [] })
    store.openSessionMenu({ id: 'aa19f402', key: 'aa19f402', title: 'Old title' }, 40, 60); await store.renameSession('aa19f402', 'New title')
    expect(snap().sessionMenu).toMatchObject({ title: 'New title', renaming: true, pending: false, error: 'Session is read-only' })
    bridge.respondWith(() => ({ ok: true, sessions: [] })); await store.renameSession('aa19f402', 'New title'); expect(snap().sessionMenu).toBeNull()
  })

  test('a rejected transcript read never produces an empty successful download', async () => {
    const host = globalThis as { document?: unknown }, prev = host.document; let downloads = 0
    host.document = { createElement: () => { downloads += 1; throw new Error('Unexpected download') } }
    bridge.respondWith(m => m === 'session.status' ? { ok: false, error: 'Transcript access denied' } : { ok: true, sessions: [] })
    try {
      await expect(store.downloadSessionTranscript('aa19f402')).rejects.toThrow('Transcript access denied'); expect(downloads).toBe(0)
      await store.exportSessionTranscript('aa19f402'); expect(downloads).toBe(0); expect(snap().error).toContain('Transcript access denied')
    } finally { if (prev === undefined) delete host.document; else host.document = prev }
  })

  test('dismissing a pending rename does not reopen its menu on failure', async () => {
    let finish: ((v: Record<string, unknown>) => void) | undefined
    bridge.respondWith(m => m === 'session.title' ? new Promise(r => { finish = r }) : { ok: true, sessions: [] })
    store.openSessionMenu({ id: 'aa19f402', key: 'aa19f402', title: 'Old title' }, 40, 60)
    const saving = store.renameSession('aa19f402', 'New title'); expect(snap().sessionMenu?.pending).toBe(true)
    store.closeSessionMenu(); finish?.({ ok: false, error: 'Disconnected' }); await saving; expect(snap().sessionMenu).toBeNull()
  })

  test('task startup waits for the selected model and does not submit on rejection', async () => {
    await tick(); let finishModel: ((v: Record<string, unknown>) => void) | undefined
    const prevCall = bridge.call.bind(bridge)
    bridge.call = (m, p = {}) => m === 'slash' && String(p.command).startsWith('/model ') ? (bridge.calls.push({ method: m, params: p }), new Promise(r => { finishModel = r })) : prevCall(m, p)
    store.openTaskModal(); const start = store.startTask('Use the chosen model', false, 'default', 'gpt-5.6-sol'); await tick()
    expect(hasCall(bridge, 'turn.submit')).toBe(false)
    expect(callsOf(bridge, 'slash')[0]).toMatchObject({ params: { command: '/model gpt-5.6-sol', session_key: snap().sessionKey } })
    finishModel?.({ ok: true, model: 'gpt-5.6-sol' }); await start; expect(snap().model).toBe('gpt-5.6-sol'); expect(callsOf(bridge, 'turn.submit')).toHaveLength(1)
    store.openTaskModal(); const rejected = store.startTask('Do not send', false, 'default', 'missing-model'); await tick()
    finishModel?.({ ok: false, error: 'Model unavailable' }); await rejected
    expect(callsOf(bridge, 'turn.submit')).toHaveLength(1); expect(snap()).toMatchObject({ taskModalOpen: true, error: 'Model unavailable' })
  })

  test('⌘N opens the task modal; startTask re-keys, arms the ceiling, submits in order', async () => {
    const before = snap().sessionKey
    expect(snap().taskModalOpen).toBe(false); store.openTaskModal(); expect(snap().taskModalOpen).toBe(true)
    await store.startTask('  Add rate limiting  ', true)
    expect(snap().taskModalOpen).toBe(false); expect(snap().sessionKey).not.toBe(before)
    expect(callsOf(bridge, 'initialize')[0]).toBeDefined()
    expect(callsOf(bridge, 'set_plan_mode')[0]).toMatchObject({ params: { enabled: true } })
    expect(callsOf(bridge, 'turn.submit')[0]).toMatchObject({ params: { text: 'Add rate limiting' } })
    const order = bridge.calls.map(c => c.method)
    expect(order.indexOf('initialize')).toBeLessThan(order.indexOf('set_plan_mode'))
    expect(order.indexOf('set_plan_mode')).toBeLessThan(order.indexOf('turn.submit'))
  })

  test('startTask without the plan switch leaves the daemon ceiling alone', async () => {
    store.openTaskModal(); await store.startTask('ship it', false)
    expect(hasCall(bridge, 'set_plan_mode')).toBe(false); expect(hasCall(bridge, 'turn.submit')).toBe(true)
  })

  test('startTask with an empty objective just opens a fresh session', async () => {
    const before = snap().sessionKey; store.openTaskModal(); await store.startTask('   ', true)
    expect(snap().sessionKey).not.toBe(before); expect(hasCall(bridge, 'turn.submit')).toBe(false); expect(snap().taskModalOpen).toBe(false)
  })

  test('preset folder opening reports a refused host response and permits retry', async () => {
    await tick(); bridge.respondWith(() => ({ ok: true, path: '/fixture/presets/reviewer' }))
    const opened: string[] = []; Object.assign(window.xerxes, { openPath: async (p: string) => { opened.push(p); return false } })
    await store.openAgentPresetLocation('reviewer')
    expect(opened).toEqual(['/fixture/presets/reviewer']); expect(snap().agentPresetsError).toContain('file manager could not open'); expect(snap().failed).toBeNull()
    Object.assign(window.xerxes, { openPath: async () => true }); await store.openAgentPresetLocation('reviewer'); expect(snap().agentPresetsError).toBeNull()
  })

  test('preset mutations report local errors without replacing the task failure state', async () => {
    await tick(); bridge.respondWith(() => ({ ok: false, error: 'Preset validation rejected the draft' }))
    expect(await store.copyAgentPreset('default', 'review-copy')).toBe(false); expect(snap().agentPresetsError).toBe('Preset validation rejected the draft')
    expect(await store.writeAgentPreset('review-copy', 'invalid: [')).toBe(false); expect(snap().failed).toBeNull()
    const selected = snap().currentAgentPreset
    expect(await store.selectAgentPreset('review-copy')).toBe(false); expect(snap().currentAgentPreset).toBe(selected)
    bridge.respondWith(m => m === 'agentPreset.list' ? { ok: true, presets: [] } : { ok: true })
    expect(await store.writeAgentPreset('review-copy', 'name: reviewer')).toBe(true); expect(snap().agentPresetsError).toBeNull(); expect(snap().failed).toBeNull()
  })

  test('new tasks stage an agent preset and the roster mirrors daemon management RPCs', async () => {
    bridge.respondWith(m => m === 'initialize' ? { ...INIT, agent_name: 'creator', session: { ...INIT.session, agent_id: 'creator' } }
      : m === 'agentPreset.list' ? { ok: true, presets: [{ id: 'default', name: 'Default', description: 'Coding', trust: 'system', is_default: true, manageable: false }, { id: 'creator', name: 'Creator', description: 'Authors presets', trust: 'system', is_default: false, manageable: false }] } : { ok: true })
    await store.loadAgentPresets(); expect(snap().agentPresets.map(r => r.id)).toEqual(['default', 'creator'])
    await store.startTask('', false, 'creator')
    expect(callsOf(bridge, 'initialize').at(-1)?.params).toMatchObject({ agent_id: 'creator' }); expect(snap().currentAgentPreset).toBe('creator')
    bridge.push('agent_preset_selected', { agent_preset: 'default' }); expect(snap().currentAgentPreset).toBe('default')
  })

  test('the direct Creator mode launch opens a blank creator session', async () => {
    store.startCreatorMode(); await tick()
    expect(callsOf(bridge, 'initialize').at(-1)?.params).toMatchObject({ agent_id: 'creator' }); expect(hasCall(bridge, 'turn.submit')).toBe(false)
  })

  test('the task modal refuses to open while a turn runs', () => {
    bridge.push('turn_begin', { user_input: 'busy' }); expect(snap().turnActive).toBe(true)
    store.openTaskModal(); expect(snap().taskModalOpen).toBe(false)
  })

  test('skill telemetry restores from RPC and adopts live structured suggestions', async () => {
    bridge.respondWith(m => m === 'skill_suggestions' ? { ok: true, suggestions: [{ skill_name: 'release-checklist', description: 'Repeat the verified release sequence.', version: '0.1.0', source_path: '/tmp/release/SKILL.md', tool_count: 4, unique_tools: ['Read', 'Bash'] }] } : m === 'initialize' ? INIT : { ok: true })
    store.loadSkillSuggestions(); await tick()
    expect(snap().skillSuggestions[0]).toMatchObject({ skillName: 'release-checklist', toolCount: 4, uniqueTools: ['Read', 'Bash'] })
    bridge.push('notification', { level: 'info', message: 'Skill suggestion: test-loop', skill: { skillName: 'test-loop', description: 'Reuse the test loop.', version: '0.1.0', sourcePath: '/tmp/test/SKILL.md', toolCount: 2, uniqueTools: ['Bash'] } })
    expect(snap().skillSuggestions.map(r => r.skillName)).toEqual(['release-checklist', 'test-loop'])
  })

  test('creator mode restores its declarative policy trace from the daemon', async () => {
    bridge.respondWith(m => m === 'creator_trace' ? { ok: true, trace: [{ action: 'define', name: 'briefing', version: '0.1.0', status: 'ok', detail: '', at: '2026-03-24T10:00:00.000Z' }] } : m === 'initialize' ? INIT : { ok: true })
    store.loadCreatorTrace(); await tick()
    expect(snap().creatorTrace).toEqual([{ action: 'define', name: 'briefing', version: '0.1.0', status: 'ok', detail: '', at: '2026-03-24T10:00:00.000Z' }])
  })

  test('the status echo carries cost and provider telemetry into the snapshot', () => {
    expect(snap().costUsd).toBeNull()
    bridge.push('status_update', { cost_usd: 0.41, context_tokens: 12_000, max_context: 262_144, llm_duration_ms: 2_100, ttft_ms: 640, tokens_per_second: 37.25, cache_hit_rate: 0.75, total_input_tokens: 8_000, total_output_tokens: 400 })
    expect(snap()).toMatchObject({ costUsd: 0.41, contextTokens: 12_000, contextMax: 262_144, llmDurationMs: 2_100, llmSteps: 1, ttftMs: 640, tokensPerSecond: 37.25, cacheHitRate: 0.75, inputTokens: 8_000, outputTokens: 400 })
    bridge.push('status_update', { llm_duration_ms: 900, ttft_ms: 1_360, total_input_tokens: 9_000, total_output_tokens: 500 })
    bridge.push('tool_call', { tool_call_id: 'metric-tool', name: 'ReadFile', arguments: '{}' })
    bridge.push('tool_result', { tool_call_id: 'metric-tool', name: 'ReadFile', duration_ms: 500, return_value: 'ok' })
    expect(snap()).toMatchObject({ llmDurationMs: 3_000, llmSteps: 2, toolDurationMs: 500, toolSteps: 1, ttftMs: 1_000, inputTokens: 9_000, outputTokens: 500 })
    bridge.push('status_update', { context_tokens: 13_000 }); expect(snap()).toMatchObject({ contextMax: 262_144, costUsd: 0.41, ttftMs: 1_000 })
    bridge.push('status_update', { max_context: 0 }); expect(snap().contextMax).toBeNull()
  })

  test('the daemon cache rate is not diluted by all-time uncached input', () => {
    bridge.push('status_update', { cache_hit_rate: 0.9985, cache_read_tokens: 31_329_384, cache_creation_tokens: 930_704, total_input_tokens: 4_778_179, total_output_tokens: 487_320 })
    expect(snap().cacheHitRate).toBe(0.9985); expect(snap().cacheReadTokens).toBe(31_329_384); expect(snap().cacheWriteTokens).toBe(930_704)
  })

  test('initialize adopts the workspace git branch from the daemon', async () => {
    store.openTaskModal(); await store.startTask('', false); expect(snap().branch).toBe('main')
  })

  test('a daemon drop mid-turn folds live runs so carets cannot resurrect', async () => {
    bridge.push('turn_begin', { user_input: 'hello' }); bridge.push('text_part', { text: 'partial reply' })
    const streaming = () => snap().blocks.filter(b => (b.kind === 'agent' || b.kind === 'thinking') && b.streaming).map(b => (b.kind === 'agent' || b.kind === 'thinking' ? { kind: b.kind, text: b.text } : { kind: b.kind }))
    expect(streaming()).toEqual([{ kind: 'agent', text: 'partial reply' }])
    bridge.respondWith(() => { throw new Error('socket closed') }); store.retryConnection(); await tick()
    expect(snap().turnActive).toBe(false); expect(streaming()).toEqual([]); expect(snap().blocks.some(b => b.kind === 'agent' && b.text === 'partial reply')).toBe(true)
    bridge.respondWith(m => m === 'initialize' ? { ok: true, session: { id: 's1' } } : { ok: true })
    bridge.push('turn_begin', { user_input: 'again' }); bridge.push('text_part', { text: 'fresh' })
    expect(streaming()).toEqual([{ kind: 'agent', text: 'fresh' }]); expect(snap().blocks.filter(b => b.kind === 'agent' && b.text === 'partial reply')).toHaveLength(1)
    bridge.push('turn_end', {}); expect(streaming()).toEqual([])
  })

  test('initialize reconciles a stuck acting badge with daemon turn truth', async () => {
    bridge.push('turn_begin', { user_input: 'hello' }); bridge.push('text_part', { text: 'unterminated' }); expect(snap().turnActive).toBe(true)
    bridge.respondWith(m => m === 'initialize' ? { ok: true, session: { id: 's1' } } : { ok: true }); await store.retryConnection()
    expect(snap().turnActive).toBe(false); expect(snap().blocks.some(b => (b.kind === 'agent' || b.kind === 'thinking') && b.streaming)).toBe(false)
    expect(snap().blocks.some(b => b.kind === 'agent' && b.text === 'unterminated')).toBe(true)
  })

  test('a checkpoint marks only turns that changed files, not every turn after one did', () => {
    const checkpoints = () => snap().blocks.filter(b => b.kind === 'checkpoint').length
    bridge.push('turn_begin', { user_input: 'edit' })
    const e = editCall('src/a.ts', 'one', 'two', 'e1'); bridge.push(e.type, e.payload); bridge.push('turn_end', {}); expect(checkpoints()).toBe(1)
    bridge.push('turn_begin', { user_input: 'review it' }); bridge.push('text_part', { text: 'No files were modified during the review.' }); bridge.push('turn_end', {})
    expect(checkpoints()).toBe(1); expect(snap().blocks.at(-1)?.kind).toBe('agent')
  })

  test('a runtime restart never strands the window on a conversation that was never saved', async () => {
    await tick(); bridge.respondWith(m => m === 'initialize' ? { ...INIT, session_id: 'unsaved123' } : { ok: true })
    await store.retryConnection(); expect(snap().currentId).toBe('unsaved123')
    bridge.respondWith((m, p) => m !== 'initialize' ? { ok: true }
      : p.resume_session_id ? Promise.reject(new Error("Error invoking remote method 'daemon:call': Error: rpc -32000: Validation error for session_id: saved conversation is missing; use /resume to choose an existing conversation or /new to start one"))
      : { ...INIT, session_id: 'fresh456' })
    await store.retryConnection()
    expect(snap().connection).toBe('online'); expect(snap().error).toBeNull(); expect(snap().currentId).toBe('fresh456')
    expect(callsOf(bridge, 'initialize').slice(-2).map(c => Boolean(c.params.resume_session_id))).toEqual([true, false])
    expect(snap().blocks.some(b => b.kind === 'notice')).toBe(false)
  })

  test('a chat still running its turn after an app restart is attached to, not replaced by a new task', async () => {
    await tick()
    bridge.respondWith((m, p) => m === 'session.active_list' ? { ok: true, sessions: [{ id: 'daf5d637677b', key: 'desktop-old-rd637677b' }] }
      : m !== 'initialize' ? { ok: true } : p.resume_session_id ? Promise.reject(new Error(RUNNING_ELSEWHERE))
      : p.session_key === 'desktop-old-rd637677b' ? { ...INIT, session_id: 'daf5d637677b', session: { id: 'daf5d637677b', key: 'desktop-old-rd637677b' } } : { ...INIT, session_id: 'fresh-new-task' })
    await store.openSession('daf5d637677b')
    expect(snap().currentId).toBe('daf5d637677b'); expect(snap().error).toBeNull()
    expect(callsOf(bridge, 'initialize').some(c => c.params.session_key === 'desktop-old-rd637677b' && !c.params.resume_session_id)).toBe(true)
    expect(snap().currentId).not.toBe('fresh-new-task')
  })

  test('reattaching a running chat bound under its own id resumes it by id, never with a bare initialize on that key', async () => {
    await tick(); let resumes = 0
    bridge.respondWith((m, p) => m === 'session.active_list' ? { ok: true, sessions: [{ id: 'c26fc8decd8f', key: 'c26fc8decd8f' }] }
      : m !== 'initialize' ? { ok: true } : p.resume_session_id === 'c26fc8decd8f' && resumes++ === 0 ? Promise.reject(new Error(RUNNING_ELSEWHERE))
      : p.resume_session_id === 'c26fc8decd8f' ? { ...INIT, session_id: 'c26fc8decd8f', session: { id: 'c26fc8decd8f', key: 'c26fc8decd8f' } } : { ...INIT, session_id: 'fresh-new-task' })
    await store.openSession('c26fc8decd8f')
    expect(snap().currentId).toBe('c26fc8decd8f')
    expect(callsOf(bridge, 'initialize').some(c => c.params.session_key === 'c26fc8decd8f' && !c.params.resume_session_id)).toBe(false); expect(resumes).toBe(2)
  })

  test('on an SSH workspace, a chat running in another view is brought forward there, not pulled into this view', async () => {
    await tick(); (store as unknown as { patch(m: Record<string, unknown>): void }).patch({ storageScope: 'ssh:softnu-local:' })
    const opened: Array<{ dir: string | undefined; id: string | undefined; options: Record<string, unknown> | undefined }> = []
    ;(bridge as XerxesLike).openWorkspaceWindow = async (dir, id, options) => { opened.push({ dir, id, options }); return options?.existingOnly ? dir : null }
    bridge.respondWith((m, p) => m !== 'initialize' ? { ok: true } : p.resume_session_id === 'running0001' ? Promise.reject(new Error(RUNNING_ELSEWHERE)) : INIT)
    const before = snap().currentId; await store.openSession('running0001')
    expect(opened).toEqual([{ dir: '/repo', id: 'running0001', options: { existingOnly: true } }])
    expect(bridge.calls.some(c => c.method === 'initialize' && !c.params.resume_session_id && c.params.session_key !== undefined && String(c.params.session_key).includes('running'))).toBe(false)
    expect(snap().currentId).toBe(before)
  })

  test('undoChanges drops undone files from the review list and reports refusals', async () => {
    bridge.push('turn_begin', { user_input: 'edit' })
    for (const e of [editCall('src/a.ts', 'one', 'two', 'e1'), editCall('src/b.ts', 'three', 'four', 'e2')]) bridge.push(e.type, e.payload)
    expect(snap().changes.map(c => c.path)).toEqual(['src/a.ts', 'src/b.ts'])
    bridge.respondWith(m => m === 'changes.undo' ? { ok: true, reverted: 1, results: [{ path: 'src/a.ts', ok: true, reverted: 1 }, { path: 'src/b.ts', ok: false, error: 'file changed since edit 1 of 1 — refusing to undo blindly' }] } : { ok: true })
    await store.undoChanges(null); expect(snap().changes.map(c => c.path)).toEqual(['src/b.ts']); expect(snap().blocks.at(-1)?.kind).toBe('notice')
  })

  test('createWorktree opens a fresh session in the new worktree and keeps the unsent task', async () => {
    const used: unknown[][] = []; (bridge as XerxesLike).openWorkspaceWindow = async (...args) => { used.push(args); return args[0] }
    bridge.respondWith(m => m === 'workspace.worktree' ? { ok: true, path: '/repo/repo-feat-x', branch: 'feat-x' } : { ok: true })
    const draft = { kind: 'template', objective: 'Work in isolation', planFirst: true, model: 'm', agentPreset: 'default' } as const
    store.openTaskModal(); await store.createWorktree('feat x', draft)
    expect(hasCall(bridge, 'workspace.worktree')).toBe(true)
    expect(used).toEqual([['/repo/repo-feat-x', undefined, { fresh: true, draft }]])
    expect(snap().taskModalOpen).toBe(false)
  })

  test('edits fold into per-file changes with real hunks and stats', () => {
    bridge.push('turn_begin', { user_input: 'fix it' })
    const call = editCall('src/a.ts', 'old line\nold two', 'new line\nnew two\nnew three'); bridge.push(call.type, call.payload)
    const changes = snap().changes
    expect(changes).toHaveLength(1); expect(changes[0]).toMatchObject({ path: 'src/a.ts', adds: 3, dels: 2 })
    expect(changes[0]!.hunks.filter(l => l.kind === 'del')).toHaveLength(2); expect(changes[0]!.hunks.filter(l => l.kind === 'add')).toHaveLength(3)
  })

  test('an error notification during a turn marks it failed; retry continues the turn instead of resending the prompt', async () => {
    bridge.push('turn_begin', { user_input: 'make it pass' }); bridge.push('notification', { severity: 'error', body: 'provider 429: quota exceeded' }); bridge.push('turn_end', {})
    expect(snap().failed).toMatchObject({ error: 'provider 429: quota exceeded', turn: 1, lastUser: 'make it pass' }); expect(snap().turnFailed).toBe(true)
    store.retryFailed(); await tick(); expect(snap().failed).toBeNull()
    const last = callsOf(bridge, 'turn.submit').at(-1)
    expect(last?.params.display_text).toBe('Continue'); expect(last?.params.text).toContain('provider 429: quota exceeded'); expect(last?.params.text).not.toContain('make it pass')
    expect(snap().blocks.filter(b => b.kind === 'user').map(b => b.text)).toEqual(['make it pass', 'Continue'])
  })

  test('compaction recovery targets the session, retains rejected failures, and never resubmits the goal', async () => {
    bridge.push('turn_begin', { user_input: 'continue goal' }); bridge.push('notification', { severity: 'error', body: 'Automatic context compaction failed: 400' }); bridge.push('turn_end', {})
    bridge.respondWith(() => ({ ok: false, error: 'Provider rejected compaction' })); await store.retryCompaction()
    expect(snap().failed?.error).toContain('Provider rejected compaction')
    expect(bridge.calls.at(-1)).toEqual({ method: 'slash', params: { session_key: snap().sessionKey, command: '/compact' } })
    bridge.respondWith(() => ({ ok: true, output: 'Compacted successfully' })); await store.retryCompaction()
    expect(snap().failed).toBeNull(); expect(callsOf(bridge, 'turn.submit')).toHaveLength(0)
  })

  test('a clean turn ends without failure and clears the queue', () => {
    bridge.push('turn_begin', { user_input: 'hello' }); bridge.push('turn_end', {})
    expect(snap().failed).toBeNull(); expect(snap().turnFailed).toBe(false)
  })

  test('recoverable mid-turn tool_result errors never mark a completed turn as failed', () => {
    bridge.push('turn_begin', { user_input: 'check weights' })
    bridge.push('tool_call', { tool_call_id: 'tc-1', name: 'read_file', arguments: '{"path":"/missing"}' })
    bridge.push('tool_result', { tool_call_id: 'tc-1', name: 'read_file', permitted: true, error: 'file does not exist', return_value: 'file does not exist' })
    bridge.push('text_part', { text: 'Found the checkpoint at the alternate GCS path and finished all steps.' }); bridge.push('turn_end', { stop_reason: 'end_turn' })
    expect(snap().failed).toBeNull(); expect(snap().turnFailed).toBe(false)
  })

  test('turn_end explicit failure payload marks the turn failed even without a prior notification', () => {
    bridge.push('turn_begin', { user_input: 'run task' }); bridge.push('turn_end', { failed: true, error: 'ACP agent exited unexpectedly' })
    expect(snap().turnFailed).toBe(true); expect(snap().failed).toMatchObject({ error: 'ACP agent exited unexpectedly', turn: 1, lastUser: 'run task' })
  })

  test('session_attention refreshes sidebar sessions without polluting the active transcript', async () => {
    const blocksBefore = snap().blocks.length, listBefore = callsOf(bridge, 'session.list').length
    bridge.push('session_attention', { session_id: 'other-session-42', session_title: 'Background worker', event_type: 'turn_end', payload: { stop_reason: 'completed' } }); await tick()
    expect(snap().blocks.length).toBe(blocksBefore); expect(callsOf(bridge, 'session.list').length).toBeGreaterThan(listBefore)
  })

  test('live ACP steer keeps its user bubble without ghost queue items and rehydrates from inflight.steers on reopen', async () => {
    bridge.push('turn_begin', { user_input: 'continue' }); bridge.respondWith(m => m === 'turn.steer' ? { ok: true, disposition: 'live_steer' } : { ok: true })
    expect(await store.steer('switch to GLM Genmix v1 normalizer')).toBe(true); expect(snap().queue).toHaveLength(0)
    expect(snap().blocks.filter(b => b.kind === 'user').map(b => b.text)).toEqual(['continue', 'switch to GLM Genmix v1 normalizer'])
    const builder = new BlockBuilder(); applyInflightTurn(builder, { user: 'continue', thinking: 'Checking bucket', steers: ['switch to GLM Genmix v1 normalizer'] })
    expect(builder.snapshot(true).filter(b => b.kind === 'user').map(b => b.text)).toEqual(['continue', 'switch to GLM Genmix v1 normalizer'])
  })

  test('live ACP steer and steerNow render exactly one user bubble regardless of steer_input, steer_applied, and RPC arrival order', async () => {
    const sid = snap().currentId; bridge.push('acp_status', { session_id: sid, binding: acpBinding(sid) }); bridge.push('turn_begin', { user_input: 'initial task' })
    const orders: ReadonlyArray<readonly ('input' | 'applied' | 'rpc')[]> = [['input', 'applied', 'rpc'], ['input', 'rpc', 'applied'], ['rpc', 'input', 'applied'], ['rpc', 'applied', 'input'], ['applied', 'input', 'rpc'], ['applied', 'rpc', 'input']]
    for (const [idx, order] of orders.entries()) {
      const text = `steer-order-${idx}-${order.join('-')}`; let capturedId = '', resolveRpc!: (v: Record<string, unknown>) => void
      bridge.respondWith((m, p) => m === 'turn.steer' ? (capturedId = String(p.client_steer_id ?? ''), new Promise(r => { resolveRpc = r })) : { ok: true })
      const pendingCall = idx % 2 === 0 ? store.steer(text) : store.steerNow(text); await tick(2)
      for (const step of order) {
        if (step === 'input') bridge.push('steer_input', { content: text, client_steer_id: capturedId })
        else if (step === 'applied') bridge.push('steer_applied', { session_id: snap().currentId, contents: [text], count: 1 })
        else { resolveRpc({ ok: true, disposition: 'live_steer' }); await pendingCall }
      }
      expect(await pendingCall).toBe(true); expect(snap().blocks.filter(b => b.kind === 'user' && b.text === text)).toHaveLength(1)
    }
    expect(snap().queue).toHaveLength(0)
  })

  test('cancel falls back to acp.cancel only when turn.cancel returns ok:false on a connected external ACP session', async () => {
    const sid = snap().currentId; bridge.push('acp_status', { session_id: sid, binding: acpBinding(sid) })
    bridge.respondWith(m => m === 'turn.cancel' ? { ok: false } : m === 'acp.cancel' ? { ok: true, cancelled: true } : { ok: true })
    store.cancel(); await tick(); expect(hasCall(bridge, 'turn.cancel')).toBe(true); expect(hasCall(bridge, 'acp.cancel')).toBe(true)
  })

  test('steerNow on Antigravity uses live turn.steer instead of cancelling the active turn', async () => {
    const sid = snap().currentId; bridge.push('acp_status', { session_id: sid, binding: acpBinding(sid) })
    bridge.push('turn_begin', { user_input: 'run benchmark' }); bridge.resetCalls()
    bridge.respondWith(m => m === 'turn.steer' ? { ok: true, disposition: 'live_steer' } : { ok: true })
    expect(await store.steerNow('focus on 32K normalizer')).toBe(true); expect(hasCall(bridge, 'turn.cancel')).toBe(false)
    expect(callsOf(bridge, 'turn.steer')[0]?.params).toMatchObject({ content: 'focus on 32K normalizer', live: true })
  })

  test('plan mode captures agent markdown as the working plan', () => {
    bridge.push('status_update', { plan_mode: true }); bridge.push('turn_begin', { user_input: 'plan the fix' })
    bridge.push('text_part', { text: '# Plan\n- [ ] reproduce\n- [ ] fix' }); bridge.push('turn_end', {})
    expect(snap().plan?.items).toHaveLength(2); expect(snap().plan?.items[0]).toMatchObject({ done: false, text: 'reproduce' }); expect(snap().planMode).toBe(true)
  })

  test('a plan-review question captures the proposal and renders approval-shaped', () => {
    bridge.push('status_update', { plan_mode: true }); bridge.push('turn_begin', { user_input: 'plan it' }); bridge.push('text_part', { text: '## Approach\n- [ ] step one' })
    bridge.push('question_request', { id: 'q1', tool_call_id: '', questions: [{ id: 'answer', question: 'Do you approve this plan?', options: ['Approve plan and proceed', 'Keep planning'], allow_free_form: true }] })
    expect(snap().question?.requestId).toBe('q1'); expect(snap().plan?.markdown).toContain('## Approach')
    store.answerQuestion('q1', { answer: 'Approve plan and proceed' })
    expect(callsOf(bridge, 'question_response')[0]?.params.answers).toEqual({ answer: 'Approve plan and proceed' })
  })

  test('approvals map onto the daemon vocabulary exactly', () => {
    bridge.push('approval_request', { id: 'ap1', tool_call_id: 't9', tool_name: 'bash', action: 'bash', description: 'rm -rf dist' })
    expect(snap().approval?.id).toBe('ap1')
    store.approve('ap1', 'allow_once'); store.approve('ap1', 'deny')
    bridge.push('approval_response', { id: 'ap1' }); bridge.push('approval_request', { id: 'ap2', tool_name: 'bash' })
    store.approve('ap2', 'allow_session')
    bridge.push('approval_response', { id: 'ap2' }); bridge.push('approval_request', { id: 'ap3', tool_name: 'bash' })
    store.approve('ap3', 'deny')
    expect(callsOf(bridge, 'permission_response').map(c => c.params.response)).toEqual(['approve', 'approve_for_session', 'reject'])
  })

  test("an approval answered in another window clears this window's card", () => {
    bridge.push('approval_request', { id: 'ap-other', tool_name: 'send_message', description: 'send it' })
    bridge.push('approval_response', { request_id: 'unrelated', response: 'approve' }); expect(snap().approval?.id).toBe('ap-other')
    bridge.push('approval_response', { request_id: 'ap-other', response: 'approve' }); expect(snap().approval).toBeNull()
  })

  test('selecting a provider switches the profile and adopts its model', async () => {
    const profiles = [{ name: 'kimi-code', provider: 'moonshot', model: 'kimi-for-coding', active: true }, { name: 'zai', provider: 'z-ai', model: 'glm-5.2', active: false }]
    bridge.respondWith(m => m === 'provider_list' ? { ok: true, profiles } : defaultResp(m, {}))
    await store.loadProviders(); await tick(); expect(snap().providers).toHaveLength(2)
    const initCount = callsOf(bridge, 'initialize').length
    store.selectProvider('zai'); await tick()
    expect(callsOf(bridge, 'provider_select')[0]?.params.name).toBe('zai'); expect(callsOf(bridge, 'initialize')).toHaveLength(initCount); expect(snap().model).toBe('glm-5.2')
    const callsBefore = bridge.calls.length; store.selectProvider('kimi-code'); store.selectProvider('nope'); expect(bridge.calls.length).toBe(callsBefore)
    bridge.push('turn_begin', { user_input: 'hold on' }); store.selectProvider('zai'); expect(callsOf(bridge, 'provider_select').length).toBe(1)
  })

  test('initialize failure flips the snapshot offline; recovery comes back', () => withBoot(({ store: off }) => { expect(off.getSnapshot().connection).toBe('offline') }, () => { throw new Error('daemon not connected') }))

  test('resuming a session adopts the daemon-bound key for every later call', async () => {
    bridge.respondWith((m, p) => m === 'initialize' && p.resume_session_id === 'bb229911' ? {
      ok: true, session_id: 'bb229911',
      session: { id: 'bb229911', key: 'bb229911', title: 'resumed task', plan_mode: false, messages: [], turn_count: 39, calls: 1_200, llm_duration_ms: 30_947_000, llm_steps: 1_200, tool_duration_ms: 120_100, tool_steps: 906, input_tokens: 142_000, output_tokens: 8_000, ttft_samples: 100, ttft_total_ms: 850_000, ttft_avg_ms: 8_500, cache_hit_rate: 0.98, tokens_per_second: 43 },
    } : defaultResp(m, p))
    await store.openSession('bb229911'); await tick()
    expect(snap()).toMatchObject({ turnCount: 39, llmDurationMs: 30_947_000, llmSteps: 1_200, toolDurationMs: 120_100, toolSteps: 906, inputTokens: 142_000, outputTokens: 8_000, ttftMs: 8_500, cacheHitRate: 0.98, tokensPerSecond: 43 })
    await store.submit('continue this'); expect(callsOf(bridge, 'turn.submit')[0]?.params.session_key).toBe('bb229911')
  })

  test('model picks ride the daemon /model slash and are refused mid-turn', async () => {
    bridge.push('turn_begin', { user_input: 'busy' }); store.pickModel('glm-5.2')
    expect(bridge.calls.some(c => c.method === 'slash' && String(c.params.command).includes('glm-5.2'))).toBe(false)
    bridge.push('turn_end', {}); store.pickModel('glm-5.2'); await tick()
    expect(bridge.calls.find(c => c.method === 'slash' && c.params.command === '/model glm-5.2')).toBeTruthy()
    expect(bridge.calls.some(c => c.method === 'initialize' && c.params.model === 'glm-5.2')).toBe(false); expect(hasCall(bridge, 'reasoning_levels')).toBe(true)
  })

  test('loadReasoningLevels populates thinking levels silently for T3ModelPicker', async () => {
    bridge.respondWith((m, p) => m === 'reasoning_levels' ? { ok: true, current: 'high', default: 'medium', levels: ['low', 'medium', 'high', 'xhigh', 'max'].map(effort => ({ effort })) } : defaultResp(m, p))
    store.loadReasoningLevels({ silent: true }); await tick()
    expect(snap().reasoningEffort).toBe('high'); expect(snap().reasoningDefault).toBe('medium')
    expect(snap().reasoningLevels.map(r => r.effort)).toEqual(['low', 'medium', 'high', 'xhigh', 'max']); expect(snap().reasoningLoading).toBe(false)
  })

  test('refreshBranch tracks live git checkouts via git.branch and falls back to git.status on older daemons', async () => {
    store.syncBranch('vnext-into-main'); expect(snap().branch).toBe('vnext-into-main')
    bridge.respondWith((m, p) => m === 'git.branch' ? { ok: true, branch: 'main' } : defaultResp(m, p))
    await store.refreshBranch(); expect(snap().branch).toBe('main')
    bridge.respondWith((m, p) => m === 'git.branch' ? { ok: false, code: 'git-unknown-method', error: 'Unknown git method: git.branch' } : m === 'git.status' ? { ok: true, repository: { branch: 'feat/live-sync', detached: false } } : defaultResp(m, p))
    await store.refreshBranch(); expect(snap().branch).toBe('feat/live-sync')
  })

  test('status_update carries the session permission mode and foreign titles stay out', () => {
    bridge.push('status_update', { model: 'glm-5.2', context_tokens: 900, permission_mode: 'manual' }); expect(snap().permissionMode).toBe('manual')
    bridge.push('session_title', { session_id: 'someoneelse', title: 'Other Client Task' }); expect(snap().currentTitle).toBe('')
    bridge.push('session_title', { session_id: INIT.session_id, title: 'Ours' }); expect(snap().currentTitle).toBe('Ours')
  })

  test('a refused plan-mode flip never arms a local ceiling', async () => {
    bridge.respondWith(m => m === 'set_plan_mode' ? { ok: false, error: 'no active session' } : defaultResp(m, {}))
    store.setPlanMode(true); await tick(); expect(snap().planMode).toBe(false); expect(snap().blocks.at(-1)?.kind).toBe('notice')
  })

  test('provider model catalogs load by exact profile without switching it', async () => {
    bridge.respondWith((m, p) => m === 'provider_models' ? (expect(p.profile_name).toBe('zai'), {
      ok: true, profile: 'zai', models: ['glm-5.3-flash', 'glm-5.2'],
      catalog: [{ id: 'glm-5.3-flash', context_limit: 262_144, max_output_tokens: 65_536, context_source: 'provider' }, { id: 'glm-5.2', context_limit: 1_000_000, max_output_tokens: 131_072, context_source: 'catalog', output_source: 'catalog' }],
    }) : m === 'initialize' ? INIT : { ok: true })
    store.loadProviderModels('zai'); await tick()
    expect(snap().providerModels.zai).toEqual([
      { id: 'glm-5.3-flash', contextLimit: 262_144, contextSource: 'provider', maxOutputTokens: 65_536, overridden: false },
      { id: 'glm-5.2', contextLimit: 1_000_000, contextSource: 'catalog', maxOutputTokens: 131_072, outputSource: 'catalog', overridden: false },
    ])
    expect(snap().providerModelLoading).toEqual([]); expect(callsOf(bridge, 'provider_models')[0]?.params).toEqual({ profile_name: 'zai' })
  })

  test('model capacity edits send exact per-profile override fields', async () => {
    bridge.respondWith(m => m === 'provider_model_override' ? { ok: true } : { ok: true, models: [] })
    store.saveModelCapabilities(' zai ', ' glm-5.2 ', 1_000_000, 131_072); await tick()
    expect(callsOf(bridge, 'provider_model_override')[0]?.params).toEqual({ profile_name: 'zai', model: 'glm-5.2', context_limit: 1_000_000, max_output_tokens: 131_072 })
    expect(hasCall(bridge, 'provider_models')).toBe(true)
  })

  test('provider save returns daemon refusal to keep the editor open for retry', async () => {
    const inits = callsOf(bridge, 'initialize').length
    bridge.respondWith(m => m === 'provider_save' ? { ok: false, error: 'Profile path is read-only' } : {})
    expect(await store.saveProvider({ name: 'local', baseUrl: 'https://example.invalid/v1', model: 'test' })).toBe('Profile path is read-only')
    expect(callsOf(bridge, 'initialize')).toHaveLength(inits); expect(await store.saveProvider({ name: '', baseUrl: '', model: '' })).toContain('required')
  })

  test('saving a provider persists via provider_save with exact wire fields', async () => {
    store.saveProvider({ name: ' openrouter ', baseUrl: ' https://api.local/v1 ', model: ' glm-5.2 ', provider: '', apiKey: '  ' }); await tick()
    expect(callsOf(bridge, 'provider_save')[0]?.params).toEqual({ name: 'openrouter', base_url: 'https://api.local/v1', model: 'glm-5.2' })
    await store.saveProvider({ name: 'resp', baseUrl: 'https://api.local/v1', model: 'nemotron', provider: 'openai', responsesApi: true })
    expect(callsOf(bridge, 'provider_save').at(-1)?.params).toEqual({ name: 'resp', base_url: 'https://api.local/v1', model: 'nemotron', provider: 'openai', responses_api: true })
    const calls = bridge.calls.length; store.saveProvider({ name: '', baseUrl: '', model: '' })
    expect(bridge.calls.length).toBe(calls); expect(snap().blocks.at(-1)?.kind).toBe('notice')
    bridge.push('turn_begin', { user_input: 'busy' }); store.saveProvider({ name: 'x', baseUrl: 'y', model: 'z' }); expect(callsOf(bridge, 'provider_save').length).toBe(2)
  })

  test('built-in sign-ins cannot be deleted as profiles and stale account errors stay in Settings', async () => {
    let profiles = [{ name: 'codex', provider: 'openai-codex', signs_in: true }, { name: 'claude-code', provider: 'claude-code', signs_in: true }, { name: 'codex-old', provider: 'openai-codex', signs_in: true }]
    bridge.respondWith(m => m === 'provider_list' ? { ok: true, profiles } : m === 'provider_delete' ? { ok: false, error: 'No provider profile named codex-old' } : defaultResp(m, {}))
    await store.loadProviders(); store.deleteProvider('codex'); store.deleteProvider('claude-code'); expect(hasCall(bridge, 'provider_delete')).toBe(false)
    profiles = profiles.slice(0, 2); const previous = snap().blocks; store.deleteProvider('codex-old'); await tick()
    expect(snap().providerSwitchError).toContain('codex-old'); expect(snap().providers.map(r => r.name)).toEqual(['codex', 'claude-code']); expect(snap().blocks).toEqual(previous)
  })

  test('deleting a provider refuses the active profile and the daemon vocabulary', async () => {
    const profiles = [{ name: 'kimi-code', provider: 'kimi', model: 'kimi-for-coding', active: true }, { name: 'zai', provider: 'z-ai', model: 'glm-5.2', active: false }]
    bridge.respondWith(m => m === 'provider_list' ? { ok: true, profiles } : defaultResp(m, {}))
    await store.loadProviders(); await tick(); store.deleteProvider('kimi-code'); expect(hasCall(bridge, 'provider_delete')).toBe(false)
    store.deleteProvider('zai'); await tick(); expect(callsOf(bridge, 'provider_delete')[0]?.params).toEqual({ name: 'zai' })
  })

  test('the daemon slash catalog folds into palette commands', async () => {
    bridge.respondWith(m => m === 'commands.catalog' ? { ok: true, pairs: [['/status', 'runtime status'], ['/undo', 'revert the last turn'], ['/bogus', '']] } : defaultResp(m, {}))
    store.loadCommands(); await tick()
    expect(snap().commands.map(c => c.name)).toEqual(['status', 'undo', 'bogus']); expect(snap().commands[0]?.description).toBe('runtime status')
  })

  test('a fast retry completion supersedes its optimistic acknowledgement', async () => {
    bridge.push('subagent_event', { agent_id: 'retry-child', title: 'Retry review', event: { type: 'turn_begin', payload: {} } })
    const completedAt = new Date().toISOString()
    bridge.respondWith(m => m === 'subagent.retry' ? { ok: true } : { session: { subagent_snapshots: [{ id: 'retry-child', title: 'Retry review', status: 'completed', summary: 'Finished before acknowledgement', updated_at: completedAt }] } })
    await store.controlAgent('retry-child', 'retry', 'Review again'); await tick()
    const child = snap().fleet.find(r => r.id === 'retry-child')
    expect(child?.status).toBe('completed'); expect(child?.agentDetails?.summary).toBe('Finished before acknowledgement')
    expect(callsOf(bridge, 'subagent.retry')[0]?.params.message).toBe('Review again')
  })

  test('nested agent events stay out of the main transcript and controls expose runtime rejection', async () => {
    const before = snap().blocks
    bridge.push('subagent_event', { agent_id: 'live-child', title: 'Live review', event: { type: 'turn_begin', payload: {} } })
    bridge.push('subagent_event', { agent_id: 'live-child', event: { type: 'tool_call', payload: { id: 'child-call', name: 'read_file', arguments: 'src/test.ts' } } })
    bridge.push('subagent_event', { agent_id: 'foreign-child', session_id: 'another-session', event: { type: 'turn_begin', payload: {} } })
    expect(snap().fleet.map(r => r.id)).toContain('live-child'); expect(snap().fleet.map(r => r.id)).not.toContain('foreign-child')
    expect(snap().fleet.find(r => r.id === 'live-child')?.agentDetails?.toolCalls?.[0]?.arg).toBe('src/test.ts')
    expect(snap().blocks.filter(b => b.kind === 'tools')).toEqual(before.filter(b => b.kind === 'tools'))
    bridge.respondWith(m => m === 'subagent.interrupt' ? { found: false } : { ok: false, error: 'Retry denied' })
    await expect(store.controlAgent('live-child', 'stop')).rejects.toThrow('did not confirm')
    await expect(store.controlAgent('live-child', 'retry')).rejects.toThrow('Retry denied')
    expect(snap().fleet.find(r => r.id === 'live-child')?.status).toBe('running')
  })

  test('agent tool calls mid-turn refresh the fleet rail from subagent snapshots', async () => {
    let spawned = false
    const snapshots = [
      { id: 'sub-one', title: 'Analyze libs/eyvan', agent_id: 'reviewer', provider_profile: 'work', reasoning_effort: 'high', status: 'working', summary: 'Reviewing cancellation handling', model: 'test-model', tool_count: 12, input_tokens: 4500, files_read: ['src/recovery.ts', 42], files_written: [], error: '' },
      { id: 'sub-two', title: 'Analyze the OCI release pipeline', status: 'working' },
    ]
    bridge.respondWith(m => m === 'session.status' ? { ok: true, session: { id: 'aa19f402', ...(spawned ? { subagent_snapshots: snapshots } : {}) } } : defaultResp(m, {}))
    bridge.push('turn_begin', { user_input: 'read and analyze the changes' }); await tick(); expect(snap().fleet).toHaveLength(0)
    spawned = true; bridge.push('tool_call', { id: 't1', tool_call_id: 't1', name: 'AgentTool', arguments: '{"title":"Analyze libs/eyvan","prompt":"analyze"}' }); await tick()
    const fleet = snap().fleet
    expect(fleet.map(r => r.title)).toEqual(['Analyze libs/eyvan', 'Analyze the OCI release pipeline'])
    expect(fleet.every(r => r.kind === 'subagent' && r.status === 'working')).toBe(true)
    expect(fleet[0]?.agentDetails).toMatchObject({ summary: 'Reviewing cancellation handling', model: 'test-model', toolCount: 12, inputTokens: 4500, filesRead: ['src/recovery.ts'] })
    expect(fleet[0]?.agentDetails).toMatchObject({ baseAgent: 'reviewer', providerProfile: 'work', reasoningEffort: 'high' })
    const card = snap().blocks.find(b => b.kind === 'agents')
    expect(card?.kind === 'agents' ? card.members.find(m => m.key === 't1:0')?.runtimeId : undefined).toBe('sub-one')
    const statusCalls = callsOf(bridge, 'session.status').length
    bridge.push('tool_call', { id: 't2', tool_call_id: 't2', name: 'bash', arguments: '{"command":"ls"}' }); await tick(); expect(callsOf(bridge, 'session.status').length).toBe(statusCalls)
    spawned = false; bridge.push('tool_result', { tool_call_id: 't1', name: 'AgentTool', result: 'done', permitted: true }); await tick(); expect(snap().fleet).toHaveLength(0)
    bridge.push('tool_result', { tool_call_id: 't2', name: 'bash', result: '', permitted: true }); bridge.push('turn_end', {}); expect(snap().turnActive).toBe(false)
  })

  test('a failed spawn and its same-titled retry show one working agent, not two', () => {
    bridge.push('turn_begin', { user_input: 'verify the review' })
    const args = JSON.stringify({ title: 'Opus verification of review findings', model: 'claude-code/opus', prompt: 'verify' })
    bridge.push('tool_call', { id: 'a', tool_call_id: 'a', name: 'AgentTool', arguments: args })
    bridge.push('tool_result', { tool_call_id: 'a', name: 'AgentTool', result: 'Tool execution failed: Function AgentTool: Model is not configured or discovered for agent provider zai: claude-code/opus', permitted: true })
    bridge.push('tool_call', { id: 'b', tool_call_id: 'b', name: 'AgentTool', arguments: args })
    bridge.push('subagent_event', { agent_id: 'subagent_eec009db7594', title: 'Opus verification of review findings', event: { type: 'turn_begin', payload: { status: 'running' } } })
    const card = store.getSnapshot().blocks.find(b => b.kind === 'agents')
    expect((card?.kind === 'agents' ? card.members : []).map(m => [m.key, m.status, m.runtimeId])).toEqual([['a:0', 'failed', undefined], ['b:0', 'working', 'subagent_eec009db7594']])
  })

  test('agent receipts reconcile renamed children and survive a lagging snapshot', async () => {
    bridge.respondWith(m => m === 'initialize' ? INIT : m === 'session.status' ? { session: { subagent_snapshots: [{ id: 'old-failure', title: 'Earlier attempt', status: 'failed' }] } } : { ok: true })
    bridge.push('turn_begin', { user_input: 'Review three files' })
    bridge.push('tool_call', { id: 'batch', name: 'SpawnAgents', arguments: { agents: [{ title: 'First requested title' }, { title: 'Second requested title' }, { title: 'Third requested title' }] } })
    bridge.push('tool_result', { tool_call_id: 'batch', name: 'SpawnAgents', return_value: JSON.stringify([0, 1, 2].map(i => ({ id: 'child-' + i, title: 'Runtime title ' + i, status: 'running' }))) })
    await tick()
    expect(store.getSnapshot().fleet.filter(r => r.status === 'running').map(r => r.id)).toEqual(['child-0', 'child-1', 'child-2'])
    const card = store.getSnapshot().blocks.find(r => r.kind === 'agents')
    expect(card?.kind === 'agents' ? card.members.map(r => r.runtimeId) : []).toEqual(['child-0', 'child-1', 'child-2'])
    bridge.push('tool_result', { tool_call_id: 'wait', name: 'AwaitAgents', result: { agents: [{ id: 'child-0', title: 'Renamed again', status: 'completed' }] } })
    await tick()
    expect(store.getSnapshot().fleet.find(r => r.id === 'child-0')?.status).toBe('completed')
    bridge.push('turn_end', {})
  })

  test.each([
    { error: 'provider unavailable', permitted: true },
    { return_value: 'Tool execution failed: Agent provider profile unavailable: zai', permitted: true },
    { return_value: 'Denied by permission', permitted: false },
  ])('a rejected spawn batch closes its pending agents without a manifest: %j', async failure => {
    bridge.respondWith(m => m === 'session.status' ? { ok: true, session: { id: 'aa19f402' } } : defaultResp(m, {}))
    bridge.push('turn_begin', { user_input: 'map the repo' })
    bridge.push('tool_call', { id: 't1', tool_call_id: 't1', name: 'SpawnAgents', arguments: JSON.stringify({ agents: [{ title: 'Map entry points', model: 'glm-5.3-flash', provider_profile: 'zai' }, { title: 'Map hot paths' }] }) })
    await tick()
    const card = store.getSnapshot().blocks.find(b => b.kind === 'agents')
    expect(card && card.kind === 'agents' ? card.members.map(m => `${m.title}:${m.status}`) : []).toEqual(['Map entry points:working', 'Map hot paths:working'])
    expect(store.getSnapshot().fleet).toHaveLength(0)
    bridge.push('tool_result', { tool_call_id: 't1', name: 'SpawnAgents', ...failure }); await tick()
    const failed = store.getSnapshot().blocks.find(b => b.kind === 'agents')
    expect(failed && failed.kind === 'agents' ? failed.members.every(m => m.status === 'failed') : false).toBe(true)
    expect(failed && failed.kind === 'agents' ? failed.members[0] : {}).toMatchObject({ model: 'glm-5.3-flash', providerProfile: 'zai', error: expect.any(String) })
    bridge.push('turn_end', {}); bridge.push('turn_begin', { user_input: 'Keep reviewing' })
    expect(store.getSnapshot().blocks.find(b => b.kind === 'agents')).toMatchObject({ members: [{ status: 'failed' }, { status: 'failed' }] })
    bridge.push('turn_end', {})
  })

  test('a partial spawn failure preserves a child with a confirmed runtime identity', () => {
    bridge.push('turn_begin', { user_input: 'Run two reviews' })
    bridge.push('tool_call', { id: 'partial-batch', name: 'SpawnAgents', arguments: { agents: [{ title: 'Started review' }, { title: 'Rejected review' }] } })
    bridge.push('tool_result', { tool_call_id: 'partial-batch', name: 'SpawnAgents', return_value: { agents: [{ id: 'confirmed-child', status: 'running', title: 'Started review' }] }, error: 'Second request rejected' })
    expect(store.getSnapshot().blocks.find(b => b.kind === 'agents')).toMatchObject({ members: [{ runtimeId: 'confirmed-child', status: 'working' }, { status: 'failed', error: 'Second request rejected' }] })
    bridge.push('turn_end', {})
  })

  test('background turn events drive the jobs chip and never touch the fold', async () => {
    bridge.respondWith(m => m === 'session.status' ? { ok: true, session: { id: 'aa19f402' } } : defaultResp(m, {}))
    await tick()
    bridge.push('turn_begin', { session_id: 'bg-77', user_input: 'summarize the week' }); await tick()
    expect(store.getSnapshot().backgroundJobs).toEqual([{ id: 'bg-77', title: 'summarize the week', status: 'working' }])
    bridge.push('text_part', { session_id: 'bg-77', text: 'bg output' })
    expect(store.getSnapshot().turnActive).toBe(false)
    expect(store.getSnapshot().blocks.filter(b => b.kind === 'agent')).toHaveLength(0)
    bridge.push('turn_end', { session_id: 'bg-77' }); await tick()
    expect(store.getSnapshot().backgroundJobs).toHaveLength(0)
  })
})

test('native reconnect startup replays the resumed transcript and binds its key', () => withBoot(({ bridge, store: r }) => {
  expect(callsOf(bridge, 'initialize')[0]?.params.resume_session_id).toBe('remote-resume')
  expect(r.getSnapshot().sessionKey).toBe('remote-resume'); expect(r.getSnapshot().turnActive).toBe(true)
  bridge.push('turn_end', {}); expect(JSON.stringify(r.getSnapshot().blocks)).toContain('Keep the important work')
}, m => m === 'initialize' ? { ...INIT, session_id: 'remote-resume', session: { id: 'remote-resume', key: 'remote-resume', title: 'Recovered', active_turn_id: 'still-running', messages: [{ role: 'user', content: 'Keep the important work' }] } } : { ok: true }, { getResumeSession: async () => 'remote-resume' }))

test('desktop selection resumes per workspace after reload and explicit navigation takes precedence', async () => {
  const original = Object.getOwnPropertyDescriptor(globalThis, 'localStorage'), values = new Map<string, string>()
  Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: { getItem: (k: string) => values.get(k) ?? null, setItem: (k: string, v: string) => values.set(k, v) } })
  try {
    await withBoot(async ({ bridge, store: first }) => {
      await first.openSession('chosen-task'); bridge.resetCalls(); new Store().start(bridge); await tick()
      expect(callsOf(bridge, 'initialize')[0]?.params.resume_session_id).toBe('chosen-task')
      bridge.resetCalls(); Object.assign(bridge, { getResumeSession: async () => 'explicit-task' }); new Store().start(bridge); await tick()
      expect(callsOf(bridge, 'initialize')[0]?.params.resume_session_id).toBe('explicit-task')
    }, (m, p) => m === 'initialize' ? { ...INIT, session_id: p.resume_session_id || 'fresh', session: { id: p.resume_session_id || 'fresh', key: p.resume_session_id || 'fresh', cwd: '/repo', title: 'Selected task' } } : { ok: true }, { getWorkspace: async () => '/repo' })
  } finally { if (original) Object.defineProperty(globalThis, 'localStorage', original); else delete (globalThis as { localStorage?: unknown }).localStorage }
})

test('opening a second workspace window preserves the current session and surfaces host failure', async () => {
  const paths: Array<string | undefined> = []; let fail = true
  await withBoot(async ({ store: cur }) => {
    const key = cur.getSnapshot().sessionKey
    await cur.openWorkspaceWindow('/second'); expect(cur.getSnapshot().workspaceError).toBe('Window unavailable'); expect(cur.getSnapshot().sessionKey).toBe(key)
    fail = false; await cur.openWorkspaceWindow('/second')
    expect(paths).toEqual(['/second', '/second']); expect(cur.getSnapshot().workspaceError).toBeNull(); expect(cur.getSnapshot().workspaceBusy).toBe(false); expect(cur.getSnapshot().sessionKey).toBe(key)
  }, m => m === 'initialize' ? INIT : { ok: true }, { openWorkspaceWindow: async (p?: string) => { paths.push(p); if (fail) throw new Error('Window unavailable') } })
})

test('todos restore, update from confirmed tool results, and remain isolated from failed or background writes', () => withBoot(async ({ bridge, store: cur }) => {
  expect(cur.getSnapshot().todos?.[0]?.content).toBe('Saved task')
  const res = { name: 'TodoWriteTool', permitted: true, display_blocks: [{ type: 'todo', items: [{ id: 'one', content: 'Saved task', status: 'in_progress' }] }] }
  bridge.push('tool_result', { ...res, session_id: 'foreign' }); expect(cur.getSnapshot().todos?.[0]?.status).toBe('pending')
  bridge.push('tool_result', { ...res, error: 'Denied' }); expect(cur.getSnapshot().todos?.[0]?.status).toBe('pending')
  bridge.push('tool_result', res); expect(cur.getSnapshot().todos?.[0]?.status).toBe('in_progress')
  bridge.push('tool_result', { name: 'TodoWriteTool', permitted: true, return_value: '1. [x] Saved task' }); expect(cur.getSnapshot().todos?.[0]?.status).toBe('completed')
  bridge.push('tool_result', { name: 'TodoWriteTool', permitted: true, display_blocks: [{ type: 'todo', items: [] }] }); expect(cur.getSnapshot().todos).toEqual([])
  bridge.respondWith(m => m === 'initialize' ? { ...INIT, session_id: 'different', session: { id: 'different' } } : { ok: true })
  await cur.openSession('different'); expect(cur.getSnapshot().todos).toBeNull()
}, m => m === 'initialize' ? { ...INIT, session: { ...INIT.session, todos: [{ id: 'one', content: 'Saved task', status: 'pending' }] } } : { ok: true }))

test('stale cross-workspace startup selection opens a fresh local session without resuming foreign history', () => withBoot(({ bridge, store: cur }) => {
  const calls = callsOf(bridge, 'initialize')
  expect(calls).toHaveLength(2); expect(calls[0]?.params.resume_session_id).toBe('foreign-session'); expect(calls[1]?.params.resume_session_id).toBeUndefined()
  expect(calls[1]?.params.session_key).not.toBe(calls[0]?.params.session_key)
  expect(cur.getSnapshot().connection).toBe('online'); expect(cur.getSnapshot().cwd).toBe('/repo')
  expect(JSON.stringify(cur.getSnapshot().blocks)).toContain('original conversation is unchanged')
}, (m, p) => { if (m !== 'initialize') return { ok: true }; if (p.resume_session_id) throw new Error('rpc -32000: Validation error for session_id: belongs to a main session from a different project'); return INIT }, { getWorkspace: async () => '/repo', getResumeSession: async () => 'foreign-session' }))

test('startup authentication rejection stays actionable and is not automatically retried or replaced', () => withBoot(async ({ bridge, store: cur }) => {
  await (cur as unknown as { beat(): Promise<void> }).beat()
  expect(callsOf(bridge, 'initialize')).toHaveLength(1); expect(cur.getSnapshot().cwd).toBe('/repo'); expect(cur.getSnapshot().error).toContain('Authentication failed')
}, m => { if (m === 'initialize') throw new Error('Authentication failed: configure credentials'); return { ok: true } }, { getWorkspace: async () => '/repo', getResumeSession: async () => 'saved-session' }))

test('desktop opens only the tail, retries older pages, and ignores pages from a previous session', async () => {
  const action = (i: number) => ({ id: String(i), messages: [{ role: 'user', content: `History ${i}` }], executions: [], thinking: [] })
  const tail = { actions: Array.from({ length: 100 }, (_, i) => action(i + 100)), has_more: true, before: 'page-100' }
  let rejectPage = true, release: ((v: Record<string, unknown>) => void) | undefined
  await withBoot(async ({ bridge, store: cur }) => {
    expect(callsOf(bridge, 'initialize')[0]?.params.history_limit).toBe(100); expect(cur.getSnapshot().blocks).toHaveLength(100); expect(JSON.stringify(cur.getSnapshot().blocks)).not.toContain('History 99"')
    await cur.loadOlderHistory(); expect(cur.getSnapshot().historyError).toBe('Temporary read failure'); expect(cur.getSnapshot().historyMore).toBe(true)
    rejectPage = false; const pending = cur.loadOlderHistory(); await cur.loadOlderHistory(); expect(callsOf(bridge, 'session.history')).toHaveLength(2)
    release!({ ok: true, history: { actions: Array.from({ length: 100 }, (_, i) => action(i)), has_more: false, before: null } }); await pending
    expect(cur.getSnapshot().blocks).toHaveLength(200); expect(cur.getSnapshot().historyMore).toBe(false)
    await cur.openSession('next'); const stale = cur.loadOlderHistory(); await cur.openSession('third')
    release!({ ok: true, history: { actions: [action(0)], has_more: false, before: null } }); await stale
    expect(cur.getSnapshot().blocks).toHaveLength(100); expect(cur.getSnapshot().historyMore).toBe(true)
  }, m => m === 'initialize' ? { ...INIT, session: { ...INIT.session, history: tail } } : m === 'session.history' ? (rejectPage ? (() => { throw Error('Temporary read failure') })() : new Promise(r => { release = r })) : { ok: true })
})

test('opening another project during a turn preserves the running session and opens the exact selected session', async () => {
  const opened: unknown[][] = []; let reject = false
  await withBoot(async ({ bridge, store: cur }) => {
    bridge.push('turn_begin', { turn_id: 'active-turn', text: 'Keep working' }); bridge.push('text_part', { text: 'Live response' })
    const before = cur.getSnapshot(), calls = bridge.calls.length
    await cur.openSession('other-project-session')
    expect(opened).toEqual([['/another-project', 'other-project-session']]); expect(cur.getSnapshot().currentId).toBe(before.currentId)
    expect(cur.getSnapshot().sessionKey).toBe(before.sessionKey); expect(cur.getSnapshot().blocks).toEqual(before.blocks); expect(cur.getSnapshot().turnActive).toBe(true)
    expect(bridge.calls.slice(calls).some(c => c.method === 'initialize' || c.method === 'turn.cancel')).toBe(false)
    reject = true; await cur.openSession('other-project-session'); expect(cur.getSnapshot().error).toBe('Window unavailable'); expect(cur.getSnapshot().turnActive).toBe(true)
    bridge.push('text_part', { text: ' continues' }); expect(JSON.stringify(cur.getSnapshot().blocks)).toContain('Live response continues')
  }, m => m === 'initialize' ? INIT : m === 'session.list' ? { ok: true, sessions: [{ id: 'other-project-session', title: 'Other', cwd: '/another-project', message_count: 2 }] } : { ok: true, sessions: [] }, { openWorkspaceWindow: async (...a: unknown[]) => { if (reject) throw Error('Window unavailable'); opened.push(a) } })
})

test('online sidebar refresh reflects work started and completed in another workspace', async () => {
  let status = 'idle'; jest.useFakeTimers()
  const bridge = new FakeDesktopBridge(m => m === 'initialize' ? INIT : m === 'session.active_list' ? { sessions: [{ id: 'other', cwd: '/other', title: 'Other task', status, turn_count: 1 }] } : { sessions: [] })
  const restore = withDesktopWindow(bridge)
  try {
    const cur = new Store(); cur.start(bridge); await tick(); expect(cur.getSnapshot().live.find(r => r.id === 'other')?.status).toBe('idle')
    status = 'working'; jest.advanceTimersByTime(5100); await tick(); expect(cur.getSnapshot().live.find(r => r.id === 'other')?.status).toBe('working')
    status = 'idle'; jest.advanceTimersByTime(5100); await tick(); expect(cur.getSnapshot().live.find(r => r.id === 'other')?.status).toBe('idle')
  } finally { jest.useRealTimers(); restore() }
})

describe('independent endpoint navigation', () => {
  test('failed remote activation preserves the current session and displays the error', async () => {
    const selected: unknown[][] = []
    await withBoot(async ({ bridge, store }) => {
      const id = store.getSnapshot().currentId; await store.activateContext(12, 'remote-task')
      expect(selected).toEqual([[12, 'remote-task']]); expect(store.getSnapshot().currentId).toBe(id); expect(store.getSnapshot().connection).toBe('online')
      expect(store.getSnapshot().error).toContain('SSH unavailable'); expect(callsOf(bridge, 'initialize')).toHaveLength(1); expect(hasCall(bridge, 'turn.cancel')).toBe(false)
    }, okInit, { activateContext: async (...a: unknown[]) => { selected.push(a); throw new Error('SSH unavailable') } })
  })

  test('an unconnected SSH view retains local navigation and endpoint-specific storage', async () => {
    const contexts = [{ id: 1, label: 'This Mac', workspace: '/repo', remote: false, sessions: [{ id: 'local', cwd: '/repo', title: 'Local task', status: 'working' }] }]
    await withBoot(({ bridge, store }) => {
      expect(store.getSnapshot().contexts).toEqual(contexts); expect(store.getSnapshot().storageScope).toBe('ssh:worker:'); expect(store.getSnapshot().noWorkspace).toBe(true); expect(bridge.calls).toHaveLength(0)
    }, () => ({}), { getWorkspace: async () => null, getContextScope: async () => 'ssh:worker', getContexts: async () => contexts })
  })
})

describe('transport restoration', () => {
  test('leased reconnect preserves streamed text and restores missed deltas and unanswered prompts', () => withBoot(async ({ bridge, store }) => {
    bridge.push('turn_begin', { text: 'Keep my task', turn_id: 'running' }); bridge.push('text_part', { text: 'Before disconnect. ' })
    bridge.respondWith(m => m === 'initialize' ? { ...INIT, connection_lease_supported: true, session: { ...INIT.session, active_turn_id: 'running' }, reconnect_events: [{ method: 'event', params: { type: 'text_part', payload: { text: 'During disconnect.' } } }], pending_interactions: [{ type: 'approval_request', payload: { id: 'recovered-permission', tool_name: 'Exec', arguments: {} } }] } : { ok: true, sessions: [] })
    bridge.push('desktop_connection', { online: false }); await store.retryConnection()
    expect(JSON.stringify(store.getSnapshot().blocks)).toContain('Keep my task')
    expect(store.getSnapshot().blocks.some(b => b.kind === 'agent' && b.text === 'Before disconnect. During disconnect.')).toBe(true)
    expect(store.getSnapshot().approval).not.toBeNull(); expect(store.getSnapshot().turnActive).toBe(true); bridge.push('turn_end', {})
  }, m => m === 'initialize' ? { ...INIT, connection_lease_supported: true } : { ok: true, sessions: [] }))

  test('socket recovery resumes the same session once despite repeated Retry clicks', () => withBoot(async ({ bridge, store }) => {
    let complete!: (r: Record<string, unknown>) => void
    bridge.respondWith(m => m === 'initialize' ? new Promise(r => { complete = r }) : { ok: true, sessions: [] })
    bridge.push('desktop_connection', { online: false }); expect(store.getSnapshot().connection).toBe('offline')
    bridge.push('desktop_connection', { online: true }); store.retryConnection(); store.retryConnection()
    expect(callsOf(bridge, 'initialize')).toHaveLength(2); expect(callsOf(bridge, 'initialize').at(-1)?.params.resume_session_id).toBe(INIT.session_id)
    complete({ ...INIT, session: { ...INIT.session, active_turn_id: 'still-running' } }); await tick()
    expect(store.getSnapshot().currentId).toBe(INIT.session_id); expect(store.getSnapshot().connection).toBe('online'); expect(store.getSnapshot().turnActive).toBe(true)
    bridge.push('text_part', { session_id: INIT.session_id, text: 'After reconnect' })
    expect(store.getSnapshot().blocks.some(b => b.kind === 'agent' && b.text === 'After reconnect')).toBe(true); bridge.push('turn_end', {})
  }))
})

test('opening a Supervisor task restores only that session’s pending approval and question', () => withBoot(async ({ bridge, store }) => {
  const session_id = 'supervised-task'
  bridge.respondWith(m => m === 'initialize' ? { ...INIT, session_id, session: { ...INIT.session, id: session_id, key: session_id, active_turn_id: 'running' },
    pending_interactions: [
      { type: 'approval_request', payload: { session_id, id: 'plan', tool_name: 'ExitPlanModeTool' } },
      { type: 'question_request', payload: { session_id, id: 'ask', questions: [{ question: 'Continue?' }] } },
      { type: 'approval_request', payload: { session_id: 'elsewhere', id: 'other', tool_name: 'Exec' } },
    ],
  } : { ok: true, sessions: [] })
  await store.openSession(session_id)
  expect(store.getSnapshot().currentId).toBe(session_id)
  expect(store.getSnapshot().approval?.id).toBe('plan')
  expect(store.getSnapshot().waitingInteractions).toHaveLength(1)
  bridge.push('approval_response', { request_id: 'plan' })
  expect(store.getSnapshot().question?.requestId).toBe('ask')
  bridge.push('turn_end', {})
}))

test('reconnect keeps a previously visible pending plan', () => withBoot(async ({ bridge, store }) => {
  const plan = { id: 'plan', tool_name: 'ExitPlanModeTool' }
  bridge.push('turn_begin', { text: 'Plan', turn_id: 'active' })
  bridge.push('approval_request', plan)
  bridge.respondWith(m => m === 'initialize' ? { ...INIT, session: { ...INIT.session, active_turn_id: 'active' },
    pending_interactions: [{ type: 'approval_request', payload: plan }] } : { ok: true, sessions: [] })
  bridge.push('desktop_connection', { online: false })
  await store.retryConnection()
  expect(store.getSnapshot().approval?.id).toBe('plan')
  bridge.push('turn_end', {})
}))

test('legacy reconnect does not append a second copy of assistant text split across tool calls', () => {
  const builder = new BlockBuilder()
  const tool = { id: 'ask', name: 'AskUserQuestionTool', arguments: JSON.stringify({ question: 'Proceed?' }) }
  builder.pushUser('Make a preview')
  builder.push('text_part', { text: 'Preparing.' })
  builder.push('tool_call', { id: 'read', name: 'ReadFile', arguments: '{}' })
  builder.push('tool_result', { tool_call_id: 'read', return_value: 'file' })
  builder.push('text_part', { text: 'Ready.' })
  builder.push('tool_call', tool)
  builder.finalize()
  applyInflightTurn(builder, { user: 'Make a preview', tools: [tool], assistant: 'Preparing.Ready.' })
  const messages = () => builder.snapshot(true).flatMap(b => b.kind === 'agent' ? [b.text] : [])
  expect(messages()).toEqual(['Preparing.', 'Ready.'])
  applyInflightTurn(builder, { user: 'Make a preview', tools: [tool], assistant: 'A new message.' })
  expect(messages()).toEqual(['Preparing.', 'Ready.', 'A new message.'])
})

describe('legacy flattened reconnect', () => {
  const link = '[Open the Immortals UI](sidecar://immortals/board/?auto_open=false)'
  const tool = { id: 'shared', name: 'ReadFile', ok: true }
  const history = (before: string | null, after: string) => {
    const builder = new BlockBuilder()
    if (before !== null) {
      builder.pushUser('Build it')
      builder.push('text_part', { text: before })
    }
    builder.push('tool_call', tool)
    builder.push('tool_result', { tool_call_id: tool.id, return_value: 'file' })
    builder.push('text_part', { text: after })
    builder.finalize()
    return builder
  }
  const text = (b: BlockBuilder) => b.snapshot(true).flatMap(block => block.kind === 'agent' || block.kind === 'user' ? [block.text] : [])
  const replay = (b: BlockBuilder, assistant: string) => applyInflightTurn(b, { user: 'Build it', assistant, tools: [tool] })

  test('only adds the uncommitted suffix, including indentation, once across repeated snapshots', () => {
    const b = history(link, 'The signed package.')
    const partial = link + 'The signed package.\n\n    next  step'
    replay(b, partial); replay(b, partial); replay(b, partial + ' now')
    expect(text(b)).toEqual(['Build it', link, 'The signed package.', '\n\n    next  step now'])
  })

  test('only tolerates whitespace differences at message edges', () => {
    const b = history('  Started.\n', 'Done  now. ')
    replay(b, 'Started.\n\nDone  now.')
    expect(text(b)).toEqual(['Build it', '  Started.\n', 'Done  now. '])
    replay(b, 'Started.Done now. More.')
    expect(text(b).at(-1)).toBe('Started.Done now. More.')
  })

  test('paged history anchored by a real call ID omits earlier prompt and text, retaining new output', () => {
    const b = history(null, link)
    const earlier = 'Earlier out of page.' + link
    expect(replay(b, earlier)).toEqual({ user: 'Build it' })
    expect(text(b)).toEqual([link])
    replay(b, earlier + 'Desktop reopened.'); replay(b, earlier + 'Desktop reopened.')
    expect(text(b)).toEqual([link, 'Desktop reopened.'])
  })

  test('a page can start before the first shared call, including an otherwise repeated board link', () => {
    const b = new BlockBuilder()
    b.push('text_part', { text: link })
    b.push('tool_call', tool)
    b.push('tool_result', { tool_call_id: tool.id, return_value: 'file' })
    b.push('text_part', { text: 'Signed.' }); b.finalize()
    const assistant = link + 'Earlier.' + link + 'Signed.Desktop.'
    replay(b, assistant); replay(b, assistant)
    expect(text(b)).toEqual([link, 'Signed.', 'Desktop.'])
  })

  test('truncated, mid-word and synthetic-ID matches do not establish an offset', () => {
    for (const assistant of ['Meanwhile…\n… [truncated 40 KB in history preview] …\nKnown.Result.', 'Unknown.Result.']) {
      const b = history(null, assistant.startsWith('Meanwhile') ? 'Known.' : 'known.')
      replay(b, assistant)
      expect(text(b).at(-1)).toBe(assistant)
    }
    const b = new BlockBuilder()
    b.push('tool_call', { ...tool, id: 'inflight-0' }); b.push('text_part', { text: link }); b.finalize()
    applyInflightTurn(b, { user: 'New task', assistant: link + 'Next.', tools: [{ name: 'ReadFile' }] })
    expect(text(b).slice(-2)).toEqual(['New task', link + 'Next.'])
  })

  test('ambiguous page fragments and unrelated turns are not used to discard output', () => {
    const b = history(null, 'Repeated.')
    const ambiguous = 'First.Repeated.Second.Repeated.Third.'
    replay(b, ambiguous)
    expect(text(b).at(-1)).toBe(ambiguous)
    const unrelated = history(link, 'Ready.')
    applyInflightTurn(unrelated, { user: 'Another task', assistant: link + 'Ready.More.', tools: [{ ...tool, id: 'new' }] })
    expect(text(unrelated).slice(-2)).toEqual(['Another task', link + 'Ready.More.'])
  })
})

for (const source of ['tools', 'messages', 'compact']) test(`live calls recover from finalized history without duplicating tools or erasing an actual failure (${source})`, () => {
  const builder = new BlockBuilder()
  const tools = ['plan', 'failed'].map(id => ({ id, name: 'ExitPlanModeTool', arguments: '{}' }))
  for (const tool of tools) builder.push('tool_call', tool)
  builder.push('tool_result', { tool_call_id: 'failed', error: 'Denied' })
  builder.finalize()
  const items = () => builder.snapshot(true).flatMap(b => b.kind === 'tools' ? b.items.map(i => [i.id, i.state]) : [])
  expect(items()).toEqual([['plan', 'failed'], ['failed', 'failed']])
  const messages = [{ role: 'assistant', content: '', tool_calls: source === 'compact' ? [] : tools.map(({ id, ...fn }) => ({ id, type: 'function', function: fn })) }]
  applyInflightTurn(builder, source === 'messages' ? { messages } : source === 'compact' ? { messages, tools } : { tools })
  expect(items()).toEqual([['plan', 'working'], ['failed', 'failed']])
  builder.push('tool_result', { tool_call_id: 'plan', return_value: 'Approved' })
  expect(items()).toEqual([['plan', 'done'], ['failed', 'failed']])
})

describe('failed session navigation', () => {
  test('a refused session open keeps the existing transcript and selection', () => withBoot(async ({ bridge, store }) => {
    bridge.push('turn_begin', { text: 'Existing task' }); bridge.push('text_part', { text: 'Existing response' }); bridge.push('turn_end', {})
    const before = store.getSnapshot()
    bridge.respondWith(m => m === 'initialize' ? { ok: false, error: 'Requested agent preset is missing' } : { ok: true, sessions: [] })
    await store.openSession('rejected-session')
    expect(store.getSnapshot().currentId).toBe(before.currentId); expect(store.getSnapshot().sessionKey).toBe(before.sessionKey)
    expect(JSON.stringify(store.getSnapshot().blocks)).toContain('Existing response'); expect(store.getSnapshot().error).toBe('Requested agent preset is missing')
  }))

  test('a new chat commits its identity only after initialization succeeds', () => withBoot(async ({ bridge, store }) => {
    bridge.push('turn_begin', { text: 'Existing task' }); bridge.push('text_part', { text: 'Keep this response' }); bridge.push('turn_end', {})
    const before = store.getSnapshot(); let settle!: (v: Record<string, unknown>) => void
    bridge.respondWith(m => m === 'initialize' ? new Promise(r => { settle = r }) : { ok: true, sessions: [] })
    store.newChat(); expect(store.getSnapshot().currentId).toBe(before.currentId); expect(store.getSnapshot().connection).toBe('connecting'); expect(JSON.stringify(store.getSnapshot().blocks)).toContain('Keep this response')
    await store.retryConnection(); expect(callsOf(bridge, 'initialize')).toHaveLength(2)
    settle({ ok: false, error: 'New session refused' }); await tick()
    expect(store.getSnapshot().currentId).toBe(before.currentId); expect(store.getSnapshot().sessionKey).toBe(before.sessionKey); expect(store.getSnapshot().connection).toBe('online'); expect(store.getSnapshot().error).toBe('New session refused')
    store.newChat(); const key = String(callsOf(bridge, 'initialize').at(-1)!.params.session_key)
    settle({ ...INIT, session_id: 'new-session', session: { ...INIT.session, id: 'new-session', key, messages: [] } }); await tick()
    expect(store.getSnapshot().currentId).toBe('new-session'); expect(store.getSnapshot().sessionKey).toBe(key); expect(store.getSnapshot().blocks).toEqual([]); expect(store.getSnapshot().error).toBeNull()
  }))
})

describe('new task during a running turn', () => {
  test('opens a fresh task in its own window and leaves the running turn alone', async () => {
    const opened: Array<{ dir: string | undefined; resume: string | undefined; options: { fresh?: boolean } | undefined }> = []
    await withBoot(async ({ bridge, store }) => {
      bridge.push('turn_begin', { text: 'Long task' }); const before = store.getSnapshot(), inits = callsOf(bridge, 'initialize').length
      store.newChat(); await tick()
      expect(opened).toEqual([{ dir: before.cwd || undefined, resume: undefined, options: { fresh: true } }])
      expect(store.getSnapshot().currentId).toBe(before.currentId); expect(store.getSnapshot().turnActive).toBe(true); expect(callsOf(bridge, 'initialize')).toHaveLength(inits); expect(store.getSnapshot().workspaceError ?? null).toBeNull()
    }, okInit, { openWorkspaceWindow: async (dir?: string, resume?: string, options?: { fresh?: boolean }) => { opened.push({ dir, resume, options }) } })
  })

  test('Creator mode mid-turn opens a fresh Creator view instead of doing nothing', async () => {
    const opened: Array<{ dir: string | undefined; resume: string | undefined; options: Record<string, unknown> | undefined }> = []
    await withBoot(async ({ bridge, store }) => {
      bridge.push('turn_begin', { text: 'Long task' }); const before = store.getSnapshot(), inits = callsOf(bridge, 'initialize').length
      store.startCreatorMode(); await tick()
      expect(opened).toEqual([{ dir: before.cwd || undefined, resume: undefined, options: { fresh: true, agentPreset: 'creator' } }])
      expect(store.getSnapshot().turnActive).toBe(true); expect(callsOf(bridge, 'initialize')).toHaveLength(inits)
    }, okInit, { openWorkspaceWindow: async (dir?: string, resume?: string, options?: Record<string, unknown>) => { opened.push({ dir, resume, options }) } })
  })

  test('a fresh view opened with a preset starts its session on that preset', () => withBoot(({ bridge }) => {
    expect(callsOf(bridge, 'initialize')[0]?.params).toMatchObject({ agent_id: 'creator' })
  }, okInit, { startsFresh: async () => true, freshPreset: async () => 'creator' }))
})

describe('interaction response ownership', () => {
  for (const kind of ['approval', 'question'] as const) for (const outcome of ['success', 'refusal', 'error'] as const) for (const navigate of [false, true]) {
    test(`${navigate ? 'session switch' : 'next request'}: late ${kind} ${outcome} does not replace the next request`, () => withBoot(async ({ bridge, store }) => {
      const req = (id: string) => bridge.push(kind === 'approval' ? 'approval_request' : 'question_request', kind === 'approval' ? { id, tool_call_id: id, tool_name: 'bash', action: 'bash', description: id } : { id, questions: [{ id: 'answer', question: id, options: ['yes', 'no'] }] })
      req('old'); const d = Promise.withResolvers<Record<string, unknown>>()
      bridge.respondWith(m => m === 'initialize' ? { ...INIT, session_id: 'different-session', session: { ...INIT.session, id: 'different-session', key: 'different-key' } } : m === 'permission_response' || m === 'question_response' ? d.promise : { ok: true, sessions: [] })
      if (kind === 'approval') store.approve('old', 'allow_once'); else store.answerQuestion('old', { answer: 'yes' })
      if (navigate) await store.openSession('different-session')
      else bridge.push(kind === 'approval' ? 'approval_response' : 'question_response', { id: 'old' })
      req(navigate ? 'old' : 'new'); const before = store.getSnapshot()
      if (outcome === 'error') d.reject(new Error('old transport failure')); else d.resolve(outcome === 'refusal' ? { ok: false, error: 'old request refused' } : { ok: true })
      await tick()
      expect(store.getSnapshot()[kind]).toEqual(before[kind]); expect(store.getSnapshot().error).toBe(before.error); expect(store.getSnapshot().blocks).toEqual(before.blocks)
    }))
  }
})

describe('rapid session navigation', () => {
  test('a rewind completed while another conversation opens is superseded and cannot restore its prompt', () => withBoot(async ({ bridge, store }) => {
    const rewind = Promise.withResolvers<Record<string, unknown>>(), opening = Promise.withResolvers<Record<string, unknown>>()
    bridge.respondWith((m, p) => m === 'session.rewind' ? rewind.promise : m === 'initialize' && p.resume_session_id === 'next' ? opening.promise : okInit(m))
    const rewinding = store.rewindToMessage({ text: 'Restore the old draft', inclusive: true }), navigating = store.openSession('next')
    await tick(); expect(store.getSnapshot().navigating).toBe('session')
    rewind.resolve({ ok: true, restored_prompt: 'Restore the old draft', session: { ...INIT.session, messages: [] } }); await tick()
    opening.resolve({ ...INIT, session_id: 'next', session: { ...INIT.session, id: 'next', key: 'next', messages: [] } }); await navigating
    const result = await rewinding
    expect(result.ok).toBe(false); expect('superseded' in result && result.superseded).toBe(true); expect(result.restoredPrompt).toBeUndefined(); expect(store.getSnapshot().currentId).toBe('next')
  }))

  for (const refused of [false, true]) test(`serializes daemon binding; final selection refused=${refused}`, () => withBoot(async ({ bridge, store }) => {
    const before = store.getSnapshot().currentId, pending: Array<{ id: string; resolve: (v: Record<string, unknown>) => void }> = []
    bridge.respondWith((m, p) => m === 'initialize' ? new Promise(r => pending.push({ id: String(p.resume_session_id), resolve: r })) : { ok: true, sessions: [] })
    const first = store.openSession('first'); await tick(); const second = store.openSession('second'); await tick()
    expect(pending.map(r => r.id)).toEqual(['first']); expect(store.getSnapshot().connection).toBe('connecting')
    pending[0]!.resolve({ ...INIT, session_id: 'first', session: { id: 'first', key: 'first' } }); await first; await tick()
    expect(store.getSnapshot().currentId).toBe(before); expect(pending.map(r => r.id)).toEqual(['first', 'second'])
    pending[1]!.resolve(refused ? { ok: false, error: 'Cannot open second' } : { ...INIT, session_id: 'second', session: { id: 'second', key: 'second' } })
    if (refused) { await tick(); expect(pending[2]?.id).toBe(before); pending[2]!.resolve(INIT) }
    await second
    expect(store.getSnapshot().currentId).toBe(refused ? before : 'second'); expect(store.getSnapshot().sessionKey).toBe(refused ? before : 'second'); expect(store.getSnapshot().connection).toBe('online')
  }))

  test('a superseded click that bound the connection is undone when the next click opens another workspace', async () => {
    const elsewhere = { id: 'elsewhere', title: 'Other project', cwd: '/other-project', message_count: 2 }, switches: unknown[][] = []
    await withBoot(async ({ bridge, store }) => {
      expect(store.getSnapshot().sessions.some(r => r.id === 'elsewhere')).toBe(true)
      const before = store.getSnapshot().currentId, pending: Array<{ id: string; resolve: (v: Record<string, unknown>) => void }> = []
      bridge.respondWith((m, p) => m === 'initialize' ? new Promise(r => pending.push({ id: String(p.resume_session_id), resolve: r })) : { ok: true, sessions: m === 'session.list' ? [elsewhere] : [] })
      const first = store.openSession('first'); await tick(); const second = store.openSession('elsewhere'); await tick()
      pending[0]!.resolve({ ...INIT, session_id: 'first', session: { id: 'first', key: 'first' } }); await first; await tick(12)
      expect(switches).toEqual([['/other-project', 'elsewhere']]); expect(pending.map(r => r.id)).toEqual(['first', before])
      pending[1]!.resolve(INIT); await second; expect(store.getSnapshot().currentId).toBe(before); expect(store.getSnapshot().connection).toBe('online')
    }, m => m === 'initialize' ? INIT : { ok: true, sessions: m === 'session.list' ? [elsewhere] : [] }, { useWorkspace: async (...a: unknown[]) => { switches.push(a) } })
  })
})

describe('session controls follow selection', () => {
  test('resume adopts the selected model, effort, permissions, plan and live state', () => withBoot(async ({ bridge, store }) => {
    bridge.respondWith(m => m === 'initialize' ? { ...INIT, session_id: 'selected', model: 'selected-model', reasoning_effort: 'high', permission_mode: 'ask', branch: 'selected-branch', context_limit: 100000, session: { id: 'selected', key: 'selected', cwd: '/repo', model: 'selected-model', plan_mode: true, active_turn_id: 'running' } } : { ok: true, sessions: [] })
    await store.openSession('selected')
    expect(store.getSnapshot()).toMatchObject({ currentId: 'selected', model: 'selected-model', reasoningEffort: 'high', permissionMode: 'ask', planMode: true, branch: 'selected-branch', contextMax: 100000, turnActive: true })
    bridge.push('turn_end', {})
  }))
})

describe('reasoning controls stay with their session', () => {
  for (const action of ['load', 'select'] as const) for (const outcome of ['success', 'refusal', 'error'] as const) {
    test(`${action} ${outcome} from the previous session cannot change the selected chat`, () => withBoot(async ({ bridge, store }) => {
      const d = Promise.withResolvers<Record<string, unknown>>()
      bridge.respondWith(m => m === 'initialize' ? { ...INIT, session_id: 'other', reasoning_effort: 'low', session: { id: 'other', key: 'other', cwd: '/repo' } } : m === (action === 'load' ? 'reasoning_levels' : 'slash') ? d.promise : { ok: true, sessions: [] })
      if (action === 'load') store.openReasoningPicker(); else store.pickReasoning('high')
      await store.openSession('other'); const before = store.getSnapshot()
      if (outcome === 'error') d.reject(new Error('Old request failed')); else d.resolve(outcome === 'refusal' ? { ok: false, error: 'Old request refused' } : { ok: true, current: 'high', reasoning_effort: 'high', levels: [{ effort: 'high' }] })
      await tick()
      expect(store.getSnapshot().reasoningEffort).toBe('low'); expect(store.getSnapshot().error).toBe(before.error); expect(store.getSnapshot().blocks).toEqual(before.blocks)
      expect(store.getSnapshot().reasoningPickerOpen).toBe(false); expect(store.getSnapshot().reasoningLoading).toBe(false)
    }))
  }
})

describe('session controls ignore responses from a previous selection', () => {
  for (const action of ['model', 'plan', 'permissions', 'context'] as const) for (const outcome of ['success', 'refusal', 'error'] as const) {
    test(`${action}: late ${outcome} stays out of the selected chat`, () => withBoot(async ({ bridge, store }) => {
      const d = Promise.withResolvers<Record<string, unknown>>(), rpc = action === 'context' ? 'context_breakdown' : action === 'plan' ? 'set_plan_mode' : 'slash'
      bridge.respondWith(m => m === 'initialize' ? { ...INIT, session_id: 'other', model: 'other-model', permission_mode: 'ask', session: { id: 'other', key: 'other', cwd: '/repo', plan_mode: false } } : m === rpc ? d.promise : { ok: true, sessions: [] })
      if (action === 'model') store.pickModel('old-model')
      if (action === 'plan') store.setPlanMode(true)
      if (action === 'permissions') store.setPermissionMode('auto')
      if (action === 'context') store.toggleContextMenu()
      await store.openSession('other'); const before = store.getSnapshot()
      if (outcome === 'error') d.reject(new Error('Old control failed')); else d.resolve(outcome === 'refusal' ? { ok: false, error: 'Old control refused' } : { ok: true, model: 'old-model', permission_mode: 'auto', total_tokens: 9999, context_limit: 10000 })
      await tick(); const after = store.getSnapshot()
      expect(after.model).toBe('other-model'); expect(after.planMode).toBe(false); expect(after.permissionMode).toBe('ask')
      expect(after.contextBreakdown).toBeNull(); expect(after.contextMenuOpen).toBe(false); expect(after.contextBreakdownLoading).toBe(false)
      expect(after.error).toBe(before.error); expect(after.blocks).toEqual(before.blocks)
    }))
  }
})

describe('permission control feedback', () => {
  for (const outcome of ['success', 'refusal', 'error'] as const) {
    test(`${outcome} reports the result without pretending the permission changed`, () => withBoot(async ({ bridge, store }) => {
      const d = Promise.withResolvers<Record<string, unknown>>()
      bridge.respondWith(m => m === 'slash' ? d.promise : { ok: true, sessions: [] })
      store.setPermissionMode('auto'); store.setPermissionMode('auto')
      expect(callsOf(bridge, 'slash')).toHaveLength(1); expect(store.getSnapshot().permissionUpdating).toBe(true); expect(store.getSnapshot().permissionMode).toBe('manual')
      if (outcome === 'error') d.reject(new Error('Policy service rejected the request')); else d.resolve(outcome === 'refusal' ? { ok: false, error: 'Policy service rejected the request' } : { ok: true, permission_mode: 'auto' })
      await tick()
      expect(store.getSnapshot().permissionUpdating).toBe(false); expect(store.getSnapshot().permissionMode).toBe(outcome === 'success' ? 'auto' : 'manual')
      expect(store.getSnapshot().permissionError).toBe(outcome === 'success' ? null : 'Policy service rejected the request')
    }, m => m === 'initialize' ? { ...INIT, permission_mode: 'manual' } : { ok: true, sessions: [] }))
  }
})

describe('provider switching feedback and navigation', () => {
  for (const navigate of [false, true]) for (const outcome of ['success', 'refusal', 'error'] as const) {
    test(`${outcome}, navigate=${navigate}: switch does not rebind the displayed chat`, async () => {
      const d = Promise.withResolvers<Record<string, unknown>>(), profiles = [{ name: 'next', provider: 'fixture', model: 'next-model', active: false }]
      await withBoot(async ({ bridge, store }) => {
        await store.loadProviders()
        bridge.respondWith(m => m === 'provider_select' ? d.promise : m === 'provider_list' ? { ok: true, profiles } : m === 'initialize' ? { ...INIT, session_id: 'other', model: 'other-model', session: { id: 'other', key: 'other', cwd: '/repo' } } : { ok: true, sessions: [] })
        store.selectProvider('next'); store.selectProvider('next'); expect(callsOf(bridge, 'provider_select')).toHaveLength(1); expect(store.getSnapshot().providerSwitching).toBe('next')
        if (navigate) await store.openSession('other')
        const inits = callsOf(bridge, 'initialize').length
        if (outcome === 'error') d.reject(new Error('Profile credentials rejected')); else d.resolve(outcome === 'refusal' ? { ok: false, error: 'Profile credentials rejected' } : { ok: true })
        await tick()
        expect(callsOf(bridge, 'initialize')).toHaveLength(inits); expect(store.getSnapshot().currentId).toBe(navigate ? 'other' : INIT.session_id)
        expect(store.getSnapshot().model).toBe(navigate ? 'other-model' : outcome === 'success' ? 'next-model' : INIT.model)
        expect(store.getSnapshot().providerSwitching).toBeNull(); expect(store.getSnapshot().providerSwitchError).toBe(outcome === 'success' ? null : 'Profile credentials rejected')
      }, m => m === 'initialize' ? INIT : m === 'provider_list' ? { ok: true, profiles } : { ok: true, sessions: [] })
    })
  }
})

describe('saving providers preserves chat identity', () => {
  for (const navigate of [false, true]) for (const apply of ['success', 'refusal', 'error'] as const) {
    test(`save then ${apply}, navigate=${navigate}`, () => withBoot(async ({ bridge, store }) => {
      const saved = Promise.withResolvers<Record<string, unknown>>(), originalKey = store.getSnapshot().sessionKey
      bridge.respondWith(m => m === 'provider_save' ? saved.promise : m === 'set_model' ? (apply === 'error' ? Promise.reject(new Error('Model apply failed')) : apply === 'refusal' ? { ok: false, error: 'Model apply failed' } : { ok: true, model: 'saved-model' }) : m === 'initialize' ? { ...INIT, session_id: 'other', model: 'other-model', session: { id: 'other', key: 'other', cwd: '/repo' } } : { ok: true, sessions: [] })
      const pending = store.saveProvider({ name: 'saved', model: 'saved-model', baseUrl: 'http://localhost:9999/v1' })
      if (navigate) await store.openSession('other')
      const inits = callsOf(bridge, 'initialize').length
      saved.resolve({ ok: true, profile: { model: 'saved-model' } }); const failure = await pending
      expect(callsOf(bridge, 'initialize')).toHaveLength(inits)
      expect(callsOf(bridge, 'set_model')[0]?.params).toEqual({ session_key: originalKey, model: 'saved-model', provider_profile: 'saved' })
      expect(failure).toBe(apply === 'success' ? null : 'Provider saved, but its model could not be applied to the original chat: Model apply failed')
      expect(store.getSnapshot().currentId).toBe(navigate ? 'other' : INIT.session_id)
      expect(store.getSnapshot().model).toBe(navigate ? 'other-model' : apply === 'success' ? 'saved-model' : INIT.model)
    }))
  }
})

test('agents that outlive a turn stay in one live card', () => withBoot(async ({ bridge, store }) => {
  const id = store.getSnapshot().currentId
  const snapshots = (status: string) => ({ ok: true, sessions: [], session: { id, subagent_snapshots: [{ id: 'sub-1', title: 'Fixer', status }, { id: 'sub-2', title: 'Tester', status: 'running' }] } })
  let status = 'running'
  bridge.respondWith(() => snapshots(status))
  const cards = () => store.getSnapshot().blocks.flatMap(b => b.kind === 'agents' ? [b.members.map(m => `${m.title}:${m.status}`).sort()] : [])
  for (let turn = 0; turn < 3; turn++) { bridge.push('turn_begin', {}); await tick(); bridge.push('text_part', { text: `step ${turn}` }) ; expect(cards()).toEqual([['Fixer:working', 'Tester:working']]) }
  status = 'completed'; bridge.push('turn_begin', {}); await tick()
  expect(cards()).toEqual([['Fixer:completed', 'Tester:working']])
}))

describe('saving a provider beside an external agent', () => {
  for (const connected of [true, false]) test(`the chat keeps its own model, connected=${connected}`, () => withBoot(async ({ bridge, store }) => {
    const id = store.getSnapshot().currentId, before = store.getSnapshot().model
    bridge.push('acp_status', { session_id: id, binding: { ...acpBinding(id), connected } })
    bridge.respondWith(m => m === 'provider_save' ? { ok: true, profile: { model: 'local-model' } } : { ok: true, sessions: [] })
    expect(await store.saveProvider({ name: 'local', model: 'local-model', baseUrl: 'http://127.0.0.1:11559/v1' })).toBeNull()
    expect(callsOf(bridge, 'provider_save')).toHaveLength(1)
    expect(hasCall(bridge, 'set_model')).toBe(false)
    expect(store.getSnapshot().model).toBe(before)
    expect(JSON.stringify(store.getSnapshot().blocks)).toContain('saved for new chats; this chat stays on')
  }))
})

describe('pending interactions are bounded by their turn', () => {
  test('an unanswered plan waits for an explicit decision even after three minutes', () => withBoot(async ({ bridge, store }) => {
    bridge.respondWith(() => ({ ok: true })); jest.useFakeTimers()
    try {
      bridge.push('approval_request', { id: 'plan', tool_name: 'ExitPlanModeTool' }); expect(store.getSnapshot().approval?.id).toBe('plan')
      jest.advanceTimersByTime(179_999); expect(hasCall(bridge, 'permission_response')).toBe(false)
      bridge.push('approval_request', { id: 'plan', tool_name: 'ExitPlanModeTool' }); jest.advanceTimersByTime(1); await Promise.resolve()
      expect(hasCall(bridge, 'permission_response')).toBe(false)
      expect(store.getSnapshot().approval?.id).toBe('plan')
      expect(bridge.calls.some(c => c.params.command === '/permissions accept-all')).toBe(false)
    } finally { jest.useRealTimers() }
  }))

  test.each(['cancel', 'manual', 'replace', 'answered', 'refused'])('unattended plan never escalates after %s', action => withBoot(async ({ bridge, store }) => {
    bridge.respondWith(m => m === 'slash' ? { ok: true, permission_mode: 'manual' } : { ok: action !== 'refused' }); jest.useFakeTimers()
    try {
      bridge.push('approval_request', { id: 'plan', action: 'ExitPlanMode' })
      if (action === 'cancel') store.cancel()
      if (action === 'manual' || action === 'refused') store.approvePlan('plan', 'manual')
      if (action === 'answered') bridge.push('approval_response', { request_id: 'plan' })
      if (action === 'replace') bridge.push('approval_request', { id: 'exec', tool_name: 'Bash' })
      jest.advanceTimersByTime(180_000); await Promise.resolve()
      expect(callsOf(bridge, 'permission_response')).toHaveLength(['manual', 'refused'].includes(action) ? 1 : 0)
      expect(bridge.calls.some(c => c.params.command === '/permissions manual')).toBe(action === 'manual' || action === 'refused')
      expect(bridge.calls.some(c => c.params.command === '/permissions accept-all')).toBe(false)
    } finally { jest.useRealTimers() }
  }))

  test('turn_end clears an approval that was never answered', () => withBoot(({ bridge, store }) => {
    bridge.push('turn_begin', { text: 'go' }); bridge.push('approval_request', { id: 'req-1', tool_name: 'ExecCommandTool', inputs: { command: 'rm -rf build' } })
    expect(store.getSnapshot().approval?.id).toBe('req-1'); bridge.push('turn_end', {}); expect(store.getSnapshot().approval).toBeNull()
  }))

  test('turn_end clears an unanswered question', () => withBoot(({ bridge, store }) => {
    bridge.push('turn_begin', { text: 'go' }); bridge.push('question_request', { id: 'q-1', questions: [{ id: 'a', question: 'Which one?', options: ['x', 'y'] }] })
    expect(store.getSnapshot().question?.requestId).toBe('q-1'); bridge.push('turn_end', {}); expect(store.getSnapshot().question).toBeNull()
  }))

  test("an answer given in another window clears this window's card and its needs-input state", () => withBoot(({ bridge, store }) => {
    bridge.push('turn_begin', { text: 'go' }); bridge.push('approval_request', { id: 'req-7', tool_name: 'ExecCommandTool' })
    bridge.push('approval_response', { request_id: 'someone-else', response: 'approve' }); expect(store.getSnapshot().approval?.id).toBe('req-7')
    bridge.push('approval_response', { request_id: 'req-7', response: 'approve' }); expect(store.getSnapshot().approval).toBeNull(); expect(store.getSnapshot().turnActive).toBe(true)
  }))

  test('cancelling retains the card until the daemon ends the turn', () => withBoot(({ bridge, store }) => {
    bridge.push('turn_begin', { text: 'go' }); bridge.push('approval_request', { id: 'req-2', tool_name: 'ExecCommandTool' })
    store.cancel(); expect(store.getSnapshot().approval?.id).toBe('req-2'); expect(hasCall(bridge, 'turn.cancel')).toBe(true)
    bridge.push('turn_end', {}); expect(store.getSnapshot().approval).toBeNull()
  }))

  test('one stray escape arms the stop instead of cancelling the task and its agents', () => withBoot(({ bridge, store }) => {
    bridge.push('turn_begin', { text: 'go' }); store.escapeStop()
    expect(store.getSnapshot().stopArmed).toBe(true); expect(hasCall(bridge, 'turn.cancel')).toBe(false)
    store.escapeStop(); expect(store.getSnapshot().stopArmed).toBe(false); expect(callsOf(bridge, 'turn.cancel')).toHaveLength(1)
  }))

  test('an armed escape lapses, so a later single press only arms again', () => withBoot(({ bridge, store }) => {
    jest.useFakeTimers()
    try {
      bridge.push('turn_begin', { text: 'go' }); store.escapeStop(); jest.advanceTimersByTime(STOP_CONFIRM_MS + 50); expect(store.getSnapshot().stopArmed).toBe(false)
      store.escapeStop(); expect(hasCall(bridge, 'turn.cancel')).toBe(false); store.cancel(); expect(store.getSnapshot().stopArmed).toBe(false)
    } finally { jest.useRealTimers() }
  }))

  test('hiding a card keeps the pending request, its needs-input state and a way back', () => withBoot(({ bridge, store }) => {
    bridge.push('turn_begin', { text: 'go' }); bridge.push('approval_request', { id: 'req-3', tool_name: 'ExecCommandTool' }); store.dismissInteraction()
    expect(hasCall(bridge, 'permission_response')).toBe(false); expect(store.getSnapshot().interactionHidden).toBe(true); expect(store.getSnapshot().approval?.id).toBe('req-3')
    store.showInteraction(); expect(store.getSnapshot().interactionHidden).toBe(false)
    store.approve('req-3', 'allow_once'); expect(callsOf(bridge, 'permission_response')[0]?.params).toMatchObject({ request_id: 'req-3' })
    store.dismissInteraction(); bridge.push('question_request', { id: 'q-4', questions: [{ id: 'a', question: 'Which one?', options: ['x', 'y'] }] }); expect(store.getSnapshot().interactionHidden).toBe(false)
  }))
})

test('approval requests carry the tool inputs, cwd and reason', () => withBoot(({ bridge, store }) => {
  bridge.push('approval_request', { id: 'req-9', tool_name: 'send_message', inputs: { platform: 'telegram', recipient: '@someone', body: 'the actual message' }, cwd: '/repo', reason: 'Messaging always asks.', permission_mode: 'plan' })
  const ap = store.getSnapshot().approval
  expect(ap?.permissionMode).toBe('plan'); expect(ap?.inputs).toEqual({ platform: 'telegram', recipient: '@someone', body: 'the actual message' })
  expect(ap?.cwd).toBe('/repo'); expect(ap?.reason).toBe('Messaging always asks.')
  bridge.push('approval_response', { id: 'req-9' })
  bridge.push('approval_request', { id: 'req-10', name: 'Bash', arguments: { command: 'ls' } })
  expect(store.getSnapshot().approval?.inputs).toEqual({ command: 'ls' }); expect(store.getSnapshot().approval?.toolName).toBe('Bash')
}))

test('reopening a task refolds its edits from stored history', () => {
  const session = { id: 'aa19f402', key: 'aa19f402', cwd: '/repo', tool_executions: [{ name: 'FileEditTool', arguments: JSON.stringify({ file_path: 'src/a.ts', old_string: 'one', new_string: 'two' }) }, { name: 'FileEditTool', arguments: JSON.stringify({ file_path: 'src/b.ts', old_string: '', new_string: 'fresh\nlines' }) }, { name: 'FileEditTool', arguments: JSON.stringify({ file_path: 'src/refused.ts', old_string: 'one', new_string: 'two' }), result: 'Tool execution failed: not found' }] }
  return withBoot(({ store }) => { expect(store.getSnapshot().changes.map(f => f.path).sort()).toEqual(['src/a.ts', 'src/b.ts']) }, m => m === 'initialize' ? { ...INIT, session } : { ok: true, sessions: [] })
})

test('a hidden or covered workspace page skips its heartbeat and catches up when shown', async () => {
  const origDoc = (globalThis as { document?: unknown }).document, listeners: Array<() => void> = []; let hidden = true
  ;(globalThis as { document?: unknown }).document = { get visibilityState() { return hidden ? 'hidden' : 'visible' }, documentElement: { hasAttribute: () => false }, addEventListener: (_t: string, l: () => void) => { listeners.push(l) } }
  try {
    await withBoot(async ({ bridge, store }) => {
      const lists = () => callsOf(bridge, 'session.list').length, before = lists()
      await (store as unknown as { beat: () => Promise<void> }).beat(); expect(lists()).toBe(before)
      hidden = false; for (const l of listeners) l(); await tick(); expect(lists()).toBe(before + 1)
    }, m => m === 'initialize' ? INIT : m === 'session.list' || m === 'session.active_list' ? { ok: true, sessions: [] } : { ok: true })
  } finally { (globalThis as { document?: unknown }).document = origDoc }
})

test("opening a chat pages back until the person's latest message is on screen", () => {
  const work = (i: number) => ({ id: String(i), messages: [{ role: 'assistant', content: `Step ${i}` }], executions: [], thinking: [] })
  const said = (i: number) => ({ id: String(i), messages: [{ role: 'user', content: 'please fix the repair budget' }], executions: [], thinking: [] })
  const pages: Record<string, { actions: unknown[]; has_more: boolean; before: string | null }> = {
    'page-200': { actions: Array.from({ length: 100 }, (_, i) => work(i + 100)), has_more: true, before: 'page-100' },
    'page-100': { actions: [said(0), ...Array.from({ length: 99 }, (_, i) => work(i + 1))], has_more: true, before: 'page-0' },
  }
  return withBoot(async ({ bridge, store: cur }) => {
    await tick(20)
    expect(cur.getSnapshot().blocks.some(b => b.kind === 'user' && b.text === 'please fix the repair budget')).toBe(true)
    expect(callsOf(bridge, 'session.history').map(c => c.params.before)).toEqual(['page-200', 'page-100']); expect(cur.getSnapshot().historyMore).toBe(true)
  }, (m, p) => m === 'initialize' ? { ...INIT, session: { ...INIT.session, history: { actions: Array.from({ length: 100 }, (_, i) => work(i + 200)), has_more: true, before: 'page-200' } } } : m === 'session.history' ? { ok: true, history: pages[String(p.before)] } : { ok: true })
})

test("paging back to the person's message never finalizes the turn running live under it", () => {
  const work = (i: number) => ({ id: String(i), messages: [{ role: 'assistant', content: `Step ${i}` }], executions: [], thinking: [] })
  const firstPage = Promise.withResolvers<Record<string, unknown>>(), secondPage = Promise.withResolvers<Record<string, unknown>>()
  return withBoot(async ({ bridge, store: cur }) => {
    await tick(12); expect(cur.getSnapshot().turnActive).toBe(true)
    bridge.push('tool_call', { tool_call_id: 'x', name: 'ReadFile', arguments: '{}' }); bridge.push('text_part', { text: 'Reading the ' })
    firstPage.resolve({ ok: true, history: { actions: Array.from({ length: 100 }, (_, i) => work(i + 100)), has_more: true, before: 'page-100' } }); await tick(12)
    expect(callsOf(bridge, 'session.history').length).toBe(2)
    const tools = () => cur.getSnapshot().blocks.flatMap(b => b.kind === 'tools' ? b.items : [])
    expect(tools().map(t => [t.id, t.state])).toEqual([['x', 'working']])
    bridge.push('tool_result', { tool_call_id: 'x', name: 'ReadFile', duration_ms: 5, return_value: 'ok' }); bridge.push('text_part', { text: 'file now.' })
    expect(tools().map(t => [t.id, t.state])).toEqual([['x', 'done']])
    expect(cur.getSnapshot().blocks.flatMap(b => b.kind === 'agent' && !b.text.startsWith('Step ') ? [b.text] : [])).toEqual(['Reading the file now.'])
    secondPage.resolve({ ok: true, history: { actions: [], has_more: false, before: null } })
  }, (m, p) => m === 'initialize' ? { ...INIT, session: { ...INIT.session, active_turn_id: 'turn-9', history: { actions: Array.from({ length: 100 }, (_, i) => work(i + 200)), has_more: true, before: 'page-200' } } } : m === 'session.history' ? (p.before === 'page-200' ? firstPage.promise : secondPage.promise) : { ok: true })
})

test('desktop_connection online triggers recovery even if initial connect dropped before currentId was assigned', () => {
  let attempt = 0
  return withBoot(async ({ bridge, store }) => {
    expect(store.getSnapshot().currentId).toBe(''); expect(store.getSnapshot().connection).toBe('offline')
    bridge.push('desktop_connection', { online: true }); await tick()
    expect(store.getSnapshot().connection).toBe('online'); expect(store.getSnapshot().currentId).toBe(INIT.session_id)
  }, m => m === 'initialize' ? (++attempt === 1 ? Promise.reject(new Error('SSH tunnel closed')) : INIT) : { ok: true, sessions: [] })
})

test('same-session reconnect refolds edits finished while disconnected from paged history actions without double-counting', () => {
  const firstEdit = { tool_call_id: 'tc-1', name: 'edit_file', permitted: true, diff: { path: '/repo/a.ts', old_text: 'const a = 1\n', new_text: 'const a = 2\n' } }
  const secondMultiEdit = { tool_call_id: 'tc-2', name: 'multi_edit', permitted: true, diffs: [{ path: '/repo/a.ts', old_text: 'const a = 2\n', new_text: 'const a = 3\n' }, { path: '/repo/b.ts', old_text: '', new_text: 'export const b = 1\n' }] }
  const hist = (actions: unknown[]) => ({ ...INIT, session: { ...INIT.session, history: { actions, has_more: false, before: null } } })
  const act1 = { id: 'act-1', messages: [{ role: 'assistant', content: 'First edit' }], executions: [firstEdit], thinking: [] }, act2 = { id: 'act-2', messages: [{ role: 'assistant', content: 'Second edit' }], executions: [secondMultiEdit], thinking: [] }
  return withBoot(async ({ bridge, store }) => {
    expect(store.getSnapshot().changes.map(r => [r.path, r.adds, r.dels])).toEqual([['/repo/a.ts', 1, 1]])
    bridge.respondWith(m => m === 'initialize' ? hist([act1, act2]) : { ok: true, sessions: [] })
    bridge.push('desktop_connection', { online: false }); await store.retryConnection(); await tick()
    expect(store.getSnapshot().changes.map(r => [r.path, r.adds, r.dels])).toEqual([['/repo/a.ts', 2, 2], ['/repo/b.ts', 1, 0]])
  }, m => m === 'initialize' ? hist([act1]) : { ok: true, sessions: [] })
})

test('Store steps down history_limit on socket output limit errors and deduplicates repeated resume repair notices', () => {
  const initLimits: number[] = [], historyLimits: number[] = []
  const repair = { category: 'slash', type: 'result', severity: 'warning', body: 'Resume repaired this transcript: dropped 337 orphaned tool replies, inserted 337 interrupted-call placeholders.' }
  return withBoot(async ({ bridge, store }) => {
    expect(initLimits).toEqual([100, 25]); expect(store.getSnapshot().connection).toBe('online'); expect(store.getSnapshot().error).toBeNull()
    expect(store.getSnapshot().blocks.some(b => b.kind === 'agent' && b.text === 'Recovered with smaller page')).toBe(true)
    await store.loadOlderHistory(); expect(historyLimits).toEqual([100, 25, 5])
    expect(store.getSnapshot().blocks.some(b => b.kind === 'user' && b.text === 'Older message')).toBe(true)
    bridge.push('notification', repair); bridge.push('notification', repair)
    expect(store.getSnapshot().blocks.filter(b => b.kind === 'notice' && b.text.startsWith('Resume repaired this transcript:'))).toHaveLength(1)
  }, (m, p, b) => {
    if (m === 'initialize') { const l = Number(p.history_limit); initLimits.push(l); b.push('notification', repair); if (l > 25) throw new Error('rpc -32000: response exceeds socket output limit; request less (for session lists pass history_limit: 0)'); return { ...INIT, session: { ...INIT.session, history: { actions: [{ id: 'a2', messages: [{ role: 'assistant', content: 'Recovered with smaller page' }], executions: [], thinking: [] }], has_more: true, before: 'cursor-1' } } } }
    if (m === 'session.history') { const l = Number(p.history_limit); historyLimits.push(l); if (l > 5) throw new Error('rpc -32000: response exceeds socket output limit'); return { ok: true, history: { actions: [{ id: 'a1', messages: [{ role: 'user', content: 'Older message' }], executions: [], thinking: [] }], has_more: false, before: null } } }
    return { ok: true, sessions: [] }
  })
})

test('loadOlderHistory auto-resyncs stale History changed cursors and strips raw IPC/RPC prefixes on failure', () => {
  const act = (id: string, text: string) => ({ id, messages: [{ role: 'user', content: text }], executions: [], thinking: [] }), calls: Array<{ before?: unknown }> = []
  let failFresh = false
  return withBoot(async ({ store }) => {
    expect(store.getSnapshot().historyMore).toBe(true); await store.loadOlderHistory()
    expect(calls).toEqual([{ before: 'stale-cursor' }, { before: undefined }, { before: 'fresh-cursor' }])
    expect(store.getSnapshot().historyError).toBeNull(); expect(store.getSnapshot().historyMore).toBe(false)
    expect(store.getSnapshot().blocks.map(b => b.kind === 'user' ? b.text : '')).toEqual(['Recovered earlier message', 'Fresh latest message'])
    await store.openSession('session-2'); failFresh = true; await store.loadOlderHistory()
    expect(store.getSnapshot().historyError).toBe('Temporary upstream history outage')
  }, (m, p) => {
    if (m === 'initialize') return { ...INIT, session: { ...INIT.session, history: { actions: [act('2:message', 'Latest message')], has_more: true, before: 'stale-cursor', total_actions: 2 } } }
    if (m === 'session.history') {
      calls.push({ before: p.before })
      if (p.before === 'stale-cursor') throw new Error("Error invoking remote method 'daemon:call': Error: rpc -32000: Validation error for before: History changed. Reopen this session to load its current history.")
      if (p.before === undefined) { if (failFresh) throw new Error("Error invoking remote method 'daemon:call': Error: rpc -32000: Validation error for before: Temporary upstream history outage"); return { ok: true, history: { actions: [act('2:message', 'Fresh latest message')], has_more: true, before: 'fresh-cursor', total_actions: 2 } } }
      if (p.before === 'fresh-cursor') return { ok: true, history: { actions: [act('1:message', 'Recovered earlier message')], has_more: false, before: null, total_actions: 2 } }
    }
    return { ok: true, sessions: [] }
  })
})

test('native questions keep their place through parallel requests, duplicates, failed replies and out-of-order resolutions', () => withBoot(async ({ bridge, store }) => {
  const q = { request_id: 'q1', question: 'First?', options: [{ label: 'One' }, 'Two'] }
  bridge.push('question_request', q)
  bridge.push('approval_request', { id: 'a1', tool_name: 'WriteFile' })
  bridge.push('question_request', { id: 'q2', questions: [{ id: 'choice', question: 'Second?' }] })
  bridge.push('question_request', q)
  expect(store.getSnapshot().question?.items[0]).toMatchObject({ question: 'First?', options: ['One', 'Two'] })
  expect(store.getSnapshot().waitingInteractions).toHaveLength(2)
  bridge.push('approval_response', { request_id: 'a1' })
  expect(store.getSnapshot().question?.requestId).toBe('q1')
  bridge.respondWith(() => ({ ok: false, error: 'invalid field' }))
  store.answerQuestion('q2', { choice: 'wrong' })
  store.answerQuestion('q1', { answer: 'One' }); store.answerQuestion('q1', { answer: 'Two' })
  await tick()
  expect(callsOf(bridge, 'question_response')).toHaveLength(1)
  expect(store.getSnapshot().question?.requestId).toBe('q1')
  bridge.respondWith(() => ({ ok: true }))
  store.answerQuestion('q1', { answer: 'Two' }); await tick()
  expect(store.getSnapshot().question?.requestId).toBe('q2')
  bridge.push('question_response', { id: 'q1' })
  expect(store.getSnapshot().question?.requestId).toBe('q2')
  bridge.push('question_resolved', { id: 'q2' })
  expect(store.getSnapshot().question).toBeNull(); expect(store.getSnapshot().approval).toBeNull()
}))

test('an untitled first turn waiting for input is visible in the sidebar and clears on resolution', () => withBoot(async ({ bridge, store }) => {
  let count = 1
  bridge.respondWith(m => m === 'session.active_list' ? { ok: true, sessions: [{ id: 'other', active_turn_id: 't', status: 'working', turn_count: 0, pending_interaction_count: count }] } : { ok: true, sessions: [] })
  bridge.push('session_attention', { session_id: 'other', event_type: 'question_request' }); await tick()
  expect(store.getSnapshot().live.find(row => row.id === 'other')?.status).toBe('waiting')
  count = 0
  bridge.push('background_changed', { interactions_changed: true }); await tick()
  expect(store.getSnapshot().live.some(row => row.status === 'waiting')).toBe(false)
}))

test('Superagent review stays silent until the same question needs the owner', () => withBoot(async ({ bridge, store }) => {
  const request = { id: 'report', tool_call_id: 'tool-1', can_delegate: true, question: 'Which report?' }
  bridge.push('question_request', { ...request, superagent_review: 'reviewing' })
  expect(store.getSnapshot().question?.replyState).toBe('reviewing')
  store.answerQuestion('report', { answer: 'Weekly' })
  expect(hasCall(bridge, 'question_response')).toBe(false)
  bridge.push('question_request', { ...request, superagent_review: 'needs_user' })
  bridge.push('question_request', { ...request, superagent_review: 'reviewing' })
  expect(store.getSnapshot().question?.needsOwner).toBe(true)
  expect(store.getSnapshot().question?.replyState).toBeUndefined()
  expect(store.getSnapshot().question?.canDelegate).toBeUndefined()
  bridge.respondWith(() => ({ ok: true }))
  store.answerQuestion('report', { answer: 'Daily' })
  await tick()
  expect(callsOf(bridge, 'question_response')).toHaveLength(1)
  expect(store.getSnapshot().question).toBeNull()
}))

test('asking Superagent leaves the native question visible until it has actually been answered', () => withBoot(async ({ bridge, store }) => {
  bridge.respondWith(() => ({ ok: true, accepted: true }))
  bridge.push('question_request', { id: 'x', can_delegate: true, questions: [{ id: 'report', question: 'Which report?' }] })
  const snapshot = store.getSnapshot()
  expect(snapshot.question?.canDelegate).toBe(true)
  await store.askSuperagent('x')
  expect(callsOf(bridge, 'superagent.send')[0]?.params).toEqual({ session_id: snapshot.currentId, session_key: snapshot.sessionKey, question_request_id: 'x' })
  bridge.push('turn_end', { unstarted: true })
  expect(store.getSnapshot().question?.requestId).toBe('x')
  bridge.push('question_response', { id: 'x', answered_by: 'superagent', answers: { report: 'Weekly' } })
  expect(store.getSnapshot().question).toBeNull()
  expect(JSON.stringify(store.getSnapshot().blocks)).toContain('Superagent answered “Weekly”')
  bridge.push('question_request', { id: 'private', questions: [{ id: 'auth', question: 'Continue?' }] })
  await expect(store.askSuperagent('private')).rejects.toThrow('needs your answer')
  expect(callsOf(bridge, 'superagent.send')).toHaveLength(1)
}))

test.each(['auto', 'manual', 'accept-all', ''])('continuing the plan preserves the existing permission mode (%s)', policy => withBoot(async ({ bridge, store }) => {
  bridge.respondWith(() => ({ ok: true }))
  if (policy) bridge.push('status_update', { session_id: store.getSnapshot().currentId, permission_mode: policy })
  const saved = store.getSnapshot().permissionMode
  if (policy) expect(saved).toBe(policy)
  bridge.push('approval_request', { id: 'plan', tool_name: 'ExitPlanModeTool', permission_mode: 'plan' })
  store.approvePlan('stale')
  store.approvePlan('plan'); store.approvePlan('plan'); await tick()
  expect(callsOf(bridge, 'permission_response').map(c => c.params)).toEqual([{ request_id: 'plan', response: 'approve' }])
  expect(bridge.calls.some(c => String(c.params.command).startsWith('/permissions'))).toBe(false)
  expect(store.getSnapshot().permissionMode).toBe(saved)
  expect(store.getSnapshot().approval).toBeNull()
}))

test.each([true, false])('explicit Accept all waits for successful plan approval (%s)', ok => withBoot(async ({ bridge, store }) => {
  const reply = Promise.withResolvers<Record<string, unknown>>()
  bridge.respondWith(m => m === 'permission_response' ? reply.promise : { ok: true, permission_mode: 'accept-all' })
  bridge.push('approval_request', { id: 'plan', tool_name: 'ExitPlanModeTool' })
  store.approvePlan('plan', 'accept-all')
  expect(callsOf(bridge, 'permission_response')).toHaveLength(1)
  expect(bridge.calls.some(c => c.params.command === '/permissions accept-all')).toBe(false)
  reply.resolve({ ok }); await tick()
  expect(bridge.calls.some(c => c.params.command === '/permissions accept-all')).toBe(ok)
}))

test('a failed attempt to set manual approval cannot release the plan', () => withBoot(async ({ bridge, store }) => {
  bridge.respondWith(() => ({ ok: false, error: 'Policy change refused' }))
  bridge.push('approval_request', { id: 'plan', tool_name: 'ExitPlanModeTool' })
  store.approvePlan('plan', 'manual'); await tick()
  expect(callsOf(bridge, 'permission_response')).toHaveLength(0)
  expect(store.getSnapshot().approval?.id).toBe('plan')
}))

test.each(['match', 'other', 'missing', 'duplicate', 'late'] as const)('restore a native question from confirmed live attention (%s)', mode => withBoot(async ({ bridge, store }) => {
  const title = 'Can I record a demo?', item = { id: 'real-request', kind: 'question', title }
  const tool = { id: 'tool-call', name: 'AskUserQuestionTool', arguments: JSON.stringify({ question: title, options: ['Go now', 'Not now'] }) }
  const attention = mode === 'other' ? [{ ...item, title: 'Something else?' }] : mode === 'missing' ? [] : mode === 'duplicate' ? [item, { ...item, id: 'second' }] : [item]
  let finish!: () => void
  bridge.respondWith(async m => {
    if (m === 'initialize') return { ...INIT, session_id: 'back', session: { ...INIT.session, id: 'back', key: 'work', active_turn_id: 'running', inflight: { tools: [tool] } }, pending_interactions: [] }
    if (m === 'run.list') {
      if (mode === 'late') await new Promise<void>(resolve => { finish = resolve })
      return { ok: true, attention, attention_total: attention.length }
    }
    return { ok: true, sessions: [] }
  })
  await store.openSession('back'); await tick()
  expect(callsOf(bridge, 'run.list').at(-1)?.params.session_key).toBe('work')
  if (mode === 'late') { bridge.push('turn_end', {}); finish(); await tick() }
  if (mode === 'match') {
    expect(store.getSnapshot().question).toMatchObject({ requestId: item.id, toolCallId: tool.id, items: [{ question: title, options: [] }], replyState: 'locked' })
    expect(store.getSnapshot().question?.canDelegate).toBeUndefined()
    store.answerQuestion(item.id, { answer: 'Not now' })
    expect(hasCall(bridge, 'question_response')).toBe(false)
    bridge.push('question_request', { id: item.id, tool_call_id: 'other', can_delegate: true, question: title })
    expect(store.getSnapshot().question?.replyState).toBe('locked')
    bridge.push('question_request', { id: item.id, tool_call_id: tool.id, can_delegate: true, questions: [{ id: 'live', question: title, options: ['Yes','No'] }] })
    expect(store.getSnapshot().question).toMatchObject({ canDelegate: true, items: [{ id: 'live', options: ['Yes','No'] }] })
    expect(store.getSnapshot().question?.replyState).toBeUndefined()
    expect(hasCall(bridge, 'question_response')).toBe(false)
  } else expect(store.getSnapshot().question).toBeNull()
  bridge.push('turn_end', {})
}))

test('ownership rejection is inline, blocks duplicate sends and waits for a verified handoff', () => withBoot(async ({ bridge, store }) => {
  const request = { id: 'owned', tool_call_id: 'tc', can_delegate: true, questions: [{ id: 'action', question: 'Continue?', options: ['Yes', 'No'] }] }
  bridge.push('question_request', request)
  const { currentId, sessionKey } = store.getSnapshot()
  let session = currentId + '-other'
  bridge.respondWith(method => {
    if (method === 'question_response') return { ok: false, error: 'question owned by another connection' }
    if (method === 'session.open') return { ok: true, session: { id: session, key: sessionKey }, pending_interactions: [{ type: 'question_request', payload: request }] }
    return { ok: true }
  })
  store.answerQuestion('owned', { action: 'Yes' })
  expect(store.getSnapshot().question?.replyState).toBe('sending')
  await tick()
  expect(store.getSnapshot().question).toMatchObject({ replyState: 'unavailable', replyError: expect.stringContaining('Answer not sent') })
  store.answerQuestion('owned', { action: 'No' })
  await expect(store.askSuperagent('owned')).rejects.toThrow('needs your answer')
  expect(callsOf(bridge, 'session.open')).toHaveLength(1)
  expect(store.getSnapshot().question?.replyState).toBe('unavailable')
  session = currentId
  await store.checkQuestionAccess('owned')
  expect(store.getSnapshot().question?.replyState).toBeUndefined()
  expect(store.getSnapshot().question?.canDelegate).toBe(true)
  expect(callsOf(bridge, 'question_response')).toHaveLength(1)
  expect(hasCall(bridge, 'superagent.send')).toBe(false)
}))

test.each(['ask', 'stop', 'gone', 'changed', 'denied', 'reattached', 'legacy', 'busy'] as const)('question recovery rechecks ownership, never replays an answer and stops at most once (%s)', mode => withBoot(async ({ bridge, store }) => {
  const request = { id: 'hold', tool_call_id: 'ask', question: 'Can I take over your screen?' }
  bridge.push('turn_begin', {})
  bridge.push('question_request', request)
  const { currentId, sessionKey } = store.getSnapshot()
  const session = { ...INIT.session, id: currentId, key: sessionKey, active_turn_id: 'live' }
  let recovering = false
  bridge.respondWith(method => {
    if (method === 'question_response') return { ok: false, error: 'question owned by another connection' }
    if (method === 'session.open') return { ok: true, session, pending_interactions: recovering && mode === 'reattached' ? [{ type: 'question_request', payload: request }] : [] }
    if (method === 'run.list') {
      const attention = [{ id: 'hold', kind: 'question' }]
      if (recovering && mode === 'gone') attention.pop()
      if (recovering && mode === 'changed') attention.push({ id: 'new', kind: 'approval' })
      return { ok: true, attention, attention_total: attention.length }
    }
    if (method === 'turn.cancel') {
      if (mode === 'denied') return { ok: false, error: 'Request changed' }
      if (mode !== 'legacy' && mode !== 'busy') bridge.push('turn_end', { stop_reason: 'cancelled' })
      return { ok: true }
    }
    if (method === 'initialize') return { ...INIT, session_id: currentId, session: { ...session, active_turn_id: mode === 'busy' ? 'other' : null, turn_count: 2 } }
    return { ok: true, sessions: [] }
  })
  store.answerQuestion('hold', { answer: 'Go now' })
  await tick()
  expect(store.getSnapshot().question?.replyState).toBe('locked')
  for (let i = 0; i < 69; i++) await store.checkQuestionAccess('hold')
  expect(callsOf(bridge, 'session.open')).toHaveLength(1)
  expect(hasCall(bridge, 'turn.cancel')).toBe(false)
  expect(hasCall(bridge, 'turn.submit')).toBe(false)
  recovering = true
  const action = mode === 'stop' ? 'stop' : 'ask'
  await Promise.all([store.checkQuestionAccess('hold', action), store.checkQuestionAccess('hold', action)])
  expect(callsOf(bridge, 'session.open')).toHaveLength(2)
  expect(callsOf(bridge, 'question_response')).toHaveLength(1)
  const cancelled = !['gone', 'changed', 'reattached'].includes(mode)
  expect(callsOf(bridge, 'turn.cancel').map(c => c.params)).toEqual(cancelled ? [{ session_key: sessionKey, expected_session_id: currentId, expected_question_id: 'hold' }] : [])
  const prompts = callsOf(bridge, 'turn.submit')
  if (mode === 'ask' || mode === 'legacy') {
    expect(prompts).toHaveLength(1)
    expect(prompts[0]?.params.session_key).toBe(sessionKey)
    expect(prompts[0]?.params.text).toContain('last unanswered question')
    expect(prompts[0]?.params.text).not.toContain('Go now')
  } else expect(prompts).toHaveLength(0)
  if (mode === 'reattached') {
    expect(store.getSnapshot().question?.requestId).toBe('hold')
    expect(store.getSnapshot().question?.replyState).toBeUndefined()
  } else if (['denied', 'changed', 'busy'].includes(mode)) {
    expect(store.getSnapshot().question).toMatchObject({ replyState: 'locked', replyError: expect.any(String) })
  } else expect(store.getSnapshot().question).toBeNull()
  bridge.push('turn_end', {})
}))

test('a late ownership check cannot revive an answered question or replace the next one', () => withBoot(async ({ bridge, store }) => {
  const request = { id: 'owned', question: 'Continue?' }
  bridge.push('question_request', request)
  bridge.push('question_request', { id: 'second', question: 'Which day?' })
  const { currentId, sessionKey } = store.getSnapshot()
  let finish!: () => void
  bridge.respondWith(async method => {
    if (method === 'question_response') throw new Error('question owned by another connection')
    if (method === 'session.open') {
      await new Promise<void>(resolve => { finish = resolve })
      return { ok: true, session: { id: currentId, key: sessionKey }, pending_interactions: [{ type: 'question_request', payload: request }] }
    }
    return { ok: true }
  })
  store.answerQuestion('owned', { answer: 'Yes' })
  await tick()
  expect(callsOf(bridge, 'session.open')).toHaveLength(1)
  expect(store.getSnapshot().question?.replyState).toBe('checking')
  bridge.push('question_response', { id: 'owned' })
  finish()
  await tick()
  expect(store.getSnapshot().question?.requestId).toBe('second')
  expect(store.getSnapshot().waitingInteractions).toEqual([])
}))

test('plan review binds the active request and still lets the owner decide first', () => withBoot(async ({ bridge, store }) => {
  const reply = Promise.withResolvers<Record<string, unknown>>()
  bridge.respondWith(method => method === 'superagent.send' ? reply.promise : { ok: true })
  bridge.push('approval_request', { id: 'exit', tool_name: 'ExitPlanModeTool', can_delegate_plan: true })
  const { currentId, sessionKey } = store.getSnapshot()
  await expect(store.askPlanReview('stale')).rejects.toThrow('needs your decision')
  const reviewing = store.askPlanReview('exit')
  expect(callsOf(bridge, 'superagent.send').map(c => c.params)).toEqual([{ session_id: currentId, session_key: sessionKey, plan_request_id: 'exit' }])
  expect(store.getSnapshot().approval?.id).toBe('exit')
  store.approvePlan('exit'); await tick()
  expect(callsOf(bridge, 'permission_response')[0]?.params).toEqual({ request_id: 'exit', response: 'approve' })
  expect(store.getSnapshot().approval).toBeNull()
  reply.resolve({ ok: true, decided: false }); expect(await reviewing).toBe(false)
  await expect(store.askPlanReview('exit')).rejects.toThrow('needs your decision')
}))

test('ordinary permissions, aliases, and plans without explicit delegation are never sent', () => withBoot(async ({ bridge, store }) => {
  for (const [tool_name, can_delegate_plan] of [['Bash', true], ['SetInteractionModeTool', true], ['ExitPlanMode', true], ['ExitPlanModeTool', 'true'], ['ExitPlanModeTool', false]]) {
    bridge.push('approval_request', { id: 'card', tool_name, can_delegate_plan })
    expect(store.getSnapshot().approval?.canDelegatePlan).toBeUndefined()
    await expect(store.askPlanReview('card')).rejects.toThrow('needs your decision')
    bridge.push('approval_response', { id: 'card' })
  }
  expect(hasCall(bridge, 'superagent.send')).toBe(false)
}))

test('undecided and failed reviews leave the plan for the owner', () => withBoot(async ({ bridge, store }) => {
  bridge.push('approval_request', { id: 'exit', tool_name: 'ExitPlanModeTool', can_delegate_plan: true })
  bridge.respondWith(() => ({ ok: false, error: 'Unavailable' }))
  await expect(store.askPlanReview('exit')).rejects.toThrow('Unavailable')
  bridge.respondWith(() => ({ ok: true, accepted: true }))
  expect(await store.askPlanReview('exit')).toBe(true)
  expect(store.getSnapshot().approval?.reviewingPlan).toBe(true)
  bridge.push('notification', { category: 'plan_review', request_id: 'exit', message: 'Xerxes left this decision to you.' })
  expect(store.getSnapshot().approval?.reviewingPlan).toBe(false)
  bridge.respondWith(() => ({ ok: true, decided: false }))
  expect(await store.askPlanReview('exit')).toBe(false)
  expect(store.getSnapshot().approval?.id).toBe('exit')
  expect(hasCall(bridge, 'permission_response')).toBe(false)
}))

test.each(['continue', 'revise'])('Xerxes plan decision %s keeps only revision feedback and promotes the next request', decision => withBoot(async ({ bridge, store }) => {
  bridge.push('approval_request', { id: 'exit', tool_name: 'ExitPlanModeTool', can_delegate_plan: true })
  bridge.push('approval_request', { id: 'next', tool_name: 'Bash' })
  const feedback = decision === 'revise' ? 'Add recovery tests.' : ''
  const event = { request_id: 'exit', decided_by: 'xerxes', plan_decision: decision, feedback }
  bridge.push('approval_response', event); bridge.push('approval_response', event)
  store.approvePlan('exit'); await tick()
  expect(store.getSnapshot().approval?.id).toBe('next')
  expect(store.getSnapshot().blocks.filter(b => b.kind === 'notice' && b.planDecision)).toMatchObject(decision === 'continue' ? [] : [{ planDecision: decision, text: feedback }])
  expect(hasCall(bridge, 'permission_response')).toBe(false)
}))

test.each([true, false])('manual revise steers only when its permission response wins (%s)', ok => withBoot(async ({ bridge, store }) => {
  const reply = Promise.withResolvers<Record<string, unknown>>()
  bridge.respondWith(method => method === 'permission_response' ? reply.promise : { ok: true })
  bridge.push('approval_request', { id: 'exit', tool_name: 'ExitPlanModeTool', can_delegate_plan: true })
  store.revisePlan('exit', 'Add tests.')
  expect(callsOf(bridge, 'permission_response')[0]?.params).toEqual({ request_id: 'exit', response: 'reject' })
  expect(hasCall(bridge, 'turn.steer')).toBe(false)
  bridge.push('approval_response', { request_id: 'exit', ...(!ok ? { decided_by: 'xerxes', plan_decision: 'continue' } : {}) })
  reply.resolve({ ok }); await tick()
  expect(hasCall(bridge, 'turn.steer')).toBe(ok)
  if (ok) expect(callsOf(bridge, 'turn.steer')[0]?.params.content).toContain('Add tests.')
}))
